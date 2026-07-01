import time
import soxr
import queue
import logging
import threading
import uuid
import json
import asyncio
import numpy as np
from typing import Dict, List, Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.staticfiles import StaticFiles
from starlette.websockets import WebSocketState

from clients.tts_client import build_tts_client
from clients.omni_client import QwenLLM_stream
from clients.vad_client import TurnTaking

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI()

# --------------------------------------------------------------------------- #
#  Security headers (required for SharedArrayBuffer)                          #
# --------------------------------------------------------------------------- #

@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
    return response

main_loop = None

@app.on_event("startup")
async def startup_event():
    global main_loop
    main_loop = asyncio.get_running_loop()

# --------------------------------------------------------------------------- #
#  Configuration                                                               #
# --------------------------------------------------------------------------- #

class Config:
    SAMPLE_RATE = 16000
    VAD_POOL_SIZE = 10
    MAX_AUDIO_BUFFER_SECONDS = 30

# --------------------------------------------------------------------------- #
#  ChatSession                                                                 #
# --------------------------------------------------------------------------- #

class ChatSession:
    """Manages the full lifecycle of a single user session."""

    def __init__(self, client_id: str, vad_instance, websocket: WebSocket):
        self.client_id = client_id
        self.vad = vad_instance
        self.websocket = websocket
        self.lock = threading.Lock()
        self._stop_event = threading.Event()
        self.is_active = True

        # Audio config
        self.input_sample_rate = Config.SAMPLE_RATE

        # ------------------------------------------------------------------ #
        # Raw PCM accumulation buffer                                         #
        # ------------------------------------------------------------------ #
        self._audio_buffer: List[np.ndarray] = []
        self._audio_buffer_samples: int = 0
        self._max_buffer_samples: int = (
            Config.MAX_AUDIO_BUFFER_SECONDS * Config.SAMPLE_RATE
        )

        # Pending message state
        self.pending_message: Optional[str] = None
        self.pending_audio_duration: float = 0.0
        self.pending_start_time: Optional[float] = None
        self.interruption_time: Optional[float] = None

        # AI speaking state
        self._ai_speaking = threading.Event()

        # ------------------------------------------------------------------ #
        # 用户说话状态：只有用户开口后才往 buffer 里追加                      #
        # ------------------------------------------------------------------ #
        self._user_speaking = False

    # ------------------------------------------------------------------ #
    #  用户说话状态                                                         #
    # ------------------------------------------------------------------ #

    def start_user_speaking(self):
        """用户开始说话，开启 buffer 追加。"""
        if not self._user_speaking:
            logger.info(f"[{self.client_id}] User started speaking, buffer recording ON.")
        self._user_speaking = True

    def stop_user_speaking(self):
        """用户说完，关闭 buffer 追加。"""
        if self._user_speaking:
            logger.info(f"[{self.client_id}] User stopped speaking, buffer recording OFF.")
        self._user_speaking = False

    @property
    def user_is_speaking(self) -> bool:
        return self._user_speaking

    # ------------------------------------------------------------------ #
    #  AI speaking state                                                   #
    # ------------------------------------------------------------------ #

    def set_ai_speaking(self, speaking: bool):
        if speaking:
            self._ai_speaking.set()
        else:
            self._ai_speaking.clear()

    @property
    def ai_is_speaking(self) -> bool:
        return self._ai_speaking.is_set()

    # ------------------------------------------------------------------ #
    #  Stop event                                                          #
    # ------------------------------------------------------------------ #

    @property
    def stop_event(self):
        return self._stop_event

    def interrupt(self):
        self._stop_event.set()
        emit_to_room(self.client_id, "stop_audio", {"message": "interrupt"})
        emit_to_room(self.client_id, "circle_status", {"status": "LISTENING"})

    def pause(self):
        emit_to_room(self.client_id, "pause_audio", {"message": "pause"})
        emit_to_room(self.client_id, "circle_status", {"status": "LISTENING"})

    def reset_interrupt(self):
        self._stop_event = threading.Event()

    # ------------------------------------------------------------------ #
    #  Audio buffer management                                             #
    # ------------------------------------------------------------------ #

    def append_audio(self, chunk: np.ndarray):
        """
        只有用户正在说话时才追加音频到 buffer，
        AI 说话期间或静音期间的帧直接丢弃。
        """
        if not self._user_speaking:
            return  # ← 核心：非用户说话期间不记录

        self._audio_buffer.append(chunk)
        self._audio_buffer_samples += len(chunk)

        # Trim oldest chunks if buffer is too large
        while (
            self._audio_buffer_samples > self._max_buffer_samples
            and self._audio_buffer
        ):
            removed = self._audio_buffer.pop(0)
            self._audio_buffer_samples -= len(removed)
            logger.warning(
                f"[{self.client_id}] Audio buffer exceeded "
                f"{Config.MAX_AUDIO_BUFFER_SECONDS}s limit, trimming oldest chunk."
            )

    def pop_audio_segment(self) -> np.ndarray:
        if not self._audio_buffer:
            return np.array([], dtype=np.float32)
        segment = np.concatenate(self._audio_buffer, axis=0)
        self._audio_buffer = []
        self._audio_buffer_samples = 0
        return segment

    def clear_audio_buffer(self):
        self._audio_buffer = []
        self._audio_buffer_samples = 0

# --------------------------------------------------------------------------- #
#  SessionManager                                                              #
# --------------------------------------------------------------------------- #

class SessionManager:
    def __init__(self):
        self.sessions: Dict[str, ChatSession] = {}
        self._lock = threading.Lock()

    def create_session(self, client_id: str, vad_instance, websocket: WebSocket) -> ChatSession:
        with self._lock:
            session = ChatSession(client_id, vad_instance, websocket)
            self.sessions[client_id] = session
            return session

    def get_session(self, client_id: str) -> Optional[ChatSession]:
        return self.sessions.get(client_id)

    def remove_session(self, client_id: str) -> Optional[ChatSession]:
        with self._lock:
            return self.sessions.pop(client_id, None)

# --------------------------------------------------------------------------- #
#  VADModelPool                                                                #
# --------------------------------------------------------------------------- #

class VADModelPool:
    def __init__(self, model_cls, size: int = Config.VAD_POOL_SIZE):
        self.pool: queue.Queue = queue.Queue(maxsize=size)
        logger.info(f"Initializing VAD Pool with {size} instances...")
        for _ in range(size):
            instance = model_cls(
                status_callback=None,
                transcription_callback=None,
                circle_callback=None,
            )
            self.pool.put(instance)

    def acquire(self):
        return self.pool.get(block=True)

    def release(self, instance):
        if hasattr(instance, "reset"):
            instance.reset()
        instance.status_callback = None
        instance.transcription_callback = None
        instance.circle_callback = None
        self.pool.put(instance)

# --------------------------------------------------------------------------- #
#  Global singletons                                                           #
# --------------------------------------------------------------------------- #

vad_pool = VADModelPool(TurnTaking)
session_manager = SessionManager()
llm = QwenLLM_stream()
tts = build_tts_client()

logger.info("System initialized: VAD Pool, Qwen-Omni LLM client, TTS client ready.")

# --------------------------------------------------------------------------- #
#  WebSocket emit helper                                                       #
# --------------------------------------------------------------------------- #

def emit_to_room(client_id: str, event: str, data):
    session = session_manager.get_session(client_id)
    if not session or not main_loop:
        return

    ws = session.websocket
    if ws.client_state != WebSocketState.CONNECTED:
        return

    async def _send():
        try:
            if event == "audio_chunk":
                await ws.send_bytes(data)
            else:
                await ws.send_text(json.dumps({"event": event, "data": data}))
        except Exception as e:
            logger.error(f"Failed to send to {client_id}: {e}")

    asyncio.run_coroutine_threadsafe(_send(), main_loop)

# --------------------------------------------------------------------------- #
#  Pipeline worker                                                             #
# --------------------------------------------------------------------------- #

def pipeline_worker(
    client_id: str,
    audio_segment: np.ndarray,
    sample_rate: int,
):
    session = session_manager.get_session(client_id)
    if not session:
        return

    try:
        # 1. Commit previous pending assistant turn
        with session.lock:
            if session.pending_message:
                final_msg = session.pending_message

                if (
                    session.interruption_time is not None
                    and session.pending_start_time is not None
                    and session.pending_audio_duration > 0
                ):
                    elapsed = max(
                        session.interruption_time - session.pending_start_time, 0
                    )
                    ratio = min(elapsed / session.pending_audio_duration, 1.0)
                    cutoff = int(len(final_msg) * ratio)
                    final_msg = final_msg[:cutoff]
                    logger.info(
                        f"[{client_id}] Prev turn truncated "
                        f"ratio={ratio:.2f}: '{final_msg}'"
                    )
                else:
                    logger.info(f"[{client_id}] Prev turn completed fully.")

                llm.add_message(client_id, "assistant", final_msg)

            session.pending_message = None
            session.pending_audio_duration = 0.0
            session.pending_start_time = None
            session.interruption_time = None

        # 2. Interrupt any in-flight pipeline
        session.interrupt()
        session.set_ai_speaking(False)
        session.reset_interrupt()
        current_stop_event = session.stop_event

        if current_stop_event.is_set():
            return

        # 3. Add audio to LLM session
        llm.add_audio_message(client_id, audio_segment, sample_rate)
        logger.info(
            f"[{client_id}] Audio message added "
            f"({len(audio_segment) / sample_rate:.2f}s, in-memory encoding)."
        )

        # 4 & 5. Stream LLM response and synthesize TTS
        llm_reply_gen = llm.generate_with_history(
            client_id, stop_event=current_stop_event
        )

        message_to_add = ""
        interrupted = False
        first_emit_time: Optional[float] = None
        total_audio_duration: float = 0.0

        for chunk in llm_reply_gen:
            if current_stop_event.is_set():
                interrupted = True
                break

            logger.info(f"[{client_id}] LLM chunk: '{chunk}'")
            emit_to_room(client_id, "text_response", {"text": chunk})
            message_to_add += chunk

            for wav_chunk in tts.synthesize(chunk, streaming=True):
                if current_stop_event.is_set():
                    interrupted = True
                    break

                if first_emit_time is None:
                    first_emit_time = time.time()
                    session.set_ai_speaking(True)
                    emit_to_room(client_id, "circle_status", {"status": "SPEAKING"})

                total_audio_duration += len(wav_chunk) / 48000.0
                emit_to_room(client_id, "audio_chunk", wav_chunk)

            if interrupted:
                break

        # 6. Handle interruption vs. clean completion
        if interrupted:
            if first_emit_time is not None and total_audio_duration > 0:
                interruption_time = session.interruption_time or time.time()
                elapsed = max(interruption_time - first_emit_time, 0)
                ratio = min(elapsed / total_audio_duration, 1.0)
                cutoff = int(len(message_to_add) * ratio)
                message_to_add = message_to_add[:cutoff]
                logger.info(
                    f"[{client_id}] Interrupted mid-stream. "
                    f"ratio={ratio:.2f} truncated='{message_to_add}'"
                )
            else:
                message_to_add = ""

            llm.add_message(client_id, "assistant", message_to_add)

            with session.lock:
                session.pending_message = None
                session.pending_audio_duration = 0.0
                session.pending_start_time = None
                session.interruption_time = None

        else:
            with session.lock:
                session.pending_message = message_to_add
                session.pending_audio_duration = total_audio_duration
                session.pending_start_time = first_emit_time
                session.interruption_time = None

            emit_to_room(client_id, "circle_status", {"status": "LISTENING"})

    except Exception as e:
        logger.error(f"Pipeline error for {client_id}: {e}", exc_info=True)

    finally:
        session = session_manager.get_session(client_id)
        if session:
            session.set_ai_speaking(False)

# --------------------------------------------------------------------------- #
#  WebSocket endpoint                                                          #
# --------------------------------------------------------------------------- #

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    client_id = str(uuid.uuid4())
    logger.info(f"New connection: {client_id}")

    session: Optional[ChatSession] = None

    try:
        emit_to_room(
            client_id,
            "vad_loading",
            {"state": "loading", "message": "Acquiring model resources..."},
        )

        loop = asyncio.get_running_loop()
        vad_instance = await loop.run_in_executor(None, vad_pool.acquire)

        vad_instance.status_callback = lambda s, m: emit_to_room(
            client_id, "vad_status", {"state": s, "message": m}
        )
        vad_instance.transcription_callback = lambda t: emit_to_room(
            client_id, "user_transcription", {"text": t}
        )
        vad_instance.circle_callback = lambda s: emit_to_room(
            client_id, "circle_status", {"status": s}
        )

        session = session_manager.create_session(client_id, vad_instance, websocket)

        emit_to_room(client_id, "connect_ack", {"client_id": client_id})
        emit_to_room(
            client_id,
            "vad_loading",
            {"state": "ready", "message": "Model loaded, ready to experience"},
        )
        logger.info(f"Session initialized for {client_id}")

        # ------------------------------------------------------------------ #
        #  Main receive loop                                                   #
        # ------------------------------------------------------------------ #
        while True:
            try:
                message = await websocket.receive()
            except WebSocketDisconnect:
                logger.info(f"Client disconnected: {client_id}")
                break

            # -------------------------------------------------------------- #
            #  Binary: raw PCM audio frames                                   #
            # -------------------------------------------------------------- #
            if "bytes" in message and message["bytes"]:
                data = message["bytes"]

                audio_chunk = (
                    np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                )

                current_sr = session.input_sample_rate
                if current_sr != Config.SAMPLE_RATE:
                    audio_chunk = soxr.resample(
                        audio_chunk, current_sr, Config.SAMPLE_RATE, quality="VHQ"
                    )

                # VAD 先处理（VAD 内部需要连续帧，不能跳过）
                with session.lock:
                    vad_result = session.vad.process(audio_chunk)

                # 只有用户说话时才追加到 buffer
                session.append_audio(audio_chunk)

                logger.debug(f"[{client_id}] VAD result: {vad_result}")

                if vad_result is not None:
                    if isinstance(vad_result, list) and vad_result[0] is None:
                        # -------------------------------------------------- #
                        # Barge-in：用户开始说话                               #
                        # -------------------------------------------------- #
                        if session.ai_is_speaking:
                            logger.info(
                                f"[{client_id}] True barge-in: AI is speaking, "
                                f"interrupting and clearing buffer."
                            )
                            if session.interruption_time is None:
                                session.interruption_time = time.time()
                            session.clear_audio_buffer()
                            session.set_ai_speaking(False)
                            session.interrupt()
                        else:
                            logger.info(
                                f"[{client_id}] User started speaking "
                                f"(AI not speaking), buffer recording starts."
                            )

                        # 无论 AI 是否在说，barge-in 都标志用户开始说话
                        session.start_user_speaking()

                    else:
                        # -------------------------------------------------- #
                        # End-of-utterance：用户说完                           #
                        # -------------------------------------------------- #
                        session.stop_user_speaking()
                        full_segment = session.pop_audio_segment()

                        if len(full_segment) == 0:
                            logger.warning(
                                f"[{client_id}] VAD triggered but audio buffer is empty."
                            )
                        else:
                            logger.info(
                                f"[{client_id}] Utterance complete: "
                                f"{len(full_segment) / Config.SAMPLE_RATE:.2f}s"
                            )
                            threading.Thread(
                                target=pipeline_worker,
                                args=(client_id, full_segment, Config.SAMPLE_RATE),
                                daemon=True,
                            ).start()

            # -------------------------------------------------------------- #
            #  Text: JSON control messages                                     #
            # -------------------------------------------------------------- #
            elif "text" in message and message["text"]:
                try:
                    payload = json.loads(message["text"])
                    event = payload.get("event")

                    if event == "duplex_stop":
                        if session.interruption_time is None:
                            session.interruption_time = time.time()
                        session.clear_audio_buffer()
                        session.set_ai_speaking(False)
                        session.stop_user_speaking()  # ← 重置用户说话状态
                        session.stop_event.set()
                        session.reset_interrupt()
                        logger.info(f"[{client_id}] Manually stopped by client.")

                    elif event == "config_audio":
                        sr = payload.get("data", {}).get("sample_rate")
                        if sr:
                            session.input_sample_rate = int(sr)
                            logger.info(
                                f"[{client_id}] Sample rate configured: {sr} Hz"
                            )

                except json.JSONDecodeError:
                    logger.warning(f"[{client_id}] Received invalid JSON.")

    except WebSocketDisconnect:
        logger.info(f"Client disconnected (outer): {client_id}")
    except Exception as e:
        logger.error(f"WebSocket error for {client_id}: {e}", exc_info=True)
    finally:
        if session:
            session.is_active = False
            session.stop_event.set()
            session.set_ai_speaking(False)
            session.stop_user_speaking()
            session.clear_audio_buffer()
            vad_pool.release(session.vad)
            session_manager.remove_session(client_id)
        logger.info(f"Session cleaned up: {client_id}")

# --------------------------------------------------------------------------- #
#  Static frontend                                                             #
# --------------------------------------------------------------------------- #

app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()

    logger.info(f"Server starting on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)
