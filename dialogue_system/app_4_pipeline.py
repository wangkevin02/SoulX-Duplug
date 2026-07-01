import asyncio
import json
import logging
import os
import queue
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import soxr
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from starlette.websockets import WebSocketState

from clients.funasr_client import FunASRClient
from clients.funvad_client import FunVADClient
from clients.llm_client import QwenLLM_stream
from clients.silero_vad import TurnTaking as SileroTurnTaking
from clients.tts_client import build_tts_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI()
main_loop: Optional[asyncio.AbstractEventLoop] = None
EMPTY_AUDIO = np.array([], dtype=np.float32)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
    return response


@app.on_event("startup")
async def startup_event():
    global main_loop
    main_loop = asyncio.get_running_loop()


class Config:
    SAMPLE_RATE = 16000
    PORT = 8081
    TTS_BYTES_PER_SEC = 48000
    VAD_POOL_SIZE = int(os.getenv("DIALOGUE_VAD_POOL_SIZE", "4"))
    ASR_POOL_SIZE = int(os.getenv("DIALOGUE_ASR_POOL_SIZE", "4"))
    VAD_BACKEND = os.getenv("DIALOGUE_VAD_BACKEND", "silero").strip().lower()
    FUNASR_SERVER_URL = os.getenv("FUNASR_SERVER_URL", "ws://localhost:8000/asr")
    FUNVAD_SERVER_URL = os.getenv("FUNVAD_SERVER_URL", "ws://localhost:8001/vad")


@dataclass
class VADDecision:
    speech_active: bool = False
    speech_started: bool = False
    speech_ended: bool = False
    barge_in: bool = False
    stream_audio: Optional[np.ndarray] = None
    segment: Optional[np.ndarray] = None


class BaseVADAdapter:
    def bind_callbacks(self, status_callback=None, circle_callback=None):
        raise NotImplementedError

    def set_bot_speaking(self, is_speaking: bool):
        raise NotImplementedError

    def process(self, audio_chunk: np.ndarray) -> VADDecision:
        raise NotImplementedError

    def reset(self):
        raise NotImplementedError

    def close(self):
        pass


class SileroVADAdapter(BaseVADAdapter):
    def __init__(self):
        self.impl = SileroTurnTaking(
            status_callback=None,
            transcription_callback=None,
            circle_callback=None,
        )

    def bind_callbacks(self, status_callback=None, circle_callback=None):
        self.impl.status_callback = status_callback
        self.impl.circle_callback = circle_callback
        self.impl.transcription_callback = None

    def set_bot_speaking(self, is_speaking: bool):
        self.impl.is_bot_speaking = is_speaking

    def process(self, audio_chunk: np.ndarray) -> VADDecision:
        prev_state = self.impl._state
        result = self.impl.process(audio_chunk)
        curr_state = self.impl._state

        speech_states = {
            self.impl._ST_SPEECH_START,
            self.impl._ST_SPEECH,
            self.impl._ST_SPEECH_END,
        }
        speech_active = curr_state in speech_states
        speech_started = prev_state == self.impl._ST_SILENCE and curr_state in speech_states
        speech_ended = prev_state in speech_states and curr_state == self.impl._ST_SILENCE
        barge_in = isinstance(result, list) and bool(result) and result[0] is None

        stream_audio = None
        if prev_state in speech_states or curr_state in speech_states or barge_in:
            stream_audio = audio_chunk

        segment = result if isinstance(result, np.ndarray) else None
        return VADDecision(
            speech_active=speech_active,
            speech_started=speech_started,
            speech_ended=speech_ended,
            barge_in=barge_in,
            stream_audio=stream_audio,
            segment=segment,
        )

    def reset(self):
        self.impl.reset()


class FunVADAdapter(BaseVADAdapter):
    def __init__(self):
        self.impl = FunVADClient(
            status_callback=None,
            event_callback=None,
            circle_callback=None,
            server_url=Config.FUNVAD_SERVER_URL,
        )
        self._speech_active = False
        self._speech_buf = []
        self._bot_speaking = False

    def bind_callbacks(self, status_callback=None, circle_callback=None):
        self.impl.status_callback = status_callback
        self.impl.circle_callback = circle_callback

    def set_bot_speaking(self, is_speaking: bool):
        self._bot_speaking = is_speaking

    def process(self, audio_chunk: np.ndarray) -> VADDecision:
        messages = self.impl.process(audio_chunk, is_final=False)
        speech_started = False
        speech_ended = False
        barge_in = False

        for message in messages:
            if message.get("type") != "vad_event":
                continue
            event = message.get("event")
            if event == "start":
                if not self._speech_active:
                    speech_started = True
                    self._speech_active = True
                    self._speech_buf = []
                if self._bot_speaking:
                    barge_in = True
            elif event == "end" and self._speech_active:
                speech_ended = True

        stream_audio = None
        capture_chunk = self._speech_active or speech_started or speech_ended
        if capture_chunk:
            stream_audio = audio_chunk
            self._speech_buf.append(audio_chunk)

        segment = None
        if speech_ended:
            segment = np.concatenate(self._speech_buf) if self._speech_buf else EMPTY_AUDIO.copy()
            self._speech_active = False
            self._speech_buf = []

        return VADDecision(
            speech_active=self._speech_active,
            speech_started=speech_started,
            speech_ended=speech_ended,
            barge_in=barge_in,
            stream_audio=stream_audio,
            segment=segment,
        )

    def reset(self):
        try:
            if self.impl.ws is not None:
                self.impl.reset()
        except Exception:
            logger.warning("FunVAD reset failed, closing stale socket.", exc_info=True)
            self.impl.close()
        self._speech_active = False
        self._speech_buf = []
        self._bot_speaking = False

    def close(self):
        self.impl.close()


class VADAdapterPool:
    def __init__(self, backend: str, size: int):
        self.backend = backend
        self.pool = queue.Queue(maxsize=size)
        logger.info("Initializing VAD pool: backend=%s size=%s", backend, size)
        for _ in range(size):
            self.pool.put(self._build())

    def _build(self) -> BaseVADAdapter:
        if self.backend == "funvad":
            return FunVADAdapter()
        if self.backend == "silero":
            return SileroVADAdapter()
        raise ValueError(f"Unsupported VAD backend: {self.backend}")

    def acquire(self) -> BaseVADAdapter:
        return self.pool.get(block=True)

    def release(self, instance: BaseVADAdapter):
        instance.reset()
        self.pool.put(instance)


class ASRClientPool:
    def __init__(self, size: int):
        self.pool = queue.Queue(maxsize=size)
        logger.info("Initializing ASR pool: size=%s", size)
        for _ in range(size):
            self.pool.put(FunASRClient(server_url=Config.FUNASR_SERVER_URL))

    def acquire(self) -> FunASRClient:
        return self.pool.get(block=True)

    def release(self, instance: FunASRClient):
        try:
            if instance.ws is not None:
                instance.reset()
        except Exception:
            logger.warning("ASR reset failed, closing stale socket.", exc_info=True)
            instance.close()
        self.pool.put(instance)


class ChatSession:
    def __init__(self, client_id: str, websocket: WebSocket, vad: BaseVADAdapter, asr: FunASRClient):
        self.client_id = client_id
        self.websocket = websocket
        self.vad = vad
        self.asr = asr
        self.lock = threading.Lock()
        self.input_sample_rate = Config.SAMPLE_RATE
        self._stop_event = threading.Event()
        self._ai_speaking = False
        self.pending_message: Optional[str] = None
        self.pending_audio_duration = 0.0
        self.pending_start_time: Optional[float] = None
        self.interruption_time: Optional[float] = None

    @property
    def stop_event(self) -> threading.Event:
        return self._stop_event

    def interrupt(self):
        self._stop_event.set()
        self.set_ai_speaking(False)
        emit_to_room(self.client_id, "stop_audio", {"message": "interrupt"})
        emit_to_room(self.client_id, "circle_status", {"status": "LISTENING"})

    def reset_interrupt(self):
        self._stop_event = threading.Event()

    def set_ai_speaking(self, is_speaking: bool):
        self._ai_speaking = is_speaking
        self.vad.set_bot_speaking(is_speaking)


class SessionManager:
    def __init__(self):
        self.sessions: Dict[str, ChatSession] = {}
        self.lock = threading.Lock()

    def create_session(self, client_id: str, websocket: WebSocket, vad: BaseVADAdapter, asr: FunASRClient) -> ChatSession:
        with self.lock:
            session = ChatSession(client_id, websocket, vad, asr)
            self.sessions[client_id] = session
            return session

    def get_session(self, client_id: str) -> Optional[ChatSession]:
        return self.sessions.get(client_id)

    def remove_session(self, client_id: str):
        with self.lock:
            self.sessions.pop(client_id, None)


vad_pool = VADAdapterPool(Config.VAD_BACKEND, Config.VAD_POOL_SIZE)
asr_pool = ASRClientPool(Config.ASR_POOL_SIZE)
session_manager = SessionManager()
llm = QwenLLM_stream()
tts = build_tts_client()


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
                await ws.send_text(json.dumps({"event": event, "data": data}, ensure_ascii=False))
        except Exception as exc:
            logger.error("Failed to emit %s for %s: %s", event, client_id, exc)

    asyncio.run_coroutine_threadsafe(_send(), main_loop)


def latest_asr_text(messages: list[dict], prefer_final: bool = False) -> str:
    candidates = []
    for message in messages:
        if message.get("type") != "asr_result":
            continue
        text = message.get("text", "").strip()
        if not text:
            continue
        if prefer_final and not message.get("is_final"):
            continue
        candidates.append(text)
    return candidates[-1] if candidates else ""


def finalize_previous_assistant_turn(session: ChatSession):
    with session.lock:
        if session.pending_message is None:
            return

        final_msg = session.pending_message
        if (
            session.interruption_time is not None
            and session.pending_start_time is not None
            and session.pending_audio_duration > 0
        ):
            elapsed = max(session.interruption_time - session.pending_start_time, 0.0)
            ratio = min(elapsed / session.pending_audio_duration, 1.0)
            final_msg = final_msg[: int(len(final_msg) * ratio)]
            logger.info("[%s] Previous assistant turn truncated ratio=%.2f", session.client_id, ratio)

        llm.add_message(session.client_id, "assistant", final_msg)
        session.pending_message = None
        session.pending_audio_duration = 0.0
        session.pending_start_time = None
        session.interruption_time = None


def pipeline_worker(client_id: str, asr_text: str):
    session = session_manager.get_session(client_id)
    if not session or not asr_text.strip():
        return

    try:
        finalize_previous_assistant_turn(session)

        session.interrupt()
        session.reset_interrupt()
        current_stop = session.stop_event
        if current_stop.is_set():
            return

        emit_to_room(client_id, "user_transcription", {"text": asr_text})
        llm.add_message(client_id, "user", asr_text)

        message_to_add = ""
        interrupted = False
        first_emit_time: Optional[float] = None
        total_audio_duration = 0.0

        for chunk in llm.generate_with_history(client_id, stop_event=current_stop):
            if current_stop.is_set():
                interrupted = True
                break

            emit_to_room(client_id, "text_response", {"text": chunk})
            message_to_add += chunk

            for wav_chunk in tts.synthesize(chunk, streaming=True):
                if current_stop.is_set():
                    interrupted = True
                    break
                if first_emit_time is None:
                    first_emit_time = time.time()
                    session.set_ai_speaking(True)
                    emit_to_room(client_id, "circle_status", {"status": "SPEAKING"})
                total_audio_duration += len(wav_chunk) / Config.TTS_BYTES_PER_SEC
                emit_to_room(client_id, "audio_chunk", wav_chunk)

            if interrupted:
                break

        if interrupted:
            if first_emit_time is not None and total_audio_duration > 0:
                interruption_time = session.interruption_time or time.time()
                elapsed = max(interruption_time - first_emit_time, 0.0)
                ratio = min(elapsed / total_audio_duration, 1.0)
                message_to_add = message_to_add[: int(len(message_to_add) * ratio)]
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

    except Exception as exc:
        logger.error("Pipeline error for %s: %s", client_id, exc, exc_info=True)
    finally:
        current = session_manager.get_session(client_id)
        if current:
            current.set_ai_speaking(False)


def reset_asr_stream(session: ChatSession, client_id: Optional[str] = None):
    if session.asr.ws is None:
        session.asr.client_id = client_id or session.client_id
        return
    session.asr.reset(client_id=client_id or session.client_id)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    client_id = str(uuid.uuid4())
    logger.info("New connection: %s", client_id)

    session: Optional[ChatSession] = None
    loop = asyncio.get_running_loop()

    try:
        vad, asr = await asyncio.gather(
            loop.run_in_executor(None, vad_pool.acquire),
            loop.run_in_executor(None, asr_pool.acquire),
        )

        vad.bind_callbacks(
            status_callback=lambda state, message: emit_to_room(
                client_id, "vad_status", {"state": state, "message": message}
            ),
            circle_callback=lambda status: emit_to_room(
                client_id, "circle_status", {"status": status}
            ),
        )
        asr.transcription_callback = lambda text: emit_to_room(
            client_id, "asr_partial", {"text": text}
        )
        asr.status_callback = lambda state, text: emit_to_room(
            client_id, "asr_status", {"state": state, "text": text}
        )
        asr.client_id = client_id

        session = session_manager.create_session(client_id, websocket, vad, asr)
        emit_to_room(client_id, "connect_ack", {"client_id": client_id, "vad_backend": Config.VAD_BACKEND})
        emit_to_room(client_id, "vad_loading", {"state": "ready", "message": "Ready"})

        while True:
            try:
                message = await websocket.receive()
            except WebSocketDisconnect:
                break

            if "bytes" in message and message["bytes"]:
                audio_chunk = np.frombuffer(message["bytes"], dtype=np.int16).astype(np.float32) / 32768.0
                if session.input_sample_rate != Config.SAMPLE_RATE:
                    audio_chunk = soxr.resample(
                        audio_chunk,
                        session.input_sample_rate,
                        Config.SAMPLE_RATE,
                        quality="VHQ",
                    )

                with session.lock:
                    decision = session.vad.process(audio_chunk)
                    if decision.stream_audio is not None:
                        session.asr.process(decision.stream_audio, is_final=False)

                    if decision.barge_in:
                        if session.interruption_time is None:
                            session.interruption_time = time.time()
                        session.interrupt()

                    if decision.segment is not None:
                        final_messages = session.asr.process(EMPTY_AUDIO, is_final=True)
                        final_text = latest_asr_text(final_messages, prefer_final=True) or latest_asr_text(final_messages)
                        reset_asr_stream(session)

                        if final_text.strip():
                            threading.Thread(
                                target=pipeline_worker,
                                args=(client_id, final_text),
                                daemon=True,
                            ).start()
                        else:
                            logger.info("[%s] Empty final ASR, skip downstream pipeline.", client_id)

            elif "text" in message and message["text"]:
                try:
                    payload = json.loads(message["text"])
                except json.JSONDecodeError:
                    logger.warning("[%s] Invalid JSON payload.", client_id)
                    continue

                event = payload.get("event")
                if event == "duplex_stop":
                    if session.interruption_time is None:
                        session.interruption_time = time.time()
                    session.interrupt()
                    session.reset_interrupt()
                    with session.lock:
                        reset_asr_stream(session)
                    logger.info("[%s] Manually stopped.", client_id)
                elif event == "config_audio":
                    sample_rate = payload.get("data", {}).get("sample_rate")
                    if sample_rate:
                        session.input_sample_rate = int(sample_rate)
                        logger.info("[%s] Input sample rate set to %s", client_id, sample_rate)

    except WebSocketDisconnect:
        logger.info("Client disconnected: %s", client_id)
    except Exception as exc:
        logger.error("WebSocket error for %s: %s", client_id, exc, exc_info=True)
    finally:
        if session:
            session.stop_event.set()
            session.set_ai_speaking(False)
            with session.lock:
                try:
                    reset_asr_stream(session)
                except Exception:
                    logger.debug("ASR reset failed during cleanup", exc_info=True)
            vad_pool.release(session.vad)
            asr_pool.release(session.asr)
            session_manager.remove_session(client_id)
        logger.info("Session cleaned up: %s", client_id)


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")


if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=Config.PORT)
    args = parser.parse_args()

    logger.info("Starting app_4_pipeline on http://%s:%s with vad=%s", args.host, args.port, Config.VAD_BACKEND)
    uvicorn.run(app, host=args.host, port=args.port)
