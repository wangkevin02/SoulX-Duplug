
# main.py 完整修复版

import asyncio
import json
import logging
import os
from pathlib import Path
import queue
import threading
import time
import uuid
from collections import deque
from typing import Deque, Dict, List, Optional
import wave

import numpy as np
import soxr
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from starlette.websockets import WebSocketState

from clients.omni_client import QwenLLM_stream
from clients.silero_vad import TurnTaking
from clients.tts_client import build_tts_client

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI()
BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
    return response


main_loop: Optional[asyncio.AbstractEventLoop] = None


@app.on_event("startup")
async def startup_event():
    global main_loop
    main_loop = asyncio.get_running_loop()


class Config:
    SAMPLE_RATE = 16000
    VAD_POOL_SIZE = 10
    TTS_BYTES_PER_SEC = 48000
    PRE_ROLL_MS = 240
    MIN_SEGMENT_MS = 200


class ChatSession:
    def __init__(self, client_id: str, vad_instance: TurnTaking, websocket: WebSocket):
        self.client_id = client_id
        self.vad = vad_instance
        self.websocket = websocket
        self.is_active = True

        self.input_sample_rate = Config.SAMPLE_RATE

        # ── pipeline 控制 ──────────────────────────────────────────────
        # _gen_lock 保护所有 pipeline 控制字段的读写
        self._gen_lock = threading.Lock()
        # 当前"代"的 stop event，pipeline_worker 持有引用后不会被替换影响
        self._current_stop: threading.Event = threading.Event()
        # 当前正在运行的 pipeline 线程（用于等待其退出）
        self._current_pipeline: Optional[threading.Thread] = None

        self._ai_speaking = threading.Event()

        # ── 历史消息 pending ───────────────────────────────────────────
        self.pipeline_lock = threading.Lock()
        self.pending_message: Optional[str] = None
        self.pending_audio_duration: float = 0.0
        self.pending_start_time: Optional[float] = None
        self.interruption_time: Optional[float] = None

        # ── 音频缓存 ───────────────────────────────────────────────────
        self._pre_roll_chunks: Deque[np.ndarray] = deque()
        self._pre_roll_samples = 0
        self._max_pre_roll_samples = int(
            Config.SAMPLE_RATE * Config.PRE_ROLL_MS / 1000
        )
        self._utterance_prefix: List[np.ndarray] = []
        self._utterance_active = False

    # ── pipeline 控制 API ──────────────────────────────────────────────

    def start_new_pipeline(self, target, args) -> threading.Event:
        """
        停止旧 pipeline，创建新的 stop_event，启动新线程。
        返回新线程专属的 stop_event 引用。
        调用方（主协程）负责在 run_in_executor 里调用，避免阻塞事件循环。
        """
        with self._gen_lock:
            # 1. 打断旧的
            self._current_stop.set()

        # 2. 等旧线程退出（在锁外等，避免死锁）
        old_thread = self._current_pipeline
        if old_thread is not None and old_thread.is_alive():
            old_thread.join(timeout=5.0)
            if old_thread.is_alive():
                logger.warning("[%s] Old pipeline did not exit in time!", self.client_id)

        with self._gen_lock:
            # 3. 换新 event
            new_stop = threading.Event()
            self._current_stop = new_stop

            # 4. 启动新线程
            t = threading.Thread(target=target, args=args, daemon=True)
            self._current_pipeline = t
            t.start()

            return new_stop

    def interrupt_only(self):
        """
        只打断，不启动新 pipeline（barge-in 场景）。
        """
        with self._gen_lock:
            self._current_stop.set()
            # 换新 event，让下一次 start_new_pipeline 不会拿到已 set 的 event
            self._current_stop = threading.Event()

        emit_to_room(self.client_id, "stop_audio", {"message": "interrupt"})
        emit_to_room(self.client_id, "circle_status", {"status": "LISTENING"})

    def get_current_stop(self) -> threading.Event:
        with self._gen_lock:
            return self._current_stop

    def interrupt_for_cleanup(self):
        """连接断开时调用。"""
        with self._gen_lock:
            self._current_stop.set()
        emit_to_room(self.client_id, "stop_audio", {"message": "interrupt"})

    # ── AI speaking ────────────────────────────────────────────────────

    def set_ai_speaking(self, speaking: bool):
        if speaking:
            self._ai_speaking.set()
            self.vad.is_bot_speaking = True
        else:
            self._ai_speaking.clear()
            self.vad.is_bot_speaking = False

    @property
    def ai_is_speaking(self) -> bool:
        return self._ai_speaking.is_set()

    # ── 音频缓存 ───────────────────────────────────────────────────────

    def remember_chunk(self, audio_chunk: np.ndarray):
        self._pre_roll_chunks.append(np.copy(audio_chunk))
        self._pre_roll_samples += len(audio_chunk)
        while self._pre_roll_samples > self._max_pre_roll_samples and self._pre_roll_chunks:
            removed = self._pre_roll_chunks.popleft()
            self._pre_roll_samples -= len(removed)

    def maybe_start_utterance(self):
        if self._utterance_active:
            return
        self._utterance_prefix = [chunk.copy() for chunk in self._pre_roll_chunks]
        self._utterance_active = True
        logger.info(
            "[%s] Utterance capture started with %.0f ms pre-roll.",
            self.client_id,
            1000 * sum(len(c) for c in self._utterance_prefix) / Config.SAMPLE_RATE,
        )

    def drop_utterance(self):
        self._utterance_prefix = []
        self._utterance_active = False

    def finalize_utterance(self, speech_segment: np.ndarray) -> np.ndarray:
        pieces: List[np.ndarray] = []
        if self._utterance_prefix:
            pieces.extend(self._utterance_prefix)
        if speech_segment.size:
            pieces.append(speech_segment)
        self.drop_utterance()
        self._pre_roll_chunks.clear()
        self._pre_roll_samples = 0
        if not pieces:
            return np.array([], dtype=np.float32)
        return np.concatenate(pieces, axis=0)

    def reset_audio_state(self):
        self._pre_roll_chunks.clear()
        self._pre_roll_samples = 0
        self.drop_utterance()


class SessionManager:
    def __init__(self):
        self.sessions: Dict[str, ChatSession] = {}
        self._lock = threading.Lock()

    def create_session(self, client_id, vad_instance, websocket) -> ChatSession:
        with self._lock:
            s = ChatSession(client_id, vad_instance, websocket)
            self.sessions[client_id] = s
            return s

    def get_session(self, client_id) -> Optional[ChatSession]:
        return self.sessions.get(client_id)

    def remove_session(self, client_id):
        with self._lock:
            self.sessions.pop(client_id, None)


class VADModelPool:
    def __init__(self, size: int = Config.VAD_POOL_SIZE):
        self._pool: queue.Queue = queue.Queue(maxsize=size)
        logger.info("[VADPool] Initializing %s instances...", size)
        for _ in range(size):
            self._pool.put(TurnTaking(
                status_callback=None,
                transcription_callback=None,
                circle_callback=None,
            ))
        logger.info("[VADPool] Ready.")

    def acquire(self) -> TurnTaking:
        return self._pool.get(block=True)

    def release(self, instance: TurnTaking):
        instance.reset()
        self._pool.put(instance)


vad_pool = VADModelPool()
session_manager = SessionManager()
llm = QwenLLM_stream()
tts = build_tts_client()
logger.info("System ready: VAD / Omni / TTS initialized.")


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
        except Exception as exc:
            logger.error("[emit] %s: %s", client_id, exc)

    asyncio.run_coroutine_threadsafe(_send(), main_loop)


def _commit_pending_assistant_turn(session: ChatSession):
    if session.pending_message is None:
        return
    final_msg = session.pending_message
    if (
        session.interruption_time is not None
        and session.pending_start_time is not None
        and session.pending_audio_duration > 0
    ):
        elapsed = max(session.interruption_time - session.pending_start_time, 0)
        ratio = min(elapsed / session.pending_audio_duration, 1.0)
        cutoff = int(len(final_msg) * ratio)
        final_msg = final_msg[:cutoff]
        logger.info("[%s] Prev turn truncated ratio=%.2f: '%s'",
                    session.client_id, ratio, final_msg)
    else:
        logger.info("[%s] Prev turn completed fully.", session.client_id)

    llm.add_message(session.client_id, "assistant", final_msg)
    session.pending_message = None
    session.pending_audio_duration = 0.0
    session.pending_start_time = None
    session.interruption_time = None


def pipeline_worker(
    client_id: str,
    audio_segment: np.ndarray,
    sample_rate: int,
    stop_event: threading.Event,   # ← 由 start_new_pipeline 传入，已经是本轮专属
):
    session = session_manager.get_session(client_id)
    if not session:
        return

    # 用传入的 stop_event，整个函数生命周期只用这一个引用
    current_stop = stop_event

    try:
        with session.pipeline_lock:
            _commit_pending_assistant_turn(session)

        if current_stop.is_set():
            logger.info("[%s] pipeline_worker: aborted before LLM.", client_id)
            return

        session.set_ai_speaking(False)

        llm.add_audio_message(
            client_id, audio_segment, sample_rate=sample_rate, debug=False,
        )
        logger.info("[%s] Audio message added (%.2fs).",
                    client_id, len(audio_segment) / sample_rate)

        llm_gen = llm.generate_with_history(client_id, stop_event=current_stop)

        message_to_add = ""
        interrupted = False
        first_emit_time: Optional[float] = None
        total_audio_dur = 0.0

        for chunk in llm_gen:
            if current_stop.is_set():
                interrupted = True
                break

            logger.info("[%s] LLM chunk: '%s'", client_id, chunk)
            emit_to_room(client_id, "text_response", {"text": chunk})
            message_to_add += chunk

            for wav_chunk in tts.synthesize_cancelable(
                chunk, stop_event=current_stop, streaming=True,
            ):
                if current_stop.is_set():
                    interrupted = True
                    break

                if first_emit_time is None:
                    first_emit_time = time.time()
                    session.set_ai_speaking(True)
                    emit_to_room(client_id, "circle_status", {"status": "SPEAKING"})

                total_audio_dur += len(wav_chunk) / Config.TTS_BYTES_PER_SEC
                emit_to_room(client_id, "audio_chunk", wav_chunk)

            if interrupted:
                break

        if interrupted:
            logger.info("[%s] Pipeline interrupted.", client_id)
            if first_emit_time is not None and total_audio_dur > 0:
                intr_t = session.interruption_time or time.time()
                elapsed = max(intr_t - first_emit_time, 0)
                ratio = min(elapsed / total_audio_dur, 1.0)
                cutoff = int(len(message_to_add) * ratio)
                message_to_add = message_to_add[:cutoff]
                logger.info("[%s] Interrupted ratio=%.2f truncated='%s'",
                            client_id, ratio, message_to_add)
            else:
                message_to_add = ""

            llm.add_message(client_id, "assistant", message_to_add)

            with session.pipeline_lock:
                session.pending_message = None
                session.pending_audio_duration = 0.0
                session.pending_start_time = None
                session.interruption_time = None
        else:
            with session.pipeline_lock:
                session.pending_message = message_to_add
                session.pending_audio_duration = total_audio_dur
                session.pending_start_time = first_emit_time
                session.interruption_time = None

            emit_to_room(client_id, "circle_status", {"status": "LISTENING"})

    except Exception as exc:
        logger.error("[pipeline] %s: %s", client_id, exc, exc_info=True)
    finally:
        s = session_manager.get_session(client_id)
        if s:
            s.set_ai_speaking(False)
        logger.info("[%s] pipeline_worker exited.", client_id)


async def _websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    client_id = str(uuid.uuid4())
    logger.info("[WS] New connection: %s", client_id)

    session: Optional[ChatSession] = None

    try:
        loop = asyncio.get_running_loop()
        vad_instance = await loop.run_in_executor(None, vad_pool.acquire)

        vad_instance.status_callback = lambda s, m: emit_to_room(
            client_id, "vad_status", {"state": s, "message": m}
        )
        vad_instance.circle_callback = lambda s: emit_to_room(
            client_id, "circle_status", {"status": s}
        )

        session = session_manager.create_session(client_id, vad_instance, websocket)
        emit_to_room(client_id, "connect_ack", {"client_id": client_id})
        emit_to_room(client_id, "vad_loading", {"state": "ready", "message": "Ready"})
        logger.info("[WS] Session ready: %s", client_id)

        while True:
            try:
                message = await websocket.receive()
            except WebSocketDisconnect:
                break

            if "bytes" in message and message["bytes"]:
                raw = message["bytes"]
                audio_chunk = (
                    np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                )

                if session.input_sample_rate != Config.SAMPLE_RATE:
                    audio_chunk = soxr.resample(
                        audio_chunk,
                        session.input_sample_rate,
                        Config.SAMPLE_RATE,
                        quality="VHQ",
                    )

                # VAD 放线程池，不阻塞事件循环
                vad_result = await loop.run_in_executor(
                    None, session.vad.process, audio_chunk
                )
                # vad_state 几种情况
                # 1. silence: vad_state=_ST_SILENCE，vad_result=None
                # 2. speech start: vad_state=_ST_SPEECH_START，vad_result
                vad_state = session.vad._state

                if vad_state in (
                    TurnTaking._ST_SPEECH_START,
                    TurnTaking._ST_SPEECH,
                    TurnTaking._ST_SPEECH_END,
                ):
                    session.maybe_start_utterance()
                elif session._utterance_active and vad_result is None:
                    session.drop_utterance()

                # ── Barge-in ──────────────────────────────────────────
                if isinstance(vad_result, list) and vad_result and vad_result[0] is None:
                    logger.info("[%s] Barge-in.", client_id)
                    if session.interruption_time is None:
                        session.interruption_time = time.time()
                    session.set_ai_speaking(False)
                    session.interrupt_only()

                # ── 完整语音段 ────────────────────────────────────────
                elif isinstance(vad_result, np.ndarray):
                    segment = session.finalize_utterance(vad_result)
                    dur = len(segment) / Config.SAMPLE_RATE
                    if dur < Config.MIN_SEGMENT_MS / 1000:
                        logger.info("[%s] Skip short segment: %.2fs", client_id, dur)
                    else:
                        logger.info("[%s] Utterance complete: %.2fs", client_id, dur)
                        debug = True
                        if debug:
                            # save segment for debugging
                            save_root_dir = "/apdcephfs_cq8/share_2906397/users/wangkuang/pslm/qwen_omni_plus/models/SoulX-Duplug/dialogue_system/tmp_user_audio"
                            save_dir = os.path.join(save_root_dir, f"{client_id}")
                            os.makedirs(save_dir, exist_ok=True)
                            save_path = os.path.join(save_dir, f"{int(time.time())}.wav")
                            with wave.open(save_path, "wb") as wf:
                                wf.setnchannels(1)
                                wf.setsampwidth(2)  # 16-bit
                                wf.setframerate(Config.SAMPLE_RATE)
                                pcm_int16 = (segment * 32767).clip(-32768, 32767).astype(np.int16)
                                wf.writeframes(pcm_int16.tobytes())
                            logger.info(f"Debug: saved segment to {save_path}")
                        # start_new_pipeline 会阻塞等旧线程退出，放到线程池
                        def _launch():
                            new_stop = session.start_new_pipeline(
                                target=pipeline_worker,
                                args=(client_id, segment, Config.SAMPLE_RATE, None),
                                # stop_event 由 start_new_pipeline 内部注入，见下方修改
                            )

                        # 实际上 start_new_pipeline 需要把 stop_event 传给 worker
                        # 用闭包捕获 segment
                        captured_segment = segment

                        def _launch_pipeline():
                            new_stop = threading.Event()
                            with session._gen_lock:
                                # 打断旧的
                                session._current_stop.set()

                            old = session._current_pipeline
                            if old and old.is_alive():
                                old.join(timeout=5.0)
                                if old.is_alive():
                                    logger.warning("[%s] Old pipeline timeout!", client_id)

                            with session._gen_lock:
                                session._current_stop = new_stop
                                t = threading.Thread(
                                    target=pipeline_worker,
                                    args=(client_id, captured_segment,
                                          Config.SAMPLE_RATE, new_stop),
                                    daemon=True,
                                )
                                session._current_pipeline = t
                                t.start()

                            logger.info("[%s] New pipeline started.", client_id)

                        await loop.run_in_executor(None, _launch_pipeline)

                if not session._utterance_active:
                    session.remember_chunk(audio_chunk)

            elif "text" in message and message["text"]:
                try:
                    payload = json.loads(message["text"])
                    event = payload.get("event")

                    if event == "duplex_stop":
                        if session.interruption_time is None:
                            session.interruption_time = time.time()
                        session.reset_audio_state()
                        session.set_ai_speaking(False)
                        session.interrupt_only()
                        logger.info("[%s] Manually stopped.", client_id)

                    elif event == "config_audio":
                        sr = payload.get("data", {}).get("sample_rate")
                        if sr:
                            session.input_sample_rate = int(sr)
                            logger.info("[%s] Sample rate: %s Hz", client_id, sr)

                except json.JSONDecodeError:
                    logger.warning("[%s] Invalid JSON.", client_id)

    except WebSocketDisconnect:
        logger.info("[WS] Disconnected: %s", client_id)
    except Exception as exc:
        logger.error("[WS] Error %s: %s", client_id, exc, exc_info=True)
    finally:
        if session:
            session.is_active = False
            session.interrupt_for_cleanup()
            session.set_ai_speaking(False)
            session.reset_audio_state()
            vad_pool.release(session.vad)
            session_manager.remove_session(client_id)
        logger.info("[WS] Cleaned up: %s", client_id)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await _websocket_endpoint(websocket)


@app.websocket("/ws/")
async def websocket_endpoint_slash(websocket: WebSocket):
    await _websocket_endpoint(websocket)


@app.get("/")
async def index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/{asset_path:path}")
async def frontend_asset(asset_path: str):
    asset = (FRONTEND_DIR / asset_path).resolve()
    if not asset.is_file() or FRONTEND_DIR.resolve() not in asset.parents:
        return FileResponse(FRONTEND_DIR / "index.html")
    return FileResponse(asset)


if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()

    logger.info("Starting on http://%s:%s", args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port)
