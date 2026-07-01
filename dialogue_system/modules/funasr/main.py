"""FastAPI entrypoint for the standalone FunASR streaming ASR service."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from service.asr_session import ASRSession
from service.model import load_model

SESSION_TTL_SEC = 60
GC_INTERVAL_SEC = 10

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_HTML = BASE_DIR / "assets" / "index.html"
CONFIG_PATH = BASE_DIR / "config" / "config.yaml"
sessions: dict[str, ASRSession] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[Service] Loading ASR model ...")
    loaded = load_model(str(CONFIG_PATH))
    app.state.loaded = loaded
    print("[Service] Ready mode=asr")

    gc_task = asyncio.create_task(_gc_loop())
    yield
    gc_task.cancel()
    print("[Service] Shutdown.")


app = FastAPI(title="FunASR Service", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if (BASE_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=BASE_DIR / "assets"), name="assets")


@app.get("/", response_class=HTMLResponse)
async def index():
    if FRONTEND_HTML.exists():
        return FileResponse(FRONTEND_HTML)
    return HTMLResponse("<h1>FunASR Service</h1><p>No frontend found.</p>", status_code=404)


@app.get("/health")
async def health():
    return {"status": "ok", "mode": "asr", "active_sessions": len(sessions)}


async def _gc_loop():
    while True:
        now = time.time()
        expired = [sid for sid, session in sessions.items() if now - session.last_active_ts > SESSION_TTL_SEC]
        for sid in expired:
            print(f"[GC] removing session {sid}")
            del sessions[sid]
        await asyncio.sleep(GC_INTERVAL_SEC)


async def _send(ws: WebSocket, payload: dict):
    await ws.send_text(json.dumps(payload, ensure_ascii=False))


async def _send_error(ws: WebSocket, msg: str):
    await _send(ws, {"type": "error", "message": msg})


def _decode_audio(b64: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64), dtype=np.float32)


@app.websocket("/asr")
async def asr_ws(ws: WebSocket):
    await ws.accept()
    loaded = ws.app.state.loaded
    print("[ASR] client connected")

    try:
        while True:
            data = json.loads(await ws.receive_text())
            session_id = data.get("session_id")

            if not session_id:
                await _send_error(ws, "missing session_id")
                continue

            if data.get("type") == "reset":
                if session_id in sessions:
                    sessions[session_id].reset()
                await _send(ws, {"type": "reset_ack", "session_id": session_id})
                continue

            if data.get("type") != "audio":
                continue

            if session_id not in sessions:
                sessions[session_id] = ASRSession(loaded)
                print(f"[ASR] new session {session_id}")

            session = sessions[session_id]
            session.touch()

            try:
                audio = _decode_audio(data["audio"])
            except Exception as exc:
                await _send_error(ws, f"audio decode error: {exc}")
                continue

            is_final = bool(data.get("is_final", False))
            results = session.feed_audio(audio, is_final=is_final)

            for result in results:
                await _send(
                    ws,
                    {
                        "type": "asr_result",
                        "session_id": session_id,
                        "text": result.text,
                        "is_final": result.is_final,
                        "ts": time.time(),
                    },
                )
    except WebSocketDisconnect:
        print("[ASR] client disconnected")
    except Exception as exc:
        print(f"[ASR] error: {exc}")
        try:
            await ws.close()
        except Exception:
            pass
