"""
┌─────────────────────────────────────────────────────────────────┐
│  后端 vad_event 返回结构                                         │
├──────────────┬──────────────┬──────────────────────────────────┤
│  字段         │  类型        │  说明                             │
├──────────────┼──────────────┼──────────────────────────────────┤
│  type        │  string      │  固定 "vad_event"                 │
│  session_id  │  string      │  会话 ID                          │
│  state       │  string      │  当前状态（见下表）               │
│  prev_state  │  string      │  上一状态                         │
│  speech_prob │  float       │  当前帧语音概率 0.0 ~ 1.0         │
│  duration_ms │  float       │  当前状态持续时长（毫秒）         │
│  ts          │  float       │  服务器 Unix 时间戳               │
└──────────────┴──────────────┴──────────────────────────────────┘

状态流转
  silence ──→ speech_start ──→ speech ──→ speech_end ──→ silence
                  ↑ 检测到语音       ↑ 超过min_speech_ms  ↑ 静音超过min_silence_ms

"""


import os
import base64
import json
import time
import asyncio
from typing import Dict
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager

from service.engine import VADEngine
from service.session import VADSession
from service.model import load_vad_model


# ── 常量 ──────────────────────────────────────────────────────────────
SESSION_TTL_SEC = 60
GC_INTERVAL_SEC = 10

sessions: Dict[str, VADSession] = {}
BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config" / "config.yaml"


# ── 生命周期 ──────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[VAD] loading silero-vad model ...")
    app.state.vad_model = load_vad_model(str(CONFIG_PATH))
    print("[VAD] model ready")

    gc_task = asyncio.create_task(session_gc_loop())
    yield
    gc_task.cancel()
    print("[VAD] shutdown")


# ── App ───────────────────────────────────────────────────────────────
app = FastAPI(title="Silero-VAD Service", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
async def health():
    return {"status": "ok", "sessions": len(sessions)}


# ── GC ────────────────────────────────────────────────────────────────
async def session_gc_loop():
    while True:
        now = time.time()
        expired = [
            sid for sid, sess in sessions.items()
            if now - sess.last_active_ts > SESSION_TTL_SEC
        ]
        for sid in expired:
            print(f"[VAD] GC session {sid}")
            del sessions[sid]
        await asyncio.sleep(GC_INTERVAL_SEC)


# ── WebSocket ─────────────────────────────────────────────────────────
@app.websocket("/turn")
async def vad_ws(ws: WebSocket):
    await ws.accept()
    print("[VAD] client connected")

    try:
        while True:
            raw = await ws.receive_text()
            data = json.loads(raw)

            # ── 协议过滤 ──────────────────────────────────────────────
            msg_type = data.get("type")

            # 重置指令
            if msg_type == "reset":
                sid = data.get("session_id", "")
                if sid in sessions:
                    sessions[sid].engine.reset()
                    print(f"[VAD] session {sid} reset")
                await ws.send_text(json.dumps({"type": "reset_ack", "session_id": sid}))
                continue

            if msg_type != "audio":
                continue

            # ── 会话管理 ──────────────────────────────────────────────
            session_id = data.get("session_id", "default")

            if session_id not in sessions:
                engine = VADEngine(vad_model=ws.app.state.vad_model)
                sessions[session_id] = VADSession(engine)
                print(f"[VAD] new session: {session_id}")

            session = sessions[session_id]
            session.touch()

            # ── 解码音频 ──────────────────────────────────────────────
            try:
                audio = np.frombuffer(
                    base64.b64decode(data["audio"]), dtype=np.float32
                )
            except Exception as e:
                print(f"[VAD] audio decode error: {e}")
                continue

            # ── 推理 ──────────────────────────────────────────────────
            event = session.feed_audio(audio)

            # 只在状态切换时推送，降低带宽
            if event is not None:
                prev_state = event["prev_state"]
                curr_state = event["state"]
                speech_prob = event["speech_prob"]
                duration_ms = event["duration_ms"]
                print(f"[VAD] session {session_id} event: {prev_state} → {curr_state} "
                      f"(prob={speech_prob:.2f}, dur={duration_ms:.0f}ms)")
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "vad_event",
                            "session_id": session_id,
                            "state": curr_state,
                            "prev_state": prev_state,
                            "speech_prob": speech_prob,
                            "duration_ms": duration_ms,
                            "ts": time.time(),
                        },
                        ensure_ascii=False,
                    )
                )

    except WebSocketDisconnect:
        print("[VAD] client disconnected")
    except Exception as e:
        print(f"[VAD] error: {e}")
        await ws.close()
