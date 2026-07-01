"""
Remote Silero VAD client backed by modules/silero_vad/server.py.

职责边界
--------
- 通过 WebSocket 调用远端 Silero VAD 服务
- 本地只维护轻量状态机与语音缓存，兼容原有 pipeline
- 不加载模型，不做 ASR

process() 返回值
----------------
  None        → 无事件
  [None]      → Barge-in（AI 说话时用户开口）
  np.ndarray  → 完整语音段 PCM（float32, 16kHz，已去尾部静音）
"""

from __future__ import annotations

import base64
import json
import logging
import socket
import uuid
from typing import Callable, List, Optional

import numpy as np
import websocket

from config.runtime import get_value, get_ws_url

logger = logging.getLogger(__name__)


def get_silero_vad_server_url() -> str:
    return get_ws_url("vad", str(get_value("vad.turn_path", "/turn")))


class TurnTaking:
    """
    基于远端 Silero VAD 服务的端点检测，兼容原有 Pool / 回调接口。

    外部调用：
        result = vad.process(audio_chunk)   # 每帧调用
        vad.reset()                         # 归还 Pool 前调用
    """

    _ST_SILENCE = "silence"
    _ST_SPEECH_START = "speech_start"
    _ST_SPEECH = "speech"
    _ST_SPEECH_END = "speech_end"
    _ACTIVE_STATES = {_ST_SPEECH_START, _ST_SPEECH, _ST_SPEECH_END}

    def __init__(
        self,
        status_callback: Optional[Callable] = None,
        transcription_callback: Optional[Callable] = None,
        circle_callback: Optional[Callable] = None,
        server_url: str = get_silero_vad_server_url(),
        client_id: Optional[str] = None,
        timeout: float = 0.05,
        sampling_rate: int = 16000,
    ):
        self.status_callback = status_callback
        self.transcription_callback = transcription_callback
        self.circle_callback = circle_callback
        self.server_url = server_url
        self.timeout = timeout
        self._sr = sampling_rate

        self.client_id = client_id or uuid.uuid4().hex
        self.ws = None

        self._state = self._ST_SILENCE
        self._speech_buf: List[np.ndarray] = []
        self._speech_samp = 0
        self._silence_samp = 0

        self._last_status = None
        self._last_circle_status = None

        self.is_bot_speaking = False

    def connect(self):
        if self.ws:
            try:
                self.ws.close()
            except Exception:
                pass

        self.ws = websocket.create_connection(self.server_url, timeout=self.timeout)
        self.ws.settimeout(self.timeout)

    def reset(self, client_id=None):
        if self.ws:
            try:
                self.ws.send(
                    json.dumps(
                        {
                            "type": "reset",
                            "session_id": self.client_id,
                        }
                    )
                )
                try:
                    self.ws.recv()
                except Exception:
                    pass
            except Exception:
                pass

            try:
                self.ws.close()
            except Exception:
                pass

        self.client_id = client_id or uuid.uuid4().hex
        self.ws = None
        self._state = self._ST_SILENCE
        self._speech_buf = []
        self._speech_samp = 0
        self._silence_samp = 0
        self._last_status = None
        self._last_circle_status = None
        self.is_bot_speaking = False
        self.status_callback = None
        self.transcription_callback = None
        self.circle_callback = None

    def process(self, audio_chunk: np.ndarray) -> Optional[object]:
        if audio_chunk is None:
            return None

        audio_chunk = np.asarray(audio_chunk, dtype=np.float32)
        prev_state = self._state

        # 此前为活跃状态则继续缓存，直到收到事件更新状态或超时
        if prev_state in self._ACTIVE_STATES:
            self._append_frame(audio_chunk, prev_state)

        payload = {
            "type": "audio",
            "session_id": self.client_id,
            "audio": base64.b64encode(audio_chunk.tobytes()).decode(),
        }

        # 发送音频并等待事件响应，更新状态机
        # 由于后端只有在状态切换时才会返回事件
        #   因此如果用户持续说话或持续静音，会一直为None, 因为触发timeout而不是事件返回
        #   保持原状态继续缓存，直到状态切换时才会收到事件更新状态并处理
        # 如果超时未收到事件，保持原状态继续缓存，等待下一帧触发事件更新
        event = self._send_and_receive(payload)
        if event is None:
            return None

        return self._handle_event(event, audio_chunk, prev_state)

    def _send_and_receive(self, payload: dict) -> Optional[dict]:
        if self.ws is None:
            self.connect()

        try:
            self.ws.send(json.dumps(payload))
            return self._recv_event()
        except Exception:
            self.connect()
            self.ws.send(json.dumps(payload))
            return self._recv_event()

    def _recv_event(self) -> Optional[dict]:
        try:
            raw = self.ws.recv()
        except websocket.WebSocketTimeoutException:
            return None
        except socket.timeout:
            return None

        if not raw:
            return None

        data = json.loads(raw)
        if data.get("type") != "vad_event":
            return None
        return data

    def _append_frame(self, frame: np.ndarray, state: str):
        self._speech_buf.append(np.copy(frame))
        self._speech_samp += len(frame)
        if state == self._ST_SPEECH_END:
            self._silence_samp += len(frame)
        else:
            self._silence_samp = 0

    def _handle_event(
        self, event: dict, audio_chunk: np.ndarray, prev_state: str
    ) -> Optional[object]:
        state = event.get("state", self._ST_SILENCE)
        prob = float(event.get("speech_prob", 0.0))

        self._state = state
        # 状态流转：SILENCE → SPEECH_START → SPEECH → SPEECH_END → SILENCE
        if state == self._ST_SPEECH_START:
            # 从静音切到说话，开始新段落缓存
            # 帧序列：
                # 帧1(静音) → 帧2(静音) → 帧3(用户开口!) → 收到 SPEECH_START 事件
                # 此时：
                # prev_state = SILENCE
                # state      = SPEECH_START
                # 动作：把帧3存入 speech_buf，触发 circle_callback("SPEAKING")
                # 返回：None（还没说完，不能交给 ASR）
            if prev_state == self._ST_SILENCE:
                self._speech_buf = [np.copy(audio_chunk)] # 清空旧缓存，开始新段落
                self._speech_samp = len(audio_chunk)
                self._silence_samp = 0

            self._cb_speech_start(prob) # 触发 circle_callback("SPEAKING")
            if self.is_bot_speaking:
                logger.info("[VAD] Barge-in detected.")
                return [None]   # ← 特殊信号：打断 AI
            return None

        if state == self._ST_SPEECH:
            # 防御：万一跳过了 SPEECH_START 直接到 SPEECH，也当作开口处理
            if prev_state == self._ST_SILENCE and not self._speech_buf:
                self._speech_buf = [np.copy(audio_chunk)]
                self._speech_samp = len(audio_chunk)
                self._silence_samp = 0

            # 1. 具体例子（正常情况）：帧3(SPEECH_START) → 帧4~帧10(用户持续说话) → 收到 SPEECH 事件
            #     此时：
            #     prev_state = SPEECH_START
            #     state      = SPEECH
            #     动作：触发 status_callback，继续缓存帧（在 process() 开头的 _append_frame 里）
            #     返回：None
            # 2. 具体例子（Barge-in，AI 正在说话时用户插话）：AI 正在播放 TTS...
                # is_bot_speaking = True

                # 用户突然说话 → 收到 SPEECH 事件

                # 动作：return [None]   ← 这是约定的"打断信号"
                # pipeline 收到 [None] 后会停止 AI 播放
            self._cb_speech_confirmed(prob)
            if self.is_bot_speaking:
                logger.info("[VAD] Barge-in detected.")
                return [None]   # ← 特殊信号：打断 AI
            return None

        if state == self._ST_SPEECH_END:
            # 防御：极端情况，直接从静音跳到 SPEECH_END
            if prev_state == self._ST_SILENCE:
                self._speech_buf = [np.copy(audio_chunk)]
                self._speech_samp = len(audio_chunk)
            self._silence_samp = max(self._silence_samp, len(audio_chunk))
            return None

        # VAD 确认用户彻底停止说话，触发最终处理
        # 用户说完"今天天气怎么样" → 停止说话超过阈值时间
        # 帧15(SPEECH_END) → 帧16~18(持续静音) → 收到 SILENCE 事件
        # 此时：
        # prev_state = SPEECH_END
        # state      = SILENCE
        # 动作：调用 _finalize()
        #     1. 拼接 speech_buf 中所有帧
        #     2. 裁剪掉尾部 silence_samp 个采样点
        #     3. 清空所有缓存
        #     4. 触发 circle_callback("LISTENING")
        # 返回：np.ndarray  ← 完整的语音 PCM，交给 ASR
        if state == self._ST_SILENCE and prev_state != self._ST_SILENCE:
            return self._finalize()

        return None

    def _finalize(self) -> np.ndarray:
        if not self._speech_buf:
            self._state = self._ST_SILENCE
            self._silence_samp = 0
            return np.array([], dtype=np.float32)

        segment = np.concatenate(self._speech_buf)
        trim_end = max(0, len(segment) - self._silence_samp)
        segment = segment[:trim_end]

        self._state = self._ST_SILENCE
        self._speech_buf = []
        self._speech_samp = 0
        self._silence_samp = 0

        self._cb_speech_end()
        logger.info("[VAD] Segment: %.2fs", len(segment) / self._sr)
        return segment

    def _emit_status(self, state: str, message: str, force: bool = False):
        if not self.status_callback:
            return
        payload = (state, message)
        if not force and self._last_status == payload:
            return
        self._last_status = payload
        try:
            self.status_callback(state, message)
        except Exception as exc:
            logger.warning("[VAD] status callback failed: %s", exc)

    def _emit_circle_status(self, status: str, force: bool = False):
        if not self.circle_callback:
            return
        if not force and self._last_circle_status == status:
            return
        self._last_circle_status = status
        try:
            self.circle_callback(status)
        except Exception as exc:
            logger.warning("[VAD] circle callback failed: %s", exc)

    def _cb_speech_start(self, prob: float):
        self._emit_circle_status("SPEAKING")
        self._emit_status("speech_start", f"prob={prob:.3f}")

    def _cb_speech_confirmed(self, prob: float):
        self._emit_status("speech", f"prob={prob:.3f}")

    def _cb_speech_end(self):
        self._emit_circle_status("LISTENING")
        self._emit_status("silence", "utterance complete")
