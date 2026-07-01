import time
import numpy as np
import torch
from typing import Optional, Dict, Any
from .model import VADModel


class VADEngine:
    """
    逐帧推理 Silero VAD，维护语音/静音状态机。

    状态说明
    --------
    speech_start  : 检测到语音起始
    speech        : 持续语音中
    speech_end    : 语音结束（静音超过阈值）
    silence       : 静音中
    """

    def __init__(self, vad_model: VADModel):
        self.model = vad_model.model
        self.cfg = vad_model.config

        # 状态机
        self._state: str = "silence"          # 当前状态
        self._speech_start_ts: float = 0.0    # 语音起始时间戳
        self._silence_start_ts: float = 0.0   # 静音起始时间戳
        self._speech_prob: float = 0.0        # 最新帧概率

        # 累积样本缓冲（不足一个 window 时暂存）
        self._buffer: np.ndarray = np.array([], dtype=np.float32)

        # silero 内部隐状态（每个 session 独立）
        self.model.reset_states()

        # 时间计数（样本数 → 毫秒）
        self._processed_samples: int = 0

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def feed(self, audio: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        输入一段 float32 PCM（任意长度），返回状态变化事件或 None。

        返回格式
        --------
        {
            "state": "speech_start" | "speech" | "speech_end" | "silence",
            "speech_prob": float,       # 当前帧概率
            "duration_ms": float,       # 当前语音/静音持续时长
        }
        """
        self._buffer = np.concatenate([self._buffer, audio])

        event = None
        win = self.cfg.window_size_samples

        # 按 window_size 逐帧处理
        while len(self._buffer) >= win:
            frame = self._buffer[:win]
            self._buffer = self._buffer[win:]
            event = self._process_frame(frame)  # 取最后一帧事件

        return event

    def reset(self):
        """重置引擎状态（新会话或长时间静音后）"""
        self.model.reset_states()
        self._state = "silence"
        self._buffer = np.array([], dtype=np.float32)
        self._processed_samples = 0

    # ------------------------------------------------------------------
    # 内部逻辑
    # ------------------------------------------------------------------

    def _process_frame(self, frame: np.ndarray) -> Optional[Dict[str, Any]]:
        tensor = torch.from_numpy(frame).unsqueeze(0)  # (1, T)

        with torch.no_grad():
            prob: float = self.model(tensor, self.cfg.sampling_rate).item()

        self._speech_prob = prob
        self._processed_samples += len(frame)
        now_ms = self._processed_samples / self.cfg.sampling_rate * 1000

        is_speech = prob >= self.cfg.threshold

        return self._update_state(is_speech, now_ms)

    def _update_state(self, is_speech: bool, now_ms: float) -> Dict[str, Any]:
        min_speech = self.cfg.min_speech_ms
        min_silence = self.cfg.min_silence_ms

        prev_state = self._state

        if self._state == "silence":
            if is_speech:
                self._state = "speech_start"
                self._speech_start_ts = now_ms

        elif self._state == "speech_start":
            if is_speech:
                # 持续语音超过最短语音段 → 确认为语音
                if now_ms - self._speech_start_ts >= min_speech:
                    self._state = "speech"
            else:
                # 太短，视为噪声，回到静音
                self._state = "silence"

        elif self._state == "speech":
            if not is_speech:
                self._state = "speech_end"
                self._silence_start_ts = now_ms

        elif self._state == "speech_end":
            if is_speech:
                # 静音太短，继续语音
                self._state = "speech"
            else:
                if now_ms - self._silence_start_ts >= min_silence:
                    self._state = "silence"

        # 计算持续时长
        if self._state in ("speech_start", "speech", "speech_end"):
            duration_ms = now_ms - self._speech_start_ts
        else:
            duration_ms = now_ms - self._silence_start_ts if self._silence_start_ts else 0.0

        return {
            "state": self._state,
            "prev_state": prev_state,
            "speech_prob": round(self._speech_prob, 4),
            "duration_ms": round(duration_ms, 1),
        }
