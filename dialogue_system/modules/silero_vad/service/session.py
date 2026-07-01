import time
from typing import Optional, Dict, Any
from .engine import VADEngine


class VADSession:
    """单用户 VAD 会话，封装 Engine + 活跃时间戳"""

    def __init__(self, engine: VADEngine):
        self.engine = engine
        self.last_active_ts: float = time.time()

        # 统计
        self.total_speech_ms: float = 0.0
        self.segment_count: int = 0
        self._in_speech: bool = False

    def touch(self):
        self.last_active_ts = time.time()

    def feed_audio(self, audio) -> Optional[Dict[str, Any]]:
        """
        喂入音频，返回 VAD 事件（状态变化时）。
        只在状态发生变化时才向上层返回，减少无效推送。
        """
        result = self.engine.feed(audio)
        if result is None:
            return None

        state = result["state"]
        prev = result["prev_state"]

        # 统计语音段数
        if state == "speech" and not self._in_speech:
            self._in_speech = True
            self.segment_count += 1
        elif state == "silence" and self._in_speech:
            self._in_speech = False
            self.total_speech_ms += result["duration_ms"]

        # 仅在状态切换时上报
        if state != prev:
            return result

        return None
