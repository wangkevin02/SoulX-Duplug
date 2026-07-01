from __future__ import annotations

import time

import numpy as np

from service.asr_engine import ASREngine, ASRResult
from service.model import LoadedModel


class ASRSession:
    def __init__(self, loaded: LoadedModel):
        self.engine = ASREngine(loaded)
        self.last_active_ts = time.time()

    def touch(self):
        self.last_active_ts = time.time()

    def reset(self):
        self.engine.reset()

    def feed_audio(self, audio: np.ndarray, is_final: bool = False) -> list[ASRResult]:
        return self.engine.feed(audio, is_final=is_final)
