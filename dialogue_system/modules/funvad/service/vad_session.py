from __future__ import annotations

import time

import numpy as np

from service.model import LoadedModel
from service.vad_engine import VADEngine, VADEvent


class VADSession:
    def __init__(self, loaded: LoadedModel):
        self.engine = VADEngine(loaded)
        self.last_active_ts = time.time()

    def touch(self):
        self.last_active_ts = time.time()

    def reset(self):
        self.engine.reset()

    def feed_audio(self, audio: np.ndarray, is_final: bool = False) -> list[VADEvent]:
        return self.engine.feed(audio, is_final=is_final)
