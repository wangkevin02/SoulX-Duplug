"""VAD-only engine based on FunASR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from service.model import LoadedModel


@dataclass
class VADEvent:
    type: Literal["start", "end"]
    ts_ms: float


class VADEngine:
    def __init__(self, loaded: LoadedModel):
        assert loaded.mode == "vad", "VADEngine requires mode='vad'"

        self._model = loaded.model
        self._cfg = loaded.config.vad
        self._cache: dict = {}
        self._chunk_samples = int(self._cfg.chunk_size * self._cfg.sample_rate / 1000)
        self._buf = np.array([], dtype=np.float32)

    def feed(self, audio: np.ndarray, is_final: bool = False) -> list[VADEvent]:
        self._buf = np.concatenate([self._buf, audio.astype(np.float32)])
        events: list[VADEvent] = []

        while len(self._buf) >= self._chunk_samples or (is_final and len(self._buf) > 0):
            if len(self._buf) >= self._chunk_samples:
                chunk = self._buf[: self._chunk_samples]
                self._buf = self._buf[self._chunk_samples :]
                chunk_is_final = False
            else:
                chunk = self._buf
                self._buf = np.array([], dtype=np.float32)
                chunk_is_final = is_final

            events.extend(self._run_vad(chunk, chunk_is_final))

        return events

    def reset(self):
        self._cache = {}
        self._buf = np.array([], dtype=np.float32)

    def _run_vad(self, chunk: np.ndarray, is_final: bool) -> list[VADEvent]:
        result = self._model.generate(
            input=chunk,
            cache=self._cache,
            is_final=is_final,
            chunk_size=self._cfg.chunk_size,
        )

        events: list[VADEvent] = []
        if not result or not result[0].get("value"):
            return events

        for beg_ms, end_ms in result[0]["value"]:
            if beg_ms != -1:
                events.append(VADEvent(type="start", ts_ms=float(beg_ms)))
            if end_ms != -1:
                events.append(VADEvent(type="end", ts_ms=float(end_ms)))

        return events
