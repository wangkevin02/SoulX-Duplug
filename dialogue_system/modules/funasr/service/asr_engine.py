"""ASR-only streaming engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from service.model import LoadedModel


@dataclass
class ASRResult:
    text: str
    is_final: bool


class ASREngine:
    def __init__(self, loaded: LoadedModel):
        assert loaded.mode == "asr", "ASREngine requires mode='asr'"

        self._model = loaded.model
        self._cfg = loaded.config.asr
        self._chunk_samples = self._cfg.chunk_size[1] * 960
        self._cache: dict = {}
        self._buf = np.array([], dtype=np.float32)

    def feed(self, audio: np.ndarray, is_final: bool = False) -> list[ASRResult]:
        self._buf = np.concatenate([self._buf, audio.astype(np.float32)])
        results: list[ASRResult] = []

        while len(self._buf) >= self._chunk_samples or (is_final and len(self._buf) > 0):
            if len(self._buf) >= self._chunk_samples:
                chunk = self._buf[: self._chunk_samples]
                self._buf = self._buf[self._chunk_samples :]
                chunk_is_final = False
            else:
                chunk = self._buf
                self._buf = np.array([], dtype=np.float32)
                chunk_is_final = is_final

            text = self._run_asr(chunk, chunk_is_final)
            if text:
                results.append(ASRResult(text=text, is_final=chunk_is_final))

        return results

    def reset(self):
        self._cache = {}
        self._buf = np.array([], dtype=np.float32)

    def _run_asr(self, chunk: np.ndarray, is_final: bool) -> str:
        result = self._model.generate(
            input=chunk,
            cache=self._cache,
            is_final=is_final,
            chunk_size=self._cfg.chunk_size,
            encoder_chunk_look_back=self._cfg.encoder_lookback,
            decoder_chunk_look_back=self._cfg.decoder_lookback,
        )
        if result and result[0].get("text"):
            return result[0]["text"]
        return ""
