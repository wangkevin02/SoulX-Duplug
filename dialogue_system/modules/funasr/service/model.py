"""Model loading for the ASR service."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import yaml
from funasr import AutoModel


@dataclass
class ASRConfig:
    model: str = "paraformer-zh-streaming"
    chunk_size: list[int] = field(default_factory=lambda: [0, 10, 5])
    encoder_lookback: int = 4
    decoder_lookback: int = 1
    sample_rate: int = 16000


@dataclass
class ServiceConfig:
    mode: str = "asr"
    asr: ASRConfig = field(default_factory=ASRConfig)


@dataclass
class LoadedModel:
    mode: str
    model: AutoModel
    config: ServiceConfig


def load_model(config_path: Optional[str] = None) -> LoadedModel:
    cfg = _read_config(config_path)
    print(f"[Model] mode=asr loading '{cfg.asr.model}' ...")
    model = AutoModel(model=cfg.asr.model)
    print("[Model] ASR ready.")
    return LoadedModel(mode="asr", model=model, config=cfg)


def _read_config(config_path: Optional[str]) -> ServiceConfig:
    raw: dict = {}
    if config_path and os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as file:
            raw = yaml.safe_load(file) or {}

    cfg = ServiceConfig()
    cfg.mode = raw.get("mode", cfg.mode)

    asr_raw = raw.get("asr", {})
    cfg.asr = ASRConfig(
        model=asr_raw.get("model", cfg.asr.model),
        chunk_size=asr_raw.get("chunk_size", cfg.asr.chunk_size),
        encoder_lookback=asr_raw.get("encoder_lookback", cfg.asr.encoder_lookback),
        decoder_lookback=asr_raw.get("decoder_lookback", cfg.asr.decoder_lookback),
        sample_rate=asr_raw.get("sample_rate", cfg.asr.sample_rate),
    )

    if cfg.mode != "asr":
        raise ValueError(f"funasr service only supports mode='asr', got '{cfg.mode}'")

    return cfg
