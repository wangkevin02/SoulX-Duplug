"""Model loading for the FunASR VAD service."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import yaml
from funasr import AutoModel


@dataclass
class VADConfig:
    model: str = "fsmn-vad"
    chunk_size: int = 200
    sample_rate: int = 16000


@dataclass
class ServiceConfig:
    mode: str = "vad"
    vad: VADConfig = field(default_factory=VADConfig)


@dataclass
class LoadedModel:
    mode: str
    model: AutoModel
    config: ServiceConfig


def load_model(config_path: Optional[str] = None) -> LoadedModel:
    cfg = _read_config(config_path)
    print(f"[Model] mode=vad loading '{cfg.vad.model}' ...")
    model = AutoModel(model=cfg.vad.model)
    print("[Model] VAD ready.")
    return LoadedModel(mode="vad", model=model, config=cfg)


def _read_config(config_path: Optional[str]) -> ServiceConfig:
    raw: dict = {}
    if config_path and os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as file:
            raw = yaml.safe_load(file) or {}

    cfg = ServiceConfig()
    cfg.mode = raw.get("mode", cfg.mode)

    vad_raw = raw.get("vad", {})
    cfg.vad = VADConfig(
        model=vad_raw.get("model", cfg.vad.model),
        chunk_size=vad_raw.get("chunk_size", cfg.vad.chunk_size),
        sample_rate=vad_raw.get("sample_rate", cfg.vad.sample_rate),
    )

    if cfg.mode != "vad":
        raise ValueError(f"funvad service only supports mode='vad', got '{cfg.mode}'")

    return cfg
