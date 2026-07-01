import yaml
import torch
from dataclasses import dataclass


@dataclass
class VADConfig:
    threshold: float = 0.5
    sampling_rate: int = 16000
    min_speech_ms: int = 250
    min_silence_ms: int = 100
    window_size_samples: int = 512


@dataclass
class VADModel:
    model: torch.nn.Module
    config: VADConfig


def load_vad_model(config_path: str) -> VADModel:
    """加载 Silero VAD 模型"""
    # 读取配置
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    vad_cfg = raw.get("vad", {})
    config = VADConfig(
        threshold=vad_cfg.get("threshold", 0.5),
        sampling_rate=vad_cfg.get("sampling_rate", 16000),
        min_speech_ms=vad_cfg.get("min_speech_ms", 250),
        min_silence_ms=vad_cfg.get("min_silence_ms", 100),
        window_size_samples=vad_cfg.get("window_size_samples", 512),
    )

    # 加载 silero-vad（本地缓存 or 自动下载）
    model, _ = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        onnx=False,
    )
    model.eval()

    print(f"[VAD] model loaded | threshold={config.threshold} | sr={config.sampling_rate}")
    return VADModel(model=model, config=config)
