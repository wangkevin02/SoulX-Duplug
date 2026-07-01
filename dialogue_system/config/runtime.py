from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any


CONFIG_DIR = Path(__file__).resolve().parent
CONFIG_PATH = CONFIG_DIR / "services.json"


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def _root_dir() -> Path:
    return CONFIG_DIR.parent


def _resolve_path(path_value: str | None) -> str | None:
    if not path_value:
        return path_value
    path = Path(path_value)
    if path.is_absolute():
        return str(path)
    return str((_root_dir() / path).resolve())


def _get_by_path(data: dict[str, Any], dotted_key: str) -> Any:
    current: Any = data
    for part in dotted_key.split("."):
        current = current[part]
    return current


def get_value(dotted_key: str, default: Any = None) -> Any:
    env_key = "DIALOGUE_SYSTEM_" + dotted_key.upper().replace(".", "_")
    if env_key in os.environ:
        return os.environ[env_key]
    try:
        return _get_by_path(load_config(), dotted_key)
    except KeyError:
        return default


def get_bind_host() -> str:
    return str(get_value("network.bind_host", "0.0.0.0"))


def get_client_host() -> str:
    return str(get_value("network.client_host", "localhost"))


def get_service_port(service: str) -> int:
    return int(get_value(f"{service}.port"))


def get_tts_backend() -> str:
    return str(get_value("tts.backend", "cosyvoice"))


def get_tts_service_name() -> str:
    backend = get_tts_backend()
    if backend == "index_tts":
        return "tts.index_tts"
    if backend == "cosyvoice":
        return "tts.cosyvoice"
    raise ValueError(f"Unsupported tts backend: {backend}")


def get_http_url(service: str, path: str = "") -> str:
    host = get_client_host()
    port = int(get_value(f"{service}.port"))
    if path and not path.startswith("/"):
        path = "/" + path
    return f"http://{host}:{port}{path}"


def get_ws_url(service: str, path: str = "") -> str:
    host = get_client_host()
    port = int(get_value(f"{service}.port"))
    if path and not path.startswith("/"):
        path = "/" + path
    return f"ws://{host}:{port}{path}"


def get_llm_chat_url() -> str:
    return get_http_url("llm", str(get_value("llm.chat_path", "/chat")))


def get_llm_chat_indextts_url() -> str:
    return get_http_url("llm", str(get_value("llm.chat_indextts_path", "/chat_indextts")))


def get_llm_chat_cosyvoice_url() -> str:
    return get_http_url("llm", str(get_value("llm.chat_cosyvoice_path", "/chat_cosyvoice")))


def get_vllm_base_url() -> str:
    return get_http_url("vllm", "/v1")


def get_omni_base_url() -> str:
    return get_http_url("omni", "/v1")


def get_index_tts_api_url(stream: bool = False) -> str:
    path_key = "tts.index_tts.stream_api_path" if stream else "tts.index_tts.api_path"
    return get_http_url("tts.index_tts", str(get_value(path_key)))


def get_funasr_server_url() -> str:
    return get_ws_url("vad", str(get_value("vad.asr_path", "/asr")))


def get_funvad_server_url() -> str:
    return get_ws_url("funvad", str(get_value("vad.vad_path", "/vad")))


def get_turn_server_url() -> str:
    return get_ws_url("vad", str(get_value("vad.turn_path", "/turn")))


def get_cosyvoice_host_port() -> tuple[str, int]:
    return get_client_host(), int(get_value("tts.cosyvoice.port"))


def get_model_path(dotted_key: str) -> str | None:
    return _resolve_path(get_value(dotted_key))


def get_deploy_type() -> str:
    return get_value("deploy_type", "debug")
