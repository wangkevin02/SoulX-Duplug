import base64
import json
import uuid
from typing import Callable, Optional

import numpy as np
import websocket
from config.runtime import get_funasr_server_url


class FunASRClient:
    """Synchronous websocket client for the standalone FunASR ASR service."""

    def __init__(
        self,
        transcription_callback: Optional[Callable[[str], None]] = None,
        status_callback: Optional[Callable[[str, str], None]] = None,
        server_url: str = get_funasr_server_url(),
        client_id: Optional[str] = None,
        timeout: float = 0.2,
    ):
        self.client_id = client_id or uuid.uuid4().hex
        self.server_url = server_url
        self.timeout = timeout
        self.transcription_callback = transcription_callback
        self.status_callback = status_callback
        self.ws = None
        self._last_text = None

    def connect(self):
        if self.ws:
            try:
                self.ws.close()
            except Exception:
                pass
        self.ws = websocket.create_connection(self.server_url)
        self.ws.settimeout(self.timeout)

    def close(self):
        if self.ws:
            self.ws.close()
            self.ws = None

    def reset(self, client_id: Optional[str] = None):
        old_client_id = self.client_id
        self.client_id = client_id or self.client_id
        if not self.ws:
            self.connect()
            return
        self.ws.send(json.dumps({"type": "reset", "session_id": old_client_id}))
        if client_id and client_id != old_client_id:
            self.client_id = client_id

    def process(self, audio_chunk: np.ndarray, is_final: bool = False) -> list[dict]:
        if audio_chunk is None:
            return []
        if self.ws is None:
            self.connect()

        payload = {
            "type": "audio",
            "session_id": self.client_id,
            "audio": base64.b64encode(np.asarray(audio_chunk, dtype=np.float32).tobytes()).decode(),
            "is_final": is_final,
        }

        try:
            self.ws.send(json.dumps(payload))
        except Exception:
            self.connect()
            self.ws.send(json.dumps(payload))

        return self._drain_messages()

    def _drain_messages(self) -> list[dict]:
        messages: list[dict] = []
        while True:
            try:
                raw = self.ws.recv()
            except websocket.WebSocketTimeoutException:
                break
            except Exception:
                self.connect()
                break

            data = json.loads(raw)
            messages.append(data)
            self._handle_message(data)
        return messages

    def _handle_message(self, data: dict):
        if data.get("type") == "asr_result":
            text = data.get("text", "").strip()
            if text and text != self._last_text and self.transcription_callback:
                self._last_text = text
                self.transcription_callback(text)
            if self.status_callback:
                state = "final" if data.get("is_final") else "partial"
                self.status_callback(state, text)
        elif data.get("type") == "error" and self.status_callback:
            self.status_callback("error", data.get("message", "unknown error"))
