import base64
import json
import uuid
from typing import Callable, Optional

import numpy as np
import websocket
from config.runtime import get_funvad_server_url


class FunVADClient:
    """Synchronous websocket client for the standalone FunASR VAD service."""

    def __init__(
        self,
        status_callback: Optional[Callable[[str, str], None]] = None,
        event_callback: Optional[Callable[[dict], None]] = None,
        circle_callback: Optional[Callable[[str], None]] = None,
        server_url: str = get_funvad_server_url(),
        client_id: Optional[str] = None,
        timeout: float = 0.2,
    ):
        self.client_id = client_id or uuid.uuid4().hex
        self.server_url = server_url
        self.timeout = timeout
        self.status_callback = status_callback
        self.event_callback = event_callback
        self.circle_callback = circle_callback
        self.ws = None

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
        if data.get("type") == "vad_event":
            event = data.get("event", "")
            ts_ms = data.get("ts_ms", 0.0)
            if self.event_callback:
                self.event_callback(data)
            if self.circle_callback:
                self.circle_callback("SPEAKING" if event == "start" else "LISTENING")
            if self.status_callback:
                if event == "start":
                    self.status_callback("speech_start", f"speech started at {ts_ms:.1f} ms")
                elif event == "end":
                    self.status_callback("speech_end", f"speech ended at {ts_ms:.1f} ms")
        elif data.get("type") == "error" and self.status_callback:
            self.status_callback("error", data.get("message", "unknown error"))
