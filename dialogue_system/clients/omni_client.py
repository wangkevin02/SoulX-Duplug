import re
import io
import os
import wave
import base64
import time
from itertools import groupby
from openai import OpenAI
import numpy as np
from config.runtime import get_omni_base_url, get_value


class QwenLLM_stream:
    """
    Qwen2.5-Omni client: accepts audio input directly,
    returns streaming text without a separate ASR step.
    """

    PUNCT = r"[.!?;:。！？；：\n]"
    MORE_PUNCT = r"[,.!?;:、，。！？；：\n]"
    MIN_LEN_FOR_SEG = 10
    MAX_BUFFER_LEN = 30
    MAX_BUFFER_SESSION = 5

    SYSTEM_PROMPT = """
        你是一个温柔自然的语音对话助手。
        你的名字叫小深，来自香港中文大学(深圳)，由李海洲与朱建团队开发。
        你通过语音与用户交流，请以自然、简短、口语化的方式回复。
        不要输出非口语化文本，比如说markdown语法、括号里的注释、代码块等。
        """

    def __init__(
        self,
        api_url: str = get_omni_base_url(),
        model: str = str(get_value("omni.model", "/data/models/Qwen2.5-Omni-3B")),
        api_key: str = str(get_value("omni.api_key", "token-abc123")),
    ):
        self.model = model
        self.client = OpenAI(
            base_url=api_url,
            api_key=api_key,
        )
        self.sessions = {}

    # ------------------------------------------------------------------ #
    #  Audio conversion (in-memory, no disk I/O)                          #
    # ------------------------------------------------------------------ #

    @staticmethod
    def pcm_to_data_uri(audio_np: np.ndarray, sample_rate: int) -> str:
        """
        Convert a float32 numpy PCM array directly to a base64 WAV data URI
        entirely in memory — no disk I/O required.

        Args:
            audio_np:    float32 array, values in [-1, 1]
            sample_rate: sample rate in Hz (e.g. 16000)

        Returns:
            data URI string: "data:audio/wav;base64,<b64>"
        """
        # float32 → int16
        pcm_int16 = (audio_np * 32767).clip(-32768, 32767).astype(np.int16)

        # Write WAV into an in-memory buffer
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)          # 16-bit
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_int16.tobytes())

        wav_bytes = buf.getvalue()
        b64 = base64.b64encode(wav_bytes).decode("utf-8")
        return f"data:audio/wav;base64,{b64}"

    # ------------------------------------------------------------------ #
    #  Session helpers                                                     #
    # ------------------------------------------------------------------ #

    def get_session(self, client_id: str):
        if client_id not in self.sessions:
            self.sessions[client_id] = []
        return self.sessions[client_id]

    def _merge_and_trim(self, client_id: str):
        """
        Merge consecutive same-role messages and keep only the last
        MAX_BUFFER_SESSION turns.
        """
        session = self.sessions[client_id]
        merged = []
        for role_key, group in groupby(session, key=lambda x: x["role"]):
            items = list(group)
            if role_key == "assistant":
                combined = "\n".join(
                    m["content"] if isinstance(m["content"], str) else ""
                    for m in items
                )
                merged.append({"role": "assistant", "content": combined})
            else:
                # user turns may contain audio content, keep each separately
                merged.extend(items)
        self.sessions[client_id] = merged[-self.MAX_BUFFER_SESSION:]

    def add_message(self, client_id: str, role: str, content: str):
        """Add a plain text message (used for assistant replies)."""
        session = self.get_session(client_id)
        session.append({"role": role, "content": content})
        self._merge_and_trim(client_id)

    def add_audio_message(
        self,
        client_id: str,
        audio_np: np.ndarray,
        sample_rate: int,
        extra_text: str = "",
        debug: bool = False,
        max_turn_len: int = 10,
    ):
        """
        Convert PCM audio to a base64 data URI in memory and add it as a
        user turn in the session history.

        Args:
            client_id:   session identifier
            audio_np:    float32 numpy array, values in [-1, 1]
            sample_rate: sample rate of audio_np (Hz)
            extra_text:  optional accompanying text prompt
        """
        session = self.get_session(client_id)
        if debug:
            save_root_dir = "/apdcephfs_cq8/share_2906397/users/wangkuang/pslm/qwen_omni_plus/models/SoulX-Duplug/dialogue_system/tmp_user_audio"
            save_wav_path = os.path.join(save_root_dir, f"{client_id}_{int(time.time())}.wav")
            os.makedirs(save_root_dir, exist_ok=True)
            with wave.open(save_wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)          # 16-bit
                wf.setframerate(sample_rate)
                pcm_int16 = (audio_np * 32767).clip(-32768, 32767).astype(np.int16)
                wf.writeframes(pcm_int16.tobytes())
            print(f"Debug: saved user audio to {save_wav_path}")

        # In-memory conversion: PCM → WAV bytes → base64 data URI
        audio_url = self.pcm_to_data_uri(audio_np, sample_rate)

        content = [
            {"type": "audio_url", "audio_url": {"url": audio_url}},
        ]
        if extra_text:
            content.append({"type": "text", "text": extra_text})
        current_turn_len = len(session) + 1
        if current_turn_len > max_turn_len:
            # if first turn is system prompt, keep it; otherwise trim from the start
            if session and session[0]["role"] == "system":
                session = [session[0]] + session[-(max_turn_len - 1):]
                print(f"Warning: session for {client_id} exceeded {max_turn_len} turns, trimming history but keeping system prompt.")
            else:
                session = session[-max_turn_len:]
                print(f"Warning: session for {client_id} exceeded {max_turn_len} turns, trimming history.")
            self.sessions[client_id] = session
        session.append({"role": "user", "content": content})
        self._merge_and_trim(client_id)

    # ------------------------------------------------------------------ #
    #  Text segmentation                                                   #
    # ------------------------------------------------------------------ #

    def pop_segment(self, buffer: str):
        """
        Try to pop a complete sentence segment from the buffer.
        Returns (segment_or_None, remaining_buffer).
        """
        if len(buffer) < self.MIN_LEN_FOR_SEG:
            return None, buffer

        matches = list(re.finditer(self.PUNCT, buffer))
        if matches:
            idx = matches[-1].end()
            seg = buffer[:idx]
            rest = buffer[idx:]
            if len(seg) < self.MIN_LEN_FOR_SEG:
                return None, buffer
            return seg, rest

        # Force-cut when buffer is too long
        if len(buffer) >= self.MAX_BUFFER_LEN * 2:
            matches = list(re.finditer(self.MORE_PUNCT, buffer))
            if matches:
                idx = matches[-1].end()
                return buffer[:idx], buffer[idx:]
            return buffer, ""

        return None, buffer

    # ------------------------------------------------------------------ #
    #  Main generation entry point                                         #
    # ------------------------------------------------------------------ #

    def generate_with_history(self, client_id: str, stop_event=None):
        """
        Stream text tokens from Qwen-Omni given the current session history.
        Yields sentence-level text segments.
        """
        messages = self.get_session(client_id)
        conversation = [{"role": "system", "content": self.SYSTEM_PROMPT}] + messages

        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=conversation,
                stream=True,
                modalities=["text"],
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": False}
                },
            )

            buffer = ""
            for chunk in stream:
                if stop_event and stop_event.is_set():
                    stream.close()
                    break

                delta = chunk.choices[0].delta.content
                if not delta:
                    continue

                buffer += delta

                while True:
                    seg, buffer = self.pop_segment(buffer)
                    if seg:
                        yield seg
                    else:
                        break

            # Flush remaining buffer
            if buffer.strip() and not (stop_event and stop_event.is_set()):
                yield buffer.strip()

        except Exception as e:
            print(f"Qwen-Omni API call failed: {e}")
            yield "Sorry, I cannot answer right now."




# ------------------------------------------------------------------ #
#  Quick smoke-test                                                    #
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    llm = QwenLLM_stream(
        api_url="http://localhost:8000/v1",
        model="Qwen2.5-Omni-7B",
    )

    # Simulate a 2-second audio segment (replace with real mic data)
    dummy_audio = np.zeros(32000, dtype=np.float32)

    llm.add_audio_message("test_client", dummy_audio, sample_rate=16000)

    start = time.time()
    for reply in llm.generate_with_history("test_client"):
        print(f"[{time.time() - start:.2f}s] {reply}")
        start = time.time()
