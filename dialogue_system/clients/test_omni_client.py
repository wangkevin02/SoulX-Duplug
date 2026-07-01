import base64
import wave
import numpy as np
from openai import OpenAI

# ── 1. 客户端 ──────────────────────────────────────────────
client = OpenAI(
    base_url="http://localhost:9000/v1",
    api_key="token-abc123",
)
MODEL = "/data/models/Qwen2.5-Omni-3B"


wav_path = "/apdcephfs_cq8/share_2906397/users/wangkuang/pslm/qwen_omni_plus/models/SoulX-Duplug/dialogue_system/output.wav"
def wav_to_base64(wav_path):
    with open(wav_path, "rb") as f:
        wav_bytes = f.read()
    return base64.b64encode(wav_bytes).decode("utf-8")

audio_url = f"data:audio/wav;base64,{wav_to_base64(wav_path)}"

# ── 3. 构造消息 ────────────────────────────────────────────
messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant.",
    },
    {
        "role": "user",
        "content": [
            {"type": "audio_url", "audio_url": {"url": audio_url}},
            # {"type": "text", "text": "讲一个故事"},
        ],
    },
]

# ── 4. 流式请求 ────────────────────────────────────────────
stream = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    stream=True,
    modalities=["text"],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)

for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)

print()
