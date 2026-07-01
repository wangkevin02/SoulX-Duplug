"""
Benchmark CosyVoice gRPC streaming TTS.

覆盖短句到长段落，重点统计：
- 首个音频 chunk latency
- 总耗时
- 音频时长
- RTF
"""

import os
import re
import sys
import time
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import grpc
import numpy as np


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DIALOGUE_SYSTEM_DIR = os.path.dirname(CURRENT_DIR)
COSY_GRPC_PATH = os.path.join(
    DIALOGUE_SYSTEM_DIR,
    "modules",
    "CosyVoice",
    "async_cosyvoice",
    "runtime",
    "async_grpc",
)
if DIALOGUE_SYSTEM_DIR not in sys.path:
    sys.path.insert(0, DIALOGUE_SYSTEM_DIR)
if COSY_GRPC_PATH not in sys.path:
    sys.path.insert(0, COSY_GRPC_PATH)

import cosyvoice_pb2
import cosyvoice_pb2_grpc


HOST = "localhost"
PORT = 6006
SAMPLE_RATE = 24000
BYTES_PER_SEC = SAMPLE_RATE * 2
OUTPUT_DIR = Path(CURRENT_DIR) / "tts_test_outputs" / "cosyvoice_stream_benchmark"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


TEST_CASES = [
    {
        "desc": "短句 · 英文",
        "text": "The weather is nice today.",
    },
    {
        "desc": "短句 · 中文",
        "text": "今天天气很好，我们出去走走吧。",
    },
    {
        "desc": "中句 · 英文",
        "text": "Next time you can go earlier or choose a time with fewer people.",
    },
    {
        "desc": "中句 · 中文",
        "text": "如果你下次早点出发，或者换一个人少一点的时间，体验可能会更好。",
    },
    {
        "desc": "长段落 · 英文",
        "text": (
            "Artificial intelligence is transforming the way we interact with technology, "
            "enabling more natural and intuitive experiences across a wide range of applications. "
            "Modern systems leverage deep learning models trained on large datasets of human speech. "
            "As these models improve, they become better at generating expressive audio with lower latency."
        ),
    },
    {
        "desc": "超长段落 · 中文",
        "text": (
            "从前有一位年轻的发明家，她一直梦想着做出一台能够真正理解人类语言的机器。"
            "她花了很多年学习语言学、数学和计算机科学，把自己的想法记满了一整柜笔记本。"
            "很多人都不理解她为什么要这样坚持，但她始终相信，如果机器能够以自然、温和、准确的方式与人沟通，"
            "那么人与技术之间的距离就会被大大缩短，世界也会因此变得更加紧密。"
            "终于，在经历了无数次失败和漫长的调试之后，她成功了，而她的成果也从此改变了很多人的生活。"
        ),
    },
]


def detect_language_accent(text: str) -> str:
    if not text:
        return "elva-female-zh"

    zh_chars = re.findall(r"[\u4e00-\u9fff]", text)
    en_words = re.findall(r"[a-zA-Z]+", text)

    if not zh_chars:
        return "elva-female-en"
    if len(zh_chars) >= len(en_words):
        return "elva-female-zh"
    return "elva-female-en"


def save_pcm_as_wav(pcm_bytes: bytes, path: Path, sample_rate: int = SAMPLE_RATE):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


@dataclass
class Metrics:
    first_chunk_ms: float
    total_ms: float
    audio_duration_s: float
    rtf: float
    num_chunks: int
    total_bytes: int


def synthesize_stream(text: str) -> Metrics:
    req = cosyvoice_pb2.Request()
    req.tts_text = text
    req.stream = True
    req.speed = 1.0
    req.text_frontend = True
    req.format = "pcm"
    req.zero_shot_by_spk_id_request.spk_id = detect_language_accent(text)

    all_audio = []
    total_bytes = 0
    num_chunks = 0
    first_chunk_at = None
    start = time.perf_counter()

    with grpc.insecure_channel(f"{HOST}:{PORT}") as channel:
        stub = cosyvoice_pb2_grpc.CosyVoiceStub(channel)
        for response in stub.Inference(req):
            if not response.tts_audio:
                continue

            now = time.perf_counter()
            if first_chunk_at is None:
                first_chunk_at = now

            all_audio.append(response.tts_audio)
            total_bytes += len(response.tts_audio)
            num_chunks += 1

    end = time.perf_counter()
    full_audio = b"".join(all_audio)
    audio_duration_s = len(full_audio) / BYTES_PER_SEC if full_audio else 0.0
    total_ms = (end - start) * 1000
    first_chunk_ms = (
        (first_chunk_at - start) * 1000 if first_chunk_at is not None else float("nan")
    )
    rtf = ((end - start) / audio_duration_s) if audio_duration_s > 0 else float("nan")

    return Metrics(
        first_chunk_ms=first_chunk_ms,
        total_ms=total_ms,
        audio_duration_s=audio_duration_s,
        rtf=rtf,
        num_chunks=num_chunks,
        total_bytes=total_bytes,
    ), full_audio


def print_case_result(index: int, case: dict, metrics: Metrics, output_path: Path):
    print(f"\n{'=' * 72}")
    print(f"[{index}] {case['desc']}")
    print(f"text chars: {len(case['text'])}")
    print(f"first chunk latency : {metrics.first_chunk_ms:.1f} ms")
    print(f"total time          : {metrics.total_ms:.1f} ms")
    print(f"audio duration      : {metrics.audio_duration_s:.2f} s")
    print(f"RTF                 : {metrics.rtf:.3f}")
    print(f"num chunks          : {metrics.num_chunks}")
    print(f"total bytes         : {metrics.total_bytes}")
    print(f"saved to            : {output_path}")


def print_summary(results: list[dict]):
    print(f"\n{'=' * 72}")
    print("SUMMARY")
    print(f"{'=' * 72}")
    print(
        f"{'#':>2}  {'desc':<20}  {'first(ms)':>10}  {'total(ms)':>10}  "
        f"{'dur(s)':>7}  {'RTF':>6}  {'chunks':>6}"
    )
    print("-" * 72)
    for item in results:
        if item["status"] != "ok":
            print(f"{item['index']:>2}  {item['desc']:<20}  ERROR  {item['error']}")
            continue
        m = item["metrics"]
        print(
            f"{item['index']:>2}  {item['desc']:<20}  {m.first_chunk_ms:>10.1f}  "
            f"{m.total_ms:>10.1f}  {m.audio_duration_s:>7.2f}  {m.rtf:>6.3f}  "
            f"{m.num_chunks:>6}"
        )

    ok = [item["metrics"] for item in results if item["status"] == "ok"]
    if ok:
        print("-" * 72)
        print(
            f"avg first chunk: {np.mean([m.first_chunk_ms for m in ok]):.1f} ms, "
            f"avg total: {np.mean([m.total_ms for m in ok]):.1f} ms, "
            f"avg RTF: {np.mean([m.rtf for m in ok]):.3f}"
        )


def main():
    print("=" * 72)
    print("CosyVoice Streaming TTS Benchmark")
    print(f"server    : {HOST}:{PORT}")
    print(f"output dir: {OUTPUT_DIR}")
    print(f"cases     : {len(TEST_CASES)}")
    print("=" * 72)

    results = []
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    for idx, case in enumerate(TEST_CASES, start=1):
        output_path = OUTPUT_DIR / f"case{idx:02d}_{ts}.wav"
        try:
            metrics, audio_bytes = synthesize_stream(case["text"])
            save_pcm_as_wav(audio_bytes, output_path)
            print_case_result(idx, case, metrics, output_path)
            results.append(
                {
                    "index": idx,
                    "desc": case["desc"],
                    "status": "ok",
                    "metrics": metrics,
                }
            )
        except Exception as exc:
            print(f"\n[{idx}] FAILED: {exc}")
            results.append(
                {
                    "index": idx,
                    "desc": case["desc"],
                    "status": "error",
                    "error": str(exc),
                }
            )
        time.sleep(0.2)

    print_summary(results)


if __name__ == "__main__":
    main()
