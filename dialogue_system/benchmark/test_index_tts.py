"""
benchmark_streaming_tts.py

模拟 LLM 流式输出 → HTTP TTS 流式合成的完整 pipeline 测试。
针对长文本，模拟 LLM token-by-token 流式输入，统计首chunk延迟、RTF等指标。
"""

import io
import json
import os
import re
import sys
import threading
import time
import wave

import numpy as np
import requests
from pathlib import Path
from datetime import datetime
from typing import Iterator, Optional

# ── 路径配置（与原项目保持一致） ────────────────────────────────────
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CURRENT_DIR)

# ── 全局配置 ─────────────────────────────────────────────────────────
API_URL    = "http://localhost:6006/tts_stream"
SPEAKER    = "elva"
AUDIO_DIR  = Path(CURRENT_DIR) / "tts_stream_benchmark"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

TTS_SAMPLE_RATE = 24000          # IndexTTS 输出采样率
BYTES_PER_SEC   = TTS_SAMPLE_RATE * 1 * 2   # 24k, mono, int16
PCM_CHUNK_SIZE  = 4096

# ── 模拟 LLM 流式输出的测试用例 ──────────────────────────────────────
# 每条用例: (描述, 完整文本, token间隔秒)
# token间隔模拟不同速度的LLM: 快(0.02s) / 中(0.05s) / 慢(0.1s)
TEST_CASES = [
    {
        "desc"          : "短句 · 快速LLM",
        "text"          : "The weather is nice today.",
        "token_interval": 0.03,
        "token_size"    : 3,      # 每次流出N个字符，模拟token粒度
    },
    {
        "desc"          : "中等句 · 中速LLM",
        "text"          : "Next time you can go earlier or choose a time with fewer people.",
        "token_interval": 0.05,
        "token_size"    : 3,
    },
    {
        "desc"          : "长句 · 中速LLM",
        "text"          : (
            "Artificial intelligence is transforming the way we interact with technology, "
            "enabling more natural and intuitive experiences across a wide range of applications. "
            "Modern systems leverage deep learning models trained on large datasets of human speech."
        ),
        "token_interval": 0.05,
        "token_size"    : 3,
    },
    {
        "desc"          : "长句 · 慢速LLM",
        "text"          : (
            "Artificial intelligence is transforming the way we interact with technology, "
            "enabling more natural and intuitive experiences across a wide range of applications. "
            "Modern systems leverage deep learning models trained on large datasets of human speech."
        ),
        "token_interval": 0.10,
        "token_size"    : 3,
    },
    {
        "desc"          : "超长段落 · 中速LLM",
        "text"          : (
            "Once upon a time in a land far away, there lived a young inventor who dreamed of building "
            "a machine that could understand and speak every language in the world. "
            "She spent years studying linguistics, mathematics, and computer science, "
            "filling notebook after notebook with equations and diagrams. "
            "Her friends and family often wondered why she worked so hard, "
            "but she believed that if machines could truly communicate with humans in their own language, "
            "the world would become a more connected and compassionate place. "
            "After many failures and countless sleepless nights, she finally succeeded, "
            "and her invention changed the course of history forever."
        ),
        "token_interval": 0.05,
        "token_size"    : 3,
    },
    {
        "desc"          : "超长段落 · 快速LLM",
        "text"          : (
            "Once upon a time in a land far away, there lived a young inventor who dreamed of building "
            "a machine that could understand and speak every language in the world. "
            "She spent years studying linguistics, mathematics, and computer science, "
            "filling notebook after notebook with equations and diagrams. "
            "Her friends and family often wondered why she worked so hard, "
            "but she believed that if machines could truly communicate with humans in their own language, "
            "the world would become a more connected and compassionate place. "
            "After many failures and countless sleepless nights, she finally succeeded, "
            "and her invention changed the course of history forever."
        ),
        "token_interval": 0.02,
        "token_size"    : 3,
    },
]


# ════════════════════════════════════════════════════════════════════
#  核心工具
# ════════════════════════════════════════════════════════════════════

# ── 句子切分（与 pipeline_worker 中 tts.synthesize 的粒度对齐） ──────
_SENT_END = re.compile(r'(?<=[.!?])\s+')

def split_into_sentences(text: str) -> list[str]:
    """粗粒度句子切分，保留标点。"""
    parts = _SENT_END.split(text.strip())
    result = []
    for p in parts:
        p = p.strip()
        if p:
            result.append(p)
    return result


# ── 模拟 LLM 流式 token 生成器 ───────────────────────────────────────
def mock_llm_stream(text: str,
                    token_size: int = 3,
                    interval: float = 0.05) -> Iterator[str]:
    """
    将完整文本按 token_size 字符切片，以 interval 秒间隔逐块 yield，
    模拟 LLM streaming API 的 token-by-token 输出。
    """
    for i in range(0, len(text), token_size):
        chunk = text[i: i + token_size]
        time.sleep(interval)
        yield chunk


# ── 句子缓冲器：将 token 流聚合为完整句子后再送 TTS ─────────────────
class SentenceBuffer:
    """
    与 pipeline_worker 中的逻辑对应：
    - 累积 LLM token
    - 检测到句子结束符时 flush 出完整句子
    - 流结束时 flush 剩余内容
    """
    FLUSH_PUNCT = re.compile(r'[.!?,;:\n]')

    def __init__(self):
        self._buf = ""

    def push(self, token: str) -> list[str]:
        """返回本次 push 后可以发送给 TTS 的句子列表（可能为空）。"""
        self._buf += token
        sentences = []
        while True:
            m = self.FLUSH_PUNCT.search(self._buf)
            if not m:
                break
            end = m.end()
            sentence = self._buf[:end].strip()
            self._buf = self._buf[end:]
            if sentence:
                sentences.append(sentence)
        return sentences

    def flush(self) -> list[str]:
        """流结束，返回剩余内容。"""
        remaining = self._buf.strip()
        self._buf = ""
        return [remaining] if remaining else []


# ── WAV 保存 ─────────────────────────────────────────────────────────
def save_pcm_as_wav(pcm_bytes: bytes, path: Path,
                    sample_rate: int = TTS_SAMPLE_RATE):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)          # int16
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def save_raw_wav(wav_bytes: bytes, path: Path):
    path.write_bytes(wav_bytes)


def is_wav_header(data: bytes) -> bool:
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


# ════════════════════════════════════════════════════════════════════
#  Pipeline 核心：模拟 pipeline_worker 中的 LLM→TTS 流
# ════════════════════════════════════════════════════════════════════

class PipelineMetrics:
    """收集单次 pipeline 运行的所有指标。"""

    def __init__(self):
        self.pipeline_start: float = 0.0
        self.first_tts_request_time: float = 0.0   # 第一个句子送入TTS的时刻
        self.first_audio_chunk_time: float = 0.0   # 第一个音频chunk返回的时刻
        self.pipeline_end: float = 0.0

        self.sentences_sent: list[dict] = []        # 每个句子的详细信息
        self.total_audio_bytes: int = 0
        self.total_audio_duration_s: float = 0.0
        self.num_audio_chunks: int = 0

        # LLM 侧
        self.llm_first_token_time: float = 0.0
        self.llm_last_token_time: float = 0.0
        self.total_tokens: int = 0

    # ── 派生指标 ────────────────────────────────────────────────────
    @property
    def ttfa_ms(self) -> float:
        """Time-To-First-Audio: pipeline开始 → 第一个音频chunk (ms)"""
        if self.first_audio_chunk_time:
            return (self.first_audio_chunk_time - self.pipeline_start) * 1000
        return float("nan")

    @property
    def llm_to_first_audio_ms(self) -> float:
        """第一个LLM token → 第一个音频chunk (ms)"""
        if self.first_audio_chunk_time and self.llm_first_token_time:
            return (self.first_audio_chunk_time - self.llm_first_token_time) * 1000
        return float("nan")

    @property
    def total_pipeline_ms(self) -> float:
        return (self.pipeline_end - self.pipeline_start) * 1000

    @property
    def rtf(self) -> float:
        if self.total_audio_duration_s > 0:
            return self.total_pipeline_ms / 1000 / self.total_audio_duration_s
        return float("nan")


def stream_tts_sentence(sentence: str, stop_event: threading.Event):
    response = requests.post(
        API_URL,
        json={
            "text": sentence,
            "character": SPEAKER,
            "pcm_chunk_size": PCM_CHUNK_SIZE,
            "stream_mode": "pcm",
        },
        stream=True,
        timeout=(10, 120),
    )
    response.raise_for_status()

    try:
        for wav_chunk in response.iter_content(chunk_size=None):
            if stop_event.is_set():
                break
            if wav_chunk:
                yield wav_chunk
    finally:
        response.close()


def run_pipeline(
    text: str,
    token_size: int,
    token_interval: float,
    stop_event: threading.Event,
    audio_path: Path,
) -> PipelineMetrics:
    """
    完整模拟 pipeline_worker 中的 LLM→TTS 流式处理：

        1. mock_llm_stream  →  SentenceBuffer  →  HTTP streaming TTS
    2. 收集所有音频 chunk，拼接后保存为 WAV
    3. 记录详细时间指标
    """
    metrics = PipelineMetrics()
    metrics.pipeline_start = time.perf_counter()

    buf = SentenceBuffer()
    all_audio: list[bytes] = []
    first_audio_received = False

    # ── 内部：处理单个句子 → TTS ────────────────────────────────────
    def synthesize_sentence(sentence: str, sent_idx: int):
        nonlocal first_audio_received

        sent_info = {
            "index"          : sent_idx,
            "text"           : sentence,
            "tts_start_ms"   : (time.perf_counter() - metrics.pipeline_start) * 1000,
            "first_chunk_ms" : None,
            "total_ms"       : None,
            "bytes"          : 0,
            "chunks"         : 0,
        }

        if sent_idx == 0:
            metrics.first_tts_request_time = time.perf_counter()

        tts_start = time.perf_counter()

        for wav_chunk in stream_tts_sentence(sentence, stop_event):
            if stop_event.is_set():
                break
            if not wav_chunk:
                continue

            now = time.perf_counter()

            if sent_info["first_chunk_ms"] is None:
                sent_info["first_chunk_ms"] = (now - tts_start) * 1000

            if not first_audio_received:
                metrics.first_audio_chunk_time = now
                first_audio_received = True

            all_audio.append(wav_chunk)
            metrics.total_audio_bytes += len(wav_chunk)
            metrics.num_audio_chunks  += 1
            sent_info["bytes"]  += len(wav_chunk)
            sent_info["chunks"] += 1

        sent_info["total_ms"] = (time.perf_counter() - tts_start) * 1000
        metrics.sentences_sent.append(sent_info)

    # ── 主循环：消费 LLM token 流 ────────────────────────────────────
    sent_idx = 0
    llm_gen = mock_llm_stream(text, token_size=token_size, interval=token_interval)

    for token_i, token in enumerate(llm_gen):
        if stop_event.is_set():
            break

        now = time.perf_counter()
        if token_i == 0:
            metrics.llm_first_token_time = now
        metrics.llm_last_token_time = now
        metrics.total_tokens += 1

        # 推入缓冲，获取可发送的句子
        ready_sentences = buf.push(token)
        for sentence in ready_sentences:
            if stop_event.is_set():
                break
            synthesize_sentence(sentence, sent_idx)
            sent_idx += 1

    # flush 剩余
    if not stop_event.is_set():
        for sentence in buf.flush():
            synthesize_sentence(sentence, sent_idx)
            sent_idx += 1

    metrics.pipeline_end = time.perf_counter()

    # ── 计算音频总时长 ───────────────────────────────────────────────
    full_audio = b"".join(all_audio)
    if full_audio:
        if is_wav_header(full_audio):
            with wave.open(io.BytesIO(full_audio)) as wf:
                metrics.total_audio_duration_s = wf.getnframes() / wf.getframerate()
            save_raw_wav(full_audio, audio_path)
        else:
            n_samples = len(full_audio) // 2
            metrics.total_audio_duration_s = n_samples / TTS_SAMPLE_RATE
            save_pcm_as_wav(full_audio, audio_path)
    else:
        audio_path.write_bytes(b"")

    return metrics


# ════════════════════════════════════════════════════════════════════
#  打印 & 报告
# ════════════════════════════════════════════════════════════════════

def print_metrics(case: dict, metrics: PipelineMetrics, audio_path: Path):
    text = case["text"]
    print(f"\n{'═'*65}")
    print(f"  {case['desc']}")
    print(f"  chars={len(text)}  words={len(text.split())}  "
          f"token_size={case['token_size']}  interval={case['token_interval']}s")
    print(f"  Text: {text[:72]}{'...' if len(text)>72 else ''}")
    print(f"{'─'*65}")
    print(f"  [LLM]  首token延迟(模拟)  : {case['token_interval']*1000:.0f} ms/token")
    print(f"  [LLM]  总token数          : {metrics.total_tokens}")
    print(f"  [TTS]  句子数             : {len(metrics.sentences_sent)}")
    print(f"  ⏱  TTFA (pipeline→首音频): {metrics.ttfa_ms:.1f} ms")
    print(f"  ⏱  LLM首token→首音频     : {metrics.llm_to_first_audio_ms:.1f} ms")
    print(f"  ⏱  Pipeline总耗时        : {metrics.total_pipeline_ms:.1f} ms")
    print(f"  🔊  音频时长              : {metrics.total_audio_duration_s:.2f} s")
    print(f"  📊  RTF                   : {metrics.rtf:.3f}  (越小越好)")
    print(f"  📦  音频总字节            : {metrics.total_audio_bytes}")
    print(f"  💾  保存至               : {audio_path.name}")

    # 逐句详情
    print(f"\n  {'句#':>3}  {'首chunk(ms)':>12}  {'总耗时(ms)':>11}  {'bytes':>8}  文本")
    print(f"  {'─'*3}  {'─'*12}  {'─'*11}  {'─'*8}  {'─'*20}")
    for s in metrics.sentences_sent:
        fc  = f"{s['first_chunk_ms']:.1f}" if s['first_chunk_ms'] is not None else "N/A"
        tot = f"{s['total_ms']:.1f}"       if s['total_ms']       is not None else "N/A"
        preview = s['text'][:40] + ("..." if len(s['text']) > 40 else "")
        print(f"  {s['index']:>3}  {fc:>12}  {tot:>11}  {s['bytes']:>8}  {preview}")


def print_summary(all_results: list[dict]):
    ok = [r for r in all_results if r["status"] == "ok"]
    print(f"\n{'═'*65}")
    print("SUMMARY")
    print(f"{'═'*65}")
    hdr = (f"{'#':>2}  {'desc':<28}  {'TTFA(ms)':>9}  "
           f"{'L→A(ms)':>8}  {'Total(ms)':>10}  {'Dur(s)':>6}  {'RTF':>5}")
    print(hdr)
    print("─" * len(hdr))
    for r in all_results:
        if r["status"] != "ok":
            print(f"{r['index']:>2}  {r['desc']:<28}  ERROR: {r.get('error','')}")
            continue
        m = r["metrics"]
        print(
            f"{r['index']:>2}  {r['desc']:<28}  "
            f"{m.ttfa_ms:>9.1f}  "
            f"{m.llm_to_first_audio_ms:>8.1f}  "
            f"{m.total_pipeline_ms:>10.1f}  "
            f"{m.total_audio_duration_s:>6.2f}  "
            f"{m.rtf:>5.3f}"
        )

    if ok:
        ttfas  = [r["metrics"].ttfa_ms              for r in ok]
        l2as   = [r["metrics"].llm_to_first_audio_ms for r in ok]
        totals = [r["metrics"].total_pipeline_ms     for r in ok]
        rtfs   = [r["metrics"].rtf                   for r in ok]
        print(f"\n  TTFA      avg={np.mean(ttfas):.1f} ms  min={min(ttfas):.1f}  max={max(ttfas):.1f}")
        print(f"  LLM→Audio avg={np.mean(l2as):.1f} ms   min={min(l2as):.1f}  max={max(l2as):.1f}")
        print(f"  RTF       avg={np.mean(rtfs):.3f}      min={min(rtfs):.3f}  max={max(rtfs):.3f}")


# ════════════════════════════════════════════════════════════════════
#  主入口
# ════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("  IndexTTS Streaming Pipeline Benchmark")
    print(f"  API    : {API_URL}")
    print(f"  Speaker: {SPEAKER}")
    print(f"  Output : {AUDIO_DIR}")
    print(f"  Cases  : {len(TEST_CASES)}")
    print("=" * 65)

    all_results = []
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    for idx, case in enumerate(TEST_CASES):
        stop_event = threading.Event()
        audio_path = AUDIO_DIR / f"case{idx+1:02d}_{ts}.wav"

        try:
            metrics = run_pipeline(
                text         = case["text"],
                token_size   = case["token_size"],
                token_interval = case["token_interval"],
                stop_event   = stop_event,
                audio_path   = audio_path,
            )
            print_metrics(case, metrics, audio_path)
            all_results.append({
                "index"  : idx + 1,
                "desc"   : case["desc"],
                "status" : "ok",
                "metrics": metrics,
                # JSON-serializable summary
                "summary": {
                    "char_count"          : len(case["text"]),
                    "token_interval_s"    : case["token_interval"],
                    "token_size"          : case["token_size"],
                    "ttfa_ms"             : round(metrics.ttfa_ms, 2),
                    "llm_to_first_audio_ms": round(metrics.llm_to_first_audio_ms, 2),
                    "total_pipeline_ms"   : round(metrics.total_pipeline_ms, 2),
                    "audio_duration_s"    : round(metrics.total_audio_duration_s, 3),
                    "rtf"                 : round(metrics.rtf, 4),
                    "num_sentences"       : len(metrics.sentences_sent),
                    "num_audio_chunks"    : metrics.num_audio_chunks,
                    "audio_file"          : audio_path.name,
                    "sentences"           : metrics.sentences_sent,
                },
            })
        except Exception as e:
            print(f"\n[Case {idx+1}] FAILED: {e}")
            all_results.append({
                "index" : idx + 1,
                "desc"  : case["desc"],
                "status": "error",
                "error" : str(e),
            })

        time.sleep(0.5)

    print_summary(all_results)

    # ── 保存 JSON 报告 ───────────────────────────────────────────────
    report = [
        {k: v for k, v in r.items() if k != "metrics"}   # metrics 对象不可序列化
        for r in all_results
    ]
    report_path = AUDIO_DIR / f"report_{ts}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n  Report → {report_path}\n")


if __name__ == "__main__":
    main()
