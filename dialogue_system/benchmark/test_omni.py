import re
import io
import os
import wave
import base64
import time
from itertools import groupby
from openai import OpenAI
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List


# ------------------------------------------------------------------ #
#  Benchmark 数据结构                                                  #
# ------------------------------------------------------------------ #

@dataclass
class ChunkInfo:
    """单个 chunk 的信息"""
    chunk_index: int          # chunk 序号（从0开始）
    text: str                 # chunk 文本内容
    text_len: int             # chunk 文本长度
    elapsed_from_start: float # 从请求发送到收到该 chunk 的时间 (s)
    elapsed_from_last: float  # 距上一个 chunk 的时间间隔 (s)，第0个为 TTFT


@dataclass
class BenchmarkResult:
    """一次完整请求的 benchmark 结果"""
    client_id: str
    input_type: str                    # "audio" or "text"
    input_text_len: int                # 文本 prompt 长度（audio 模式下为 extra_text 长度）
    input_audio_duration_s: float      # 音频时长（秒），纯文本时为 0
    input_audio_samples: int           # 音频采样点数，纯文本时为 0
    total_output_text: str             # 完整输出文本
    total_output_len: int              # 完整输出文本长度
    ttft_s: float                      # Time To First Token/Chunk (s)
    total_time_s: float                # 总耗时 (s)
    num_chunks: int                    # chunk 总数
    chunks: List[ChunkInfo] = field(default_factory=list)

    def throughput_chars_per_sec(self) -> float:
        """字符级吞吐量"""
        if self.total_time_s <= 0:
            return 0.0
        return self.total_output_len / self.total_time_s

    def print_report(self):
        print("\n" + "=" * 60)
        print("           BENCHMARK REPORT")
        print("=" * 60)
        print(f"  Client ID         : {self.client_id}")
        print(f"  Input Type        : {self.input_type}")
        if self.input_type == "audio":
            print(f"  Audio Duration    : {self.input_audio_duration_s:.3f} s  "
                  f"({self.input_audio_samples} samples)")
        print(f"  Input Text Len    : {self.input_text_len} chars")
        print(f"  Output Text Len   : {self.total_output_len} chars")
        print(f"  Num Chunks        : {self.num_chunks}")
        print(f"  TTFT              : {self.ttft_s:.4f} s")
        print(f"  Total Time        : {self.total_time_s:.4f} s")
        print(f"  Throughput        : {self.throughput_chars_per_sec():.1f} chars/s")
        print("-" * 60)
        print("  Chunk Details:")
        print(f"  {'#':>4}  {'len':>5}  {'from_start':>12}  {'from_last':>10}  text")
        print(f"  {'-'*4}  {'-'*5}  {'-'*12}  {'-'*10}  {'-'*20}")
        for c in self.chunks:
            preview = c.text.replace("\n", "\\n")[:30]
            print(f"  {c.chunk_index:>4}  {c.text_len:>5}  "
                  f"{c.elapsed_from_start:>11.4f}s  "
                  f"{c.elapsed_from_last:>9.4f}s  {preview}")
        print("=" * 60)
        print(f"  Full Output:\n  {self.total_output_text}")
        print("=" * 60 + "\n")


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

    SYSTEM_PROMPT = (
        "You are a gentle and natural voice conversation assistant."
        "Your name is Elva."
        "You are communicating with the user via speech; please respond in a natural, brief, and colloquial manner."
        "Do not output extra explanations, do not use lists or markdown format."
        "Keep the conversation coherent, just like talking in reality."
        "If the user shows agreement, affirmation or backchannels, continue speaking naturally based on the previous context."
        "If the user asks you to stop, output nothing."
    )

    def __init__(
        self,
        api_url: str = "http://localhost:9000/v1",
        model: str = "/data/models/Qwen2.5-Omni-3B",
        api_key: str = "token-abc123",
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
        pcm_int16 = (audio_np * 32767).clip(-32768, 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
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
                merged.extend(items)
        self.sessions[client_id] = merged[-self.MAX_BUFFER_SESSION:]

    def add_message(self, client_id: str, role: str, content: str):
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
    ):
        session = self.get_session(client_id)
        if debug:
            save_root_dir = "./tmp_user_audio"
            save_wav_path = os.path.join(save_root_dir, f"{client_id}_{int(time.time())}.wav")
            os.makedirs(save_root_dir, exist_ok=True)
            with wave.open(save_wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                pcm_int16 = (audio_np * 32767).clip(-32768, 32767).astype(np.int16)
                wf.writeframes(pcm_int16.tobytes())
            print(f"Debug: saved user audio to {save_wav_path}")

        audio_url = self.pcm_to_data_uri(audio_np, sample_rate)
        content = [
            {"type": "audio_url", "audio_url": {"url": audio_url}},
        ]
        if extra_text:
            content.append({"type": "text", "text": extra_text})

        session.append({"role": "user", "content": content})
        self._merge_and_trim(client_id)

    # ------------------------------------------------------------------ #
    #  Text segmentation                                                   #
    # ------------------------------------------------------------------ #

    def pop_segment(self, buffer: str):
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

            if buffer.strip() and not (stop_event and stop_event.is_set()):
                yield buffer.strip()

        except Exception as e:
            print(f"Qwen-Omni API call failed: {e}")
            yield "Sorry, I cannot answer right now."

    # ------------------------------------------------------------------ #
    #  Benchmark entry point                                               #
    # ------------------------------------------------------------------ #

    def benchmark_audio(
        self,
        client_id: str,
        audio_np: np.ndarray,
        sample_rate: int,
        extra_text: str = "",
        stop_event=None,
        verbose: bool = True,
    ) -> BenchmarkResult:
        """
        发送音频消息并进行 benchmark 测试。

        Args:
            client_id:    会话 ID
            audio_np:     float32 PCM 数组
            sample_rate:  采样率
            extra_text:   附加文本 prompt
            stop_event:   停止事件
            verbose:      是否实时打印每个 chunk

        Returns:
            BenchmarkResult
        """
        # 计算音频时长
        audio_samples = len(audio_np)
        audio_duration = audio_samples / sample_rate

        # 添加音频消息到 session
        self.add_audio_message(client_id, audio_np, sample_rate, extra_text)

        # 统计输入文本长度（extra_text）
        input_text_len = len(extra_text)

        return self._run_benchmark(
            client_id=client_id,
            input_type="audio",
            input_text_len=input_text_len,
            input_audio_duration_s=audio_duration,
            input_audio_samples=audio_samples,
            stop_event=stop_event,
            verbose=verbose,
        )

    def benchmark_text(
        self,
        client_id: str,
        text: str,
        stop_event=None,
        verbose: bool = True,
    ) -> BenchmarkResult:
        """
        发送纯文本消息并进行 benchmark 测试。

        Args:
            client_id:  会话 ID
            text:       用户文本输入
            stop_event: 停止事件
            verbose:    是否实时打印每个 chunk

        Returns:
            BenchmarkResult
        """
        self.add_message(client_id, "user", text)

        return self._run_benchmark(
            client_id=client_id,
            input_type="text",
            input_text_len=len(text),
            input_audio_duration_s=0.0,
            input_audio_samples=0,
            stop_event=stop_event,
            verbose=verbose,
        )

    def _run_benchmark(
        self,
        client_id: str,
        input_type: str,
        input_text_len: int,
        input_audio_duration_s: float,
        input_audio_samples: int,
        stop_event=None,
        verbose: bool = True,
    ) -> BenchmarkResult:
        """
        内部 benchmark 执行逻辑：计时并收集每个 chunk 的信息。
        """
        chunks: List[ChunkInfo] = []
        all_text_parts = []

        t_request_sent = time.perf_counter()   # 请求发出时刻
        t_last = t_request_sent                 # 上一个 chunk 的时刻

        for seg in self.generate_with_history(client_id, stop_event=stop_event):
            t_now = time.perf_counter()
            elapsed_from_start = t_now - t_request_sent
            elapsed_from_last = t_now - t_last
            t_last = t_now

            chunk_info = ChunkInfo(
                chunk_index=len(chunks),
                text=seg,
                text_len=len(seg),
                elapsed_from_start=elapsed_from_start,
                elapsed_from_last=elapsed_from_last,
            )
            chunks.append(chunk_info)
            all_text_parts.append(seg)

            if verbose:
                label = "TTFT" if chunk_info.chunk_index == 0 else f"chunk#{chunk_info.chunk_index}"
                display_seg = seg.replace("\n", "\\n")[:50]
                print(
                    f"  [{label}] "
                    f"+{elapsed_from_start:.4f}s (间隔 {elapsed_from_last:.4f}s) "
                    f"len={chunk_info.text_len} | {display_seg}"
                )

        t_end = time.perf_counter()
        total_output = "".join(all_text_parts)

        result = BenchmarkResult(
            client_id=client_id,
            input_type=input_type,
            input_text_len=input_text_len,
            input_audio_duration_s=input_audio_duration_s,
            input_audio_samples=input_audio_samples,
            total_output_text=total_output,
            total_output_len=len(total_output),
            ttft_s=chunks[0].elapsed_from_start if chunks else 0.0,
            total_time_s=t_end - t_request_sent,
            num_chunks=len(chunks),
            chunks=chunks,
        )

        # 将完整回复存入 session
        if total_output:
            self.add_message(client_id, "assistant", total_output)

        return result


# ------------------------------------------------------------------ #
#  Benchmark smoke-test                                               #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    llm = QwenLLM_stream(
        api_url="http://localhost:8000/v1",
        model="Qwen2.5-Omni-7B",
    )

    print("=" * 60)
    print("  TEST 1: Audio Input Benchmark")
    print("=" * 60)

    # 模拟 2 秒静音音频（替换为真实麦克风数据）
    sample_rate = 16000
    dummy_audio = np.zeros(sample_rate * 2, dtype=np.float32)

    result_audio = llm.benchmark_audio(
        client_id="bench_client",
        audio_np=dummy_audio,
        sample_rate=sample_rate,
        extra_text="Please introduce yourself briefly.",
        verbose=True,
    )
    result_audio.print_report()

    print("=" * 60)
    print("  TEST 2: Text Input Benchmark")
    print("=" * 60)

    result_text = llm.benchmark_text(
        client_id="bench_client_text",
        text="What is the capital of France? Answer in one sentence.",
        verbose=True,
    )
    result_text.print_report()

    print("=" * 60)
    print("  TEST 3: Multi-turn Benchmark")
    print("=" * 60)

    for i, question in enumerate([
        "Hello, who are you?",
        "What can you help me with?",
        "Tell me a short joke.",
    ]):
        print(f"\n--- Turn {i+1}: '{question}' ---")
        r = llm.benchmark_text(
            client_id="bench_multiturn",
            text=question,
            verbose=True,
        )
        print(f"  TTFT={r.ttft_s:.4f}s  Total={r.total_time_s:.4f}s  "
              f"Chunks={r.num_chunks}  OutLen={r.total_output_len}")
