import re
import requests
from itertools import groupby
from omegaconf import OmegaConf
from openai import OpenAI
from modules.utils.text_utils import split_cn_en


class QwenLLM_stream:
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
        api_url: str = "http://localhost:9001/v1",
        model: str = "/data/models/Qwen3-8B",  # vllm 部署时指定的模型名
        api_key: str = "token-abc123",  # vllm 默认 api_key，可自定义
    ):
        self.model = model
        self.client = OpenAI(
            base_url=api_url,
            api_key=api_key,
        )
        self.sessions = {}

    def get_session(self, client_id: int):
        if client_id not in self.sessions:
            self.sessions[client_id] = []
        return self.sessions[client_id]

    def add_message(self, client_id: int, role: str, content: str):
        session = self.get_session(client_id)
        session.append({"role": role, "content": content})

        merged = []
        for role_key, group in groupby(session, key=lambda x: x["role"]):
            contents = [msg["content"] for msg in group]
            merged.append({"role": role_key, "content": "\n".join(contents)})

        self.sessions[client_id] = merged[-self.MAX_BUFFER_SESSION :]

    def pop_segment(self, buffer: str):
        if len(split_cn_en(buffer)) < self.MIN_LEN_FOR_SEG:
            return None, buffer

        matches = list(re.finditer(self.PUNCT, buffer))
        if matches and len(buffer):
            idx = matches[-1].end()
            seg = buffer[:idx]
            rest = buffer[idx:]
            if len(split_cn_en(seg)) < self.MIN_LEN_FOR_SEG:
                return None, buffer
            return seg, rest

        # buffer too long, force cut
        if len(split_cn_en(buffer)) >= self.MAX_BUFFER_LEN:
            matches = list(re.finditer(self.MORE_PUNCT, buffer))
            if matches and len(buffer):
                idx = matches[-1].end()
                seg = buffer[:idx]
                rest = buffer[idx:]
                return seg, rest
            return buffer, ""

        return None, buffer

    def generate_with_history(self, client_id: int, stop_event=None):
        messages = self.get_session(client_id)
        conversation = [{"role": "system", "content": self.SYSTEM_PROMPT}] + messages

        try:
            # ----------------------------------------------------------------
            # 使用 OpenAI 兼容格式请求 vllm，extra_body 传入 enable_thinking
            # ----------------------------------------------------------------
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=conversation,
                stream=True,
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": False}
                },
            )

            buffer = ""
            for chunk in stream:
                if stop_event and stop_event.is_set():
                    stream.close()
                    break

                # OpenAI 流式格式：choices[0].delta.content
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
            print(f"Qwen API call failed: {e}")
            yield "Sorry, I cannot answer right now."


# ============================================================
# 以下两个类使用自定义二进制流协议，API 未变，保持原样
# ============================================================

class QwenLLM_IndexTTS_stream:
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

    def __init__(self, api_url="http://localhost:6007/chat_indextts"):
        self.api_url = api_url
        self.sessions = {}

    def get_session(self, client_id):
        if client_id not in self.sessions:
            self.sessions[client_id] = []
        return self.sessions[client_id]

    def add_message(self, client_id, role, content):
        session = self.get_session(client_id)
        session.append({"role": role, "content": content})

        merged = []
        for role_key, group in groupby(session, key=lambda x: x["role"]):
            contents = [msg["content"] for msg in group]
            merged.append({"role": role_key, "content": "\n".join(contents)})

        self.sessions[client_id] = merged[-self.MAX_BUFFER_SESSION :]

    def generate_with_history(self, client_id, stop_event=None):
        messages = self.get_session(client_id)
        conversation = [{"role": "system", "content": self.SYSTEM_PROMPT}] + messages

        try:
            response = requests.post(
                self.api_url, json={"messages": conversation}, stream=True, timeout=60
            )

            seg = ""

            for chunk in response.iter_content(chunk_size=None, decode_unicode=False):
                if stop_event and stop_event.is_set():
                    response.close()
                    break

                if not chunk:
                    continue

                tag = chunk[:1]
                payload = chunk[1:]

                if tag == b"B":
                    tmp = seg.strip()
                    seg = ""
                    yield {"text": tmp, "wav": payload}
                else:
                    seg += payload.decode("utf-8")

        except Exception as e:
            print(f"Qwen or IndexTTS API call failed: {e}")
            yield {"text": "Sorry, I cannot answer right now.", "wav": b""}


class QwenLLM_Cosyvoice_stream:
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

    def __init__(self, api_url="http://localhost:6007/chat_cosyvoice"):
        self.api_url = api_url
        self.sessions = {}

    def get_session(self, client_id):
        if client_id not in self.sessions:
            self.sessions[client_id] = []
        return self.sessions[client_id]

    def add_message(self, client_id, role, content):
        session = self.get_session(client_id)
        session.append({"role": role, "content": content})

        merged = []
        for role_key, group in groupby(session, key=lambda x: x["role"]):
            contents = [msg["content"] for msg in group]
            merged.append({"role": role_key, "content": "\n".join(contents)})

        self.sessions[client_id] = merged[-self.MAX_BUFFER_SESSION :]

    def generate_with_history(self, client_id, stop_event=None):
        messages = self.get_session(client_id)
        conversation = [{"role": "system", "content": self.SYSTEM_PROMPT}] + messages

        try:
            response = requests.post(
                self.api_url, json={"messages": conversation}, stream=True, timeout=60
            )

            seg = ""

            for chunk in response.iter_content(chunk_size=None, decode_unicode=False):
                if stop_event and stop_event.is_set():
                    response.close()
                    break

                if not chunk:
                    continue

                tag = chunk[:1]
                payload = chunk[1:]

                if tag == b"B":
                    tmp = seg.strip()
                    seg = ""
                    yield {"text": tmp, "wav": payload}
                else:
                    seg += payload.decode("utf-8")

        except Exception as e:
            print(f"Qwen or Cosyvoice API call failed: {e}")
            yield {"text": "Sorry, I cannot answer right now.", "wav": b""}




# test / benchmark
if __name__ == "__main__":
    import time
    import statistics

    # ----------------------------------------------------------------
    # 配置
    # ----------------------------------------------------------------
    TEST_CASES = [
        "Hi!",
        "Hello, can you introduce yourself in detail?",
        "Tell me about the history of artificial intelligence, including key milestones and important researchers.",
        "请用中文详细介绍一下量子计算的基本原理、发展现状以及未来的应用前景。",
    ]

    llm = QwenLLM_stream(
        api_url="http://localhost:8001/v1",
    )

    # ----------------------------------------------------------------
    # 工具函数
    # ----------------------------------------------------------------
    def count_chars(text: str) -> int:
        """统计字符数（含空格）"""
        return len(text)

    def print_separator(char: str = "-", width: int = 70):
        print(char * width)

    def run_benchmark(client_id: int, input_text: str):
        """
        对单条输入执行 benchmark，返回统计结果 dict。
        """
        input_char_len = count_chars(input_text)
        input_word_len = len(input_text.split())

        print_separator("=")
        print(f"[INPUT]")
        print(f"  Text       : {input_text}")
        print(f"  Char count : {input_char_len}")
        print(f"  Word count : {input_word_len}")
        print_separator()

        llm.add_message(client_id, "user", input_text)

        chunk_times   = []   # 每个 chunk 的耗时（秒）
        chunk_lengths = []   # 每个 chunk 的字符数
        chunk_texts   = []   # 每个 chunk 的文本

        request_start = time.perf_counter()
        first_chunk_time = None

        print("[CHUNKS]")
        chunk_idx = 0

        for reply in llm.generate_with_history(client_id):
            now = time.perf_counter()

            # 第一个 chunk：从发送请求到收到的时间（TTFT）
            if first_chunk_time is None:
                first_chunk_time = now - request_start
                elapsed = first_chunk_time
            else:
                elapsed = now - request_start - sum(chunk_times)

            chunk_char_len = count_chars(reply)
            chunk_times.append(elapsed)
            chunk_lengths.append(chunk_char_len)
            chunk_texts.append(reply)

            print(
                f"  [{chunk_idx:02d}] "
                f"time={elapsed*1000:7.1f}ms | "
                f"chars={chunk_char_len:4d} | "
                f"text={repr(reply)}"
            )
            chunk_idx += 1

        total_time = time.perf_counter() - request_start
        full_response = "".join(chunk_texts)

        # ----------------------------------------------------------------
        # 汇总统计
        # ----------------------------------------------------------------
        print_separator()
        print("[SUMMARY]")
        print(f"  Total chunks          : {len(chunk_times)}")
        print(f"  TTFT (1st chunk)      : {first_chunk_time*1000:.1f} ms"
              if first_chunk_time else "  TTFT                 : N/A")
        print(f"  Total time            : {total_time*1000:.1f} ms")
        print(f"  Avg time / chunk      : {statistics.mean(chunk_times)*1000:.1f} ms"
              if chunk_times else "  Avg time / chunk     : N/A")
        if len(chunk_times) > 1:
            print(f"  Std time / chunk      : {statistics.stdev(chunk_times)*1000:.1f} ms")
            print(f"  Min / Max chunk time  : "
                  f"{min(chunk_times)*1000:.1f} ms / {max(chunk_times)*1000:.1f} ms")
        print(f"  Total output chars    : {count_chars(full_response)}")
        print(f"  Avg chars / chunk     : {statistics.mean(chunk_lengths):.1f}"
              if chunk_lengths else "  Avg chars / chunk    : N/A")
        print(f"  Throughput            : "
              f"{count_chars(full_response)/total_time:.1f} chars/s"
              if total_time > 0 else "  Throughput            : N/A")
        print(f"  Full response         : {repr(full_response)}")
        print_separator("=")
        print()

        # 记录 assistant 回复到 session
        llm.add_message(client_id, "assistant", full_response)

        return {
            "input_text"       : input_text,
            "input_char_len"   : input_char_len,
            "input_word_len"   : input_word_len,
            "num_chunks"       : len(chunk_times),
            "ttft_ms"          : first_chunk_time * 1000 if first_chunk_time else None,
            "total_time_ms"    : total_time * 1000,
            "avg_chunk_time_ms": statistics.mean(chunk_times) * 1000 if chunk_times else None,
            "output_char_len"  : count_chars(full_response),
            "throughput_cps"   : count_chars(full_response) / total_time if total_time > 0 else None,
            "chunk_times_ms"   : [t * 1000 for t in chunk_times],
            "chunk_lengths"    : chunk_lengths,
            "full_response"    : full_response,
        }

    # ----------------------------------------------------------------
    # 执行所有测试用例
    # ----------------------------------------------------------------
    all_results = []
    for i, text in enumerate(TEST_CASES):
        result = run_benchmark(client_id=i, input_text=text)
        all_results.append(result)

    # ----------------------------------------------------------------
    # 全局汇总
    # ----------------------------------------------------------------
    print_separator("=")
    print("[GLOBAL BENCHMARK SUMMARY]")
    print_separator()
    print(f"  {'#':<4} {'Input chars':>12} {'Chunks':>7} {'TTFT(ms)':>10} "
          f"{'Total(ms)':>10} {'Out chars':>10} {'Throughput(c/s)':>16}")
    print_separator()
    for i, r in enumerate(all_results):
        ttft_str       = f"{r['ttft_ms']:.1f}"       if r['ttft_ms']       is not None else "N/A"
        throughput_str = f"{r['throughput_cps']:.1f}" if r['throughput_cps'] is not None else "N/A"
        print(
            f"  {i:<4} "
            f"{r['input_char_len']:>12} "
            f"{r['num_chunks']:>7} "
            f"{ttft_str:>10} "
            f"{r['total_time_ms']:>10.1f} "
            f"{r['output_char_len']:>10} "
            f"{throughput_str:>16}"
        )
    print_separator("=")
