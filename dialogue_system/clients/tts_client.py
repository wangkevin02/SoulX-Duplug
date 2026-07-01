from __future__ import annotations

import io
import os
import queue
import re
import sys
import time
import wave
import multiprocessing

import grpc
import requests
from config.runtime import (
    get_cosyvoice_host_port,
    get_index_tts_api_url,
    get_tts_backend,
)

# Add path for CosyVoice to sys.path if not present
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
COSY_GRPC_PATH = os.path.abspath(
    os.path.join(CURRENT_DIR, "../modules/CosyVoice/async_cosyvoice/runtime/async_grpc")
)

if COSY_GRPC_PATH not in sys.path:
    sys.path.append(COSY_GRPC_PATH)

try:
    import cosyvoice_pb2
    import cosyvoice_pb2_grpc
except ImportError:
    print(
        f"Warning: Failed to import cosyvoice_pb2 from {COSY_GRPC_PATH}. CosyVoice client will not work."
    )

from modules.utils.MyTn.cn_tn import TextNorm
from modules.utils.text_utils import split_cn_en


def _indextts_request_worker(api_url: str, speaker: str, text: str, out_queue):
    data = {"text": text, "character": speaker}

    try:
        response = requests.post(api_url, json=data, timeout=60)
        response.raise_for_status()
    except Exception as exc:
        out_queue.put(("error", f"IndexTTS_VLLM inference failed: {exc}"))
        return

    try:
        with io.BytesIO(response.content) as wav_buffer:
            with wave.open(wav_buffer, "rb") as wav_file:
                out_queue.put(("audio", wav_file.readframes(wav_file.getnframes())))
    except Exception as exc:
        out_queue.put(("error", f"Failed to convert WAV to PCM: {exc}"))


class IndexTTS_VLLM:
    def __init__(self, speaker: str = "elva", api_url: str = get_index_tts_api_url()):
        self.speaker = speaker
        self.api_url = api_url
        self.normalizer = TextNorm()
        self.MORE_PUNCT = "'\",;:、，；：\n"

        data = {"text": "This is for warm up!", "character": self.speaker}
        try:
            for _ in range(10):
                response = requests.post(self.api_url, json=data)
            print("IndexTTS_VLLM warm-up completed.")
            print(f"example response content (first 100 bytes): {response.json() if response.content else 'No content'}")
        except Exception:
            print("IndexTTS_VLLM warm-up failed.")
            pass

    def _prepare_text(self, text: str) -> str:
        text = self.normalizer(text).replace("*", "").replace("-", " ").strip()
        if not text:
            return ""
        if text[-1] in self.MORE_PUNCT:
            text = text[:-1].strip()
        return text

    def synthesize(self, text: str, sample_rate: int = 24000, streaming=None):
        text = self._prepare_text(text)
        if not text:
            return

        data = {"text": text, "character": self.speaker}

        try:
            # start_time = time.time()
            response = requests.post(self.api_url, json=data)
            # print(f"IndexTTS_VLLM inference time: {time.time() - start_time} seconds")

        except Exception as e:
            print(f"IndexTTS_VLLM inference failed: {e}")
            return

        # Convert wav bytes to int16 pcm
        try:
            with io.BytesIO(response.content) as wav_buffer:
                with wave.open(wav_buffer, "rb") as wav_file:
                    yield wav_file.readframes(wav_file.getnframes())
        except Exception as e:
            print(f"Failed to convert WAV to PCM: {e}")
            # Fallback or return empty bytes if conversion fails
            return

    def synthesize_cancelable(
        self,
        text: str,
        stop_event=None,
        sample_rate: int = 24000,
        streaming=None,
        poll_interval: float = 0.05,
    ):
        text = self._prepare_text(text)
        if not text:
            return

        if stop_event is None:
            yield from self.synthesize(text, sample_rate=sample_rate, streaming=streaming)
            return

        try:
            ctx = multiprocessing.get_context("fork")
        except ValueError:
            ctx = multiprocessing.get_context()
        out_queue = ctx.Queue(maxsize=1)
        proc = ctx.Process(
            target=_indextts_request_worker,
            args=(self.api_url, self.speaker, text, out_queue),
            daemon=True,
        )
        proc.start()

        try:
            while True:
                if stop_event.is_set():
                    if proc.is_alive():
                        proc.terminate()
                        proc.join(timeout=1)
                    return

                try:
                    kind, payload = out_queue.get(timeout=poll_interval)
                except queue.Empty:
                    if not proc.is_alive():
                        return
                    continue

                if kind == "audio":
                    if payload:
                        yield payload
                    return

                print(payload)
                return
        finally:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1)
            out_queue.close()
            out_queue.join_thread()


class Cosyvoice_Streaming_VLLM:
    def __init__(self, host: str = get_cosyvoice_host_port()[0], port: int = get_cosyvoice_host_port()[1]):
        self.host = host
        self.port = port
        self.api_url = f"{self.host}:{self.port}"
        self.normalizer = TextNorm()
        self.MORE_PUNCT = "'\",!?;:、，！？；：\n"
        self.streaming_threshold = 10

        try:
            for i in range(10):
                response = self.synthesize("This is for warm up!")
                for _ in response:
                    pass
        except Exception:
            pass

    def detect_language_accent(self, text: str) -> str:
        if not text:
            return "elva-female-zh"

        zh_chars = re.findall(r"[\u4e00-\u9fff]", text)
        num_zh = len(zh_chars)

        en_words = re.findall(r"[a-zA-Z]+", text)
        num_en = len(en_words)

        if num_zh == 0:
            return "elva-female-en"

        if num_zh >= num_en:
            return "elva-female-zh"

        return "elva-female-en"

    def _normalize_text(self, text: str) -> str:
        """共用的文本预处理，避免重复。"""
        text = self.normalizer(text).replace("*", "").replace("-", " ").strip()
        if not text:
            return ""
        if text[-1] in self.MORE_PUNCT:
            text = text[:-1].strip()
        return text

    def synthesize(self, text: str, sample_rate: int = 24000, streaming=None):
        text = self._normalize_text(text)
        if not text:
            return

        if streaming is None:
            streaming = len(split_cn_en(text)) >= self.streaming_threshold

        try:
            with grpc.insecure_channel(f"{self.host}:{self.port}") as channel:
                stub = cosyvoice_pb2_grpc.CosyVoiceStub(channel)

                req = cosyvoice_pb2.Request()
                req.tts_text = text
                req.stream = streaming
                req.speed = 1.0
                req.text_frontend = True
                req.format = "pcm"
                req.zero_shot_by_spk_id_request.spk_id = self.detect_language_accent(text)

                for response in stub.Inference(req):
                    if response.tts_audio:
                        yield response.tts_audio

        except Exception as e:
            print(f"CosyVoice streaming inference failed: {e}")
            return

    def synthesize_cancelable(
        self,
        text: str,
        stop_event=None,
        sample_rate: int = 24000,
        streaming=None,
        poll_interval: float = 0.05,
    ):
        # 没有 stop_event，退化为普通合成
        if stop_event is None:
            yield from self.synthesize(text, sample_rate=sample_rate, streaming=streaming)
            return

        text = self._normalize_text(text)
        if not text:
            return

        # 提前检查，避免不必要的 gRPC 连接
        if stop_event.is_set():
            return

        if streaming is None:
            streaming = len(split_cn_en(text)) >= self.streaming_threshold

        spk_id = self.detect_language_accent(text)

        # 用 future channel 以便可以主动 cancel
        channel = grpc.insecure_channel(f"{self.host}:{self.port}")
        try:
            stub = cosyvoice_pb2_grpc.CosyVoiceStub(channel)

            req = cosyvoice_pb2.Request()
            req.tts_text = text
            req.stream = streaming
            req.speed = 1.0
            req.text_frontend = True
            req.format = "pcm"
            req.zero_shot_by_spk_id_request.spk_id = spk_id

            # gRPC streaming call 对象本身支持 .cancel()
            call = stub.Inference(req)

            try:
                for response in call:
                    # 每拿到一个 chunk 前先检查是否需要打断
                    if stop_event.is_set():
                        call.cancel()
                        return

                    if response.tts_audio:
                        yield response.tts_audio

                        # yield 之后再检查一次，让调用方尽快感知
                        if stop_event.is_set():
                            call.cancel()
                            return

            except grpc.RpcError as rpc_err:
                # cancel() 会触发 CANCELLED，属于正常流程
                if rpc_err.code() == grpc.StatusCode.CANCELLED:
                    return
                print(f"CosyVoice gRPC error: {rpc_err}")
                return

        except Exception as exc:
            print(f"CosyVoice synthesize_cancelable failed: {exc}")
        finally:
            # 无论如何都关闭 channel，释放连接
            channel.close()


def build_tts_client(backend: str | None = None):
    backend = backend or get_tts_backend()
    if backend == "index_tts":
        return IndexTTS_VLLM()
    if backend == "cosyvoice":
        return Cosyvoice_Streaming_VLLM()
    raise ValueError(f"Unsupported tts backend: {backend}")


# test
if __name__ == "__main__":
    import time

    tts = IndexTTS_VLLM("elva", api_url="http://0.0.0.0:6006/tts")
    text = "Next time you can go earlier or choose a time with fewer people."
    start_time = time.time()
    wav = tts.synthesize(text)
    end_time = time.time()
    print(f"Response time: {end_time - start_time} seconds")
