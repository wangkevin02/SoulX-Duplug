import argparse
import io
import json
import os
import time
import traceback
from contextlib import asynccontextmanager

import soundfile as sf
import torch
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse

from indextts.infer_vllm import IndexTTS, trim_and_pad_silence

tts = None
args = None


def _normalize_text(text: str) -> str:
    text = text.replace("嗯", "EN4")
    text = text.replace("嘿", "HEI1")
    text = text.replace("嗨", "HAI4")
    text = text.replace("哈哈", "HA1HA1")
    return text


def _validate_request(character: str, text: str):
    global tts

    if not text or not text.strip():
        raise ValueError("text must not be empty")
    if character not in tts.speaker_dict:
        raise ValueError(f"unknown speaker: {character}")


async def _generate_sentence_wavs(speaker: str, text: str):
    global tts

    _validate_request(speaker, text)
    text = _normalize_text(text)
    auto_conditioning = tts.speaker_dict[speaker]["auto_conditioning"]
    speech_conditioning_latent = tts.speaker_dict[speaker]["speech_conditioning_latent"]

    text_tokens_list = tts.tokenizer.tokenize(text)
    sentences = tts.tokenizer.split_sentences(text_tokens_list)

    for sent in sentences:
        text_tokens = tts.tokenizer.convert_tokens_to_ids(sent)
        text_tokens = torch.tensor(
            text_tokens, dtype=torch.int32, device=tts.device
        ).unsqueeze(0)

        with torch.no_grad():
            codes = await tts.gpt.inference_speech(
                speech_conditioning_latent,
                text_tokens,
            )

            codes = torch.tensor(codes, dtype=torch.long, device=tts.device).unsqueeze(0)
            code_lens = torch.tensor(
                [codes.shape[-1]], device=codes.device, dtype=codes.dtype
            )
            latent = tts.gpt(
                speech_conditioning_latent,
                text_tokens,
                torch.tensor([text_tokens.shape[-1]], device=text_tokens.device),
                codes,
                code_lens * tts.gpt.mel_length_compression,
                cond_mel_lengths=torch.tensor(
                    [speech_conditioning_latent.shape[-1]],
                    device=text_tokens.device,
                ),
                return_latent=True,
                clip_inputs=False,
            )

            wav, _ = tts.bigvgan(
                latent, [ap_.transpose(1, 2) for ap_ in auto_conditioning]
            )

        wav = wav.squeeze(1)
        wav = torch.clamp(32767 * wav, -32767.0, 32767.0)
        wav = wav.cpu().type(torch.int16).numpy().T
        yield trim_and_pad_silence(wav)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


async def _pcm_stream_generator(
    request: Request,
    speaker: str,
    text: str,
    pcm_chunk_size: int,
):
    async for wav_data in _generate_sentence_wavs(speaker, text):
        pcm_bytes = wav_data.tobytes()
        for start in range(0, len(pcm_bytes), pcm_chunk_size):
            if await request.is_disconnected():
                return
            yield pcm_bytes[start : start + pcm_chunk_size]


async def _wav_stream_generator(
    request: Request,
    speaker: str,
    text: str,
):
    async for wav_data in _generate_sentence_wavs(speaker, text):
        with io.BytesIO() as wav_buffer:
            sf.write(wav_buffer, wav_data, 24000, format="WAV", subtype="PCM_16")
            payload = wav_buffer.getvalue()

        if await request.is_disconnected():
            return

        header = json.dumps(
            {
                "type": "sentence_wav",
                "sample_rate": 24000,
                "byte_length": len(payload),
            }
        ).encode("utf-8")
        yield len(header).to_bytes(4, "big") + header + payload


@asynccontextmanager
async def lifespan(app: FastAPI):
    global tts
    tts = IndexTTS(
        model_dir=args.model_dir, gpu_memory_utilization=args.gpu_memory_utilization
    )

    current_file_path = os.path.abspath(__file__)
    cur_dir = os.path.dirname(current_file_path)
    speaker_path = os.path.join(cur_dir, "assets/speaker.json")
    if os.path.exists(speaker_path):
        speaker_dict = json.load(open(speaker_path, "r"))

        for speaker, audio_paths in speaker_dict.items():
            audio_paths_ = []
            for audio_path in audio_paths:
                audio_paths_.append(os.path.join(cur_dir, audio_path))
            tts.registry_speaker(speaker, audio_paths_)
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    try:
        global tts
        if tts is None:
            return JSONResponse(
                status_code=503,
                content={"status": "unhealthy", "message": "TTS model not initialized"},
            )

        return JSONResponse(
            status_code=200,
            content={
                "status": "healthy",
                "message": "Streaming service is running",
                "timestamp": time.time(),
            },
        )
    except Exception as ex:
        return JSONResponse(
            status_code=503, content={"status": "unhealthy", "error": str(ex)}
        )


@app.get("/audio/voices")
async def tts_voices():
    current_file_path = os.path.abspath(__file__)
    cur_dir = os.path.dirname(current_file_path)
    speaker_path = os.path.join(cur_dir, "assets/speaker.json")
    if os.path.exists(speaker_path):
        speaker_dict = json.load(open(speaker_path, "r"))
        return speaker_dict
    return []


@app.post("/tts")
async def tts_api(request: Request):
    try:
        data = await request.json()
        text = data["text"]
        character = data["character"]
        _validate_request(character, text)

        global tts
        sr, wav = await tts.infer_with_ref_audio_embed(character, text)

        with io.BytesIO() as wav_buffer:
            sf.write(wav_buffer, wav, sr, format="WAV")
            wav_bytes = wav_buffer.getvalue()

        return Response(content=wav_bytes, media_type="audio/wav")

    except Exception as ex:
        tb_str = "".join(traceback.format_exception(type(ex), ex, ex.__traceback__))
        return JSONResponse(
            status_code=500, content={"status": "error", "error": str(tb_str)}
        )


@app.post("/tts_stream")
async def tts_stream_api(request: Request):
    try:
        data = await request.json()
        text = data["text"]
        character = data["character"]
        pcm_chunk_size = int(data.get("pcm_chunk_size", 4096))
        stream_mode = data.get("stream_mode", "pcm")
        _validate_request(character, text)

        headers = {
            "X-Audio-Sample-Rate": "24000",
            "X-Audio-Channels": "1",
            "X-Audio-Sample-Width": "2",
            "X-Stream-Mode": stream_mode,
        }

        if stream_mode == "sentence_wav":
            return StreamingResponse(
                _wav_stream_generator(request, character, text),
                media_type="application/octet-stream",
                headers=headers,
            )

        return StreamingResponse(
            _pcm_stream_generator(
                request=request,
                speaker=character,
                text=text,
                pcm_chunk_size=pcm_chunk_size,
            ),
            media_type="application/octet-stream",
            headers=headers,
        )

    except Exception as ex:
        tb_str = "".join(traceback.format_exception(type(ex), ex, ex.__traceback__))
        return JSONResponse(
            status_code=500, content={"status": "error", "error": str(tb_str)}
        )


@app.post("/audio/speech")
async def tts_api_openai(request: Request):
    try:
        data = await request.json()
        text = data["input"]
        character = data["voice"]
        _model = data["model"]
        _validate_request(character, text)

        global tts
        sr, wav = await tts.infer_with_ref_audio_embed(character, text)

        with io.BytesIO() as wav_buffer:
            sf.write(wav_buffer, wav, sr, format="WAV")
            wav_bytes = wav_buffer.getvalue()

        return Response(content=wav_bytes, media_type="audio/wav")

    except Exception as ex:
        tb_str = "".join(traceback.format_exception(type(ex), ex, ex.__traceback__))
        return JSONResponse(
            status_code=500, content={"status": "error", "error": str(tb_str)}
        )


@app.post("/audio/speech/stream")
async def tts_api_openai_stream(request: Request):
    try:
        data = await request.json()
        text = data["input"]
        character = data["voice"]
        pcm_chunk_size = int(data.get("pcm_chunk_size", 4096))
        _validate_request(character, text)

        headers = {
            "X-Audio-Sample-Rate": "24000",
            "X-Audio-Channels": "1",
            "X-Audio-Sample-Width": "2",
            "X-Stream-Mode": "pcm",
        }

        return StreamingResponse(
            _pcm_stream_generator(
                request=request,
                speaker=character,
                text=text,
                pcm_chunk_size=pcm_chunk_size,
            ),
            media_type="application/octet-stream",
            headers=headers,
        )
    except Exception as ex:
        tb_str = "".join(traceback.format_exception(type(ex), ex, ex.__traceback__))
        return JSONResponse(
            status_code=500, content={"status": "error", "error": str(tb_str)}
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=6006)
    parser.add_argument(
        "--model_dir",
        type=str,
        default=os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "checkpoints/Index-TTS-1.5-vLLM",
            )
        ),
    )
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.06)
    args = parser.parse_args()

    import uvicorn

    uvicorn.run(app=app, host=args.host, port=args.port)
