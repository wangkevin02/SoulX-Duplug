# bridge.py - HTTP/WebSocket 桥接 gRPC 服务
import asyncio
import json
import logging
from aiohttp import web
import aiohttp
import grpc
from grpc import aio
import cosyvoice_pb2
import cosyvoice_pb2_grpc

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
from config.runtime import get_cosyvoice_host_port
GRPC_HOST, GRPC_PORT = get_cosyvoice_host_port()


async def get_stub():
    channel = aio.insecure_channel(
        f'{GRPC_HOST}:{GRPC_PORT}',
        options=[
            ('grpc.max_send_message_length', 100 * 1024 * 1024),
            ('grpc.max_receive_message_length', 100 * 1024 * 1024),
        ]
    )
    return cosyvoice_pb2_grpc.CosyVoiceStub(channel), channel


async def ws_tts_handler(request: web.Request) -> web.WebSocketResponse:
    """WebSocket 端点：接收文本，流式返回 PCM 音频块"""
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    logging.info("WebSocket client connected")

    try:
        async for msg in ws:
            if msg.type == aio.web.WSMsgType.TEXT:  # type: ignore
                pass
            if msg.type == aiohttp.WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                except json.JSONDecodeError:
                    await ws.send_json({"error": "invalid json"})
                    continue

                text      = data.get("text", "").strip()
                spk_id    = data.get("spk_id", "")
                speed     = float(data.get("speed", 1.0))
                mode      = data.get("mode", "sft")          # sft | zero_shot_by_spk_id
                frontend  = data.get("text_frontend", True)

                if not text:
                    await ws.send_json({"error": "empty text"})
                    continue

                logging.info(f"TTS request: mode={mode} spk={spk_id} text={text[:30]}")

                # 构造 gRPC 请求
                if mode == "sft":
                    grpc_request = cosyvoice_pb2.Request(
                        tts_text=text,
                        stream=True,
                        speed=speed,
                        text_frontend=frontend,
                        format="pcm",
                        sft_request=cosyvoice_pb2.SFTRequest(spk_id=spk_id)
                    )
                elif mode == "zero_shot_by_spk_id":
                    grpc_request = cosyvoice_pb2.Request(
                        tts_text=text,
                        stream=True,
                        speed=speed,
                        text_frontend=frontend,
                        format="pcm",
                        zero_shot_by_spk_id_request=cosyvoice_pb2.ZeroShotBySpkIdRequest(
                            spk_id=spk_id
                        )
                    )
                else:
                    await ws.send_json({"error": f"unsupported mode: {mode}"})
                    continue

                stub, channel = await get_stub()
                try:
                    # 通知前端：开始传输
                    await ws.send_json({"event": "start", "sample_rate": 22050})

                    chunk_count = 0
                    async for response in stub.Inference(grpc_request):
                        if ws.closed:
                            break
                        audio_bytes = response.tts_audio
                        if audio_bytes:
                            # 发送二进制 PCM 数据
                            await ws.send_bytes(audio_bytes)
                            chunk_count += 1

                    # 通知前端：传输结束
                    if not ws.closed:
                        await ws.send_json({"event": "end", "chunks": chunk_count})
                    logging.info(f"TTS done, sent {chunk_count} chunks")

                except grpc.RpcError as e:
                    logging.error(f"gRPC error: {e}")
                    if not ws.closed:
                        await ws.send_json({"error": str(e)})
                finally:
                    await channel.close()

            elif msg.type == aiohttp.WSMsgType.ERROR:
                logging.error(f"WebSocket error: {ws.exception()}")
                break

    except Exception as e:
        logging.error(f"WebSocket handler error: {e}", exc_info=True)
    finally:
        logging.info("WebSocket client disconnected")

    return ws


async def index_handler(request: web.Request) -> web.FileResponse:
    return web.FileResponse('./index.html')


def main():
    import argparse
    parser = argparse.ArgumentParser(description="CosyVoice gRPC Bridge Server")
    parser.add_argument('--host', type=str, default=GRPC_HOST, help='gRPC server host')
    parser.add_argument('--port', type=int, default=GRPC_PORT, help='gRPC server port')
    args = parser.parse_args()
    app = web.Application()
    app.router.add_get('/', index_handler)
    app.router.add_get('/ws/tts', ws_tts_handler)

    # 允许跨域（开发用）
    import aiohttp_cors
    try:
        cors = aiohttp_cors.setup(app, defaults={
            "*": aiohttp_cors.ResourceOptions(allow_credentials=True,
                                               expose_headers="*",
                                               allow_headers="*")
        })
        for route in list(app.router.routes()):
            try:
                cors.add(route)
            except Exception:
                pass
    except ImportError:
        pass

    logging.info("Bridge server starting on http://0.0.0.0:8081")
    web.run_app(app, host='0.0.0.0', port=8081)


if __name__ == '__main__':
    main()
