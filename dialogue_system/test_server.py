# server.py
import asyncio
import websockets

async def handle_client(websocket):
    ai_speak_task = None  # 用于保存 AI 说话的协程任务

    # 模拟 AI 生成并发送语音流的过程
    async def ai_speak():
        try:
            for i in range(1, 6):
                await websocket.send(f"[AI 语音帧 {i}/5]")
                print(f"AI: 发送语音帧 {i}/5")
                await asyncio.sleep(0.5) # 模拟 TTS 生成和网络传输的耗时
            print("AI: 说话完毕。")
        except asyncio.CancelledError:
            # 核心：捕获到取消信号，停止发送
            print("AI: 收到打断信号，停止当前说话！")

    # 持续监听客户端发来的数据 (RX Buffer)
    async for message in websocket:
        print(f"收到用户: {message}")

        # 【打断逻辑的核心】
        # 如果 AI 正在说话，且收到了用户的声音，立刻取消 AI 的说话任务
        if ai_speak_task and not ai_speak_task.done():
            # 模拟用户打断 AI 的场景：用户在 AI 说话时又说了话，AI 应该立刻停下来听用户的
            await asyncio.sleep(0.2) # 模拟网络延迟，确保打断发生在 AI 说话过程中
            ai_speak_task.cancel()

        # 模拟 VAD (语音活动检测)：如果用户说完了，AI 开始回复
        if message == "OVER":
            print("AI: 开始思考并回复...")
            # 启动一个独立的协程去发送数据 (TX Buffer)，不阻塞当前的接收循环
            ai_speak_task = asyncio.create_task(ai_speak())

async def main():
    port = 8081
    ip = "0.0.0.0"
    async with websockets.serve(handle_client, ip, port):
        print("WebSocket 服务端已启动在 {}:{}".format(ip, port))
        await asyncio.Future()  # 永久运行

if __name__ == "__main__":
    asyncio.run(main())
