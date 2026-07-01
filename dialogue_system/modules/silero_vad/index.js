// assets/vad_client.js

const WS_URL = "ws://localhost:8000/vad";
const SESSION_ID = crypto.randomUUID();
const SAMPLE_RATE = 16000;
const CHUNK_MS = 32; // 每帧 32ms → 512 samples（匹配 window_size_samples）

let ws, audioCtx, processor;

async function startVAD() {
  ws = new WebSocket(WS_URL);

  ws.onopen = () => console.log("[VAD] connected");

  // ── 接收 VAD 事件 ──────────────────────────────────────────────────
  ws.onmessage = ({ data }) => {
    const msg = JSON.parse(data);
    if (msg.type !== "vad_event") return;

    const { state, prev_state, speech_prob, duration_ms } = msg;
    console.log(`[VAD] ${prev_state} → ${state} | prob=${speech_prob} | ${duration_ms}ms`);

    // 根据状态做 UI 反馈
    switch (state) {
      case "speech_start":
        onSpeechStart();
        break;
      case "speech_end":
        onSpeechEnd(duration_ms);
        break;
      case "silence":
        onSilence();
        break;
    }
  };

  ws.onclose = () => console.log("[VAD] disconnected");

  // ── 麦克风采集 ────────────────────────────────────────────────────
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  audioCtx = new AudioContext({ sampleRate: SAMPLE_RATE });
  const source = audioCtx.createMediaStreamSource(stream);

  const chunkSize = Math.floor((SAMPLE_RATE * CHUNK_MS) / 1000); // 512
  processor = audioCtx.createScriptProcessor(chunkSize, 1, 1);

  processor.onaudioprocess = (e) => {
    if (ws.readyState !== WebSocket.OPEN) return;

    // Float32Array → Base64
    const pcm = e.inputBuffer.getChannelData(0);
    const bytes = new Uint8Array(pcm.buffer);
    const b64 = btoa(String.fromCharCode(...bytes));

    ws.send(
      JSON.stringify({
        type: "audio",
        session_id: SESSION_ID,
        audio: b64,
      })
    );
  };

  source.connect(processor);
  processor.connect(audioCtx.destination);
}

// ── 事件回调（按需实现）────────────────────────────────────────────
function onSpeechStart() {
  document.getElementById("status").textContent = "🎙️ 说话中...";
}
function onSpeechEnd(durationMs) {
  document.getElementById("status").textContent = `✅ 语音结束 (${durationMs.toFixed(0)}ms)`;
}
function onSilence() {
  document.getElementById("status").textContent = "🔇 静音";
}

// 重置会话
function resetSession() {
  if (ws?.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "reset", session_id: SESSION_ID }));
  }
}
