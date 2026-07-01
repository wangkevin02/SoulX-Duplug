# 对话系统重构 TODO

## 目标

- 将现有的两条对话路径统一为一个由编排器驱动的运行时。
- 将会话编排与模型及后端实现分离。
- 标准化模块接口，使新后端无需复制整个应用入口即可接入。
- 使中断、插话、待提交轮次、WebSocket 协议行为在所有流水线中保持一致。
- 提升健壮性、可观测性和可测试性。

---

## 当前问题

- 会话生命周期逻辑在 `app.py`、`omni_app.py`、`app_4_pipeline.py` 和 `silero_omni.py` 中重复存在。
- 流水线差异以独立应用文件的形式表达，而非可互换的模块。
- 对话历史存储在模型客户端内部，将状态管理与推理调用混为一谈。
- 取消与中断在不同流程中实现方式各异。
- WebSocket 消息结构标准化程度不足，不利于追踪和调试。
- 音频缓冲、预滚动和轮次终结逻辑嵌入在入口文件中，而非可复用的服务。

---

## 目标架构

```text
客户端传输层
  -> 会话传输层
  -> 会话编排器
     -> 轮次管理器
     -> 中断控制器
     -> 对话存储
     -> 流水线运行器
        -> VAD（语音活动检测）
        -> 对话引擎
           -> 级联引擎 -> ASR -> LLM
           -> Omni 引擎 -> SLM/Omni
        -> TTS（文本转语音）
  -> 事件发射器
```

---

## 重构 TODO

### 阶段一：稳定契约

- 为会话状态、轮次状态、音频块、文本增量和发射事件定义共享领域模型。
- 为 `VAD`、`ASR`、`DialogueEngine`、`TTS`、`ConversationStore`、`SessionTransport` 和 `Orchestrator` 定义抽象接口。
- 将所有后端特定代码迁移至统一适配器层下的适配器中。
- 停止在 `llm_client.py` 和 `omni_client.py` 中存储对话历史。

### 阶段二：统一编排

- 引入单一 `SessionOrchestrator`，负责拥有会话状态、取消令牌、待处理助手轮次及轮次转换。
- 引入 `TurnManager`，负责：
  - 预滚动缓冲
  - 话语开始检测
  - 话语终结/丢弃
  - 短片段过滤
- 引入 `InterruptController`，负责：
  - 中断当前生成
  - 中断当前播放
  - 记录中断时间戳
  - 安全轮换取消令牌

### 阶段三：规范化流水线

- 实现 `CascadeDialogueEngine`，用于 `VAD + ASR + LLM`。
- 实现 `OmniDialogueEngine`，用于 `VAD + SLM/Omni`。
- 使两种引擎产生相同的输出事件流。
- 保持 TTS 完全位于对话引擎的下游，以便纯文本和纯语音测试均可独立进行。

### 阶段四：标准化传输协议

- 标准化客户端输入事件类型：
  - `session.start`
  - `audio.config`
  - `audio.append`
  - `turn.stop`
  - `session.close`
- 标准化服务端输出事件类型：
  - `session.ready`
  - `state.changed`
  - `vad.event`
  - `asr.partial`
  - `user_turn.final`
  - `assistant.text.delta`
  - `assistant.text.final`
  - `assistant.audio.chunk`
  - `assistant.audio.stop`
  - `error`
  - `metrics.turn`
- 在所有服务端发射事件中添加 `session_id`、`turn_id`、`timestamp` 和可选的 `trace_id`。

### 阶段五：配置与依赖注入

- 用流水线工厂替换应用特定的单例构造方式。
- 引入运行时配置，声明：
  - 所选流水线类型
  - 每个模块的后端名称
  - 超时与重试策略
  - 采样率与音频格式
  - 连接池大小与并发限制
- 构建 `PipelineSpec`，使运行时选择以声明式方式表达，而非硬编码。

### 阶段六：健壮性

- 为每个远程后端添加健康检查接口。
- 为每个模块添加超时与重试策略。
- 确保每个适配器暴露 `reset()` 和 `close()` 语义。
- 在某个后端不可用时添加明确的降级模式行为。
- 添加每会话清理保证。

### 阶段七：可观测性与测试

- 添加包含 `session_id`、`turn_id`、`pipeline` 和后端名称的结构化日志。
- 添加以下指标：
  - 首个 Token 延迟
  - 首个音频延迟
  - 端到端轮次延迟
  - 中断次数
  - ASR 终结延迟
  - TTS 块节奏
- 为轮次状态转换添加单元测试。
- 添加适配器契约测试。
- 添加用于录制音频会话的回放测试框架。

---

## 建议的模块类型与基础接口

以下是推荐的模块分类及每类模块应支持的最小行为。

### 1. 领域模型

这些是所有模块共享的纯数据结构。

**必需类型：**

- `AudioChunk`
- `TurnInput`
- `VADDecision`
- `ASRPartial`
- `ASRResult`
- `AssistantEvent`
- `SessionState`
- `TurnState`
- `CancelToken`
- `TransportMessage`

**示例：**

```python
from dataclasses import dataclass
from enum import Enum
from typing import Literal, Optional
import numpy as np


class SessionState(str, Enum):
    IDLE = "IDLE"                           # 空闲
    LISTENING = "LISTENING"                 # 监听中
    USER_SPEAKING = "USER_SPEAKING"         # 用户说话中
    THINKING = "THINKING"                   # 思考中
    ASSISTANT_SPEAKING = "ASSISTANT_SPEAKING"  # 助手说话中
    INTERRUPTING = "INTERRUPTING"           # 中断中
    CLOSED = "CLOSED"                       # 已关闭


@dataclass
class AudioChunk:
    pcm: np.ndarray       # PCM 音频数据
    sample_rate: int      # 采样率
    timestamp_ms: int     # 时间戳（毫秒）


@dataclass
class TurnInput:
    turn_id: str                        # 轮次 ID
    audio: Optional[np.ndarray] = None  # 音频数据（可选）
    text: Optional[str] = None          # 文本内容（可选）
    sample_rate: Optional[int] = None   # 采样率（可选）


@dataclass
class VADDecision:
    speech_started: bool = False                    # 语音已开始
    speech_active: bool = False                     # 语音活跃中
    speech_ended: bool = False                      # 语音已结束
    barge_in: bool = False                          # 插话检测
    stream_audio: Optional[np.ndarray] = None       # 流式音频
    final_segment: Optional[np.ndarray] = None      # 最终片段
```

---

### 2. VAD 模块

**职责：**

- 接受流式音频块。
- 发射标准化的语音活动决策。
- 支持机器人说话感知，用于插话检测。
- 在会话和轮次之间重置内部状态。

**基础接口：**

```python
from typing import Protocol


class BaseVAD(Protocol):
    def bind_callbacks(self, status_callback=None, circle_callback=None) -> None:
        """绑定状态回调与循环回调"""
        ...

    def set_bot_speaking(self, is_speaking: bool) -> None:
        """设置机器人说话状态（用于插话检测）"""
        ...

    def process(self, audio_chunk: np.ndarray) -> VADDecision:
        """处理音频块，返回语音活动决策"""
        ...

    def reset(self) -> None:
        """重置内部状态"""
        ...

    def close(self) -> None:
        """释放资源"""
        ...

    def health_check(self) -> bool:
        """健康检查"""
        ...
```

**必须实现的方法：**

- `process()`
- `set_bot_speaking()`
- `reset()`
- `close()`
- `health_check()`

---

### 3. ASR 模块

**职责：**

- 在用户说话期间接受流式音频。
- 发射部分转录更新。
- 将一段话语终结为稳定结果。
- 每轮次结束后安全重置流状态。

**基础接口：**

```python
class BaseASR(Protocol):
    def bind_callbacks(self, partial_callback=None, status_callback=None) -> None:
        """绑定部分结果回调与状态回调"""
        ...

    def stream(self, audio_chunk: np.ndarray) -> list[dict]:
        """流式处理音频块，返回中间结果"""
        ...

    def finalize(self) -> "ASRResult":
        """终结当前话语，返回最终识别结果"""
        ...

    def reset(self) -> None:
        """重置流状态"""
        ...

    def close(self) -> None:
        """释放资源"""
        ...

    def health_check(self) -> bool:
        """健康检查"""
        ...
```

**必须实现的方法：**

- `stream()`
- `finalize()`
- `reset()`
- `close()`
- `health_check()`

**可选能力：**

- 词级时间戳
- 置信度
- 端点检测提示
- 语言识别

---

### 4. LLM / SLM 对话模块

**职责：**

- 接受标准化的轮次输入和对话上下文。
- 以后端无关的格式流式输出助手响应。
- 支持取消操作。
- 避免直接持有会话状态。

**基础接口：**

```python
from collections.abc import Iterator


class BaseDialogueEngine(Protocol):
    def supports_audio_input(self) -> bool:
        """是否支持音频输入"""
        ...

    def supports_text_input(self) -> bool:
        """是否支持文本输入"""
        ...

    def generate(
        self,
        session_id: str,
        turn_input: TurnInput,
        history: list[dict],
        cancel_token,
    ) -> Iterator["AssistantEvent"]:
        """生成助手响应事件流"""
        ...

    def health_check(self) -> bool:
        """健康检查"""
        ...
```

**必须实现的方法：**

- `generate()`
- `supports_audio_input()`
- `supports_text_input()`
- `health_check()`

> **重要规则：** 对话历史应作为参数传入，而非在内部作为真实来源存储。

---

### 5. TTS 模块

**职责：**

- 将助手文本流转换为 PCM 音频块。
- 支持在块粒度上进行中断。
- 标准化后端输出格式。

**基础接口：**

```python
class BaseTTS(Protocol):
    def synthesize(
        self,
        text: str,
        cancel_token=None,
        streaming: bool = True,
    ):
        """合成语音，支持流式输出与取消"""
        ...

    def get_output_sample_rate(self) -> int:
        """获取输出采样率"""
        ...

    def reset(self) -> None:
        """重置状态"""
        ...

    def close(self) -> None:
        """释放资源"""
        ...

    def health_check(self) -> bool:
        """健康检查"""
        ...
```

**必须实现的方法：**

- `synthesize()`
- `get_output_sample_rate()`
- `reset()`
- `close()`
- `health_check()`

**可选能力：**

- 说话人选择
- 韵律控制
- 语言/口音路由
- 文本规范化钩子

---

### 6. 对话存储

**职责：**

- 拥有每个会话的权威对话历史。
- 支持待处理助手轮次的提交或截断。
- 允许与后端无关的历史读写操作。

**基础接口：**

```python
class BaseConversationStore(Protocol):
    def add_user_turn(self, session_id: str, content) -> None:
        """添加用户轮次"""
        ...

    def add_assistant_turn(self, session_id: str, content: str) -> None:
        """添加助手轮次"""
        ...

    def get_history(self, session_id: str) -> list[dict]:
        """获取对话历史"""
        ...

    def truncate_pending_assistant_turn(
        self,
        session_id: str,
        played_ratio: float,
    ) -> None:
        """根据已播放比例截断待处理的助手轮次"""
        ...

    def clear_session(self, session_id: str) -> None:
        """清除会话数据"""
        ...
```

**必须实现的方法：**

- `add_user_turn()`
- `add_assistant_turn()`
- `get_history()`
- `clear_session()`

**推荐扩展：**

- 待处理轮次暂存
- 最大历史策略
- 相邻助手增量的合并策略

---

### 7. 轮次管理器

**职责：**

- 维护预滚动缓冲区。
- 决定话语何时开始、继续、丢弃或终结。
- 过滤过短或空的片段。

**基础接口：**

```python
class BaseTurnManager(Protocol):
    def remember_chunk(self, audio_chunk: np.ndarray) -> None:
        """记录音频块至预滚动缓冲区"""
        ...

    def on_vad_decision(self, decision: VADDecision) -> Optional[np.ndarray]:
        """根据 VAD 决策处理轮次逻辑，返回待处理音频（如有）"""
        ...

    def reset(self) -> None:
        """重置状态"""
        ...
```

**必须实现的方法：**

- `remember_chunk()`
- `on_vad_decision()`
- `reset()`

---

### 8. 中断控制器

**职责：**

- 持有当前生成的活跃取消令牌。
- 新轮次开始时安全轮换令牌。
- 记录中断时间，用于助手轮次截断。

**基础接口：**

```python
class BaseInterruptController(Protocol):
    def current_token(self):
        """获取当前取消令牌"""
        ...

    def interrupt(self) -> None:
        """触发中断"""
        ...

    def rotate(self):
        """轮换取消令牌"""
        ...

    def mark_interruption_time(self) -> float:
        """记录并返回中断时间戳"""
        ...

    def reset(self) -> None:
        """重置状态"""
        ...
```

**必须实现的方法：**

- `current_token()`
- `interrupt()`
- `rotate()`
- `mark_interruption_time()`
- `reset()`

---

### 9. 会话传输层

**职责：**

- 从 WebSocket 或其他通道读取客户端消息。
- 发射标准化的输出事件。
- 避免持有对话或轮次逻辑。

**基础接口：**

```python
class BaseSessionTransport(Protocol):
    async def accept(self) -> None:
        """接受连接"""
        ...

    async def receive(self) -> dict:
        """接收客户端消息"""
        ...

    async def send_event(self, event_type: str, data: dict) -> None:
        """发送事件消息"""
        ...

    async def send_audio(self, audio_bytes: bytes) -> None:
        """发送音频数据"""
        ...

    async def close(self) -> None:
        """关闭连接"""
        ...
```

**必须实现的方法：**

- `accept()`
- `receive()`
- `send_event()`
- `send_audio()`
- `close()`

---

### 10. 会话编排器

**职责：**

- 作为会话状态转换的唯一所有者。
- 协调 VAD、ASR、DialogueEngine、TTS 和传输层。
- 处理插话、手动停止、终结和清理。
- 无论选择何种后端，保持流水线行为一致。

**基础接口：**

```python
class BaseSessionOrchestrator(Protocol):
    async def on_connect(self) -> None:
        """处理连接建立"""
        ...

    async def on_audio_chunk(self, audio_chunk: np.ndarray) -> None:
        """处理音频块输入"""
        ...

    async def on_client_event(self, event: dict) -> None:
        """处理客户端事件"""
        ...

    async def close(self) -> None:
        """关闭会话并清理资源"""
        ...
```

**必须实现的方法：**

- `on_connect()`
- `on_audio_chunk()`
- `on_client_event()`
- `close()`

> **重要规则：** 这里应成为唯一决定会话状态转换的地方。

---

### 11. 流水线工厂

**职责：**

- 根据配置构建所有模块。
- 强制执行兼容性组合检查。
- 使运行时后端切换以声明式方式实现。

**基础接口：**

```python
class BasePipelineFactory(Protocol):
    def build(self, pipeline_spec: dict):
        """根据流水线规格构建完整流水线"""
        ...
```

**必须实现的方法：**

- `build()`

**推荐检查项：**

- 音频输入支持兼容性
- 采样率兼容性
- 输出格式兼容性
- 启动时后端健康检查

---

## 建议的目录结构

```text
dialogue_system/
  app/
    server.py               # 服务器入口
    transport_ws.py         # WebSocket 传输层
  domain/
    models.py               # 领域模型
    events.py               # 事件定义
    states.py               # 状态定义
  orchestrator/
    session_orchestrator.py # 会话编排器
    turn_manager.py         # 轮次管理器
    interrupt_controller.py # 中断控制器
  adapters/
    vad/                    # VAD 适配器
    asr/                    # ASR 适配器
    dialogue/               # 对话引擎适配器
    tts/                    # TTS 适配器
  store/
    conversation_store.py   # 对话存储
  factory/
    pipeline_factory.py     # 流水线工厂
  config/
    services.json           # 服务配置
    pipeline_specs.py       # 流水线规格
  tests/
    test_orchestrator.py        # 编排器测试
    test_turn_manager.py        # 轮次管理器测试
    test_adapter_contracts.py   # 适配器契约测试
```

---

## 推荐实现顺序

1. 创建领域模型和抽象接口。
2. 用适配器包装现有的 VAD、ASR、Omni、LLM 和 TTS 后端。
3. 提取 `ConversationStore`。
4. 提取 `TurnManager` 和 `InterruptController`。
5. 实现 `SessionOrchestrator`。
6. 用统一的服务器入口替换应用特定逻辑。
7. 添加测试和指标。

---

## 首次重构的非目标

- 不立即替换所有后端实现。
- 除非必要，不在同一次大改动中同时变更前端行为和事件语义。
- 不将业务重构与模型质量调优混合进行。
