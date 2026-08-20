# 模块 05：手写 Agent 循环

> **建议时长**：5 天（本路线最重要的模块！）
>
> **核心目标**：不依赖任何框架，用纯 Python 手写完整的 Agent 循环。这是理解 Agent 本质的必经之路。

---

## 目录

- [1. Agent 的本质到底是什么](#1-agent-的本质到底是什么)
- [2. ReAct 范式深入](#2-react-范式深入)
- [3. Agent 主循环设计](#3-agent-主循环设计)
- [4. 停止条件设计](#4-停止条件设计)
- [5. 上下文窗口管理](#5-上下文窗口管理)
- [6. 完整实现：手写 Agent](#6-完整实现手写-agent)
- [实战练习](#实战练习)
- [小作业](#小作业)

---

## 1. Agent 的本质到底是什么

### 1.1 一句话定义

**Agent = LLM + 工具 + 循环**

```
普通 LLM 调用： 输入 → LLM → 输出（一次完成）
Agent 调用：    输入 → LLM → 判断 → 调用工具 → 获取结果 → LLM → 判断 → ... → 输出（循环直到完成）
```

### 1.2 Agent 的五要素

```
┌─────────────────────────────────────────────────────┐
│                    AI Agent                          │
│                                                     │
│  1. 大脑（LLM）—— 推理和决策                        │
│  2. 工具（Tools）—— 可调用的外部能力                 │
│  3. 记忆（Memory）—— 保留信息                       │
│  4. 循环（Loop）—— 观察→思考→行动 的持续过程        │
│  5. 停止条件（Stopping Criteria）—— 何时结束        │
└─────────────────────────────────────────────────────┘
```

### 1.3 为什么必须手写？

在学 LangChain 之前先手写 Agent，原因如下：

1. **理解本质**：框架只是封装了循环——你得先知道循环是什么才能用好框架
2. **面试要求**：面试经常让手写 Agent 循环（伪代码或 Python）
3. **排错能力**：当 LangChain Agent 行为异常时，你知道是循环逻辑问题还是 Tool 问题
4. **不被框架绑定**：框架过时、换框架，但 Agent 循环原理不变

---

## 2. ReAct 范式深入

### 2.1 ReAct 完整流程

ReAct（Reasoning + Acting）是 Agent 最基础也最重要的运行范式：

```
Task: "在本地找出最大的 3 个 Python 文件"

Step 1:
  Thought: 我需要先搜索所有 Python 文件
  Action: search_files(pattern="*.py")
  Observation: ["main.py", "utils.py", "test_app.py", ...]（共 15 个文件）

Step 2:
  Thought: 需要获取每个文件的大小才能排序
  Action: get_file_size(path="main.py")
  Observation: {"path": "main.py", "size_bytes": 1234}

Step 3:
  Thought: 需要继续获取其他文件的大小
  Action: get_file_size(path="utils.py")
  Observation: {"path": "utils.py", "size_bytes": 5678}

... (重复)

Step N:
  Thought: 已获取所有文件大小，可以排序得出 Top 3
  Final Answer: 最大的 3 个文件是：
    1. utils.py (5.5 KB)
    2. main.py (1.2 KB)
    3. config.py (0.8 KB)
```

### 2.2 ReAct 每步的结构

```
Thought: 当前情况分析 + 下一步计划
Action: 工具名
Action Input: {"param1": "value1", ...}
Observation: 工具返回的结果

重复上述直到...
Thought: 任务已完成
Final Answer: 最终结果
```

### 2.3 Plan-and-Execute vs ReAct 对比

| 维度 | ReAct | Plan-and-Execute |
|------|-------|-------------------|
| **流程** | 走一步看一步 | 先做完整计划，再逐步执行 |
| **LLM 调用次数** | 多（每步都调） | 少（计划一次，执行 N 次） |
| **灵活性** | 高（能应对意外） | 低（计划可能是错的） |
| **Token 消耗** | 高 | 低 |
| **适用场景** | 不确定性高的任务 | 流程明确的任务 |

**实际最佳实践**：先用 Plan-and-Execute 做粗粒度规划，执行时用 ReAct 微调。

---

## 3. Agent 主循环设计

### 3.1 基本结构

```python
def agent_loop(task: str, tools: ToolRegistry, max_steps: int = 15) -> str:
    """Agent 主循环"""
    messages = build_initial_messages(task)

    for step in range(max_steps):
        # 1. 思考阶段：调用 LLM
        response = llm.chat(messages, tools=tools.schemas)
        message = response.choices[0].message

        # 2. 行动阶段：如果有 Tool Call，执行之
        if message.tool_calls:
            messages.append(message)
            for tc in message.tool_calls:
                result = tools.execute(tc)
                messages.append(build_tool_message(tc.id, result))
            continue  # 继续循环

        # 3. 结束阶段：LLM 给出了文本回复
        if message.content:
            return message.content

    return "任务超时：超过最大步数限制"
```

### 3.2 while True vs for 循环

```python
# 推荐：for 循环 + max_steps（天然防无限循环）
for step in range(max_steps):
    ...

# 不推荐：while True（容易忘记退出条件）
while True:
    ...
    if some_condition:
        break
```

### 3.3 循环中的状态管理

Agent 循环需要管理多种状态：

```python
class AgentState:
    messages: list[dict]          # 对话历史
    step_count: int               # 当前步数
    total_tokens: int             # 累计 Token 消耗
    tool_results: dict            # 各工具的执行结果
    task: str                     # 原始任务
    start_time: float             # 开始时间（用于超时判断）
```

---

## 4. 停止条件设计

### 4.1 五种停止机制

Agent 需要多层停止保护，防止无限循环或资源耗尽：

| 停止条件 | 触发方式 | 为什么需要 |
|----------|----------|-----------|
| **1. Final Answer** | LLM 输出文本（无 tool_call） | 正常的任务完成 |
| **2. 最大步数** | 超过 N 步（通常 10-20） | 防止 Agent 陷入死循环 |
| **3. Token 预算** | 累计 Token 超过阈值 | 控制成本，防止上下文溢出 |
| **4. 超时** | 总时间超过上限（秒） | 防止耗时过长 |
| **5. 无进展检测** | 连续 N 步没有新信息 | 防止 Agent "卡住" |

### 4.2 实现示例

```python
import time

class AgentStoppingCriteria:
    def __init__(self, max_steps=15, max_tokens=50000, timeout_seconds=300, stagnation_limit=5):
        self.max_steps = max_steps
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.stagnation_limit = stagnation_limit
        self.start_time = time.time()
        self.total_tokens = 0
        self.steps_without_progress = 0
        self.last_result_hash = None

    def check(self, step: int, response) -> str | None:
        """检查是否需要停止。返回 None 表示继续，返回字符串表示停止原因。"""
        # 检查 1：最大步数
        if step >= self.max_steps:
            return f"超过最大步数限制（{self.max_steps}步）"

        # 检查 2：Token 预算
        self.total_tokens += response.usage.total_tokens
        if self.total_tokens > self.max_tokens:
            return f"超过 Token 预算（{self.max_tokens}）"

        # 检查 3：超时
        if time.time() - self.start_time > self.timeout_seconds:
            return f"执行超时（{self.timeout_seconds}秒）"

        # 检查 4：无进展检测（简化版）
        message_hash = hash(str(response.choices[0].message.content)[:100])
        if message_hash == self.last_result_hash:
            self.steps_without_progress += 1
            if self.steps_without_progress >= self.stagnation_limit:
                return f"连续{self.stagnation_limit}步没有进展，可能存在循环"
        else:
            self.steps_without_progress = 0
        self.last_result_hash = message_hash

        return None
```

---

## 5. 上下文窗口管理

### 5.1 挑战

Agent 每轮都在往对话历史里加内容：
- 用户消息
- 模型消息（可能含 tool_calls）
- Tool 结果（可能很长！）

复杂 Agent 对话很容易突破 10K tokens。

### 5.2 三种管理策略

**策略 1：滑动窗口**
```
保留：System Prompt（始终保留）+ 最近 K 轮对话
丢弃：早期的中间步骤
```

**策略 2：摘要压缩**
```python
def summarize_history(old_messages: list[dict]) -> str:
    """用便宜模型将旧对话压缩为摘要"""
    prompt = "将以下对话历史压缩为200字以内的摘要，保留关键信息：\n"
    prompt += format_messages(old_messages)
    summary = cheap_llm(prompt)
    return f"[之前的操作摘要]\n{summary}"
```

**策略 3：分层管理**
```
- 核心记忆：任务目标、关键发现 → 始终保留
- 中间步骤：Tool 调用和结果 → 滑动窗口或摘要
- 杂项：模型的客套话 → 直接丢弃
```

---

## 6. 完整实现：手写 Agent

### 6.1 整体架构

```python
"""
手写 Agent 完整实现（约 150 行）

架构：
- Tool 定义层：Tool Schema（JSON）+ 实际函数
- 工具注册层：ToolRegistry（注册、查找、执行）
- Agent 循环层：主循环 + 停止条件 + Token 管理
- 上下文管理：滑动窗口 + 智能截断
"""

import json
import time
import hashlib
from typing import Callable, Optional
from openai import OpenAI

client = OpenAI()
```

### 6.2 完整代码

```python
# ==================== 工具注册表 ====================
class ToolRegistry:
    """管理所有工具的定义、注册和执行"""

    def __init__(self):
        self._tools: dict[str, Callable] = {}
        self._schemas: list[dict] = []

    def register(self, name: str, description: str, parameters: dict, func: Callable):
        """注册一个工具"""
        self._tools[name] = func
        self._schemas.append({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            }
        })

    def execute(self, tool_call) -> str:
        """执行工具并返回 JSON 字符串"""
        func_name = tool_call.function.name
        func_args = json.loads(tool_call.function.arguments)

        if func_name not in self._tools:
            return json.dumps({"error": f"未知工具: {func_name}"}, ensure_ascii=False)

        try:
            result = self._tools[func_name](**func_args)
            return json.dumps({"data": result}, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"error": str(e)}, ensure_ascii=False)

    @property
    def schemas(self) -> list[dict]:
        return self._schemas


# ==================== Agent 停止条件 ====================
class StoppingCriteria:
    def __init__(self, max_steps=15, max_tokens=50000, timeout=300, stagnation=5):
        self.max_steps = max_steps
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.stagnation_limit = stagnation
        self.start_time = time.time()
        self.total_tokens = 0
        self.stagnation_count = 0
        self.last_hash = ""

    def check(self, step: int, response) -> Optional[str]:
        """返回停止原因字符串，或 None 表示继续"""
        self.total_tokens += response.usage.total_tokens

        checks = [
            (step >= self.max_steps, f"超过最大步数({self.max_steps})"),
            (self.total_tokens > self.max_tokens, f"超过 Token 预算({self.max_tokens})"),
            (time.time() - self.start_time > self.timeout, f"超时({self.timeout}秒)"),
        ]

        for condition, message in checks:
            if condition:
                return message

        # 停滞检测
        current = hashlib.md5(
            str(response.choices[0].message.content)[:200].encode()
        ).hexdigest()
        if current == self.last_hash:
            self.stagnation_count += 1
            if self.stagnation_count >= self.stagnation_limit:
                return f"连续{self.stagnation_limit}步无进展"
        else:
            self.stagnation_count = 0
        self.last_hash = current

        return None


# ==================== Agent 主类 ====================
class SimpleAgent:
    """不依赖任何框架的通用 Agent"""

    def __init__(
        self,
        registry: ToolRegistry,
        system_prompt: str = "",
        model: str = "gpt-4o-mini",
    ):
        self.registry = registry
        self.system_prompt = system_prompt
        self.model = model

    def run(self, task: str, max_history: int = 30) -> dict:
        """运行 Agent 并返回完整结果"""
        stopping = StoppingCriteria()
        messages = []

        # 构建初始消息
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": task})

        step_log = []
        final_answer = ""

        for step in range(stopping.max_steps):
            # --- 思考阶段 ---
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self.registry.schemas,
            )
            msg = response.choices[0].message

            # --- 停止检测 ---
            stop_reason = stopping.check(step, response)
            if stop_reason:
                final_answer = f"[Agent 停止] {stop_reason}"
                break

            # --- 有 Tool Call？执行 ---
            if msg.tool_calls:
                messages.append(msg)
                for tc in msg.tool_calls:
                    result = self.registry.execute(tc)
                    step_log.append({
                        "step": step + 1,
                        "tool": tc.function.name,
                        "args": tc.function.arguments,
                        "result": result[:200],
                    })
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    })
                # 上下文管理：保留最近 max_history 条
                if len(messages) > max_history:
                    messages = self._truncate(messages, max_history)
                continue

            # --- 没有 Tool Call？任务完成 ---
            if msg.content:
                final_answer = msg.content
                break

            # 既没有 tool_call 也没有 content（极端情况）
            final_answer = "Agent 未能生成有效输出。"
            break

        return {
            "answer": final_answer,
            "steps": len(step_log),
            "log": step_log,
            "total_tokens": stopping.total_tokens,
        }

    def _truncate(self, messages: list, keep: int) -> list:
        """保留 system 消息 + 最近 keep 条"""
        system = [m for m in messages if m["role"] == "system"]
        rest = [m for m in messages if m["role"] != "system"]
        return system + rest[-keep:]


# ==================== 测试 ====================
if __name__ == "__main__":
    import os, glob

    registry = ToolRegistry()

    registry.register(
        name="search_files",
        description="搜索本地文件，支持通配符模式，如 '*.py'",
        parameters={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "通配符模式"},
                "directory": {"type": "string", "description": "搜索目录，默认当前目录"},
            },
            "required": ["pattern"],
        },
        func=lambda pattern, directory=".": {
            "files": list(glob.glob(os.path.join(directory, "**", pattern), recursive=True))[:20]
        },
    )

    registry.register(
        name="get_file_info",
        description="获取文件大小和修改时间",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
        func=lambda path: {
            "size_bytes": os.path.getsize(path),
            "modified": os.path.getmtime(path),
        },
    )

    agent = SimpleAgent(
        registry=registry,
        system_prompt="你是文件管理助手。使用工具完成任务后，给出清晰的结果。",
    )

    result = agent.run("在当前目录下找出最大的 3 个 Python 文件")
    print("最终答案：\n", result["answer"])
    print(f"\n步骤数：{result['steps']}")
    print(f"Token 消耗：{result['total_tokens']}")
```

---

## 实战练习

### 练习 1：追踪每一步的执行过程

在上面的 Agent 中添加详细的日志输出，每步打印：

```
[Step 1] Thought → Action: search_files(pattern="*.py") → 找到 12 个文件
[Step 2] Thought → Action: get_file_info(path="main.py") → 1234 bytes
...
```

### 练习 2：添加用户确认机制

修改 Agent，在某些操作（如删除文件）前征求用户确认：

```python
# 在 tool call 执行前
if func_name in ["delete_file", "rmdir"]:
    confirm = input(f"Agent 想要执行 {func_name}({func_args})。允许？(y/n): ")
    if confirm.lower() != "y":
        result = json.dumps({"error": "用户取消了操作"})
        continue
```

### 练习 3：对比不同模型的 Agent 表现

用同一个任务和同一套 Tool，分别测试 GPT-4o-mini 和 GPT-4o：
- 哪个步数更少？
- 哪个更准确？
- 成本差异多大？

---

## 小作业

> **手写通用 Agent ——"找出当前目录下最大的 3 个 Python 文件"**
>
> 要求：
> 1. 提供至少 3 个 Tool：`search_files`、`get_file_info`（大小+时间）、`list_directory`
> 2. Agent 能自主规划步骤（不需要你告诉它先搜再查大小）
> 3. 实现 3 种不同的停止条件
> 4. 输出每步的详细执行日志（Thought → Action → Observation）
> 5. **加分**：支持自然语言变体——"找最大的 Python 文件" 和 "找最近修改的文件" 都能正确执行
>
> **验收标准**：
> - [ ] Agent 不依赖任何框架（纯 Python + OpenAI SDK）
> - [ ] 能正确找出最大的 3 个文件
> - [ ] 每一步的执行日志清晰可读
> - [ ] 超过 15 步或 50K tokens 自动停止
> - [ ] 代码结构清晰（ToolRegistry / Agent / StoppingCriteria 分离）

完成本模块后，继续 → [06-Memory与对话管理.md](./06-Memory与对话管理.md)
