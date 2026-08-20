# 模块 06：Memory 与对话管理

> **建议时长**：3 天
>
> **核心目标**：理解 Agent 记忆系统的三种类型及其实现，能构建带短期+长期记忆的 Agent。

---

## 目录

- [1. Memory 的三种类型](#1-memory-的三种类型)
- [2. 短期记忆：对话历史管理](#2-短期记忆对话历史管理)
- [3. 长期记忆：跨对话持久化](#3-长期记忆跨对话持久化)
- [4. 工作记忆：临时中间状态](#4-工作记忆临时中间状态)
- [5. 记忆架构设计模式](#5-记忆架构设计模式)
- [实战练习](#实战练习)
- [小作业](#小作业)

---

## 1. Memory 的三种类型

### 1.1 人类记忆类比

AGI 研究者常将 Agent Memory 类比人类记忆：

| Agent Memory | 人类类比 | 保留时长 | 容量 | 访问速度 |
|-------------|----------|----------|------|----------|
| **短期记忆** | 工作记忆（正在想的事） | 当前对话 | Context Window 大小 | 极快（在 Prompt 里） |
| **长期记忆** | 长期记忆（过去经历） | 数天/永久 | 理论上无限（向量库） | 较快（需检索） |
| **工作记忆** | 便签/草稿纸 | 当前任务 | 无硬性限制 | 极快 |

### 1.2 每种记忆存的什么？

```
短期记忆：
"用户刚才问了什么？我上一轮做了什么？"
→ ["帮我查天气", "调用了 get_weather，返回了 22°C", ...]

长期记忆：
"用户张三喜欢 Python，上次学完了 Module 4，错误率最高的是 X 概念"
→ "张三偏爱的语言：Python、Go"（向量存储中的一条记录）

工作记忆：
"当前任务：找最大的 3 个 Python 文件。已获取的文件大小：main.py=1234, utils=5678..."
→ {"current_task": "...", "collected_data": {...}, "pending_items": [...]}
```

### 1.3 为什么 Memory 对 Agent 至关重要？

无 Memory 的 Agent：每次对话从零开始，不记得用户是谁、之前干了什么。
有 Memory 的 Agent：能跨对话记住用户偏好，能利用历史经验改进当前决策。

---

## 2. 短期记忆：对话历史管理

### 2.1 本质

短期记忆就是 **Context Window 中的对话历史**。管理短期记忆 = 管理传给 LLM 的 messages 列表。

### 2.2 四种管理策略

| 策略 | 做法 | 优点 | 缺点 |
|------|------|------|------|
| **完整保留** | 不删任何消息 | 信息最全 | 迅速超出 Context Window |
| **滑动窗口** | 保留最近 N 条 | 简单，保证不超限 | 丢失早期关键信息 |
| **摘要压缩** | 旧消息 LLM 摘要 → 新消息保留 | 兼顾信息量和窗口限制 | 摘要可能丢失细节 |
| **重要性过滤** | 根据预定义规则保留关键消息 | 可控性强 | 规则难以覆盖所有情况 |

### 2.3 滑动窗口实现

```python
def sliding_window(messages: list[dict], keep_recent: int = 20) -> list[dict]:
    """保留 System Prompt + 最近 N 条消息"""
    system = [m for m in messages if m["role"] == "system"]
    rest = [m for m in messages if m["role"] != "system"]
    return system + rest[-keep_recent:]
```

### 2.4 摘要压缩实现

```python
def summarize_and_truncate(
    messages: list[dict],
    keep_recent: int = 8,
    summary_model: str = "gpt-4o-mini"
) -> list[dict]:
    """旧消息压缩为摘要 + 保留最近消息"""
    system = [m for m in messages if m["role"] == "system"]
    rest = [m for m in messages if m["role"] != "system"]

    if len(rest) <= keep_recent:
        return messages

    old = rest[:-keep_recent]
    recent = rest[-keep_recent:]

    # 压缩旧消息
    history_text = "\n".join([
        f"[{m['role']}] {str(m.get('content', str(m.get('tool_calls', ''))))[:200]}"
        for m in old
    ])

    summary = client.chat.completions.create(
        model=summary_model,
        messages=[{
            "role": "user",
            "content": f"将以下对话历史压缩为一段 200 字以内的摘要，只保留事实信息：\n{history_text}"
        }],
    ).choices[0].message.content

    return system + [
        {"role": "user", "content": f"[对话历史摘要]\n{summary}"}
    ] + recent
```

---

## 3. 长期记忆：跨对话持久化

### 3.1 长期记忆的工作流程

```
存入（Write Path）：
  对话内容 → 判断重要性 → 生成记忆文本 → Embedding → 存入向量库

取出（Read Path）：
  新对话开始 → 用户输入 → Embedding → 在向量库中检索 → 相关记忆注入 Prompt
```

### 3.2 关键设计决策

| 决策点 | 选项 | 权衡 |
|--------|------|------|
| **什么时候存** | 用户说"记住" | 可靠但需手动触发 |
| | 自动（每轮对话结束） | 方便但可能存无关内容 |
| | 智能判断（LLM 评估重要性） | 准确但多一次 API 调用 |
| **存什么** | 原始对话 | 信息最全但存储量大 |
| | LLM 摘要 | 精炼但可能丢失细节 |
| **怎么检索** | 语义相似度 | 标准做法 |
| | 语义 + 时间衰减 | 优先最近记忆 |
| | 语义 + 重要性权重 | 优先重要记忆 |
| **记忆更新** | 只追加 | 简单但可能重复 |
| | 覆盖更新 | 准确但需要匹配逻辑 |

### 3.3 完整实现

```python
import chromadb
import uuid
from datetime import datetime
from openai import OpenAI

client_openai = OpenAI()

class LongTermMemory:
    """基于 ChromaDB 的长期记忆系统"""

    def __init__(self, collection_name: str = "agent_memory", persist_path: str = "./memory_db"):
        self.chroma = chromadb.PersistentClient(path=persist_path)
        self.collection = self.chroma.get_or_create_collection(name=collection_name)

    def remember(self, content: str, importance: float = 0.5, metadata: dict = None) -> str:
        """存储一条记忆"""
        memory_id = str(uuid.uuid4())[:8]
        self.collection.add(
            documents=[content],
            metadatas=[{
                "timestamp": datetime.now().isoformat(),
                "importance": importance,
                **(metadata or {}),
            }],
            ids=[memory_id],
        )
        return memory_id

    def recall(self, query: str, top_k: int = 5, min_importance: float = 0.0) -> list[dict]:
        """检索相关记忆"""
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            # ChromaDB 支持元数据过滤
            # where={"importance": {"$gte": min_importance}}
        )

        memories = []
        if results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                memories.append({
                    "content": doc,
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                })
        return memories

    def forget(self, memory_id: str):
        """删除一条记忆"""
        self.collection.delete(ids=[memory_id])

    def summarize_and_remember(self, conversation: str) -> str:
        """自动总结对话并存入记忆"""
        summary = client_openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{
                "role": "user",
                "content": f"用一句话（50字以内）总结以下对话中的关键信息：\n{conversation}"
            }],
        ).choices[0].message.content

        return self.remember(summary)
```

### 3.4 在 Agent 中使用长期记忆

```python
class MemoryAugmentedAgent:
    def __init__(self, agent: SimpleAgent, memory: LongTermMemory):
        self.agent = agent
        self.memory = memory

    def chat(self, user_input: str, user_id: str = "default") -> str:
        # 1. 检索相关历史记忆
        relevant = self.memory.recall(user_input, top_k=3)
        memory_context = ""
        if relevant:
            memory_context = "## 相关历史信息\n"
            for m in relevant:
                memory_context += f"- {m['content']}（{m['metadata'].get('timestamp', '')}）\n"

        # 2. 注入到 System Prompt
        enhanced_task = f"{memory_context}\n## 当前问题\n{user_input}"

        # 3. 运行 Agent
        result = self.agent.run(enhanced_task)

        # 4. 自动存储新记忆
        self.memory.summarize_and_remember(
            f"用户: {user_input}\n助手: {result['answer'][:200]}"
        )

        return result["answer"]
```

---

## 4. 工作记忆：临时中间状态

### 4.1 本质

工作记忆是 Agent 在执行任务过程中产生的**临时中间数据**，不需要持久化，但需要在 Agent 运行期间快速访问。

### 4.2 典型场景

```
场景 1（数据收集）：
  任务："收集所有 Python 文件的大小并排序"
  需要暂存：[("main.py", 1234), ("utils.py", 5678), ...]

场景 2（待办清单）：
  任务："重构这三个文件"
  需要暂存：["已完成: main.py", "进行中: utils.py", "待做: config.py"]

场景 3（计算结果缓存）：
  不需要对同一个文件重复调用 get_file_info
  → 工作记忆中缓存结果
```

### 4.3 实现方式

```python
class WorkingMemory:
    """Agent 的工作记忆（临时暂存区）"""

    def __init__(self):
        self._store: dict[str, any] = {}
        self._scratchpad: list[str] = []

    def set(self, key: str, value: any):
        """存储一个工作变量"""
        self._store[key] = value

    def get(self, key: str, default=None):
        """获取工作变量"""
        return self._store.get(key, default)

    def note(self, text: str):
        """在便签本上记一笔"""
        self._scratchpad.append(text)

    def recent_notes(self, limit: int = 10) -> str:
        """获取最近的笔记"""
        return "\n".join(self._scratchpad[-limit:])

    def to_prompt_context(self) -> str:
        """把工作记忆转为可注入 Prompt 的文本"""
        parts = []
        if self._store:
            parts.append("## Working Data\n" + json.dumps(self._store, ensure_ascii=False))
        if self._scratchpad:
            parts.append("## Notes\n" + "\n".join(self._scratchpad[-20:]))
        return "\n\n".join(parts) if parts else ""

    def clear(self):
        """清空工作记忆（任务完成后调用）"""
        self._store.clear()
        self._scratchpad.clear()
```

---

## 5. 记忆架构设计模式

### 5.1 推荐架构

```
┌──────────────────────────────────────────────────┐
│                 Memory Manager                    │
│                                                  │
│  ┌──────────────┐  ┌──────────────┐             │
│  │ 短期记忆      │  │ 长期记忆      │             │
│  │ (messages[]) │  │ (ChromaDB)   │             │
│  │ 滑动窗口+摘要 │  │ 语义检索      │             │
│  └──────┬───────┘  └──────┬───────┘             │
│         │                 │                      │
│         └────────┬────────┘                      │
│                  ▼                               │
│         ┌──────────────┐                        │
│         │ 工作记忆      │                        │
│         │ (dict + list) │                       │
│         └──────────────┘                        │
│                  │                               │
│                  ▼                               │
│         注入到 LLM Prompt                        │
└──────────────────────────────────────────────────┘
```

### 5.2 完整集成

```python
class MemoryManager:
    """统一管理所有记忆类型"""

    def __init__(self, persist_path: str = "./memory_db"):
        self.short_term: list[dict] = []       # 短期记忆
        self.long_term = LongTermMemory(persist_path=persist_path)  # 长期记忆
        self.working = WorkingMemory()          # 工作记忆

    def build_system_prompt(self, base_prompt: str, user_input: str) -> str:
        """构建增强的 System Prompt"""
        parts = [base_prompt]

        # 注入长期记忆
        relevant = self.long_term.recall(user_input, top_k=3)
        if relevant:
            parts.append("\n## Relevant History")
            for m in relevant:
                parts.append(f"- {m['content']}")

        # 注入工作记忆
        wm = self.working.to_prompt_context()
        if wm:
            parts.append("\n" + wm)

        return "\n\n".join(parts)

    def add_to_short_term(self, message: dict):
        """添加消息到短期记忆"""
        self.short_term.append(message)
        # 超过 40 条自动压缩
        if len([m for m in self.short_term if m["role"] != "system"]) > 40:
            self.short_term = summarize_and_truncate(self.short_term)

    def save_to_long_term(self, content: str):
        """保存到长期记忆"""
        self.long_term.summarize_and_remember(content)

    def clear(self):
        """清空短期和工作记忆（新对话开始时调用）"""
        self.short_term = []
        self.working.clear()
```

---

## 实战练习

### 练习 1：带短期记忆的聊天 Agent

```python
class ChatAgentWithMemory:
    def __init__(self, system_prompt: str, max_history: int = 20):
        self.system_prompt = system_prompt
        self.max_history = max_history
        self.history: list[dict] = []

    def chat(self, user_input: str) -> str:
        self.history.append({"role": "user", "content": user_input})

        messages = [{"role": "system", "content": self.system_prompt}]
        messages += self.history[-self.max_history:]

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
        )
        reply = response.choices[0].message.content

        self.history.append({"role": "assistant", "content": reply})
        return reply

    def clear(self):
        self.history = []


# 测试
agent = ChatAgentWithMemory("你是一个友好的助手，记住用户之前说的内容。")
print(agent.chat("我叫张三，我喜欢 Python"))
print(agent.chat("我还喜欢 Go 语言"))
print(agent.chat("我叫什么？我喜欢哪些编程语言？"))  # 应该记住
```

### 练习 2：长期记忆检索实验

用模块 3 中学到的 ChromaDB，存储 20 条"用户画像"记忆（姓名、偏好、历史话题），然后在新对话中检索并验证检索质量。

### 练习 3：工作记忆缓存

在 Agent 循环中实现一个缓存层：如果 `get_file_info("main.py")` 已经调用过，直接从工作记忆返回结果，不重复调用。

---

## 小作业

> **做一个"学习助手"Agent，实现完整的记忆系统**
>
> 要求：
> 1. **短期记忆**：记住当前对话上下文，支持 `/clear` 清除
> 2. **长期记忆**：每次对话结束后，总结学习内容存入 ChromaDB
> 3. **记忆召回**：下次开始时检索相关历史，主动关联：
>    "你上次学过 Python 装饰器，今天讲的闭包和它有关联..."
> 4. **工作记忆**：记录当前学习会话中做错的题、薄弱概念
> 5. **记忆管理**：支持 `/remember` 显式存储、`/forget all` 清除所有记忆
>
> **验收标准**：
> - [ ] 跨对话能记住用户学过的内容和偏好
> - [ ] 新对话能主动关联历史内容
> - [ ] 三种记忆类型分离清晰

完成本模块后，继续 → [07-RAG基础.md](./07-RAG基础.md)
