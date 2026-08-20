# 模块 08：LangChain + LangGraph 精讲

> **建议时长**：5 天
>
> **核心目标**：掌握 LangChain 核心抽象和 LangGraph 图式 Agent 编程，能用 LangGraph 构建有状态的复杂 Agent 工作流。

---

## 目录

- [1. LangChain 的核心抽象](#1-langchain-的核心抽象)
- [2. LCEL 管道语法](#2-lcel-管道语法)
- [3. LangGraph 核心概念](#3-langgraph-核心概念)
- [4. 条件路由与分支](#4-条件路由与分支)
- [5. 状态管理深入](#5-状态管理深入)
- [6. 与手写 Agent 的对比](#6-与手写-agent-的对比)
- [实战练习](#实战练习)
- [小作业](#小作业)

---

## 1. LangChain 的核心抽象

### 1.1 LangChain 解决了什么问题？

回顾模块 5 你手写的 Agent，有很多样板代码：
- 对话历史的数组管理
- Tool Schema 和实际函数的手动映射
- Prompt 模板的字符串拼接
- 工具执行结果的手动拼接

**LangChain 就是把这些样板代码封装成可复用的抽象（Abstractions）。**

### 1.2 核心抽象速览

| 抽象 | 解决什么问题 | 类比 |
|------|-------------|------|
| **PromptTemplate** | Prompt 的变量化、结构化 | Python 的 f-string |
| **ChatModel** | 统一不同 LLM 的调用接口 | 数据库驱动（用同样的 SQL 操作 MySQL/PG） |
| **Chain** | 串联多个处理步骤 | Unix Pipeline `\|` |
| **Agent** | LLM 自主决策 + 工具调用 | 模块 5 的手写 Agent 循环 |
| **Tool** | 标准化工具的 Schema 和执行 | `@tool` 装饰器 |
| **Memory** | 对话历史的自动管理 | 带自动压缩的 `list[dict]` |
| **Retriever** | 统一的检索接口 | 不管你底层用 ChromaDB 还是 FAISS |
| **Document** | 标准化的文档数据结构 | `{content, metadata}` |

### 1.3 核心直觉

**LangChain 不提供新的"智能"——它只是把你在模块 4-7 手写的那些代码封装成了标准化的组件。** LLM 的推理能力来自模型本身，LangChain 负责的是"工程部分"：组合、串联、管理。

---

## 2. LCEL 管道语法

### 2.1 什么是 LCEL？

**LCEL（LangChain Expression Language）** 是 LangChain 的声明式组合语法。核心是 `|`（管道符）：

```python
# 读作："prompt 的输出 管道到 llm，llm 的输出 管道到 parser"
chain = prompt | llm | output_parser

# 等价于：
# def chain(input):
#     x = prompt.invoke(input)
#     y = llm.invoke(x)
#     return output_parser.invoke(y)
```

### 2.2 完整示例

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. 定义 Prompt 模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个{role}，使用{language}回答。"),
    ("user", "{input}"),
])

# 2. 定义 LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# 3. 定义输出解析器
parser = StrOutputParser()

# 4. 串联
chain = prompt | llm | parser

# 5. 调用
result = chain.invoke({
    "role": "Python 专家",
    "language": "中文",
    "input": "解释什么是装饰器",
})
print(result)
```

### 2.3 LCEL 的常用操作

```python
# 并行调用
from langchain_core.runnables import RunnableParallel

chain1 = prompt1 | llm | parser
chain2 = prompt2 | llm | parser
parallel = RunnableParallel(branch_a=chain1, branch_b=chain2)

# 条件分支
from langchain_core.runnables import RunnableBranch

branch = RunnableBranch(
    (lambda x: "退款" in x["input"], refund_chain),
    (lambda x: "产品" in x["input"], product_chain),
    default_chain,  # 默认
)

# 绑定工具
llm_with_tools = llm.bind_tools([tool1, tool2])
```

---

## 3. LangGraph 核心概念

### 3.1 为什么需要 LangGraph？

LCEL 适合**线性、无分支**的流程。但 Agent 的流程是**循环 + 条件分支**的：

```
LLM 思考 → 需要调用工具吗？
              ├── 是 → 执行工具 → 回到 LLM 思考
              └── 否 → 输出最终回答
```

**LangGraph 用图（Graph）来建模这种循环和有条件的流程。**

### 3.2 四个核心概念

| 概念 | 是什么 | 怎么用 |
|------|--------|--------|
| **StateGraph** | 定义图的共享状态 | `StateGraph(MyState)` |
| **Node** | 图中的处理节点（一个 Python 函数） | `graph.add_node("name", func)` |
| **Edge** | 普通边（固定路由 A→B） | `graph.add_edge("A", "B")` |
| **Conditional Edge** | 条件边（根据返回值路由） | `graph.add_conditional_edges(...)` |

### 3.3 状态（State）定义

```python
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage

class AgentState(TypedDict):
    # messages 使用 add_messages 注解 → 新消息自动追加而非覆盖
    messages: Annotated[list[BaseMessage], add_messages]
    # 其他字段默认会覆盖
    step_count: int
    task_description: str
```

`Annotated` 是 Python 的类型注解机制，LangGraph 用它来决定**节点返回的状态如何与现有状态合并**：
- `add_messages`：追加到列表
- 无注解（默认）：覆盖

### 3.4 节点（Node）函数

每个节点是一个接收 `State`、返回部分 State 更新的函数：

```python
def my_node(state: AgentState) -> dict:
    """节点函数：读取当前状态，返回要更新的字段"""
    # 读取状态
    last_msg = state["messages"][-1]
    current_step = state.get("step_count", 0)

    # 处理...
    result = do_something(last_msg)

    # 返回要更新的字段（不需要返回完整 State，只需返回变化的）
    return {
        "messages": [AIMessage(content=result)],
        "step_count": current_step + 1,
    }
```

### 3.5 图的完整构建

```python
from langgraph.graph import StateGraph, START, END

# 1. 创建图
graph = StateGraph(AgentState)

# 2. 添加节点
graph.add_node("think", think_node)
graph.add_node("execute_tool", tool_node)

# 3. 添加边
graph.add_edge(START, "think")     # 入口 → think
graph.add_conditional_edges(       # think 的出口有分支
    "think",
    should_continue,               # 路由函数
    {"continue": "execute_tool", "end": END}
)
graph.add_edge("execute_tool", "think")  # 工具执行完 → 回到 think

# 4. 编译
app = graph.compile()

# 5. 调用
result = app.invoke({
    "messages": [HumanMessage(content="北京天气怎么样？")],
    "step_count": 0,
})
```

### 3.6 完整 ReAct Agent（LangGraph 版）

```python
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from typing import TypedDict, Annotated, Literal

# ---- Tool 定义 ----
@tool
def get_weather(city: str) -> str:
    """查询城市天气"""
    data = {"北京": "晴 22°C", "上海": "多云 28°C"}
    return data.get(city, "未知城市")

# ---- State ----
class State(TypedDict):
    messages: Annotated[list, add_messages]

# ---- 初始化 ----
tools = [get_weather]
llm = ChatOpenAI(model="gpt-4o-mini").bind_tools(tools)
tool_map = {t.name: t for t in tools}

# ---- 节点 ----
def chatbot(state: State) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}

def tool_executor(state: State) -> dict:
    last_msg = state["messages"][-1]
    results = []
    for tc in last_msg.tool_calls:
        t = tool_map[tc["name"]]
        result = t.invoke(tc["args"])
        results.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
    return {"messages": results}

def router(state: State) -> Literal["tools", "__end__"]:
    last_msg = state["messages"][-1]
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return "tools"
    return "__end__"

# ---- 构建图 ----
graph = StateGraph(State)
graph.add_node("chatbot", chatbot)
graph.add_node("tools", tool_executor)
graph.set_entry_point("chatbot")
graph.add_conditional_edges("chatbot", router, {"tools": "tools", "__end__": END})
graph.add_edge("tools", "chatbot")

app = graph.compile()
```

---

## 4. 条件路由与分支

### 4.1 条件路由函数

```python
def router(state: State) -> str:
    """返回字符串，决定走哪条边"""
    # 返回的值必须匹配 add_conditional_edges 中定义的路由表
    ...

graph.add_conditional_edges(
    "source_node",
    router,
    {
        "route_a": "node_a",
        "route_b": "node_b",
        "route_c": "node_c",
    }
)
```

### 4.2 多意图路由实战

```python
# 智能客服路由
def classify_intent(state: State) -> str:
    last_msg = state["messages"][-1].content
    prompt = f"将以下用户消息分类为：refund/product/complaint/account\n消息：{last_msg}\n类别："
    intent = llm.invoke(prompt).content.strip().lower()
    return intent

graph.add_conditional_edges(
    "classify",
    classify_intent,
    {
        "refund": "refund_handler",
        "product": "product_handler",
        "complaint": "complaint_handler",
        "account": "account_handler",
    }
)
```

---

## 5. 状态管理深入

### 5.1 状态读取与更新

```python
# 读取：通过 state["key"]
# 更新：节点返回 dict，LangGraph 自动合并

# 追加 vs 覆盖
class MyState(TypedDict):
    messages: Annotated[list, add_messages]  # 追加
    counter: int                              # 覆盖
    metadata: dict                            # 覆盖

# 节点
def increment(state: MyState) -> dict:
    return {"counter": state["counter"] + 1}  # 覆盖 counter
```

### 5.2 状态持久化（Checkpointer）

```python
from langgraph.checkpoint.memory import MemorySaver

checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer)

# 带 thread_id 的调用（支持多用户/多对话隔离）
config = {"configurable": {"thread_id": "user_123_session_1"}}
result = app.invoke(initial_state, config)

# 同一 thread_id 的后续调用会恢复之前的状态
result = app.invoke({"messages": [HumanMessage(content="后续问题")]}, config)
```

---

## 6. 与手写 Agent 的对比

| 维度 | 手写 Agent（模块 5） | LangGraph Agent |
|------|---------------------|-----------------|
| **代码量** | ~150 行 | ~60 行 |
| **可读性** | 需理解循环逻辑 | 图结构一目了然 |
| **灵活性** | 完全自由 | 受框架约束但够用 |
| **调试** | 加 print | LangSmith 可视化 |
| **状态持久化** | 手动实现 | Checkpointer 一键 |
| **可扩展性** | 改循环代码 | 加节点 + 边 |
| **面试价值** | 高（理解原理） | 中（用框架） |

**关键认知**：学会了手写 Agent（模块 5）再学 LangGraph，你会觉得"LangGraph 真方便"而非"LangGraph 真神奇"——因为你知道它在帮你做什么。

---

## 实战练习

### 练习 1：LCEL Pipeline

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from pydantic import BaseModel, Field

# 构建一个翻译 + 润色 pipeline
prompt = ChatPromptTemplate.from_messages([
    ("system", "将以下文本翻译成{target_lang}，并保持原文风格。"),
    ("user", "{text}"),
])
llm = ChatOpenAI(model="gpt-4o-mini")
chain = prompt | llm | StrOutputParser()

print(chain.invoke({"target_lang": "英文", "text": "人生苦短，我用Python。"}))
```

### 练习 2：LangGraph 条件路由智能客服

实现 4.2 节的多意图路由客服系统，每个处理节点给出不同的回复。

### 练习 3：带 Checkpoint 的多轮对话

实现一个有持久化状态的 Agent，同一用户的多轮调用能保持上下文。

---

## 小作业

> **用 LangGraph 做一个"智能客服路由系统"**
>
> 要求：
> 1. 支持至少 4 种意图：退款、产品咨询、投诉、账户问题
> 2. 每种意图有不同的处理流程（至少 2 步）
> 3. 退款流程：确认订单号 → 确认退款方式 → 生成退款单号（模拟）
> 4. 使用 Checkpointer 持久化状态
> 5. 记录每一步的决策日志
>
> **验收标准**：
> - [ ] 意图分类准确
> - [ ] 退款流程有完整的 3 步
> - [ ] 同一用户多次调用保持上下文
> - [ ] 图结构清晰（能画出流程图）

完成本模块后，继续 → [09-多Agent系统.md](./09-多Agent系统.md)
