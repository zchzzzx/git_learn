# 模块 09：多 Agent 系统

> **建议时长**：5 天
>
> **核心目标**：理解多 Agent 协作的四种经典模式，能用 LangGraph 和 CrewAI 构建多 Agent 协作系统。

---

## 目录

- [1. 为什么需要多 Agent](#1-为什么需要多-agent)
- [2. 四种协作模式](#2-四种协作模式)
- [3. Supervisor/Worker 模式深入](#3-supervisorworker-模式深入)
- [4. 多 Agent 框架对比](#4-多-agent-框架对比)
- [5. 多 Agent 常见问题](#5-多-agent-常见问题)
- [实战练习](#实战练习)
- [小作业](#小作业)

---

## 1. 为什么需要多 Agent

### 1.1 单 Agent 的局限

单 Agent 的问题是：**一个 LLM 调用承担了所有角色**——分析、决策、校验。这导致：

- 单个 Prompt 过长（要包含所有约束和角色信息）→ 注意力分散
- 没有"第二意见"→ 幻觉无法自我纠正
- 专业能力不够→ 既要懂安全审计又要懂性能优化

### 1.2 多 Agent 的核心思想

**将一个复杂任务拆分为多个角色/视角，每个 Agent 只做自己擅长的子任务。**

```
单 Agent：
用户 → [翻译+润色+审核] → 输出（一个人做三件事，可能漏错）

多 Agent：
用户 → [翻译专家] → [润色专家] → [审核专家] → 输出（各司其职，互相检查）
```

### 1.3 什么时候不该用多 Agent

**重要原则：不要为用多用多 Agent。** 如果单 Agent + 好工具能完成，就不要引入多 Agent 的复杂性。

多 Agent 只在以下场景真正必要：
- 需要**专家视角分离**（安全审查 + 性能审查）
- 需要**制衡/辩论**（防止偏见或幻觉）
- 需要**并行独立子任务**（互不依赖的操作）
- 需要**角色扮演**（面试官 vs 候选人）

---

## 2. 四种协作模式

### 模式 1：流水线（Pipeline / Sequential）

```
Agent A → Agent B → Agent C → 最终结果

适用：有明确先后顺序的任务
示例：翻译 → 润色 → 审核
     研究员 → 写手 → 编辑
```

**特点**：
- 简单直观，容易理解和实现
- 前一个 Agent 的输出 = 后一个的输入
- 缺点：错误会传播（A 错了，B 和 C 基于错误信息继续）

### 模式 2：辩论（Debate）

```
Agent A ↔ Agent B → 仲裁者 → 结论

适用：需要多角度分析、防止单一偏见
示例：两个审查员从安全 vs 性能角度分析同一段代码
```

**特点**：
- 多元视角互相制衡
- 能发现单视角遗漏的问题
- 缺点：可能进入无限辩论循环

### 模式 3：层级（Supervisor / Worker）

```
          Supervisor（主控）
         /      |       \
    Worker1  Worker2  Worker3
    
Supervisor 分析任务 → 分配给不同 Worker → 收集结果 → 判断是否完成
```

**最通用的多 Agent 模式**，也是本模块的重点。

**特点**：
- 一个"大脑"协调整体流程
- 子 Agent 专注执行
- Supervisor 可以做质量检查、决定是否重做

### 模式 4：市场/竞标（Auction）

```
任务发布 → 多个 Agent 竞标 → 选择最优 → 执行

适用：需要选择最佳方案、动态分配工作
示例：多个代码生成 Agent 各自生成方案，选择最优的一个
```

---

## 3. Supervisor/Worker 模式深入

### 3.1 架构

```
                  ┌──────────────┐
                  │  Supervisor  │
                  │  (主控 Agent) │
                  └──┬───┬───┬──┘
                     │   │   │
          ┌──────────┘   │   └──────────┐
          ▼              ▼              ▼
    ┌──────────┐  ┌──────────┐  ┌──────────┐
    │ Coder    │  │ Reviewer │  │ Tester   │
    │ (写代码)  │  │ (审代码)  │  │ (写测试)  │
    └──────────┘  └──────────┘  └──────────┘
```

### 3.2 Supervisor 的决策逻辑

Supervisor 在每一轮需要回答："任务完成了吗？没完成的话，下一步交给谁？"

```python
def supervisor_node(state: TeamState) -> dict:
    prompt = f"""
你是团队主管。当前任务：{state['task']}

已完成的工作：
{json.dumps(state.get('results', {}), ensure_ascii=False)}

决定下一步：
- 如果任务完成，回复 FINISH
- 如果还需要写代码，回复 coder
- 如果需要审查代码，回复 reviewer
- 如果审查不通过需要修改，回复 coder
- 如果审查通过还需要写测试，回复 tester
"""
    response = llm.invoke(prompt)
    decision = response.content.strip().lower()
    return {"next_worker": decision}
```

### 3.3 Worker 的设计

每个 Worker 是一个独立的 Agent（有自己的 System Prompt）：

```python
def coder_worker(state: TeamState) -> dict:
    """程序员 Agent — 只负责写代码"""
    prompt = f"""你是一个程序员。根据以下需求编写代码。
需求：{state['task']}
已有的审查意见：{state.get('results', {}).get('review_feedback', '无')}

只输出代码（Markdown 代码块）。"""
    code = llm.invoke(prompt).content
    return {
        "results": {**state.get("results", {}), "code": code},
        "messages": [AIMessage(content=f"[Coder]\n{code}")],
    }


def reviewer_worker(state: TeamState) -> dict:
    """审查员 Agent — 审查代码质量"""
    code = state.get("results", {}).get("code", "")
    prompt = f"""你是一个代码审查员。审查以下代码：
1. 逻辑是否正确
2. 是否有安全漏洞
3. 是否有性能问题

如果代码没有问题，回复 "APPROVED"。
否则列出具体问题和修改建议。

代码：
{code}"""
    review = llm.invoke(prompt).content
    return {
        "results": {**state.get("results", {}), "review_feedback": review},
        "messages": [AIMessage(content=f"[Reviewer]\n{review}")],
    }
```

### 3.4 完整 LangGraph 实现

```python
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
from typing import TypedDict, Annotated, Literal

class TeamState(TypedDict):
    messages: Annotated[list, add_messages]
    task: str
    next_worker: str
    results: dict

# 构建图
team = StateGraph(TeamState)

team.add_node("supervisor", supervisor_node)
team.add_node("coder", coder_worker)
team.add_node("reviewer", reviewer_worker)

team.set_entry_point("supervisor")

def route(state: TeamState) -> Literal["coder", "reviewer", "__end__"]:
    decision = state.get("next_worker", "").lower()
    if "finish" in decision:
        return "__end__"
    if "reviewer" in decision:
        return "reviewer"
    return "coder"

team.add_conditional_edges("supervisor", route, {
    "coder": "coder",
    "reviewer": "reviewer",
    "__end__": END,
})

# Worker 完成后回到 Supervisor
team.add_edge("coder", "supervisor")
team.add_edge("reviewer", "supervisor")

app = team.compile()
```

---

## 4. 多 Agent 框架对比

| 框架 | 设计理念 | 核心机制 | 学习曲线 | 适用场景 |
|------|----------|----------|----------|----------|
| **LangGraph** | 图式编排 | StateGraph + Node + Edge | ⭐⭐⭐ | 自定义复杂工作流 |
| **CrewAI** | 角色扮演 | Agent(Role/Goal) + Task + Crew | ⭐ | 快速原型、内容创作 |
| **AutoGen** (微软) | 对话驱动 | ConversableAgent + GroupChat | ⭐⭐ | 代码生成与执行 |
| **MetaGPT** | SOP 驱动 | Role + Action + Environment | ⭐⭐⭐ | 模拟软件公司流程 |

### CrewAI 示例

```python
from crewai import Agent, Task, Crew

# 定义 Agent（角色扮演方式）
researcher = Agent(
    role="研究员",
    goal="深入研究{topic}，找出最核心的3个要点",
    backstory="你是一个资深技术研究员，擅长快速把握技术趋势。",
    llm=ChatOpenAI(model="gpt-4o"),
)

writer = Agent(
    role="技术写手",
    goal="将研究结果整理成一篇通俗易懂的教程",
    backstory="你擅长用简单语言解释复杂概念。",
    llm=ChatOpenAI(model="gpt-4o"),
)

# 定义 Task
research_task = Task(
    description="研究{topic}的核心理念和应用场景",
    agent=researcher,
    expected_output="3个核心要点的列表",
)

write_task = Task(
    description="基于研究结果，写一篇面向初学者的介绍文章",
    agent=writer,
    expected_output="一篇完整的教程文章",
)

# 组建团队
crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, write_task],
    process=Process.sequential,
)

result = crew.kickoff(inputs={"topic": "LangGraph Agent 开发"})
```

---

## 5. 多 Agent 常见问题

| 问题 | 表现 | 对策 |
|------|------|------|
| **无限对话循环** | 两个 Agent 互相"对"、"不，你对" | 设置最大轮次；Supervisor 做最终裁决 |
| **信息丢失** | A 的关键信息传入 B 时丢失 | 结构化传递（JSON）；强制摘要 |
| **任务漂移** | 聊着聊着偏离了原始任务 | 每轮开始前 review 原始任务 |
| **成本爆炸** | N 个 Agent × M 次调用 = N×M×Cost | 用便宜模型做 Worker；限制总 Token 预算 |
| **结果不一致** | 同一任务每次结果差异大 | Temperature 设低；关键步骤固定 Prompt |

---

## 实战练习

### 练习 1：手写 Supervisor 多 Agent（LangGraph）

实现 3.4 节的代码审查团队（coder + reviewer + supervisor），测试任务："写一个检测回文字符串的函数"。

### 练习 2：用 CrewAI 搭建内容创作团队

实现 4.1 节的研究员→写手→编辑流水线。

### 练习 3：辩论模式

实现两个 Agent 辩论"这段代码是否需要重构"，Arbiter 做最终裁定。

---

## 小作业

> **做一个"代码审查团队"**
>
> 要求：
> 1. **3 个 Agent**：
>    - 安全审查 Agent（SQL 注入、XSS、硬编码密钥等）
>    - 性能审查 Agent（N+1 查询、不必要的循环、算法复杂度）
>    - Supervisor Agent（收集审查结果，汇总报告）
> 2. **工作流**：
>    - 输入一段代码 → 安全和性能 Agent 并行审查 → Supervisor 汇总
>    - 如果有 Critical 问题 → Supervisor 要求修复 → 重新审查
>    - 通过 → 输出审查报告
> 3. **实现方式**：必须用 LangGraph（不用 CrewAI，因为要深入理解图式编排）
>
> **验收标准**：
> - [ ] 两个审查 Agent 并行工作
> - [ ] Supervisor 能判断是否需要重新审查
> - [ ] 报告按严重程度分级
> - [ ] 用 3 段有真实问题的代码测试

完成本模块后，继续 → [10-高级RAG.md](./10-高级RAG.md)
