# 模块 01：LLM 与大模型基座

> **建议时长**：3 天
>
> **核心目标**：理解大模型的基本原理（不需要手写 Transformer），能用代码与 LLM 交互，掌握 Token 和成本概念。

---

## 目录

- [1. 大语言模型（LLM）是什么](#1-大语言模型llm是什么)
- [2. Transformer 架构概述](#2-transformer-架构概述)
- [3. Token 与分词详解](#3-token-与分词详解)
- [4. GPT 系列演进史](#4-gpt-系列演进史)
- [5. Context Window 详解](#5-context-window-详解)
- [6. 主流模型对比与选型](#6-主流模型对比与选型)
- [7. API 调用实战](#7-api-调用实战)
- [8. 推理成本详解](#8-推理成本详解)
- [实战练习](#实战练习)
- [小作业](#小作业)

---

## 1. 大语言模型（LLM）是什么

### 1.1 基本概念

**大语言模型（Large Language Model, LLM）** 是一种基于深度学习的自然语言处理模型，具有以下特征：

- **大**：参数量达到数十亿到数千亿级别（GPT-4 估计约 1.8 万亿参数）
- **语言**：核心能力是理解和生成人类语言
- **模型**：数学上是一个概率函数——给定前面的文本，预测下一个 token 的概率分布

### 1.2 LLM 的本质：下一个 Token 预测器

从根本上讲，LLM 做的事情非常简单：

```
输入："中国的首都是"
输出：下一个 token 最可能是 "北京"
```

每次只预测**一个 token**。通过不断把预测的 token 加回输入再预测，就形成了连续的文本生成（自回归生成）。

```
第1步："中国的首都是" → "北京"
第2步："中国的首都是北京" → "，"
第3步："中国的首都是北京，" → "位于"
第4步："中国的首都是北京，位于" → "华北"
...
```

### 1.3 为什么"预测下一个词"能产生智能？

这是很多人的困惑。关键在于 **Scale（规模）**：

- 当模型参数足够大（千亿级别）、训练数据足够多（万亿 tokens），"预测下一个词"这个简单任务逼出了模型对语言的深层理解。
- 为了准确预测下一个词，模型不得不理解：语法、事实知识、逻辑推理、上下文关联、甚至数学计算。
- 这被称为**涌现能力（Emergent Abilities）**——当规模超过某个阈值，模型突然展现出在较小模型上不存在的能力。

### 1.4 训练阶段（简要了解）

| 阶段 | 做什么 | 学到了什么 |
|------|--------|-----------|
| **预训练（Pre-training）** | 在海量文本上预测下一个 token | 语言知识、世界知识、基础推理 |
| **指令微调（Instruction Tuning）** | 用高质量的"指令-回答"对训练 | 遵循人类指令的能力 |
| **RLHF（人类反馈强化学习）** | 人类对模型输出打分，模型学习偏好 | 有用性、无害性、诚实性 |

---

## 2. Transformer 架构概述

### 2.1 为什么需要 Transformer？

在 Transformer 之前，处理文本主要用 RNN/LSTM，它们的问题：

- **串行处理**：必须按顺序一个词一个词处理，无法并行
- **长距离遗忘**：处理到第 100 个词时，第 1 个词的信息已经模糊了

Transformer 在 2017 年通过论文 [Attention Is All You Need](https://arxiv.org/abs/1706.03762) 提出，核心创新是 **Self-Attention 机制**。

### 2.2 Self-Attention 直觉理解

**Self-Attention 让每个词可以看到句子中的所有其他词，并计算"我应该关注哪些词"。**

举例："*这只猫吃了鱼，因为它饿了*"

对于"它"这个词：
- Self-Attention 计算出"它"与"猫"的关联权重最高（0.8）
- "它"与"鱼"的关联权重较低（0.1）
- "它"与"吃了"的关联权重更低（0.05）

这样模型就理解了"它"指的是"猫"，而不是"鱼"。

**计算过程（直觉版，不要求背公式）：**

```
1. 每个词生成三个向量：
   - Query（查询）："我在找什么相关信息？"
   - Key（键）：  "我是什么信息？"
   - Value（值）： "我的实际内容是什么？"

2. 用 Query 去匹配所有词的 Key → 得到注意力权重

3. 用权重对 Value 加权求和 → 得到这个词的上下文表示
```

### 2.3 Multi-Head Attention

单头注意力只看一种"关系"，多头注意力同时看多种关系：

```
Head 1: 语法关系（主谓宾）
Head 2: 指代关系（代词→实体）
Head 3: 语义关系（同义/反义）
Head 4: 位置关系（相邻/远距离）
...

多头的输出拼接在一起 → 综合理解
```

### 2.4 Encoder 与 Decoder

| 组件 | 做什么 | 代表模型 |
|------|--------|----------|
| **Encoder（编码器）** | 理解输入文本，生成上下文表示 | BERT、RoBERTa |
| **Decoder（解码器）** | 基于上下文逐 token 生成输出 | GPT 系列 |
| **Encoder-Decoder** | 理解输入 + 生成输出 | T5、BART |

GPT 系列只用 Decoder。它从左到右逐 token 生成，每个新 token 可以看到**之前**所有 token（这叫 Causal Attention / 因果注意力）。

### 2.5 关键概念速查

| 术语 | 一句话解释 |
|------|-----------|
| **Self-Attention** | 每个词看所有词，计算跟谁最相关 |
| **Multi-Head Attention** | 多组 Self-Attention 并行，捕捉不同维度的关系 |
| **Causal Attention** | GPT 用的注意力，只能看前面的不能看后面的 |
| **Feed-Forward Network（FFN）** | 每个 Attention 层后面接的全连接网络，存储知识 |
| **Layer Normalization** | 归一化层，稳定训练和推理 |
| **Residual Connection** | 残差连接，让深层网络不退化 |
| **Positional Encoding** | 位置编码，让模型知道词的顺序（因为 Attention 本身不感知顺序） |

---

## 3. Token 与分词详解

### 3.1 什么是 Token？

**Token 是 LLM 处理文本的最小语义单位。** 它不是字符，不是单词，而是处于中间粒度的"子词（Subword）"。

```
"Hello world"               → ["Hello", " world"]           (2 tokens)
"I love programming"        → ["I", " love", " programming"] (3 tokens)
"unbelievable"              → ["un", "believe", "able"]      (3 tokens)
"你好世界"                   → ["你好", "世界"]               (2 tokens)
"人工智能"                   → ["人工智能"]                   (1 token，中文常见词通常 1-2 tokens)
```

### 3.2 BPE（Byte Pair Encoding）算法

BPE 是最主流的分词算法，GPT 系列都基于它。

**核心思想**：从字符级别开始，逐步合并出现频率最高的相邻符号对。

```
假设训练文本中只有："low"×5, "lower"×2, "newest"×6, "widest"×3

初始词汇表：l, o, w, e, r, n, s, t, i, d

第1步：统计相邻对频率
  "l"+"o" 出现 7 次（low×5 + lower×2）
  "o"+"w" 出现 7 次
  "e"+"s" 出现 9 次（newest×6 + widest×3）
  "s"+"t" 出现 9 次
  → 合并 "e"+"s" → "es"

第2步：合并 "es"+"t" → "est"
...

最终词汇表包含：单个字符 + 常见子词 + 完整常见词
```

### 3.3 Token 与语言的关系

| 语言 | 每词平均 Token 数 | 说明 |
|------|-------------------|------|
| 英语 | ~0.75 | "apple" = 1 token, "understanding" ≈ 2 tokens |
| 中文 | ~0.5 个汉字/token | "人工智能" = 1-2 tokens |
| 日语 | ~1-2 tokens/词 | 假名和汉字编码效率不同 |

### 3.4 Token 计数工具

**tiktoken** 是 OpenAI 开源的 Python 分词库：

```python
import tiktoken

# 获取 GPT-4 的编码器
encoding = tiktoken.encoding_for_model("gpt-4")

# 编码
tokens = encoding.encode("Hello, world!")
print(tokens)      
print(len(tokens))    

# 解码
text = encoding.decode(tokens)
print(text)            # "Hello, world!"

# 不同模型的编码器
# tiktoken.encoding_for_model("gpt-4")       → cl100k_base（GPT-4/GPT-3.5）
# tiktoken.encoding_for_model("gpt-4o")      → o200k_base（GPT-4o，中文效率更高）
# tiktoken.get_encoding("cl100k_base")        → 直接按编码器名获取
```

---

## 4. GPT 系列演进史

| 模型 | 时间 | 关键变化 | 对 Agent 开发的意义 |
|------|------|----------|-------------------|
| **GPT-3** | 2020 | 175B 参数，Few-shot Learning | 证明了大模型的"涌现能力" |
| **GPT-3.5 / ChatGPT** | 2022 | 指令微调 + RLHF，会"听话"了 | Agent 需要模型严格遵循指令 |
| **GPT-4** | 2023 | 多模态，推理大幅提升，128K 上下文 | Agent 处理复杂任务的基础 |
| **GPT-4 Turbo** | 2023 | 更便宜更快，JSON Mode | Agent 开发性价比大幅提升 |
| **GPT-4o** | 2024 | 原生多模态，Function Calling 成熟 | 当前做 Agent 开发的首选模型 |

**对 Agent 开发最重要的变化**：GPT-3.5 → GPT-4 的**指令跟随能力**质变。Agent 需要模型严格按照指定格式输出工具调用、遵循行为约束——GPT-3.5 经常"放飞自我"，GPT-4+ 可靠得多。

---

## 5. Context Window 详解

### 5.1 基本概念

**Context Window（上下文窗口）** 是模型一次能处理的最大 token 数，**包括输入和输出**。

```
Context Window = 输入 tokens + 输出 tokens

GPT-4 Turbo: 128K tokens（约 96000 个英文单词，或一本书的篇幅）
Claude 4:    200K tokens
Gemini 2.5:  1M tokens（实验性）
```

### 5.2 为什么 Context Window 重要？

Agent 每轮对话都在往 Context Window 里塞东西：
- System Prompt
- 每轮用户消息
- 每轮模型回复
- **每次工具调用的参数和结果**

一个复杂的 Agent 对话可能轻松积累数万 tokens。如果超出 Context Window：
- 最早的对话被截断（模型"忘记"最初的任务）
- 或者 API 直接报错

### 5.3 Context Window 不是"模型真的理解了 128K"

值得注意的是：
- 模型在长上下文的**开头和结尾**表现最好
- 中间部分容易被忽略（"Lost in the Middle" 现象）
- 超长上下文下，推理能力会下降

这对 Agent 开发的启示：关键信息放在 System Prompt 或最近的消息中。

---

## 6. 主流模型对比与选型

### 6.1 模型能力概览

| 模型 | 开发商 | 优势 | 劣势 | 适合场景 |
|------|--------|------|------|----------|
| **GPT-4o** | OpenAI | 综合最强，Function Calling 最成熟，生态最好 | 国内访问不便，成本较高 | 复杂 Agent、高精度任务 |
| **GPT-4o-mini** | OpenAI | 极便宜（约为 GPT-4o 的 1/20），速度快 | 复杂推理较弱 | 调试、分类、简单任务 |
| **Claude 4 Opus** | Anthropic | 超长上下文（200K），代码和写作极强 | Tool Use 略逊 OpenAI | 代码分析、长文档处理 |
| **Claude 4 Sonnet** | Anthropic | 性价比高，速度快 | — | 日常 Agent 开发 |
| **Gemini 2.5 Pro** | Google | 百万级上下文，多模态原生 | Agent 生态仍在建设 | 多模态、超长文档 |
| **DeepSeek-V3** | DeepSeek | 国产最强，推理强，便宜 | API 稳定性波动 | 中文场景、成本敏感 |
| **通义千问 Qwen** | 阿里 | 国内部署方便，免费额度多 | 英文较弱 | 中文 Agent、国内合规 |

### 6.2 学习阶段推荐

```
调试和大量实验阶段：GPT-4o-mini（便宜）或 DeepSeek（国内方便）
验证效果阶段：GPT-4o（效果最好，生态最成熟）
代码分析场景：Claude 4 Sonnet
中文优先场景：DeepSeek 或 通义千问
```

---

## 7. API 调用实战

### 7.1 Message 角色体系

OpenAI Chat Completions API 使用三种消息角色：

| Role | 用途 | 示例 |
|------|------|------|
| **system** | 设定 AI 的行为、角色、约束 | "你是一个 Python 专家" |
| **user** | 用户的输入 | "帮我写一个排序函数" |
| **assistant** | 模型的历史回复 | "可以使用 sorted() 函数..." |

**第四种角色 `tool`** 用于工具调用（模块 4 详细讲解）。

### 7.2 关键参数

| 参数 | 含义 | 默认值 |
|------|------|--------|
| **temperature** | 控制随机性，0=确定，2=非常随机 | 1.0 |
| **max_tokens** | 限制输出的最大 token 数 | 无限制 |
| **top_p** | 核采样，只从累计概率达到 top_p 的 token 中选择 | 1.0 |
| **stream** | 是否流式输出 | false |
| **stop** | 遇到指定字符串时停止生成 | 无 |

**Agent 开发中 temperature 的推荐设置**：
- 工具调用/代码生成：temperature=0（需要精确性）
- 创意生成/对话：temperature=0.7（适度灵活）
- 逻辑推理：temperature=0.3

---

## 8. 推理成本详解

### 8.1 计价方式

LLM API 按 token 计价，输入和输出分开计费：

```
总费用 = 输入 tokens × 输入单价 + 输出 tokens × 输出单价
```

**输出通常比输入贵 3-10 倍**。因为输出需要逐 token 生成（自回归），计算量更大。

### 8.2 主流模型价格（2025 年参考）

| 模型 | 输入价格（$/1M tokens） | 输出价格（$/1M tokens） |
|------|------------------------|------------------------|
| GPT-4o | $2.50 | $10.00 |
| GPT-4o-mini | $0.15 | $0.60 |
| Claude 4 Sonnet | $3.00 | $15.00 |
| DeepSeek-V3 | ¥1.00 | ¥2.00 |

### 8.3 Agent 场景的成本估算

```
一次典型的 Agent 对话：
- 10 轮交互
- 每轮平均 2000 输入 tokens + 500 输出 tokens
- 使用 GPT-4o

输入：10 × 2000 = 20,000 tokens → $0.05
输出：10 × 500  =  5,000 tokens → $0.05
单次对话总计：约 $0.10

每天 50 次对话 → 约 $5
一个月（22 个工作日）→ 约 $110
```

**控制成本的策略**：
1. 调试阶段用 GPT-4o-mini（成本仅为 GPT-4o 的约 1/20）
2. 设置月度消费上限（OpenAI Dashboard → Billing → Usage limits）
3. 合理管理 Context Window，用摘要替代完整历史

---

## 实战练习

### 练习 1：用 Python requests 直接调用 API

```python
"""直接使用 HTTP 请求调用 OpenAI API —— 理解底层协议"""
import requests
import os

API_KEY = os.environ.get("DEEPSEEK_API_KEY")
API_URL = "https://api.deepseek.com/v1/chat/completions"

response = requests.post(
    API_URL,
    headers={
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    },
    json={
        "model": "deepseek-v4-pro",  # 选择模型
        "messages": [
            {"role": "system", "content": "你是一个喜欢玩网络烂梗回答问题的AI助手。"},#可以规定ai的行为风格
            {"role": "user", "content": "用一句话解释什么是 API。"},
        ],
        "temperature": 0.7,
    },
)

data = response.json()
print("回复内容：", data["choices"][0]["message"]["content"])
print("输入 tokens：", data["usage"]["prompt_tokens"])
print("输出 tokens：", data["usage"]["completion_tokens"])
print("总 tokens：", data["usage"]["total_tokens"])
```

### 练习 2：用 tiktoken 计算 token 消耗

```python
"""用 tiktoken 精确计算文本会消耗多少 tokens"""
import tiktoken

# 获取 GPT-4 的编码器
encoding = tiktoken.encoding_for_model("gpt-4")

# 测试不同文本的 token 数
texts = [
    "Hello, world!",
    "AI Agent 是一种能够自主感知环境、做出决策并执行行动的智能系统。",
    "def hello(): print('Hello, World!')",
    "请用 200 字介绍人工智能的发展历史。",
]

for text in texts:
    token_count = len(encoding.encode(text))
    print(f"文本 ({len(text)} 字符) → {token_count} tokens")
    print(f"  原文：{text[:60]}...")
    print()

# 估算翻译任务的成本
long_text = """人工智能（Artificial Intelligence，简称 AI）是计算机科学的一个分支，
它企图了解智能的实质，并生产出一种新的能以人类智能相似的方式做出反应的智能机器。""" * 100

tokens = len(encoding.encode(long_text))
cost_gpt4o_input = tokens / 1_000_000 * 2.50  # 输入价格 $2.50/1M
print(f"长文本：{len(long_text)} 字符，{tokens} tokens")
print(f"GPT-4o 输入成本：${cost_gpt4o_input:.4f}")
```

### 练习 3：用 OpenAI SDK 封装对话客户端

```python
"""用官方 Python SDK 创建一个简单的对话客户端"""
from openai import OpenAI
import os

client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1"
)


class ChatClient:
    """一个简单的 LLM 对话客户端"""

    def __init__(self, model: str = "deepseek-v4-pro", system_prompt: str = ""):
        self.model = model
        self.system_prompt = system_prompt
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def chat(self, user_message: str, temperature: float = 0.7) -> str:
        """发送一条消息并获取回复"""
        messages = []

        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        messages.append({"role": "user", "content": user_message})

        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
        )

        # 累计 token 消耗
        usage = response.usage
        self.total_input_tokens += usage.prompt_tokens
        self.total_output_tokens += usage.completion_tokens

        return response.choices[0].message.content

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    def cost(self, input_price: float = 0.15, output_price: float = 0.60) -> float:
        """估算费用（默认 GPT-4o-mini 价格）"""
        return (
            self.total_input_tokens / 1_000_000 * input_price
            + self.total_output_tokens / 1_000_000 * output_price
        )


# 使用示例
cli = ChatClient(
    system_prompt="你是 Python 编程专家，回答简洁，代码示例只给关键部分。"
)

print(cli.chat("Python 中如何反转一个列表？"))
print(cli.chat("用 sorted() 和 .sort() 有什么区别？"))

print(f"\n累计 Token：{cli.total_tokens}")
print(f"估算费用：${cli.cost():.6f}")
```

---

## 小作业

> **写一个命令行多轮聊天程序，包含以下功能：**
>
> 1. **多轮对话**：用户输入 → 模型回复 → 继续等待输入（输入 `exit` 退出）
> 2. **Token 统计**：每轮对话后打印本轮输入/输出 token 数和累计消耗
> 3. **System Prompt**：启动时让用户设置 System Prompt（如"你是一个心理咨询师"）
> 4. **成本估算**：对话结束时显示总费用估计
>
> **验收标准**：
> - [ ] 能正确进行多轮对话，模型记住前面的内容
> - [ ] Token 数显示准确（用 tiktoken）
> - [ ] 退出时打印本次对话总统计

完成本模块后，继续 → [02-Prompt-Engineering.md](./02-Prompt-Engineering.md)
