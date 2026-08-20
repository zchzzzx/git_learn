# 模块 04：Function Calling / Tool Use

> **建议时长**：4 天
>
> **核心目标**：理解 Function Calling 的工作原理（模型不执行函数！），能定义 Tool Schema、处理调用流程、实现并行调用和错误重试。

---

## 目录

- [1. Function Calling 深入理解](#1-function-calling-深入理解)
- [2. Tool Schema 设计规范](#2-tool-schema-设计规范)
- [3. 完整调用流程](#3-完整调用流程)
- [4. 调用模式详解](#4-调用模式详解)
- [5. 错误处理策略](#5-错误处理策略)
- [6. 不同模型的差异](#6-不同模型的差异)
- [实战练习](#实战练习)
- [小作业](#小作业)

---

## 1. Function Calling 深入理解

### 1.1 核心认知：模型不执行函数！

这是新手最容易犯的概念错误。**Function Calling 不是模型在调用函数——模型只是生成了一个结构化的 JSON 请求，说"我想调用这个函数，参数是这些"。你的代码看到这个请求后，去真正执行函数，然后把结果返回给模型。**

```
┌────────────────────────────────────────────────────────┐
│  你的代码（你写）                                       │
│                                                        │
│  1. 用户说："北京天气怎么样？"                           │
│  2. 你发给 LLM（带着 Tool 定义）                        │
│  3. LLM 返回：{ "name": "get_weather",                  │
│                "arguments": { "city": "北京" } }        │
│               ↑ 注意：LLM 只是"说"要调用，并没有真调用    │
│  4. 你的代码看到这个 JSON，去执行 get_weather("北京")    │
│     ↑ 真正执行函数的是你的代码！                         │
│  5. 你的代码把结果 {"temp": 22} 发回给 LLM              │
│  6. LLM 根据结果生成回答："北京今天 22°C，天气晴"        │
└────────────────────────────────────────────────────────┘
```

### 1.2 为什么用 Function Calling 而不是正则解析？

问题：为什么不直接让 LLM 输出文本，然后你用正则提取函数名？

答案：**可靠性。**

- Function Calling 是模型专门训练的能力，输出的 JSON Schema 高度可靠
- 普通文本输出可能格式不一致、多一个逗号、少一个引号
- Function Calling 可以约束参数类型（string vs int vs enum）

### 1.3 Function Calling 适合什么场景？

| 场景 | 说明 | 示例 |
|------|------|------|
| **实时数据查询** | 训练数据截止后的事件 | 天气、股价、新闻 |
| **外部系统操作** | 数据库读写、发送邮件 | 创建订单、查询用户 |
| **计算** | LLM 不擅长的精确计算 | 复杂数学运算 |
| **文件操作** | 读写本地文件 | Agent 生成并保存文件 |

---

## 2. Tool Schema 设计规范

### 2.1 Schema 结构

每个 Tool 需要一个 JSON Schema 定义，包含三个层面：

```json
{
  "type": "function",
  "function": {
    "name": "get_weather",           // 层面1：函数名（简洁、描述性）
    "description": "查询指定城市的当前天气，返回温度和天气状况",  // 层面2：描述（决定模型何时调用）
    "parameters": {                  // 层面3：参数（JSON Schema 格式）
      "type": "object",
      "properties": {
        "city": {
          "type": "string",
          "description": "城市名称，如'北京'、'上海'。支持中英文。"
        },
        "unit": {
          "type": "string",
          "enum": ["celsius", "fahrenheit"],
          "description": "温度单位，默认 celsius"
        }
      },
      "required": ["city"]
    }
  }
}
```

### 2.2 写好 description 的关键

**description 是模型判断"什么时候该调用这个 Tool"的唯一线索。** description 写得好不好直接决定调用准确率。

```
❌ 差的 description：
"查询天气信息"

✅ 好的 description：
"查询指定中国城市当前的实时天气信息，返回温度（摄氏度或华氏度）、
天气状况（晴/多云/雨/雪等）、湿度和风速。当用户询问任何与天气相关的问题时使用此工具。"
```

**写 description 的黄金法则**：
1. 描述这个函数"做什么"（不描述"怎么实现"）
2. 说明"什么时候该调用"（帮模型判断适用场景）
3. 说明返回值包含什么（帮模型决定调用后还需要做什么）
4. 参数级别的 description 也要具体

### 2.3 参数类型与约束

```json
{
  "type": "object",
  "properties": {
    "name": {
      "type": "string",
      "description": "用户名"
    },
    "age": {
      "type": "integer",
      "minimum": 0,
      "maximum": 150,
      "description": "年龄"
    },
    "role": {
      "type": "string",
      "enum": ["admin", "user", "guest"],
      "description": "用户角色"
    },
    "tags": {
      "type": "array",
      "items": {"type": "string"},//数组形式用item约束数组内容
      "description": "标签列表"
    }
  },
  "required": ["name", "role"]
}
```

支持的 JSON Schema 约束：`type`, `enum`, `minimum`, `maximum`, `required`, `items`, `properties`, `description`。

---

## 3. 完整调用流程

### 3.1 逐步实现

```python
from openai import OpenAI
import json

client = OpenAI()
TOOLS = [...]  # Tool 定义


def run_agent_with_tools(user_message: str) -> str:
    messages = [{"role": "user", "content": user_message}]

    # Step 1: 调用 LLM（带 Tool 定义）
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        tools=TOOLS,                # 告诉模型有哪些工具
        tool_choice="auto",         # 让模型自己决定是否调用
    )
    msg = response.choices[0].message

    # Step 2: 检查是否需要调用工具
    if msg.tool_calls:
        # 把模型工具调用消息加入对话
        messages.append(msg)

        for tool_call in msg.tool_calls:
            # Step 3: 解析参数
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)

            # Step 4: 你的代码真正执行函数！
            result = execute_tool(func_name, func_args)

            # Step 5: 把结果返回给模型
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result, ensure_ascii=False),
            })

        # Step 6: 再次调用 LLM，让它基于工具结果生成回答
        final_response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
        )
        return final_response.choices[0].message.content

    # 没有工具调用，直接返回
    return msg.content
```

### 3.2 消息角色的完整关系

```
┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐
│  user    │────▶│ assistant│────▶│   tool   │────▶│ assistant│
│ (问题)   │     │ (tool_call)│   │ (结果)   │     │ (最终回答)│
└──────────┘     └──────────┘     └──────────┘     └──────────┘

注意：
- tool_call 消息的 role 是 "assistant"
- 工具结果消息的 role 是 "tool"
- tool_call_id 必须匹配，否则 API 报错
```

---

## 4. 调用模式详解

### 4.1 单次调用

模型判断只需要一个工具：

```
用户："北京天气怎么样？"
→ Tool Call: get_weather(city="北京")
→ 结果返回
→ Agent 回答
```

### 4.2 并行调用

当 `tool_choice="auto"` 且多个操作相互独立时，模型可能一次返回多个 tool_calls：

```
用户："同时查北京和上海的天气"
→ Tool Calls（一次返回 2 个）:
   1. get_weather(city="北京")
   2. get_weather(city="上海")
→ 两个结果都返回后
→ Agent 整合回答
```

**并行调用的条件**：操作之间没有依赖关系。如果 B 需要 A 的结果作为参数，则不能并行。

### 4.3 链式调用（多轮）

一个工具的结果作为下一个工具的输入：

```
用户："帮我查姚明的出生地的天气"
→ 第一轮：get_person_info(name="姚明") → {birthplace: "上海"}
→ 第二轮：get_weather(city="上海") → {temp: 28, condition: "多云"}
→ Agent："姚明出生于上海，上海今天多云，28°C"
```

### 4.4 tool_choice 参数

| 值 | 含义 |
|------|------|
| `"auto"` | 默认，模型自己决定是否调用工具 |
| `"none"` | 强制不调用工具（等同于不带 tools 参数） |
| `"required"` | 强制必须调用工具 |

---

## 5. 错误处理策略

### 5.1 常见错误类型

| 错误 | 原因 | 处理方式 |
|------|------|----------|
| **JSON 解析失败** | LLM 返回的 arguments 不是合法 JSON | 重试，追加"必须输出合法JSON"指令 |
| **参数缺失** | required 参数未被提供 | 返回错误信息，让 LLM 补全 |
| **参数类型错误** | 模型传了 string 给 integer 参数 | 返回错误，要求修正 |
| **工具执行异常** | 外部 API 超时、网络错误 | 重试（指数退避），超限后告知用户 |
| **tool_call_id 不匹配** | 并行调用时 ID 搞混 | 用 dict 映射 tool_call_id → 参数 |

### 5.2 错误处理的推荐模式

```python
def execute_tool_safely(tool_call, max_retries: int = 2):
    """安全的工具执行：JSON 解析 + 执行 + 重试"""
    # 解析
    try:
        func_name = tool_call.function.name
        func_args = json.loads(tool_call.function.arguments)
    except json.JSONDecodeError as e:
        return {"error": f"参数 JSON 解析失败: {e}"}

    # 执行
    for attempt in range(max_retries):
        try:
            result = TOOL_REGISTRY[func_name](**func_args)
            return {"success": True, "data": result}
        except TypeError as e:
            return {"error": f"参数不匹配: {e}"}
        except KeyError:
            return {"error": f"未知工具: {func_name}"}
        except Exception as e:
            if attempt == max_retries - 1:
                return {"error": f"执行失败（已重试{max_retries}次）: {e}"}
```

### 5.3 让 LLM 自我纠正

当你把错误信息返回给 LLM 时，加上指导性文字：

```python
error_response = {
    "error": "参数 city 是必须的，但你未提供。请重新调用并补全参数。",
}
```

LLM 看到错误后通常会自动重试补全参数——这比你的代码直接修正式参数更灵活。

---

## 6. 不同模型的差异

| 特性 | OpenAI | Claude (Anthropic) | Gemini (Google) |
|------|--------|---------------------|-----------------|
| **调用方式** | `tools` 参数 + `tool_choice` | `tools` 参数 | `tools` 参数 + `function_declarations` |
| **响应格式** | `tool_calls` 列表 | `content` 块含 `tool_use` | `functionCall` 对象 |
| **并行调用** | 支持（auto 模式） | 支持 | 支持 |
| **Strict Mode** | 支持（`strict: true`） | 无 | 无 |

学习阶段建议主攻 OpenAI 的 Function Calling——它是最成熟的实现，理解它后再切换到其他模型也很容易。

---

## 实战练习

### 练习 1：单 Tool 完整流程

```python
import json
from openai import OpenAI

client = OpenAI()


def get_weather(city: str) -> dict:
    """模拟天气查询"""
    weather_data = {
        "北京": {"temp": 22, "condition": "晴", "humidity": "45%"},
        "上海": {"temp": 28, "condition": "多云", "humidity": "65%"},
        "广州": {"temp": 32, "condition": "雷阵雨", "humidity": "80%"},
    }
    return weather_data.get(city, {"temp": "未知", "condition": "数据不足"})


TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询指定城市的实时天气信息，返回温度、天气状况和湿度",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "城市名称，如'北京'、'上海'"
                }
            },
            "required": ["city"]
        }
    }
}]


def chat_with_tools(user_message: str) -> str:
    messages = [{"role": "user", "content": user_message}]

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=TOOLS,
    )
    msg = response.choices[0].message

    if msg.tool_calls:
        messages.append(msg)
        for tc in msg.tool_calls:
            if tc.function.name == "get_weather":
                args = json.loads(tc.function.arguments)
                result = get_weather(**args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result, ensure_ascii=False),
                })

        final = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
        )
        return final.choices[0].message.content

    return msg.content


print(chat_with_tools("北京天气怎么样？"))
```

### 练习 2：多 Tool + 并行调用

```python
import math
from datetime import datetime

# 注册多个 Tool
def search_web(query: str) -> dict:
    """模拟网络搜索"""
    return {"results": [f"关于'{query}'的搜索结果1", f"关于'{query}'的搜索结果2"]}


def calculate(expression: str) -> dict:
    """安全的数学计算"""
    # 注意：生产环境用 ast.literal_eval 或 numexpr，不要直接用 eval
    allowed = set("0123456789+-*/().% ")
    if not all(c in allowed for c in expression):
        return {"error": "表达式包含不允许的字符"}
    return {"result": eval(expression)}


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询城市天气",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "搜索网络信息",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "执行数学运算，如 '2+3*4'",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"]
            }
        }
    },
]

# 测试并行：多个独立操作
print(chat_with_tools("同时查北京和上海的天气"))
# 模型会一次返回 2 个 tool_calls
```

### 练习 3：带错误处理的完整实现

```python
import json
import time
from typing import Callable


class ToolRegistry:
    """带错误处理的工具注册表"""

    def __init__(self):
        self._tools: dict[str, Callable] = {}
        self._schemas: list[dict] = []

    def register(self, name: str, description: str, parameters: dict, func: Callable):
        self._tools[name] = func
        self._schemas.append({
            "type": "function",
            "function": {"name": name, "description": description, "parameters": parameters}
        })

    def execute(self, tool_call, max_retries: int = 2) -> str:
        """安全执行，返回 JSON 字符串（成功或错误信息）"""
        # 解析
        try:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError:
            return json.dumps({"error": "参数 JSON 格式错误，请重新组织参数"})

        # 查找函数
        if func_name not in self._tools:
            return json.dumps({"error": f"未找到工具 '{func_name}'，可用工具: {list(self._tools.keys())}"})

        # 执行（带重试）
        for attempt in range(max_retries):
            try:
                result = self._tools[func_name](**func_args)
                return json.dumps({"success": True, "data": result}, ensure_ascii=False)
            except TypeError as e:
                return json.dumps({"error": f"参数不匹配: {str(e)}。请检查参数名和类型。"})
            except Exception as e:
                if attempt == max_retries - 1:
                    return json.dumps({"error": f"执行失败（重试{max_retries}次）: {str(e)}"})
                time.sleep(1)

    @property
    def schemas(self) -> list[dict]:
        return self._schemas
```

---

## 小作业

> **做一个"旅行助手" Agent**
>
> 要求：
> 1. **3 个以上 Tool**：
>    - 天气查询（模拟）
>    - 景点搜索（模拟）
>    - 汇率转换（写死几种货币）
>    - 可选：酒店搜索、航班查询（都模拟数据即可）
> 2. **并行调用**：用户说"帮我查北京和上海的天气，搜故宫攻略"→ Agent 自动并行调用
> 3. **错误处理**：至少处理参数缺失和工具执行失败两种情况
> 4. **整合回答**：Agent 将所有 Tool 结果整合为一段完整的旅行建议
>
> **验收标准**：
> - [ ] 用户一句话提到 3 个独立需求，Agent 能并行调用
> - [ ] 参数不完整时给出有意义的错误提示
> - [ ] 最终回答将所有信息自然整合（不是生硬拼接）

完成本模块后，继续 → [05-手写Agent循环.md](./05-手写Agent循环.md)
