# 模块 07：RAG 基础

> **建议时长**：4 天
>
> **核心目标**：理解 RAG 的完整流程（加载→分块→向量化→检索→生成），能搭建一个带来源引用的 RAG 知识库。

---

## 目录

- [1. RAG 概念深入](#1-rag-概念深入)
- [2. 文档加载（Loader）](#2-文档加载loader)
- [3. 文本分块（Chunking）详解](#3-文本分块chunking详解)
- [4. 向量化与存储](#4-向量化与存储)
- [5. 检索与生成](#5-检索与生成)
- [6. RAG 常见问题与缓解](#6-rag-常见问题与缓解)
- [实战练习](#实战练习)
- [小作业](#小作业)

---

## 1. RAG 概念深入

### 1.1 RAG 解决什么问题？

LLM 有两个固有问题：

1. **训练数据截止**：GPT-4 的训练数据截止 2023 年底，不知道之后发生的事
2. **幻觉（Hallucination）**：模型会自信地编造不存在的事实

**RAG（Retrieval-Augmented Generation，检索增强生成）** 的解决思路：不依赖模型内部知识，而是**先从外部知识库检索相关信息，再基于检索结果生成答案**。

### 1.2 非 RAG vs RAG

```
非 RAG（模型内部知识）：
  Q: "公司最新的请假流程是什么？"
  A: "通常公司请假需要..."（编造的，模型不可能知道你的公司制度）

RAG：
  Q: "公司最新的请假流程是什么？"
  → 在《员工手册 2025.pdf》中检索"请假流程"
  → 检索到相关段落
  → A: "根据公司 2025 年员工手册，请假需：1. 提前 3 天申请..."（基于真实文档）
```

### 1.3 RAG 的五大步骤

```
┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐
│ 1.Load   │──▶│2.Chunk   │──▶│3.Embed   │──▶│ 4.Retrieve│──▶│5.Generate│
│ 加载文档  │   │ 文本分块  │   │ 向量化   │   │ 检索      │   │ 增强生成  │
└──────────┘   └──────────┘   └──────────┘   └──────────┘   └──────────┘
```

---

## 2. 文档加载（Loader）

### 2.1 常见文档格式与加载器

| 格式 | 加载方式 | 库 |
|------|----------|-----|
| **TXT / MD** | 直接 `open().read()` | 内置 |
| **PDF** | PyPDFLoader / PyMuPDFLoader | `pypdf` / `pymupdf` |
| **网页** | WebBaseLoader / Playwright | `langchain-community` |
| **CSV / JSON** | CSVLoader / JSONLoader | `langchain-community` |
| **代码** | 按文件扩展名加载 | 内置 |

```python
# TXT/MD（最简单）
with open("document.txt", "r", encoding="utf-8") as f:
    text = f.read()

# PDF
from langchain_community.document_loaders import PyPDFLoader
loader = PyPDFLoader("employee_handbook.pdf")
pages = loader.load()  # 每页作为一个 Document
print(f"加载了 {len(pages)} 页")
print(f"第1页内容（前200字）: {pages[0].page_content[:200]}")

# 网页
from langchain_community.document_loaders import WebBaseLoader
loader = WebBaseLoader("https://docs.python.org/3/tutorial/")
docs = loader.load()
```

### 2.2 Document 对象

LangChain 的 Document 是一个标准化的数据结构：

```python
from langchain_core.documents import Document

doc = Document(
    page_content="这是文档的主要内容...",
    metadata={
        "source": "employee_handbook.pdf",
        "page": 3,
        "author": "HR Dept",
    }
)
```

---

## 3. 文本分块（Chunking）详解

### 3.1 为什么要分块？

1. **Context Window 限制**：不能把整本书塞进 Prompt
2. **检索精度**：小块 → 精准匹配，大块 → 完整上下文
3. **Embedding 效果**：Embedding 模型输入长度有限（通常 512-8192 tokens），超长文本会被截断

### 3.2 四种分块策略

#### 策略 1：固定大小分块（最简单）

```python
def fixed_size_chunk(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """固定大小 + 重叠"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap  # 重叠 100 字符
    return chunks
```

**重叠（Overlap）为什么重要？** 边界处可能把关键信息切断了：

```
无重叠：  "...这个函数的参数是 | callback_url" → 前段不知道 callback_url 是什么
有重叠：  "...这个函数的参数是 | callback_url" → 两段都包含完整上下文
```

#### 策略 2：递归分块（推荐）

```python
def recursive_chunk(text: str, chunk_size: int = 500,
                    separators: list[str] = None) -> list[str]:
    """逐级尝试分隔符，优先按自然边界切分"""
    if separators is None:
        separators = ["\n\n", "\n", "。", ". ", " ", ""]

    if len(text) <= chunk_size:
        return [text] if text else []

    for sep in separators:
        if sep == "":
            # 最终兜底：字符级切分
            return fixed_size_chunk(text, chunk_size)

        parts = text.split(sep)
        if len(parts) == 1:
            continue  # 这个分隔符切不开

        chunks = []
        current = ""
        for part in parts:
            candidate = (current + sep + part) if current else part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                # 一个段落就超过 chunk_size → 递归
                chunks.extend(recursive_chunk(part, chunk_size, separators[1:]))
                current = ""
        if current:
            chunks.append(current)
        return chunks

    return fixed_size_chunk(text, chunk_size)
```

#### 策略 3：语义分块

按语义边界（段落、章节标题）分割。适合结构良好的文档：

```python
# 按 ## 标题分割 Markdown
chunks = re.split(r'\n(?=## )', markdown_text)
```

#### 策略 4：父子文档（高级）

```
父文档（大块，500-1000 tokens）：保留完整上下文，用于生成答案时给 LLM
子文档（小块，100-200 tokens）：用于精准检索匹配

流程：检索时用子文档匹配 → 找到对应父文档 → 父文档给 LLM 生成答案
```

### 3.3 策略选择指南

| 文档类型 | 推荐策略 | Chunk Size | Overlap |
|----------|----------|------------|---------|
| 技术文档 | 递归分块 | 500-800 | 100-150 |
| 法律合同 | 语义分块（按条款） | 全文条 | 无 |
| 网页内容 | 递归分块 | 500 | 100 |
| 代码 | 按函数/类分割 | 完整函数 | 无 |
| 通用 | 递归分块 | 500 | 100 |

---

## 4. 向量化与存储

（详见模块 3，此处回顾关键代码）

```python
from openai import OpenAI
import chromadb

client = OpenAI()
chroma = chromadb.PersistentClient(path="./rag_db")
collection = chroma.get_or_create_collection(name="knowledge_base")

# 向量化 + 存储
for i, chunk in enumerate(chunks):
    collection.add(
        documents=[chunk],
        metadatas=[{"source": source_name, "chunk_index": i}],
        ids=[f"{source_name}_chunk_{i}"],
    )
```

---

## 5. 检索与生成

### 5.1 检索策略

```python
# 基本检索
results = collection.query(
    query_texts=["如何配置 Nginx？"],
    n_results=5,
)

# 带元数据过滤的检索
results = collection.query(
    query_texts=["如何配置 Nginx？"],
    n_results=5,
    where={"source": "nginx_guide.md"},  # 只在这个文档中搜
)

# 多查询检索（检索不同方面的内容）
queries = [
    "Nginx 基础配置",
    "Nginx 性能优化",
    "Nginx 安全配置",
]
all_results = []
for q in queries:
    all_results.extend(collection.query(query_texts=[q], n_results=3)["documents"][0])
```

### 5.2 检索后处理

```python
# 去重
seen = set()
unique_docs = []
for doc in retrieved_docs:
    if doc not in seen:
        seen.add(doc)
        unique_docs.append(doc)

# 按相似度阈值过滤
min_similarity = 0.6
filtered = [
    doc for doc, dist in zip(docs, distances)
    if (1 - dist) >= min_similarity  # ChromaDB 的 distance 是 1 - cosine_sim
]
```

### 5.3 增强生成（核心 Prompt 模板）

```python
RAG_PROMPT_TEMPLATE = """请根据以下参考资料回答用户的问题。

## 要求
- 优先基于参考资料回答，如果资料中没有相关信息，明确说"根据现有资料无法回答"
- 引用资料时标注来源（用 [1]、[2] 等标记对应下面的参考资料编号）
- 不要编造资料中没有的信息

## 参考资料
{context}

## 用户问题
{question}

## 回答"""
```

### 5.4 完整 RAG 回答生成

```python
def rag_answer(query: str, collection, top_k: int = 5) -> dict:
    """RAG 完整流程：检索 + 生成"""
    # 1. 检索
    results = collection.query(query_texts=[query], n_results=top_k)

    # 2. 构建上下文（带编号）
    context_parts = []
    sources = []
    for i, (doc, meta) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
    )):
        context_parts.append(f"[{i+1}] 来源：{meta.get('source', 'unknown')}\n{doc}")
        sources.append({
            "index": i + 1,
            "source": meta.get("source", "unknown"),
            "content_snippet": doc[:200],
        })

    context = "\n\n".join(context_parts)

    # 3. 生成
    prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=query)

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
    )

    return {
        "answer": response.choices[0].message.content,
        "sources": sources,
    }
```

---

## 6. RAG 常见问题与缓解

| 问题 | 表现 | 根因 | 基础缓解 |
|------|------|------|----------|
| **检索不准** | 返回结果和问题无关 | Embedding 覆盖不好、Chunk 粒度不匹配 | 改进 Chunking、换更好的 Embedding、查询重写（见模块 10） |
| **上下文超限** | 检索到的文档太长 | Chunk 过大、检索返回太多 | 减小 Chunk、减少 Top-K、上下文压缩 |
| **答案幻觉** | LLM 无视资料自己编 | Prompt 约束不够 | 加强 Prompt："只根据资料回答，不确定就说不知道" |
| **关键信息遗漏** | 正确答案在没被检索到的 Chunk 里 | Chunk 边界切断、检索排序靠后 | 调整 Chunk、增加 Top-K、混合检索（见模块 10） |

---

## 实战练习

### 练习 1：文档分块器实现

```python
class TextChunker:
    """多策略文档分块器"""

    @staticmethod
    def fixed_size(text: str, size: int = 500, overlap: int = 100) -> list[str]:
        chunks = []
        start = 0
        while start < len(text):
            chunks.append(text[start:start + size])
            start += size - overlap
        return chunks

    @staticmethod
    def recursive(text: str, size: int = 500,
                  separators: list[str] = None) -> list[str]:
        """递归分块：用分隔符逐级尝试"""
        if separators is None:
            separators = ["\n\n", "\n", "。", ". ", " "]

        if len(text) <= size:
            return [text] if text else []

        for sep in separators:
            if sep == " " or not sep:
                return TextChunker.fixed_size(text, size)
            parts = text.split(sep)
            if len(parts) == 1:
                continue
            chunks = []
            current = ""
            for part in parts:
                test = (current + sep + part) if current else part
                if len(test) <= size:
                    current = test
                else:
                    if current:
                        chunks.append(current)
                    if len(part) > size:
                        chunks.extend(TextChunker.recursive(part, size, separators[1:]))
                        current = ""
                    else:
                        current = part
            if current:
                chunks.append(current)
            return chunks

        return TextChunker.fixed_size(text, size)
```

### 练习 2：完整 RAG Pipeline

用模块 3 中搭好的 ChromaDB 环境 + 本模块的分块器 + GPT-4o-mini，构建端到端的 RAG 系统。测试一组你收集的文档，对比"直接用 LLM"和"RAG 增强"的答案差异。

### 练习 3：来源引用 RAG

扩展练习 2，让 RAG 系统在回答中标注引用来源（如 `[1] 来源：nginx_guide.md`），并验证引用的准确性（引用的内容确实来自对应文档）。

---

## 小作业

> **构建 AI Agent 知识库 RAG 系统**
>
> 要求：
> 1. **文档收集**：收集 3 篇以上 AI Agent 相关文章（不同来源、不同格式）
> 2. **多格式支持**：至少支持 Markdown 和 TXT 两种格式
> 3. **分块策略**：实现至少 2 种分块策略，对比效果
> 4. **来源引用**：回答中标注具体来源
> 5. **对比实验**：
>    - 准备 10 个问题
>    - 分别用"纯 LLM"和"LLM + RAG"回答
>    - 记录准确率对比表格
>
> **验收标准**：
> - [ ] 摄入至少 3 篇文档，能正确检索和生成
> - [ ] 回答中标注来源引用
> - [ ] 对比表格清晰呈现 RAG 的效果提升
> - [ ] 对检索失败的案例有分析

完成本模块后，继续 → [08-LangChain与LangGraph精讲.md](./08-LangChain与LangGraph精讲.md)
