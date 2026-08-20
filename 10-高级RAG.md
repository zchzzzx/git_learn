# 模块 10：高级 RAG

> **建议时长**：4 天
>
> **核心目标**：掌握查询重写、混合检索、Re-ranking 和 Agentic RAG 四种高级技术，能让 RAG 系统在复杂场景下保持高质量。

---

## 目录

- [1. 回顾基础 RAG 的瓶颈](#1-回顾基础-rag-的瓶颈)
- [2. 检索前优化：查询重写与 HyDE](#2-检索前优化查询重写与-hyde)
- [3. 检索中优化：混合检索与 RRF](#3-检索中优化混合检索与-rrf)
- [4. 检索后优化：Re-ranking](#4-检索后优化re-ranking)
- [5. Agentic RAG：让 Agent 决定检索策略](#5-agentic-rag让-agent-决定检索策略)
- [实战练习](#实战练习)
- [小作业](#小作业)

---

## 1. 回顾基础 RAG 的瓶颈

```
基础 RAG 在以下场景表现不佳：

1. 用户问了口语化/模糊的问题
   "那个东西怎么配置来着？" → 检索不到"那个东西"是什么

2. 用户问题用词和文档用词不匹配
   用户问："程序跑得很慢" 文档写："性能瓶颈" → 语义鸿沟

3. 多个相似结果占据了 Top-K
   检索返回 5 条几乎一样的内容 → 多样性差

4. 检索到的内容不完全相关
   返回了相关但不够准确的文档 → 回答质量下降

5. 用户的问题不需要检索
   "你好！"也触发检索 → 浪费资源
```

---

## 2. 检索前优化：查询重写与 HyDE

### 2.1 查询重写（Query Rewriting）

用 LLM 在检索**之前**改写用户查询，使其更适合检索：

```python
def rewrite_query(original_query: str, chat_history: list = None) -> str:
    """将用户查询改写为更适合检索的形式"""
    context = ""
    if chat_history:
        context = "对话上下文：\n" + "\n".join([
            f"- {m['role']}: {str(m.get('content', ''))[:100]}" for m in chat_history[-6:]
        ])

    prompt = f"""将以下用户问题改写为更适合文档检索的查询：
- 将口语化表达改为专业关键词
- 将模糊指代（"它"、"这个"）替换为具体名称
- 拆分为 1-3 个关键词形式的查询

{context}
用户问题：{original_query}

只输出改写后的查询（每行一个）："""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


# 示例
# 输入："那个 Agent 框架怎么配置？"
# 输出："LangGraph 配置方法\nAgent 框架配置教程"
```

### 2.2 HyDE（Hypothetical Document Embeddings）

**核心思想**：用 LLM 先生成一个假设的答案文档，再拿这个假设答案的 Embedding 去检索。

```
传统：用户问题 → Embedding → 检索
HyDE：用户问题 → LLM 生成假设答案 → Embedding(假设答案) → 检索

为什么有效？
假设答案的用词风格更接近真实文档（比用户口语化的问题更像文档语言）
```

```python
def hyde_retrieve(query: str, collection, top_k: int = 5) -> list:
    """HyDE 检索：先生成假设答案，再用假设答案检索"""

    # 1. 生成假设答案
    hyde_prompt = f"""请针对以下问题写一段假设性的回答（200字左右）。
不需要回答正确，关键是这段文字的风格和内容应该类似于技术文档中的一段。
问题：{query}"""

    hypothetical_doc = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": hyde_prompt}],
    ).choices[0].message.content

    # 2. 用假设答案的 Embedding 检索
    results = collection.query(query_texts=[hypothetical_doc], n_results=top_k)

    return results["documents"][0] if results["documents"][0] else []
```

---

## 3. 检索中优化：混合检索与 RRF

### 3.1 稀疏检索 vs 稠密检索

| 维度 | 稀疏检索（BM25） | 稠密检索（Embedding） |
|------|-----------------|---------------------|
| **匹配方式** | 关键词精确匹配 | 语义相似度 |
| **优势** | 专有名词、精确 ID、"Error 500" | 同义词、意译、跨语言 |
| **劣势** | 不懂语义，"汽车"="轿车" = 0 | 精确匹配不如关键词 |
| **实现** | `rank_bm25` 库 | OpenAI Embedding API |

### 3.2 混合检索实现

```python
from rank_bm25 import BM25Okapi
import jieba
import numpy as np

class HybridRetriever:
    """BM25（关键词）+ Embedding（语义）混合检索"""

    def __init__(self, documents: list[str]):
        self.documents = documents
        # BM25 索引
        tokenized = [list(jieba.cut(doc)) for doc in documents]
        self.bm25 = BM25Okapi(tokenized)
        # Embedding 索引
        self.embeddings = np.array([
            get_embedding(doc) for doc in documents
        ])

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        # BM25 分数
        bm25_scores = self.bm25.get_scores(list(jieba.cut(query)))

        # Embedding 分数
        query_emb = np.array(get_embedding(query))
        embed_scores = np.array([
            cosine_similarity(query_emb, emb) for emb in self.embeddings
        ])

        # RRF 融合
        combined = rrf_fusion(bm25_scores, embed_scores, k=60)

        # Top-K
        top_indices = sorted(combined.keys(), key=lambda i: combined[i], reverse=True)
        return [(self.documents[i], combined[i]) for i in top_indices[:top_k]]
```

### 3.3 RRF（Reciprocal Rank Fusion）

```python
def rrf_fusion(scores_a: np.ndarray, scores_b: np.ndarray, k: int = 60) -> dict:
    """融合两组排序分数，k 是 RRF 平滑参数（默认 60）"""
    # 分别排序
    rank_a = np.argsort(scores_a)[::-1]  # 降序排的索引
    rank_b = np.argsort(scores_b)[::-1]

    combined = {}
    for rank, idx in enumerate(rank_a):
        combined[idx] = combined.get(idx, 0) + 1 / (k + rank + 1)
    for rank, idx in enumerate(rank_b):
        combined[idx] = combined.get(idx, 0) + 1 / (k + rank + 1)

    return combined
```

**RRF 直觉**：排名靠前的文档在两个系统中权重都高，排名靠后的影响衰减快（因为 1/(k+rank) 在 rank 大时很小）。

---

## 4. 检索后优化：Re-ranking

### 4.1 为什么需要 Re-ranking？

Initial Retrieval（粗排）用 Embedding 相似度快速从海量文档中筛出 Top-K（如 20 个）。但 Embedding 的相似度排序不够精确——有时候第 15 个结果才是真正最相关的。

**Re-ranking（精排）** 用更强大的模型（如 Cross-Encoder 或 LLM）对这 20 个候选重新排序。

```
海量文档（10000+）
  → Embedding 粗排（Top-20，快但不精确）
  → Re-ranker 精排（Top-5，慢但精确）
  → 送给 LLM 生成
```

### 4.2 LLM-based Re-ranking

```python
def llm_rerank(query: str, candidates: list[str], top_k: int = 5) -> list[str]:
    """用 LLM 对候选文档重新排序"""

    # 构建评分 Prompt
    prompt = f"""对于以下问题，请评估每个候选文档的相关性。
问题：{query}

候选文档："""
    for i, doc in enumerate(candidates):
        prompt += f"\n[{i+1}] {doc[:300]}..."

    prompt += """
请选出最相关的 {top_k} 个文档，按相关度降序输出编号（逗号分隔）。
格式如：3, 7, 1, 5"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
    )

    # 解析输出
    try:
        ranks = [int(x.strip()) - 1 for x in response.choices[0].message.content.split(",")]
        return [candidates[i] for i in ranks[:top_k]]
    except (ValueError, IndexError):
        return candidates[:top_k]
```

**注意**：Re-ranking 多了一次 LLM 调用，增加了延迟和成本。只在检索质量要求非常高的场景使用。

---

## 5. Agentic RAG：让 Agent 决定检索策略

### 5.1 传统 RAG vs Agentic RAG

```
传统 RAG：
用户问什么 → 无条件检索 → 生成答案
（问题是，用户说"你好"也会去检索）

Agentic RAG：
用户问什么 → Agent 判断：
  1. 需要检索吗？
  2. 检索什么？（可能改写查询）
  3. 检索结果够用吗？
  4. 不够 → 重新检索什么？
  5. 够了 → 生成答案
```

### 5.2 核心实现

```python
class AgenticRAG:
    """具有自主检索决策的 RAG Agent"""

    def __init__(self, retriever):
        self.retriever = retriever

    def answer(self, query: str) -> str:
        # Step 1: 判断是否需要检索
        decision = self._decide_need_retrieval(query)

        if "不需要" in decision:
            return self._direct_answer(query)

        # Step 2: 提取检索查询
        search_query = decision.replace("需要检索:", "").strip()
        docs = self.retriever.search(search_query, top_k=5)

        # Step 3: 判断检索质量
        quality = self._check_quality(query, docs)

        # Step 4: 不足则补充检索
        if "不足" in quality:
            extra_query = quality.replace("检索不足:", "").strip()
            extra_docs = self.retriever.search(extra_query, top_k=3)
            docs += extra_docs

        # Step 5: 生成最终答案
        return self._generate(query, docs)

    def _decide_need_retrieval(self, query: str) -> str:
        prompt = f"""判断以下问题是否需要从知识库检索。
如果是简单问候或常识，回复"不需要检索"。
如果需要专业知识，回复"需要检索: <改写后的查询>"。

问题：{query}"""
        return client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
        ).choices[0].message.content

    def _check_quality(self, query: str, docs: list[str]) -> str:
        prompt = f"""以下检索结果是否能充分回答问题"{query}"？
如果足够，回复"足够"。
如果不足，回复"检索不足: <补充查询关键词>"。

检索结果摘要：
{chr(10).join([d[:200] + '...' for d in docs[:3]])}"""
        return client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
        ).choices[0].message.content

    def _direct_answer(self, query: str) -> str:
        return client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": query}],
        ).choices[0].message.content

    def _generate(self, query: str, docs: list[str]) -> str:
        context = "\n\n".join([f"[{i+1}] {doc}" for i, doc in enumerate(docs)])
        prompt = f"根据以下资料回答。如资料不足，明确说明。\n\n资料：\n{context}\n\n问题：{query}"
        return client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
        ).choices[0].message.content
```

---

## 实战练习

### 练习 1：查询重写测试

用模块 7 的 RAG 知识库，找 5 个"用口语化表达但知识库中有专业术语"的问题：
- 不用重写 → 检索 → 看结果相关度
- 用重写 → 检索 → 看结果相关度
- 对比差异

### 练习 2：混合检索实现

用 BM25 + Embedding + RRF 实现混合检索，和纯 Embedding 检索对比效果。

### 练习 3：LLM Re-ranking

实现 4.2 节的 LLM Re-ranker，对比"粗排 Top-5 直出"和"粗排 Top-20 → 精排 Top-5"的效果。

---

## 小作业

> **优化模块 7 的 RAG 知识库**
>
> 要求：
> 1. 实现查询重写（测试 5 个口语化问题）
> 2. 实现混合检索（BM25 + Embedding + RRF）
> 3. 实现 LLM Re-ranking（Top-20 → Top-5）
> 4. 设计 10 个测试问题，对比优化前后的答案质量
> 5. **写一份对比报告**（表格 + 200 字分析）
>
> **验收标准**：
> - [ ] 三项优化均已实现
> - [ ] 对比表格清晰展示每项优化的效果
> - [ ] 能解释每项优化"为什么有效"或"为什么效果不明显"
> - [ ] 对"哪种优化效果最好"有数据支撑的结论

完成本模块后，继续 → [11-工程化与生产部署.md](./11-工程化与生产部署.md)
