# 项目 2：代码审查 Agent

> **建议时长**：3 天
>
> **项目定位**：将模块 9 学到的多 Agent 协作模式落地为完整项目。这是三个项目中**最体现架构能力**的一个。

---

## 一、项目概述

构建一个多 Agent 协作的代码审查系统，输入代码片段或 GitHub PR URL，自动从安全、性能、风格三个维度分析并生成结构化审查报告。

### 核心场景

```
用户：审查以下代码
```python
def get_user(user_id):
    query = f"SELECT * FROM users WHERE id = {user_id}"
    return db.execute(query)
```

Agent 输出：
## 代码审查报告

| # | 行号 | 严重度 | 类别 | 问题 | 建议 |
|---|------|--------|------|------|------|
| 1 | 2 | **Critical** | 安全 | SQL 注入漏洞：直接拼接 user_id | 使用参数化查询：`cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))` |
| 2 | 1 | Medium | 风格 | 函数名 `get_user` 应为 `get_user` | 符合 PEP 8 命名规范 |
| 3 | 3 | Low | 性能 | 使用 `SELECT *` 获取所有列 | 只查询需要的列 |

**总体评分：3/10**
```

---

## 二、功能清单

| 优先级 | 功能 | 说明 |
|--------|------|------|
| P0 | **代码输入** | 支持 GitHub PR URL / Git diff / 直接粘贴 |
| P0 | **安全分析** | SQL 注入、XSS、硬编码密钥、命令注入等 |
| P0 | **性能分析** | N+1 查询、不必要的循环、内存风险 |
| P0 | **审查报告** | 按严重程度分级的结构化报告 |
| P1 | **风格分析** | 命名规范、函数长度、复杂度 |
| P1 | **自动修复建议** | 对简单问题给出 fix diff |
| P2 | **GitHub PR Comment** | 自动在 PR 上添加行级评论 |

---

## 三、架构设计

```
┌──────────────────────────────────────────────────────┐
│                    输入层                              │
│  GitHub PR / Git Diff / 代码片段                       │
└───────────────────────┬──────────────────────────────┘
                        │
┌───────────────────────▼──────────────────────────────┐
│              Supervisor Agent                        │
│  分析代码语言 → 分发任务 → 收集结果 → 质量检查          │
└──┬──────────────────┬──────────────────┬─────────────┘
   │                  │                  │
   ▼                  ▼                  ▼
┌──────────┐   ┌──────────┐   ┌──────────┐
│ 安全审查  │   │ 性能审查  │   │ 风格审查  │
│  Agent   │   │  Agent   │   │  Agent   │   ← 三个 Worker 并行工作
└────┬─────┘   └────┬─────┘   └────┬─────┘
     │              │              │
     └──────────────┼──────────────┘
                    ▼
┌──────────────────────────────────────────────────────┐
│              Reporter Agent                           │
│  合并 → 去重 → 按严重度分级 → 生成 Markdown 报告       │
└──────────────────────────────────────────────────────┘
```

### Worker Agent System Prompt 示例

```markdown
# Security Reviewer System Prompt

你是网络安全专家，专门审查代码中的安全漏洞。

## 检查清单
1. SQL 注入：是否使用参数化查询？
2. XSS：用户输入是否经过转义？
3. 命令注入：是否拼接了外部输入到系统命令？
4. 硬编码密钥：代码中是否有 API Key、密码？
5. 路径遍历：文件路径是否来自用户输入？
6. 不安全的反序列化：是否使用了 pickle.loads？

## 输出格式
每条问题输出：Line | Severity | CWE-ID | Description | Fix
如果没有发现问题，输出：No issues found.
```

---

## 四、技术栈

| 层次 | 技术选型 | 理由 |
|------|----------|------|
| **LLM** | GPT-4o（分析）+ Claude 4 Sonnet（可选） | 代码分析类任务需要精度 |
| **编排** | LangGraph（Supervisor/Worker 模式） | 并行审查 + 汇总 |
| **代码分析** | Python AST 模块 + 正则模式匹配 | LLM 的补充，做确定性检测 |
| **GitHub** | PyGithub / `gh` CLI | 获取 PR diff |
| **前端** | 命令行输出 + Markdown 报告文件 | 重点是后端逻辑 |

---

## 五、关键实现要点

### 5.1 并行审查

三个审查 Agent 必须**并行**工作（不是顺序执行）。LangGraph 中通过 Supervisor 分发 + 无依赖边实现：

```python
# Supervisor 分发到 3 个 Worker（通过并行边或 Send API）
# LangGraph 支持 Send API 进行并行分发
from langgraph.types import Send

def supervisor(state):
    # 决定并行启动 security、performance、style 审查
    return [
        Send("security_reviewer", {"code": state["code"]}),
        Send("performance_reviewer", {"code": state["code"]}),
        Send("style_reviewer", {"code": state["code"]}),
    ]
```

### 5.2 大文件处理

```python
def chunk_large_file(code: str, max_lines: int = 200) -> list[dict]:
    """将大文件按函数边界分块"""
    lines = code.split("\n")
    if len(lines) <= max_lines:
        return [{"chunk_index": 0, "code": code}]

    # 按函数/类边界分块（Python 用 AST，其他语言用正则）
    chunks = []
    # ... 分块逻辑
    return chunks
```

### 5.3 问题去重与合并

```python
def merge_issues(all_issues: list[dict]) -> list[dict]:
    """多个 Agent 可能发现同一个问题，需要去重"""
    seen = set()
    unique = []
    for issue in all_issues:
        key = (issue["line"], issue["category"], issue["description"][:50])
        if key not in seen:
            seen.add(key)
            unique.append(issue)
    return sorted(unique, key=lambda x: severity_order(x["severity"]))
```

---

## 六、验收标准

- [ ] 能接收代码片段并完成三维度（安全/性能/风格）审查
- [ ] 三个审查 Agent 并行工作
- [ ] 报告按严重程度分级（Critical / High / Medium / Low）
- [ ] 安全审查至少覆盖：SQL 注入、硬编码密钥、命令注入
- [ ] 用 3 段有真实问题的代码验证，每段至少检出 1 个 Critical
- [ ] 误报率可控（不对正常代码标记 Critical）

---

## 七、提交物

1. 完整项目代码（GitHub 仓库）
2. README.md：项目介绍、安装步骤、使用说明
3. 3 个以上的测试用例及审查结果截图

完成本项目后，继续 → [14-项目3-CLI全栈开发Agent.md](./14-项目3-CLI全栈开发Agent.md)
