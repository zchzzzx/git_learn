# 项目 3：CLI 全栈开发 Agent

> **建议时长**：3 天
>
> **项目定位**：将模块 5 的手写 Agent 循环能力推至极限——Agent 不仅能调用工具，还能**生成代码、写入文件、自我检查、自动修复**。这是三个项目中**最酷、最能展示综合能力**的一个。

---

## 一、项目概述

构建一个命令行 Agent，用户用自然语言描述需求，Agent 自动完成项目结构规划、代码生成、写入文件、自我检查和修复，最终输出一个可运行的项目。

### 核心场景

```
用户：做一个带搜索和标签功能的博客网站

Agent：[规划阶段]
      需求分析：博客网站，需要文章列表、搜索、标签筛选
      技术选型：Flask + SQLite + 简单的 HTML/CSS
      文件结构：
        blog/
        ├── app.py          (Flask 主应用)
        ├── models.py       (数据库模型)
        ├── templates/
        │   ├── index.html  (文章列表)
        │   └── post.html   (文章详情)
        ├── static/
        │   └── style.css
        └── requirements.txt
      
      是否继续？(y/n)

用户：y

Agent：[实现阶段]
      [1/5] 生成 app.py ... ✓ 已写入
      [2/5] 生成 models.py ... ✓ 已写入
      [3/5] 自检：发现 models.py 第 10 行 import 缺失
      [修复] models.py 已修复
      [4/5] 生成 templates/index.html ... ✓ 已写入
      [5/5] 生成 requirements.txt ... ✓ 已写入
      
      [验证] 尝试启动... ✓ Flask 启动成功
      [验证] 访问 / 返回 200
      
      项目已生成在 ./blog/ 目录
      运行方式：cd blog && pip install -r requirements.txt && python app.py
```

---

## 二、功能清单

| 优先级 | 功能 | 说明 |
|--------|------|------|
| P0 | **需求理解** | 解析自然语言需求，输出项目结构和计划 |
| P0 | **代码生成** | 按计划逐步生成文件并写入磁盘 |
| P0 | **自我审查** | 生成后立即检查语法错误和缺失依赖 |
| P0 | **自动修复** | 发现问题后自动修复（最多 3 轮） |
| P1 | **运行验证** | 尝试启动项目，捕获运行时错误并修复 |
| P1 | **依赖管理** | 自动生成 requirements.txt |
| P2 | **README 生成** | 自动生成项目 README |
| P2 | **多语言支持** | Python / JavaScript / HTML 项目 |

---

## 三、架构设计

```
┌────────────────────────────────────────────────────────┐
│                  用户自然语言需求                         │
│  "做一个带搜索功能的任务管理 CLI 工具"                    │
└───────────────────────┬────────────────────────────────┘
                        │
┌───────────────────────▼────────────────────────────────┐
│               规划 Agent（Plan Agent）                   │
│  需求分析 → 技术选型 → 目录结构设计 → 生成步骤列表       │
│  输出：计划（用户确认后才执行）                           │
└───────────────────────┬────────────────────────────────┘
                        │ 用户确认
                        ▼
┌────────────────────────────────────────────────────────┐
│               实现循环（Implement Loop）                  │
│                                                        │
│  for each file in plan.files:                          │
│    ┌─────────────┐                                     │
│    │ 1. 生成代码  │← 带项目上下文的 LLM prompt           │
│    └──────┬──────┘                                     │
│           ▼                                            │
│    ┌─────────────┐                                     │
│    │ 2. 写入文件  │  fs.writeFile()                      │
│    └──────┬──────┘                                     │
│           ▼                                            │
│    ┌─────────────┐                                     │
│    │ 3. 自我审查  │  pylint/flake8 + LLM review         │
│    └──────┬──────┘                                     │
│           │                                            │
│      ┌────┴────┐                                       │
│      │ 有错误？  │                                       │
│      └────┬────┘                                       │
│      是   │   否                                        │
│      ▼         ▼                                       │
│  ┌──────────┐  ┌──────────┐                           │
│  │ 4. 修复   │  │ 下一文件  │                           │
│  │ (≤3轮)   │  └──────────┘                           │
│  └────┬─────┘                                           │
│       │                                                │
│  3轮后仍有错？→ 标记为"需人工处理"                        │
└────────────────────────────────────────────────────────┘
                        │
                        ▼
┌────────────────────────────────────────────────────────┐
│               验证 Agent（Verify）                       │
│  运行项目 → 捕获启动错误 → 修复 → 确认可运行              │
└────────────────────────────────────────────────────────┘
                        │
                        ▼
                  可运行的项目目录
```

---

## 四、技术栈

| 层次 | 技术选型 | 理由 |
|------|----------|------|
| **LLM** | GPT-4o（代码生成要高质量） | 复杂代码生成 |
| **代码检查** | Python AST + pylint + flake8 | 确定性语法检查 |
| **框架** | 不依赖 Agent 框架，手写循环 | 保持最大灵活性 |
| **文件操作** | Python `pathlib` + `subprocess` | 标准库足够 |
| **前端** | 纯 CLI（命令行交互） | 本项目重点在后端逻辑 |

---

## 五、关键实现要点

### 5.1 规划阶段

```python
def plan_project(requirements: str) -> dict:
    """将自然语言需求转换为项目计划"""
    prompt = f"""分析以下需求，输出详细的实现计划。

需求：{requirements}

请输出 JSON 格式的计划：
{{
  "project_name": "项目名",
  "description": "一句话描述",
  "tech_stack": {{"language": "...", "framework": "...", "database": "..."}},
  "files": [
    {{"path": "app.py", "description": "Flask 主应用，路由和启动", "dependencies": []}},
    {{"path": "models.py", "description": "SQLAlchemy 数据模型", "dependencies": ["app.py"]}},
    ...
  ],
  "setup_steps": ["pip install -r requirements.txt", "python app.py"]
}}"""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)
```

### 5.2 代码生成上下文

每次生成代码时，把已经生成的文件摘要注入 Prompt，保证一致性：

```python
def generate_file(file_plan: dict, project_context: str) -> str:
    """生成单个文件的代码，带上项目上下文"""
    prompt = f"""## 项目描述
{project_context}

## 当前文件
路径：{file_plan['path']}
描述：{file_plan['description']}

## 已生成的文件摘要
（确保当前文件与已有文件兼容、import 正确）

## 要求
- 只输出代码（Markdown 代码块中）
- 所有 import 写清楚
- 添加必要的错误处理"""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
    )
    return extract_code_block(response.choices[0].message.content)
```

### 5.3 自我审查 + 自动修复循环

```python
def generate_with_self_correction(file_plan: dict, context: str, max_attempts: int = 3) -> tuple[str, list[str]]:
    """生成代码 + 自我审查 + 自动修复"""
    code = generate_file(file_plan, context)
    issues_history = []

    for attempt in range(max_attempts):
        # 1. 语法检查（确定性）
        syntax_errors = check_syntax(code, file_plan["path"])
        # 2. LLM 审查
        llm_issues = review_code_llm(code)

        all_issues = syntax_errors + llm_issues
        if not all_issues:
            return code, issues_history

        issues_history.extend(all_issues)

        # 3. 修复
        fix_prompt = f"""修复以下代码中的问题：
代码：```{code[:3000]}```

问题列表：
{chr(10).join([f'- {i}' for i in all_issues])}

只输出修复后的完整代码："""
        code = extract_code_block(
            client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": fix_prompt}],
            ).choices[0].message.content
        )

    return code, issues_history  # 3 轮后仍有问题，标记
```

### 5.4 运行验证

```python
def verify_project(project_dir: str) -> dict:
    """尝试运行项目，捕获错误"""
    import subprocess
    import tempfile

    try:
        result = subprocess.run(
            ["python", "app.py"],
            cwd=project_dir,
            capture_output=True,
            text=True,
            timeout=10,  # 10 秒超时
        )
        if result.returncode == 0:
            return {"success": True, "output": result.stdout}
        else:
            return {"success": False, "error": result.stderr}
    except subprocess.TimeoutExpired:
        return {"success": True, "note": "应用似乎正常启动（超时前未退出）"}
    except Exception as e:
        return {"success": False, "error": str(e)}
```

---

## 六、验收标准

- [ ] 用户用自然语言描述需求 → Agent 输出项目计划 → 用户确认 → 生成代码
- [ ] 至少能生成 3 种类型：CLI 工具、Web API（Flask/FastAPI）、静态网页
- [ ] 自我审查能发现至少：语法错误、import 缺失、变量未定义
- [ ] 简单错误自动修复成功率 > 60%
- [ ] 生成的项目能实际运行
- [ ] 出错时有清晰的回滚/标记机制

---

## 七、提交物

1. 完整项目代码（GitHub 仓库）
2. README.md：项目介绍、安装步骤、使用说明
3. 3 个不同类型项目生成的 demo 截图或录屏

完成本项目后，继续 → [15-面试准备.md](./15-面试准备.md)
