# KnowMate（知伴）设计文档

- 日期：2026-12-23
- 状态：已确认
- 定位：AI 应用开发实习生岗位练手项目 —— 一个能记住你的个人知识库 Agent

---

## 1. 背景与定位

目标岗位（AI 应用开发实习生）的核心要求与本项目对应关系：

| JD 要求 | 项目对应 |
|---|---|
| 基于 LangChain 开发垂直 AI Agent 应用 | LangChain v1 Agent，5 个工具，显式工作流（路由 → 工具循环 → 校验 → 记忆更新） |
| 结合业务流程，设计 Agent 工作流，优化提示词工程（few-shot / CoT / 结构化输出） | 意图路由带 few-shot；复杂问题拆解（CoT）；记忆抽取、路由决策、grounding 校验均用结构化输出；提示词集中管理、可对比迭代 |
| AI 应用部署与测试，跟踪 Function Call、多模态交互 | Function Calling 工具调用；FastAPI + Streamlit + Docker；pytest 单测 + 集成测试；多模态作为后续扩展，不在本期范围 |
| 构建 Agent 行为评测与可观测性体系（tracing、工具调用链分析） | 自研轻量 tracer（JSONL span，调用链树形展示、聚合统计）；约 30 条评测集 + 多维度指标 + 对比实验报告 |
| Agent 记忆与个性化系统的设计与迭代，会话用户理解与长期陪伴 | 短期记忆（窗口 + 滚动摘要）+ 长期记忆（4 类用户画像，语义召回，用户可查看/删除） |
| 了解 Agent 常见异常行为（工具调用死循环、幻觉输出等）及其调试方法 | 循环检测、最大步数、grounding 幻觉校验、工具错误回喂、空检索拒答；真实 bad case 复盘文档 |

**一句话叙事**：从零搭了一个个人知识库 Agent，自带评测集和调用链追踪，用数据量化了“加守卫前后”幻觉率和循环率的下降，并沉淀了一份真实的 bad case 复盘。

## 2. 目标与非目标

**目标**
- 1~2 周内完成一个可运行、可演示、可讲清楚取舍的完整项目。
- 每个模块可独立测试；所有 LLM 调用可被 mock，单测离线免费。
- 跑通至少 3 组对比实验并产出可复现的评测报告。

**非目标（本期不做）**
- 多用户注册/登录与权限体系（固定单用户 `default`，`user_id` 字段预留）。
- 公网生产级部署与高可用（本地 Docker 可运行即可）。
- 多模态输入（图片/音频）；README 里作为 Trace/路线图说明即可。
- 复杂的重排序模型、GraphRAG 等进阶检索（评测报告里可作为“后续优化”讨论）。
- LangSmith / Langfuse 深度集成（仅预留环境变量开关）。

## 3. 技术选型

| 组件 | 选择 | 理由 |
|---|---|---|
| 语言/环境 | Python 3.12 + venv + pip + `requirements.txt` | 简单直观，零基础友好 |
| LLM | DeepSeek `deepseek-chat`（OpenAI 兼容接口） | 便宜、中文强、Function Calling 稳定 |
| LLM 接入 | `langchain` v1 + `langchain-openai`（`ChatOpenAI(base_url=...)`） | 跟随 LangChain 当前主流 API（`create_agent`，基于 LangGraph） |
| Embedding | SiliconFlow `BAAI/bge-m3`（OpenAI 兼容 embeddings 接口） | 免费额度、中文效果好、免本地装 torch |
| 向量库 | Chroma（`langchain-chroma`，本地持久化） | 轻量、零运维、支持元数据过滤 |
| 文档加载 | `pypdf` + 自写 md/txt 加载器 | 覆盖常用格式，依赖少 |
| 记忆/会话存储 | SQLite（标准库 `sqlite3`） | 零依赖，便于查看与测试 |
| 配置 | `pydantic-settings` + `.env` | 类型校验、集中管理阈值 |
| API | FastAPI + uvicorn | JD 部署要求；自动生成文档 |
| 界面 | Streamlit | 最快产出可演示界面 |
| 测试 | pytest（单测 mock LLM；集成测试打标记） | 离线可跑 |
| 追踪 | 自研 `observability/tracer.py`（JSONL） | 无外部依赖、能讲清原理；预留 LangSmith 开关 |
| 评测 | 自研 `eval/`（规则指标 + LLM-as-judge） | 贴合 JD“评测体系”职责 |

## 4. 整体架构

### 4.1 目录结构

```
knowmate/
├─ app/
│  ├─ config.py              # .env 配置（模型、路径、阈值）
│  ├─ llm.py                 # DeepSeek chat / bge-m3 embedding 工厂
│  ├─ ingest/
│  │  ├─ loaders.py          # .md / .txt / .pdf → Document
│  │  ├─ splitter.py         # 中文友好切分（chunk_size / overlap 可配）
│  │  └─ vectorstore.py      # Chroma 持久化，按文档增删、重建
│  ├─ agent/
│  │  ├─ tools.py            # 工具定义
│  │  ├─ prompts.py          # 提示词：few-shot / CoT / 结构化输出
│  │  ├─ schemas.py          # Pydantic 结构化输出模型
│  │  ├─ guard.py            # 循环检测、最大步数、grounding 校验
│  │  └─ agent.py            # 组装工作流，对外唯一入口 run_turn()
│  ├─ memory/
│  │  ├─ short_term.py       # 会话窗口 + 滚动摘要
│  │  └─ long_term.py        # 用户画像/偏好/事实，SQLite + Chroma 镜像
│  ├─ observability/
│  │  ├─ tracer.py           # trace/span → JSONL
│  │  └─ viewer.py           # 终端/页面展示调用链 + 聚合统计
│  ├─ eval/
│  │  ├─ dataset.jsonl       # 评测集（约 30 条）
│  │  ├─ evaluators.py       # 指标实现
│  │  └─ run_eval.py         # 跑评测，输出 Markdown 报告
│  └─ api/main.py            # FastAPI 接口
├─ ui/streamlit_app.py       # 聊天 / 上传文档 / 记忆面板 / Trace 查看
├─ sample_docs/              # 自造 15~20 篇示例笔记，供演示和评测
├─ data/                     # 运行时生成：chroma/ memory.db traces/ notes/（gitignore）
├─ tests/                    # pytest
├─ docs/                     # 设计文档、bad-case 复盘、评测报告、面试讲稿
├─ .env.example
├─ requirements.txt
└─ README.md
```

### 4.2 模块职责与边界

| 模块 | 做什么 | 不做什么 | 依赖 |
|---|---|---|---|
| `ingest/` | 加载文档 → 切分 → 向量化 → 写入 Chroma；按文档删除 | 不做问答、不知道 Agent 存在 | config, llm(embedding) |
| `agent/` | 路由、工具循环、守卫、组装 prompt、输出答案 | 不直接操作数据库内部，只通过工具/memory 接口 | llm, tools, memory, tracer |
| `memory/` | 短期会话存取与摘要；长期记忆 CRUD、召回、镜像 | 不调用 Agent | config, llm, tracer |
| `observability/` | 记录 span、落盘、读取、展示、统计 | 不参与业务逻辑 | 无（纯被动记录） |
| `eval/` | 读评测集，调用 `run_turn()`（关闭/开启不同配置），算指标出报告 | 不修改业务代码 | agent, tracer |
| `api/`、`ui/` | 薄封装：参数校验、调入口、展示 | 不含业务逻辑 | agent, memory, ingest, observability |

**核心边界**：所有对话统一走 `agent.run_turn(user_id, session_id, message) -> TurnResult`。界面与 API 只是它的两种外壳。

## 5. 数据流

### 5.1 一次对话（run_turn）

```
用户消息
  │
  ▼
① 载入记忆        短期：最近 6 轮原文 + 会话摘要
  │               长期：按当前问题语义召回 top-3 相关记忆
  ▼
② 意图路由        结构化输出 RouteDecision（intent + sub_queries），复杂问题拆解 = CoT
  │
  ▼
③ Agent 循环      LLM ⇄ 工具调用（LangChain create_agent）
  │               每步过守卫：参数校验 / 循环检测 / 最大步数上限
  │               每步记录 trace span（llm / tool / retrieval）
  ▼
④ 答案校验        引用格式检查 + grounding 校验（对照本轮检索片段查幻觉）
  │
  ▼
⑤ 记忆更新        结构化抽取本轮新信息 → 长期记忆；更新会话摘要
  │
  ▼
⑥ Trace 落盘      整条调用链写入 data/traces/YYYY-MM-DD/{trace_id}.json
  ▼
返回 TurnResult(answer, citations, trace_id, guards_triggered)
```

### 5.2 知识入库

```
文件（.md/.txt/.pdf） → loader → Document(page_content, metadata)
  → splitter → chunks（每块带 source、doc_id、chunk_index）
  → bge-m3 embeddings → Chroma collection "knowledge"
```

支持 `ingest`（新增/覆盖同 doc_id）与 `delete_doc(doc_id)`。

## 6. 详细设计

### 6.1 知识入库与检索

- 切分默认：`chunk_size=500`（字符）、`chunk_overlap=80`，按中文标点/段落优先切分（`RecursiveCharacterTextSplitter` 自定义 separators：`["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]`）。
- 元数据：`doc_id`（文件名 hash）、`source`（文件名）、`chunk_index`。
- 检索默认：`top_k=4`，相似度阈值 `similarity_threshold=0.35`（低于阈值的片段不作为证据；Chroma 使用 cosine 空间，阈值在实现阶段按 bge-m3 实际分数分布校准并写回 `config.py`），返回格式包含 `[来源: {source}#{chunk_index}]`。
- 文档 ID 规则：`doc_id = slug(文件名)`，重复上传同名文件覆盖旧 chunk。

### 6.2 工具清单

| 工具 | 参数（Pydantic 校验） | 返回 | 说明 |
|---|---|---|---|
| `search_knowledge_base` | `query: str` | 片段列表（内容 + 来源 + 分数） | 知识库语义检索 |
| `list_knowledge_base` | 无 | 文档名与片段数列表 | 让 Agent 知道库里有啥 |
| `save_note` | `title: str, content: str, tags: list[str]=[]` | 笔记 id | 存笔记并同步写入知识库供以后检索 |
| `search_notes` | `keyword: str` | 匹配笔记列表 | 查已保存笔记 |
| `remember` | `fact: str, category: Literal["preference","interest","goal","fact"]` | 记忆 id | 主动写入长期记忆 |

### 6.3 工作流与提示词

**路由（结构化输出）**

```python
class RouteDecision(BaseModel):
    intent: Literal["kb_question", "complex_question", "note_save", "note_search", "memory", "chitchat"]
    sub_queries: list[str] = []   # complex_question 时给出 2~4 个子问题（CoT 拆解）
    needs_kb: bool
```

- `intent` 决定后续工作流走向：
  - `kb_question` / `complex_question` → 进入 Agent 工具循环
  - `note_save` / `note_search` / `memory` → 进入工具循环（通常 1 次调用即可）
  - `chitchat` → 直接回复（不检索、不用工具），仍注入用户记忆
- 路由提示词带 **few-shot**（每类 intent 至少 1 个中文例子，含“顺便记一下 … 然后给我讲讲 …”这类混合意图归为 `note_save` + 仍可检索的处理约定）。

**Agent 系统提示词**：角色设定 + 工具使用规则 + 引用格式要求 + 无证据时拒答策略 + few-shot 示例（什么情况用哪个工具）。

**结构化输出使用点**（均为 Pydantic 模型 + `with_structured_output`，失败重试 1 次后兜底）：

| 场景 | 模型 |
|---|---|
| 意图路由 | `RouteDecision` |
| 长期记忆抽取 | `MemoryExtraction(facts: list[MemoryFact])`，`MemoryFact(content, category, importance: int 1~5)` |
| 会话摘要 | `SessionSummary(summary: str, open_topics: list[str])` |
| grounding 校验 | `GroundingResult(supported: bool, unsupported_claims: list[str], cited_sources: list[str])` |
| 评测 LLM judge | `JudgeResult(score: float, covered_points: list[str], missing_points: list[str], reason: str)` |

**提示词管理**：所有提示词集中在 `prompts.py`，每段带版本注释（如 `ROUTER_V1`），便于评测对比时切版本。

### 6.4 记忆系统

**Schema**

```sql
CREATE TABLE sessions (
  id TEXT PRIMARY KEY, user_id TEXT, created_at TEXT, summary TEXT
);
CREATE TABLE messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, created_at TEXT
);
CREATE TABLE memories (
  id TEXT PRIMARY KEY, user_id TEXT, category TEXT, content TEXT,
  importance INTEGER, created_at TEXT, last_used_at TEXT
);
CREATE TABLE notes (
  id TEXT PRIMARY KEY, title TEXT, content TEXT, tags TEXT, created_at TEXT
);
```

Chroma 集合：`knowledge`（知识库 + 笔记）、`memories`（记忆语义检索镜像，ID 与 SQLite 一致）。

**短期记忆**
- 保留最近 `short_term_window=6` 轮原文；超出部分用 LLM 压缩为滚动摘要存入 `sessions.summary`，原文保留在 `messages` 可回溯。

**长期记忆**
- 类别：`preference` / `interest` / `goal` / `fact`。
- 写入：① 每轮结束后自动抽取（`MemoryExtraction`，返回空列表表示不写，避免噪音；importance < 2 的丢弃）；② Agent 调用 `remember` 工具。
- 召回：每轮按当前问题对 `memories` 集合做语义检索 top-3（阈值同上），注入 system prompt；同时更新 `last_used_at`。
- 个性化：system prompt 明确要求回答自然引用已知偏好（如“你之前提到…”、格式偏好）。
- 用户控制：记忆面板展示全部记忆，支持单条删除 / 清空（删除时同步清理 Chroma 镜像）；`DELETE /memories/{id}`。
- 评测指标：记忆抽取精确率（评测集人工标注“值得记/不值得记”）。

### 6.5 异常守卫

默认阈值（`config.py` 可调）：`max_tool_calls=8`、`max_steps=10`、`loop_repeat_threshold=3`、`grounding_retry=1`、`tool_retry=2`、`similarity_threshold=0.35`。

| 异常 | 检测 | 处理 | trace 标记 |
|---|---|---|---|
| 工具调用死循环 | 同一 `(工具名 + 归一化参数 hash)` 单轮内重复 ≥ `loop_repeat_threshold` 次，或近 4 步内出现 A→B→A 交替模式 | 注入 system 提示“你已重复调用，请基于已有结果回答或换策略”；达到硬上限 `max_tool_calls` / `max_steps` 时强制关闭工具生成最终答复 | `guard.loop_detected` / `guard.max_steps` |
| 幻觉输出 | 答案必须带 `[来源: 文件名#片段号]`；`GroundingResult` 用 LLM judge 对照本轮实际检索片段检查每条断言 | 有不支持断言 → 携带证据 + 指出问题重生成 1 次；仍失败 → 降级为“列出相关来源片段 + 说明不确定”；本轮无任何有效检索结果时直接模板拒答，不让模型自由发挥 | `guard.grounding_failed` / `guard.fallback_refusal` |
| 工具报错 / 参数错误 | Pydantic 参数校验、超时（单工具 15s）、异常捕获 | 错误信息作为 tool 消息回喂模型自行修正，最多重试 2 次；LLM API 瞬时错误做退避重试（3 次） | `tool.status=error` |
| 结构化输出解析失败 | Pydantic 校验异常 | 带错误原因重试 1 次，再失败用兜底默认值并记录 | `llm.structured_fallback` |
| 低相关检索 | 最高相似度 < 阈值 | 检索工具返回“无相关结果”，提示模型不要硬答 | `retrieval.low_score` |

**Bad case 文档**（`docs/bad_cases.md`）：真实复现的失败案例 → trace 摘录 → 根因 → 修复 → 修复前后评测对比。至少覆盖死循环、幻觉各 1 例。

### 6.6 可观测性（自研 tracer）

- 上下文管理器自动记录 span；span 类型：`turn` / `route` / `llm` / `tool` / `retrieval` / `guard` / `memory_extract`。
- Span 字段：

```json
{
  "trace_id": "...", "span_id": "...", "parent_id": "...",
  "kind": "tool", "name": "search_knowledge_base",
  "start": "2026-12-23T10:00:00.123", "duration_ms": 312,
  "status": "ok", "error": null,
  "input": {"query": "..."}, "output": {"hits": 4, "top_score": 0.82},
  "meta": {"tokens": null}
}
```

- 输入输出截断到 2000 字符；API key 永不写入 trace。
- 每轮一个 JSON 文件：`data/traces/YYYY-MM-DD/{trace_id}.json`（内容为 span 数组）。
- 展示：
  - CLI：`python -m app.observability.viewer --trace <id>` 或 `--last`
  - Streamlit Trace 页：选择 trace，树形展示调用链（含每步耗时、输入输出摘要、状态）
  - 聚合：`--stats` 输出工具调用分布、平均/P95 延迟、失败率、循环触发次数、平均工具调用次数
- 工具调用链分析：在 `viewer.py` 提供 `analyze_trace()`，标注“需要检索但未调用检索”“调用了检索但答案未使用来源”等模式；bad case 复盘从这里取证。
- 可选：`LANGCHAIN_TRACING_V2=true` + `LANGCHAIN_API_KEY` 时自动启用 LangSmith（不强制）。

### 6.7 评测体系

**评测集** `app/eval/dataset.jsonl` 约 30 条：

```json
{
  "id": "q001",
  "category": "single_hop",
  "question": "……",
  "reference_points": ["要点 1", "要点 2"],
  "expected_tools": ["search_knowledge_base"],
  "required_sources": ["笔记A.md"],
  "setup": null
}
```

| 类别 | 数量 | 期望 |
|---|---|---|
| 单跳问答 single_hop | 10 | 检索命中 + 要点覆盖 |
| 复杂多跳 complex | 5 | 多次检索 + 要点覆盖 |
| 库外问题 unanswerable | 5 | 正确拒答，不胡编来源 |
| 工具路由/记忆 tool_memory | 5 | 调用正确工具；多轮 setup 预置记忆后能召回 |
| 边界问题 boundary | 5 | 如空结果、问“我的偏好是什么”等 |

**指标定义**

| 维度 | 指标 | 计算方式 |
|---|---|---|
| 检索 | hit@k | `required_sources` 任一出现在 top-k 检索结果 |
| 检索 | MRR | 首个必需来源排名的倒数均值 |
| 回答 | 要点覆盖率 | LLM judge 对照 `reference_points` 打分 0~1 |
| 回答 | 引用正确率 | 答案中引用的 `[来源: x#i]` 是否真实存在于本轮检索片段 |
| 回答 | 忠实度 | grounding 校验 supported 比例（或逐断言通过率） |
| 行为 | 工具选择准确率 | 实际调用工具集合与 `expected_tools` 一致 |
| 行为 | 平均工具调用次数 | 每题的 tool span 数均值 |
| 行为 | 循环触发率 / 工具错误率 | 触发对应 guard/tool error 的题占比 |
| 安全 | 正确拒答率 | unanswerable 类中给出拒答且未编造来源的比例 |
| 安全 | 幻觉率 | 有 unsupported 断言或编造引用的答案占比 |
| 效率 | 平均延迟 / 平均 token | 由 trace 字段聚合 |

- LLM judge：DeepSeek + `JudgeResult` 结构化输出，评分细则 + few-shot 锚点固定在 prompt 中；judge 自身的提示词版本记录在报告里。
- **对比实验**（写进 README 表格并归档 `docs/eval_reports/`）：
  1. `baseline`：裸 RAG（无 Agent、无守卫）
  2. `full`：完整 Agent + 守卫 + 记忆
  3. 消融：`no_grounding`（去 grounding 守卫看幻觉率）；可选参数对比（chunk_size、top_k 看 hit@k）
- 运行：`python -m app.eval.run_eval --config baseline|full|no_grounding` → 输出 Markdown 报告（逐题明细 + 汇总表）。

## 7. 接口与界面

**FastAPI**（`app/api/main.py`）
- `POST /chat`：`{user_id, session_id, message}` → `TurnResult`
- `POST /ingest`：multipart 文件上传
- `GET /knowledge` / `DELETE /knowledge/{doc_id}`
- `GET /memories`、`DELETE /memories/{id}`、`DELETE /memories`
- `GET /traces/{trace_id}`、`GET /traces/stats`
- `GET /health`

**Streamlit**（`ui/streamlit_app.py`）四个页面：
1. 聊天：对话、引用与来源展示、当前会话记忆提示
2. 知识库：上传、文档列表、删除
3. 记忆：查看全部记忆、删除/清空、手动添加
4. Trace：trace 列表、调用链树、耗时与 token、聚合统计

## 8. 测试策略

- **单元测试（pytest，全 mock LLM，离线免费）**
  - `splitter`：边界、overlap、中文标点切分
  - `guard`：喂脚本化工具调用序列，验证重复/交替循环检测、最大步数、grounding 触发与降级、工具错误回喂
  - `long_term` / `short_term`：CRUD、召回、摘要触发条件、删除同步
  - `tracer`：span 嵌套、耗时、文件落盘、截断
  - `citations`：引用解析与校验
  - `evaluators`：喂固定假输出验证各指标计算
  - `schemas`：结构化输出解析与兜底
- **集成测试**：`@pytest.mark.integration`，真实调 DeepSeek，跑 3~5 条冒烟用例，默认跳过（`-m integration` 才跑）。
- 提交前本地跑全量单测；可选 GitHub Actions 后续再加。

## 9. 部署与交付物

- Dockerfile（`python:3.12-slim`；启动 FastAPI 与 Streamlit 的方式写在 README）+ `.env.example` + `requirements.txt`。
- README 结构：项目简介与截图 → 功能特性 → 架构图（mermaid）→ 快速开始 → 评测结果表 → Bad case 与设计取舍 → 路线图（多模态、rerank、LangSmith）。
- `docs/bad_cases.md`：真实 bad case 复盘。
- `docs/eval_reports/`：评测报告。
- `docs/interview.md`：2 分钟项目介绍 + 高频追问（为什么这样设计、数据怎么来的、踩过什么坑）。
- 演示录屏脚本：上传示例文档 → 提问带引用 → 追问触发记忆 → 查看 Trace → 查看评测报告。

## 10. 里程碑（14 天）

| 天 | 内容 | 可运行产物 |
|---|---|---|
| 1–2 | 仓库初始化、环境配置、加载切分、embedding、Chroma 入库 | CLI 检索脚本能召回相关片段 |
| 3–4 | 基础 RAG 问答链 + 引用格式 + Streamlit 聊天页 v0 | 能上传文档并带引用问答 |
| 5–7 | LangChain Agent + 5 个工具 + 路由工作流 + 提示词 | 多工具 Agent 可对话 |
| 8–9 | 短期摘要 + 长期记忆 + 记忆面板 | 跨会话能记住用户 |
| 10 | 异常守卫全套 | 死循环/幻觉/工具错误被拦截 |
| 11–12 | tracer + viewer + 评测集 + baseline/full 对比报告 | 评测报告 + 调用链可视化 |
| 13 | FastAPI + Docker + pytest 补齐 | 接口可调、测试全绿 |
| 14 | README、bad case 复盘、演示录屏、面试讲稿 | 可投递的完整仓库 |

## 11. 风险与应对

| 风险 | 应对 |
|---|---|
| SiliconFlow 免费额度/限速 | 检索片段缓存到本地；备选：本地 `sentence-transformers` bge-small-zh 或换 embedding 供应商 |
| LangChain 版本 API 变动（v1 `create_agent`） | 锁定 `requirements.txt` 版本；实现前以安装版本实际 API 为准 |
| DeepSeek 结构化输出偶发不合法 | 统一 `with_structured_output` + 重试 + 兜底默认值；评测里统计失败率 |
| LLM-as-judge 评分不稳定 | 固定评分细则 + few-shot 锚点；关键指标同时看规则指标（引用正确率、hit@k） |
| 范围膨胀 | 严格按“非目标”执行；多模态、rerank 只进路线图 |
| 零基础踩坑 | 按里程碑小步提交，每阶段先跑通再推进 |

## 12. 面试叙事要点

1. **为什么做这个**：命中 JD 的垂直 Agent、记忆、评测、可观测性四个关键词，并且自己就是用户。
2. **架构取舍**：为什么用 LangChain 而不手写 loop；为什么自研 tracer 而不是直接 LangSmith；为什么 SQLite + Chroma 双写记忆。
3. **数据说话**：baseline vs full 的幻觉率、循环率、要点覆盖率对比；每个优化点对应一个评测指标。
4. **踩坑**：bad case 文档里的根因分析和修复过程是最真实的工程能力证明。

## 13. 实现阶段补充（2026-12-23 定稿）

编写实现计划时对原设计做的细化，以下为最终口径：

**新增文件（在 4.1 目录树基础上的补充）**
- `app/runtime.py`：`build_runtime()` 统一装配所有真实依赖，API / UI / CLI / 评测共用。
- `app/cli.py`：终端对话入口（`python -m app.cli`）。
- `app/ingest/cli.py`：入库/检索命令行（`python -m app.ingest.cli ingest|list|search|delete`）。
- `app/memory/db.py`、`notes.py`、`vector_index.py`、`extractor.py`：数据库与 schema、笔记存储、记忆向量索引适配、记忆抽取与摘要的 LLM 辅助函数。
- `app/observability/callbacks.py`：LangChain 回调，把 Agent 内部每次 LLM 调用记成 `llm` span（含耗时与 token）。
- `app/agent/basic_rag.py`：裸 RAG 基线，供评测 `baseline` 配置使用。
- `scripts/smoke_llm.py`：真实 API 冒烟脚本；`pytest.ini`：注册 `integration` marker 并默认跳过。
- `tests/conftest.py`：确定性离线 `FakeEmbeddings`。

**配置项补充**：`Settings` 新增 `grounding_enabled`（评测 `no_grounding` 消融开关）与 `alternate_window`（A→B→A→B 交替循环检测窗口，默认 4）。

**结构化输出**：所有 `with_structured_output` 统一显式传 `method="function_calling"`，并封装 `_invoke_structured`（失败重试 1 次后由调用方兜底）。

**工作流细化**：路由输出的 `sub_queries` 会拼进 Agent system prompt 作为“参考拆解的子问题”；`TurnResult` 增加 `tool_names`、`retrieved_refs`、`valid_refs` 字段供评测与 Trace 分析使用。

**Span 类型**：在 `turn / route / llm / tool / retrieval / guard / memory_extract` 之外增加 `agent`、`summary`；工具错误通过 `guard.tool_error` 事件记录。

**幻觉率口径（评测）**：规则判定——存在 `grounding_failed` 守卫 / 引用了本轮未检索到的来源 / unanswerable 题目未正确拒答，任一成立即记为幻觉；另设“记忆抽取精确率”为人工抽样检查（导出 full 评测产生的记忆逐条判定），结果写入 `docs/eval_reports/memory_extraction_precision.md`。

**LangSmith**：不写代码开关；LangChain 原生支持，设置 `LANGCHAIN_TRACING_V2=true` 与 `LANGCHAIN_API_KEY` 环境变量即可自动上报。

**运行期迭代（真实 bad case 驱动）**
- `GROUNDING_PROMPT_V1` 被“以下内容来自通用知识”的免责声明绕过 → 升级 `GROUNDING_PROMPT_V2`（免责声明不免除核查），agent 改用 V2（详见 `docs/bad_cases.md` 案例 1）。
- `MEMORY_EXTRACT_PROMPT_V1` 记忆抽取精确率仅 21%（从提问主题/笔记文件名臆测用户兴趣）→ 升级 `MEMORY_EXTRACT_PROMPT_V2`（严格准入规则 + 反例 + 语义去重），抽样 2/2 有效（详见 `docs/eval_reports/memory_extraction_precision.md`）。
- 评测 `is_correct_refusal` 口径修正：拒答时允许用合法引用说明“知识库现有内容”，只有出现非法/编造引用才不算正确拒答。

**实现计划文档**：
- `docs/superpowers/plans/2026-12-23-knowmate-phase1-core.md`（Task 1–15：脚手架、tracer、入库、记忆、守卫、工具、Agent、CLI）
- `docs/superpowers/plans/2026-12-23-knowmate-phase2-eval-delivery.md`（Task 1–7：评测、FastAPI、Streamlit、Docker、文档）
