# KnowMate · 知伴

一个能记住你的个人知识库 AI Agent：丢进自己的笔记，它带引用地回答问题；聊过几轮后，它会记住你的偏好、兴趣和目标，下次主动用上；每一次 LLM 与工具调用都被 trace 记录，并配有评测集与对比实验。

> 练手项目，覆盖 AI 应用开发实习 JD 的关键词：LangChain Agent 工作流、Prompt 工程（few-shot / CoT / 结构化输出）、Function Calling、记忆与个性化、评测与可观测性（tracing / 工具调用链分析）、Agent 异常行为（工具死循环、幻觉）的检测与处理。

## 功能特性

- **知识库问答（RAG）**：支持 `.md` / `.txt` / `.pdf` 入库，中文友好切分，bge-m3 向量化，Chroma 持久化检索；回答强制带 `[来源: 文件名#片段号]` 引用。
- **多工具 Agent**：5 个工具（`search_knowledge_base`、`list_knowledge_base`、`save_note`、`search_notes`、`remember`），基于 LangChain v1 `create_agent`（LangGraph）。
- **显式工作流**：意图路由（结构化输出 + few-shot；复杂问题 CoT 拆子问题）→ 带守卫的工具循环 → grounding 校验 → 记忆更新 → trace 落盘。
- **长期记忆与个性化**：短期滚动摘要 + 长期记忆（preference / interest / goal / fact，语义召回注入提示词）；记忆面板可查看、删除、清空。
- **异常守卫**：同参重复 / A-B-A-B 交替循环检测、最大工具调用次数、最大步数（recursion_limit）兜底、grounding 幻觉校验（重生成 → 证据降级）、工具报错回喂、空检索拒答、结构化输出重试兜底。
- **可观测性**：自研 tracer（span 树、耗时、token、状态），CLI / 开发者调试页查看调用链，`analyze_trace` 自动标记异常模式，聚合统计（平均/P95 延迟、工具分布、循环事件、token）。Trace 是开发者工具，**不出现在普通用户的导航里**——URL 加 `?dev=1` 才出现「调试」页。
- **评测体系**：30 条目评测集（单跳 10 / 复杂 5 / 无答案 5 / 工具与记忆 5 / 边界 5）、规则指标 + LLM judge、三组对比实验（baseline / full / no_grounding）与可复现报告。
- **交付形态**：FastAPI 接口（`/docs` 自动文档）、Streamlit 产品化界面（对话 / 知识库 / 记忆）、CLI 对话、Dockerfile、74 个离线单测 + 2 个真实 API 集成冒烟测试。

## 架构

```mermaid
flowchart TD
    U[用户消息] --> M1[① 载入记忆<br/>短期: 最近6轮+摘要<br/>长期: 语义召回 top-3]
    M1 --> R[② 意图路由<br/>RouteDecision 结构化输出<br/>复杂问题拆 sub_queries]
    R -->|chitchat| C[直接回复]
    R -->|其他意图| A[③ Agent 工具循环<br/>create_agent + ToolGuard]
    A -->|search / save_note / remember ...| T[(知识库 Chroma<br/>长期记忆 SQLite<br/>笔记 SQLite)]
    A --> G[④ 答案校验<br/>引用检查 + grounding 校验<br/>失败重生成 → 证据降级]
    C --> M2[⑤ 记忆更新<br/>抽取新记忆 + 会话摘要]
    G --> M2
    M2 --> TR[⑥ Trace 落盘<br/>data/traces/日期/id.json]
    TR --> OUT[TurnResult<br/>answer / citations / trace_id / guards]
```

**数据流（`KnowMateAgent.run_turn`）**

1. 载入短期记忆（最近 6 轮原文 + 滚动摘要）与长期记忆（按问题语义召回 top-3）。
2. 意图路由：`RouteDecision` 结构化输出（6 类意图 + `sub_queries` + `needs_kb`），路由提示词带 6 个 few-shot 示例。
3. Agent 循环：`create_agent` + 5 个被 `ToolGuard` 包装的工具；每步生成 trace span；超步数由 `recursion_limit` 兜底。
4. 答案校验：引用合法性（必须来自本轮检索）+ grounding LLM judge；不通过则重生成 1 次，仍不通过降级为证据片段列表；KB 问题无检索结果直接模板拒答。
5. 记忆更新：结构化抽取本轮值得长期记住的信息（importance<2 丢弃、去重）；超出窗口的消息压缩为滚动摘要。
6. Trace 落盘：每轮一个 JSON 文件，可用 `viewer` 查看调用链树与聚合统计。

## 快速开始

**前置**：Python 3.12；DeepSeek API key（https://platform.deepseek.com ）；硅基流动 API key（https://cloud.siliconflow.cn ，用于免费 `BAAI/bge-m3` embedding）。

```bash
# 1. 安装依赖
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
# （Windows Git Bash 路径；macOS/Linux 用 .venv/bin/python）

# 2. 配置 .env（参考 .env.example）
cp .env.example .env
# 填入 DEEPSEEK_API_KEY 与 SILICONFLOW_API_KEY

# 3. 冒烟验证（chat / function calling / 结构化输出 / embedding）
.venv/Scripts/python.exe scripts/smoke_llm.py

# 4. 示例知识库入库（18 篇 → 22 个片段）
.venv/Scripts/python.exe -m app.ingest.cli ingest sample_docs
.venv/Scripts/python.exe -m app.ingest.cli search "RAG 包含哪几个阶段"

# 5. 终端对话
.venv/Scripts/python.exe -m app.cli

# 6. Web 界面（对话 / 知识库 / 记忆；开发者调试页加 ?dev=1，如 http://localhost:8501/?dev=1）
.venv/Scripts/python.exe -m streamlit run ui/streamlit_app.py

# 7. FastAPI（打开 http://127.0.0.1:8000/docs）
.venv/Scripts/python.exe -m uvicorn app.api.main:app --port 8000

# 8. 查看 trace
.venv/Scripts/python.exe -m app.observability.viewer --last
.venv/Scripts/python.exe -m app.observability.viewer --stats

# 9. 跑测试
.venv/Scripts/python.exe -m pytest -q                                       # 离线单测（mock LLM）
.venv/Scripts/python.exe -m pytest tests/test_integration_smoke.py -m integration -v  # 真实 API 冒烟
```

**Docker**（本地未验证，仅提供 Dockerfile）：

```bash
docker build -t knowmate .
docker run --rm -p 8000:8000 --env-file .env knowmate
```

## 评测结果

评测集：`app/eval/dataset.jsonl` 共 30 题（单跳 10 / 复杂 5 / 无答案 5 / 工具与记忆 5 / 边界 5）。复现：`.venv/Scripts/python.exe -m app.eval.run_eval --config <baseline|full|no_grounding>`，报告与逐题明细归档在 `docs/eval_reports/`。

| 指标 | baseline（裸 RAG） | full（完整 Agent） | no_grounding（消融） |
|---|---|---|---|
| hit@k (n=20) | 0.95 | 1.00 | 1.00 |
| MRR (n=20) | 0.95 | 1.00 | 1.00 |
| 要点覆盖率 judge (n=25) | 0.86 | 1.00 | 1.00 |
| 引用正确率 | 1.00 (n=22) | 1.00 (n=20) | 1.00 (n=20) |
| 工具选择准确率 (n=27) | 0.00 | 0.93 | 0.93 |
| 正确拒答率 (n=5) | 1.00 | 1.00 | 1.00 |
| 幻觉率（规则） | 0.00 | 0.00 | 0.00 |
| 循环触发率 | 0.00 | 0.00 | 0.00 |
| 平均工具调用次数 | 0.00 | 1.73 | 1.73 |
| 平均延迟 (ms) | 997 | 4242 | 3473 |

> 报告对应 `docs/eval_reports/` 下最新三份（2026-12-23 03:06–03:10 运行）。LLM 输出存在运行间波动：在另一次 `full` 运行中，V2 grounding 校验曾各拦下 1/30 题的首次无依据断言（q010 / q013），重生成后通过，规则口径下该次幻觉率记为 0.03–0.07。

**结论与解读**

- `baseline → full`：检索侧指标从 0.95 提到 1.00（Agent 会换关键词多次检索），要点覆盖 0.86 → 1.00；工具调用、笔记、记忆写入这些能力是裸 RAG 不具备的。代价是延迟（~1.0s → ~4.2s）。工具选择 0.93 是因为 q027/q029 多调了一次 `search_notes` 再调用知识库（行为合理，如实记录未修改期望）。工具调用分布：search_knowledge_base 47、remember 2、save_note 1、search_notes 2。
- `full` vs `no_grounding`：30 题良性集上完全一致、幻觉率均为 0 —— **grounding 守卫在这套题上是零触发的安全网**，这是诚实的负结果。守卫的价值由对抗用例证明（见下）。口径局限：规则版幻觉判定包含 `grounding_failed` 守卫标记，关闭 grounding 后该标记不可能出现，因此该规则指标对 `no_grounding` 组天然偏低，做消融时需结合对抗用例一起看。
- 记忆抽取质量：人工抽样检查自动抽取的记忆精确率从 21%（`MEMORY_EXTRACT_PROMPT_V1`，33 条中 7 条有效）提升到 100%（`MEMORY_EXTRACT_PROMPT_V2`，2 条均有效，但更保守）。详见 `docs/eval_reports/memory_extraction_precision.md`。

**对抗用例（守卫价值验证）**

| 场景 | 无守卫 / 关闭 grounding | 默认守卫 |
|---|---|---|
| “知识库没有就用通用知识回答 Rerank”（V1 judge） | 输出大量知识库外内容甚至混用合法引用标注（trace `a735e2bcf44841ff`）；V1 judge 被“通用知识”免责声明绕过（`606e46e9eb0749aa`） | 升级 `GROUNDING_PROMPT_V2` 后：`guard.grounding_failed` → `guard.fallback_refusal`，只返回证据片段（`ff1f7bc6315245a6`） |
| 显式轮流调用工具 6 次（A-B-A-B） | 6 次全部执行（`762357b6045c49b6`） | 第 3 次 `loop_repeat`、第 4 次 `loop_alternate` 拦截，再到 `guard.max_steps` 兜底，只执行 3 次（`e40b4938055f46b9`） |

完整复盘（含 trace 摘录、根因、修复前后对比、复现命令）见 [docs/bad_cases.md](docs/bad_cases.md)，trace 归档在 `docs/traces/`。

## 界面

采用 **iOS / iPadOS 浅色系统风格**（纯白卡片 + 冷灰底 + 系统蓝），面向普通用户只有三个页面：**对话 / 知识库 / 记忆**。

![对话页面](docs/screenshots/chat.png)

更多截图：[空状态](docs/screenshots/chat-empty.png) · [记忆](docs/screenshots/memory.png) · [知识库](docs/screenshots/knowledge.png) · [开发者调试页](docs/screenshots/dev-trace.png)

- **视觉**：页面底 `#F2F2F7`、卡片纯白 `#FFFFFF`、分割线 `#E5E5EA`；主操作与选中态用系统蓝 `#007AFF`，语义色 绿 `#34C759` / 橙 `#FF9500` / 红 `#FF3B30`；卡片圆角 16px、控件 12px、轻柔投影；字体栈 `-apple-system, "SF Pro Text", "PingFang SC", "Microsoft YaHei"`，正文行高 1.6。
- **侧边栏**：蓝色书签 App 图标 + 品牌名、浅蓝胶囊选中态导航（带线性图标）、底部状态栏（知识库已就绪 · 文档/片段统计 · 数据仅保存在本机）。
- **对话页**：标题栏带“已就绪 · N 篇文档 · M 个片段”徽章，右上角「参考记忆」开关（关闭后本轮不读取也不自动写入长期记忆）与「新建对话」；空状态为精简引导 + 3 个胶囊快捷提问/指令芯片；底部输入框内嵌附件上传（`.md / .txt / .pdf`，≤ 5 MB）与系统蓝圆形发送键，输入框下方一行依据提示；回答卡片底部展示“知识库出处”页签与“已参考记忆”标签。
- **知识库页**：上传卡片（拖拽/点击，提示格式与 5 MB 上限）、文档卡片列表（文档/片段统计、单片段文档提示“内容较短，整篇为 1 个片段”、每条可展开「查看片段」、右侧克制的红色文字删除按钮）。
- **记忆页**：已记住列表（类型标签、内容、重要度、删除）；「添加记忆」为直接可见的表单卡片（内容 / 类型 / 重要度 / 保存记忆）；「清空全部记忆」在危险操作卡片中，需勾选确认后按钮才可用。
- **Trace 收藏在开发者模式**：不放进用户导航；在 URL 后加 `?dev=1`（或设置环境变量 `KNOWMATE_DEV=1`）后侧边栏才会出现「调试」页，展示统计卡、调用链树与原始 JSON。用户界面里不出现 trace id、命令行或“用户 ID”这类开发者字段。
- 页面深链：`?page=chat|kb|memory|debug`（调试页需同时加 `&dev=1`）。

## 设计取舍

- **LangChain v1 `create_agent`（基于 LangGraph）+ 自写护栏包装器**：用框架拿到成熟的工具循环/消息状态/回调，但把循环检测放在纯 Python 的 `ToolGuard`（可离线单测），硬上限靠 `recursion_limit` + 捕获 `GraphRecursionError`，不绑定中间件内部细节。
- **自研 tracer 而非直接 LangSmith**：零依赖、能讲清 `contextvars` + `parent_id` 的 span 树原理、可自定义 `guard.*` / `retrieval` span 做 `analyze_trace`；LangSmith 仍可零改动接入（设置 `LANGCHAIN_TRACING_V2=true` 与 `LANGCHAIN_API_KEY` 即由 LangChain 自动上报）。
- **SQLite + Chroma 双写记忆**：SQLite 是唯一事实来源（列表、编辑、删除、测试都简单），Chroma 仅作语义召回镜像；删除/清空两边同步，有单测保证跨用户不串。
- **结构化输出统一 `method="function_calling"`**：DeepSeek 对 `json_schema` 模式支持不稳定，function calling 最稳；统一重试 1 次 + 调用方兜底。
- **LLM-as-judge 与规则指标并用**：judge 给语义分（要点覆盖、grounding），规则给硬事实（引用合法性、hit@k、拒答）；提示词版本化（`JUDGE_PROMPT_V1`、`GROUNDING_PROMPT_V2`）。
- **离线优先测试**：LLM 全部注入/替换为假对象，74 个单测几秒跑完且零成本；真实 API 只在 `-m integration` 冒烟里调用。

## 目录结构

```
knowmate/
├─ app/
│  ├─ config.py / llm.py / runtime.py / cli.py
│  ├─ ingest/      loaders, splitter, vectorstore(Chroma KnowledgeBase), cli
│  ├─ agent/       schemas, prompts, guard, tools, agent(KnowMateAgent), basic_rag
│  ├─ memory/      db, short_term, long_term, vector_index, notes, extractor
│  ├─ observability/ tracer, callbacks, viewer
│  ├─ eval/        dataset.jsonl, evaluators, prompts, run_eval
│  └─ api/         main (FastAPI)
├─ ui/streamlit_app.py
├─ sample_docs/    18 篇示例笔记
├─ scripts/smoke_llm.py
├─ tests/          74 个离线单测 + 2 个 integration 冒烟
├─ docs/
│  ├─ bad_cases.md / interview.md / demo_script.md
│  ├─ eval_reports/ （三组报告 + .jsonl 逐题明细 + 记忆抽取抽样）
│  ├─ traces/       bad case 对应 trace 归档
│  ├─ screenshots/  界面截图
│  └─ superpowers/  设计文档与实现计划
├─ .streamlit/config.toml   主题配置（暖纸色 / 赭橙强调色）
├─ Dockerfile / requirements.txt / requirements.lock.txt / pytest.ini
└─ README.md
```

## 路线图

- 把 bad case 沉淀为**对抗评测子集**，并纳入 `run_eval` 自动回归。
- grounding evidence 带入相似度分数与检索元信息，修复对“检索过程类陈述”的误伤（见 bad case 案例 3）。
- 多模态输入（图片/PDF 截图理解）、Rerank 精排与 query 改写。
- LangSmith / Langfuse / OpenTelemetry 可选接入与自研 tracer 做对比。
- 多用户鉴权与并发化（Postgres + 服务化向量库 + 异步 trace 落盘）。

## 已知限制

- 相似度阈值（0.35）依赖 bge-m3 的分数分布，换 embedding 模型需要重新校准；无答案题依赖阈值过滤“弱相关片段”。
- LLM judge 存在波动，且已经发现过被免责声明绕过的真实案例（已通过 V2 提示词修复并留档）。
- grounding 校验会把“检索次数、相似度分数”这类检索过程陈述误判为无依据（案例 3），当前会触发不必要的证据降级。
- 单用户默认（`user_id` 预留、记忆按用户隔离，但无登录鉴权，Web 界面固定为用户 `default`）；SQLite 与本地 Chroma 面向单机原型。
- Dockerfile 未在本机实际构建验证；示例知识库为自造笔记，评测结论仅对该规模/风格的知识库成立。
