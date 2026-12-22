# 面试讲稿与高频追问

> 数字来自 `docs/eval_reports/` 下的真实报告（2026-12-23 运行）。评测集：30 题（单跳 10 / 复杂 5 / 无答案 5 / 工具与记忆 5 / 边界 5）；知识库：18 篇示例笔记、22 个片段。

## 2 分钟项目介绍（口述稿）

> 这是一个面向个人知识库的 Agent 项目叫 KnowMate，核心场景是：把个人笔记丢进知识库，助手能带引用地回答，并且能长期记住你的偏好。
>
> 技术上用 Python + LangChain v1 的 `create_agent` 做工具调用循环，DeepSeek 作主模型，硅基流动的 bge-m3 做 embedding，Chroma 做向量库，SQLite 存会话、长期记忆和笔记。
>
> 工作流是显式的五步：先按当前问题召回用户长期记忆 → 用结构化输出做意图路由（复杂问题会拆子问题）→ 带着守卫跑 Agent 工具循环 → 用 LLM-as-judge 做 grounding 校验查幻觉 → 抽取本轮新记忆并写入 trace。
>
> 我给自己定了三个必须做的东西：第一是**评测**——30 条评测集、五类题型、hit@k / MRR / 要点覆盖率 / 引用正确率 / 幻觉率 / 正确拒答率 / 循环触发率这些指标，跑了裸 RAG、完整 Agent、关闭 grounding 三组对比。裸 RAG 的 hit@k 是 0.95、要点覆盖 0.86；完整 Agent 把 hit@k、MRR、要点覆盖和引用正确率都拉到了 1.0，工具选择准确率 0.93，无答案题 100% 正确拒答，平均工具调用 1.73 次。第二是**可观测性**——自己写了一个基于 span 的轻量 tracer，每轮对话落一个 JSON，能看调用链树、每步耗时、token、聚合统计。第三是**异常守卫**——重复参数 3 次或 A-B-A-B 交替就拦，最大工具调用 8 次、最大步数 10 步兜底，grounding 失败先重生成一次、还不行就退化成只列证据片段。
>
> 比较有意思的发现是：在 30 题良性评测集上，关掉 grounding 和开着它幻觉率都是 0，说明守卫在这个数据集上是零触发的安全网。所以我专门做了对抗测试，抓到一个真实 bad case——模型用一句“以下内容来自通用知识、不是知识库内容”的免责声明绕过了第一版 grounding judge 的核查；我把规则改成“免责声明不能豁免核查”，同一个问题就正确触发了 grounding_failed 和 fallback_refusal。整个过程和 trace 都记在 bad_cases.md 里。
>
> 工程上有 74 个离线单测（LLM 全部 mock，不花钱）加 2 个真实 API 集成冒烟测试，还有 FastAPI 接口、Streamlit 界面和 Dockerfile。

## 高频追问与回答要点

1. **为什么用 LangChain `create_agent`，不自己写 while 循环或用旧版 AgentExecutor？**
   `create_agent` 是 LangChain v1 的推荐入口，基于 LangGraph，自带工具循环、消息状态、回调体系，省掉大量样板代码。我们把护栏放在**工具包装器** `ToolGuard` 里（纯 Python 类，可单测），再用 `recursion_limit` 做硬上限捕获 `GraphRecursionError`，不依赖框架中间件的内部细节，升级也不容易碎。AgentExecutor 在 v1 已不是推荐路径。

2. **工具调用死循环怎么检测？**
   参数归一化（去首尾空白、合并空格、小写、键排序）后算 `工具名:JSON` 签名。单轮内同签名出现 ≥3 次 → `guard.loop_repeat`；最近 4 步是 A-B-A-B 且 A≠B → `guard.loop_alternate`。命中后**不执行工具**，只给模型回一条提示文本让它自我纠正。另有硬上限：工具调用总数 ≥8 → `guard.max_tool_calls` 返回 BLOCK 文案；步数到 `recursion_limit=10` → 捕获 `GraphRecursionError` → `guard.max_steps` → 用已收集的工具结果调一次模型收尾。
   对照证据：同一交替调用测试，无守卫时 6 次检索全部执行（trace `762357b6045c49b6`）；默认守卫下只执行 3 次就被 loop_alternate / loop_repeat 拦住，再到 max_steps 兜底（trace `e40b4938055f46b9`）。

3. **幻觉怎么检测和降级？**
   两层：① 规则校验——答案必须带 `[来源: 文件名#片段号]`，引用的 ref 必须是本轮真实检索到的，且 KB 类问题如果本轮没检索到任何片段直接模板拒答，不让模型自由发挥；② grounding 校验——用 LLM 对照检索证据逐条核查断言，`unsupported_claims` 非空就带证据重生成 1 次，仍不支持就降级为 `build_evidence_fallback`（只列证据片段 + 建议查看原文）。
   真实 bug：V1 judge 被“以下内容来自通用知识”的免责声明绕过；V2 明确“免责声明不能豁免核查，证据外内容一律不支持”，同输入从误判 supported=true 变为正确触发 `grounding_failed` + `fallback_refusal`（案例 1，trace `606e46e9eb0749aa` → `ff1f7bc6315245a6`）。

4. **评测指标怎么设计的？**
   - 检索：hit@k、MRR（仅对有 required_sources 的题算）。
   - 回答：要点覆盖率（LLM judge，固定细则 + 2 个 few-shot 锚点）、引用正确率（规则）、忠实度（grounding 结果）。
   - 行为：工具选择准确率（集合精确匹配）、平均工具调用次数、循环触发率、工具错误率。
   - 安全：unanswerable 题的正确拒答率；幻觉率（规则定义：grounding_failed / 非法引用 / 无答案未正确拒答，任一成立）。
   - 效率：平均延迟（取 trace 根 span 的 duration_ms）、token（来自 LLM 回调的 usage_metadata）。
   评测集分 5 类共 30 题，JSONL 一行一题，含问题、参考要点、期望工具、必需来源、多轮 setup 预置记忆。

5. **baseline / full / no_grounding 三组对比说明了什么？**
   baseline（裸 RAG）：hit@k 0.95、MRR 0.95、要点覆盖 0.86、正确拒答 1.00、幻觉 0，但没有工具、没有记忆（工具准确率记 0，因为期望工具非空而实际没调），平均延迟 1.0s。
   full：hit@k 1.00、MRR 1.00、要点覆盖 1.00、引用正确率 1.00、工具选择 0.93、正确拒答 1.00、幻觉 0、平均工具调用 1.73 次、平均延迟 4.2s。工具准确率 0.93 是因为 q027/q029 多调了一次 `search_notes` 再调知识库，属于合理行为，如实记录没改期望。
   no_grounding 与 full 在 30 题上指标一致——诚实结论是：**良性题上 grounding 守卫零触发**，它是安全网；守卫价值由对抗用例（案例 1/2）证明。另外 LLM 有运行间波动：另一次 full 运行里 V2 grounding 校验曾拦下 1/30 题首次无依据断言（重生成后通过，规则口径幻觉率记 0.03）。口径上也要注意：规则版幻觉率包含 `grounding_failed` 标记，关掉 grounding 的组不可能触发该标记，所以该指标对消融组天然偏低，不能单看它下结论。`baseline → full` 说明 Agent 化带来的收益：多跳题、记忆题、记忆写入与工具选择是裸 RAG 做不到的。

6. **记忆系统怎么设计？为什么 SQLite + Chroma 双写？**
   短期记忆：SQLite 存消息，保留最近 6 轮原文，超出部分用 LLM 压缩成滚动摘要（结构化输出 `SessionSummary`），已摘要消息打 `summarized=1` 标记避免重复摘要。
   长期记忆：四类（preference / interest / goal / fact）+ importance 1~5；来源有两个——每轮结束自动抽取（结构化输出 `MemoryExtraction`，importance<2 丢弃）和 Agent 主动调 `remember` 工具。SQLite 是唯一事实来源（可编辑、可删除、便于测试），Chroma 只是语义召回的镜像，每轮按问题召回 top-3 注入 system prompt，并更新 `last_used_at`。删除/清空时两边同步删。
   双写的取舍：单用向量库不好做列表、删除控制与事务；单用 SQLite 做不了语义召回。双写要在删除路径保证一致性（`delete`/`clear` 都同步索引，有单测覆盖）。

7. **怎么防止记忆记垃圾、记重复？**
   三重：抽取提示词限定只抽四类稳定信息并给反例（一次性问题、助手自己的话、常识、已有记忆都不要）；importance<2 直接丢弃；store 时与已有记忆内容去重。另外 full 评测后做了人工抽样检查自动抽取的记忆精确率：V1 只有 21%（33 条里 7 条有效，噪音主要是“用户问过某主题就推断关注该主题”、从笔记文件名反推习惯、甚至从无答案测试题臆造“用户在一家公司工作”）；升级到 `MEMORY_EXTRACT_PROMPT_V2`（只抽用户明确自述、禁止从提问/文档/文件名推断、一次性待办不抽、语义去重）后 2/2 均为有效，但更保守、召回下降（见 `docs/eval_reports/memory_extraction_precision.md`）。记忆面板支持单条删除和清空，用户可完全控制。

8. **tracer 怎么实现的？为什么不直接用 LangSmith？**
   用 `contextvars` 维护当前 trace 状态（trace_id、span 列表、当前 parent_id），`start_trace` / `span` 两个上下文管理器自动记录嵌套 span 与耗时，`record_span` 用于回调这种跨函数的场景；`TracerCallbackHandler` 挂在 Agent 的 callbacks 上，把 Agent 循环内部的每次 LLM 调用记成 `llm` span（含耗时、token）；每轮结束落成 `data/traces/日期/{trace_id}.json`。输入输出截断 2000 字符，并清洗孤立代理字符防写文件失败。
   自研理由：零外部依赖、完全理解原理、能按需加 `guard.*` 与 `retrieval` span 并做 `analyze_trace`（如“需要检索但没调检索工具”）。LangSmith 不写代码也能开关——设置 `LANGCHAIN_TRACING_V2=true` 与 `LANGCHAIN_API_KEY` 即可自动上报。

9. **结构化输出怎么保证稳定？**
   所有 `with_structured_output` 统一显式 `method="function_calling"`（DeepSeek 对 json_schema 支持不稳）；`_invoke_structured` 失败重试 1 次，仍失败由调用方兜底（路由兜底成 `kb_question` + `needs_kb=true`；grounding 异常时不阻塞主流程；记忆抽取失败返回空抽取）。评测中 judge 调用失败记 0 分并写入 reason。

10. **LLM-as-judge 怎么保证稳定、可信？**
    固定评分细则 + 2 个 few-shot 锚点 + 版本化提示词（`JUDGE_PROMPT_V1`）；重要结论同时看规则指标（引用正确率、hit@k、幻觉规则）；judge 的局限也如实承认：案例 1 里 grounding judge 的 V1 就被免责声明绕过，说明 judge 提示词必须把边界情况写死并配对抗用例回归。

11. **如果 hit@k 低，怎么排查？**
    按链路排查：文档是否加载/切分正常（chunk 是否过大过小、中文标点切分）→ embedding 模型与查询是否同语言同领域 → 相似度阈值是否过高（用 `data/smoke_chroma` 或脚本打印分数分布校准）→ query 是否口语化需要改写 → top-k 是否太小 → 是否需要手写关键词检索/rerank 混合。评测集里有 required_sources 可以直接定位失败题。

12. **如果用户变多、并发上来，架构怎么改？**
    SQLite → Postgres；Chroma 本地文件 → 服务化向量库（Milvus/Qdrant）或带副本的部署；trace 落盘改为异步队列 + 对象存储/OpenTelemetry；FastAPI 路由里的同步 LLM 调用改成 async 或线程池，避免阻塞事件循环；多用户鉴权（目前 user_id 字段已预留，无鉴权）；记忆隔离已按 user_id 过滤（有单测覆盖跨用户不串）。

13. **这个项目最大的不足和下一步？**
    评测集偏良性，缺少对抗子集（下一步把案例 1/2 沉淀成对抗评测集）；grounding 对“检索过程类陈述”（检索次数、相似度分数）会误伤（案例 3，需要把分数等元信息带进 evidence）；多模态未做（只进路线图）；rerank 与 query 改写未做；judge 本身有波动；单用户默认无鉴权。

14. **遇到过最难的 bug / 踩过的坑？**
    - Windows 下管道输入中文被 locale 解码出孤立代理字符 `\udcaa`，一路导致 OpenAI SDK 序列化 `UnicodeEncodeError` 和 trace 写文件失败——修法是 CLI 把 stdio 统一 reconfigure 成 UTF-8，tracer 写入前 `encode('utf-8','replace')` 清洗，并补了单测。
    - `LongTermMemory` 里定义了 `list()` 方法，导致类体内后面的 `list[MemoryRecord]` 注解解析成方法对象报 `TypeError`——用 `from __future__ import annotations` 解决。
    - 做循环守卫对照实验时只放宽了 repeat 阈值和 max_calls，忘了 `ALTERNATE_WINDOW`，结果 `loop_alternate` 还在触发（trace `fd3852ab10624b50`），说明做消融必须把所有相关参数一起调。
    - `analyze_trace` 一开始把正常的 `grounding_check` span 也标成“触发守卫”，改成只对 `guard.*` 事件报警。
