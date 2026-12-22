# KnowMate 5 分钟演示脚本

> 前置：`.env` 已配置两个 API key；已执行 `python -m app.ingest.cli ingest sample_docs`。

## 1. 启动与知识库（约 40 秒）

```bash
.venv/Scripts/python.exe -m streamlit run ui/streamlit_app.py
```

- 打开浏览器，左侧选「知识库」页。
- 展示已入库的 18 篇示例笔记，说明每篇被切成若干带来源元数据的片段（`source#chunk_index`）。

## 2. 带引用的知识库问答（约 60 秒）

- 切到「聊天」页，输入：`RAG 包含哪几个阶段？`
- 预期：回答列出加载、切分、向量化、检索、生成五个阶段，并带 `[来源: rag-notes.md#…]`。
- 展开「引用 / Trace / 守卫」：展示引用列表、意图 `kb_question`、工具 `search_knowledge_base`、trace id。

## 3. 长期记忆与个性化（约 60 秒）

- 聊天页输入：`记住我看数据喜欢用表格对比`
- 预期：Agent 调用 `remember` 工具；切到「记忆」页可看到 `[preference]` 记忆。
- 再输入：`看数据对比时我喜欢什么形式？`
- 预期：回答引用该偏好（表格），不需要检索知识库。
- 在「记忆」页演示单条删除 / 清空，说明用户对记忆有完全控制权。

## 4. Trace 与调用链（约 60 秒）

- 切到「Trace」页，查看聚合统计（平均延迟、工具调用分布、token、循环事件）。
- 选择刚才问答的 trace，展示树形调用链：
  `turn → route → agent → llm / tool / retrieval → guard:grounding_check → memory_extract`
- 终端补充：

```bash
.venv/Scripts/python.exe -m app.observability.viewer --stats
```

## 5. 评测报告（约 60 秒）

- 打开 `docs/eval_reports/`，展示 `baseline` / `full` / `no_grounding` 三份报告。
- 对照汇总表讲结论：接入 Agent + 守卫后工具调用、引用正确率、幻觉率的变化；`no_grounding` 与 `full` 的差异说明 grounding 守卫的价值。
- 说明复现命令：`.venv/Scripts/python.exe -m app.eval.run_eval --config full`。

## 6. （可选）守卫对比演示（约 40 秒）

```bash
# 关闭 grounding 对比
GROUNDING_ENABLED=false .venv/Scripts/python.exe -m app.cli
# 输入：Kubernetes 的 Pod 生命周期有哪些阶段？
```

再以默认配置重跑同一问题，对比无守卫时的幻觉回答 vs 守卫的 `guard.grounding_failed` / `guard.fallback_refusal` 兜底输出。
