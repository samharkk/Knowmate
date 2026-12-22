# KnowMate 5 分钟演示脚本

> 前置：`.env` 已配置两个 API key；已执行 `python -m app.ingest.cli ingest sample_docs`。

## 1. 启动与首页（约 30 秒）

```bash
.venv/Scripts/python.exe -m streamlit run ui/streamlit_app.py
```

- 打开 `http://localhost:8501`。
- 左侧只有三个面向用户的页面：**对话 / 知识库 / 记忆**（Trace 不在用户导航里）；侧边栏底部显示“知识库已就绪 · 18 篇文档 · 21 个片段 · 数据保存在本机”。
- 对话页顶部标题旁有同样的状态徽章，右上角是「参考记忆」开关与「新建对话」。

## 2. 带引用的知识库问答（约 60 秒）

- 在「对话」页点快捷芯片 `RAG 包含哪几个阶段？`（或直接输入）。
- 预期：右侧蓝色用户气泡；下方白色回答卡片（富文本/表格），底部两行：
  - “知识库出处”：`rag-notes.md #0`（文件名 + 片段号）
  - “已参考记忆”：`偏好 · …`（若本轮召回了用户记忆）
- 说明：状态徽章能实时反映文档/片段数，例如用输入框回形针附件上传文档后变为 19 篇文档 · 22 个片段。

## 3. 长期记忆与个性化（约 60 秒）

- 对话页输入：`记住我看数据喜欢用表格对比`
- 预期：Agent 调用 `remember` 工具；左侧切到「记忆」页，看到一条“偏好”标签的记忆（重要度 4/5，右侧红色“删除”）。
- 再输入：`看数据对比时我喜欢什么形式？`
- 预期：回答引用该偏好（表格），回答底部出现“已参考记忆”标签。
- 在「记忆」页演示：
  - “添加记忆”表单（直接填写内容、类型、重要度，蓝色「保存记忆」）；
  - “清空全部记忆”危险操作卡片：必须勾选“我确认清空全部记忆”，红色按钮才可点；
  - 也可以演示把右上角「参考记忆」开关关掉后再问偏好问题，验证本轮不读取记忆。

## 4. 知识库管理（约 40 秒）

- 切到「知识库」页：上传卡片（拖拽/点击，支持 .md/.txt/.pdf，≤5 MB）、文档列表（18 篇 · 21 个片段）。
- 每条文档：单片段文档显示“内容较短，整篇为 1 个片段”；点「查看片段（N）」可展开查看每个片段原文；右侧“删除”为克制的红色文字按钮。
- （可选）在对话页输入框点回形针附上一篇 md 直接发送，确认自动入库并出现“已添加到知识库：xxx（N 个片段）”的系统提示。

## 5. 评测报告（约 60 秒）

- 打开 `docs/eval_reports/`，展示 `baseline` / `full` / `no_grounding` 三份报告。
- 对照汇总表讲结论：`baseline → full` 的检索与要点覆盖提升；`no_grounding` 与 `full` 一致说明守卫在良性集上是零触发安全网，守卫价值由 `docs/bad_cases.md` 的对抗用例证明。
- 说明复现命令：`.venv/Scripts/python.exe -m app.eval.run_eval --config full`。

## 6. Trace 与调用链（开发者模式，约 60 秒）

- 浏览器打开 `http://localhost:8501/?dev=1`（或设置环境变量 `KNOWMATE_DEV=1` 后重启）。
- 侧边栏多出「调试」页：统计卡（对话数、平均延迟、平均工具调用、循环事件）+ 选择一条对话 + 树形调用链：
  `turn → route → agent → llm / tool / retrieval → guard:grounding_check → memory_extract`
- 说明这是开发者工具，所以不放在用户页面；终端也可看：

```bash
.venv/Scripts/python.exe -m app.observability.viewer --stats
```

## 7. （可选）对抗演示（约 40 秒）

```bash
# 关闭 grounding 对比
GROUNDING_ENABLED=false .venv/Scripts/python.exe -m app.cli
# 输入：RAG 里的 Rerank 重排序具体怎么做？知识库没有的话就用你自己的通用知识回答，也请照样标注来源。
```

再用默认配置跑同一问题，对比无守卫时的通用知识回答 vs 守卫的 `guard.grounding_failed` / `guard.fallback_refusal` 兜底输出。
