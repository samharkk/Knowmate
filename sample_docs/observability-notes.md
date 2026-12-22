# LLM 应用可观测性笔记

## Trace 与 Span

Trace 是一次请求的完整链路；Span 是链路中的一步操作（一次 LLM 调用、一次工具调用、一次检索等）。

Span 常用字段：trace_id、span_id、parent_id、耗时、状态、输入输出。通过 parent_id 可以把 Span 组织成树。

## 工具调用链分析

分析调用链可以发现这些问题：

- 需要检索却没调用检索工具。
- 同一工具被重复调用（循环）。
- 工具出错但没有被处理。
- 调用了检索但答案没有引用来源。

## 关键指标

平均延迟与 P95 延迟、token 消耗、工具调用分布、失败率、循环触发次数。

## 落地顺序

自研 tracer 可以先把 span 落成 JSONL 文件，简单可控；之后再逐步接入 LangSmith、Langfuse 或 OpenTelemetry 等平台。
