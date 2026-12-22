# LangChain v1 笔记

## Agent 入口

LangChain v1 中创建 Agent 的入口函数是 `create_agent`，它基于 LangGraph 构建。常见用法：

```python
from langchain.agents import create_agent

agent = create_agent(model=llm, tools=tools, system_prompt="...")
result = agent.invoke({"messages": [{"role": "user", "content": "你好"}]})
```

## 消息类型

- `SystemMessage`：系统提示词。
- `HumanMessage`：用户输入。
- `AIMessage`：模型输出，可能带 `tool_calls`。
- `ToolMessage`：工具执行结果，需要用 `tool_call_id` 对应到具体的工具调用。

## 工具调用

- `model.bind_tools(tools)` 把工具绑定到模型。
- 模型返回的 `tool_calls` 字段包含 name、args、id。
- 用 `@tool` 装饰器或 `StructuredTool.from_function` 定义工具。

## 结构化输出

`with_structured_output(Schema)` 让模型按 Pydantic 模型输出结构化结果，适合做意图路由、记忆抽取、打分等。
