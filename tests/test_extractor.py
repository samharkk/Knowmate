from app.agent.schemas import MemoryExtraction, MemoryFact, SessionSummary
from app.memory.extractor import extract_memories, summarize_messages


class FakeStructuredLLM:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return self.result


class FakeChatModel:
    def __init__(self, result):
        self.llm = FakeStructuredLLM(result)
        self.schemas = []

    def with_structured_output(self, schema, **kwargs):
        self.schemas.append((schema, kwargs))
        return self.llm


def test_extract_memories_uses_structured_output():
    expected = MemoryExtraction(facts=[MemoryFact(content="用户偏好表格", category="preference", importance=4)])
    model = FakeChatModel(expected)
    result = extract_memories(model, "我习惯看表格", "好的记住了", ["已有记忆A"])
    assert result == expected
    assert model.schemas[0][0] is MemoryExtraction
    assert model.schemas[0][1].get("method") == "function_calling"
    prompt_text = str(model.llm.calls[0][0].content)
    assert "已有记忆A" in prompt_text and "我习惯看表格" in prompt_text
    assert "禁止从以下线索推断" in prompt_text  # V2：明确反例，防止从提问主题臆测用户兴趣


def test_summarize_messages_uses_structured_output():
    expected = SessionSummary(summary="摘要", open_topics=["话题"])
    model = FakeChatModel(expected)
    result = summarize_messages(model, "旧摘要", [{"role": "user", "content": "问题"}, {"role": "assistant", "content": "回答"}])
    assert result == expected
    assert model.schemas[0][0] is SessionSummary
    prompt_text = str(model.llm.calls[0][0].content)
    assert "旧摘要" in prompt_text and "用户：问题" in prompt_text
