from app.agent.prompts import (
    AGENT_SYSTEM_PROMPT_V1,
    BASIC_RAG_PROMPT_V1,
    CHITCHAT_SYSTEM_PROMPT_V1,
    GROUNDING_PROMPT_V1,
    GROUNDING_PROMPT_V2,
    MEMORY_EXTRACT_PROMPT_V1,
    REFUSAL_TEMPLATE,
    ROUTER_PROMPT_V1,
    SUMMARIZE_PROMPT_V1,
    build_memory_block,
)


def test_router_prompt_has_few_shot_examples_for_every_intent():
    for intent in ["kb_question", "complex_question", "note_save", "note_search", "memory", "chitchat"]:
        assert f'"intent": "{intent}"' in ROUTER_PROMPT_V1


def test_templates_format():
    g = GROUNDING_PROMPT_V1.format(question="Q", evidence="E", answer="A")
    assert "Q" in g and "E" in g and "A" in g
    g2 = GROUNDING_PROMPT_V2.format(question="Q", evidence="E", answer="A")
    assert "免责声明" in g2 and "Q" in g2 and "E" in g2 and "A" in g2
    b = BASIC_RAG_PROMPT_V1.format(context="上下文")
    assert "上下文" in b
    m = MEMORY_EXTRACT_PROMPT_V1.format(existing="- x", user_message="u", assistant_message="a")
    assert "- x" in m
    s = SUMMARIZE_PROMPT_V1.format(previous_summary="旧", messages="新")
    assert "旧" in s and "新" in s


def test_memory_block_and_constants():
    from app.memory.long_term import MemoryRecord
    mems = [MemoryRecord(id="1", user_id="u", category="preference", content="喜欢表格", importance=4, created_at="t")]
    block = build_memory_block(mems)
    assert "长期记忆" in block and "喜欢表格" in block and "preference" in block
    assert build_memory_block([]) == ""
    assert "知识库中没有找到" in REFUSAL_TEMPLATE
    assert "[来源:" in AGENT_SYSTEM_PROMPT_V1
    assert CHITCHAT_SYSTEM_PROMPT_V1
