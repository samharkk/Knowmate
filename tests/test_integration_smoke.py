import pytest

from app.config import get_settings
from app.runtime import build_runtime


@pytest.mark.integration
def test_free_chat_smoke():
    settings = get_settings()
    rt = build_runtime(settings)
    res = rt.agent.run_turn("smoke-user", "smoke-session", "你好，请用一句话介绍你自己")
    assert res.answer.strip()
    assert res.trace_id


@pytest.mark.integration
def test_kb_question_smoke():
    settings = get_settings()
    rt = build_runtime(settings)
    res = rt.agent.run_turn("smoke-user", "smoke-kb", "RAG 包含哪几个阶段？")
    assert res.intent in {"kb_question", "complex_question"}
    assert "search_knowledge_base" in res.tool_names
    assert res.retrieved_refs
    assert "rag-notes.md" in res.answer or "rag-notes.md" in "".join(res.valid_refs)
