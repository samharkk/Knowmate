import uuid

import pytest

from app.config import get_settings
from app.runtime import build_runtime


@pytest.mark.integration
def test_free_chat_smoke():
    settings = get_settings()
    rt = build_runtime(settings)
    session_id = f"smoke-chat-{uuid.uuid4().hex[:8]}"
    res = rt.agent.run_turn("smoke-user", session_id, "你好，请用一句话介绍你自己")
    assert res.answer.strip()
    assert res.trace_id


@pytest.mark.integration
def test_kb_question_smoke():
    settings = get_settings()
    rt = build_runtime(settings)
    # 每次用唯一 session_id：复用旧会话时历史里已有答案，模型可能直接照抄历史而不调检索工具
    session_id = f"smoke-kb-{uuid.uuid4().hex[:8]}"
    res = rt.agent.run_turn("smoke-user", session_id, "RAG 包含哪几个阶段？")
    assert res.intent in {"kb_question", "complex_question"}
    assert "search_knowledge_base" in res.tool_names
    assert res.retrieved_refs
    assert "rag-notes.md" in res.answer or "rag-notes.md" in "".join(res.valid_refs)
