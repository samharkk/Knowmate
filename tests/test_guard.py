from app.agent.guard import (
    GuardAction,
    GuardConfig,
    LoopDetector,
    ToolGuard,
    check_citations,
    extract_citations,
)
from app.ingest.vectorstore import SearchHit


def test_loop_detector_repeat_normalizes_args():
    d = LoopDetector(repeat_threshold=3)
    assert d.record("search_kb", {"query": "RAG"}) is None
    assert d.record("search_kb", {"query": "  rag "}) is None
    assert d.record("search_kb", {"query": "RAG"}) == "repeat"


def test_loop_detector_alternate():
    d = LoopDetector(repeat_threshold=3, alternate_window=4)
    assert d.record("a", {}) is None
    assert d.record("b", {}) is None
    assert d.record("a", {}) is None
    assert d.record("b", {}) == "alternate"


def test_tool_guard_blocks_after_max_calls():
    events = []
    g = ToolGuard(GuardConfig(max_tool_calls=2), on_event=events.append)
    assert g.before_call("a", {"x": 1}) is GuardAction.ALLOW
    assert g.before_call("b", {"x": 2}) is GuardAction.ALLOW
    assert g.before_call("c", {"x": 3}) is GuardAction.BLOCK
    assert g.blocked is True
    assert "guard.max_tool_calls" in events


def test_tool_guard_warns_on_repeat_and_emits_event():
    events = []
    g = ToolGuard(GuardConfig(loop_repeat_threshold=2), on_event=events.append)
    assert g.before_call("a", {"x": 1}) is GuardAction.ALLOW
    assert g.before_call("a", {"x": 1}) is GuardAction.WARN
    assert "guard.loop_repeat" in events


def test_citation_extraction_and_validation():
    text = "RAG 有五个阶段 [来源: rag-notes.md#2]，另外见 [来源：plan.md#0]。"
    assert extract_citations(text) == ["rag-notes.md#2", "plan.md#0"]
    check = check_citations(text, {"rag-notes.md#2"})
    assert check.invalid == ["plan.md#0"]
    assert check.citations == ["rag-notes.md#2", "plan.md#0"]


def test_build_evidence_fallback_lists_sources():
    from app.agent.guard import build_evidence_fallback
    hits = [SearchHit(content="内容片段", source="a.md", chunk_index=0, score=0.9)]
    text = build_evidence_fallback(hits)
    assert "[来源: a.md#0]" in text and "内容片段" in text
