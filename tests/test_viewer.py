import json

from app.observability.viewer import aggregate_stats, analyze_trace, render_tree


def _span(kind, name, span_id, parent_id=None, output=None, status="ok", duration_ms=10.0, meta=None):
    return {
        "trace_id": "t1", "span_id": span_id, "parent_id": parent_id, "kind": kind, "name": name,
        "start": "", "duration_ms": duration_ms, "status": status, "error": None,
        "input": {}, "output": output or {}, "meta": meta or {},
    }


def test_render_tree_shows_hierarchy():
    spans = [
        _span("turn", "turn", "root", duration_ms=2300),
        _span("route", "route_query", "r1", "root", output={"intent": "kb_question"}),
        _span("tool", "search_knowledge_base", "t1", "root", output={"hits": 4}),
    ]
    text = render_tree(spans)
    lines = text.splitlines()
    assert lines[0].startswith("turn:turn")
    assert "route:route_query" in lines[1] and lines[1].startswith("  ├─ ")
    assert "tool:search_knowledge_base" in lines[2]
    assert "hits=4" in lines[2]


def test_analyze_trace_flags_missing_retrieval_and_missing_citation():
    spans = [
        _span("route", "route_query", "r1", "root", output={"needs_kb": True}),
        _span("tool", "list_knowledge_base", "t1", "root"),
    ]
    flags = analyze_trace(spans, answer="随便答")
    assert any("未调用 search_knowledge_base" in f for f in flags)

    spans2 = [
        _span("tool", "search_knowledge_base", "t1", "root"),
    ]
    flags2 = analyze_trace(spans2, answer="没有引用")
    assert any("未带来源引用" in f for f in flags2)
    assert analyze_trace(spans2, answer="有引用 [来源: a.md#0]") == []


def test_analyze_trace_ignores_normal_grounding_check_but_flags_guard_events():
    spans = [
        _span("guard", "grounding_check", "g1", "root", output={"supported": True}),
        _span("tool", "search_knowledge_base", "t1", "root"),
    ]
    assert analyze_trace(spans, answer="答案 [来源: a.md#0]") == []
    spans.append(_span("guard", "guard.loop_repeat", "g2", "root"))
    flags = analyze_trace(spans, answer="答案 [来源: a.md#0]")
    assert flags == ["触发守卫: guard.loop_repeat"]


def test_aggregate_stats(tmp_path):
    d = tmp_path / "2026-12-23"
    d.mkdir()
    trace1 = [
        _span("turn", "turn", "root", duration_ms=1000),
        _span("tool", "search_knowledge_base", "t1", "root"),
        _span("llm", "chat_model", "l1", "root", meta={"tokens": {"total_tokens": 100}}),
        _span("guard", "guard.loop_repeat", "g1", "root"),
    ]
    trace2 = [
        _span("turn", "turn", "root", duration_ms=3000),
        _span("tool", "save_note", "t1", "root", status="error"),
    ]
    (d / "a.json").write_text(json.dumps(trace1), encoding="utf-8")
    (d / "b.json").write_text(json.dumps(trace2), encoding="utf-8")
    stats = aggregate_stats(tmp_path)
    assert stats["traces"] == 2
    assert stats["avg_duration_ms"] == 2000.0
    assert stats["avg_tool_calls"] == 1.0
    assert stats["tool_counts"] == {"search_knowledge_base": 1, "save_note": 1}
    assert stats["error_spans"] == 1
    assert stats["loop_events"] == 1
    assert stats["total_tokens"] == 100
