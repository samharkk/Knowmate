import json

import pytest

from app.observability.tracer import Tracer, list_traces, load_trace


def test_trace_writes_nested_spans(tmp_path):
    t = Tracer(tmp_path)
    with t.start_trace("turn", input={"message": "hi"}) as trace:
        with t.span("route", "route_query", input={"q": "x"}) as s:
            s.set_output({"intent": "kb_question"})
        with t.span("tool", "search_knowledge_base", input={"query": "y"}) as s:
            s.meta["hits"] = 2
    files = list(tmp_path.rglob("*.json"))
    assert len(files) == 1
    assert trace.trace_id in files[0].name
    spans = json.loads(files[0].read_text(encoding="utf-8"))
    assert len(spans) == 3
    root, route, tool = spans
    assert root["kind"] == "turn" and root["parent_id"] is None
    assert route["parent_id"] == root["span_id"]
    assert tool["parent_id"] == root["span_id"]
    assert route["output"] == {"intent": "kb_question"}
    assert tool["meta"]["hits"] == 2
    assert root["duration_ms"] >= 0


def test_span_error_marks_status_and_reraises(tmp_path):
    t = Tracer(tmp_path)
    with pytest.raises(ValueError):
        with t.start_trace("turn") as trace:
            with t.span("tool", "boom"):
                raise ValueError("bad")
    spans = load_trace(tmp_path, trace.trace_id)
    tool = [s for s in spans if s["name"] == "boom"][0]
    assert tool["status"] == "error"
    assert "bad" in tool["error"]


def test_span_outside_trace_is_noop(tmp_path):
    t = Tracer(tmp_path)
    with t.span("tool", "x") as s:
        s.set_output({"a": 1})
    assert list(tmp_path.rglob("*.json")) == []


def test_truncates_long_output(tmp_path):
    t = Tracer(tmp_path)
    with t.start_trace("turn") as trace:
        with t.span("llm", "long") as s:
            s.set_output({"text": "a" * 5000})
    spans = load_trace(tmp_path, trace.trace_id)
    text = [s for s in spans if s["name"] == "long"][0]["output"]["text"]
    assert len(text) < 2100
    assert text.endswith("…(truncated)")


def test_lone_surrogates_do_not_break_trace_writing(tmp_path):
    t = Tracer(tmp_path)
    with t.start_trace("turn") as trace:
        with t.span("tool", "weird") as s:
            s.set_output({"text": "正常文本\udcaa结尾"})
    spans = load_trace(tmp_path, trace.trace_id)
    assert "正常文本" in [s for s in spans if s["name"] == "weird"][0]["output"]["text"]


def test_list_and_load_trace(tmp_path):
    t = Tracer(tmp_path)
    with t.start_trace("turn") as trace:
        pass
    items = list_traces(tmp_path)
    assert [i["trace_id"] for i in items] == [trace.trace_id]
