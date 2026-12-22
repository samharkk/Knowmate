from langchain_core.messages import HumanMessage

from app.observability.callbacks import TracerCallbackHandler
from app.observability.tracer import Tracer


class FakeMsg:
    content = "回答内容 [来源: a.md#0]"
    usage_metadata = {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30}


class FakeGen:
    message = FakeMsg()
    text = "回答内容"


class FakeResp:
    generations = [[FakeGen()]]
    llm_output = {}


def test_callback_records_llm_span(tmp_path):
    tracer = Tracer(tmp_path)
    handler = TracerCallbackHandler(tracer)
    with tracer.start_trace("turn") as trace:
        handler.on_chat_model_start({}, [[HumanMessage(content="问题")]], run_id="r1")
        handler.on_llm_end(FakeResp(), run_id="r1")
    spans = trace.spans
    llm = [s for s in spans if s["kind"] == "llm"]
    assert len(llm) == 1
    assert llm[0]["status"] == "ok"
    assert llm[0]["meta"]["tokens"]["total_tokens"] == 30
    assert "回答内容" in llm[0]["output"]["content"]
    assert llm[0]["duration_ms"] >= 0


def test_callback_error_marks_span(tmp_path):
    tracer = Tracer(tmp_path)
    handler = TracerCallbackHandler(tracer)
    with tracer.start_trace("turn") as trace:
        handler.on_chat_model_start({}, [[HumanMessage(content="问题")]], run_id="r2")
        handler.on_llm_error(RuntimeError("boom"), run_id="r2")
    llm = [s for s in trace.spans if s["kind"] == "llm"][0]
    assert llm["status"] == "error"
    assert "boom" in llm["error"]


def test_callback_without_trace_is_noop(tmp_path):
    handler = TracerCallbackHandler(Tracer(tmp_path))
    handler.on_chat_model_start({}, [[HumanMessage(content="x")]], run_id="r3")
    handler.on_llm_end(FakeResp(), run_id="r3")
