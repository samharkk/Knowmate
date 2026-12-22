from __future__ import annotations

import time

from langchain_core.callbacks import BaseCallbackHandler

from app.observability.tracer import Tracer


class TracerCallbackHandler(BaseCallbackHandler):
    """把 Agent 内部的 LLM 调用记录为 trace span（kind=llm），含耗时与 token。"""

    def __init__(self, tracer: Tracer):
        self.tracer = tracer
        self._active: dict[str, dict] = {}

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        last = ""
        if messages and messages[0]:
            last = str(getattr(messages[0][-1], "content", ""))[:500]
        self._active[str(run_id)] = {"t0": time.perf_counter(), "last": last}

    def on_llm_end(self, response, *, run_id, **kwargs):
        item = self._active.pop(str(run_id), None)
        if item is None:
            return
        text, usage = "", None
        try:
            gen = response.generations[0][0]
            msg = getattr(gen, "message", None)
            text = str(getattr(msg, "content", "") or getattr(gen, "text", ""))
            usage = getattr(msg, "usage_metadata", None)
        except (AttributeError, IndexError):
            pass
        meta = {"tokens": dict(usage)} if usage else {}
        self.tracer.record_span(
            "llm", "chat_model",
            input={"last_message": item["last"]},
            output={"content": text[:1000]},
            meta=meta,
            duration_ms=(time.perf_counter() - item["t0"]) * 1000,
        )

    def on_llm_error(self, error, *, run_id, **kwargs):
        item = self._active.pop(str(run_id), None)
        if item is None:
            return
        self.tracer.record_span(
            "llm", "chat_model",
            input={"last_message": item["last"]},
            status="error", error=str(error),
            duration_ms=(time.perf_counter() - item["t0"]) * 1000,
        )
