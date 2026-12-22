from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

_TRUNCATE_LIMIT = 2000
_current: ContextVar[dict | None] = ContextVar("knowmate_trace", default=None)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _clean(text: str) -> str:
    """去掉孤立的代理字符（例如 Windows 管道输入解码异常产生的字符），避免写文件失败。"""
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _truncate(value: Any, limit: int = _TRUNCATE_LIMIT) -> Any:
    if isinstance(value, dict):
        return {str(k): _truncate(v, limit) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_truncate(v, limit) for v in value]
    if isinstance(value, str):
        value = _clean(value)
        if len(value) > limit:
            return value[:limit] + "…(truncated)"
    return value


class SpanHandle:
    def __init__(self, record: dict):
        self.record = record

    def set_output(self, output: dict | str | None) -> None:
        if isinstance(output, str):
            output = {"text": output}
        self.record["output"] = _truncate(output or {})

    def set_error(self, message: str) -> None:
        self.record["status"] = "error"
        self.record["error"] = message

    @property
    def meta(self) -> dict:
        return self.record["meta"]


class TraceHandle:
    def __init__(self, trace_id: str, spans: list[dict]):
        self.trace_id = trace_id
        self.spans = spans


class _NullHandle:
    def set_output(self, output: Any = None) -> None:
        pass

    def set_error(self, message: str) -> None:
        pass

    @property
    def meta(self) -> dict:
        return {}


class Tracer:
    def __init__(self, traces_dir: Path):
        self.traces_dir = Path(traces_dir)

    @contextmanager
    def start_trace(self, name: str = "turn", input: dict | None = None) -> Iterator[TraceHandle]:
        trace_id = uuid.uuid4().hex[:16]
        root = {
            "trace_id": trace_id,
            "span_id": uuid.uuid4().hex[:8],
            "parent_id": None,
            "kind": "turn",
            "name": name,
            "start": _now_iso(),
            "duration_ms": 0.0,
            "status": "ok",
            "error": None,
            "input": _truncate(input or {}),
            "output": {},
            "meta": {},
        }
        spans = [root]
        state = {"trace_id": trace_id, "spans": spans, "parent": root["span_id"]}
        token = _current.set(state)
        t0 = time.perf_counter()
        handle = TraceHandle(trace_id, spans)
        try:
            yield handle
        except BaseException as exc:
            root["status"] = "error"
            root["error"] = str(exc)
            raise
        finally:
            root["duration_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            _current.reset(token)
            self._write(trace_id, spans)

    @contextmanager
    def span(self, kind: str, name: str, input: dict | None = None, **meta: Any) -> Iterator[SpanHandle | _NullHandle]:
        state = _current.get()
        if state is None:
            yield _NullHandle()
            return
        record = {
            "trace_id": state["trace_id"],
            "span_id": uuid.uuid4().hex[:8],
            "parent_id": state["parent"],
            "kind": kind,
            "name": name,
            "start": _now_iso(),
            "duration_ms": 0.0,
            "status": "ok",
            "error": None,
            "input": _truncate(input or {}),
            "output": {},
            "meta": dict(meta),
        }
        state["spans"].append(record)
        token = _current.set({**state, "parent": record["span_id"]})
        t0 = time.perf_counter()
        handle = SpanHandle(record)
        try:
            yield handle
        except BaseException as exc:
            record["status"] = "error"
            record["error"] = str(exc)
            raise
        finally:
            record["duration_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            _current.reset(token)

    def record_span(self, kind: str, name: str, *, input: dict | None = None,
                    output: dict | None = None, meta: dict | None = None,
                    duration_ms: float = 0.0, status: str = "ok", error: str | None = None) -> None:
        """不依赖上下文的已完成 span，用于回调等跨函数场景。"""
        state = _current.get()
        if state is None:
            return
        state["spans"].append({
            "trace_id": state["trace_id"],
            "span_id": uuid.uuid4().hex[:8],
            "parent_id": state["parent"],
            "kind": kind,
            "name": name,
            "start": _now_iso(),
            "duration_ms": round(float(duration_ms), 1),
            "status": status,
            "error": error,
            "input": _truncate(input or {}),
            "output": _truncate(output or {}),
            "meta": dict(meta or {}),
        })

    def _write(self, trace_id: str, spans: list[dict]) -> None:
        day = datetime.now().strftime("%Y-%m-%d")
        out_dir = self.traces_dir / day
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{trace_id}.json"
        path.write_text(json.dumps(spans, ensure_ascii=False, indent=2), encoding="utf-8")


def list_traces(traces_dir: Path) -> list[dict]:
    traces_dir = Path(traces_dir)
    if not traces_dir.exists():
        return []
    paths = sorted(traces_dir.rglob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [{"trace_id": p.stem, "path": str(p), "modified": p.stat().st_mtime} for p in paths]


def load_trace(traces_dir: Path, trace_id: str) -> list[dict]:
    for path in Path(traces_dir).rglob(f"{trace_id}.json"):
        return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"trace not found: {trace_id}")
