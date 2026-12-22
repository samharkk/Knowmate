# KnowMate Phase 1 实现计划：核心链路

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 搭出 KnowMate 的可运行核心：知识入库与检索、短期/长期记忆、异常守卫、自研 tracer，以及基于 LangChain v1 `create_agent` 的 `run_turn` 主流程。

**Architecture:** 所有依赖显式注入对象（Settings / chat_model / KnowledgeBase / LongTermMemory / ShortTermMemory / Tracer），LLM 调用集中在少数可替换的方法里，单测用假对象离线跑；每轮对话由 `KnowMateAgent.run_turn()` 串联「载入记忆 → 路由 → 工具循环（带守卫）→ grounding 校验 → 记忆更新 → trace 落盘」。

**Tech Stack:** Python 3.12、LangChain v1（`create_agent`、`langchain-openai`、`langchain-chroma`、`langchain-text-splitters`）、DeepSeek（`deepseek-chat`）、SiliconFlow `BAAI/bge-m3`、Chroma、SQLite、pytest。

**通用约定（每个任务都适用）：**
- 所有命令在仓库根目录 `knowmate/` 下执行，使用虚拟环境解释器 `.venv/Scripts/python.exe`（Git Bash on Windows）。
- 每个任务的最后一步都是 `git add` + `git commit` + `git push origin main`（用户要求每完成一小步就推送到 GitHub）。
- `.env` 已在 `.gitignore` 中，**任何步骤都不得提交 `.env` 或真实 API key**。

---

### Task 1: 脚手架、依赖与配置

**Files:**
- Create: `.gitignore`, `.env.example`, `requirements.txt`, `pytest.ini`, `app/__init__.py`, `tests/__init__.py`
- Create: `app/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: 创建脚手架文件**

`.gitignore`:

```gitignore
.venv/
__pycache__/
*.pyc
.pytest_cache/
.env
data/
.streamlit/
*.log
```

`.env.example`:

```dotenv
DEEPSEEK_API_KEY=sk-your-deepseek-key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
SILICONFLOW_API_KEY=sk-your-siliconflow-key
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
EMBEDDING_MODEL=BAAI/bge-m3
```

`requirements.txt`:

```text
langchain>=1.0
langchain-openai>=1.0
langchain-chroma>=1.0
langchain-text-splitters>=1.0
langgraph>=1.0
chromadb>=1.0
pypdf>=5.0
pydantic>=2.7
pydantic-settings>=2.4
fastapi>=0.115
uvicorn>=0.30
streamlit>=1.40
python-multipart>=0.0.9
httpx>=0.27
pytest>=8.2
```

`pytest.ini`:

```ini
[pytest]
pythonpath = .
testpaths = tests
markers =
    integration: tests that call real LLM APIs
addopts = -m "not integration"
```

创建空文件 `app/__init__.py`、`tests/__init__.py`，以及目录 `app/ingest`、`app/agent`、`app/memory`、`app/observability`、`app/eval`、`app/api`、`ui`、`scripts`、`sample_docs`（各自目录的 `__init__.py` 在对应任务里创建）。

- [ ] **Step 2: 创建虚拟环境并安装依赖**

Run:
```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pip freeze > requirements.lock.txt
```
Expected: 全部安装成功，`requirements.lock.txt` 生成。

- [ ] **Step 3: 写失败的配置测试**

`tests/test_config.py`:

```python
from app.config import Settings


def test_defaults():
    s = Settings(_env_file=None)
    assert s.deepseek_model == "deepseek-chat"
    assert s.embedding_model == "BAAI/bge-m3"
    assert s.retrieval_top_k == 4
    assert s.similarity_threshold == 0.35
    assert s.max_tool_calls == 8
    assert s.max_steps == 10
    assert s.loop_repeat_threshold == 3
    assert s.short_term_window == 6
    assert s.memory_top_k == 3
    assert s.grounding_enabled is True


def test_env_override(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k-test")
    monkeypatch.setenv("RETRIEVAL_TOP_K", "6")
    s = Settings(_env_file=None)
    assert s.deepseek_api_key == "k-test"
    assert s.retrieval_top_k == 6
```

- [ ] **Step 4: 运行测试确认失败**

Run: `.venv/Scripts/python.exe -m pytest tests/test_config.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'app.config'`。

- [ ] **Step 5: 实现 `app/config.py`**

```python
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # 模型
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    siliconflow_api_key: str = ""
    siliconflow_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_model: str = "BAAI/bge-m3"

    # 检索
    chunk_size: int = 500
    chunk_overlap: int = 80
    retrieval_top_k: int = 4
    similarity_threshold: float = 0.35

    # 守卫
    max_tool_calls: int = 8
    max_steps: int = 10
    loop_repeat_threshold: int = 3
    alternate_window: int = 4
    grounding_enabled: bool = True
    grounding_retry: int = 1
    tool_timeout_seconds: int = 15

    # 记忆
    short_term_window: int = 6
    memory_top_k: int = 3
    memory_min_importance: int = 2

    # 路径
    data_dir: Path = DATA_DIR
    chroma_dir: Path = DATA_DIR / "chroma"
    db_path: Path = DATA_DIR / "memory.db"
    traces_dir: Path = DATA_DIR / "traces"


@lru_cache
def get_settings() -> Settings:
    return Settings()
```

- [ ] **Step 6: 运行测试确认通过**

Run: `.venv/Scripts/python.exe -m pytest tests/test_config.py -v`
Expected: 2 passed。

- [ ] **Step 7: 提交并推送**

```bash
git add .gitignore .env.example requirements.txt requirements.lock.txt pytest.ini app/__init__.py app/config.py tests/__init__.py tests/test_config.py
git commit -m "chore: scaffold project, dependencies and settings"
git push origin main
```

---

### Task 2: LLM 工厂与冒烟验证脚本

**Files:**
- Create: `app/llm.py`, `scripts/smoke_llm.py`
- Test: `tests/test_llm.py`

- [ ] **Step 1: 写失败的测试**

`tests/test_llm.py`:

```python
from app.config import Settings
from app.llm import get_chat_model, get_embeddings


def test_factories_build_with_custom_settings():
    s = Settings(_env_file=None, deepseek_api_key="test-key", siliconflow_api_key="test-key")
    llm = get_chat_model(s)
    assert llm.model_name == s.deepseek_model
    emb = get_embeddings(s)
    assert emb.model == s.embedding_model
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv/Scripts/python.exe -m pytest tests/test_llm.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'app.llm'`。

- [ ] **Step 3: 实现 `app/llm.py`**

```python
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.config import Settings, get_settings


def get_chat_model(settings: Settings | None = None, temperature: float = 0.0) -> ChatOpenAI:
    settings = settings or get_settings()
    return ChatOpenAI(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        temperature=temperature,
    )


def get_embeddings(settings: Settings | None = None) -> OpenAIEmbeddings:
    settings = settings or get_settings()
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.siliconflow_api_key,
        base_url=settings.siliconflow_base_url,
        check_embedding_ctx_length=False,
    )
```

说明：所有结构化输出调用统一显式传 `method="function_calling"`（DeepSeek 对 JSON Schema 模式支持不稳定，function calling 最稳）。

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv/Scripts/python.exe -m pytest tests/test_llm.py -v`
Expected: 1 passed。

- [ ] **Step 5: 写冒烟脚本 `scripts/smoke_llm.py`**

```python
"""冒烟验证：真实调用 DeepSeek 与 SiliconFlow，确认关键 API 可用。

用法：.venv/Scripts/python.exe scripts/smoke_llm.py
需要 .env 中配置 DEEPSEEK_API_KEY 与 SILICONFLOW_API_KEY。
"""
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel

from app.config import get_settings
from app.llm import get_chat_model, get_embeddings


class SmokeRoute(BaseModel):
    intent: Literal["kb_question", "chitchat"]


@tool
def add(a: int, b: int) -> int:
    """计算两个整数之和。"""
    return a + b


def main() -> None:
    settings = get_settings()
    assert settings.deepseek_api_key, "请在 .env 中配置 DEEPSEEK_API_KEY"
    assert settings.siliconflow_api_key, "请在 .env 中配置 SILICONFLOW_API_KEY"
    llm = get_chat_model(settings)

    resp = llm.invoke([HumanMessage(content="用一句话解释什么是 RAG")])
    print("[1] chat ok:", str(resp.content)[:40])

    resp2 = llm.bind_tools([add]).invoke([HumanMessage(content="1+2 等于几？请用工具计算")])
    assert resp2.tool_calls, f"未触发工具调用: {resp2}"
    print("[2] tool_call ok:", resp2.tool_calls[0]["name"], resp2.tool_calls[0]["args"])

    routed = llm.with_structured_output(SmokeRoute, method="function_calling").invoke(
        [SystemMessage(content="判断用户意图是 kb_question 还是 chitchat"),
         HumanMessage(content="RAG 包含哪几个阶段？")]
    )
    assert routed.intent == "kb_question"
    print("[3] structured_output ok:", routed.model_dump())

    emb = get_embeddings(settings)
    vec = emb.embed_query("测试向量化")
    assert len(vec) > 0
    print("[4] embedding ok: dim =", len(vec))
    print("ALL OK")


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: 用户填写 `.env` 后运行冒烟脚本**

执行时提醒用户：复制 `.env.example` 为 `.env`，填入自己的 `DEEPSEEK_API_KEY` 和 `SILICONFLOW_API_KEY`（SiliconFlow 在 cloud.siliconflow.cn 注册后在「API 密钥」页创建）。拿到 `.env` 后再运行：

Run: `.venv/Scripts/python.exe scripts/smoke_llm.py`
Expected: 依次打印 `[1] chat ok: ...`、`[2] tool_call ok: add {'a': 1, 'b': 2}`、`[3] structured_output ok: ...`、`[4] embedding ok: dim = 1024`、`ALL OK`。
如果 `[3]` 报错，尝试把 `method="function_calling"` 去掉看是否可行，并把结论记到 `docs/bad_cases.md` 草稿里；`[2]` 未触发工具调用时把提示词改成「必须调用 add 工具」。

- [ ] **Step 7: 提交并推送**

```bash
git add app/llm.py scripts/smoke_llm.py tests/test_llm.py requirements.lock.txt
git commit -m "feat: add LLM/embedding factories and smoke script"
git push origin main
```

---

### Task 3: Tracer（可观测性基础）

**Files:**
- Create: `app/observability/__init__.py`, `app/observability/tracer.py`
- Test: `tests/test_tracer.py`

- [ ] **Step 1: 写失败的测试**

`tests/test_tracer.py`:

```python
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


def test_list_and_load_trace(tmp_path):
    t = Tracer(tmp_path)
    with t.start_trace("turn") as trace:
        pass
    items = list_traces(tmp_path)
    assert [i["trace_id"] for i in items] == [trace.trace_id]
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv/Scripts/python.exe -m pytest tests/test_tracer.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'app.observability'`。

- [ ] **Step 3: 实现 `app/observability/tracer.py`**

创建空的 `app/observability/__init__.py`，然后写入：

```python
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


def _truncate(value: Any, limit: int = _TRUNCATE_LIMIT) -> Any:
    if isinstance(value, dict):
        return {str(k): _truncate(v, limit) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_truncate(v, limit) for v in value]
    if isinstance(value, str) and len(value) > limit:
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
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv/Scripts/python.exe -m pytest tests/test_tracer.py -v`
Expected: 5 passed。

- [ ] **Step 5: 提交并推送**

```bash
git add app/observability/__init__.py app/observability/tracer.py tests/test_tracer.py
git commit -m "feat: add lightweight JSONL tracer with spans and tree helpers"
git push origin main
```

---

### Task 4: 文档加载与切分

**Files:**
- Create: `app/ingest/__init__.py`, `app/ingest/loaders.py`, `app/ingest/splitter.py`
- Test: `tests/test_loaders.py`, `tests/test_splitter.py`

- [ ] **Step 1: 写失败的测试**

`tests/test_loaders.py`:

```python
import pytest

from app.ingest.loaders import load_file


def test_load_markdown(tmp_path):
    p = tmp_path / "note.md"
    p.write_text("# 标题\n\n正文内容", encoding="utf-8")
    docs = load_file(p)
    assert len(docs) == 1
    assert docs[0].page_content.startswith("# 标题")
    assert docs[0].metadata["source"] == "note.md"


def test_load_txt(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("纯文本内容", encoding="utf-8")
    docs = load_file(p)
    assert docs[0].page_content == "纯文本内容"


def test_unsupported_suffix(tmp_path):
    p = tmp_path / "a.docx"
    p.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        load_file(p)
```

`tests/test_splitter.py`:

```python
from langchain_core.documents import Document

from app.ingest.splitter import split_documents


def test_split_respects_chunk_size_and_keeps_content():
    text = "。".join(f"这是第{i}句关于检索增强生成的中文测试内容，用来验证切分策略" for i in range(40))
    docs = [Document(page_content=text, metadata={"source": "t.md"})]
    chunks = split_documents(docs, chunk_size=200, chunk_overlap=40)
    assert len(chunks) >= 3
    assert all(len(c.page_content) <= 200 for c in chunks)
    assert all(c.metadata["source"] == "t.md" for c in chunks)
    joined = "".join(c.page_content for c in chunks)
    assert "这是第0句" in joined and "这是第39句" in joined


def test_overlap_creates_shared_text():
    text = "一二三四五六七八九十" * 30
    chunks = split_documents([Document(page_content=text)], chunk_size=100, chunk_overlap=20)
    assert len(chunks) >= 2
    assert chunks[1].page_content.startswith(chunks[0].page_content[-20:])


def test_blank_chunks_are_dropped():
    chunks = split_documents([Document(page_content="   \n  ")], chunk_size=100, chunk_overlap=10)
    assert chunks == []
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv/Scripts/python.exe -m pytest tests/test_loaders.py tests/test_splitter.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'app.ingest'`。

- [ ] **Step 3: 实现加载器与切分器**

创建空的 `app/ingest/__init__.py`。

`app/ingest/loaders.py`:

```python
from pathlib import Path

from langchain_core.documents import Document

SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}


def load_file(path: Path) -> list[Document]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        text = path.read_text(encoding="utf-8")
        return [Document(page_content=text, metadata={"source": path.name})]
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = []
        for i, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(Document(page_content=text, metadata={"source": path.name, "page": i + 1}))
        return pages
    raise ValueError(f"Unsupported file type: {path.suffix}")
```

`app/ingest/splitter.py`:

```python
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHINESE_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]


def make_splitter(chunk_size: int = 500, chunk_overlap: int = 80) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=CHINESE_SEPARATORS,
        keep_separator=True,
    )


def split_documents(docs: list[Document], chunk_size: int = 500, chunk_overlap: int = 80) -> list[Document]:
    splitter = make_splitter(chunk_size, chunk_overlap)
    chunks = splitter.split_documents(docs)
    return [c for c in chunks if c.page_content.strip()]
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv/Scripts/python.exe -m pytest tests/test_loaders.py tests/test_splitter.py -v`
Expected: 6 passed。若 `test_split_respects_chunk_size_and_keeps_content` 因 `keep_separator=True` 导致单块略超 `chunk_size`，将断言改为 `len(c.page_content) <= 200 + 5` 并在测试注释说明原因（不要放宽到失去意义）。

- [ ] **Step 5: 提交并推送**

```bash
git add app/ingest/__init__.py app/ingest/loaders.py app/ingest/splitter.py tests/test_loaders.py tests/test_splitter.py
git commit -m "feat: add document loaders and Chinese-friendly splitter"
git push origin main
```

---

### Task 5: 向量库与 KnowledgeBase

**Files:**
- Create: `app/ingest/vectorstore.py`, `tests/conftest.py`
- Test: `tests/test_vectorstore.py`

- [ ] **Step 1: 写失败的测试与离线假 embedding**

`tests/conftest.py`:

```python
import zlib

import pytest
from langchain_core.embeddings import Embeddings


class FakeEmbeddings(Embeddings):
    """确定性字符二元组哈希 embedding：离线、零成本，相同文本余弦相似度=1。"""

    def __init__(self, dim: int = 64):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for i in range(max(len(text) - 1, 1)):
            gram = text[i:i + 2]
            vec[zlib.crc32(gram.encode("utf-8")) % self.dim] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture
def fake_embeddings() -> FakeEmbeddings:
    return FakeEmbeddings()
```

`tests/test_vectorstore.py`:

```python
from app.ingest.vectorstore import (
    KNOWLEDGE_COLLECTION,
    KnowledgeBase,
    SearchHit,
    filter_hits,
    get_vectorstore,
)

TEXT = "检索增强生成包含加载、切分、向量化、检索和生成五个阶段。"


def _make_kb(tmp_path, fake_embeddings):
    vs = get_vectorstore(KNOWLEDGE_COLLECTION, fake_embeddings, tmp_path / "chroma")
    return KnowledgeBase(vs, chunk_size=200, chunk_overlap=20)


def test_ingest_search_delete_roundtrip(tmp_path, fake_embeddings):
    kb = _make_kb(tmp_path, fake_embeddings)
    p = tmp_path / "rag.md"
    p.write_text(TEXT, encoding="utf-8")

    info = kb.ingest_file(p)
    assert info.source == "rag.md"
    assert info.chunks == 1

    hits = kb.search(TEXT, k=3, threshold=0.99)
    assert len(hits) == 1
    assert hits[0].source == "rag.md"
    assert hits[0].ref == "rag.md#0"
    assert hits[0].score > 0.99

    assert [d.source for d in kb.list_docs()] == ["rag.md"]

    kb.delete_doc(info.doc_id)
    assert kb.search(TEXT, k=3, threshold=0.0) == []
    assert kb.list_docs() == []


def test_reingest_same_file_overwrites(tmp_path, fake_embeddings):
    kb = _make_kb(tmp_path, fake_embeddings)
    p = tmp_path / "rag.md"
    p.write_text(TEXT, encoding="utf-8")
    kb.ingest_file(p)
    kb.ingest_file(p)
    docs = kb.list_docs()
    assert len(docs) == 1 and docs[0].chunks == 1


def test_threshold_filters_unrelated_query(tmp_path, fake_embeddings):
    kb = _make_kb(tmp_path, fake_embeddings)
    p = tmp_path / "rag.md"
    p.write_text(TEXT, encoding="utf-8")
    kb.ingest_file(p)
    assert kb.search("完全无关的内容abc", k=3, threshold=0.99) == []


def test_filter_hits_is_pure():
    hits = [
        SearchHit(content="a", source="a.md", chunk_index=0, score=0.8),
        SearchHit(content="b", source="b.md", chunk_index=1, score=0.2),
    ]
    assert [h.source for h in filter_hits(hits, 0.5)] == ["a.md"]
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv/Scripts/python.exe -m pytest tests/test_vectorstore.py -v`
Expected: FAIL，`ImportError: cannot import name 'KNOWLEDGE_COLLECTION'`。

- [ ] **Step 3: 实现 `app/ingest/vectorstore.py`**

```python
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.ingest.loaders import load_file
from app.ingest.splitter import split_documents

KNOWLEDGE_COLLECTION = "knowledge"
MEMORY_COLLECTION = "memories"


@dataclass
class SearchHit:
    content: str
    source: str
    chunk_index: int
    score: float

    @property
    def ref(self) -> str:
        return f"{self.source}#{self.chunk_index}"

    def to_dict(self) -> dict:
        return {"ref": self.ref, "content": self.content, "score": round(self.score, 3)}


@dataclass
class DocInfo:
    doc_id: str
    source: str
    chunks: int


def get_vectorstore(collection: str, embeddings: Embeddings, persist_dir: Path) -> Chroma:
    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=collection,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )


def _slugify_filename(name: str) -> str:
    stem = Path(name).stem.strip().lower()
    slug = re.sub(r"[^\w-]+", "-", stem).strip("-")
    return slug or hashlib.md5(name.encode("utf-8")).hexdigest()[:8]


def filter_hits(hits: list[SearchHit], threshold: float) -> list[SearchHit]:
    return [h for h in hits if h.score >= threshold]


class KnowledgeBase:
    def __init__(self, vectorstore: Chroma, chunk_size: int = 500, chunk_overlap: int = 80):
        self.vectorstore = vectorstore
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def ingest_file(self, path: Path) -> DocInfo:
        path = Path(path)
        docs = load_file(path)
        return self._ingest(docs, doc_id=_slugify_filename(path.name), source=path.name)

    def ingest_text(self, text: str, source: str, doc_id: str | None = None) -> DocInfo:
        docs = [Document(page_content=text, metadata={"source": source})]
        return self._ingest(docs, doc_id=doc_id or _slugify_filename(source), source=source)

    def _ingest(self, docs: list[Document], doc_id: str, source: str) -> DocInfo:
        self.delete_doc(doc_id)
        chunks = split_documents(docs, self.chunk_size, self.chunk_overlap)
        ids = []
        for i, chunk in enumerate(chunks):
            chunk.metadata.update({"doc_id": doc_id, "source": source, "chunk_index": i})
            ids.append(f"{doc_id}#{i}")
        if chunks:
            self.vectorstore.add_documents(chunks, ids=ids)
        return DocInfo(doc_id=doc_id, source=source, chunks=len(chunks))

    def delete_doc(self, doc_id: str) -> None:
        self.vectorstore.delete(where={"doc_id": doc_id})

    def search(self, query: str, k: int = 4, threshold: float = 0.35) -> list[SearchHit]:
        if not query.strip():
            return []
        try:
            if self.vectorstore._collection.count() == 0:
                return []
        except Exception:
            return []
        results = self.vectorstore.similarity_search_with_relevance_scores(query, k=k)
        hits = []
        for doc, score in results:
            meta = doc.metadata
            hits.append(SearchHit(
                content=doc.page_content,
                source=str(meta.get("source", "unknown")),
                chunk_index=int(meta.get("chunk_index", 0)),
                score=float(score),
            ))
        return filter_hits(hits, threshold)

    def list_docs(self) -> list[DocInfo]:
        data = self.vectorstore.get(include=["metadatas"])
        counts: dict[str, DocInfo] = {}
        for meta in data.get("metadatas") or []:
            if not meta:
                continue
            doc_id = str(meta.get("doc_id", ""))
            if doc_id not in counts:
                counts[doc_id] = DocInfo(doc_id=doc_id, source=str(meta.get("source", "")), chunks=0)
            counts[doc_id].chunks += 1
        return sorted(counts.values(), key=lambda d: d.source)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv/Scripts/python.exe -m pytest tests/test_vectorstore.py -v`
Expected: 4 passed。
若 Chroma 对 `collection_metadata` 报错或强警告，改为 `collection_configuration={"hnsw": {"space": "cosine"}}`（去掉 `collection_metadata` 参数）并用相同测试复跑通过后记录到 README 的依赖说明。

- [ ] **Step 5: 真实 embedding + Chroma 冒烟验证**

Run:
```bash
.venv/Scripts/python.exe -c "from pathlib import Path; from app.config import get_settings; from app.llm import get_embeddings; from app.ingest.vectorstore import get_vectorstore; s=get_settings(); vs=get_vectorstore('smoke', get_embeddings(s), Path('data/smoke_chroma')); vs.add_texts(['检索增强生成包含加载、切分、向量化、检索、生成五个阶段']); print(vs.similarity_search_with_relevance_scores('RAG 的五个阶段', k=1))"
```
Expected: 输出一个 `(Document, score)`，score 在 0.3~1.0 之间（记录该值，用于校准 `similarity_threshold`；bge-m3 实际分布若明显偏高/偏低，就更新 `.env.example` 里的说明并调整 `config.py` 默认值）。

- [ ] **Step 6: 提交并推送**

```bash
git add app/ingest/vectorstore.py tests/conftest.py tests/test_vectorstore.py
git commit -m "feat: add Chroma knowledge base with ingest/search/delete"
git push origin main
```

---

### Task 6: 示例知识库 sample_docs 与入库 CLI

**Files:**
- Create: `app/ingest/cli.py`
- Create: `sample_docs/*.md`（18 篇）
- Modify: 无

- [ ] **Step 1: 实现 `app/ingest/cli.py`**

```python
import argparse
from pathlib import Path

from app.config import Settings, get_settings
from app.ingest.vectorstore import KNOWLEDGE_COLLECTION, KnowledgeBase, get_vectorstore
from app.llm import get_embeddings


def _build_kb(settings: Settings) -> KnowledgeBase:
    vs = get_vectorstore(KNOWLEDGE_COLLECTION, get_embeddings(settings), settings.chroma_dir)
    return KnowledgeBase(vs, settings.chunk_size, settings.chunk_overlap)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.ingest.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="把文件或目录加入知识库")
    p_ingest.add_argument("paths", nargs="+")
    sub.add_parser("list", help="列出知识库文档")
    p_search = sub.add_parser("search", help="检索知识库")
    p_search.add_argument("query")
    p_search.add_argument("-k", type=int, default=None)
    p_delete = sub.add_parser("delete", help="按 doc_id 删除文档")
    p_delete.add_argument("doc_id")

    args = parser.parse_args()
    settings = get_settings()
    kb = _build_kb(settings)

    if args.command == "ingest":
        for raw in args.paths:
            path = Path(raw)
            files = [path] if path.is_file() else sorted(
                p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt", ".pdf"}
            )
            for f in files:
                info = kb.ingest_file(f)
                print(f"ingested {info.source} -> {info.chunks} chunks (doc_id={info.doc_id})")
    elif args.command == "list":
        for d in kb.list_docs():
            print(f"{d.doc_id}\t{d.chunks}\t{d.source}")
    elif args.command == "search":
        hits = kb.search(args.query, k=args.k or settings.retrieval_top_k, threshold=settings.similarity_threshold)
        if not hits:
            print("无相关结果")
        for h in hits:
            print(f"[{h.ref}] score={h.score:.3f} {h.content[:60].replace(chr(10), ' ')}")
    elif args.command == "delete":
        kb.delete_doc(args.doc_id)
        print(f"deleted {args.doc_id}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 在 `sample_docs/` 下创建 18 篇中文笔记**

每篇 300~500 字，Markdown 格式，包含一级标题和若干小节；**必须完整包含下列要点**（评测集的参考答案以这些要点为准）：

1. `rag-notes.md`（RAG 基础）：RAG 五个阶段——加载、切分、向量化、检索、生成；优点（减少幻觉、知识可更新、可溯源引用）；典型流程（问题→向量化→相似度检索 top-k→拼入提示词→生成带引用答案）；常见问题（切分过碎丢上下文、检索不到相关片段、模型忽略检索结果）。
2. `rag-evaluation.md`（RAG 评估）：检索侧指标 hit@k、MRR、召回率；生成侧指标 faithfulness 忠实度、answer relevancy 答案相关性、context precision 上下文精确率；LLM-as-judge 注意点（固定评分细则、加 few-shot 锚点、避免位置偏见、重要指标配合规则指标）；评测集不少于 30 条，覆盖单跳/多跳/无答案/边界。
3. `langchain-notes.md`（LangChain v1）：Agent 入口 `create_agent`，基于 LangGraph 构建；消息类型 SystemMessage、HumanMessage、AIMessage、ToolMessage；`bind_tools` 绑定工具，`tool_calls` 含 name、args、id；`with_structured_output` 输出 Pydantic 结构；`StructuredTool.from_function` 或 `@tool` 定义工具。
4. `langgraph-notes.md`（LangGraph）：核心概念 State、Node、Edge；条件边 conditional edge；Checkpointer 保存每步状态，用于断点续跑、人工介入、对话记忆；interrupt 做 human-in-the-loop；`recursion_limit` 控制最大步数防止无限循环。
5. `agent-patterns.md`（Agent 设计模式）：ReAct（推理与行动交替）；Plan-and-Execute；Reflection 自我反思修正；工具调用死循环常见原因（工具报错后模型原样重试、检索无结果反复换词、提示词未要求停止条件）；防御手段（重复调用检测、最大步数上限、工具结果回喂、明确停止条件）。
6. `prompt-engineering.md`：few-shot 给 2~5 个示例提升格式与判断稳定性；chain-of-thought 先拆步骤再结论；structured output 用 Pydantic/JSON Schema 约束；系统提示词四要素（角色、规则、输出格式、边界与拒答策略）；正面指令优于负面指令。
7. `function-calling.md`：模型返回 tool_calls（函数名 + JSON 参数，通常还有 id），应用执行后以 ToolMessage 送回；工具描述和参数 schema 质量决定调用准确率；参数错误把错误信息回喂模型修正；一轮可并行返回多个 tool_calls。
8. `vector-db-notes.md`：Chroma（轻量本地）、FAISS（本地库）、Milvus（分布式）、Qdrant；相似度度量余弦相似度、欧氏距离 L2、内积；embedding 归一化后余弦等价于内积；HNSW 是常用近似最近邻索引；bge-m3 支持多语言、长文本，中文效果好。
9. `chunking-strategies.md`：固定长度切分简单但可能截断句子；递归字符切分按段落→换行→句号→逗号逐级切；中文切分用中文标点（。！？；，）做分隔符而不是空格；chunk_size 500 字符、overlap 80 是常用起点；过大丢精度、过小丢上下文。
10. `fastapi-notes.md`：基于类型注解自动生成 OpenAPI 文档（/docs）；`@app.get`/`@app.post`；Pydantic BaseModel 校验请求与响应；文件上传 `UploadFile` + `File`；启动命令 `uvicorn app.main:app --reload`。
11. `docker-notes.md`：Dockerfile 指令 FROM、WORKDIR、COPY、RUN、EXPOSE、CMD；镜像是只读模板、容器是运行实例；端口映射 `-p 8000:8000`；环境变量用 `-e` 或 `--env-file`，不要把密钥写进镜像；多阶段构建减小镜像体积。
12. `python-async.md`：`async def` 定义协程、`await` 等待结果；`asyncio.run` 启动事件循环；事件循环单线程调度协程，适合 IO 密集；CPU 密集用多进程；同步库阻塞事件循环，用 `run_in_executor` 或 `asyncio.to_thread`。
13. `pytest-notes.md`：fixture 提供依赖、yield 做 teardown；monkeypatch 修改环境变量/属性/函数；`@pytest.mark.parametrize` 参数化；自定义 marker 需在 pytest.ini 注册，用 `-m` 选择或排除；`tmp_path` 提供独立临时目录。
14. `sqlite-notes.md`：嵌入式单文件数据库、无需服务器；WAL 模式 `PRAGMA journal_mode=WAL` 提高并发读写性能；适合小型应用和本地原型，不适合高并发写入；索引加速查询、主键自带索引；`conn.row_factory = sqlite3.Row` 按列名访问。
15. `streamlit-notes.md`：纯 Python 写交互页面，每次交互脚本从上到下重跑；`st.chat_message`/`st.chat_input` 做聊天；`st.session_state` 跨重跑保存状态；`st.cache_resource` 缓存全局资源；`st.sidebar` 侧边栏。
16. `llm-memory-notes.md`：短期记忆保留最近若干轮原文、超出后压缩成摘要；长期记忆抽取偏好、兴趣、目标、事实并持久化；按当前问题语义召回相关记忆注入提示词；抽取用结构化输出，importance 低于阈值丢弃以减少噪音；提供记忆查看与删除以尊重用户隐私。
17. `observability-notes.md`：Trace 是一次请求的完整链路，Span 是链路中的一步；Span 常用字段 trace_id、span_id、parent_id、耗时、状态、输入输出；工具调用链分析能发现需要检索却没检索、重复调用、错误未处理；关键指标平均/P95 延迟、token 消耗、工具调用分布、失败率；自研 tracer 先落 JSONL，再逐步接入 LangSmith/Langfuse/OpenTelemetry。
18. `internship-journal.md`（个人日志，供检索与记忆评测）：项目目标是 12 月内完成一个个人知识库 Agent 并投递 AI 应用开发实习；看数据喜欢用表格对比；回答希望简洁、分点，代码注释用中文；目前关注 RAG 评测和 Agent 可观测性两个方向；每天学习时间大约晚上 8 点到 11 点。

- [ ] **Step 3: 入库并手动验证检索**

Run:
```bash
.venv/Scripts/python.exe -m app.ingest.cli ingest sample_docs
.venv/Scripts/python.exe -m app.ingest.cli list
.venv/Scripts/python.exe -m app.ingest.cli search "RAG 包含哪几个阶段"
```
Expected: ingest 逐行打印 18 个文件；list 列出 18 篇；search 返回 `rag-notes.md` 的片段且 score >= 阈值（若结果为空，检查 score 与 `similarity_threshold`，必要时把阈值调到合理值并在 README 记录）。

- [ ] **Step 4: 提交并推送**

```bash
git add app/ingest/cli.py sample_docs/
git commit -m "feat: add ingest CLI and 18 sample knowledge notes"
git push origin main
```

---

### Task 7: 结构化输出 schemas 与短期记忆

**Files:**
- Create: `app/agent/__init__.py`, `app/agent/schemas.py`
- Create: `app/memory/__init__.py`, `app/memory/db.py`, `app/memory/short_term.py`
- Test: `tests/test_short_term.py`

- [ ] **Step 1: 写失败的测试**

`tests/test_short_term.py`:

```python
from app.agent.schemas import SessionSummary
from app.memory.short_term import ShortTermMemory


def test_add_and_recent_messages(tmp_path):
    st = ShortTermMemory(tmp_path / "m.db", window=2)
    st.ensure_session("s1", "u1")
    for i in range(6):
        st.add_message("s1", "user" if i % 2 == 0 else "assistant", f"msg{i}")
    msgs = st.recent_messages("s1")
    assert len(msgs) == 4
    assert [m["content"] for m in msgs] == ["msg2", "msg3", "msg4", "msg5"]


def test_maybe_summarize_compresses_old_messages(tmp_path):
    st = ShortTermMemory(tmp_path / "m.db", window=2)  # 保留 4 条
    st.ensure_session("s1", "u1")
    for i in range(7):
        st.add_message("s1", "user", f"msg{i}")
    calls = []

    def fake_summarize(prev, msgs):
        calls.append((prev, [m["content"] for m in msgs]))
        return SessionSummary(summary="摘要内容", open_topics=["话题A"])

    result = st.maybe_summarize("s1", fake_summarize)
    assert result is not None and result.summary == "摘要内容"
    assert calls == [("", ["msg0", "msg1", "msg2"])]
    assert st.get_summary("s1") == "摘要内容"
    assert [m["content"] for m in st.recent_messages("s1")] == ["msg3", "msg4", "msg5", "msg6"]
    assert st.maybe_summarize("s1", fake_summarize) is None


def test_summary_carries_previous_summary(tmp_path):
    st = ShortTermMemory(tmp_path / "m.db", window=1)  # 保留 2 条
    st.ensure_session("s1", "u1")
    seen = []

    def fake_summarize(prev, msgs):
        seen.append(prev)
        return SessionSummary(summary=f"累计摘要{len(seen)}")

    for i in range(5):
        st.add_message("s1", "user", f"m{i}")
    st.maybe_summarize("s1", fake_summarize)  # 5 条 -> 摘要 3 条，保留 2 条
    for i in range(2):
        st.add_message("s1", "user", f"n{i}")
    st.maybe_summarize("s1", fake_summarize)
    assert seen == ["", "累计摘要1"]
    assert st.get_summary("s1") == "累计摘要2"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv/Scripts/python.exe -m pytest tests/test_short_term.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'app.agent'`。

- [ ] **Step 3: 实现 schemas、db 与短期记忆**

创建空的 `app/agent/__init__.py`、`app/memory/__init__.py`。

`app/agent/schemas.py`:

```python
from typing import Literal

from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    intent: Literal["kb_question", "complex_question", "note_save", "note_search", "memory", "chitchat"]
    sub_queries: list[str] = Field(default_factory=list)
    needs_kb: bool = False


class MemoryFact(BaseModel):
    content: str
    category: Literal["preference", "interest", "goal", "fact"]
    importance: int = Field(default=3, ge=1, le=5)


class MemoryExtraction(BaseModel):
    facts: list[MemoryFact] = Field(default_factory=list)


class SessionSummary(BaseModel):
    summary: str
    open_topics: list[str] = Field(default_factory=list)


class GroundingResult(BaseModel):
    supported: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    cited_sources: list[str] = Field(default_factory=list)


class JudgeResult(BaseModel):
    score: float = Field(ge=0, le=1)
    covered_points: list[str] = Field(default_factory=list)
    missing_points: list[str] = Field(default_factory=list)
    reason: str = ""
```

`app/memory/db.py`:

```python
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    summarized INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    category TEXT NOT NULL,
    content TEXT NOT NULL,
    importance INTEGER NOT NULL DEFAULT 3,
    created_at TEXT NOT NULL,
    last_used_at TEXT
);
CREATE TABLE IF NOT EXISTS notes (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(db_path: Path) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path) -> None:
    conn = connect(db_path)
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()
```

`app/memory/short_term.py`:

```python
from pathlib import Path
from typing import Callable

from app.agent.schemas import SessionSummary
from app.memory.db import connect, init_db, utc_now


class ShortTermMemory:
    def __init__(self, db_path: Path, window: int = 6):
        self.db_path = Path(db_path)
        self.window = window
        init_db(self.db_path)

    def ensure_session(self, session_id: str, user_id: str) -> None:
        conn = connect(self.db_path)
        try:
            conn.execute(
                "INSERT OR IGNORE INTO sessions (id, user_id, summary, created_at) VALUES (?, ?, '', ?)",
                (session_id, user_id, utc_now()),
            )
            conn.commit()
        finally:
            conn.close()

    def add_message(self, session_id: str, role: str, content: str) -> None:
        conn = connect(self.db_path)
        try:
            conn.execute(
                "INSERT INTO messages (session_id, role, content, summarized, created_at) VALUES (?, ?, ?, 0, ?)",
                (session_id, role, content, utc_now()),
            )
            conn.commit()
        finally:
            conn.close()

    def recent_messages(self, session_id: str, limit: int | None = None) -> list[dict]:
        limit = limit or self.window * 2
        conn = connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT role, content, created_at FROM messages "
                "WHERE session_id = ? AND summarized = 0 ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
            return [dict(r) for r in reversed(rows)]
        finally:
            conn.close()

    def get_summary(self, session_id: str) -> str:
        conn = connect(self.db_path)
        try:
            row = conn.execute("SELECT summary FROM sessions WHERE id = ?", (session_id,)).fetchone()
            return row["summary"] if row else ""
        finally:
            conn.close()

    def maybe_summarize(
        self,
        session_id: str,
        summarize_fn: Callable[[str, list[dict]], SessionSummary],
    ) -> SessionSummary | None:
        limit = self.window * 2
        conn = connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT id, role, content FROM messages WHERE session_id = ? AND summarized = 0 ORDER BY id",
                (session_id,),
            ).fetchall()
            if len(rows) <= limit:
                return None
            to_summarize = [dict(r) for r in rows[: len(rows) - limit]]
            current = conn.execute("SELECT summary FROM sessions WHERE id = ?", (session_id,)).fetchone()
            previous = current["summary"] if current else ""
        finally:
            conn.close()

        result = summarize_fn(previous, [{"role": m["role"], "content": m["content"]} for m in to_summarize])

        conn = connect(self.db_path)
        try:
            conn.execute("UPDATE sessions SET summary = ? WHERE id = ?", (result.summary, session_id))
            conn.executemany("UPDATE messages SET summarized = 1 WHERE id = ?", [(m["id"],) for m in to_summarize])
            conn.commit()
        finally:
            conn.close()
        return result
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv/Scripts/python.exe -m pytest tests/test_short_term.py -v`
Expected: 3 passed。

- [ ] **Step 5: 提交并推送**

```bash
git add app/agent/__init__.py app/agent/schemas.py app/memory/__init__.py app/memory/db.py app/memory/short_term.py tests/test_short_term.py
git commit -m "feat: add structured output schemas and short-term memory"
git push origin main
```

---

### Task 8: 长期记忆、笔记存储与记忆索引

**Files:**
- Create: `app/memory/vector_index.py`, `app/memory/long_term.py`, `app/memory/notes.py`
- Test: `tests/test_long_term.py`, `tests/test_notes.py`

- [ ] **Step 1: 写失败的测试**

`tests/test_long_term.py`:

```python
import pytest

from app.agent.schemas import MemoryExtraction, MemoryFact
from app.memory.long_term import LongTermMemory


class FakeMemoryIndex:
    def __init__(self):
        self.items: dict[str, str] = {}
        self.deleted: list[str] = []

    def add(self, memory_id: str, content: str) -> None:
        self.items[memory_id] = content

    def delete(self, memory_id: str) -> None:
        self.items.pop(memory_id, None)
        self.deleted.append(memory_id)

    def search(self, query: str, k: int):
        hits = [(mid, 0.9) for mid, text in self.items.items() if any(ch in text for ch in query if not ch.isspace())]
        return hits[:k]


def test_add_list_and_min_importance(tmp_path):
    mem = LongTermMemory(tmp_path / "m.db", index=None, min_importance=2)
    assert mem.add("u1", "用户偏好表格", "preference", importance=1) is None
    assert mem.add("u1", "  ", "preference", importance=4) is None
    rec = mem.add("u1", "用户偏好表格", "preference", importance=4)
    assert rec is not None
    mem.add("u2", "别人的记忆", "fact", importance=3)
    rows = mem.list("u1")
    assert [r.content for r in rows] == ["用户偏好表格"]


def test_invalid_category_raises(tmp_path):
    mem = LongTermMemory(tmp_path / "m.db")
    with pytest.raises(ValueError):
        mem.add("u1", "x", "unknown", importance=3)


def test_recall_uses_index_and_updates_last_used(tmp_path):
    index = FakeMemoryIndex()
    mem = LongTermMemory(tmp_path / "m.db", index=index)
    mem.add("u1", "用户偏好用表格对比数据", "preference", importance=4)
    mem.add("u1", "用户每天学习到晚上 11 点", "fact", importance=3)
    mem.add("u2", "别的用户也喜欢表格", "preference", importance=4)
    recalled = mem.recall("u1", "表格", k=3)
    assert [r.content for r in recalled] == ["用户偏好用表格对比数据"]
    assert recalled[0].last_used_at is not None
    assert all(m.user_id == "u1" for m in recalled)


def test_delete_and_clear_sync_index(tmp_path):
    index = FakeMemoryIndex()
    mem = LongTermMemory(tmp_path / "m.db", index=index)
    a = mem.add("u1", "记忆A", "fact", 4)
    b = mem.add("u1", "记忆B", "fact", 4)
    assert mem.delete(a.id) is True
    assert a.id not in index.items
    assert mem.delete("not-exist") is False
    assert mem.clear("u1") == 1
    assert b.id not in index.items
    assert mem.list("u1") == []


def test_store_extraction_dedupes(tmp_path):
    mem = LongTermMemory(tmp_path / "m.db", index=None)
    mem.add("u1", "用户偏好表格", "preference", 4)
    extraction = MemoryExtraction(facts=[
        MemoryFact(content="用户偏好表格", category="preference", importance=4),
        MemoryFact(content="用户关注 RAG 评测", category="interest", importance=3),
        MemoryFact(content="无关紧要", category="fact", importance=1),
    ])
    stored = mem.store_extraction("u1", extraction)
    assert [r.content for r in stored] == ["用户关注 RAG 评测"]
    assert len(mem.list("u1")) == 2
```

`tests/test_notes.py`:

```python
from app.memory.notes import NoteStore


def test_add_search_list_delete(tmp_path):
    store = NoteStore(tmp_path / "m.db")
    note = store.add("周五计划", "把评测集补到 30 条", ["计划"])
    store.add("读书笔记", "Docker 常用指令整理", ["docker"])
    assert [n.id for n in store.search("评测集")] == [note.id]
    assert [n.title for n in store.search("Docker")] == ["读书笔记"]
    assert store.search("不存在的词") == []
    assert len(store.list()) == 2
    assert store.delete(note.id) is True
    assert store.delete(note.id) is False
    assert len(store.list()) == 1
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv/Scripts/python.exe -m pytest tests/test_long_term.py tests/test_notes.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'app.memory.long_term'`。

- [ ] **Step 3: 实现三个模块**

`app/memory/vector_index.py`:

```python
from typing import Protocol

from langchain_chroma import Chroma
from langchain_core.documents import Document


class MemoryIndex(Protocol):
    def add(self, memory_id: str, content: str) -> None: ...
    def delete(self, memory_id: str) -> None: ...
    def search(self, query: str, k: int) -> list[tuple[str, float]]: ...


class ChromaMemoryIndex:
    def __init__(self, vectorstore: Chroma):
        self.vectorstore = vectorstore

    def add(self, memory_id: str, content: str) -> None:
        self.vectorstore.add_documents(
            [Document(page_content=content, metadata={"memory_id": memory_id})],
            ids=[memory_id],
        )

    def delete(self, memory_id: str) -> None:
        try:
            self.vectorstore.delete(ids=[memory_id])
        except Exception:
            pass

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        try:
            if self.vectorstore._collection.count() == 0:
                return []
        except Exception:
            return []
        results = self.vectorstore.similarity_search_with_relevance_scores(query, k=k)
        return [(str(doc.metadata.get("memory_id", "")), float(score)) for doc, score in results]
```

`app/memory/long_term.py`:

```python
import uuid
from dataclasses import dataclass
from pathlib import Path

from app.agent.schemas import MemoryExtraction
from app.memory.db import connect, init_db, utc_now
from app.memory.vector_index import MemoryIndex

VALID_CATEGORIES = {"preference", "interest", "goal", "fact"}


@dataclass
class MemoryRecord:
    id: str
    user_id: str
    category: str
    content: str
    importance: int
    created_at: str
    last_used_at: str | None = None


class LongTermMemory:
    def __init__(self, db_path: Path, index: MemoryIndex | None = None, min_importance: int = 2):
        self.db_path = Path(db_path)
        self.index = index
        self.min_importance = min_importance
        init_db(self.db_path)

    def add(self, user_id: str, content: str, category: str, importance: int = 3) -> MemoryRecord | None:
        content = content.strip()
        if not content or importance < self.min_importance:
            return None
        if category not in VALID_CATEGORIES:
            raise ValueError(f"invalid category: {category}")
        rec = MemoryRecord(
            id=uuid.uuid4().hex[:12],
            user_id=user_id,
            category=category,
            content=content,
            importance=importance,
            created_at=utc_now(),
        )
        conn = connect(self.db_path)
        try:
            conn.execute(
                "INSERT INTO memories (id, user_id, category, content, importance, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (rec.id, rec.user_id, rec.category, rec.content, rec.importance, rec.created_at),
            )
            conn.commit()
        finally:
            conn.close()
        if self.index is not None:
            self.index.add(rec.id, rec.content)
        return rec

    def list(self, user_id: str) -> list[MemoryRecord]:
        conn = connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT * FROM memories WHERE user_id = ? ORDER BY importance DESC, created_at DESC",
                (user_id,),
            ).fetchall()
            return [self._to_record(r) for r in rows]
        finally:
            conn.close()

    def delete(self, memory_id: str) -> bool:
        conn = connect(self.db_path)
        try:
            cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            conn.commit()
            deleted = cur.rowcount > 0
        finally:
            conn.close()
        if deleted and self.index is not None:
            self.index.delete(memory_id)
        return deleted

    def clear(self, user_id: str) -> int:
        ids = [m.id for m in self.list(user_id)]
        conn = connect(self.db_path)
        try:
            cur = conn.execute("DELETE FROM memories WHERE user_id = ?", (user_id,))
            conn.commit()
            n = cur.rowcount
        finally:
            conn.close()
        if self.index is not None:
            for mid in ids:
                self.index.delete(mid)
        return n

    def recall(self, user_id: str, query: str, k: int = 3) -> list[MemoryRecord]:
        owned = self.list(user_id)
        if self.index is None or not owned:
            return owned[:k]
        by_id = {m.id: m for m in owned}
        recalled: list[MemoryRecord] = []
        for mid, _score in self.index.search(query, k * 3):
            rec = by_id.get(mid)
            if rec is not None and rec not in recalled:
                recalled.append(rec)
            if len(recalled) >= k:
                break
        if recalled:
            conn = connect(self.db_path)
            try:
                conn.executemany(
                    "UPDATE memories SET last_used_at = ? WHERE id = ?",
                    [(utc_now(), r.id) for r in recalled],
                )
                conn.commit()
            finally:
                conn.close()
        return recalled

    def store_extraction(self, user_id: str, extraction: MemoryExtraction) -> list[MemoryRecord]:
        existing = {m.content for m in self.list(user_id)}
        stored: list[MemoryRecord] = []
        for fact in extraction.facts:
            if fact.content.strip() in existing:
                continue
            rec = self.add(user_id, fact.content, fact.category, fact.importance)
            if rec is not None:
                stored.append(rec)
                existing.add(rec.content)
        return stored

    @staticmethod
    def _to_record(row) -> MemoryRecord:
        return MemoryRecord(
            id=row["id"],
            user_id=row["user_id"],
            category=row["category"],
            content=row["content"],
            importance=row["importance"],
            created_at=row["created_at"],
            last_used_at=row["last_used_at"],
        )
```

`app/memory/notes.py`:

```python
import uuid
from dataclasses import dataclass
from pathlib import Path

from app.memory.db import connect, init_db, utc_now


@dataclass
class Note:
    id: str
    title: str
    content: str
    tags: list[str]
    created_at: str


class NoteStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        init_db(self.db_path)

    def add(self, title: str, content: str, tags: list[str] | None = None) -> Note:
        note = Note(
            id=uuid.uuid4().hex[:12],
            title=title.strip(),
            content=content.strip(),
            tags=tags or [],
            created_at=utc_now(),
        )
        conn = connect(self.db_path)
        try:
            conn.execute(
                "INSERT INTO notes (id, title, content, tags, created_at) VALUES (?, ?, ?, ?, ?)",
                (note.id, note.title, note.content, ",".join(note.tags), note.created_at),
            )
            conn.commit()
        finally:
            conn.close()
        return note

    def search(self, keyword: str) -> list[Note]:
        like = f"%{keyword.strip()}%"
        conn = connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT * FROM notes WHERE title LIKE ? OR content LIKE ? OR tags LIKE ? ORDER BY created_at DESC",
                (like, like, like),
            ).fetchall()
            return [self._to_note(r) for r in rows]
        finally:
            conn.close()

    def list(self) -> list[Note]:
        conn = connect(self.db_path)
        try:
            rows = conn.execute("SELECT * FROM notes ORDER BY created_at DESC").fetchall()
            return [self._to_note(r) for r in rows]
        finally:
            conn.close()

    def delete(self, note_id: str) -> bool:
        conn = connect(self.db_path)
        try:
            cur = conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()

    @staticmethod
    def _to_note(row) -> Note:
        tags = [t for t in row["tags"].split(",") if t]
        return Note(id=row["id"], title=row["title"], content=row["content"], tags=tags, created_at=row["created_at"])
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv/Scripts/python.exe -m pytest tests/test_long_term.py tests/test_notes.py -v`
Expected: 7 passed。

- [ ] **Step 5: 提交并推送**

```bash
git add app/memory/vector_index.py app/memory/long_term.py app/memory/notes.py tests/test_long_term.py tests/test_notes.py
git commit -m "feat: add long-term memory with semantic recall, vector index and notes store"
git push origin main
```

---

### Task 9: 异常守卫（循环检测 + 引用校验）

**Files:**
- Create: `app/agent/guard.py`
- Test: `tests/test_guard.py`

- [ ] **Step 1: 写失败的测试**

`tests/test_guard.py`:

```python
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv/Scripts/python.exe -m pytest tests/test_guard.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'app.agent.guard'`。

- [ ] **Step 3: 实现 `app/agent/guard.py`**

```python
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from app.ingest.vectorstore import SearchHit

WARN_TOOL_MESSAGE = (
    "⚠️ 检测到重复调用：你已用相同参数多次调用该工具，结果不会改变。"
    "请基于已有结果回答，或换一种方式（如更换检索关键词）。"
)
BLOCK_TOOL_MESSAGE = (
    "⛔ 已达到本轮工具调用次数上限。请立即停止调用工具，仅基于已经获得的工具结果给出最终回答，"
    "并如实说明信息不足之处。"
)


class GuardAction(str, Enum):
    ALLOW = "allow"
    WARN = "warn"
    BLOCK = "block"


@dataclass
class GuardConfig:
    max_tool_calls: int = 8
    max_steps: int = 10
    loop_repeat_threshold: int = 3
    alternate_window: int = 4


@dataclass
class TurnState:
    user_id: str
    session_id: str
    message: str
    retrieved: list[SearchHit] = field(default_factory=list)
    guards: list[str] = field(default_factory=list)

    @property
    def retrieved_refs(self) -> list[str]:
        return [h.ref for h in self.retrieved]


class LoopDetector:
    def __init__(self, repeat_threshold: int = 3, alternate_window: int = 4):
        self.repeat_threshold = repeat_threshold
        self.alternate_window = alternate_window
        self.signatures: list[str] = []

    @classmethod
    def normalize(cls, value: Any) -> Any:
        if isinstance(value, str):
            return " ".join(value.split()).lower()
        if isinstance(value, dict):
            return {k: cls.normalize(v) for k, v in sorted(value.items())}
        if isinstance(value, (list, tuple)):
            return [cls.normalize(v) for v in value]
        return value

    @classmethod
    def signature(cls, name: str, args: dict) -> str:
        return f"{name}:{json.dumps(cls.normalize(args), ensure_ascii=False, sort_keys=True, default=str)}"

    def record(self, name: str, args: dict) -> str | None:
        sig = self.signature(name, args)
        self.signatures.append(sig)
        if self.signatures.count(sig) >= self.repeat_threshold:
            return "repeat"
        w = self.alternate_window
        if w >= 4 and len(self.signatures) >= w:
            last = self.signatures[-w:]
            a, b = last[0], last[1]
            if a != b and all(last[i] == (a if i % 2 == 0 else b) for i in range(w)):
                return "alternate"
        return None


class ToolGuard:
    def __init__(self, config: GuardConfig | None = None, on_event: Callable[[str], None] | None = None):
        self.config = config or GuardConfig()
        self.detector = LoopDetector(self.config.loop_repeat_threshold, self.config.alternate_window)
        self.on_event = on_event or (lambda event: None)
        self.total_calls = 0
        self.blocked = False
        self.history: list[tuple[str, dict, str]] = []

    def before_call(self, name: str, args: dict) -> GuardAction:
        if self.total_calls >= self.config.max_tool_calls:
            self.blocked = True
            self.on_event("guard.max_tool_calls")
            return GuardAction.BLOCK
        self.total_calls += 1
        reason = self.detector.record(name, args)
        if reason:
            self.on_event(f"guard.loop_{reason}")
            return GuardAction.WARN
        return GuardAction.ALLOW


CITATION_RE = re.compile(r"\[来源\s*[:：]\s*([^\[\]#]+?)\s*#\s*(\d+)\s*\]")


@dataclass
class CitationCheck:
    citations: list[str]
    invalid: list[str]


def extract_citations(text: str) -> list[str]:
    return [f"{m.group(1).strip()}#{m.group(2)}" for m in CITATION_RE.finditer(text)]


def check_citations(text: str, valid_refs: set[str]) -> CitationCheck:
    found = extract_citations(text)
    invalid = [c for c in found if c not in valid_refs]
    return CitationCheck(citations=found, invalid=invalid)


def build_evidence_fallback(hits: list[SearchHit]) -> str:
    lines = ["抱歉，我没能给出足够可靠的回答。以下是与你的问题相关的资料片段，供你参考："]
    for h in hits[:3]:
        lines.append(f"- [来源: {h.ref}] {h.content[:200]}")
    lines.append("建议你查看原文，或换一种更具体的问法。")
    return "\n".join(lines)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv/Scripts/python.exe -m pytest tests/test_guard.py -v`
Expected: 6 passed。

- [ ] **Step 5: 提交并推送**

```bash
git add app/agent/guard.py tests/test_guard.py
git commit -m "feat: add loop detection, tool guard and citation validation"
git push origin main
```

---

### Task 10: 提示词模块

**Files:**
- Create: `app/agent/prompts.py`
- Test: `tests/test_prompts.py`

- [ ] **Step 1: 写失败的测试**

`tests/test_prompts.py`:

```python
from app.agent.prompts import (
    AGENT_SYSTEM_PROMPT_V1,
    BASIC_RAG_PROMPT_V1,
    CHITCHAT_SYSTEM_PROMPT_V1,
    GROUNDING_PROMPT_V1,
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv/Scripts/python.exe -m pytest tests/test_prompts.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'app.agent.prompts'`。

- [ ] **Step 3: 实现 `app/agent/prompts.py`**

```python
"""集中管理所有提示词。每段带版本后缀，评测对比时记录所用版本。"""

REFUSAL_TEMPLATE = (
    "抱歉，我在你的知识库中没有找到与这个问题相关的资料，所以无法给出可靠的回答。"
    "你可以换个说法，或先上传/补充相关文档。"
)

ROUTER_PROMPT_V1 = """你是 KnowMate 个人知识库助手的意图路由器。根据用户消息、用户长期记忆和对话上下文，判断本轮意图，输出结构化结果。

意图定义：
- kb_question：知识库/笔记里能找到答案的单一问题（单跳、事实型）
- complex_question：需要拆解成多个子问题、多次检索或综合多份资料才能回答的问题
- note_save：用户要求记录一条笔记/想法/资料
- note_search：用户要求查找自己之前保存的笔记
- memory：用户表达希望助手长期记住的偏好/事实，或询问助手记住了自己什么
- chitchat：寒暄、闲聊、与知识库无关且不需要工具的对话

规则：
1. 复合请求（如"帮我记一下……另外……是什么"）按主要意图处理，并把其余需要检索的部分放进 sub_queries。
2. complex_question 必须给出 2~4 个可独立检索的子问题 sub_queries（先想清楚需要哪些信息，再拆分）。
3. 只有当问题确实需要查阅知识库时才令 needs_kb=true；闲聊、纯笔记和纯记忆操作为 false。
4. 不确定时倾向于 kb_question 且 needs_kb=true（检索无结果时会自动拒答）。

示例：
用户：LangGraph 里的 Checkpointer 是干什么的？
输出：{"intent": "kb_question", "sub_queries": [], "needs_kb": true}

用户：我之前整理的 RAG 评估指标和我最近学的 LangGraph 概念有什么关系？
输出：{"intent": "complex_question", "sub_queries": ["RAG 评估指标有哪些", "LangGraph 的核心概念"], "needs_kb": true}

用户：帮我记一下：周五前把评测集补到 30 条
输出：{"intent": "note_save", "sub_queries": [], "needs_kb": false}

用户：我上周存的那条关于 Docker 的笔记在哪？
输出：{"intent": "note_search", "sub_queries": [], "needs_kb": false}

用户：记住我习惯用表格看对比
输出：{"intent": "memory", "sub_queries": [], "needs_kb": false}

用户：你好呀，今天心情不错
输出：{"intent": "chitchat", "sub_queries": [], "needs_kb": false}
"""

AGENT_SYSTEM_PROMPT_V1 = """你是 KnowMate，用户的个人知识库助手。你可以使用工具检索知识库、管理笔记，以及记住关于用户的长期信息。

## 工具使用规则
1. 回答任何知识库问题前，必须先调用 search_knowledge_base 检索，不要凭记忆回答。
2. 复杂问题先拆成子问题，对每个子问题分别检索，再综合回答。
3. 用户要求"记一下/保存/备忘"时调用 save_note；查找旧笔记调用 search_notes。
4. 用户表达长期偏好、目标、兴趣或重要事实时调用 remember 保存。
5. 不要在参数完全相同的情况下重复调用同一个工具；检索不到时换关键词再试一次，仍无结果就如实说明。
6. 工具返回"无相关结果"时，不要编造答案，直接告诉用户知识库里没有找到相关资料。

## 回答要求
- 只依据工具返回的片段作答，不要编造未出现的事实。
- 每个事实性结论后用 [来源: 文件名#片段号] 标注出处，文件名和片段号必须来自工具返回结果。
- 综合多个来源时分别标注。
- 使用中文回答，简洁清晰。

## 示例
用户：我的笔记里 RAG 的完整流程是什么？
助手：（调用 search_knowledge_base，参数 {"query": "RAG 流程"}）
检索结果包含 [来源: rag-notes.md#0]，助手回答：RAG 包括加载、切分、向量化、检索、生成五个阶段 [来源: rag-notes.md#0]。
"""

CHITCHAT_SYSTEM_PROMPT_V1 = """你是 KnowMate，用户的个人知识库助手。现在用户只是在闲聊或寒暄，不需要检索知识库、不需要调用工具。
请用自然、友好的中文简洁回复；可以自然地结合关于用户的长期记忆，但不要编造知识库内容或声称查过资料。"""

GROUNDING_PROMPT_V1 = """你是事实核查员。请对照下面的"检索证据"检查"回答"中的每一条事实性断言是否被证据支持。

规则：
- 寒暄、建议性表述不算事实断言。
- 带 [来源: ...] 标注的断言必须能在证据中找到对应内容才视为支持。
- 只依据证据判断，不引入你的背景知识。
- 输出结构化结果：supported（全部断言都被支持则为 true）、unsupported_claims（不被支持的断言原文列表）、cited_sources（回答中引用的来源列表）。

## 用户问题
{question}

## 检索证据
{evidence}

## 回答
{answer}
"""

MEMORY_EXTRACT_PROMPT_V1 = """你是用户记忆抽取器。根据本轮用户与助手的对话，抽取值得长期记住的关于用户的信息。

只抽取四类：
- preference：稳定的偏好（回答格式、语言、风格、习惯用的工具）
- interest：持续关注的领域或主题
- goal：明确的目标或计划
- fact：关于用户的稳定事实（身份、正在做的项目等）

不要抽取：一次性的问题内容、助手自己说的话、常识、泛泛而谈的内容、已经有记录的重复信息。
没有值得记的内容时返回空列表 facts=[]。
importance 取 1~5：5=非常影响后续交互的长期偏好，3=一般信息，1~2=可记可不记（低于 2 会被丢弃）。

已有记忆（避免重复）：
{existing}

本轮对话：
用户：{user_message}
助手：{assistant_message}
"""

SUMMARIZE_PROMPT_V1 = """你是会话摘要器。把"已有摘要"和"新增早期对话"合并成一份新的简洁摘要，保留：用户的需求与结论、提及的文档或主题、尚未解决的问题、用户的关注点。
输出结构化结果：summary（不超过 300 字的中文摘要）、open_topics（尚未解决的开放话题列表）。

已有摘要：
{previous_summary}

新增早期对话：
{messages}
"""

BASIC_RAG_PROMPT_V1 = """你是知识库问答助手。只能根据下面提供的资料片段回答用户问题。
- 每个结论后用 [来源: 文件名#片段号] 标注出处。
- 如果资料中没有答案，直接回答"知识库中没有找到相关资料"，不要编造。

资料片段：
{context}
"""


def build_memory_block(memories: list) -> str:
    """把召回的用户长期记忆拼成可注入 system prompt 的文本；无记忆时返回空串。"""
    if not memories:
        return ""
    lines = ["", "", "## 关于用户的长期记忆（自然运用，不要逐条复述）"]
    for m in memories:
        lines.append(f"- [{m.category}] {m.content}")
    return "\n".join(lines)
```

注意：`ROUTER_PROMPT_V1` 含字面 JSON 花括号，因此它是常量字符串，**不要对它调用 `.format()`**（需要拼记忆时在外部用字符串拼接）。

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv/Scripts/python.exe -m pytest tests/test_prompts.py -v`
Expected: 3 passed。

- [ ] **Step 5: 提交并推送**

```bash
git add app/agent/prompts.py tests/test_prompts.py
git commit -m "feat: add versioned prompt templates (few-shot, CoT, structured output)"
git push origin main
```

---

### Task 11: 工具层 tools.py

**Files:**
- Create: `app/agent/tools.py`
- Test: `tests/test_tools.py`

- [ ] **Step 1: 写失败的测试**

`tests/test_tools.py`:

```python
from app.agent.guard import BLOCK_TOOL_MESSAGE, WARN_TOOL_MESSAGE, GuardConfig, ToolGuard, TurnState
from app.agent.tools import build_tools
from app.ingest.vectorstore import DocInfo, SearchHit
from app.memory.long_term import LongTermMemory
from app.memory.notes import NoteStore
from app.observability.tracer import Tracer


class FakeKB:
    def __init__(self, hits=None):
        self.hits = hits or []
        self.docs = []
        self.added_texts = []
        self.search_calls = 0

    def search(self, query, k=4, threshold=0.35):
        self.search_calls += 1
        return list(self.hits)

    def list_docs(self):
        return self.docs

    def ingest_text(self, text, source, doc_id=None):
        self.added_texts.append((source, doc_id))
        return DocInfo(doc_id=doc_id or source, source=source, chunks=1)


def _make(tmp_path, hits=None, guard_config=None):
    kb = FakeKB(hits)
    notes = NoteStore(tmp_path / "m.db")
    memory = LongTermMemory(tmp_path / "m.db", index=None)
    tracer = Tracer(tmp_path / "traces")
    events = []
    guard = ToolGuard(guard_config or GuardConfig(), on_event=events.append)
    turn = TurnState(user_id="u1", session_id="s1", message="q")
    tools = build_tools(user_id="u1", kb=kb, notes=notes, memory=memory, guard=guard,
                        tracer=tracer, turn=turn, retrieval_top_k=4, similarity_threshold=0.35)
    return {t.name: t for t in tools}, turn, kb, notes, memory, guard, events


def test_search_tool_populates_turn_state(tmp_path):
    hits = [SearchHit(content="RAG 五个阶段", source="rag-notes.md", chunk_index=0, score=0.9)]
    tools, turn, kb, *_ = _make(tmp_path, hits=hits)
    assert set(tools) == {"search_knowledge_base", "list_knowledge_base", "save_note", "search_notes", "remember"}
    out = tools["search_knowledge_base"].invoke({"query": "RAG 阶段"})
    assert "rag-notes.md#0" in out and "0.9" in out
    assert turn.retrieved_refs == ["rag-notes.md#0"]


def test_search_tool_empty_returns_no_result_message(tmp_path):
    tools, turn, *_ = _make(tmp_path, hits=[])
    out = tools["search_knowledge_base"].invoke({"query": "不存在"})
    assert "无相关结果" in out
    assert turn.retrieved == []


def test_repeat_call_returns_warn_message_without_executing(tmp_path):
    hits = [SearchHit(content="c", source="a.md", chunk_index=0, score=0.9)]
    tools, turn, kb, *_ = _make(tmp_path, hits=hits, guard_config=GuardConfig(loop_repeat_threshold=2))
    tools["search_knowledge_base"].invoke({"query": "x"})
    out = tools["search_knowledge_base"].invoke({"query": " x "})
    assert out == WARN_TOOL_MESSAGE
    assert kb.search_calls == 1


def test_tool_guard_blocks_after_max_calls(tmp_path):
    hits = [SearchHit(content="c", source="a.md", chunk_index=0, score=0.9)]
    tools, turn, kb, *rest = _make(tmp_path, hits=hits, guard_config=GuardConfig(max_tool_calls=2, loop_repeat_threshold=10))
    events = rest[-1]
    tools["search_knowledge_base"].invoke({"query": "a"})
    tools["search_knowledge_base"].invoke({"query": "b"})
    out = tools["search_knowledge_base"].invoke({"query": "c"})
    assert out == BLOCK_TOOL_MESSAGE
    assert kb.search_calls == 2
    assert "guard.max_tool_calls" in events


def test_save_note_and_remember_write_to_stores(tmp_path):
    tools, turn, kb, notes, memory, *_ = _make(tmp_path)
    out = tools["save_note"].invoke({"title": "周五计划", "content": "补评测集", "tags": ["计划"]})
    assert "已保存" in out
    assert len(notes.search("评测集")) == 1
    assert kb.added_texts[0][0] == "周五计划.md"
    out2 = tools["remember"].invoke({"fact": "用户偏好表格", "category": "preference"})
    assert "已记住" in out2
    assert [m.content for m in memory.list("u1")] == ["用户偏好表格"]


def test_tool_error_is_returned_as_text_and_recorded(tmp_path):
    tools, turn, kb, notes, memory, guard, events = _make(tmp_path, hits=[])
    # 故意传非法类别触发异常
    out = tools["remember"].invoke({"fact": "x", "category": "invalid"})
    assert "执行失败" in out
    assert "tool_error" in events
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv/Scripts/python.exe -m pytest tests/test_tools.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'app.agent.tools'`。

- [ ] **Step 3: 实现 `app/agent/tools.py`**

```python
from __future__ import annotations

import json
from typing import Any, Callable

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from app.agent.guard import BLOCK_TOOL_MESSAGE, WARN_TOOL_MESSAGE, GuardAction, ToolGuard, TurnState
from app.ingest.vectorstore import KnowledgeBase
from app.memory.long_term import VALID_CATEGORIES, LongTermMemory
from app.memory.notes import NoteStore
from app.observability.tracer import Tracer


class SearchKBArgs(BaseModel):
    query: str = Field(description="要检索的问题或关键词，尽量具体")


class ListKBArgs(BaseModel):
    pass


class SaveNoteArgs(BaseModel):
    title: str = Field(description="笔记标题")
    content: str = Field(description="笔记正文")
    tags: list[str] = Field(default_factory=list, description="标签列表，可为空列表")


class SearchNotesArgs(BaseModel):
    keyword: str = Field(description="要在已保存笔记中搜索的关键词")


class RememberArgs(BaseModel):
    fact: str = Field(description="关于用户的、值得长期记住的一条信息")
    category: str = Field(description="类别，只能是 preference / interest / goal / fact 之一")


def _make_tool(
    name: str,
    description: str,
    args_schema: type[BaseModel],
    handler: Callable[..., Any],
    guard: ToolGuard,
    tracer: Tracer,
) -> BaseTool:
    def _run(**kwargs: Any) -> str:
        action = guard.before_call(name, kwargs)
        if action is GuardAction.BLOCK:
            return BLOCK_TOOL_MESSAGE
        if action is GuardAction.WARN:
            return WARN_TOOL_MESSAGE
        with tracer.span("tool", name, input=kwargs) as span:
            try:
                result = handler(**kwargs)
            except Exception as exc:
                span.set_error(str(exc))
                guard.on_event("tool_error")
                return f"工具 {name} 执行失败：{exc}。请检查参数后重试，或换一种方式完成任务。"
            text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            guard.history.append((name, kwargs, text))
            span.set_output({"result": text[:500]})
            span.meta["result_chars"] = len(text)
            return text

    return StructuredTool.from_function(func=_run, name=name, description=description, args_schema=args_schema)


def build_tools(
    *,
    user_id: str,
    kb: KnowledgeBase,
    notes: NoteStore | None,
    memory: LongTermMemory,
    guard: ToolGuard,
    tracer: Tracer,
    turn: TurnState,
    retrieval_top_k: int = 4,
    similarity_threshold: float = 0.35,
) -> list[BaseTool]:
    def search_kb(query: str) -> str:
        with tracer.span("retrieval", "kb_search", input={"query": query}) as rspan:
            hits = kb.search(query, k=retrieval_top_k, threshold=similarity_threshold)
            known = {h.ref for h in turn.retrieved}
            for h in hits:
                if h.ref not in known:
                    turn.retrieved.append(h)
                    known.add(h.ref)
            rspan.set_output({"hits": len(hits), "top_score": round(hits[0].score, 3) if hits else None})
        if not hits:
            return "无相关结果：知识库中没有找到与这个问题相关的资料，请不要编造答案。"
        return json.dumps([h.to_dict() for h in hits], ensure_ascii=False)

    def list_kb() -> str:
        docs = kb.list_docs()
        if not docs:
            return "知识库目前为空。"
        return json.dumps([{"source": d.source, "chunks": d.chunks} for d in docs], ensure_ascii=False)

    def save_note(title: str, content: str, tags: list[str] | None = None) -> str:
        if notes is None:
            raise RuntimeError("笔记功能未初始化")
        note = notes.add(title, content, tags or [])
        kb.ingest_text(content, source=f"{note.title}.md", doc_id=f"note-{note.id}")
        return json.dumps({"note_id": note.id, "message": "笔记已保存，并加入知识库可供以后检索"}, ensure_ascii=False)

    def search_notes(keyword: str) -> str:
        if notes is None:
            return "笔记功能未初始化。"
        found = notes.search(keyword)
        if not found:
            return "没有找到匹配的笔记。"
        return json.dumps(
            [{"id": n.id, "title": n.title, "snippet": n.content[:200], "tags": n.tags} for n in found],
            ensure_ascii=False,
        )

    def remember(fact: str, category: str) -> str:
        if category not in VALID_CATEGORIES:
            raise ValueError("category 必须是 preference / interest / goal / fact 之一")
        rec = memory.add(user_id, fact, category, importance=4)
        return json.dumps({"memory_id": rec.id if rec else None, "message": "已记住这条信息"}, ensure_ascii=False)

    return [
        _make_tool(
            "search_knowledge_base",
            "在用户的知识库中做语义检索，返回相关片段（含来源引用 ref 和相似度分数）。回答知识库问题前必须调用。",
            SearchKBArgs, search_kb, guard, tracer,
        ),
        _make_tool(
            "list_knowledge_base",
            "列出知识库中的所有文档及片段数量。",
            ListKBArgs, list_kb, guard, tracer,
        ),
        _make_tool(
            "save_note",
            "把用户要求记录的笔记保存下来，并自动加入知识库。",
            SaveNoteArgs, save_note, guard, tracer,
        ),
        _make_tool(
            "search_notes",
            "按关键词查找用户之前保存的笔记。",
            SearchNotesArgs, search_notes, guard, tracer,
        ),
        _make_tool(
            "remember",
            "把关于用户的长期信息（偏好、兴趣、目标、事实）写入长期记忆。",
            RememberArgs, remember, guard, tracer,
        ),
    ]
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv/Scripts/python.exe -m pytest tests/test_tools.py -v`
Expected: 6 passed。

- [ ] **Step 5: 提交并推送**

```bash
git add app/agent/tools.py tests/test_tools.py
git commit -m "feat: add guarded LangChain tools (KB search, notes, memory)"
git push origin main
```

---

### Task 12: 观测增强（LLM 回调 + 调用链查看器 + 聚合统计）

**Files:**
- Create: `app/observability/callbacks.py`, `app/observability/viewer.py`
- Test: `tests/test_callbacks.py`, `tests/test_viewer.py`

- [ ] **Step 1: 写失败的测试**

`tests/test_callbacks.py`:

```python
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
```

`tests/test_viewer.py`:

```python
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv/Scripts/python.exe -m pytest tests/test_callbacks.py tests/test_viewer.py -v`
Expected: FAIL，模块不存在。

- [ ] **Step 3: 实现 `app/observability/callbacks.py`**

```python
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
```

- [ ] **Step 4: 实现 `app/observability/viewer.py`**

```python
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from app.observability.tracer import list_traces, load_trace


def render_tree(spans: list[dict]) -> str:
    children: dict[str | None, list[dict]] = {}
    for s in spans:
        children.setdefault(s.get("parent_id"), []).append(s)
    lines: list[str] = []

    def walk(parent_id: str | None, depth: int) -> None:
        for s in children.get(parent_id, []):
            indent = "  " * depth
            bullet = "" if depth == 0 else "├─ "
            out = s.get("output") or {}
            summary = ""
            if isinstance(out, dict) and out:
                summary = " → " + ", ".join(f"{k}={str(v)[:30]}" for k, v in list(out.items())[:3])
            status = " [ERROR]" if s.get("status") == "error" else ""
            lines.append(
                f"{indent}{bullet}{s.get('kind')}:{s.get('name')} ({s.get('duration_ms', 0):.0f}ms){status}{summary}"
            )
            walk(s.get("span_id"), depth + 1)

    walk(None, 0)
    return "\n".join(lines)


def analyze_trace(spans: list[dict], answer: str = "") -> list[str]:
    flags: list[str] = []
    route = next((s for s in spans if s.get("kind") == "route"), None)
    needs_kb = bool((route or {}).get("output", {}).get("needs_kb"))
    tool_names = [s["name"] for s in spans if s.get("kind") == "tool"]
    retrieval_called = any(n == "search_knowledge_base" for n in tool_names)
    if needs_kb and not retrieval_called:
        flags.append("需要检索但未调用 search_knowledge_base")
    for s in spans:
        if s.get("kind") == "guard":
            flags.append(f"触发守卫: {s.get('name')}")
    if any(s.get("kind") == "tool" and s.get("status") == "error" for s in spans):
        flags.append("存在工具执行错误")
    if retrieval_called and answer and "[来源" not in answer:
        flags.append("调用了检索但答案未带来源引用")
    return flags


def aggregate_stats(traces_dir: Path) -> dict:
    files = sorted(Path(traces_dir).rglob("*.json")) if Path(traces_dir).exists() else []
    total = len(files)
    if total == 0:
        return {"traces": 0}
    tool_counts: Counter = Counter()
    durations: list[float] = []
    tool_calls = 0
    errors = 0
    loops = 0
    tokens = 0
    for path in files:
        try:
            spans = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not spans:
            continue
        durations.append(float(spans[0].get("duration_ms", 0)))
        for s in spans:
            if s.get("status") == "error":
                errors += 1
            if s.get("kind") == "tool":
                tool_calls += 1
                tool_counts[s.get("name", "unknown")] += 1
            if s.get("kind") == "guard" and "loop" in str(s.get("name", "")):
                loops += 1
            usage = (s.get("meta") or {}).get("tokens")
            if isinstance(usage, dict):
                tokens += int(usage.get("total_tokens", 0))
    ordered = sorted(durations)
    p95 = ordered[max(0, int(len(ordered) * 0.95) - 1)]
    return {
        "traces": total,
        "avg_duration_ms": round(statistics.mean(durations), 1),
        "p95_duration_ms": round(p95, 1),
        "avg_tool_calls": round(tool_calls / total, 2),
        "tool_counts": dict(tool_counts),
        "error_spans": errors,
        "loop_events": loops,
        "total_tokens": tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.observability.viewer")
    parser.add_argument("--traces-dir", default=None)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--trace", help="查看指定 trace_id 的调用链")
    group.add_argument("--last", action="store_true", help="查看最近一条 trace")
    group.add_argument("--stats", action="store_true", help="输出聚合统计")
    args = parser.parse_args()

    from app.config import get_settings
    traces_dir = Path(args.traces_dir) if args.traces_dir else get_settings().traces_dir

    if args.stats:
        print(json.dumps(aggregate_stats(traces_dir), ensure_ascii=False, indent=2))
        return
    if args.last:
        items = list_traces(traces_dir)
        if not items:
            print("暂无 trace")
            return
        trace_id = items[0]["trace_id"]
    else:
        trace_id = args.trace
    spans = load_trace(traces_dir, trace_id)
    print(f"trace {trace_id}")
    print(render_tree(spans))
    answer = str((spans[0].get("output") or {}).get("text", ""))
    flags = analyze_trace(spans, answer)
    if flags:
        print("\n分析发现：")
        for f in flags:
            print(f"- {f}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: 运行测试确认通过**

Run: `.venv/Scripts/python.exe -m pytest tests/test_callbacks.py tests/test_viewer.py -v`
Expected: 6 passed。

- [ ] **Step 6: 提交并推送**

```bash
git add app/observability/callbacks.py app/observability/viewer.py tests/test_callbacks.py tests/test_viewer.py
git commit -m "feat: add LLM tracing callback, trace viewer and aggregate stats"
git push origin main
```

---

### Task 13: 记忆抽取/摘要 + Basic RAG 基线

**Files:**
- Create: `app/memory/extractor.py`, `app/agent/basic_rag.py`
- Test: `tests/test_extractor.py`, `tests/test_basic_rag.py`

- [ ] **Step 1: 写失败的测试**

`tests/test_extractor.py`:

```python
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


def test_summarize_messages_uses_structured_output():
    expected = SessionSummary(summary="摘要", open_topics=["话题"])
    model = FakeChatModel(expected)
    result = summarize_messages(model, "旧摘要", [{"role": "user", "content": "问题"}, {"role": "assistant", "content": "回答"}])
    assert result == expected
    assert model.schemas[0][0] is SessionSummary
    prompt_text = str(model.llm.calls[0][0].content)
    assert "旧摘要" in prompt_text and "用户：问题" in prompt_text
```

`tests/test_basic_rag.py`:

```python
from types import SimpleNamespace

from app.agent.basic_rag import run_basic_rag
from app.agent.prompts import REFUSAL_TEMPLATE
from app.ingest.vectorstore import SearchHit


class FakeKB:
    def __init__(self, hits):
        self.hits = hits
        self.queries = []

    def search(self, query, k=4, threshold=0.35):
        self.queries.append(query)
        return list(self.hits)


class FakeModel:
    def __init__(self, content):
        self.content = content
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content=self.content)


def test_basic_rag_answers_with_citations():
    hits = [SearchHit(content="RAG 有五个阶段", source="rag-notes.md", chunk_index=0, score=0.9)]
    kb = FakeKB(hits)
    model = FakeModel("RAG 有五个阶段 [来源: rag-notes.md#0]")
    result = run_basic_rag("RAG 有哪些阶段", kb, model)
    assert result.retrieved_refs == ["rag-notes.md#0"]
    assert result.citations == ["rag-notes.md#0"]
    system_text = str(model.calls[0][0].content)
    assert "RAG 有五个阶段" in system_text and "[来源: rag-notes.md#0]" in system_text


def test_basic_rag_refuses_when_no_hits():
    model = FakeModel("不该被调用")
    result = run_basic_rag("库里没有的问题", FakeKB([]), model)
    assert result.answer == REFUSAL_TEMPLATE
    assert result.retrieved_refs == []
    assert model.calls == []
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv/Scripts/python.exe -m pytest tests/test_extractor.py tests/test_basic_rag.py -v`
Expected: FAIL，模块不存在。

- [ ] **Step 3: 实现 `app/memory/extractor.py`**

```python
from __future__ import annotations

from typing import Any

from langchain_core.messages import SystemMessage

from app.agent.prompts import MEMORY_EXTRACT_PROMPT_V1, SUMMARIZE_PROMPT_V1
from app.agent.schemas import MemoryExtraction, SessionSummary


def extract_memories(
    chat_model: Any,
    user_message: str,
    assistant_message: str,
    existing: list[str],
) -> MemoryExtraction:
    existing_text = "\n".join(f"- {x}" for x in existing) or "（暂无）"
    prompt = MEMORY_EXTRACT_PROMPT_V1.format(
        existing=existing_text, user_message=user_message, assistant_message=assistant_message
    )
    llm = chat_model.with_structured_output(MemoryExtraction, method="function_calling")
    return llm.invoke([SystemMessage(content=prompt)])


def summarize_messages(chat_model: Any, previous_summary: str, messages: list[dict]) -> SessionSummary:
    convo = "\n".join(
        f"{'用户' if m['role'] == 'user' else '助手'}：{m['content']}" for m in messages
    )
    prompt = SUMMARIZE_PROMPT_V1.format(previous_summary=previous_summary or "（暂无）", messages=convo)
    llm = chat_model.with_structured_output(SessionSummary, method="function_calling")
    return llm.invoke([SystemMessage(content=prompt)])
```

- [ ] **Step 4: 实现 `app/agent/basic_rag.py`**

```python
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.guard import extract_citations
from app.agent.prompts import BASIC_RAG_PROMPT_V1, REFUSAL_TEMPLATE
from app.ingest.vectorstore import KnowledgeBase, SearchHit


@dataclass
class BasicRAGResult:
    answer: str
    citations: list[str] = field(default_factory=list)
    retrieved_refs: list[str] = field(default_factory=list)


def run_basic_rag(
    question: str,
    kb: KnowledgeBase,
    chat_model: Any,
    top_k: int = 4,
    threshold: float = 0.35,
) -> BasicRAGResult:
    """基线：裸 RAG，无 Agent、无守卫、无记忆。"""
    hits: list[SearchHit] = kb.search(question, k=top_k, threshold=threshold)
    if not hits:
        return BasicRAGResult(answer=REFUSAL_TEMPLATE, retrieved_refs=[])
    context = "\n\n".join(f"[来源: {h.ref}]\n{h.content}" for h in hits)
    response = chat_model.invoke([
        SystemMessage(content=BASIC_RAG_PROMPT_V1.format(context=context)),
        HumanMessage(content=question),
    ])
    answer = str(response.content)
    return BasicRAGResult(
        answer=answer,
        citations=extract_citations(answer),
        retrieved_refs=[h.ref for h in hits],
    )
```

- [ ] **Step 5: 运行测试确认通过**

Run: `.venv/Scripts/python.exe -m pytest tests/test_extractor.py tests/test_basic_rag.py -v`
Expected: 4 passed。

- [ ] **Step 6: 提交并推送**

```bash
git add app/memory/extractor.py app/agent/basic_rag.py tests/test_extractor.py tests/test_basic_rag.py
git commit -m "feat: add memory extraction/summarization helpers and basic RAG baseline"
git push origin main
```

---

### Task 14: KnowMateAgent.run_turn 主流程

**Files:**
- Create: `app/agent/agent.py`
- Test: `tests/test_agent.py`

- [ ] **Step 1: 写失败的测试**

`tests/test_agent.py`:

```python
from langchain_core.messages import AIMessage

from app.agent.agent import REFUSAL_TEMPLATE, KnowMateAgent
from app.agent.guard import GuardConfig  # noqa: F401  (确保导入路径可用)
from app.agent.schemas import GroundingResult, MemoryExtraction, MemoryFact, RouteDecision, SessionSummary
from app.config import Settings
from app.ingest.vectorstore import SearchHit
from app.memory.long_term import LongTermMemory
from app.memory.notes import NoteStore
from app.memory.short_term import ShortTermMemory
from app.observability.tracer import Tracer, load_trace


class FakeKB:
    def __init__(self, hits):
        self.hits = hits

    def search(self, query, k=4, threshold=0.35):
        return list(self.hits)

    def list_docs(self):
        return []

    def ingest_text(self, *args, **kwargs):
        return None


class FakeAgent:
    def __init__(self, tools, answer, call_tool):
        self.tools = {t.name: t for t in tools}
        self.answer = answer
        self.call_tool = call_tool

    def invoke(self, payload, config=None):
        if self.call_tool:
            name, args = self.call_tool
            self.tools[name].invoke(args)
        return {"messages": [AIMessage(content=self.answer)]}


def make_agent(tmp_path, hits=None, answer="答案 [来源: rag-notes.md#0]", call_tool=("search_knowledge_base", {"query": "RAG"})):
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        chroma_dir=tmp_path / "chroma",
        db_path=tmp_path / "m.db",
        traces_dir=tmp_path / "traces",
    )
    tracer = Tracer(tmp_path / "traces")
    kb = FakeKB(hits if hits is not None else [SearchHit(content="RAG 五阶段", source="rag-notes.md", chunk_index=0, score=0.9)])
    memory = LongTermMemory(tmp_path / "m.db", index=None)
    short_term = ShortTermMemory(tmp_path / "m.db", window=6)
    notes = NoteStore(tmp_path / "m.db")

    def factory(tools, system_prompt):
        return FakeAgent(tools, answer, call_tool)

    agent = KnowMateAgent(
        settings=settings, chat_model=object(), kb=kb, memory=memory,
        short_term=short_term, tracer=tracer, notes=notes, agent_factory=factory,
    )
    # 替换所有 LLM 辅助方法，离线测试
    agent._route = lambda message, memory_block: RouteDecision(intent="kb_question", needs_kb=True)
    agent._ground = lambda question, answer, hits: GroundingResult(supported=True)
    agent._extract_memories = lambda u, a, existing: MemoryExtraction()
    agent._summarize = lambda prev, msgs: SessionSummary(summary="")
    agent._chitchat = lambda message, memory_block, history: "你好呀！"
    return agent


def test_kb_question_with_retrieval_and_supported_grounding(tmp_path):
    agent = make_agent(tmp_path)
    result = agent.run_turn("u1", "s1", "RAG 有哪些阶段？")
    assert result.intent == "kb_question"
    assert result.citations == ["rag-notes.md#0"]
    assert result.retrieved_refs == ["rag-notes.md#0"]
    assert result.tool_names == ["search_knowledge_base"]
    assert result.trace_id
    spans = load_trace(tmp_path / "traces", result.trace_id)
    assert spans[0]["kind"] == "turn"
    kinds = {s["kind"] for s in spans}
    assert "tool" in kinds and "retrieval" in kinds
    assert not any("fallback_refusal" in g for g in result.guards_triggered)


def test_kb_question_without_retrieval_returns_refusal(tmp_path):
    agent = make_agent(tmp_path, answer="这是模型编的答案", call_tool=None)
    result = agent.run_turn("u1", "s1", "库里没有的问题")
    assert result.answer == REFUSAL_TEMPLATE
    assert "guard.fallback_refusal" in result.guards_triggered
    assert result.citations == []


def test_grounding_failure_triggers_retry_then_fallback(tmp_path):
    agent = make_agent(tmp_path, answer="不带证据的说法")
    agent._ground = lambda q, a, hits: GroundingResult(supported=False, unsupported_claims=["不带证据的说法"])
    calls = {"n": 0}

    def fake_regen(*args, **kwargs):
        calls["n"] += 1
        return "仍然不支持"

    agent._regenerate = fake_regen
    result = agent.run_turn("u1", "s1", "RAG 有哪些阶段？")
    assert calls["n"] == 1
    assert "guard.grounding_failed" in result.guards_triggered
    assert "guard.fallback_refusal" in result.guards_triggered
    assert "资料片段" in result.answer


def test_grounding_disabled_skips_check(tmp_path):
    agent = make_agent(tmp_path, answer="无引用回答")
    agent.settings = agent.settings.model_copy(update={"grounding_enabled": False})
    agent._ground = lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not be called"))
    result = agent.run_turn("u1", "s1", "RAG 有哪些阶段？")
    assert result.answer == "无引用回答"


def test_chitchat_skips_tools(tmp_path):
    agent = make_agent(tmp_path)
    agent._route = lambda message, memory_block: RouteDecision(intent="chitchat", needs_kb=False)
    result = agent.run_turn("u1", "s1", "你好")
    assert result.answer == "你好呀！"
    assert result.tool_names == []


def test_memory_extraction_is_stored(tmp_path):
    agent = make_agent(tmp_path)
    agent._extract_memories = lambda u, a, existing: MemoryExtraction(
        facts=[MemoryFact(content="用户偏好表格对比", category="preference", importance=4)]
    )
    agent.run_turn("u1", "s1", "RAG 有哪些阶段？")
    assert [m.content for m in agent.memory.list("u1")] == ["用户偏好表格对比"]


def test_messages_written_to_short_term(tmp_path):
    agent = make_agent(tmp_path)
    agent.run_turn("u1", "s1", "RAG 有哪些阶段？")
    msgs = agent.short_term.recent_messages("s1")
    assert [m["role"] for m in msgs] == ["user", "assistant"]
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv/Scripts/python.exe -m pytest tests/test_agent.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'app.agent.agent'`。

- [ ] **Step 3: 实现 `app/agent/agent.py`**

```python
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agent.guard import (
    GuardConfig,
    ToolGuard,
    TurnState,
    build_evidence_fallback,
    check_citations,
    extract_citations,
)
from app.agent.prompts import (
    AGENT_SYSTEM_PROMPT_V1,
    CHITCHAT_SYSTEM_PROMPT_V1,
    GROUNDING_PROMPT_V1,
    REFUSAL_TEMPLATE,
    ROUTER_PROMPT_V1,
    build_memory_block,
)
from app.agent.schemas import GroundingResult, MemoryExtraction, RouteDecision, SessionSummary
from app.agent.tools import build_tools
from app.config import Settings
from app.ingest.vectorstore import KnowledgeBase, SearchHit
from app.memory.extractor import extract_memories, summarize_messages
from app.memory.long_term import LongTermMemory
from app.memory.notes import NoteStore
from app.memory.short_term import ShortTermMemory
from app.observability.callbacks import TracerCallbackHandler
from app.observability.tracer import Tracer

__all__ = ["KnowMateAgent", "TurnResult", "REFUSAL_TEMPLATE"]

KB_INTENTS = {"kb_question", "complex_question"}


@dataclass
class TurnResult:
    answer: str
    citations: list[str] = field(default_factory=list)
    trace_id: str = ""
    guards_triggered: list[str] = field(default_factory=list)
    intent: str = ""
    tool_calls: int = 0
    tool_names: list[str] = field(default_factory=list)
    retrieved_refs: list[str] = field(default_factory=list)
    valid_refs: list[str] = field(default_factory=list)


class KnowMateAgent:
    def __init__(
        self,
        *,
        settings: Settings,
        chat_model: Any,
        kb: KnowledgeBase,
        memory: LongTermMemory,
        short_term: ShortTermMemory,
        tracer: Tracer,
        notes: NoteStore | None = None,
        agent_factory: Callable[[list, str], Any] | None = None,
    ):
        self.settings = settings
        self.chat_model = chat_model
        self.kb = kb
        self.memory = memory
        self.short_term = short_term
        self.tracer = tracer
        self.notes = notes
        self._agent_factory = agent_factory or self._default_agent_factory

    # ---------- 默认 Agent 工厂 ----------
    def _default_agent_factory(self, tools: list, system_prompt: str) -> Any:
        from langchain.agents import create_agent
        return create_agent(model=self.chat_model, tools=tools, system_prompt=system_prompt)

    # ---------- LLM 辅助方法（单测可替换） ----------
    def _invoke_structured(self, schema, messages):
        """结构化输出调用；解析/校验失败时重试 1 次，仍失败则抛给调用方兜底。"""
        llm = self.chat_model.with_structured_output(schema, method="function_calling")
        try:
            return llm.invoke(messages)
        except Exception:
            return llm.invoke(messages)

    def _route(self, message: str, memory_block: str) -> RouteDecision:
        with self.tracer.span("route", "route_query", input={"message": message}) as span:
            content = f"{memory_block}\n\n用户消息：{message}" if memory_block else f"用户消息：{message}"
            try:
                decision = self._invoke_structured(
                    RouteDecision, [SystemMessage(content=ROUTER_PROMPT_V1), HumanMessage(content=content)]
                )
            except Exception as exc:
                span.set_error(str(exc))
                return RouteDecision(intent="kb_question", needs_kb=True)
            span.set_output(decision.model_dump())
            return decision

    def _ground(self, question: str, answer: str, hits: list[SearchHit]) -> GroundingResult:
        evidence = "\n\n".join(f"[来源: {h.ref}]\n{h.content}" for h in hits)
        prompt = GROUNDING_PROMPT_V1.format(question=question, evidence=evidence, answer=answer)
        with self.tracer.span("guard", "grounding_check", input={"answer_chars": len(answer)}) as span:
            try:
                result = self._invoke_structured(GroundingResult, [SystemMessage(content=prompt)])
            except Exception as exc:
                span.set_error(str(exc))
                return GroundingResult(supported=True)
            span.set_output(result.model_dump())
            return result

    def _regenerate(self, question: str, bad_answer: str, unsupported: list[str],
                    hits: list[SearchHit], memory_block: str) -> str:
        evidence = "\n\n".join(f"[来源: {h.ref}]\n{h.content}" for h in hits)
        system = AGENT_SYSTEM_PROMPT_V1 + memory_block + (
            "\n\n## 修正要求\n你上一次的回答包含证据不支持的断言：\n- "
            + "\n- ".join(unsupported or ["（未指明）"])
            + "\n请严格只依据下面的检索证据重新回答，每个事实性结论后用 [来源: 文件名#片段号] 标注；证据不足时直接说明无法确定。"
            + "\n\n## 检索证据\n" + evidence
        )
        with self.tracer.span("llm", "regenerate") as span:
            resp = self.chat_model.invoke([
                SystemMessage(content=system),
                HumanMessage(content=f"用户问题：{question}\n上一次回答：{bad_answer}"),
            ])
            text = self._message_text(resp)
            span.set_output({"content": text[:1000]})
            return text

    def _chitchat(self, message: str, memory_block: str, history: list) -> str:
        with self.tracer.span("llm", "chitchat") as span:
            resp = self.chat_model.invoke([
                SystemMessage(content=CHITCHAT_SYSTEM_PROMPT_V1 + memory_block),
                *history,
                HumanMessage(content=message),
            ])
            text = self._message_text(resp)
            span.set_output({"content": text[:1000]})
            return text

    def _summarize(self, previous_summary: str, messages: list[dict]) -> SessionSummary:
        with self.tracer.span("summary", "summarize_session") as span:
            result = summarize_messages(self.chat_model, previous_summary, messages)
            span.set_output(result.model_dump())
            return result

    def _extract_memories(self, user_message: str, assistant_message: str, existing: list[str]) -> MemoryExtraction:
        with self.tracer.span("memory_extract", "extract_memories") as span:
            try:
                result = extract_memories(self.chat_model, user_message, assistant_message, existing)
            except Exception as exc:
                span.set_error(str(exc))
                return MemoryExtraction()
            span.set_output({"facts": [f.model_dump() for f in result.facts]})
            return result

    def _final_fallback(self, message: str, guard: ToolGuard, memory_block: str) -> str:
        if not guard.history:
            return "抱歉，我在尝试调用工具时达到步数上限，暂时无法完成回答。请换个更具体的问题再试一次。"
        evidence = "\n\n".join(f"[{name} 结果] {text[:1000]}" for name, _args, text in guard.history[-5:])
        prompt = (
            "你之前的工具调用步骤已达到上限。请仅基于以下已经获得的工具结果回答用户问题，不要编造，"
            "并在引用知识库片段时使用 [来源: 文件名#片段号] 格式；信息不足时如实说明。\n\n" + evidence
        )
        try:
            with self.tracer.span("llm", "stop_fallback"):
                resp = self.chat_model.invoke([
                    SystemMessage(content=prompt + memory_block),
                    HumanMessage(content=message),
                ])
                return self._message_text(resp)
        except Exception:
            return f"已达到本轮工具调用上限，以下是已收集到的信息：\n\n{evidence}"

    # ---------- 文本与历史 ----------
    @staticmethod
    def _message_text(msg: Any) -> str:
        content = getattr(msg, "content", "")
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif isinstance(item, str):
                    parts.append(item)
            return "".join(parts)
        return str(content)

    def _load_history(self, session_id: str) -> list:
        messages: list = []
        summary = self.short_term.get_summary(session_id)
        if summary:
            messages.append(SystemMessage(content=f"之前会话的摘要：\n{summary}"))
        for m in self.short_term.recent_messages(session_id):
            if m["role"] == "user":
                messages.append(HumanMessage(content=m["content"]))
            else:
                messages.append(AIMessage(content=m["content"]))
        return messages

    def _extract_final_answer(self, result: dict) -> str:
        messages = result.get("messages", [])
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
                text = self._message_text(msg)
                if text.strip():
                    return text
        if messages:
            return self._message_text(messages[-1])
        return ""

    def _on_guard_event(self, turn: TurnState, event: str) -> None:
        turn.guards.append(event)
        self.tracer.record_span("guard", event)

    # ---------- 答案校验 ----------
    def _finalize_answer(self, turn: TurnState, decision: RouteDecision, answer: str, memory_block: str) -> str:
        if decision.intent not in KB_INTENTS:
            return answer
        if not turn.retrieved:
            turn.guards.append("guard.fallback_refusal")
            self.tracer.record_span("guard", "guard.fallback_refusal")
            return REFUSAL_TEMPLATE
        if not self.settings.grounding_enabled:
            return answer
        valid_refs = {h.ref for h in turn.retrieved}
        check = check_citations(answer, valid_refs)
        if check.invalid:
            turn.guards.append("guard.invalid_citation")
            self.tracer.record_span("guard", "guard.invalid_citation")
        result = self._ground(turn.message, answer, turn.retrieved)
        current = answer
        if not result.supported:
            turn.guards.append("guard.grounding_failed")
            self.tracer.record_span("guard", "guard.grounding_failed")
            retries_left = self.settings.grounding_retry
            while retries_left > 0 and not result.supported:
                retries_left -= 1
                try:
                    current = self._regenerate(
                        turn.message, current, result.unsupported_claims, turn.retrieved, memory_block
                    )
                    result = self._ground(turn.message, current, turn.retrieved)
                except Exception:
                    break
        if result.supported:
            return current
        turn.guards.append("guard.fallback_refusal")
        self.tracer.record_span("guard", "guard.fallback_refusal")
        return build_evidence_fallback(turn.retrieved)

    # ---------- 主流程 ----------
    def run_turn(self, user_id: str, session_id: str, message: str) -> TurnResult:
        from langgraph.errors import GraphRecursionError

        with self.tracer.start_trace(
            "turn", input={"message": message, "user_id": user_id, "session_id": session_id}
        ) as trace:
            turn = TurnState(user_id=user_id, session_id=session_id, message=message)
            guard: ToolGuard | None = None

            self.short_term.ensure_session(session_id, user_id)
            history = self._load_history(session_id)
            recalled = self.memory.recall(user_id, message, k=self.settings.memory_top_k)
            memory_block = build_memory_block(recalled)
            decision = self._route(message, memory_block)

            if decision.intent == "chitchat":
                answer = self._chitchat(message, memory_block, history)
            else:
                guard = ToolGuard(
                    GuardConfig(
                        max_tool_calls=self.settings.max_tool_calls,
                        max_steps=self.settings.max_steps,
                        loop_repeat_threshold=self.settings.loop_repeat_threshold,
                        alternate_window=self.settings.alternate_window,
                    ),
                    on_event=lambda event: self._on_guard_event(turn, event),
                )
                tools = build_tools(
                    user_id=user_id, kb=self.kb, notes=self.notes, memory=self.memory,
                    guard=guard, tracer=self.tracer, turn=turn,
                    retrieval_top_k=self.settings.retrieval_top_k,
                    similarity_threshold=self.settings.similarity_threshold,
                )
                system_prompt = AGENT_SYSTEM_PROMPT_V1 + memory_block
                if decision.sub_queries:
                    system_prompt += (
                        "\n\n## 参考拆解的子问题（请逐一检索并综合回答）\n"
                        + "\n".join(f"- {q}" for q in decision.sub_queries)
                    )
                agent = self._agent_factory(tools, system_prompt)
                payload = {"messages": [*history, HumanMessage(content=message)]}
                config = {
                    "recursion_limit": self.settings.max_steps,
                    "callbacks": [TracerCallbackHandler(self.tracer)],
                }
                try:
                    with self.tracer.span("agent", "agent_loop") as aspan:
                        result = agent.invoke(payload, config=config)
                        aspan.set_output({"messages": len(result.get("messages", []))})
                    answer = self._extract_final_answer(result)
                except GraphRecursionError:
                    turn.guards.append("guard.max_steps")
                    self.tracer.record_span("guard", "guard.max_steps")
                    answer = self._final_fallback(message, guard, memory_block)
                answer = self._finalize_answer(turn, decision, answer, memory_block)

            self.short_term.add_message(session_id, "user", message)
            self.short_term.add_message(session_id, "assistant", answer)
            try:
                self.short_term.maybe_summarize(session_id, self._summarize)
            except Exception:
                pass
            try:
                existing = [m.content for m in self.memory.list(user_id)]
                extraction = self._extract_memories(message, answer, existing)
                self.memory.store_extraction(user_id, extraction)
            except Exception:
                pass

            return TurnResult(
                answer=answer,
                citations=extract_citations(answer),
                trace_id=trace.trace_id,
                guards_triggered=list(turn.guards),
                intent=decision.intent,
                tool_calls=guard.total_calls if guard else 0,
                tool_names=[name for name, _args, _res in guard.history] if guard else [],
                retrieved_refs=turn.retrieved_refs,
                valid_refs=[h.ref for h in turn.retrieved],
            )
```

注意：`tests/test_agent.py` 顶部 `from app.agent.guard import GuardConfig` 仅用于确保导入路径可用，可保留或删除。

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv/Scripts/python.exe -m pytest tests/test_agent.py -v`
Expected: 7 passed。

- [ ] **Step 5: 运行全部单测**

Run: `.venv/Scripts/python.exe -m pytest -q`
Expected: 全部 passed，0 failed。

- [ ] **Step 6: 提交并推送**

```bash
git add app/agent/agent.py tests/test_agent.py
git commit -m "feat: implement KnowMateAgent.run_turn workflow with guards, memory and tracing"
git push origin main
```

---

### Task 15: runtime 装配、CLI 对话与真实集成冒烟

**Files:**
- Create: `app/runtime.py`, `app/cli.py`
- Test: `tests/test_runtime.py`, `tests/test_integration_smoke.py`

- [ ] **Step 1: 写失败的测试**

`tests/test_runtime.py`（离线：验证装配出的对象类型齐全）：

```python
from app.config import Settings
from app.runtime import build_runtime


def test_build_runtime_wires_all_components(tmp_path, fake_embeddings, monkeypatch):
    monkeypatch.setattr("app.runtime.get_embeddings", lambda settings: fake_embeddings)
    settings = Settings(
        _env_file=None, deepseek_api_key="test-key", siliconflow_api_key="test-key",
        data_dir=tmp_path, chroma_dir=tmp_path / "chroma",
        db_path=tmp_path / "m.db", traces_dir=tmp_path / "traces",
    )
    rt = build_runtime(settings)
    assert rt.agent.kb is rt.kb
    assert rt.agent.memory is rt.memory
    assert rt.agent.short_term is rt.short_term
    assert rt.agent.tracer is rt.tracer
    assert rt.settings is settings
    assert (tmp_path / "chroma").exists()
```

`tests/test_integration_smoke.py`（真实调 API，默认被 pytest.ini 跳过）：

```python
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv/Scripts/python.exe -m pytest tests/test_runtime.py tests/test_integration_smoke.py -v`
Expected: `test_runtime.py` FAIL（模块不存在）；integration 用例被 deselect。

- [ ] **Step 3: 实现 `app/runtime.py`**

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.agent.agent import KnowMateAgent
from app.config import Settings, get_settings
from app.ingest.vectorstore import (
    KNOWLEDGE_COLLECTION,
    MEMORY_COLLECTION,
    KnowledgeBase,
    get_vectorstore,
)
from app.llm import get_chat_model, get_embeddings
from app.memory.long_term import LongTermMemory
from app.memory.notes import NoteStore
from app.memory.short_term import ShortTermMemory
from app.memory.vector_index import ChromaMemoryIndex
from app.observability.tracer import Tracer


@dataclass
class Runtime:
    settings: Settings
    chat_model: Any
    kb: KnowledgeBase
    memory: LongTermMemory
    short_term: ShortTermMemory
    notes: NoteStore
    tracer: Tracer
    agent: KnowMateAgent


def build_runtime(settings: Settings | None = None, agent_factory=None) -> Runtime:
    settings = settings or get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    chat_model = get_chat_model(settings)
    embeddings = get_embeddings(settings)
    kb_vs = get_vectorstore(KNOWLEDGE_COLLECTION, embeddings, settings.chroma_dir)
    mem_vs = get_vectorstore(MEMORY_COLLECTION, embeddings, settings.chroma_dir)
    kb = KnowledgeBase(kb_vs, settings.chunk_size, settings.chunk_overlap)
    memory = LongTermMemory(settings.db_path, ChromaMemoryIndex(mem_vs), settings.memory_min_importance)
    short_term = ShortTermMemory(settings.db_path, settings.short_term_window)
    notes = NoteStore(settings.db_path)
    tracer = Tracer(settings.traces_dir)
    agent = KnowMateAgent(
        settings=settings, chat_model=chat_model, kb=kb, memory=memory,
        short_term=short_term, tracer=tracer, notes=notes, agent_factory=agent_factory,
    )
    return Runtime(
        settings=settings, chat_model=chat_model, kb=kb, memory=memory,
        short_term=short_term, notes=notes, tracer=tracer, agent=agent,
    )
```

- [ ] **Step 4: 实现 `app/cli.py`**

```python
import argparse

from app.runtime import build_runtime


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    parser.add_argument("--user", default="default")
    parser.add_argument("--session", default="cli")
    args = parser.parse_args()
    rt = build_runtime()
    print("KnowMate CLI — 输入 exit 退出")
    while True:
        try:
            msg = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg:
            continue
        if msg in {"exit", "quit"}:
            break
        res = rt.agent.run_turn(args.user, args.session, msg)
        print(f"知伴> {res.answer}\n")
        print(f"  [trace={res.trace_id} intent={res.intent} tools={res.tool_names} guards={res.guards_triggered}]\n")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: 运行离线测试确认通过**

Run: `.venv/Scripts/python.exe -m pytest tests/test_runtime.py -v`
Expected: 1 passed（integration 用例被 deselect）。

- [ ] **Step 6: 真实集成冒烟**

先确保示例知识库已入库（Task 6 的 `ingest sample_docs`）。Run:

```bash
.venv/Scripts/python.exe -m pytest tests/test_integration_smoke.py -m integration -v
```
Expected: 2 passed。若 `test_kb_question_smoke` 失败，用 `python -m app.observability.viewer --last` 查看调用链定位（意图路由错误 / 工具未调用 / 检索无结果 / grounding 失败），记录到 `docs/bad_cases.md` 草稿并修复后重跑。

- [ ] **Step 7: 手动 CLI 对话体验**

Run: `.venv/Scripts/python.exe -m app.cli`
依次输入：
1. `RAG 包含哪几个阶段？` → 期望带 `[来源: rag-notes.md#…]` 引用
2. `记住我习惯用表格对比数据` → 期望调用 `remember` 工具，`tools=['remember']`
3. `再问一次：RAG 包含哪几个阶段？` → 期望正常回答且不重复调用无意义工具
输入 `exit` 退出。再运行：
```bash
.venv/Scripts/python.exe -m app.observability.viewer --last
.venv/Scripts/python.exe -m app.observability.viewer --stats
```
Expected: 能看到树形调用链（turn → route → agent → llm/tool/retrieval → guard → memory_extract）和聚合统计。

- [ ] **Step 8: 运行全量离线单测并提交推送**

Run: `.venv/Scripts/python.exe -m pytest -q`
Expected: 全部 passed。

```bash
git add app/runtime.py app/cli.py tests/test_runtime.py tests/test_integration_smoke.py
git commit -m "feat: wire runtime, add CLI chat and integration smoke tests"
git push origin main
```

---

## Phase 1 完成标准

- `.venv/Scripts/python.exe -m pytest -q` 全绿（integration 默认跳过）。
- `.venv/Scripts/python.exe -m app.cli` 能完成：带引用问答、长期记忆写入、trace 可查看。
- `python -m app.observability.viewer --last` 能看到完整调用链树。
- 所有改动已推送到 `origin/main`。

下一份计划：`docs/superpowers/plans/2026-12-23-knowmate-phase2-eval-delivery.md`（评测体系、API、Streamlit 界面、Docker、README 与 bad case 文档）。
