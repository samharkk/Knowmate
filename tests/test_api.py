from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.agent.agent import TurnResult
from app.api import main
from app.config import Settings
from app.ingest.vectorstore import DocInfo
from app.memory.long_term import LongTermMemory
from app.observability.tracer import Tracer


class FakeAgent:
    def run_turn(self, user_id, session_id, message):
        return TurnResult(
            answer=f"echo:{message} [来源: a.md#0]", citations=["a.md#0"],
            trace_id="t1", guards_triggered=[], intent="kb_question",
            tool_names=["search_knowledge_base"],
        )


class FakeKB:
    def ingest_file(self, path):
        return DocInfo(doc_id="d1", source=path.name, chunks=2)

    def list_docs(self):
        return [DocInfo(doc_id="d1", source="a.md", chunks=2)]

    def delete_doc(self, doc_id):
        pass


def _fake_runtime(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path, db_path=tmp_path / "m.db", traces_dir=tmp_path / "traces")
    tracer = Tracer(tmp_path / "traces")
    with tracer.start_trace("turn") as trace:
        trace.spans[0]["output"] = {"text": "hello"}
    return SimpleNamespace(
        settings=settings, agent=FakeAgent(), kb=FakeKB(),
        memory=LongTermMemory(tmp_path / "m.db", index=None), tracer=tracer,
    )


def test_health_and_chat(monkeypatch, tmp_path):
    rt = _fake_runtime(tmp_path)
    monkeypatch.setattr(main, "get_runtime", lambda: rt)
    client = TestClient(main.app)
    assert client.get("/health").json() == {"status": "ok"}
    r = client.post("/chat", json={"message": "hello"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"].startswith("echo:hello")
    assert body["trace_id"] == "t1"
    assert body["tool_names"] == ["search_knowledge_base"]


def test_ingest_upload(monkeypatch, tmp_path):
    rt = _fake_runtime(tmp_path)
    monkeypatch.setattr(main, "get_runtime", lambda: rt)
    client = TestClient(main.app)
    r = client.post("/ingest", files={"file": ("a.md", b"# hi", "text/markdown")})
    assert r.status_code == 200
    assert r.json() == {"doc_id": "d1", "source": "a.md", "chunks": 2}
    r2 = client.post("/ingest", files={"file": ("bad.exe", b"x", "application/octet-stream")})
    assert r2.status_code == 400


def test_memories_crud_and_traces(monkeypatch, tmp_path):
    rt = _fake_runtime(tmp_path)
    monkeypatch.setattr(main, "get_runtime", lambda: rt)
    client = TestClient(main.app)
    r = client.post("/memories", json={"content": "用户偏好表格", "category": "preference", "importance": 4})
    assert r.status_code == 200
    mid = r.json()["id"]
    assert [m["content"] for m in client.get("/memories").json()] == ["用户偏好表格"]
    assert client.delete(f"/memories/{mid}").status_code == 200
    assert client.delete(f"/memories/{mid}").status_code == 404
    assert client.get("/memories").json() == []

    traces = client.get("/traces").json()
    assert len(traces) == 1
    assert client.get(f"/traces/{traces[0]['trace_id']}").status_code == 200
    assert client.get("/traces/not-exist").status_code == 404
    stats = client.get("/traces/stats").json()
    assert stats["traces"] == 1
