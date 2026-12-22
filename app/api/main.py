from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.ingest.loaders import SUPPORTED_SUFFIXES
from app.observability.tracer import list_traces, load_trace
from app.observability.viewer import aggregate_stats
from app.runtime import Runtime, build_runtime

app = FastAPI(title="KnowMate API", version="0.1.0")

_runtime: Runtime | None = None


def get_runtime() -> Runtime:
    global _runtime
    if _runtime is None:
        _runtime = build_runtime()
    return _runtime


class ChatRequest(BaseModel):
    message: str
    user_id: str = "default"
    session_id: str = "default"


class ChatResponse(BaseModel):
    answer: str
    citations: list[str] = []
    trace_id: str = ""
    guards_triggered: list[str] = []
    intent: str = ""
    tool_names: list[str] = []


class MemoryCreate(BaseModel):
    content: str
    category: str = "fact"
    importance: int = 3
    user_id: str = "default"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    rt = get_runtime()
    res = rt.agent.run_turn(req.user_id, req.session_id, req.message)
    return ChatResponse(
        answer=res.answer, citations=res.citations, trace_id=res.trace_id,
        guards_triggered=res.guards_triggered, intent=res.intent, tool_names=res.tool_names,
    )


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    rt = get_runtime()
    name = Path(file.filename or "upload.md").name
    if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
        raise HTTPException(status_code=400, detail="仅支持 .md / .txt / .pdf")
    upload_dir = rt.settings.data_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    path = upload_dir / name
    path.write_bytes(await file.read())
    info = rt.kb.ingest_file(path)
    return {"doc_id": info.doc_id, "source": info.source, "chunks": info.chunks}


@app.get("/knowledge")
def knowledge():
    rt = get_runtime()
    return [{"doc_id": d.doc_id, "source": d.source, "chunks": d.chunks} for d in rt.kb.list_docs()]


@app.delete("/knowledge/{doc_id}")
def delete_knowledge(doc_id: str):
    rt = get_runtime()
    rt.kb.delete_doc(doc_id)
    return {"deleted": doc_id}


@app.get("/memories")
def memories(user_id: str = "default"):
    rt = get_runtime()
    return [
        {"id": m.id, "category": m.category, "content": m.content, "importance": m.importance, "created_at": m.created_at}
        for m in rt.memory.list(user_id)
    ]


@app.post("/memories")
def add_memory(req: MemoryCreate):
    rt = get_runtime()
    try:
        rec = rt.memory.add(req.user_id, req.content, req.category, req.importance)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if rec is None:
        raise HTTPException(status_code=400, detail="记忆内容为空或 importance 过低")
    return {"id": rec.id, "content": rec.content, "category": rec.category}


@app.delete("/memories")
def clear_memories(user_id: str = "default"):
    rt = get_runtime()
    return {"deleted": rt.memory.clear(user_id)}


@app.get("/traces")
def traces():
    rt = get_runtime()
    return list_traces(rt.settings.traces_dir)


@app.get("/traces/stats")
def traces_stats():
    rt = get_runtime()
    return aggregate_stats(rt.settings.traces_dir)


@app.get("/traces/{trace_id}")
def trace_detail(trace_id: str):
    rt = get_runtime()
    try:
        return load_trace(rt.settings.traces_dir, trace_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="trace not found")


@app.delete("/memories/{memory_id}")
def delete_memory(memory_id: str):
    rt = get_runtime()
    if not rt.memory.delete(memory_id):
        raise HTTPException(status_code=404, detail="memory not found")
    return {"deleted": memory_id}
