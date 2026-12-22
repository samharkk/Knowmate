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
    out = tools["remember"].invoke({"fact": "x", "category": "invalid"})
    assert "执行失败" in out
    assert "tool_error" in events
