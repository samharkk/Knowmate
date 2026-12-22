from langchain_core.messages import AIMessage

from app.agent.agent import REFUSAL_TEMPLATE, KnowMateAgent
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


def make_agent(tmp_path, hits=None, answer="答案 [来源: rag-notes.md#0]",
               call_tool=("search_knowledge_base", {"query": "RAG"})):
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


def test_use_memory_false_skips_recall_and_extraction(tmp_path):
    agent = make_agent(tmp_path)
    agent.memory.add("u1", "用户看数据喜欢用表格", "preference", 4)
    extracted = {"called": False}

    def fake_extract(u, a, existing):
        extracted["called"] = True
        return MemoryExtraction()

    agent._extract_memories = fake_extract

    result_on = agent.run_turn("u1", "s-mem-on", "RAG 有哪些阶段？")
    assert result_on.used_memories == [{"category": "preference", "content": "用户看数据喜欢用表格"}]
    assert extracted["called"] is True

    extracted["called"] = False
    result_off = agent.run_turn("u1", "s-mem-off", "RAG 有哪些阶段？", use_memory=False)
    assert result_off.used_memories == []
    assert extracted["called"] is False


def test_messages_written_to_short_term(tmp_path):
    agent = make_agent(tmp_path)
    agent.run_turn("u1", "s1", "RAG 有哪些阶段？")
    msgs = agent.short_term.recent_messages("s1")
    assert [m["role"] for m in msgs] == ["user", "assistant"]
