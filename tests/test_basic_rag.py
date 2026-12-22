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
