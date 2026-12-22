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
    assert kb.get_doc_chunks(info.doc_id) == [TEXT]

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
