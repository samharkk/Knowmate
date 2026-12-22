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
