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
                score=min(1.0, max(0.0, float(score))),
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

    def get_doc_chunks(self, doc_id: str) -> list[str]:
        """按 chunk_index 顺序返回某篇文档的全部片段文本（用于界面预览 / 调试）。"""
        try:
            data = self.vectorstore.get(where={"doc_id": doc_id}, include=["documents", "metadatas"])
        except Exception:
            return []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
        pairs = [
            (int((meta or {}).get("chunk_index", 0)), text or "")
            for text, meta in zip(docs, metas)
        ]
        pairs.sort(key=lambda p: p[0])
        return [text for _, text in pairs]
