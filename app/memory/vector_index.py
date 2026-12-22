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
        return [(str(doc.metadata.get("memory_id", "")), min(1.0, max(0.0, float(score)))) for doc, score in results]
