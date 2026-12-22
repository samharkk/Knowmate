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
