from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.agent.agent import KnowMateAgent
from app.config import Settings, get_settings
from app.ingest.vectorstore import (
    KNOWLEDGE_COLLECTION,
    MEMORY_COLLECTION,
    KnowledgeBase,
    get_vectorstore,
)
from app.llm import get_chat_model, get_embeddings
from app.memory.long_term import LongTermMemory
from app.memory.notes import NoteStore
from app.memory.short_term import ShortTermMemory
from app.memory.vector_index import ChromaMemoryIndex
from app.observability.tracer import Tracer


@dataclass
class Runtime:
    settings: Settings
    chat_model: Any
    kb: KnowledgeBase
    memory: LongTermMemory
    short_term: ShortTermMemory
    notes: NoteStore
    tracer: Tracer
    agent: KnowMateAgent


def build_runtime(settings: Settings | None = None, agent_factory=None) -> Runtime:
    settings = settings or get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    chat_model = get_chat_model(settings)
    embeddings = get_embeddings(settings)
    kb_vs = get_vectorstore(KNOWLEDGE_COLLECTION, embeddings, settings.chroma_dir)
    mem_vs = get_vectorstore(MEMORY_COLLECTION, embeddings, settings.chroma_dir)
    kb = KnowledgeBase(kb_vs, settings.chunk_size, settings.chunk_overlap)
    memory = LongTermMemory(settings.db_path, ChromaMemoryIndex(mem_vs), settings.memory_min_importance)
    short_term = ShortTermMemory(settings.db_path, settings.short_term_window)
    notes = NoteStore(settings.db_path)
    tracer = Tracer(settings.traces_dir)
    agent = KnowMateAgent(
        settings=settings, chat_model=chat_model, kb=kb, memory=memory,
        short_term=short_term, tracer=tracer, notes=notes, agent_factory=agent_factory,
    )
    return Runtime(
        settings=settings, chat_model=chat_model, kb=kb, memory=memory,
        short_term=short_term, notes=notes, tracer=tracer, agent=agent,
    )
