from __future__ import annotations

import json
from typing import Any, Callable

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from app.agent.guard import BLOCK_TOOL_MESSAGE, WARN_TOOL_MESSAGE, GuardAction, ToolGuard, TurnState
from app.ingest.vectorstore import KnowledgeBase
from app.memory.long_term import VALID_CATEGORIES, LongTermMemory
from app.memory.notes import NoteStore
from app.observability.tracer import Tracer


class SearchKBArgs(BaseModel):
    query: str = Field(description="要检索的问题或关键词，尽量具体")


class ListKBArgs(BaseModel):
    pass


class SaveNoteArgs(BaseModel):
    title: str = Field(description="笔记标题")
    content: str = Field(description="笔记正文")
    tags: list[str] = Field(default_factory=list, description="标签列表，可为空列表")


class SearchNotesArgs(BaseModel):
    keyword: str = Field(description="要在已保存笔记中搜索的关键词")


class RememberArgs(BaseModel):
    fact: str = Field(description="关于用户的、值得长期记住的一条信息")
    category: str = Field(description="类别，只能是 preference / interest / goal / fact 之一")


def _make_tool(
    name: str,
    description: str,
    args_schema: type[BaseModel],
    handler: Callable[..., Any],
    guard: ToolGuard,
    tracer: Tracer,
) -> BaseTool:
    def _run(**kwargs: Any) -> str:
        action = guard.before_call(name, kwargs)
        if action is GuardAction.BLOCK:
            return BLOCK_TOOL_MESSAGE
        if action is GuardAction.WARN:
            return WARN_TOOL_MESSAGE
        with tracer.span("tool", name, input=kwargs) as span:
            try:
                result = handler(**kwargs)
            except Exception as exc:
                span.set_error(str(exc))
                guard.on_event("tool_error")
                return f"工具 {name} 执行失败：{exc}。请检查参数后重试，或换一种方式完成任务。"
            text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            guard.history.append((name, kwargs, text))
            span.set_output({"result": text[:500]})
            span.meta["result_chars"] = len(text)
            return text

    return StructuredTool.from_function(func=_run, name=name, description=description, args_schema=args_schema)


def build_tools(
    *,
    user_id: str,
    kb: KnowledgeBase,
    notes: NoteStore | None,
    memory: LongTermMemory,
    guard: ToolGuard,
    tracer: Tracer,
    turn: TurnState,
    retrieval_top_k: int = 4,
    similarity_threshold: float = 0.35,
) -> list[BaseTool]:
    def search_kb(query: str) -> str:
        with tracer.span("retrieval", "kb_search", input={"query": query}) as rspan:
            hits = kb.search(query, k=retrieval_top_k, threshold=similarity_threshold)
            known = {h.ref for h in turn.retrieved}
            for h in hits:
                if h.ref not in known:
                    turn.retrieved.append(h)
                    known.add(h.ref)
            rspan.set_output({"hits": len(hits), "top_score": round(hits[0].score, 3) if hits else None})
        if not hits:
            return "无相关结果：知识库中没有找到与这个问题相关的资料，请不要编造答案。"
        return json.dumps([h.to_dict() for h in hits], ensure_ascii=False)

    def list_kb() -> str:
        docs = kb.list_docs()
        if not docs:
            return "知识库目前为空。"
        return json.dumps([{"source": d.source, "chunks": d.chunks} for d in docs], ensure_ascii=False)

    def save_note(title: str, content: str, tags: list[str] | None = None) -> str:
        if notes is None:
            raise RuntimeError("笔记功能未初始化")
        note = notes.add(title, content, tags or [])
        kb.ingest_text(content, source=f"{note.title}.md", doc_id=f"note-{note.id}")
        return json.dumps({"note_id": note.id, "message": "笔记已保存，并加入知识库可供以后检索"}, ensure_ascii=False)

    def search_notes(keyword: str) -> str:
        if notes is None:
            return "笔记功能未初始化。"
        found = notes.search(keyword)
        if not found:
            return "没有找到匹配的笔记。"
        return json.dumps(
            [{"id": n.id, "title": n.title, "snippet": n.content[:200], "tags": n.tags} for n in found],
            ensure_ascii=False,
        )

    def remember(fact: str, category: str) -> str:
        if category not in VALID_CATEGORIES:
            raise ValueError("category 必须是 preference / interest / goal / fact 之一")
        rec = memory.add(user_id, fact, category, importance=4)
        return json.dumps({"memory_id": rec.id if rec else None, "message": "已记住这条信息"}, ensure_ascii=False)

    return [
        _make_tool(
            "search_knowledge_base",
            "在用户的知识库中做语义检索，返回相关片段（含来源引用 ref 和相似度分数）。回答知识库问题前必须调用。",
            SearchKBArgs, search_kb, guard, tracer,
        ),
        _make_tool(
            "list_knowledge_base",
            "列出知识库中的所有文档及片段数量。",
            ListKBArgs, list_kb, guard, tracer,
        ),
        _make_tool(
            "save_note",
            "把用户要求记录的笔记保存下来，并自动加入知识库。",
            SaveNoteArgs, save_note, guard, tracer,
        ),
        _make_tool(
            "search_notes",
            "按关键词查找用户之前保存的笔记。",
            SearchNotesArgs, search_notes, guard, tracer,
        ),
        _make_tool(
            "remember",
            "把关于用户的长期信息（偏好、兴趣、目标、事实）写入长期记忆。",
            RememberArgs, remember, guard, tracer,
        ),
    ]
