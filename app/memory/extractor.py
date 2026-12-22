from __future__ import annotations

from typing import Any

from langchain_core.messages import SystemMessage

from app.agent.prompts import MEMORY_EXTRACT_PROMPT_V2, SUMMARIZE_PROMPT_V1
from app.agent.schemas import MemoryExtraction, SessionSummary


def extract_memories(
    chat_model: Any,
    user_message: str,
    assistant_message: str,
    existing: list[str],
) -> MemoryExtraction:
    existing_text = "\n".join(f"- {x}" for x in existing) or "（暂无）"
    prompt = MEMORY_EXTRACT_PROMPT_V2.format(
        existing=existing_text, user_message=user_message, assistant_message=assistant_message
    )
    llm = chat_model.with_structured_output(MemoryExtraction, method="function_calling")
    return llm.invoke([SystemMessage(content=prompt)])


def summarize_messages(chat_model: Any, previous_summary: str, messages: list[dict]) -> SessionSummary:
    convo = "\n".join(
        f"{'用户' if m['role'] == 'user' else '助手'}：{m['content']}" for m in messages
    )
    prompt = SUMMARIZE_PROMPT_V1.format(previous_summary=previous_summary or "（暂无）", messages=convo)
    llm = chat_model.with_structured_output(SessionSummary, method="function_calling")
    return llm.invoke([SystemMessage(content=prompt)])
