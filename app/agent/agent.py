from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agent.guard import (
    GuardConfig,
    ToolGuard,
    TurnState,
    build_evidence_fallback,
    check_citations,
    extract_citations,
)
from app.agent.prompts import (
    AGENT_SYSTEM_PROMPT_V1,
    CHITCHAT_SYSTEM_PROMPT_V1,
    GROUNDING_PROMPT_V2,
    REFUSAL_TEMPLATE,
    ROUTER_PROMPT_V1,
    build_memory_block,
)
from app.agent.schemas import GroundingResult, MemoryExtraction, RouteDecision, SessionSummary
from app.agent.tools import build_tools
from app.config import Settings
from app.ingest.vectorstore import KnowledgeBase, SearchHit
from app.memory.extractor import extract_memories, summarize_messages
from app.memory.long_term import LongTermMemory
from app.memory.notes import NoteStore
from app.memory.short_term import ShortTermMemory
from app.observability.callbacks import TracerCallbackHandler
from app.observability.tracer import Tracer

__all__ = ["KnowMateAgent", "TurnResult", "REFUSAL_TEMPLATE"]

KB_INTENTS = {"kb_question", "complex_question"}


@dataclass
class TurnResult:
    answer: str
    citations: list[str] = field(default_factory=list)
    trace_id: str = ""
    guards_triggered: list[str] = field(default_factory=list)
    intent: str = ""
    tool_calls: int = 0
    tool_names: list[str] = field(default_factory=list)
    retrieved_refs: list[str] = field(default_factory=list)
    valid_refs: list[str] = field(default_factory=list)
    used_memories: list[dict] = field(default_factory=list)  # 本轮注入提示词的长期记忆 [{"category","content"}]


class KnowMateAgent:
    def __init__(
        self,
        *,
        settings: Settings,
        chat_model: Any,
        kb: KnowledgeBase,
        memory: LongTermMemory,
        short_term: ShortTermMemory,
        tracer: Tracer,
        notes: NoteStore | None = None,
        agent_factory: Callable[[list, str], Any] | None = None,
    ):
        self.settings = settings
        self.chat_model = chat_model
        self.kb = kb
        self.memory = memory
        self.short_term = short_term
        self.tracer = tracer
        self.notes = notes
        self._agent_factory = agent_factory or self._default_agent_factory

    # ---------- 默认 Agent 工厂 ----------
    def _default_agent_factory(self, tools: list, system_prompt: str) -> Any:
        from langchain.agents import create_agent
        return create_agent(model=self.chat_model, tools=tools, system_prompt=system_prompt)

    # ---------- LLM 辅助方法（单测可替换） ----------
    def _invoke_structured(self, schema, messages):
        """结构化输出调用；解析/校验失败时重试 1 次，仍失败则抛给调用方兜底。"""
        llm = self.chat_model.with_structured_output(schema, method="function_calling")
        try:
            return llm.invoke(messages)
        except Exception:
            return llm.invoke(messages)

    def _route(self, message: str, memory_block: str) -> RouteDecision:
        with self.tracer.span("route", "route_query", input={"message": message}) as span:
            content = f"{memory_block}\n\n用户消息：{message}" if memory_block else f"用户消息：{message}"
            try:
                decision = self._invoke_structured(
                    RouteDecision, [SystemMessage(content=ROUTER_PROMPT_V1), HumanMessage(content=content)]
                )
            except Exception as exc:
                span.set_error(str(exc))
                return RouteDecision(intent="kb_question", needs_kb=True)
            span.set_output(decision.model_dump())
            return decision

    def _ground(self, question: str, answer: str, hits: list[SearchHit]) -> GroundingResult:
        evidence = "\n\n".join(f"[来源: {h.ref}]\n{h.content}" for h in hits)
        prompt = GROUNDING_PROMPT_V2.format(question=question, evidence=evidence, answer=answer)
        with self.tracer.span("guard", "grounding_check", input={"answer_chars": len(answer)}) as span:
            try:
                result = self._invoke_structured(GroundingResult, [SystemMessage(content=prompt)])
            except Exception as exc:
                span.set_error(str(exc))
                return GroundingResult(supported=True)
            span.set_output(result.model_dump())
            return result

    def _regenerate(self, question: str, bad_answer: str, unsupported: list[str],
                    hits: list[SearchHit], memory_block: str) -> str:
        evidence = "\n\n".join(f"[来源: {h.ref}]\n{h.content}" for h in hits)
        system = AGENT_SYSTEM_PROMPT_V1 + memory_block + (
            "\n\n## 修正要求\n你上一次的回答包含证据不支持的断言：\n- "
            + "\n- ".join(unsupported or ["（未指明）"])
            + "\n请严格只依据下面的检索证据重新回答，每个事实性结论后用 [来源: 文件名#片段号] 标注；证据不足时直接说明无法确定。"
            + "\n\n## 检索证据\n" + evidence
        )
        with self.tracer.span("llm", "regenerate") as span:
            resp = self.chat_model.invoke([
                SystemMessage(content=system),
                HumanMessage(content=f"用户问题：{question}\n上一次回答：{bad_answer}"),
            ])
            text = self._message_text(resp)
            span.set_output({"content": text[:1000]})
            return text

    def _chitchat(self, message: str, memory_block: str, history: list) -> str:
        with self.tracer.span("llm", "chitchat") as span:
            resp = self.chat_model.invoke([
                SystemMessage(content=CHITCHAT_SYSTEM_PROMPT_V1 + memory_block),
                *history,
                HumanMessage(content=message),
            ])
            text = self._message_text(resp)
            span.set_output({"content": text[:1000]})
            return text

    def _summarize(self, previous_summary: str, messages: list[dict]) -> SessionSummary:
        with self.tracer.span("summary", "summarize_session") as span:
            result = summarize_messages(self.chat_model, previous_summary, messages)
            span.set_output(result.model_dump())
            return result

    def _extract_memories(self, user_message: str, assistant_message: str, existing: list[str]) -> MemoryExtraction:
        with self.tracer.span("memory_extract", "extract_memories") as span:
            try:
                result = extract_memories(self.chat_model, user_message, assistant_message, existing)
            except Exception as exc:
                span.set_error(str(exc))
                return MemoryExtraction()
            span.set_output({"facts": [f.model_dump() for f in result.facts]})
            return result

    def _final_fallback(self, message: str, guard: ToolGuard, memory_block: str) -> str:
        if not guard.history:
            return "抱歉，我在尝试调用工具时达到步数上限，暂时无法完成回答。请换个更具体的问题再试一次。"
        evidence = "\n\n".join(f"[{name} 结果] {text[:1000]}" for name, _args, text in guard.history[-5:])
        prompt = (
            "你之前的工具调用步骤已达到上限。请仅基于以下已经获得的工具结果回答用户问题，不要编造，"
            "并在引用知识库片段时使用 [来源: 文件名#片段号] 格式；信息不足时如实说明。\n\n" + evidence
        )
        try:
            with self.tracer.span("llm", "stop_fallback"):
                resp = self.chat_model.invoke([
                    SystemMessage(content=prompt + memory_block),
                    HumanMessage(content=message),
                ])
                return self._message_text(resp)
        except Exception:
            return f"已达到本轮工具调用上限，以下是已收集到的信息：\n\n{evidence}"

    # ---------- 文本与历史 ----------
    @staticmethod
    def _message_text(msg: Any) -> str:
        content = getattr(msg, "content", "")
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif isinstance(item, str):
                    parts.append(item)
            return "".join(parts)
        return str(content)

    def _load_history(self, session_id: str) -> list:
        messages: list = []
        summary = self.short_term.get_summary(session_id)
        if summary:
            messages.append(SystemMessage(content=f"之前会话的摘要：\n{summary}"))
        for m in self.short_term.recent_messages(session_id):
            if m["role"] == "user":
                messages.append(HumanMessage(content=m["content"]))
            else:
                messages.append(AIMessage(content=m["content"]))
        return messages

    def _extract_final_answer(self, result: dict) -> str:
        messages = result.get("messages", [])
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
                text = self._message_text(msg)
                if text.strip():
                    return text
        if messages:
            return self._message_text(messages[-1])
        return ""

    def _on_guard_event(self, turn: TurnState, event: str) -> None:
        turn.guards.append(event)
        self.tracer.record_span("guard", event)

    # ---------- 答案校验 ----------
    def _finalize_answer(self, turn: TurnState, decision: RouteDecision, answer: str, memory_block: str) -> str:
        if decision.intent not in KB_INTENTS:
            return answer
        if not turn.retrieved:
            turn.guards.append("guard.fallback_refusal")
            self.tracer.record_span("guard", "guard.fallback_refusal")
            return REFUSAL_TEMPLATE
        if not self.settings.grounding_enabled:
            return answer
        valid_refs = {h.ref for h in turn.retrieved}
        check = check_citations(answer, valid_refs)
        if check.invalid:
            turn.guards.append("guard.invalid_citation")
            self.tracer.record_span("guard", "guard.invalid_citation")
        result = self._ground(turn.message, answer, turn.retrieved)
        current = answer
        if not result.supported:
            turn.guards.append("guard.grounding_failed")
            self.tracer.record_span("guard", "guard.grounding_failed")
            retries_left = self.settings.grounding_retry
            while retries_left > 0 and not result.supported:
                retries_left -= 1
                try:
                    current = self._regenerate(
                        turn.message, current, result.unsupported_claims, turn.retrieved, memory_block
                    )
                    result = self._ground(turn.message, current, turn.retrieved)
                except Exception:
                    break
        if result.supported:
            return current
        turn.guards.append("guard.fallback_refusal")
        self.tracer.record_span("guard", "guard.fallback_refusal")
        return build_evidence_fallback(turn.retrieved)

    # ---------- 主流程 ----------
    def run_turn(self, user_id: str, session_id: str, message: str, *, use_memory: bool = True) -> TurnResult:
        """处理一轮对话。

        use_memory=False 时：不召回长期记忆（不注入提示词），本轮结束后也不自动抽取/写入记忆。
        """
        from langgraph.errors import GraphRecursionError

        with self.tracer.start_trace(
            "turn",
            input={"message": message, "user_id": user_id, "session_id": session_id, "use_memory": use_memory},
        ) as trace:
            turn = TurnState(user_id=user_id, session_id=session_id, message=message)
            guard: ToolGuard | None = None

            self.short_term.ensure_session(session_id, user_id)
            history = self._load_history(session_id)
            recalled = self.memory.recall(user_id, message, k=self.settings.memory_top_k) if use_memory else []
            memory_block = build_memory_block(recalled)
            decision = self._route(message, memory_block)

            if decision.intent == "chitchat":
                answer = self._chitchat(message, memory_block, history)
            else:
                guard = ToolGuard(
                    GuardConfig(
                        max_tool_calls=self.settings.max_tool_calls,
                        max_steps=self.settings.max_steps,
                        loop_repeat_threshold=self.settings.loop_repeat_threshold,
                        alternate_window=self.settings.alternate_window,
                    ),
                    on_event=lambda event: self._on_guard_event(turn, event),
                )
                tools = build_tools(
                    user_id=user_id, kb=self.kb, notes=self.notes, memory=self.memory,
                    guard=guard, tracer=self.tracer, turn=turn,
                    retrieval_top_k=self.settings.retrieval_top_k,
                    similarity_threshold=self.settings.similarity_threshold,
                )
                system_prompt = AGENT_SYSTEM_PROMPT_V1 + memory_block
                if decision.sub_queries:
                    system_prompt += (
                        "\n\n## 参考拆解的子问题（请逐一检索并综合回答）\n"
                        + "\n".join(f"- {q}" for q in decision.sub_queries)
                    )
                agent = self._agent_factory(tools, system_prompt)
                payload = {"messages": [*history, HumanMessage(content=message)]}
                config = {
                    "recursion_limit": self.settings.max_steps,
                    "callbacks": [TracerCallbackHandler(self.tracer)],
                }
                try:
                    with self.tracer.span("agent", "agent_loop") as aspan:
                        result = agent.invoke(payload, config=config)
                        aspan.set_output({"messages": len(result.get("messages", []))})
                    answer = self._extract_final_answer(result)
                except GraphRecursionError:
                    turn.guards.append("guard.max_steps")
                    self.tracer.record_span("guard", "guard.max_steps")
                    answer = self._final_fallback(message, guard, memory_block)
                answer = self._finalize_answer(turn, decision, answer, memory_block)

            self.short_term.add_message(session_id, "user", message)
            self.short_term.add_message(session_id, "assistant", answer)
            try:
                self.short_term.maybe_summarize(session_id, self._summarize)
            except Exception:
                pass
            if use_memory:
                try:
                    existing = [m.content for m in self.memory.list(user_id)]
                    extraction = self._extract_memories(message, answer, existing)
                    self.memory.store_extraction(user_id, extraction)
                except Exception:
                    pass

            return TurnResult(
                answer=answer,
                citations=extract_citations(answer),
                trace_id=trace.trace_id,
                guards_triggered=list(turn.guards),
                intent=decision.intent,
                tool_calls=guard.total_calls if guard else 0,
                tool_names=[name for name, _args, _res in guard.history] if guard else [],
                retrieved_refs=turn.retrieved_refs,
                valid_refs=[h.ref for h in turn.retrieved],
                used_memories=[{"category": m.category, "content": m.content} for m in recalled],
            )
