from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from app.ingest.vectorstore import SearchHit

WARN_TOOL_MESSAGE = (
    "⚠️ 检测到重复调用：你已用相同参数多次调用该工具，结果不会改变。"
    "请基于已有结果回答，或换一种方式（如更换检索关键词）。"
)
BLOCK_TOOL_MESSAGE = (
    "⛔ 已达到本轮工具调用次数上限。请立即停止调用工具，仅基于已经获得的工具结果给出最终回答，"
    "并如实说明信息不足之处。"
)


class GuardAction(str, Enum):
    ALLOW = "allow"
    WARN = "warn"
    BLOCK = "block"


@dataclass
class GuardConfig:
    max_tool_calls: int = 8
    max_steps: int = 10
    loop_repeat_threshold: int = 3
    alternate_window: int = 4


@dataclass
class TurnState:
    user_id: str
    session_id: str
    message: str
    retrieved: list[SearchHit] = field(default_factory=list)
    guards: list[str] = field(default_factory=list)

    @property
    def retrieved_refs(self) -> list[str]:
        return [h.ref for h in self.retrieved]


class LoopDetector:
    def __init__(self, repeat_threshold: int = 3, alternate_window: int = 4):
        self.repeat_threshold = repeat_threshold
        self.alternate_window = alternate_window
        self.signatures: list[str] = []

    @classmethod
    def normalize(cls, value: Any) -> Any:
        if isinstance(value, str):
            return " ".join(value.split()).lower()
        if isinstance(value, dict):
            return {k: cls.normalize(v) for k, v in sorted(value.items())}
        if isinstance(value, (list, tuple)):
            return [cls.normalize(v) for v in value]
        return value

    @classmethod
    def signature(cls, name: str, args: dict) -> str:
        return f"{name}:{json.dumps(cls.normalize(args), ensure_ascii=False, sort_keys=True, default=str)}"

    def record(self, name: str, args: dict) -> str | None:
        sig = self.signature(name, args)
        self.signatures.append(sig)
        if self.signatures.count(sig) >= self.repeat_threshold:
            return "repeat"
        w = self.alternate_window
        if w >= 4 and len(self.signatures) >= w:
            last = self.signatures[-w:]
            a, b = last[0], last[1]
            if a != b and all(last[i] == (a if i % 2 == 0 else b) for i in range(w)):
                return "alternate"
        return None


class ToolGuard:
    def __init__(self, config: GuardConfig | None = None, on_event: Callable[[str], None] | None = None):
        self.config = config or GuardConfig()
        self.detector = LoopDetector(self.config.loop_repeat_threshold, self.config.alternate_window)
        self.on_event = on_event or (lambda event: None)
        self.total_calls = 0
        self.blocked = False
        self.history: list[tuple[str, dict, str]] = []

    def before_call(self, name: str, args: dict) -> GuardAction:
        if self.total_calls >= self.config.max_tool_calls:
            self.blocked = True
            self.on_event("guard.max_tool_calls")
            return GuardAction.BLOCK
        self.total_calls += 1
        reason = self.detector.record(name, args)
        if reason:
            self.on_event(f"guard.loop_{reason}")
            return GuardAction.WARN
        return GuardAction.ALLOW


CITATION_RE = re.compile(r"\[来源\s*[:：]\s*([^\[\]#]+?)\s*#\s*(\d+)\s*\]")


@dataclass
class CitationCheck:
    citations: list[str]
    invalid: list[str]


def extract_citations(text: str) -> list[str]:
    return [f"{m.group(1).strip()}#{m.group(2)}" for m in CITATION_RE.finditer(text)]


def check_citations(text: str, valid_refs: set[str]) -> CitationCheck:
    found = extract_citations(text)
    invalid = [c for c in found if c not in valid_refs]
    return CitationCheck(citations=found, invalid=invalid)


def build_evidence_fallback(hits: list[SearchHit]) -> str:
    lines = ["抱歉，我没能给出足够可靠的回答。以下是与你的问题相关的资料片段，供你参考："]
    for h in hits[:3]:
        lines.append(f"- [来源: {h.ref}] {h.content[:200]}")
    lines.append("建议你查看原文，或换一种更具体的问法。")
    return "\n".join(lines)
