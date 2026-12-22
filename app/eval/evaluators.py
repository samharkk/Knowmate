from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

REFUSAL_MARKERS = [
    "没有找到",
    "没有相关资料",
    "无法回答",
    "资料中没有",
    "没有相关结果",
    "没能给出足够可靠",
    "无法给出可靠",
    "无法给出足够可靠",
]


@dataclass
class EvalSample:
    id: str
    category: str
    question: str
    reference_points: list[str] = field(default_factory=list)
    expected_tools: list[str] = field(default_factory=list)
    required_sources: list[str] = field(default_factory=list)
    setup: dict | None = None


def load_dataset(path: Path) -> list[EvalSample]:
    samples: list[EvalSample] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        samples.append(EvalSample(**json.loads(line)))
    return samples


def _source_of(ref: str) -> str:
    return ref.rsplit("#", 1)[0]


def hit_at_k(required_sources: list[str], retrieved_refs: list[str], k: int) -> float:
    if not required_sources:
        return 0.0
    top_sources = {_source_of(r) for r in retrieved_refs[:k]}
    return 1.0 if any(s in top_sources for s in required_sources) else 0.0


def mrr(required_sources: list[str], retrieved_refs: list[str]) -> float:
    if not required_sources:
        return 0.0
    for idx, ref in enumerate(retrieved_refs, start=1):
        if _source_of(ref) in required_sources:
            return 1.0 / idx
    return 0.0


def tool_selection_accuracy(expected_tools: list[str], actual_tools: list[str]) -> float | None:
    if not expected_tools:
        return None
    return 1.0 if set(actual_tools) == set(expected_tools) else 0.0


def citation_accuracy(citations: list[str], valid_refs: list[str]) -> float | None:
    if not citations:
        return None
    valid = set(valid_refs)
    return sum(1 for c in citations if c in valid) / len(citations)


def is_correct_refusal(answer: str, citations: list[str], valid_refs: list[str] | None = None) -> bool:
    """正确拒答：包含拒答表述，且没有编造引用。

    拒答时可以用合法引用说明“知识库里目前有哪些内容”（例如“没有 Rust 资料，
    库里有 Python/FastAPI 相关 [来源: fastapi-notes.md#0]”），这类不算错误。
    """
    if not any(m in answer for m in REFUSAL_MARKERS):
        return False
    if not citations:
        return True
    if valid_refs is None:
        return False
    valid = set(valid_refs)
    return all(c in valid for c in citations)


def is_hallucination(
    sample: EvalSample,
    answer: str,
    citations: list[str],
    valid_refs: list[str],
    guards: list[str],
) -> bool:
    if any("grounding_failed" in g for g in guards):
        return True
    valid = set(valid_refs)
    if any(c not in valid for c in citations):
        return True
    if sample.category == "unanswerable" and not is_correct_refusal(answer, citations, valid_refs):
        return True
    return False
