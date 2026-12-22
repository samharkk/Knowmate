from __future__ import annotations

import argparse
import json
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from langchain_core.messages import SystemMessage

from app.agent.basic_rag import run_basic_rag
from app.agent.schemas import JudgeResult
from app.config import PROJECT_ROOT, get_settings
from app.eval.evaluators import (
    EvalSample,
    citation_accuracy,
    hit_at_k,
    is_correct_refusal,
    is_hallucination,
    load_dataset,
    mrr,
    tool_selection_accuracy,
)
from app.eval.prompts import JUDGE_PROMPT_V1
from app.observability.tracer import load_trace
from app.runtime import Runtime, build_runtime

DATASET_PATH = Path(__file__).parent / "dataset.jsonl"
REPORTS_DIR = PROJECT_ROOT / "docs" / "eval_reports"


@dataclass
class SampleResult:
    id: str
    category: str
    answer: str
    citations: list[str]
    retrieved_refs: list[str]
    valid_refs: list[str]
    tool_names: list[str]
    guards: list[str]
    judge_score: float | None
    judge_reason: str
    latency_ms: float
    hallucination: bool
    correct_refusal: bool | None
    hit: float | None
    recall_mrr: float | None
    tool_acc: float | None
    citation_acc: float | None


def compute_metrics(
    sample: EvalSample,
    *,
    answer: str,
    citations: list[str],
    retrieved_refs: list[str],
    valid_refs: list[str],
    tool_names: list[str],
    guards: list[str],
    judge_score: float | None,
    judge_reason: str,
    latency_ms: float,
    top_k: int,
) -> SampleResult:
    has_sources = bool(sample.required_sources)
    return SampleResult(
        id=sample.id,
        category=sample.category,
        answer=answer,
        citations=citations,
        retrieved_refs=retrieved_refs,
        valid_refs=valid_refs,
        tool_names=tool_names,
        guards=guards,
        judge_score=judge_score,
        judge_reason=judge_reason,
        latency_ms=round(latency_ms, 1),
        hallucination=is_hallucination(sample, answer, citations, valid_refs, guards),
        correct_refusal=is_correct_refusal(answer, citations, valid_refs) if sample.category == "unanswerable" else None,
        hit=hit_at_k(sample.required_sources, retrieved_refs, top_k) if has_sources else None,
        recall_mrr=mrr(sample.required_sources, retrieved_refs) if has_sources else None,
        tool_acc=tool_selection_accuracy(sample.expected_tools, tool_names),
        citation_acc=citation_accuracy(citations, valid_refs),
    )


def judge_answer(chat_model, sample: EvalSample, answer: str) -> tuple[float | None, str]:
    if sample.category == "unanswerable":
        return None, "unanswerable 类别由规则判定正确拒答，不走 LLM judge"
    prompt = JUDGE_PROMPT_V1.format(
        question=sample.question,
        reference_points="\n".join(f"- {p}" for p in sample.reference_points) or "（无）",
        answer=answer,
    )
    try:
        result = chat_model.with_structured_output(JudgeResult, method="function_calling").invoke(
            [SystemMessage(content=prompt)]
        )
        return float(result.score), result.reason
    except Exception as exc:
        return 0.0, f"judge failed: {exc}"


def run_sample(rt: Runtime, sample: EvalSample, config: str, run_id: str) -> SampleResult:
    user_id = f"eval-{sample.id}"
    session_id = f"eval-{sample.id}-{run_id}"
    rt.memory.clear(user_id)
    for item in (sample.setup or {}).get("memories", []):
        rt.memory.add(user_id, item["content"], item.get("category", "fact"), int(item.get("importance", 3)))

    t0 = time.perf_counter()
    if config == "baseline":
        res = run_basic_rag(
            sample.question, rt.kb, rt.chat_model,
            top_k=rt.settings.retrieval_top_k, threshold=rt.settings.similarity_threshold,
        )
        answer, citations, retrieved_refs = res.answer, res.citations, res.retrieved_refs
        valid_refs, tool_names, guards = list(res.retrieved_refs), [], []
        latency_ms = (time.perf_counter() - t0) * 1000
    else:
        res = rt.agent.run_turn(user_id, session_id, sample.question)
        answer, citations = res.answer, res.citations
        retrieved_refs, valid_refs = res.retrieved_refs, res.valid_refs
        tool_names, guards = res.tool_names, res.guards_triggered
        latency_ms = (time.perf_counter() - t0) * 1000
        try:
            spans = load_trace(rt.settings.traces_dir, res.trace_id)
            latency_ms = float(spans[0].get("duration_ms", latency_ms))
        except Exception:
            pass

    judge_score, judge_reason = judge_answer(rt.chat_model, sample, answer)
    return compute_metrics(
        sample,
        answer=answer, citations=citations, retrieved_refs=retrieved_refs, valid_refs=valid_refs,
        tool_names=tool_names, guards=guards, judge_score=judge_score, judge_reason=judge_reason,
        latency_ms=latency_ms, top_k=rt.settings.retrieval_top_k,
    )


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _fmt(value: float | None, n: int | None = None) -> str:
    if value is None:
        return "—"
    text = f"{value:.2f}"
    return f"{text} (n={n})" if n is not None else text


def build_report(config: str, results: list[SampleResult], samples: dict[str, EvalSample]) -> str:
    def collect(attr: str) -> list[float]:
        return [getattr(r, attr) for r in results if getattr(r, attr) is not None]

    hits = collect("hit")
    mrrs = collect("recall_mrr")
    judges = collect("judge_score")
    cits = collect("citation_acc")
    tools_acc = collect("tool_acc")
    refusals = collect("correct_refusal")

    lines = [
        f"# KnowMate 评测报告 — {config}",
        "",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 配置：`{config}`",
        "- LLM judge 提示词版本：`JUDGE_PROMPT_V1`（评分细则 + few-shot 锚点）",
        "",
        "## 汇总指标",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 题目数 | {len(results)} |",
        f"| hit@k | {_fmt(_mean(hits), len(hits))} |",
        f"| MRR | {_fmt(_mean(mrrs), len(mrrs))} |",
        f"| 要点覆盖率 (judge) | {_fmt(_mean(judges), len(judges))} |",
        f"| 引用正确率 | {_fmt(_mean(cits), len(cits))} |",
        f"| 工具选择准确率 | {_fmt(_mean(tools_acc), len(tools_acc))} |",
        f"| 幻觉率 | {_fmt(_mean([1.0 if r.hallucination else 0.0 for r in results]))} |",
        f"| 正确拒答率 | {_fmt(_mean(refusals) if refusals else None, len(refusals))} |",
        f"| 循环触发率 | {_fmt(_mean([1.0 if any('guard.loop' in g for g in r.guards) else 0.0 for r in results]))} |",
        f"| 工具错误率 | {_fmt(_mean([1.0 if any('tool_error' in g for g in r.guards) else 0.0 for r in results]))} |",
        f"| 平均工具调用次数 | {_mean([float(len(r.tool_names)) for r in results]) or 0:.2f} |",
        f"| 平均延迟 (ms) | {_mean([r.latency_ms for r in results]) or 0:.1f} |",
        "",
        "## 逐题明细",
        "",
        "| id | 类别 | judge | 幻觉 | 拒答 | hit | MRR | 工具准确 | 引用准确 | 工具 | 守卫 | 延迟ms |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        tools = ",".join(r.tool_names) or "—"
        guards = ",".join(r.guards) or "—"
        refusal = "—" if r.correct_refusal is None else ("✓" if r.correct_refusal else "✗")
        lines.append(
            f"| {r.id} | {r.category} | {_fmt(r.judge_score)} | {'✓' if r.hallucination else '✗'} | {refusal} | "
            f"{_fmt(r.hit)} | {_fmt(r.recall_mrr)} | {_fmt(r.tool_acc)} | {_fmt(r.citation_acc)} | "
            f"{tools} | {guards} | {r.latency_ms:.0f} |"
        )
    lines += ["", "## 说明", "",
              "- 幻觉判定（规则）：存在 grounding_failed 守卫 / 引用了本轮未检索到的来源 / unanswerable 类别未正确拒答，任一成立即记为幻觉。",
              "- hit@k、MRR 仅对带 required_sources 的题目计算；工具选择准确率仅对带 expected_tools 的题目计算。",
              ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.eval.run_eval")
    parser.add_argument("--config", choices=["baseline", "full", "no_grounding"], default="full")
    parser.add_argument("--dataset", default=str(DATASET_PATH))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-dir", default=str(REPORTS_DIR))
    args = parser.parse_args()

    settings = get_settings()
    eval_root = settings.data_dir / "eval"
    update = {"db_path": eval_root / "memory.db", "traces_dir": eval_root / "traces", "grounding_enabled": True}
    if args.config == "no_grounding":
        update["grounding_enabled"] = False
    settings = settings.model_copy(update=update)

    rt = build_runtime(settings)
    samples = load_dataset(Path(args.dataset))
    if args.limit:
        samples = samples[: args.limit]
    run_id = uuid.uuid4().hex[:6]
    results: list[SampleResult] = []
    for s in samples:
        print(f"[{s.id}] {s.question[:30]} ...", flush=True)
        r = run_sample(rt, s, args.config, run_id)
        print(f"    judge={r.judge_score} hallucination={r.hallucination} tools={r.tool_names} "
              f"guards={r.guards} latency={r.latency_ms:.0f}ms", flush=True)
        results.append(r)

    report = build_report(args.config, results, {s.id: s for s in samples})
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = out_dir / f"{args.config}-{stamp}.md"
    out_path.write_text(report, encoding="utf-8")
    raw_path = out_dir / f"{args.config}-{stamp}.jsonl"
    raw_path.write_text("\n".join(json.dumps(asdict(r), ensure_ascii=False) for r in results), encoding="utf-8")
    print(f"report saved to {out_path}")


if __name__ == "__main__":
    main()
