from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from app.observability.tracer import list_traces, load_trace


def render_tree(spans: list[dict]) -> str:
    children: dict[str | None, list[dict]] = {}
    for s in spans:
        children.setdefault(s.get("parent_id"), []).append(s)
    lines: list[str] = []

    def walk(parent_id: str | None, depth: int) -> None:
        for s in children.get(parent_id, []):
            indent = "  " * depth
            bullet = "" if depth == 0 else "├─ "
            out = s.get("output") or {}
            summary = ""
            if isinstance(out, dict) and out:
                summary = " → " + ", ".join(f"{k}={str(v)[:30]}" for k, v in list(out.items())[:3])
            status = " [ERROR]" if s.get("status") == "error" else ""
            lines.append(
                f"{indent}{bullet}{s.get('kind')}:{s.get('name')} ({s.get('duration_ms', 0):.0f}ms){status}{summary}"
            )
            walk(s.get("span_id"), depth + 1)

    walk(None, 0)
    return "\n".join(lines)


def analyze_trace(spans: list[dict], answer: str = "") -> list[str]:
    flags: list[str] = []
    route = next((s for s in spans if s.get("kind") == "route"), None)
    needs_kb = bool((route or {}).get("output", {}).get("needs_kb"))
    tool_names = [s["name"] for s in spans if s.get("kind") == "tool"]
    retrieval_called = any(n == "search_knowledge_base" for n in tool_names)
    if needs_kb and not retrieval_called:
        flags.append("需要检索但未调用 search_knowledge_base")
    for s in spans:
        name = str(s.get("name", ""))
        if s.get("kind") == "guard" and name.startswith("guard."):
            flags.append(f"触发守卫: {name}")
    if any(s.get("kind") == "tool" and s.get("status") == "error" for s in spans):
        flags.append("存在工具执行错误")
    if retrieval_called and answer and "[来源" not in answer:
        flags.append("调用了检索但答案未带来源引用")
    return flags


def aggregate_stats(traces_dir: Path) -> dict:
    files = sorted(Path(traces_dir).rglob("*.json")) if Path(traces_dir).exists() else []
    total = len(files)
    if total == 0:
        return {"traces": 0}
    tool_counts: Counter = Counter()
    durations: list[float] = []
    tool_calls = 0
    errors = 0
    loops = 0
    tokens = 0
    for path in files:
        try:
            spans = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not spans:
            continue
        durations.append(float(spans[0].get("duration_ms", 0)))
        for s in spans:
            if s.get("status") == "error":
                errors += 1
            if s.get("kind") == "tool":
                tool_calls += 1
                tool_counts[s.get("name", "unknown")] += 1
            if s.get("kind") == "guard" and "loop" in str(s.get("name", "")):
                loops += 1
            usage = (s.get("meta") or {}).get("tokens")
            if isinstance(usage, dict):
                tokens += int(usage.get("total_tokens", 0))
    ordered = sorted(durations)
    p95 = ordered[max(0, int(len(ordered) * 0.95) - 1)]
    return {
        "traces": total,
        "avg_duration_ms": round(statistics.mean(durations), 1),
        "p95_duration_ms": round(p95, 1),
        "avg_tool_calls": round(tool_calls / total, 2),
        "tool_counts": dict(tool_counts),
        "error_spans": errors,
        "loop_events": loops,
        "total_tokens": tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.observability.viewer")
    parser.add_argument("--traces-dir", default=None)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--trace", help="查看指定 trace_id 的调用链")
    group.add_argument("--last", action="store_true", help="查看最近一条 trace")
    group.add_argument("--stats", action="store_true", help="输出聚合统计")
    args = parser.parse_args()

    from app.config import get_settings
    traces_dir = Path(args.traces_dir) if args.traces_dir else get_settings().traces_dir

    if args.stats:
        print(json.dumps(aggregate_stats(traces_dir), ensure_ascii=False, indent=2))
        return
    if args.last:
        items = list_traces(traces_dir)
        if not items:
            print("暂无 trace")
            return
        trace_id = items[0]["trace_id"]
    else:
        trace_id = args.trace
    spans = load_trace(traces_dir, trace_id)
    print(f"trace {trace_id}")
    print(render_tree(spans))
    answer = str((spans[0].get("output") or {}).get("text", ""))
    flags = analyze_trace(spans, answer)
    if flags:
        print("\n分析发现：")
        for f in flags:
            print(f"- {f}")


if __name__ == "__main__":
    main()
