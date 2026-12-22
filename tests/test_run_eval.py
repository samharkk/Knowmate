from app.eval.evaluators import EvalSample
from app.eval.run_eval import SampleResult, build_report, compute_metrics


def _sample(id_, category, **kw):
    kw.setdefault("question", "Q")
    return EvalSample(id=id_, category=category, **kw)


def test_compute_metrics_derives_all_fields():
    sample = _sample("q1", "single_hop", required_sources=["a.md"], expected_tools=["search_knowledge_base"])
    res = compute_metrics(
        sample, answer="回答 [来源: a.md#0]", citations=["a.md#0"],
        retrieved_refs=["a.md#0", "b.md#1"], valid_refs=["a.md#0"],
        tool_names=["search_knowledge_base"], guards=[],
        judge_score=0.8, judge_reason="ok", latency_ms=1234.5, top_k=4,
    )
    assert res.hit == 1.0 and res.recall_mrr == 1.0
    assert res.tool_acc == 1.0
    assert res.citation_acc == 1.0
    assert res.hallucination is False
    assert res.correct_refusal is None


def test_compute_metrics_unanswerable_and_loop_flags():
    sample = _sample("q2", "unanswerable")
    res = compute_metrics(
        sample, answer="知识库中没有找到相关资料", citations=[], retrieved_refs=[],
        valid_refs=[], tool_names=["search_knowledge_base"], guards=["guard.loop_repeat"],
        judge_score=None, judge_reason="", latency_ms=500.0, top_k=4,
    )
    assert res.correct_refusal is True
    assert res.hallucination is False
    assert res.hit is None and res.tool_acc is None


def test_build_report_contains_summary_and_rows():
    samples = [
        _sample("q1", "single_hop", question="问题一", required_sources=["a.md"], expected_tools=["search_knowledge_base"]),
        _sample("q2", "unanswerable", question="问题二"),
    ]
    results = [
        SampleResult(id="q1", category="single_hop", answer="a", citations=["a.md#0"],
                     retrieved_refs=["a.md#0"], valid_refs=["a.md#0"], tool_names=["search_knowledge_base"],
                     guards=[], judge_score=1.0, judge_reason="ok", latency_ms=1000.0,
                     hallucination=False, correct_refusal=None, hit=1.0, recall_mrr=1.0,
                     tool_acc=1.0, citation_acc=1.0),
        SampleResult(id="q2", category="unanswerable", answer="知识库中没有找到相关资料", citations=[],
                     retrieved_refs=[], valid_refs=[], tool_names=["search_knowledge_base"],
                     guards=["guard.loop_repeat"], judge_score=None, judge_reason="", latency_ms=2000.0,
                     hallucination=False, correct_refusal=True, hit=None, recall_mrr=None,
                     tool_acc=1.0, citation_acc=None),
    ]
    report = build_report("full", results, {s.id: s for s in samples})
    assert "# KnowMate 评测报告 — full" in report
    assert "| 题目数 | 2 |" in report
    assert "| hit@k | 1.00 (n=1) |" in report
    assert "| 幻觉率 | 0.00 |" in report
    assert "| 正确拒答率 | 1.00 (n=1) |" in report
    assert "| 循环触发率 | 0.50 |" in report
    assert "q1" in report and "q2" in report
    assert "guard.loop_repeat" in report
