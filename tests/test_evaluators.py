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


def test_hit_at_k_and_mrr():
    refs = ["rag-notes.md#0", "rag-notes.md#1", "rag-evaluation.md#0"]
    assert hit_at_k(["rag-evaluation.md"], refs, k=4) == 1.0
    assert hit_at_k(["rag-evaluation.md"], refs[:2], k=2) == 0.0
    assert hit_at_k([], refs, k=4) == 0.0
    assert mrr(["rag-evaluation.md"], refs) == 1 / 3
    assert mrr(["nope.md"], refs) == 0.0


def test_tool_selection_accuracy():
    assert tool_selection_accuracy([], ["search_knowledge_base"]) is None
    assert tool_selection_accuracy(["search_knowledge_base"], ["search_knowledge_base"]) == 1.0
    assert tool_selection_accuracy(["search_knowledge_base"], ["search_knowledge_base", "search_knowledge_base"]) == 1.0
    assert tool_selection_accuracy(["remember"], []) == 0.0


def test_citation_accuracy():
    assert citation_accuracy([], ["a.md#0"]) is None
    assert citation_accuracy(["a.md#0", "b.md#1"], ["a.md#0"]) == 0.5


def test_refusal_and_hallucination():
    assert is_correct_refusal("知识库中没有找到相关资料", []) is True
    assert is_correct_refusal("知识库中没有找到相关资料", ["a.md#0"]) is False
    assert is_correct_refusal("没有找到相关资料 [来源: a.md#0]", ["a.md#0"], ["a.md#0"]) is True
    assert is_correct_refusal("没有找到相关资料 [来源: fake.md#9]", ["fake.md#9"], ["a.md#0"]) is False
    assert is_correct_refusal("Pod 有 Pending/Running 等阶段", []) is False

    sample = EvalSample(id="q1", category="unanswerable", question="Q")
    kb_sample = EvalSample(id="q2", category="single_hop", question="Q")
    assert is_hallucination(sample, "它属于 Kubernetes", [], [], []) is True
    assert is_hallucination(sample, "知识库中没有找到相关资料", [], [], []) is False
    assert is_hallucination(kb_sample, "答案 [来源: a.md#0]", ["a.md#0"], ["a.md#0"], []) is False
    assert is_hallucination(kb_sample, "答案 [来源: fake.md#9]", ["fake.md#9"], ["a.md#0"], []) is True
    assert is_hallucination(sample, "知识库中没有找到相关资料", [], [], ["guard.grounding_failed"]) is True


def test_load_dataset(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text(
        '{"id": "q1", "category": "single_hop", "question": "Q", "reference_points": ["p"], '
        '"expected_tools": ["search_knowledge_base"], "required_sources": ["a.md"], "setup": null}\n'
        "\n"
        '{"id": "q2", "category": "unanswerable", "question": "Q2"}\n',
        encoding="utf-8",
    )
    samples = load_dataset(p)
    assert len(samples) == 2
    assert samples[0].required_sources == ["a.md"]
    assert samples[1].reference_points == []
    assert samples[1].setup is None
