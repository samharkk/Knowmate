from collections import Counter
from pathlib import Path

from app.config import PROJECT_ROOT
from app.eval.evaluators import load_dataset

DATASET = Path(__file__).resolve().parent.parent / "app" / "eval" / "dataset.jsonl"


def test_dataset_shape_and_sources_exist():
    samples = load_dataset(DATASET)
    assert len(samples) == 30
    assert len({s.id for s in samples}) == 30
    counts = Counter(s.category for s in samples)
    assert counts == {"single_hop": 10, "complex": 5, "unanswerable": 5, "tool_memory": 5, "boundary": 5}
    for s in samples:
        if s.category != "unanswerable":
            assert s.reference_points, f"{s.id} 缺少 reference_points"
        for src in s.required_sources:
            assert (PROJECT_ROOT / "sample_docs" / src).exists(), f"{s.id} 引用了不存在的文档 {src}"
        for item in (s.setup or {}).get("memories", []):
            assert item.get("content") and item.get("category")
