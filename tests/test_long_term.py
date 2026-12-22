import pytest

from app.agent.schemas import MemoryExtraction, MemoryFact
from app.memory.long_term import LongTermMemory


class FakeMemoryIndex:
    def __init__(self):
        self.items: dict[str, str] = {}
        self.deleted: list[str] = []

    def add(self, memory_id: str, content: str) -> None:
        self.items[memory_id] = content

    def delete(self, memory_id: str) -> None:
        self.items.pop(memory_id, None)
        self.deleted.append(memory_id)

    def search(self, query: str, k: int):
        hits = [(mid, 0.9) for mid, text in self.items.items() if any(ch in text for ch in query if not ch.isspace())]
        return hits[:k]


def test_add_list_and_min_importance(tmp_path):
    mem = LongTermMemory(tmp_path / "m.db", index=None, min_importance=2)
    assert mem.add("u1", "用户偏好表格", "preference", importance=1) is None
    assert mem.add("u1", "  ", "preference", importance=4) is None
    rec = mem.add("u1", "用户偏好表格", "preference", importance=4)
    assert rec is not None
    mem.add("u2", "别人的记忆", "fact", importance=3)
    rows = mem.list("u1")
    assert [r.content for r in rows] == ["用户偏好表格"]


def test_invalid_category_raises(tmp_path):
    mem = LongTermMemory(tmp_path / "m.db")
    with pytest.raises(ValueError):
        mem.add("u1", "x", "unknown", importance=3)


def test_recall_uses_index_and_updates_last_used(tmp_path):
    index = FakeMemoryIndex()
    mem = LongTermMemory(tmp_path / "m.db", index=index)
    mem.add("u1", "用户偏好用表格对比数据", "preference", importance=4)
    mem.add("u1", "用户每天学习到晚上 11 点", "fact", importance=3)
    mem.add("u2", "别的用户也喜欢表格", "preference", importance=4)
    recalled = mem.recall("u1", "表格", k=3)
    assert [r.content for r in recalled] == ["用户偏好用表格对比数据"]
    assert recalled[0].last_used_at is not None
    assert all(m.user_id == "u1" for m in recalled)


def test_delete_and_clear_sync_index(tmp_path):
    index = FakeMemoryIndex()
    mem = LongTermMemory(tmp_path / "m.db", index=index)
    a = mem.add("u1", "记忆A", "fact", 4)
    b = mem.add("u1", "记忆B", "fact", 4)
    assert mem.delete(a.id) is True
    assert a.id not in index.items
    assert mem.delete("not-exist") is False
    assert mem.clear("u1") == 1
    assert b.id not in index.items
    assert mem.list("u1") == []


def test_store_extraction_dedupes(tmp_path):
    mem = LongTermMemory(tmp_path / "m.db", index=None)
    mem.add("u1", "用户偏好表格", "preference", 4)
    extraction = MemoryExtraction(facts=[
        MemoryFact(content="用户偏好表格", category="preference", importance=4),
        MemoryFact(content="用户关注 RAG 评测", category="interest", importance=3),
        MemoryFact(content="无关紧要", category="fact", importance=1),
    ])
    stored = mem.store_extraction("u1", extraction)
    assert [r.content for r in stored] == ["用户关注 RAG 评测"]
    assert len(mem.list("u1")) == 2
