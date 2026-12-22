from app.memory.notes import NoteStore


def test_add_search_list_delete(tmp_path):
    store = NoteStore(tmp_path / "m.db")
    note = store.add("周五计划", "把评测集补到 30 条", ["计划"])
    store.add("读书笔记", "Docker 常用指令整理", ["docker"])
    assert [n.id for n in store.search("评测集")] == [note.id]
    assert [n.title for n in store.search("Docker")] == ["读书笔记"]
    assert store.search("不存在的词") == []
    assert len(store.list()) == 2
    assert store.delete(note.id) is True
    assert store.delete(note.id) is False
    assert len(store.list()) == 1
