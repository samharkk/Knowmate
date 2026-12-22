from app.agent.schemas import SessionSummary
from app.memory.short_term import ShortTermMemory


def test_add_and_recent_messages(tmp_path):
    st = ShortTermMemory(tmp_path / "m.db", window=2)
    st.ensure_session("s1", "u1")
    for i in range(6):
        st.add_message("s1", "user" if i % 2 == 0 else "assistant", f"msg{i}")
    msgs = st.recent_messages("s1")
    assert len(msgs) == 4
    assert [m["content"] for m in msgs] == ["msg2", "msg3", "msg4", "msg5"]


def test_maybe_summarize_compresses_old_messages(tmp_path):
    st = ShortTermMemory(tmp_path / "m.db", window=2)  # 保留 4 条
    st.ensure_session("s1", "u1")
    for i in range(7):
        st.add_message("s1", "user", f"msg{i}")
    calls = []

    def fake_summarize(prev, msgs):
        calls.append((prev, [m["content"] for m in msgs]))
        return SessionSummary(summary="摘要内容", open_topics=["话题A"])

    result = st.maybe_summarize("s1", fake_summarize)
    assert result is not None and result.summary == "摘要内容"
    assert calls == [("", ["msg0", "msg1", "msg2"])]
    assert st.get_summary("s1") == "摘要内容"
    assert [m["content"] for m in st.recent_messages("s1")] == ["msg3", "msg4", "msg5", "msg6"]
    assert st.maybe_summarize("s1", fake_summarize) is None


def test_summary_carries_previous_summary(tmp_path):
    st = ShortTermMemory(tmp_path / "m.db", window=1)  # 保留 2 条
    st.ensure_session("s1", "u1")
    seen = []

    def fake_summarize(prev, msgs):
        seen.append(prev)
        return SessionSummary(summary=f"累计摘要{len(seen)}")

    for i in range(5):
        st.add_message("s1", "user", f"m{i}")
    st.maybe_summarize("s1", fake_summarize)  # 5 条 -> 摘要 3 条，保留 2 条
    for i in range(2):
        st.add_message("s1", "user", f"n{i}")
    st.maybe_summarize("s1", fake_summarize)
    assert seen == ["", "累计摘要1"]
    assert st.get_summary("s1") == "累计摘要2"
