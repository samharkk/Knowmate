from app.config import Settings


def test_defaults():
    s = Settings(_env_file=None)
    assert s.deepseek_model == "deepseek-chat"
    assert s.embedding_model == "BAAI/bge-m3"
    assert s.retrieval_top_k == 4
    assert s.similarity_threshold == 0.35
    assert s.max_tool_calls == 8
    assert s.max_steps == 10
    assert s.loop_repeat_threshold == 3
    assert s.short_term_window == 6
    assert s.memory_top_k == 3
    assert s.grounding_enabled is True


def test_env_override(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k-test")
    monkeypatch.setenv("RETRIEVAL_TOP_K", "6")
    s = Settings(_env_file=None)
    assert s.deepseek_api_key == "k-test"
    assert s.retrieval_top_k == 6
