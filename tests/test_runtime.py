from app.config import Settings
from app.runtime import build_runtime


def test_build_runtime_wires_all_components(tmp_path, fake_embeddings, monkeypatch):
    monkeypatch.setattr("app.runtime.get_embeddings", lambda settings: fake_embeddings)
    settings = Settings(
        _env_file=None, deepseek_api_key="test-key", siliconflow_api_key="test-key",
        data_dir=tmp_path, chroma_dir=tmp_path / "chroma",
        db_path=tmp_path / "m.db", traces_dir=tmp_path / "traces",
    )
    rt = build_runtime(settings)
    assert rt.agent.kb is rt.kb
    assert rt.agent.memory is rt.memory
    assert rt.agent.short_term is rt.short_term
    assert rt.agent.tracer is rt.tracer
    assert rt.settings is settings
    assert (tmp_path / "chroma").exists()
