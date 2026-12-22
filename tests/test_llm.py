from app.config import Settings
from app.llm import get_chat_model, get_embeddings


def test_factories_build_with_custom_settings():
    s = Settings(_env_file=None, deepseek_api_key="test-key", siliconflow_api_key="test-key")
    llm = get_chat_model(s)
    assert llm.model_name == s.deepseek_model
    emb = get_embeddings(s)
    assert emb.model == s.embedding_model
