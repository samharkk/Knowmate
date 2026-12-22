from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # 模型
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    siliconflow_api_key: str = ""
    siliconflow_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_model: str = "BAAI/bge-m3"

    # 检索
    chunk_size: int = 500
    chunk_overlap: int = 80
    retrieval_top_k: int = 4
    similarity_threshold: float = 0.35

    # 守卫
    max_tool_calls: int = 8
    max_steps: int = 10
    loop_repeat_threshold: int = 3
    alternate_window: int = 4
    grounding_enabled: bool = True
    grounding_retry: int = 1
    tool_timeout_seconds: int = 15

    # 记忆
    short_term_window: int = 6
    memory_top_k: int = 3
    memory_min_importance: int = 2

    # 路径
    data_dir: Path = DATA_DIR
    chroma_dir: Path = DATA_DIR / "chroma"
    db_path: Path = DATA_DIR / "memory.db"
    traces_dir: Path = DATA_DIR / "traces"


@lru_cache
def get_settings() -> Settings:
    return Settings()
