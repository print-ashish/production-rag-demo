"""Central configuration for the RAG demo."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    project_root: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = project_root / "data" / "corpus"
    index_dir: Path = project_root / "data" / "index"
    golden_path: Path = project_root / "eval" / "golden.json"
    logs_dir: Path = project_root / "data" / "logs"

    embedding_model: str = "all-MiniLM-L6-v2"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    chunk_size: int = 512
    chunk_overlap: int = 64
    parent_chunk_size: int = 1500

    hybrid_top_k: int = 20
    final_top_k: int = 5
    rrf_k: int = 60
    refusal_threshold: float = 0.35

    # Vector DB (ChromaDB) — ephemeral=True keeps vectors in RAM only
    vector_db_ephemeral: bool = False

    # Groq + LangChain
    groq_api_key: str | None = None
    llm_model: str = "llama-3.3-70b-versatile"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 700
    use_mock_llm: bool = False

    api_host: str = "0.0.0.0"
    api_port: int = 8000


settings = Settings()
