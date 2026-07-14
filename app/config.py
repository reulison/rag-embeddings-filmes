from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    app_name: str = "rag-embeddings-filmes"
    database_url: str = "postgresql://postgres:rag_pass@localhost:5432/rag_filmes"
    rag_domain: str = "entertainment"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    rerank_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    huggingface_token: str | None = None
    huggingface_disable_xet: bool = True
    chunk_size: int = 320
    chunk_overlap: int = 48
    retrieve_k: int = 25
    cache_ttl_seconds: int = 600
    ollama_url: str | None = None
    ollama_model: str = "llama3.1:8b"
    omdb_api_key: str | None = "thewdb"
    omdb_base_url: str = "https://www.omdbapi.com/"
    omdb_enrich_thumbnails: bool = True
    request_timeout_seconds: int = 8


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
