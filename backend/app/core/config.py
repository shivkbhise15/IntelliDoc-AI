from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    upload_dir: Path = Path("data/uploads")
    chroma_dir: Path = Path("data/chroma_db")
    chroma_collection: str = "document_chunks"
    max_upload_mb: int = Field(default=20, gt=0)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    model_cache_dir: Path = Path("data/model_cache")
    chunk_size_tokens: int = Field(default=250, gt=0)
    chunk_overlap_tokens: int = Field(default=50, ge=0)
    retrieval_top_k: int = Field(default=5, gt=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
