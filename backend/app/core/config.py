"""
Application settings loaded from environment variables.

Uses pydantic-settings so values can come from a .env file next to the backend
or from the process environment (Docker-friendly).
"""

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# Resolve backend directory (parent of `app/`) for default relative paths
_BACKEND_DIR = Path(__file__).resolve().parents[2]
GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class Settings(BaseSettings):
    """Central typed configuration — avoids magic strings scattered in code."""

    hf_token: str = Field(default="", validation_alias="HF_TOKEN")
    openai_api_key: str = Field(default="", validation_alias="OPENAI_API_KEY")
    groq_api_key: str = Field(default="", validation_alias="GROQ_API_KEY")
    llm_base_url: str = Field(default="", validation_alias="LLM_BASE_URL")
    groq_model_id: str = Field(
        default="openai/gpt-oss-120b",
        validation_alias="GROQ_MODEL_ID",
    )
    groq_fallback_model_id: str = Field(
        default="qwen/qwen3.8-27b",
        validation_alias="GROQ_FALLBACK_MODEL_ID",
    )
    enable_local_llm_fallback: bool = Field(
        default=False,
        validation_alias="ENABLE_LOCAL_LLM_FALLBACK",
    )

    model_config = SettingsConfigDict(
        env_file=str(_BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    chroma_db_dir: str = Field(
        default=str(_BACKEND_DIR / "vectorstore"),
        validation_alias="CHROMA_DB_DIR",
    )
    upload_dir: str = Field(
        default=str(_BACKEND_DIR / "uploads"),
        validation_alias="UPLOAD_DIR",
    )
    max_upload_size_bytes: int = Field(
        default=50 * 1024 * 1024,
        gt=0,
        validation_alias="MAX_UPLOAD_SIZE_BYTES",
    )
    embedding_provider: str = Field(
        default="hash",
        validation_alias="EMBEDDING_PROVIDER",
    )
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173,https://lang-rag-git-main-kruthicas-projects.vercel.app",
        validation_alias="CORS_ORIGINS",
    )
    llm_timeout_seconds: float = Field(
        default=120.0,
        validation_alias="LLM_TIMEOUT_SECONDS",
    )
    hf_model_id: str = Field(
        default="meta-llama/Meta-Llama-3.1-8B-Instruct",
        validation_alias="HF_MODEL_ID",
    )
    hf_fallback_model_id: str = Field(
        default="HuggingFaceH4/zephyr-7b-beta",
        validation_alias="HF_FALLBACK_MODEL_ID",
    )
    collection_name: str = Field(
        default="rag_documents",
        validation_alias="CHROMA_COLLECTION_NAME",
    )

    @property
    def active_openai_api_key(self) -> str:
        return (self.groq_api_key or self.openai_api_key).strip()

    @property
    def resolved_llm_base_url(self) -> Optional[str]:
        configured = (self.llm_base_url or "").strip()
        if configured:
            return configured
        key = self.active_openai_api_key
        if self.groq_api_key.strip() or key.startswith("gsk_"):
            return GROQ_BASE_URL
        return None

    @property
    def groq_configured(self) -> bool:
        return bool(self.active_openai_api_key)

    @property
    def cors_origin_list(self) -> List[str]:
        raw = (self.cors_origins or "").strip()
        if raw == "*":
            return ["*"]
        return [o.strip() for o in raw.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton for dependency injection."""
    return Settings()
