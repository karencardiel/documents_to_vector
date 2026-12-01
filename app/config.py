from __future__ import annotations

from pathlib import Path
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    DATABASE_URL: str = "postgresql://user:password@db:5432/document_pipeline"
    REDIS_BROKER_URL: str = "redis://redis:6379/0"
    REDIS_BACKEND_URL: str = "redis://redis:6379/1"

    # Optional Celery-prefixed overrides (e.g. from Flower or external configs)
    CELERY_BROKER_URL: Optional[str] = None
    CELERY_RESULT_BACKEND: Optional[str] = None

    # Storage & upload limits (defaults to local ./uploads so VS Code debugging works on macOS/Linux)
    UPLOAD_DIR: str = Field(default=str(PROJECT_ROOT / "uploads"))
    MAX_FILE_SIZE_BYTES: int = 10 * 1024 * 1024  # 10 MB

    # OCR & extraction tuning
    OCR_LANG: str = "spa+eng"
    OCR_DPI: int = 300
    OCR_MIN_PAGE_TEXT_CHARS: int = 20

    # Reliability & stale job recovery
    TASK_MAX_RETRIES: int = 3
    TASK_RETRY_BACKOFF_SECONDS: int = 5
    STALE_PROCESSING_TIMEOUT_SECONDS: int = 900  # 15 minutes
    AUTO_CREATE_TABLES: bool = True

    # U3T01 embedding model settings
    OWN_EMBEDDING_MODEL: str = "Perry-DLC/upy-u2t02-simcse"
    SYMMETRIC_EMBEDDING_MODEL: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    ASYMMETRIC_EMBEDDING_MODEL: str = "intfloat/multilingual-e5-base"
    # Also embed the two deliberately wrong E5 configurations (benchmark only; not shown in the UI).
    INDEX_EVAL_CONFIGS: bool = True
    INDEX_MAX_ATTEMPTS: int = 3

    # RAG agent (any OpenAI-compatible API with tool calling). The key lives ONLY in the local .env.
    LLM_API_KEY: str = ""
    LLM_BASE_URL: str = ""
    LLM_MODEL: str = "gpt-4o-mini"
    LLM_TEMPERATURE: float = 0.1
    AGENT_MAX_TOOL_CALLS: int = 3
    AGENT_TOP_K: int = 5

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def broker_url(self) -> str:
        return self.CELERY_BROKER_URL or self.REDIS_BROKER_URL

    @property
    def result_backend(self) -> str:
        return self.CELERY_RESULT_BACKEND or self.REDIS_BACKEND_URL

    @property
    def upload_path(self) -> Path:
        return Path(self.UPLOAD_DIR).expanduser().resolve()


settings = Settings()
