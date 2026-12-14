"""Typed configuration with hosted model providers."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Typed application configuration and validation."""
    app_env: str = "development"
    auth_mode: str = "sqlite"
    jwt_secret: str = ""
    jwt_issuer: str = "enterprise-document-intelligence-system"
    jwt_audience: str = "edis-api"
    storage_dir: Path | None = None
    dataset_dir: Path = Path(__file__).resolve().parents[2] / "documents"
    output_dir: Path = Path(__file__).resolve().parents[2] / "output"
    llm_provider: str = "groq"
    chat_llm_provider: str | None = None
    embedding_provider: str = "huggingface"
    vector_backend: str = "chroma"
    google_api_key: str = ""
    groq_api_key: str = ""
    openai_api_key: str = field(default="", repr=False)
    huggingface_token: str = field(default="", repr=False)
    google_chat_model: str = "gemini-3.5-flash-lite"
    groq_chat_model: str = "qwen/qwen3.8-27b"
    openai_chat_model: str = "gpt-4.1-mini"
    groq_fallback_models: tuple[str, ...] = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
    google_embedding_model: str = "models/gemini-embedding-001"
    huggingface_embedding_model: str = "BAAI/bge-small-en-v1.5"
    max_upload_mb: int = 15
    max_pages: int = 100
    max_extracted_chars: int = 500_000
    max_analysis_file_mb: int = 15
    max_analysis_pages: int = 150
    max_analysis_extracted_chars: int = 500_00
    requests_per_minute: int = 30
    requests_per_day: int = 100
    auth_attempts_per_minute: int = 10
    background_job_bytes: int = 16_000
    max_background_jobs_per_user: int = 2
    retrieval_min_similarity: float = 0.35
    retrieval_candidate_multiplier: int = 3
    retrieval_reranker: str = "none"
    retrieval_reranker_model: str = ""
    model_temperature: float = 0.0
    model_timeout_seconds: int = 30
    model_max_retries: int = 1
    max_files_per_request: int = 5
    max_dataset_files: int = 100
    max_dataset_file_mb: int = 50
    max_dataset_pages: int = 1000
    max_dataset_extracted_chars: int = 5_000_000
    chunk_size: int = 1600
    chunk_overlap: int = 100
    cors_origins: tuple[str, ...] = ("http://localhost:8080", "http://127.0.0.1:8080")

    @property
    def storage_root(self) -> Path:
        """Returns the resolved root directory used for application storage."""
        return self.storage_dir if self.storage_dir is not None else self.output_dir / "storage"

    @property
    def chat_provider(self) -> str:
        """Returns the chat provider selected by the configuration."""
        return self.chat_llm_provider or self.llm_provider

    @classmethod
    def from_env(cls) -> "Settings":
        """Creates settings from environment variables and validates them."""
        storage_dir = os.getenv("STORAGE_DIR")
        google_api_key = os.getenv("GOOGLE_API_KEY", "").strip()
        groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
        huggingface_token = (
            os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or ""
        ).strip()
        default_llm = cls.llm_provider
        # The fields above are the defaults. Deployments can override them.
        return cls(
            app_env=os.getenv("APP_ENV", cls.app_env).lower(),
            auth_mode=os.getenv("AUTH_MODE", cls.auth_mode).lower(),
            jwt_secret=os.getenv("JWT_SECRET", ""),
            jwt_issuer=os.getenv("JWT_ISSUER", cls.jwt_issuer),
            jwt_audience=os.getenv("JWT_AUDIENCE", cls.jwt_audience),
            storage_dir=Path(storage_dir).resolve() if storage_dir else cls.storage_dir,
            dataset_dir=Path(os.getenv("DATASET_DIR", str(cls.dataset_dir))).resolve(),
            output_dir=Path(os.getenv("OUTPUT_DIR", str(cls.output_dir))).resolve(),
            llm_provider=os.getenv("LLM_PROVIDER", "").strip().lower() or default_llm,
            chat_llm_provider=(os.getenv("CHAT_LLM_PROVIDER") or "").strip().lower() or None,
            embedding_provider=os.getenv("EMBEDDING_PROVIDER", cls.embedding_provider).lower(),
            vector_backend=os.getenv("VECTOR_BACKEND", cls.vector_backend).lower(),
            google_api_key=google_api_key,
            groq_api_key=groq_api_key,
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            huggingface_token=huggingface_token,
            google_chat_model=os.getenv("GOOGLE_CHAT_MODEL", "").strip() or cls.google_chat_model,
            groq_chat_model=os.getenv("GROQ_CHAT_MODEL", "").strip() or cls.groq_chat_model,
            openai_chat_model=os.getenv("OPENAI_CHAT_MODEL", "").strip() or cls.openai_chat_model,
            google_embedding_model=os.getenv("GOOGLE_EMBEDDING_MODEL", cls.google_embedding_model),
            huggingface_embedding_model=os.getenv(
                "HUGGINGFACE_EMBEDDING_MODEL", cls.huggingface_embedding_model
            ),
            max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", str(cls.max_upload_mb))),
            max_pages=int(os.getenv("MAX_PAGES", str(cls.max_pages))),
            max_extracted_chars=int(os.getenv("MAX_EXTRACTED_CHARS", str(cls.max_extracted_chars))),
            max_analysis_file_mb=int(os.getenv("MAX_ANALYSIS_FILE_MB", str(cls.max_analysis_file_mb))),
            max_analysis_pages=int(os.getenv("MAX_ANALYSIS_PAGES", str(cls.max_analysis_pages))),
            max_analysis_extracted_chars=int(
                os.getenv("MAX_ANALYSIS_EXTRACTED_CHARS", str(cls.max_analysis_extracted_chars))
            ),
            requests_per_minute=int(os.getenv("REQUESTS_PER_MINUTE", str(cls.requests_per_minute))),
            requests_per_day=int(os.getenv("REQUESTS_PER_DAY", str(cls.requests_per_day))),
            auth_attempts_per_minute=int(os.getenv("AUTH_ATTEMPTS_PER_MINUTE", str(cls.auth_attempts_per_minute))),
            background_job_bytes=int(os.getenv("BACKGROUND_JOB_BYTES", str(cls.background_job_bytes))),
            max_background_jobs_per_user=int(os.getenv("MAX_BACKGROUND_JOBS_PER_USER", str(cls.max_background_jobs_per_user))),
            retrieval_min_similarity=float(os.getenv("RETRIEVAL_MIN_SIMILARITY", str(cls.retrieval_min_similarity))),
            retrieval_candidate_multiplier=int(os.getenv("RETRIEVAL_CANDIDATE_MULTIPLIER", str(cls.retrieval_candidate_multiplier))),
            model_temperature=float(os.getenv("MODEL_TEMPERATURE", str(cls.model_temperature))),
            model_timeout_seconds=int(os.getenv("MODEL_TIMEOUT_SECONDS", str(cls.model_timeout_seconds))),
            model_max_retries=int(os.getenv("MODEL_MAX_RETRIES", str(cls.model_max_retries))),
            max_files_per_request=int(os.getenv("MAX_FILES_PER_REQUEST", str(cls.max_files_per_request))),
            max_dataset_files=int(os.getenv("MAX_DATASET_FILES", str(cls.max_dataset_files))),
            max_dataset_file_mb=int(os.getenv("MAX_DATASET_FILE_MB", str(cls.max_dataset_file_mb))),
            max_dataset_pages=int(os.getenv("MAX_DATASET_PAGES", str(cls.max_dataset_pages))),
            max_dataset_extracted_chars=int(
                os.getenv("MAX_DATASET_EXTRACTED_CHARS", str(cls.max_dataset_extracted_chars))
            ),
            chunk_size=int(os.getenv("CHUNK_SIZE", str(cls.chunk_size))),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", str(cls.chunk_overlap))),
            cors_origins=tuple(
                origin.strip()
                for origin in os.getenv("CORS_ORIGINS", ",".join(cls.cors_origins)).split(",")
                if origin.strip()
            ),
        ).validate()

    def validate(self) -> "Settings":
        """Checks provider choices, credentials, and configured size and rate limits."""
        if self.app_env not in ("development", "test", "production"):
            raise ValueError("APP_ENV must be development, test or production")
        if self.auth_mode not in ("sqlite", "local", "jwt"):
            raise ValueError("AUTH_MODE must be sqlite, local or jwt")
        if self.app_env == "production" and self.auth_mode != "jwt":
            raise ValueError("Production requires AUTH_MODE=jwt")
        if self.auth_mode == "jwt" and len(self.jwt_secret) < 32:
            raise ValueError("JWT_SECRET must be at least 32 characters in jwt mode")
        if self.llm_provider not in ("google", "groq", "openai"):
            raise ValueError("LLM_PROVIDER must be google, groq or openai")
        if self.chat_provider not in ("google", "groq", "openai"):
            raise ValueError("CHAT_LLM_PROVIDER must be google, groq or openai")
        if self.embedding_provider not in ("google", "huggingface"):
            raise ValueError("EMBEDDING_PROVIDER must be google or huggingface")
        if self.vector_backend != "chroma":
            raise ValueError("VECTOR_BACKEND must be chroma")
        if "google" in (self.llm_provider, self.chat_provider, self.embedding_provider):
            if not self.google_api_key:
                raise ValueError("GOOGLE_API_KEY required for google models")
        if "groq" in (self.llm_provider, self.chat_provider) and not self.groq_api_key:
            raise ValueError("GROQ_API_KEY required for Groq model")
        if "openai" in (self.llm_provider, self.chat_provider) and not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY required for OpenAI models")
        if self.embedding_provider == "huggingface" and not self.huggingface_token:
            raise ValueError("HF_TOKEN or HUGGINGFACEHUB_API_TOKEN required for Hugging Face inference")
        limits = (
            self.max_upload_mb,
            self.max_pages,
            self.max_extracted_chars,
            self.max_analysis_file_mb,
            self.max_analysis_pages,
            self.max_analysis_extracted_chars,
            self.max_files_per_request,
            self.max_dataset_files,
            self.max_dataset_file_mb,
            self.max_dataset_pages,
            self.max_dataset_extracted_chars,
        )
        if any(value < 1 for value in limits):
            raise ValueError("Upload limits must be positive")
        if min(self.requests_per_minute, self.requests_per_day, self.auth_attempts_per_minute,
               self.background_job_bytes, self.max_background_jobs_per_user, self.model_timeout_seconds) < 1:
            raise ValueError("Rate, quota, background job and timeout limits must be positive")
        if not 0 <= self.retrieval_min_similarity <= 1 or not 1 <= self.retrieval_candidate_multiplier <= 10:
            raise ValueError("Retrieval similarity must be 0 to 1 and candidate multiplier 1 to 10")
        if not isfinite(self.model_temperature) or not 0 <= self.model_temperature <= 1 or not 0 <= self.model_max_retries <= 3:
            raise ValueError("Model temperature must be 0 to 1 and model retries 0 to 3")
        if not 1 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be >= 1 and < CHUNK_SIZE")
        if "*" in self.cors_origins:
            raise ValueError("Wildcard CORS is disabled; configure allowed origins explicitly")
        return self