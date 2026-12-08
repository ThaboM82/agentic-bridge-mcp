"""Application configuration for AgenticBridge.

This module centralizes environment-driven configuration using Pydantic
Settings. It validates required values at startup, applies safe defaults for
non-production environments, and never logs secrets or connection strings.

Security rules:
- Never log ``SECRET_KEY``, database URLs, provider API keys, OAuth secrets,
  or other credentials.
- Use environment variables or a managed secret manager in production.
- Require explicit production-critical settings; do not silently fall back to
  insecure defaults.
- Keep configuration immutable after application startup.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import (
    BaseSettings,
    NoDecode,
    SettingsConfigDict,
)

logger = logging.getLogger("agentic_bridge.core.config")

# backend/app/core/config.py -> backend/.env
_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"

EnvironmentName = Literal[
    "local",
    "development",
    "test",
    "staging",
    "production",
]

LogLevelName = Literal[
    "CRITICAL",
    "ERROR",
    "WARNING",
    "INFO",
    "DEBUG",
]

CommaSeparatedList = Annotated[list[str], NoDecode]


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
        frozen=True,
    )

    # -------------------------------------------------------------------------
    # Application
    # -------------------------------------------------------------------------

    APP_NAME: str = "AgenticBridge"
    APP_ENV: EnvironmentName = "local"
    APP_VERSION: str = "1.3.0"
    API_V1_PREFIX: str = "/api/v1"

    DEBUG: bool = False

    LOG_LEVEL: LogLevelName = "INFO"
    LOG_JSON_FORMAT: bool = True

    # -------------------------------------------------------------------------
    # API documentation
    # -------------------------------------------------------------------------

    ENABLE_DOCS: bool = True

    # -------------------------------------------------------------------------
    # Security
    # -------------------------------------------------------------------------

    SECRET_KEY: str = Field(
        default="",
        description=(
            "Cryptographic signing key. Required in production."
        ),
    )

    AUTH_MODE: Literal[
        "development",
        "jwt",
    ] = "development"

    JWT_ALGORITHM: str = "HS256"
    JWT_AUDIENCE: str = "agentic-bridge"
    JWT_ISSUER: str = "agentic-bridge"

    JWT_LEEWAY_SECONDS: int = Field(
        default=30,
        ge=0,
        le=300,
    )

    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(
        default=30,
        ge=5,
        le=1_440,
    )

    REFRESH_TOKEN_EXPIRE_DAYS: int = Field(
        default=7,
        ge=1,
        le=30,
    )

    ALLOWED_ORIGINS: CommaSeparatedList = Field(
        default_factory=list,
    )

    TRUSTED_HOSTS: CommaSeparatedList = Field(
        default_factory=lambda: ["*"],
    )

    # -------------------------------------------------------------------------
    # Database
    # -------------------------------------------------------------------------

    DATABASE_URL: str = Field(
        default=(
            "postgresql+asyncpg://agentic:agentic"
            "@localhost:5432/agentic_bridge"
        ),
        description=(
            "PostgreSQL database URL. Required in production."
        ),
    )

    DATABASE_POOL_SIZE: int = Field(
        default=10,
        ge=1,
        le=100,
    )

    DATABASE_MAX_OVERFLOW: int = Field(
        default=20,
        ge=0,
        le=200,
    )

    DATABASE_POOL_TIMEOUT_SECONDS: int = Field(
        default=30,
        ge=1,
        le=300,
    )

    DATABASE_POOL_RECYCLE_SECONDS: int = Field(
        default=1_800,
        ge=60,
        le=86_400,
    )

    DATABASE_ECHO: bool = False

    # -------------------------------------------------------------------------
    # Redis
    # -------------------------------------------------------------------------

    REDIS_URL: str = Field(
        default="redis://localhost:6379/0",
        description=(
            "Redis connection URL used for caching, rate limiting, and "
            "background job coordination."
        ),
    )

    REDIS_CACHE_TTL_SECONDS: int = Field(
        default=300,
        ge=1,
        le=86_400,
    )

    # -------------------------------------------------------------------------
    # CORS and rate limiting
    # -------------------------------------------------------------------------

    RATE_LIMIT_ENABLED: bool = True

    RATE_LIMIT_REQUESTS_PER_MINUTE: int = Field(
        default=60,
        ge=1,
        le=10_000,
    )

    RATE_LIMIT_BURST: int = Field(
        default=20,
        ge=1,
        le=1_000,
    )

    # -------------------------------------------------------------------------
    # Workflow execution
    # -------------------------------------------------------------------------

    WORKFLOW_EXECUTION_TIMEOUT_SECONDS: int = Field(
        default=900,
        ge=30,
        le=7_200,
    )

    WORKFLOW_MAX_CONCURRENT_EXECUTIONS: int = Field(
        default=10,
        ge=1,
        le=1_000,
    )

    WORKFLOW_CHECKPOINT_BACKEND: Literal[
        "memory",
        "postgres",
    ] = "memory"

    WORKFLOW_CHECKPOINT_DATABASE_URL: str | None = None

    WORKFLOW_MAX_RETRIES: int = Field(
        default=3,
        ge=0,
        le=10,
    )

    WORKFLOW_RETRY_BACKOFF_SECONDS: float = Field(
        default=2.0,
        ge=0.1,
        le=60.0,
    )

    # -------------------------------------------------------------------------
    # LLM providers
    # -------------------------------------------------------------------------

    DEFAULT_LLM_PROVIDER: Literal[
        "openai",
        "anthropic",
        "google",
        "azure_openai",
    ] = "openai"

    OPENAI_API_KEY: str | None = None
    OPENAI_MODEL: str = "gpt-4.1-mini"
    OPENAI_TIMEOUT_SECONDS: int = Field(
        default=60,
        ge=5,
        le=600,
    )

    ANTHROPIC_API_KEY: str | None = None
    ANTHROPIC_MODEL: str = "claude-sonnet-4-5"
    ANTHROPIC_TIMEOUT_SECONDS: int = Field(
        default=60,
        ge=5,
        le=600,
    )

    GOOGLE_API_KEY: str | None = None
    GOOGLE_MODEL: str = "gemini-2.5-pro"
    GOOGLE_TIMEOUT_SECONDS: int = Field(
        default=60,
        ge=5,
        le=600,
    )

    AZURE_OPENAI_API_KEY: str | None = None
    AZURE_OPENAI_ENDPOINT: str | None = None
    AZURE_OPENAI_API_VERSION: str = "2024-10-21"
    AZURE_OPENAI_DEPLOYMENT_NAME: str | None = None

    LLM_MAX_OUTPUT_TOKENS: int = Field(
        default=4_096,
        ge=256,
        le=200_000,
    )

    LLM_REQUEST_TIMEOUT_SECONDS: int = Field(
        default=90,
        ge=5,
        le=600,
    )

    # -------------------------------------------------------------------------
    # Embeddings and retrieval
    # -------------------------------------------------------------------------

    EMBEDDING_PROVIDER: Literal[
        "openai",
        "azure_openai",
        "google",
    ] = "openai"

    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIMENSIONS: int = Field(
        default=1_536,
        ge=64,
        le=10_000,
    )

    VECTOR_SEARCH_LIMIT: int = Field(
        default=5,
        ge=1,
        le=50,
    )

    VECTOR_SEARCH_SIMILARITY_THRESHOLD: float = Field(
        default=0.2,
        ge=-1.0,
        le=1.0,
    )

    # -------------------------------------------------------------------------
    # File uploads and documents
    # -------------------------------------------------------------------------

    MAX_UPLOAD_SIZE_BYTES: int = Field(
        default=25 * 1024 * 1024,
        ge=1,
        le=500 * 1024 * 1024,
    )

    ALLOWED_UPLOAD_EXTENSIONS: CommaSeparatedList = Field(
        default_factory=list,
    )

    DOCUMENT_STORAGE_BACKEND: Literal[
        "local",
        "s3",
        "azure_blob",
        "gcs",
    ] = "local"

    LOCAL_UPLOAD_DIRECTORY: str = "./uploads"

    S3_BUCKET_NAME: str | None = None
    S3_REGION: str | None = None

    AZURE_STORAGE_ACCOUNT_NAME: str | None = None
    AZURE_STORAGE_CONTAINER_NAME: str | None = None

    GCS_BUCKET_NAME: str | None = None

    # -------------------------------------------------------------------------
    # Observability
    # -------------------------------------------------------------------------

    OTEL_ENABLED: bool = False
    OTEL_EXPORTER_OTLP_ENDPOINT: str | None = None
    OTEL_SERVICE_NAME: str = "agentic-bridge"

    SENTRY_DSN: str | None = None

    PROMETHEUS_ENABLED: bool = True

    # -------------------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------------------

    @field_validator(
        "ALLOWED_ORIGINS",
        "TRUSTED_HOSTS",
        "ALLOWED_UPLOAD_EXTENSIONS",
        mode="before",
    )
    @classmethod
    def parse_comma_separated_list(
        cls,
        value: str | list[str] | tuple[str, ...] | None,
    ) -> list[str]:
        """Parse comma-separated environment values into lists."""
        if value is None or value == "":
            return []

        if isinstance(value, str):
            return [
                item.strip()
                for item in value.split(",")
                if item.strip()
            ]

        if isinstance(value, (list, tuple)):
            return [
                str(item).strip()
                for item in value
                if str(item).strip()
            ]

        raise ValueError(
            "Expected a comma-separated string or list."
        )

    @field_validator(
        "ALLOWED_UPLOAD_EXTENSIONS",
        mode="after",
    )
    @classmethod
    def normalize_upload_extensions(
        cls,
        value: list[str],
    ) -> list[str]:
        """Normalize upload extensions to lowercase with leading dots."""
        normalized: list[str] = []

        for extension in value:
            normalized_extension = extension.lower()

            if not normalized_extension.startswith("."):
                normalized_extension = f".{normalized_extension}"

            if normalized_extension not in normalized:
                normalized.append(normalized_extension)

        return normalized

    @field_validator("DATABASE_URL")
    @classmethod
    def validate_database_url(
        cls,
        value: str,
    ) -> str:
        """Validate that the database URL uses a supported database driver."""
        normalized_url = value.strip()

        if not normalized_url:
            raise ValueError("DATABASE_URL is required.")

        if normalized_url.startswith("sqlite+aiosqlite://"):
            return normalized_url

        supported_prefixes = (
            "postgresql://",
            "postgresql+asyncpg://",
            "postgresql+psycopg://",
        )

        if not normalized_url.startswith(supported_prefixes):
            raise ValueError(
                "DATABASE_URL must use a supported PostgreSQL URL."
            )

        return normalized_url

    @field_validator("REDIS_URL")
    @classmethod
    def validate_redis_url(
        cls,
        value: str,
    ) -> str:
        """Validate the Redis connection URL."""
        normalized_url = value.strip()

        if not normalized_url:
            raise ValueError("REDIS_URL is required.")

        if not normalized_url.startswith(
            (
                "redis://",
                "rediss://",
            )
        ):
            raise ValueError(
                "REDIS_URL must use the redis:// or rediss:// scheme."
            )

        return normalized_url

    @field_validator("SECRET_KEY")
    @classmethod
    def validate_secret_key(
        cls,
        value: str,
    ) -> str:
        """Normalize the signing key without applying production-only rules."""
        return value.strip()

    @field_validator("WORKFLOW_CHECKPOINT_DATABASE_URL")
    @classmethod
    def validate_checkpoint_database_url(
        cls,
        value: str | None,
    ) -> str | None:
        """Validate the optional workflow checkpoint database URL."""
        if value is None:
            return None

        normalized_url = value.strip()

        if not normalized_url:
            return None

        if not normalized_url.startswith(
            (
                "postgresql://",
                "postgresql+asyncpg://",
                "postgresql+psycopg://",
            )
        ):
            raise ValueError(
                "WORKFLOW_CHECKPOINT_DATABASE_URL must use a supported "
                "PostgreSQL URL."
            )

        return normalized_url

    # -------------------------------------------------------------------------
    # Safe representation
    # -------------------------------------------------------------------------

    def __repr__(self) -> str:
        """Return a representation that never exposes credentials."""
        return (
            f"{self.__class__.__name__}("
            f"app_name={self.APP_NAME!r}, "
            f"app_env={self.APP_ENV!r}, "
            f"app_version={self.APP_VERSION!r}, "
            f"debug={self.DEBUG!r}, "
            f"log_level={self.LOG_LEVEL!r}, "
            f"auth_mode={self.AUTH_MODE!r}, "
            f"database_configured={bool(self.DATABASE_URL)!r}, "
            f"redis_configured={bool(self.REDIS_URL)!r}, "
            f"workflow_checkpoint_backend="
            f"{self.WORKFLOW_CHECKPOINT_BACKEND!r}, "
            f"workflow_checkpoint_database_configured="
            f"{bool(self.WORKFLOW_CHECKPOINT_DATABASE_URL)!r}, "
            f"default_llm_provider={self.DEFAULT_LLM_PROVIDER!r}, "
            f"embedding_provider={self.EMBEDDING_PROVIDER!r}, "
            f"embedding_model={self.EMBEDDING_MODEL!r}, "
            f"document_storage_backend="
            f"{self.DOCUMENT_STORAGE_BACKEND!r})"
        )

    def __str__(self) -> str:
        """Return a string representation that never exposes credentials."""
        return self.__repr__()

    # -------------------------------------------------------------------------
    # Derived properties
    # -------------------------------------------------------------------------

    @property
    def is_production(self) -> bool:
        """Return whether the application is running in production."""
        return self.APP_ENV == "production"

    @property
    def is_local_or_test(self) -> bool:
        """Return whether the application is running locally or in tests."""
        return self.APP_ENV in {"local", "test"}

    @property
    def database_url_safe(self) -> str:
        """Return a redacted database URL safe for diagnostics."""
        return "[REDACTED_DATABASE_URL]"

    @property
    def redis_url_safe(self) -> str:
        """Return a redacted Redis URL safe for diagnostics."""
        return "[REDACTED_REDIS_URL]"

    @property
    def workflow_checkpoint_database_url_safe(self) -> str | None:
        """Return a redacted checkpoint database URL for diagnostics."""
        if self.WORKFLOW_CHECKPOINT_DATABASE_URL:
            return "[REDACTED_CHECKPOINT_DATABASE_URL]"

        return None

    def get_llm_api_key(self, provider: str) -> str:
        """
        Return the configured API key for an LLM provider.

        Args:
            provider: LLM provider name.

        Returns:
            The provider API key.

        Raises:
            ValueError: If the provider is unsupported or its API key is
                missing.
        """
        provider_keys = {
            "openai": self.OPENAI_API_KEY,
            "anthropic": self.ANTHROPIC_API_KEY,
            "google": self.GOOGLE_API_KEY,
            "azure_openai": self.AZURE_OPENAI_API_KEY,
        }

        if provider not in provider_keys:
            raise ValueError(
                f"Unsupported LLM provider '{provider}'."
            )

        api_key = provider_keys[provider]

        if not api_key:
            raise ValueError(
                f"API key for LLM provider '{provider}' is required."
            )

        return api_key

    def get_safe_startup_diagnostics(self) -> dict[str, object]:
        """
        Return non-sensitive startup diagnostics.

        Never include credentials, database URLs, API keys, or provider
        secrets in the returned dictionary.
        """
        return {
            "app_name": self.APP_NAME,
            "app_env": self.APP_ENV,
            "app_version": self.APP_VERSION,
            "debug": self.DEBUG,
            "log_level": self.LOG_LEVEL,
            "auth_mode": self.AUTH_MODE,
            "database_configured": bool(self.DATABASE_URL),
            "redis_configured": bool(self.REDIS_URL),
            "workflow_checkpoint_backend": (
                self.WORKFLOW_CHECKPOINT_BACKEND
            ),
            "workflow_checkpoint_database_configured": bool(
                self.WORKFLOW_CHECKPOINT_DATABASE_URL
            ),
            "default_llm_provider": self.DEFAULT_LLM_PROVIDER,
            "embedding_provider": self.EMBEDDING_PROVIDER,
            "embedding_model": self.EMBEDDING_MODEL,
            "embedding_dimensions": self.EMBEDDING_DIMENSIONS,
            "document_storage_backend": self.DOCUMENT_STORAGE_BACKEND,
            "otel_enabled": self.OTEL_ENABLED,
            "prometheus_enabled": self.PROMETHEUS_ENABLED,
            "rate_limit_enabled": self.RATE_LIMIT_ENABLED,
        }

    def validate_production_configuration(self) -> None:
        """
        Validate production-critical configuration.

        Raises:
            ValueError: If a required production setting is missing or unsafe.
        """
        errors: list[str] = []

        if not self.SECRET_KEY:
            errors.append("SECRET_KEY is required in production.")

        if len(self.SECRET_KEY) < 32:
            errors.append(
                "SECRET_KEY must be at least 32 characters in production."
            )

        if self.SECRET_KEY.lower() in {
            "changeme",
            "change-me",
            "secret",
            "secretkey",
            "your-secret-key",
        }:
            errors.append(
                "SECRET_KEY must not use a placeholder value in production."
            )

        if self.DEBUG:
            errors.append("DEBUG must be disabled in production.")

        if "*" in self.TRUSTED_HOSTS:
            errors.append(
                "TRUSTED_HOSTS must not contain '*' in production."
            )

        if self.WORKFLOW_CHECKPOINT_BACKEND == "memory":
            errors.append(
                "WORKFLOW_CHECKPOINT_BACKEND must not use 'memory' "
                "in production."
            )

        if not self.WORKFLOW_CHECKPOINT_DATABASE_URL:
            errors.append(
                "WORKFLOW_CHECKPOINT_DATABASE_URL is required in production."
            )

        if (
            self.DEFAULT_LLM_PROVIDER == "openai"
            and not self.OPENAI_API_KEY
        ):
            errors.append(
                "OPENAI_API_KEY is required when OpenAI is the default "
                "LLM provider."
            )

        if (
            self.DEFAULT_LLM_PROVIDER == "anthropic"
            and not self.ANTHROPIC_API_KEY
        ):
            errors.append(
                "ANTHROPIC_API_KEY is required when Anthropic is the "
                "default LLM provider."
            )

        if (
            self.DEFAULT_LLM_PROVIDER == "google"
            and not self.GOOGLE_API_KEY
        ):
            errors.append(
                "GOOGLE_API_KEY is required when Google is the default "
                "LLM provider."
            )

        if (
            self.DEFAULT_LLM_PROVIDER == "azure_openai"
            and (
                not self.AZURE_OPENAI_API_KEY
                or not self.AZURE_OPENAI_ENDPOINT
                or not self.AZURE_OPENAI_DEPLOYMENT_NAME
            )
        ):
            errors.append(
                "Azure OpenAI requires AZURE_OPENAI_API_KEY, "
                "AZURE_OPENAI_ENDPOINT, and "
                "AZURE_OPENAI_DEPLOYMENT_NAME."
            )

        if (
            self.DOCUMENT_STORAGE_BACKEND == "s3"
            and (
                not self.S3_BUCKET_NAME
                or not self.S3_REGION
            )
        ):
            errors.append(
                "S3 document storage requires S3_BUCKET_NAME and S3_REGION."
            )

        if (
            self.DOCUMENT_STORAGE_BACKEND == "azure_blob"
            and (
                not self.AZURE_STORAGE_ACCOUNT_NAME
                or not self.AZURE_STORAGE_CONTAINER_NAME
            )
        ):
            errors.append(
                "Azure Blob document storage requires "
                "AZURE_STORAGE_ACCOUNT_NAME and "
                "AZURE_STORAGE_CONTAINER_NAME."
            )

        if (
            self.DOCUMENT_STORAGE_BACKEND == "gcs"
            and not self.GCS_BUCKET_NAME
        ):
            errors.append(
                "GCS document storage requires GCS_BUCKET_NAME."
            )

        if errors:
            raise ValueError(
                "Invalid production configuration: "
                + "; ".join(errors)
            )


def _is_test_run() -> bool:
    """Return whether the process is running under the test environment."""
    return (
        os.getenv("ENVIRONMENT") == "test"
        or os.getenv("APP_ENV") == "test"
    )


def get_settings() -> Settings:
    """
    Return the current application settings.

    Settings are intentionally not cached so environment changes made during
    tests or process startup are reflected on the next call.

    Test runs never read the local ``.env`` file, so developer secrets cannot
    leak into tests. All other runs load ``backend/.env`` in addition to the
    process environment, with real environment variables taking precedence.

    Returns:
        The validated application settings instance.
    """
    env_file = None if _is_test_run() else _ENV_FILE
    settings = Settings(_env_file=env_file)

    if settings.is_production:
        settings.validate_production_configuration()

    logger.info(
        "application_settings_loaded",
        **settings.get_safe_startup_diagnostics(),
    )

    return settings


def __getattr__(name: str) -> Any:
    """Provide a lazy module-level settings snapshot for legacy imports."""
    if name == "settings":
        return get_settings()

    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}"
    )