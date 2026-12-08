"""
Application configuration.

Values are loaded from environment variables, backend/.env, and secret files.

Never commit real secrets, credentials, API keys, or database URLs.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    Field,
    SecretStr,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    NoDecode,
    SettingsConfigDict,
)
from sqlalchemy.engine import URL, make_url


BACKEND_DIR = Path(__file__).resolve().parents[1]
REPOSITORY_DIR = BACKEND_DIR.parent
ENV_FILE = BACKEND_DIR / ".env"

DOCKER_SECRETS_DIR = Path("/run/secrets")
LOCAL_SECRETS_DIR = REPOSITORY_DIR / "secrets"

# Only configure an existing directory to avoid missing-directory warnings.
SECRETS_DIR: Path | None = (
    DOCKER_SECRETS_DIR
    if DOCKER_SECRETS_DIR.is_dir()
    else (
        LOCAL_SECRETS_DIR
        if LOCAL_SECRETS_DIR.is_dir()
        else None
    )
)


Environment = Literal[
    "development",
    "test",
    "staging",
    "production",
]

LogLevel = Literal[
    "DEBUG",
    "INFO",
    "WARNING",
    "ERROR",
    "CRITICAL",
]

StringList = Annotated[list[str], NoDecode]


class Settings(BaseSettings):
    """Typed application settings with cached initialization."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        secrets_dir=SECRETS_DIR,
        case_sensitive=False,
        extra="ignore",
        hide_input_in_errors=True,
    )

    # ---------------------------------------------------------------------
    # Application
    # ---------------------------------------------------------------------

    APP_NAME: str = "AgenticBridge MCP"
    APP_ENV: Environment = "development"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    API_V1_PREFIX: str = "/api/v1"
    ENABLE_DOCS: bool = True
    ENABLE_METRICS: bool = True

    # ---------------------------------------------------------------------
    # Security
    # ---------------------------------------------------------------------

    # Development defaults only. Supply real secrets for deployments.
    SECRET_KEY: SecretStr = Field(
        default=SecretStr("change-me-in-production"),
        description="Secret used for signing tokens and sensitive values.",
    )

    JWT_SECRET_KEY: SecretStr = Field(
        default=SecretStr(
            "local-development-secret-key-with-at-least-32-characters"
        ),
        description="Secret used to sign JWT access, refresh, and service tokens.",
    )

    JWT_ALGORITHM: str = "HS256"
    JWT_ISSUER: str = "agentic-bridge-mcp"
    JWT_AUDIENCE: str = "agentic-bridge-mcp"

    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(
        default=30, ge=1, le=1_440
    )
    JWT_REFRESH_TOKEN_EXPIRE_DAYS: int = Field(
        default=14, ge=1, le=365
    )
    JWT_LEEWAY_SECONDS: int = Field(
        default=30, ge=0, le=300
    )

    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(
        default=30, ge=1, le=1_440
    )
    REFRESH_TOKEN_EXPIRE_DAYS: int = Field(
        default=30, ge=1, le=365
    )
    PASSWORD_RESET_TOKEN_EXPIRE_MINUTES: int = Field(
        default=30, ge=5, le=1_440
    )
    MAX_FAILED_LOGIN_ATTEMPTS: int = Field(
        default=5, ge=1, le=20
    )
    ACCOUNT_LOCKOUT_MINUTES: int = Field(
        default=15, ge=1, le=1_440
    )

    REQUIRE_MFA: bool = False

    ALLOWED_ORIGINS: StringList = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://localhost:5173",
        ],
    )
    ALLOWED_HOSTS: StringList = Field(
        default_factory=lambda: ["*"],
    )

    # ---------------------------------------------------------------------
    # Database
    # ---------------------------------------------------------------------

    DATABASE_URL: str | None = Field(
        default=None,
        repr=False,
    )

    # Used to build DATABASE_URL only when no explicit URL is supplied.
    # No database name is assumed, to avoid silently choosing application
    # data as the target for tests.
    POSTGRES_SERVER: str | None = None
    POSTGRES_PORT: int = Field(
        default=5432, ge=1, le=65_535
    )
    POSTGRES_USER: str | None = None
    POSTGRES_PASSWORD: SecretStr | None = None
    POSTGRES_DB: str | None = None

    DB_ECHO: bool = False

    DB_POOL_SIZE: int = Field(
        default=10, ge=1, le=100
    )
    DB_MAX_OVERFLOW: int = Field(
        default=20, ge=0, le=200
    )
    DB_POOL_TIMEOUT_SECONDS: int = Field(
        default=30, ge=1, le=300
    )
    DB_POOL_RECYCLE_SECONDS: int = Field(
        default=1_800, ge=60, le=86_400
    )

    DB_POOL_PRE_PING: bool = True

    DB_STATEMENT_TIMEOUT_SECONDS: int = Field(
        default=30, ge=1, le=600
    )

    # ---------------------------------------------------------------------
    # Redis / cache / queues
    # ---------------------------------------------------------------------

    REDIS_URL: str | None = Field(default=None, repr=False)
    CACHE_ENABLED: bool = False
    CACHE_DEFAULT_TTL_SECONDS: int = Field(
        default=300, ge=1, le=86_400
    )
    TASK_QUEUE_URL: str | None = Field(default=None, repr=False)

    # ---------------------------------------------------------------------
    # Observability
    # ---------------------------------------------------------------------

    LOG_LEVEL: LogLevel = "INFO"
    LOG_FORMAT_JSON: bool = True
    LOG_REQUESTS: bool = True
    SENTRY_DSN: str | None = Field(default=None, repr=False)
    METRICS_ENABLED: bool = True

    # ---------------------------------------------------------------------
    # Rate limiting
    # ---------------------------------------------------------------------

    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_REQUESTS_PER_MINUTE: int = Field(
        default=120, ge=1, le=100_000
    )
    RATE_LIMIT_BURST: int = Field(
        default=20, ge=1, le=10_000
    )

    # ---------------------------------------------------------------------
    # LLM providers and integrations
    # ---------------------------------------------------------------------

    OPENAI_API_KEY: SecretStr | None = None
    ANTHROPIC_API_KEY: SecretStr | None = None
    FIGMA_ACCESS_TOKEN: SecretStr | None = None
    WORDPRESS_APPLICATION_PASSWORD: SecretStr | None = None

    DEFAULT_LLM_PROVIDER: Literal["openai", "anthropic"] = "openai"
    DEFAULT_LLM_MODEL: str = "gpt-4o-mini"

    LLM_TIMEOUT_SECONDS: int = Field(
        default=60, ge=1, le=600
    )
    LLM_MAX_RETRIES: int = Field(
        default=3, ge=0, le=10
    )
    LLM_MAX_TOKENS: int = Field(
        default=4_096, ge=1, le=1_000_000
    )

    # ---------------------------------------------------------------------
    # Embeddings / vector search
    # ---------------------------------------------------------------------

    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIMENSIONS: int = Field(
        default=1_536, ge=1, le=10_000
    )
    EMBEDDING_BATCH_SIZE: int = Field(
        default=100, ge=1, le=1_000
    )
    VECTOR_SEARCH_TOP_K: int = Field(
        default=10, ge=1, le=100
    )
    VECTOR_SEARCH_SCORE_THRESHOLD: float = Field(
        default=0.0, ge=0.0, le=1.0
    )

    # ---------------------------------------------------------------------
    # Ingestion
    # ---------------------------------------------------------------------

    INGESTION_BATCH_SIZE: int = Field(
        default=10, ge=1, le=100
    )
    MAX_UPLOAD_SIZE_MB: int = Field(
        default=20, ge=1, le=200
    )
    DOCUMENT_CHUNK_SIZE: int = Field(
        default=1_000, ge=100, le=10_000
    )
    DOCUMENT_CHUNK_OVERLAP: int = Field(
        default=150, ge=0, le=2_000
    )

    # ---------------------------------------------------------------------
    # Webhooks
    # ---------------------------------------------------------------------

    WEBHOOK_TIMEOUT_SECONDS: int = Field(
        default=10, ge=1, le=120
    )
    WEBHOOK_MAX_ATTEMPTS: int = Field(
        default=5, ge=1, le=20
    )
    WEBHOOK_RETRY_BASE_DELAY_SECONDS: int = Field(
        default=5, ge=1, le=3_600
    )

    # ---------------------------------------------------------------------
    # Retention
    # ---------------------------------------------------------------------

    RETENTION_ENABLED: bool = True
    RETENTION_BATCH_SIZE: int = Field(
        default=1_000, ge=1, le=100_000
    )
    RETENTION_MAX_RUNTIME_MINUTES: int = Field(
        default=60, ge=1, le=1_440
    )

    # ---------------------------------------------------------------------
    # Validators
    # ---------------------------------------------------------------------

    @field_validator(
        "ALLOWED_ORIGINS",
        "ALLOWED_HOSTS",
        mode="before",
    )
    @classmethod
    def parse_string_list(cls, value: object) -> object:
        """Accept JSON arrays or comma-separated strings."""
        if not isinstance(value, str):
            return value

        value = value.strip()

        if not value:
            return []

        if value.startswith("["):
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                raise ValueError(
                    "Expected a valid JSON array of strings."
                ) from None

            if not isinstance(parsed, list) or not all(
                isinstance(item, str) for item in parsed
            ):
                raise ValueError(
                    "Expected a JSON array containing only strings."
                )

            return [
                item.strip()
                for item in parsed
                if item.strip()
            ]

        return [
            item.strip()
            for item in value.split(",")
            if item.strip()
        ]

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def validate_database_url(
        cls,
        value: object,
        info: ValidationInfo,
    ) -> str | None:
        """
        Validate and normalize database URLs.

        PostgreSQL URLs are normalized for SQLAlchemy asyncpg. SQLite is
        permitted only when the application explicitly runs in test mode.
        """
        if value is None:
            return None

        if not isinstance(value, str):
            raise ValueError(
                "DATABASE_URL must be a connection string."
            )

        normalized_url = value.strip()

        if not normalized_url:
            return None

        app_env = info.data.get("APP_ENV")

        if (
            app_env == "test"
            and normalized_url.startswith("sqlite+aiosqlite://")
        ):
            return normalized_url

        try:
            url = make_url(normalized_url)

            if url.drivername not in {
                "postgres",
                "postgresql",
                "postgresql+asyncpg",
            }:
                raise ValueError

            if not url.host or not url.database:
                raise ValueError

            # Accessing port also checks whether it is numeric.
            if url.port is not None and not 1 <= url.port <= 65_535:
                raise ValueError

            return url.set(
                drivername="postgresql+asyncpg"
            ).render_as_string(hide_password=False)

        except (ValueError, TypeError):
            raise ValueError(
                "DATABASE_URL must be a valid PostgreSQL URL "
                "compatible with asyncpg, including a host "
                "and database name."
            ) from None
        except Exception as exc:
            # SQLAlchemy raises ArgumentError for malformed URL syntax.
            from sqlalchemy.exc import ArgumentError

            if not isinstance(exc, ArgumentError):
                raise

            raise ValueError(
                "DATABASE_URL must be a valid PostgreSQL URL "
                "compatible with asyncpg."
            ) from None

    @field_validator(
        "POSTGRES_SERVER",
        "POSTGRES_USER",
        "POSTGRES_DB",
        mode="before",
    )
    @classmethod
    def normalize_optional_text(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip() or None

        return value

    @model_validator(mode="after")
    def build_database_url(self) -> Self:
        """Build a URL from complete POSTGRES_* configuration if needed."""
        if self.DATABASE_URL:
            return self

        if (
            self.POSTGRES_SERVER
            and self.POSTGRES_USER
            and self.POSTGRES_DB
            and self.POSTGRES_PASSWORD is not None
        ):
            password = self.POSTGRES_PASSWORD.get_secret_value()

            if password:
                self.DATABASE_URL = URL.create(
                    drivername="postgresql+asyncpg",
                    username=self.POSTGRES_USER,
                    password=password,
                    host=self.POSTGRES_SERVER,
                    port=self.POSTGRES_PORT,
                    database=self.POSTGRES_DB,
                ).render_as_string(hide_password=False)

        return self

    # ---------------------------------------------------------------------
    # Compatibility properties
    # ---------------------------------------------------------------------

    @property
    def environment(self) -> str:
        return self.APP_ENV

    @property
    def cors_origins(self) -> list[str]:
        return self.ALLOWED_ORIGINS

    @property
    def log_level(self) -> str:
        return self.LOG_LEVEL

    @property
    def is_production(self) -> bool:
        return self.APP_ENV == "production"

    @property
    def is_staging(self) -> bool:
        return self.APP_ENV == "staging"

    @property
    def is_development(self) -> bool:
        return self.APP_ENV == "development"

    @property
    def is_test(self) -> bool:
        return self.APP_ENV == "test"

    @property
    def sqlalchemy_database_uri(self) -> str:
        if not self.DATABASE_URL:
            raise ValueError(
                "Database configuration is missing. Set DATABASE_URL "
                "or provide POSTGRES_SERVER, POSTGRES_USER, "
                "POSTGRES_PASSWORD, and POSTGRES_DB."
            )

        return self.DATABASE_URL


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


settings = get_settings()

APP_VERSION: str = settings.APP_VERSION


__all__ = [
    "APP_VERSION",
    "Environment",
    "LogLevel",
    "Settings",
    "get_settings",
    "settings",
]