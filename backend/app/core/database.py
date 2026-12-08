"""
Async SQLAlchemy database engine, session management, and transaction helpers.

Architecture:
- `engine` owns connection pooling.
- `AsyncSessionLocal` creates request-scoped sessions.
- `get_db()` yields a session without committing automatically.
- Services explicitly commit when completing a successful unit of work.
- `get_transactional_session()` provides an all-or-nothing transaction for
  background jobs and batch operations.

Security rules:
- Never log or expose the full database URL, password, query string, or
  connection string.
- Redact credentials in diagnostics and error messages.
- Require PostgreSQL with the asyncpg driver outside tests.
- Use SQLite with aiosqlite only when `APP_ENV` is `test`.
- Use TLS in production unless an operator explicitly configures another SSL
  mode.
- Keep pool sizes bounded to prevent connection exhaustion.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, Final
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.core.config import settings

logger = logging.getLogger("agentic_bridge.database")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ASYNC_POSTGRES_SCHEME: Final[str] = "postgresql+asyncpg"
SQLITE_ASYNC_SCHEME: Final[str] = "sqlite+aiosqlite"

SUPPORTED_SSL_MODES: Final[tuple[str, ...]] = (
    "disable",
    "allow",
    "prefer",
    "require",
    "verify-ca",
    "verify-full",
)

DEFAULT_SSL_MODE_PRODUCTION: Final[str] = "require"
DEFAULT_SSL_MODE_NON_PRODUCTION: Final[str] = "prefer"

MIN_POOL_SIZE: Final[int] = 1
MAX_POOL_SIZE: Final[int] = 100

MIN_MAX_OVERFLOW: Final[int] = 0
MAX_MAX_OVERFLOW: Final[int] = 200

MIN_POOL_TIMEOUT_SECONDS: Final[int] = 1
MAX_POOL_TIMEOUT_SECONDS: Final[int] = 300

MIN_POOL_RECYCLE_SECONDS: Final[int] = 60
MAX_POOL_RECYCLE_SECONDS: Final[int] = 86_400

SENSITIVE_QUERY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "token",
        "api_key",
        "apikey",
        "authorization",
        "credential",
        "sslcert",
        "sslkey",
        "sslrootcert",
    }
)

REDACTED_CREDENTIAL: Final[str] = "[REDACTED]"
REDACTED_DATABASE_URL: Final[str] = "[REDACTED_DATABASE_URL]"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DatabaseNotConfiguredError(RuntimeError):
    """
    Raised when a valid asynchronous database URL cannot be resolved.

    This prevents the application from silently starting with an unusable
    database connection.
    """


# ---------------------------------------------------------------------------
# URL normalization and validation
# ---------------------------------------------------------------------------

def _normalize_async_database_url(
    raw_url: str | None,
) -> str:
    """
    Normalize supported asynchronous database URLs.


    PostgreSQL URLs are normalized to use the asyncpg driver. SQLite async
    URLs are accepted only when the application explicitly runs in test mode.


    Args:
        raw_url: Database URL supplied by configuration.


    Returns:
        A normalized asynchronous database URL.


    Raises:
        DatabaseNotConfiguredError: If the URL is missing, malformed, or uses
            an unsupported database scheme.
    """
    if raw_url is None or not isinstance(raw_url, str):
        raise DatabaseNotConfiguredError(
            "DATABASE_URL must be a PostgreSQL URL compatible with asyncpg."
        )


    url = raw_url.strip()


    if not url:
        raise DatabaseNotConfiguredError(
            "DATABASE_URL must not be empty."
        )


    try:
        parsed_url = urlsplit(url)
    except ValueError as exc:
        raise DatabaseNotConfiguredError(
            "DATABASE_URL is malformed."
        ) from exc


    scheme = parsed_url.scheme.strip().lower()


    if (
        settings.APP_ENV == "test"
        and scheme == SQLITE_ASYNC_SCHEME
    ):
        if not parsed_url.path or parsed_url.path == "/":
            raise DatabaseNotConfiguredError(
                "SQLite DATABASE_URL must include a database file path."
            )


        return url


    supported_postgres_schemes = {
        "postgres",
        "postgresql",
        "postgresql+psycopg",
        ASYNC_POSTGRES_SCHEME,
    }


    if scheme not in supported_postgres_schemes:
        raise DatabaseNotConfiguredError(
            "DATABASE_URL must use a supported PostgreSQL URL."
        )


    if not parsed_url.netloc:
        raise DatabaseNotConfiguredError(
            "DATABASE_URL must include a database host."
        )


    if "@" not in parsed_url.netloc:
        raise DatabaseNotConfiguredError(
            "DATABASE_URL must include database credentials."
        )



    credentials = parsed_url.netloc.split("@", 1)[0]



    if ":" not in credentials:
        raise DatabaseNotConfiguredError(
            "DATABASE_URL must include a password."
        )



    if scheme == ASYNC_POSTGRES_SCHEME:
        return url



    normalized_url = url.replace(
        f"{scheme}://",
        f"{ASYNC_POSTGRES_SCHEME}://",
        1,
    )



    return normalized_url


def _validate_database_url(
    database_url: str | None,
) -> str:
    """
    Validate that a database URL uses a supported asynchronous dialect.


    Args:
        database_url: Database URL to validate.


    Returns:
        The validated database URL.


    Raises:
        DatabaseNotConfiguredError: If the URL does not use a supported
            asynchronous database dialect.
    """
    if database_url is None or not isinstance(database_url, str):
        raise DatabaseNotConfiguredError(
            "DATABASE_URL must be a PostgreSQL URL compatible with asyncpg."
        )


    url = database_url.strip()


    if not url:
        raise DatabaseNotConfiguredError(
            "DATABASE_URL must not be empty."
        )


    try:
        parsed_url = urlsplit(url)
    except ValueError as exc:
        raise DatabaseNotConfiguredError(
            "DATABASE_URL is malformed."
        ) from exc


    scheme = parsed_url.scheme.strip().lower()


    if (
        settings.APP_ENV == "test"
        and scheme == SQLITE_ASYNC_SCHEME
    ):
        return _normalize_async_database_url(url)


    if scheme != ASYNC_POSTGRES_SCHEME:
        raise DatabaseNotConfiguredError(
            "DATABASE_URL must use the postgresql+asyncpg dialect."
        )


    return _normalize_async_database_url(url)

def _mask_database_url(
    database_url: str | None,
) -> str:
    """
    Return a database URL safe for diagnostics.

    Credentials and sensitive query parameters are redacted. The full URL is
    never returned or logged.

    Args:
        database_url: Database URL to mask.

    Returns:
        A redacted database URL.
    """
    if not database_url or not isinstance(database_url, str):
        return REDACTED_DATABASE_URL

    try:
        parsed_url = urlsplit(database_url.strip())
    except ValueError:
        return REDACTED_DATABASE_URL

    if not parsed_url.netloc:
        return REDACTED_DATABASE_URL

    safe_query_pairs: list[tuple[str, str]] = []

    try:
        for key, value in parse_qsl(
            parsed_url.query,
            keep_blank_values=True,
        ):
            if key.lower() in SENSITIVE_QUERY_KEYS:
                safe_query_pairs.append((key, REDACTED_CREDENTIAL))
            else:
                safe_query_pairs.append((key, value))
    except ValueError:
        safe_query_pairs = []

    safe_query = urlencode(safe_query_pairs)

    username = parsed_url.username or ""
    password = parsed_url.password or ""

    if username or password:
        netloc = f"{username or 'user'}:{REDACTED_CREDENTIAL}@"
        netloc += parsed_url.hostname or ""

        if parsed_url.port:
            netloc = f"{netloc}:{parsed_url.port}"
    else:
        netloc = parsed_url.netloc

    masked_url = urlunsplit(
        (
            parsed_url.scheme,
            netloc,
            parsed_url.path,
            safe_query,
            "",
        )
    )

    if password and password in masked_url:
        return REDACTED_DATABASE_URL

    return masked_url


# ---------------------------------------------------------------------------
# SSL and engine configuration
# ---------------------------------------------------------------------------


def _is_production_environment(
    environment: str | None,
) -> bool:
    """
    Return whether an environment name represents production.

    Args:
        environment: Environment name.

    Returns:
        `True` when the environment is production.
    """
    if not environment or not isinstance(environment, str):
        return False

    return environment.strip().lower() == "production"


def _get_ssl_mode(
    *,
    environment: str | None,
    configured_ssl_mode: str | None = None,
) -> str:
    """
    Resolve the PostgreSQL SSL mode.

    Production requires TLS by default. Non-production environments use
    `prefer` so local development remains straightforward while still using
    TLS when the server supports it.

    Args:
        environment: Deployment environment.
        configured_ssl_mode: Explicitly configured SSL mode.

    Returns:
        A supported PostgreSQL SSL mode.

    Raises:
        DatabaseNotConfiguredError: If the configured SSL mode is unsupported.
    """
    if configured_ssl_mode is not None:
        normalized_mode = configured_ssl_mode.strip().lower()

        if normalized_mode not in SUPPORTED_SSL_MODES:
            raise DatabaseNotConfiguredError(
                "Unsupported database SSL mode: "
                f"{configured_ssl_mode!r}."
            )

        return normalized_mode

    if _is_production_environment(environment):
        return DEFAULT_SSL_MODE_PRODUCTION

    return DEFAULT_SSL_MODE_NON_PRODUCTION


def _build_engine_arguments(
    *,
    environment: str | None,
    pool_size: int,
    max_overflow: int,
    pool_timeout_seconds: int,
    pool_recycle_seconds: int,
    database_echo: bool,
    configured_ssl_mode: str | None = None,
) -> dict[str, Any]:
    """
    Build bounded SQLAlchemy async-engine arguments for PostgreSQL.

    Args:
        environment: Deployment environment.
        pool_size: Base connection-pool size.
        max_overflow: Maximum temporary connections above the pool size.
        pool_timeout_seconds: Seconds to wait for a pooled connection.
        pool_recycle_seconds: Seconds before a connection is recycled.
        database_echo: Whether to emit SQL debugging output.
        configured_ssl_mode: Explicit PostgreSQL SSL mode.

    Returns:
        Keyword arguments for `create_async_engine`.

    Raises:
        DatabaseNotConfiguredError: If pool or SSL settings are invalid.
    """
    if not isinstance(pool_size, int) or isinstance(pool_size, bool):
        raise DatabaseNotConfiguredError(
            "Database pool size must be an integer."
        )

    if not MIN_POOL_SIZE <= pool_size <= MAX_POOL_SIZE:
        raise DatabaseNotConfiguredError(
            f"Database pool size must be between {MIN_POOL_SIZE} "
            f"and {MAX_POOL_SIZE}."
        )

    if not isinstance(max_overflow, int) or isinstance(max_overflow, bool):
        raise DatabaseNotConfiguredError(
            "Database max overflow must be an integer."
        )

    if not MIN_MAX_OVERFLOW <= max_overflow <= MAX_MAX_OVERFLOW:
        raise DatabaseNotConfiguredError(
            f"Database max overflow must be between {MIN_MAX_OVERFLOW} "
            f"and {MAX_MAX_OVERFLOW}."
        )

    if not isinstance(pool_timeout_seconds, int) or isinstance(
        pool_timeout_seconds,
        bool,
    ):
        raise DatabaseNotConfiguredError(
            "Database pool timeout must be an integer."
        )

    if not (
        MIN_POOL_TIMEOUT_SECONDS
        <= pool_timeout_seconds
        <= MAX_POOL_TIMEOUT_SECONDS
    ):
        raise DatabaseNotConfiguredError(
            f"Database pool timeout must be between "
            f"{MIN_POOL_TIMEOUT_SECONDS} and "
            f"{MAX_POOL_TIMEOUT_SECONDS} seconds."
        )

    if not isinstance(pool_recycle_seconds, int) or isinstance(
        pool_recycle_seconds,
        bool,
    ):
        raise DatabaseNotConfiguredError(
            "Database pool recycle interval must be an integer."
        )

    if not (
        MIN_POOL_RECYCLE_SECONDS
        <= pool_recycle_seconds
        <= MAX_POOL_RECYCLE_SECONDS
    ):
        raise DatabaseNotConfiguredError(
            f"Database pool recycle interval must be between "
            f"{MIN_POOL_RECYCLE_SECONDS} and "
            f"{MAX_POOL_RECYCLE_SECONDS} seconds."
        )

    ssl_mode = _get_ssl_mode(
        environment=environment,
        configured_ssl_mode=configured_ssl_mode,
    )

    return {
        "echo": bool(database_echo),
        "future": True,
        "pool_pre_ping": True,
        "pool_size": pool_size,
        "max_overflow": max_overflow,
        "pool_timeout": pool_timeout_seconds,
        "pool_recycle": pool_recycle_seconds,
        "connect_args": {
            # Prevent asyncpg from holding server-side prepared statements in
            # ways that can conflict with transaction-pooling proxies such as
            # PgBouncer.
            "statement_cache_size": 0,
            "ssl": ssl_mode,
        },
    }


def _build_sqlite_engine_arguments(
    *,
    database_echo: bool,
) -> dict[str, Any]:
    """
    Build SQLAlchemy async-engine arguments for SQLite test databases.

    SQLite does not support the PostgreSQL connection-pool settings or the
    asyncpg-specific connection arguments used by the production engine.

    Args:
        database_echo: Whether to emit SQL debugging output.

    Returns:
        Keyword arguments for `create_async_engine`.
    """
    return {
        "echo": bool(database_echo),
        "future": True,
    }


def _resolve_database_url() -> str:
    """
    Resolve the database URL from application settings.

    Returns:
        A normalized asynchronous database URL.

    Raises:
        DatabaseNotConfiguredError: If no valid database URL can be resolved.
    """
    if settings.DATABASE_URL:
        return _normalize_async_database_url(settings.DATABASE_URL)

    raise DatabaseNotConfiguredError(
        "DATABASE_URL is not configured."
    )


# ---------------------------------------------------------------------------
# Lazy engine and session factory
# ---------------------------------------------------------------------------

_engine: Any | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def _get_database_url() -> str:
    """Resolve and cache the normalized database URL."""
    return _resolve_database_url()


def _get_engine() -> Any:
    """Create the SQLAlchemy async engine on first use."""
    global _engine

    if _engine is not None:
        return _engine

    database_url = _get_database_url()
    is_sqlite = database_url.startswith(f"{SQLITE_ASYNC_SCHEME}://")

    if is_sqlite:
        engine_arguments = _build_sqlite_engine_arguments(
            database_echo=settings.DATABASE_ECHO,
        )
    else:
        engine_arguments = _build_engine_arguments(
            environment=settings.APP_ENV,
            pool_size=settings.DATABASE_POOL_SIZE,
            max_overflow=settings.DATABASE_MAX_OVERFLOW,
            pool_timeout_seconds=settings.DATABASE_POOL_TIMEOUT_SECONDS,
            pool_recycle_seconds=settings.DATABASE_POOL_RECYCLE_SECONDS,
            database_echo=settings.DATABASE_ECHO,
        )

    _engine = create_async_engine(
        database_url,
        **engine_arguments,
    )

    return _engine


def _get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Create the async session factory on first use."""
    global _session_factory

    if _session_factory is None:
        _session_factory = async_sessionmaker(
            bind=_get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
            autocommit=False,
        )

    return _session_factory


def __getattr__(name: str) -> Any:
    """
    Provide backward-compatible lazy access to database globals.

    This prevents database configuration errors from occurring during module
    import and allows tests to configure settings before the engine is created.
    """
    if name == "DATABASE_URL":
        return _get_database_url()

    if name == "engine":
        return _get_engine()

    if name == "AsyncSessionLocal":
        return _get_session_factory()

    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}"
    )


class Base(DeclarativeBase):
    """
    Declarative base for all SQLAlchemy ORM models.

    SQLAlchemy registers model tables and metadata through this shared base.
    """


# ---------------------------------------------------------------------------
# Session dependencies
# ---------------------------------------------------------------------------


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    Yield a request-scoped database session.

    This dependency does not commit automatically. Services should call
    `await session.commit()` after a successful unit of work.

    If an exception occurs, the session is rolled back before being closed.

    Yields:
        An async SQLAlchemy session.
    """
    async with _get_session_factory()() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


@asynccontextmanager
async def get_transactional_session() -> AsyncGenerator[
    AsyncSession,
    None,
]:
    """
    Provide a session with an explicit all-or-nothing transaction.

    Use this for background jobs, batch ingestion, and operations that must
    either fully succeed or fully roll back.

    Yields:
        An async SQLAlchemy session.

    Raises:
        SQLAlchemyError: If the transaction cannot be committed.
    """
    async with _get_session_factory()() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()

            logger.exception(
                "database_transaction_rolled_back",
            )

            raise


# ---------------------------------------------------------------------------
# Health checks and lifecycle
# ---------------------------------------------------------------------------


async def check_database_connection() -> bool:
    """
    Execute a lightweight connectivity check.

    Used by the `/ready` endpoint and container health checks.

    Returns:
        `True` when the database accepts a simple query; otherwise `False`.
    """
    try:
        engine = _get_engine()

        async with engine.connect() as connection:
            await connection.execute(text("SELECT 1"))

        return True

    except SQLAlchemyError:
        logger.exception(
            "database_connectivity_check_failed",
        )

        return False


async def dispose_engine() -> None:
    """
    Dispose all pooled database connections during application shutdown.

    This prevents lingering connections after the process exits.
    """
    global _engine
    global _session_factory

    if _engine is not None:
        await _engine.dispose()

    _engine = None
    _session_factory = None

    logger.info(
        "database_engine_disposed",
    )


# ---------------------------------------------------------------------------
# Safe diagnostics
# ---------------------------------------------------------------------------


def get_database_metadata() -> dict[str, Any]:
    """
    Return safe, non-secret database metadata for diagnostics.

    Never return or log the full database URL, password, or connection string.

    Returns:
        A dictionary of non-sensitive database diagnostics.
    """
    database_url = _get_database_url()
    engine = _get_engine()
    is_sqlite = database_url.startswith(f"{SQLITE_ASYNC_SCHEME}://")

    pool_status = getattr(engine.pool, "status", None)

    metadata: dict[str, Any] = {
        "database_scheme": (
            SQLITE_ASYNC_SCHEME
            if is_sqlite
            else ASYNC_POSTGRES_SCHEME
        ),
        "database_url": _mask_database_url(database_url),
        "environment": settings.APP_ENV,
        "echo": engine.echo,
        "pool_status": (
            pool_status() if callable(pool_status) else None
        ),
    }

    return metadata


def get_database_url_masked() -> str:
    """
    Return a redacted database URL for logs and health diagnostics.

    Returns:
        A database URL with credentials and sensitive query values redacted.
    """
    return _mask_database_url(_get_database_url())