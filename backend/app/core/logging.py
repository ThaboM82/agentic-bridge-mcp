"""
Structured logging configuration.


Logs are emitted to stdout:
- JSON in staging, production, test, and other non-local environments.
- Console output in local/development when JSON is not requested.


Security policy:
- Use stable event identifiers rather than free-form messages.
- Never pass credentials, customer content, prompts, generated code,
  request bodies, or provider payloads to log calls.
- Raw exception messages, tracebacks, and stack information are omitted.
- Standard-library positional message arguments are not rendered.
- Sensitive structured keys and common credential patterns are redacted.
- Nested data is bounded and arbitrary objects are not stringified.
- content_type is retained as string metadata, not as a content container.


Redaction is defense in depth. It cannot reliably identify every secret
or every form of customer content in otherwise ordinary string fields.


Call configure_logging() during application startup. Do not call it
automatically when importing this module.
"""


from __future__ import annotations


import logging
import math
import re
import sys
from collections.abc import Mapping
from itertools import islice
from typing import Any
from uuid import UUID


import structlog


from app.config import settings


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


LOG_RECORD_RESERVED_FIELDS: frozenset[str] = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "taskName",
        "message",
        "asctime",
    }
)


DEFAULT_NOISY_LOGGERS: tuple[str, ...] = (
    "uvicorn.access",
    "uvicorn.error",
    "sqlalchemy.engine",
    "sqlalchemy.pool",
    "httpx",
    "httpcore",
    "openai",
    "anthropic",
    "asyncio",
)


SENSITIVE_LOG_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "password",
        "passwd",
        "secret",
        "secret_key",
        "token",
        "access_token",
        "refresh_token",
        "id_token",
        "client_secret",
        "private_key",
        "database_url",
        "connection_string",
        "cookie",
        "set_cookie",
        "prompt",
        "completion",
        "messages",
        "embedding",
        "vector",
        "generated_code",
        "stack_trace",
        "traceback",
        "request_body",
        "response_body",
        "body",
        "payload",
        "document_content",
        "raw_brief_text",
        "exception",
    }
)


SENSITIVE_KEY_FRAGMENTS: tuple[str, ...] = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "cookie",
    "signed_url",
    "storage_url",
    "file_url",
    "download_url",
    "database_url",
    "connection_string",
    "private_key",
    "prompt",
    "completion",
    "messages",
    "input",
    "output",
    "embedding",
    "vector",
    "generated_code",
    "stack_trace",
    "traceback",
    "request_body",
    "response_body",
    "payload",
    "content",
)


REDACTED_VALUE = "[REDACTED]"
UNSERIALIZABLE_VALUE = "[UNSERIALIZABLE]"
TRUNCATED_VALUE = "[TRUNCATED]"
CIRCULAR_VALUE = "[CIRCULAR]"
NONFINITE_VALUE = "[NONFINITE]"


MAX_LOG_STRING_CHARS = 2_000
MAX_LOG_KEY_CHARS = 128
MAX_LOG_MAPPING_ITEMS = 50
MAX_LOG_SEQUENCE_ITEMS = 50
MAX_LOG_DEPTH = 6
MAX_LOG_EVENT_CHARS = 128


_HANDLER_MARKER = "_agentic_bridge_logging_handler"


_EVENT_PATTERN = re.compile(
    rf"[a-z][a-z0-9_]{{0,{MAX_LOG_EVENT_CHARS - 1}}}\Z"
)
_KEY_PATTERN = re.compile(
    rf"[A-Za-z_][A-Za-z0-9_.-]{{0,{MAX_LOG_KEY_CHARS - 1}}}\Z"
)


_CREDENTIAL_ASSIGNMENT_PATTERN = re.compile(
    r"""
    \b
    (
        api[_-]?key
        |password
        |passwd
        |secret
        |client[_-]?secret
        |access[_-]?token
        |refresh[_-]?token
        |authorization
    )
    \s*[:=]\s*
    (?:"[^"]*"|'[^']*'|[^\s,;]+)
    """,
    re.IGNORECASE | re.VERBOSE,
)


_BEARER_PATTERN = re.compile(
    r"\bBearer\s+[A-Za-z0-9._~+/=-]+",
    re.IGNORECASE,
)


_JWT_PATTERN = re.compile(
    r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b"
)


_PROVIDER_KEY_PATTERN = re.compile(
    r"\bsk-[A-Za-z0-9_-]{8,}\b"
)


_URL_PATTERN = re.compile(
    r"\b[a-z][a-z0-9+.-]*://[^\s<>\"']+",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------


def _normalize_key(key: str) -> str:
    """Normalize a field name for sensitivity checks."""
    return key.strip().lower().replace("-", "_")


def _is_sensitive_key(key: Any) -> bool:
    """Check string keys without invoking arbitrary object conversion."""
    if not isinstance(key, str):
        return True

    normalized = _normalize_key(key)

    # MIME-type metadata is not document or request content.
    if normalized == "content_type":
        return False

    return (
        normalized in SENSITIVE_LOG_KEYS
        or any(
            fragment in normalized
            for fragment in SENSITIVE_KEY_FRAGMENTS
        )
    )


def _sanitize_text(value: str) -> str:
    """Bound text and redact common credential and URL patterns."""
    bounded = value[:MAX_LOG_STRING_CHARS]

    bounded = _CREDENTIAL_ASSIGNMENT_PATTERN.sub(
        lambda match: f"{match.group(1)}={REDACTED_VALUE}",
        bounded,
    )
    bounded = _BEARER_PATTERN.sub(
        f"Bearer {REDACTED_VALUE}",
        bounded,
    )
    bounded = _JWT_PATTERN.sub(
        REDACTED_VALUE,
        bounded,
    )
    bounded = _PROVIDER_KEY_PATTERN.sub(
        REDACTED_VALUE,
        bounded,
    )
    bounded = _URL_PATTERN.sub(
        "[REDACTED_URL]",
        bounded,
    )

    if len(value) > MAX_LOG_STRING_CHARS:
        bounded = (
            bounded[
                : MAX_LOG_STRING_CHARS - len(TRUNCATED_VALUE)
            ]
            + TRUNCATED_VALUE
        )

    return bounded[:MAX_LOG_STRING_CHARS]


def _sanitize_value(
    value: Any,
    *,
    depth: int,
    ancestors: set[int],
) -> Any:
    """Produce bounded JSON-safe values without arbitrary repr calls."""
    if value is None or isinstance(value, bool):
        return value

    if isinstance(value, str):
        return _sanitize_text(value)

    if isinstance(value, int):
        if -(2**63) <= value <= 2**63 - 1:
            return value

        return TRUNCATED_VALUE

    if isinstance(value, float):
        return (
            value
            if math.isfinite(value)
            else NONFINITE_VALUE
        )

    if isinstance(value, bytes):
        return REDACTED_VALUE

    if depth >= MAX_LOG_DEPTH:
        return TRUNCATED_VALUE

    if isinstance(value, Mapping):
        identity = id(value)

        if identity in ancestors:
            return CIRCULAR_VALUE

        ancestors.add(identity)

        try:
            return _sanitize_mapping(
                value,
                depth=depth + 1,
                ancestors=ancestors,
            )
        finally:
            ancestors.remove(identity)

    if isinstance(value, (list, tuple)):
        identity = id(value)

        if identity in ancestors:
            return CIRCULAR_VALUE

        ancestors.add(identity)

        try:
            return [
                _sanitize_value(
                    item,
                    depth=depth + 1,
                    ancestors=ancestors,
                )
                for item in islice(
                    value,
                    MAX_LOG_SEQUENCE_ITEMS,
                )
            ]
        finally:
            ancestors.remove(identity)

    return UNSERIALIZABLE_VALUE


def _sanitize_field(
    key: str,
    value: Any,
    *,
    depth: int,
    ancestors: set[int],
) -> Any:
    """Apply field-specific policy before generic value sanitization."""
    if _is_sensitive_key(key):
        return REDACTED_VALUE

    if _normalize_key(key) == "content_type":
        if not isinstance(value, str):
            return REDACTED_VALUE

        return _sanitize_text(value)

    return _sanitize_value(
        value,
        depth=depth,
        ancestors=ancestors,
    )


def _sanitize_mapping(
    mapping: Mapping,
    *,
    depth: int,
    ancestors: set[int],
) -> dict[str, Any]:
    """Sanitize a bounded mapping while preserving valid field names."""
    result: dict[str, Any] = {}

    for key, value in islice(
        mapping.items(),
        MAX_LOG_MAPPING_ITEMS,
    ):
        if not isinstance(key, str):
            continue

        normalized_key = key.strip()

        if not _KEY_PATTERN.fullmatch(normalized_key):
            continue

        result[normalized_key] = _sanitize_field(
            normalized_key,
            value,
            depth=depth,
            ancestors=ancestors,
        )

    return result


def _redact_mapping(
    mapping: dict[Any, Any],
) -> dict[str, Any]:
    """Return a sanitized copy without mutating the source mapping."""
    return _sanitize_mapping(
        mapping,
        depth=0,
        ancestors={id(mapping)},
    )


def redact_sensitive_values(
    logger: Any,
    method_name: str,
    event_dict: structlog.types.EventDict,
) -> structlog.types.EventDict:
    """Sanitize the final event immediately before rendering."""
    return _redact_mapping(event_dict)


class SensitiveLogFilter(logging.Filter):
    """
    Sanitize standard-library extra attributes.


    Final rendering also sanitizes events. This filter does not render
    messages or stringify positional arguments.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Sanitize extra attributes in place and retain the record."""
        for key in list(record.__dict__):
            if key in LOG_RECORD_RESERVED_FIELDS:
                continue

            # Structlog uses these values to transport formatter metadata.
            if key in {"_logger", "_name"}:
                continue

            record.__dict__[key] = _sanitize_field(
                key,
                record.__dict__[key],
                depth=0,
                ancestors=set(),
            )

        return True


sensitive_log_filter = SensitiveLogFilter()


# ---------------------------------------------------------------------------
# Workflow context
# ---------------------------------------------------------------------------

def bind_workflow_context(
    workflow_id: str | UUID | None,
) -> None:
    """
    Bind the active workflow execution identifier to structured-log context.

    Args:
        workflow_id: Workflow execution identifier, or `None` to clear it.
    """
    if workflow_id is None:
        structlog.contextvars.unbind_contextvars(
            "workflow_id",
        )
        return

    normalized_workflow_id = str(workflow_id).strip()

    if not normalized_workflow_id:
        structlog.contextvars.unbind_contextvars(
            "workflow_id",
        )
        return

    structlog.contextvars.bind_contextvars(
        workflow_id=normalized_workflow_id,
    )


# ---------------------------------------------------------------------------
# Event processors
# ---------------------------------------------------------------------------

def add_service_context(
    logger: Any,
    method_name: str,
    event_dict: structlog.types.EventDict,
) -> structlog.types.EventDict:
    """Attach application-controlled service metadata."""
    event_dict["service"] = settings.APP_NAME
    event_dict["environment"] = settings.APP_ENV
    event_dict["version"] = settings.APP_VERSION

    return event_dict


def normalize_event_name(
    logger: Any,
    method_name: str,
    event_dict: structlog.types.EventDict,
) -> structlog.types.EventDict:
    """
    Accept bounded event identifiers and discard free-form messages.


    Valid examples:
    - workflow_completed
    - database_query_failed


    Sentences and interpolated messages become unstructured_log.
    """
    event = event_dict.get("event")

    if isinstance(event, str):
        normalized = event.strip().lower()
        sanitized = _sanitize_text(normalized)

        if (
            sanitized == normalized
            and _EVENT_PATTERN.fullmatch(normalized)
        ):
            event_dict["event"] = normalized
            return event_dict

    event_dict["event"] = "unstructured_log"
    return event_dict


def _remove_exception_details(
    logger: Any,
    method_name: str,
    event_dict: structlog.types.EventDict,
) -> structlog.types.EventDict:
    """Retain exception class names, never messages or tracebacks."""
    exception_info = event_dict.pop("exc_info", None)
    record = event_dict.get("_record")

    if exception_info is None and isinstance(
        record,
        logging.LogRecord,
    ):
        exception_info = record.exc_info

    exception_type = None

    if exception_info is True:
        exception_info = sys.exc_info()

    if isinstance(exception_info, BaseException):
        exception_type = type(exception_info)

    elif (
        isinstance(exception_info, tuple)
        and len(exception_info) == 3
        and isinstance(exception_info[0], type)
        and issubclass(exception_info[0], BaseException)
    ):
        exception_type = exception_info[0]

    if exception_type is not None:
        event_dict["exception_type"] = exception_type.__name__

    for key in (
        "exception",
        "exc_text",
        "stack",
        "stack_info",
        "stack_trace",
        "traceback",
        "positional_args",
    ):
        event_dict.pop(key, None)

    return event_dict


def _build_shared_processors() -> list[structlog.types.Processor]:
    """Build the enrichment chain used by all formatted events."""
    return [
        structlog.contextvars.merge_contextvars,
        add_service_context,
        normalize_event_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(
            fmt="iso",
            utc=True,
        ),
        _remove_exception_details,
    ]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _resolve_log_level() -> int:
    """Resolve a recognized log level, defaulting to INFO."""
    value = settings.LOG_LEVEL

    if isinstance(value, int) and not isinstance(value, bool):
        if value in {
            logging.DEBUG,
            logging.INFO,
            logging.WARNING,
            logging.ERROR,
            logging.CRITICAL,
        }:
            return value

        return logging.INFO

    if not isinstance(value, str):
        return logging.INFO

    levels = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "WARN": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
        "FATAL": logging.CRITICAL,
    }

    return levels.get(
        value.strip().upper(),
        logging.INFO,
    )


def _use_console_renderer() -> bool:
    """Return whether local console output was requested."""
    environment = settings.APP_ENV

    if not isinstance(environment, str):
        return False

    return (
        environment.strip().lower()
        in {"local", "development"}
        and not settings.LOG_FORMAT_JSON
    )


def _build_renderer() -> structlog.types.Processor:
    """Use console output only in local/development when requested."""
    if _use_console_renderer():
        is_tty = getattr(
            sys.stdout,
            "isatty",
            lambda: False,
        )

        return structlog.dev.ConsoleRenderer(
            colors=bool(is_tty()),
        )

    return structlog.processors.JSONRenderer(
        ensure_ascii=False,
        allow_nan=False,
    )


def _build_handler() -> logging.Handler:
    """Build the stdout formatter for structlog and stdlib events."""
    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=[
            structlog.stdlib.ExtraAdder(),
        ],
        processors=[
            *_build_shared_processors(),
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            redact_sensitive_values,
            _build_renderer(),
        ],
        use_get_message=False,
        pass_foreign_args=False,
        keep_exc_info=False,
        keep_stack_info=False,
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    handler.addFilter(sensitive_log_filter)
    setattr(handler, _HANDLER_MARKER, True)

    return handler


def _configure_uvicorn_loggers(
    handler: logging.Handler,
) -> None:
    """
    Route Uvicorn records through the root handler exactly once.


    The handler argument is retained for compatibility. Uvicorn loggers
    propagate to the configured root instead of attaching it directly.
    """
    for name in (
        "uvicorn",
        "uvicorn.error",
        "uvicorn.access",
    ):
        target = logging.getLogger(name)
        target.handlers.clear()
        target.propagate = True
        target.disabled = False


def configure_logging() -> None:
    """
    Configure stdout logging during application startup.


    Repeated calls replace the application's root handler instead of
    accumulating duplicate handlers.


    Existing root handlers are detached. Only handlers created by this
    module are closed.
    """
    level = _resolve_log_level()

    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )

    handler = _build_handler()
    root = logging.getLogger()

    previous_handlers = list(root.handlers)

    for previous in previous_handlers:
        root.removeHandler(previous)

    root.addHandler(handler)
    root.setLevel(level)

    _configure_uvicorn_loggers(handler)

    for name in DEFAULT_NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    # Keep normal server lifecycle events at the application log level.
    logging.getLogger("uvicorn").setLevel(level)
    logging.getLogger("uvicorn.error").setLevel(level)

    logging.getLogger("sqlalchemy.engine").setLevel(
        logging.INFO
        if settings.DB_ECHO
        else logging.WARNING
    )

    for previous in previous_handlers:
        if getattr(previous, _HANDLER_MARKER, False):
            previous.close()

    get_logger(__name__).info(
        "logging_configured",
        log_level=logging.getLevelName(level),
        json_format=not _use_console_renderer(),
    )


# ---------------------------------------------------------------------------
# Logger factory
# ---------------------------------------------------------------------------

def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a structured logger using a non-empty logger name."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(
            "Logger name must be a non-empty string."
        )

    return structlog.get_logger(name.strip())


def get_module_logger(module: str) -> structlog.stdlib.BoundLogger:
    """Return a logger under the agentic_bridge namespace."""
    if not isinstance(module, str) or not module.strip():
        raise ValueError(
            "Module name must not be empty."
        )

    normalized = module.strip().removeprefix("app.")

    if not normalized:
        raise ValueError(
            "Module name must not be empty."
        )

    if normalized.startswith("agentic_bridge."):
        return get_logger(normalized)

    return get_logger(
        f"agentic_bridge.{normalized}"
    )


# ---------------------------------------------------------------------------
# Public exports
# ---------------------------------------------------------------------------

__all__ = [
    "DEFAULT_NOISY_LOGGERS",
    "LOG_RECORD_RESERVED_FIELDS",
    "REDACTED_VALUE",
    "SENSITIVE_KEY_FRAGMENTS",
    "SENSITIVE_LOG_KEYS",
    "SensitiveLogFilter",
    "add_service_context",
    "bind_workflow_context",
    "configure_logging",
    "get_logger",
    "get_module_logger",
    "normalize_event_name",
    "redact_sensitive_values",
    "sensitive_log_filter",
]