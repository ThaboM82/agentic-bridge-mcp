"""
MCP server error handling and sanitization.

This module provides stable error codes, HTTP status mapping, safe user-facing
messages, retryability metadata, sensitive-value redaction, structured error
responses, and the MCP tool error boundary.

Security rules:
- Never expose internal exception details, database values, SQL, credentials,
  storage URLs, customer PII, prompts, completions, embeddings, or generated
  file contents.
- Preserve only intentional, user-safe validation and domain-error messages.
- Redact sensitive keys and known credential, database, token, and signed-URL
  patterns before logging or returning diagnostic data.
- Keep tool boundaries thin: business rules belong in application services.
"""

from __future__ import annotations

import functools
import logging
import re
from typing import Any, Awaitable, Callable

from app.core.exceptions import (
    AppError,
    AuthenticationError,
    AuthorizationError,
    ExternalProviderError,
    NotFoundError,
    ProviderTimeoutError,
    RateLimitError,
    ValidationError,
    WorkflowStateError,
)


logger = logging.getLogger(
    "agentic_bridge.mcp_server.errors",
)


REDACTED_VALUE = "[REDACTED]"
UNSERIALIZABLE_VALUE = "[UNSERIALIZABLE]"

DEFAULT_INTERNAL_ERROR_MESSAGE = (
    "The requested MCP operation failed due to an unexpected server error."
)
DEFAULT_PROVIDER_TIMEOUT_MESSAGE = (
    "The requested operation timed out while communicating with an "
    "external provider."
)
DEFAULT_EXTERNAL_PROVIDER_MESSAGE = (
    "An external provider is temporarily unavailable."
)

ERROR_STATUS_CODES = {
    ValidationError: 422,
    AuthenticationError: 401,
    AuthorizationError: 403,
    NotFoundError: 404,
    RateLimitError: 429,
    ProviderTimeoutError: 504,
    ExternalProviderError: 502,
    WorkflowStateError: 400,
}

ERROR_CODES = {
    ValidationError: "validation_error",
    AuthenticationError: "authentication_error",
    AuthorizationError: "authorization_error",
    NotFoundError: "not_found",
    RateLimitError: "rate_limit_exceeded",
    ProviderTimeoutError: "provider_timeout",
    ExternalProviderError: "external_provider_error",
    WorkflowStateError: "workflow_error",
}

RETRYABLE_ERROR_TYPES = (
    ProviderTimeoutError,
    ExternalProviderError,
    RateLimitError,
)

RETRY_AFTER_SECONDS = {
    RateLimitError: 60,
    ProviderTimeoutError: 30,
    ExternalProviderError: 30,
}

SENSITIVE_METADATA_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "api-key",
        "password",
        "secret",
        "token",
        "access_token",
        "refresh_token",
        "authorization",
        "credential",
        "credentials",
        "cookie",
        "private_key",
        "database_url",
        "connection_string",
        "prompt",
        "completion",
        "messages",
        "input",
        "output",
        "embedding",
        "vector",
        "generated_code",
        "signed_url",
        "storage_url",
        "file_url",
        "download_url",
    }
)

SENSITIVE_VALUE_PATTERNS = [
    re.compile(
        r"(?i)(api[_-]?key\s*=\s*)\S+",
    ),
    re.compile(
        r"(?i)(password\s*=\s*)\S+",
    ),
    re.compile(
        r"(?i)(token\s*=\s*)\S+",
    ),
    re.compile(
        r"(?i)(bearer\s+)\S+",
    ),
    re.compile(
        r"(?i)(postgres(?:ql)?://[^:/\s]+:)[^@/\s]+@",
    ),
    re.compile(
        r"(?i)(redis://[^:/\s]+:)[^@/\s]+@",
    ),
    re.compile(
        r"(?i)(signature=)[^&\s]+",
    ),
]

UNSERIALIZABLE_TOOL_RESULT_KEYS = frozenset(
    {
        "generated_code",
        "generated_code_files",
        "file_contents",
        "files",
        "embeddings",
        "vectors",
    }
)


def get_error_status_code(
    error: Exception,
) -> int:
    """Return the HTTP status code associated with an error."""
    if isinstance(error, ValidationError):
        return 422

    if isinstance(error, AuthenticationError):
        return 401

    if isinstance(error, AuthorizationError):
        return 403

    if isinstance(error, NotFoundError):
        return 404

    if isinstance(error, RateLimitError):
        return 429

    if isinstance(error, ProviderTimeoutError):
        return 504

    if isinstance(error, ExternalProviderError):
        return 502

    if isinstance(error, WorkflowStateError):
        return 400

    if type(error) is AppError:
        return 500

    if isinstance(error, AppError):
        return getattr(
            error,
            "status_code",
            500,
        )

    return 500


def get_error_code(
    error: Exception,
) -> str:
    """Return a stable, user-safe error code."""
    for error_type, error_code in ERROR_CODES.items():
        if isinstance(error, error_type):
            return error_code

    custom_code = getattr(
        error,
        "code",
        None,
    )

    if isinstance(custom_code, str) and custom_code:
        return custom_code

    return "internal_error"


def get_safe_error_message(
    error: Exception,
) -> str:
    """Return a safe, user-facing error message."""
    if isinstance(error, ProviderTimeoutError):
        return DEFAULT_PROVIDER_TIMEOUT_MESSAGE

    if isinstance(error, ExternalProviderError):
        return DEFAULT_EXTERNAL_PROVIDER_MESSAGE

    if isinstance(
        error,
        (
            ValidationError,
            AuthenticationError,
            AuthorizationError,
            NotFoundError,
            RateLimitError,
            WorkflowStateError,
        ),
    ):
        return sanitize_error_message(
            str(error),
        )

    return DEFAULT_INTERNAL_ERROR_MESSAGE


def is_retryable_error(
    error: Exception,
) -> bool:
    """Return whether an error is safe to retry."""
    return isinstance(
        error,
        RETRYABLE_ERROR_TYPES,
    )


def get_retry_after_seconds(
    error: Exception,
) -> int | None:
    """Return the recommended retry-after interval, if applicable."""
    for error_type, retry_after in RETRY_AFTER_SECONDS.items():
        if isinstance(error, error_type):
            return retry_after

    return None


def sanitize_error_message(
    message: str | None,
) -> str:
    """
    Sanitize an error message before returning or logging it.

    Args:
        message: Untrusted error message.

    Returns:
        A privacy-safe error message.
    """
    if message is None:
        return ""

    if not isinstance(message, str):
        message = str(message)

    sanitized_message = message

    for pattern in SENSITIVE_VALUE_PATTERNS:
        sanitized_message = pattern.sub(
            r"\1[REDACTED]",
            sanitized_message,
        )

    return sanitized_message


def _is_sensitive_key(
    key: str,
) -> bool:
    """Return whether a metadata key is sensitive."""
    normalized_key = key.strip().lower()

    return normalized_key in SENSITIVE_METADATA_KEYS


def _sanitize_scalar(
    value: Any,
) -> Any:
    """Sanitize a scalar metadata value."""
    if value is None:
        return None

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)):
        return value

    if isinstance(value, str):
        return sanitize_error_message(value)

    return UNSERIALIZABLE_VALUE


def sanitize_tool_metadata(
    metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Sanitize tool metadata for safe storage or logging.

    Args:
        metadata: Optional metadata dictionary.

    Returns:
        A privacy-safe metadata dictionary.
    """
    if not isinstance(metadata, dict):
        return {}

    sanitized_metadata: dict[str, Any] = {}

    for key, value in metadata.items():
        normalized_key = (
            key
            if isinstance(key, str)
            else str(key)
        )

        if _is_sensitive_key(normalized_key):
            sanitized_metadata[normalized_key] = REDACTED_VALUE
            continue

        if isinstance(value, dict):
            sanitized_metadata[normalized_key] = sanitize_tool_metadata(
                value,
            )
            continue

        if isinstance(value, list):
            sanitized_metadata[normalized_key] = [
                _sanitize_scalar(item)
                for item in value
            ]
            continue

        sanitized_metadata[normalized_key] = _sanitize_scalar(value)

    return sanitized_metadata


def sanitize_tool_result(
    result: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Sanitize a tool result before returning it to an MCP caller.

    Args:
        result: Optional tool result dictionary.

    Returns:
        A privacy-safe tool result dictionary.
    """
    if not isinstance(result, dict):
        return {}

    sanitized_result: dict[str, Any] = {}

    for key, value in result.items():
        normalized_key = (
            key
            if isinstance(key, str)
            else str(key)
        )

        if _is_sensitive_key(normalized_key):
            sanitized_result[normalized_key] = REDACTED_VALUE
            continue

        if normalized_key in UNSERIALIZABLE_TOOL_RESULT_KEYS:
            sanitized_result[normalized_key] = UNSERIALIZABLE_VALUE
            continue

        if isinstance(value, dict):
            sanitized_result[normalized_key] = sanitize_tool_metadata(
                value,
            )
            continue

        if isinstance(value, list):
            sanitized_result[normalized_key] = [
                _sanitize_scalar(item)
                for item in value
            ]
            continue

        sanitized_result[normalized_key] = _sanitize_scalar(value)

    return sanitized_result


def sanitize_tool_arguments(
    arguments: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Sanitize MCP tool arguments for safe logging or diagnostics.

    Args:
        arguments: Optional tool argument dictionary.

    Returns:
        A privacy-safe argument dictionary.
    """
    if not isinstance(arguments, dict):
        return {}

    sanitized_arguments: dict[str, Any] = {}

    for key, value in arguments.items():
        normalized_key = (
            key
            if isinstance(key, str)
            else str(key)
        )

        if _is_sensitive_key(normalized_key):
            sanitized_arguments[normalized_key] = REDACTED_VALUE
            continue

        if isinstance(value, (list, tuple, dict)):
            sanitized_arguments[normalized_key] = UNSERIALIZABLE_VALUE
            continue

        sanitized_arguments[normalized_key] = _sanitize_scalar(value)

    return sanitized_arguments


def build_error_response(
    error: Exception,
    *,
    request_id: str | None = None,
    tool_name: str | None = None,
) -> dict[str, Any]:
    """
    Build a structured, privacy-safe MCP error response.

    Args:
        error: Raised exception.
        request_id: Optional request identifier.
        tool_name: Optional MCP tool name.

    Returns:
        A structured error response.
    """
    retry_after = get_retry_after_seconds(error)

    error_payload: dict[str, Any] = {
        "code": get_error_code(error),
        "message": get_safe_error_message(error),
        "status": get_error_status_code(error),
        "request_id": request_id,
        "tool_name": tool_name,
        "retryable": is_retryable_error(error),
    }

    if retry_after is not None:
        error_payload["retry_after_seconds"] = retry_after

    return {
        "error": error_payload,
    }


def mcp_tool_error_boundary(
    tool_function: Callable[..., Awaitable[Any]],
) -> Callable[..., Awaitable[Any]]:
    """
    Wrap an MCP tool with privacy-preserving error handling.

    Args:
        tool_function: Async MCP tool function.

    Returns:
        The wrapped async tool function.
    """

    @functools.wraps(tool_function)
    async def wrapper(
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        try:
            result = await tool_function(
                *args,
                **kwargs,
            )

            if isinstance(result, dict):
                return sanitize_tool_result(result)

            return result

        except (
            ValidationError,
            AuthenticationError,
            AuthorizationError,
            NotFoundError,
            RateLimitError,
            ProviderTimeoutError,
            ExternalProviderError,
            WorkflowStateError,
        ):
            raise

        except AppError:
            raise

        except (ValueError, KeyError) as error:
            logger.warning(
                "mcp_tool_invalid_input",
            )

            raise AppError(
                DEFAULT_INTERNAL_ERROR_MESSAGE,
                code="internal_error",
            ) from error

        except Exception as error:
            logger.exception(
                "mcp_tool_unexpected_error",
            )

            raise AppError(
                DEFAULT_INTERNAL_ERROR_MESSAGE,
                code="internal_error",
            ) from error

    return wrapper