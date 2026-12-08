"""
Application exception hierarchy for AgenticBridge.

This module defines the canonical application error contract for the backend.

Design principles
-----------------
- Use stable, caller-safe error messages and stable error codes.
- Do not expose SQL, stack traces, secrets, provider responses, internal
  identifiers, or implementation details through public serialization.
- Include only bounded, JSON-safe structured details.
- Preserve the original exception as ``__cause__`` when translating an error.
- HTTP status codes are response defaults, not authorization decisions.
- Error codes are stable API contracts and must not be changed casually.
- Retryability is advisory metadata; callers must still apply their own retry
  policy, idempotency controls, and backoff strategy.

Public serialization contract
-----------------------------
``AppError.to_dict`` returns exactly::

    {
        "error": {
            "code": "...",
            "message": "...",
            "status": 123,
            "retryable": false
        }
    }

Optional ``details`` and rate-limit ``retry_after_seconds`` fields may be
included when applicable. Headers, exception causes, tracebacks, SQL,
provider responses, and arbitrary exception attributes are never serialized.

Security boundaries
-------------------
- Messages and details are caller-controlled. This module bounds and
  sanitizes obvious credential-like patterns, but callers must still avoid
  placing secrets, credentials, raw provider responses, or unbounded user
  content into exceptions.
- Details are copied and recursively bounded. Unsupported values are removed.
- This module does not perform logging, HTTP serialization, tenant
  authorization, transaction management, or retry execution.
"""

from __future__ import annotations

import copy
import math
import re
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any, Final


_MAX_MESSAGE_LENGTH: Final[int] = 2_048
_MAX_ERROR_CODE_LENGTH: Final[int] = 128
_MAX_DETAILS_DEPTH: Final[int] = 4
_MAX_DETAILS_ITEMS: Final[int] = 32
_MAX_DETAILS_STRING_LENGTH: Final[int] = 1_024
_MAX_DETAIL_KEY_LENGTH: Final[int] = 64
_MAX_RETRY_AFTER_SECONDS: Final[int] = 86_400
_MAX_VALIDATION_ERRORS: Final[int] = 32


_REDACTED: Final[str] = "[REDACTED]"
_UNSAFE_MESSAGE: Final[str] = (
    "The requested operation could not be completed."
)

_SAFE_ERROR_CODE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*$"
)

_SENSITIVE_DETAIL_KEYS: Final[frozenset[str]] = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "authorization",
        "cookie",
        "credential",
        "credentials",
        "database_url",
        "password",
        "private_key",
        "prompt",
        "refresh_token",
        "secret",
        "token",
    }
)

_SECRET_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"(?i)\b(?:api[_-]?key|apikey)\s*[:=]\s*\S+"),
    re.compile(r"(?i)\b(?:password|passwd|secret|token)\s*[:=]\s*\S+"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]+"),
    re.compile(
        r"(?i)\b(?:postgres(?:ql)?|mysql|redis|mongodb(?:\+srv)?)://[^\s]+"
    ),
    re.compile(r"(?i)\b(?:sk|pk)_[A-Za-z0-9_\-]{8,}"),
)


def _redact_secret_patterns(value: str) -> str:
    """Redact obvious credential-like patterns from a caller-safe string."""
    redacted = value

    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub(_REDACTED, redacted)

    return redacted


def _sanitize_message(message: Any) -> str:
    """Normalize, bound, and defensively sanitize an error message."""
    if message is None:
        return ""

    if not isinstance(message, str):
        return _UNSAFE_MESSAGE

    normalized = " ".join(message.split())

    if not normalized:
        return ""

    normalized = normalized[:_MAX_MESSAGE_LENGTH]
    normalized = _redact_secret_patterns(normalized)

    return normalized or _UNSAFE_MESSAGE


def _sanitize_detail_value(value: Any, *, depth: int) -> Any:
    """Recursively sanitize and bound error details."""
    if depth > _MAX_DETAILS_DEPTH:
        return None

    if value is None or isinstance(value, bool) or isinstance(value, int):
        return value

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if isinstance(value, str):
        normalized = " ".join(value.split())
        normalized = _redact_secret_patterns(normalized)

        if not normalized:
            return None

        return normalized[:_MAX_DETAILS_STRING_LENGTH]

    if isinstance(value, Mapping):
        if len(value) > _MAX_DETAILS_ITEMS:
            return None

        sanitized: dict[str, Any] = {}

        for raw_key, raw_value in value.items():
            if not isinstance(raw_key, str):
                continue

            key = raw_key.strip().lower()

            if not key or len(key) > _MAX_DETAIL_KEY_LENGTH:
                continue

            if key in _SENSITIVE_DETAIL_KEYS:
                sanitized[key] = _REDACTED
                continue

            sanitized_value = _sanitize_detail_value(
                raw_value,
                depth=depth + 1,
            )

            if sanitized_value is not None:
                sanitized[key] = sanitized_value

        return sanitized or None

    if isinstance(value, Sequence) and not isinstance(
        value,
        str | bytes | bytearray,
    ):
        if len(value) > _MAX_DETAILS_ITEMS:
            return None

        sanitized_items: list[Any] = []

        for item in value:
            sanitized_item = _sanitize_detail_value(
                item,
                depth=depth + 1,
            )

            if sanitized_item is not None:
                sanitized_items.append(sanitized_item)

        return sanitized_items or None

    return None


def _safe_details(details: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return isolated, bounded, JSON-safe error details."""
    if details is None or not isinstance(details, Mapping):
        return {}

    sanitized = _sanitize_detail_value(details, depth=0)

    if not isinstance(sanitized, dict):
        return {}

    return sanitized


def _safe_headers(headers: Mapping[str, str] | None) -> dict[str, str]:
    """Return an isolated copy of string-valued response headers."""
    if not headers or not isinstance(headers, Mapping):
        return {}

    return {
        key: value
        for key, value in headers.items()
        if isinstance(key, str) and isinstance(value, str)
    }


def _utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


class AppError(Exception):
    """Base class for expected application errors."""

    code: str = "internal_error"
    http_status: int = 500
    default_message: str = "An unexpected error occurred."
    retryable: bool = False
    default_headers: Mapping[str, str] | None = None

    def __init__(
        self,
        message: str | None = None,
        *,
        code: str | None = None,
        http_status: int | None = None,
        retryable: bool | None = None,
        details: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self.message = (
            type(self).default_message
            if message is None
            else _sanitize_message(message)
        )
        self.code = self._normalize_code(
            code if code is not None else type(self).code
        )
        self.http_status = self._normalize_http_status(
            http_status
            if http_status is not None
            else type(self).http_status
        )
        self.retryable = (
            type(self).retryable
            if retryable is None
            else bool(retryable)
        )
        self.details = _safe_details(details)
        self.headers = self._resolve_headers(headers)

        super().__init__(self.message)

    @staticmethod
    def _normalize_code(value: str) -> str:
        """Validate and normalize a stable error code."""
        if not isinstance(value, str):
            return "internal_error"

        normalized = value.strip().lower().replace("-", "_")

        if not normalized:
            return "internal_error"

        if len(normalized) > _MAX_ERROR_CODE_LENGTH:
            return "internal_error"

        if not _SAFE_ERROR_CODE_PATTERN.fullmatch(normalized):
            return "internal_error"

        return normalized

    @staticmethod
    def _normalize_http_status(value: int) -> int:
        """Validate an HTTP response status."""
        if isinstance(value, bool) or not isinstance(value, int):
            return 500

        if value < 100 or value > 599:
            return 500

        return value

    @classmethod
    def _resolve_headers(
        cls,
        headers: Mapping[str, str] | None,
    ) -> dict[str, str]:
        """Resolve response headers."""
        if headers is None:
            source = cls.default_headers or {}
        else:
            source = headers

        return _safe_headers(source)

    @property
    def is_retryable(self) -> bool:
        """Whether a caller may reasonably retry the same operation."""
        return self.retryable is True

    @property
    def is_client_error(self) -> bool:
        """Whether the error is caused by an invalid caller request."""
        return isinstance(self, ClientError)

    @property
    def is_server_error(self) -> bool:
        """Whether the error is an application or infrastructure failure."""
        return isinstance(self, ServerError)

    def with_context(
        self,
        *,
        details: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> "AppError":
        """Return a new exception with additional isolated context."""
        merged_details = _safe_details(self.details)
        merged_details.update(_safe_details(details))

        merged_headers = _safe_headers(self.headers)
        merged_headers.update(_safe_headers(headers))

        return type(self)(
            self.message,
            code=self.code,
            http_status=self.http_status,
            retryable=self.retryable,
            details=merged_details,
            headers=merged_headers,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the public JSON-safe error payload."""
        public_error: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "status": self.http_status,
            "retryable": self.retryable,
        }

        if self.details:
            public_error["details"] = copy.deepcopy(self.details)

        return {"error": public_error}

    def to_log_dict(self) -> dict[str, Any]:
        """Return the same public-safe representation used for API responses."""
        return self.to_dict()

    def __str__(self) -> str:
        return self.message

    def __repr__(self) -> str:
        return (
            f"<{type(self).__name__} "
            f"code={self.code!r} "
            f"http_status={self.http_status} "
            f"retryable={self.retryable!r}>"
        )


class ClientError(AppError):
    """Base class for errors caused by an invalid caller request."""

    http_status = 400
    code = "bad_request"
    default_message = "The request could not be processed."


class ValidationError(ClientError, ValueError):
    """Input or domain validation failure."""

    http_status = 422
    code = "validation_error"
    default_message = "The request contains invalid data."

    def __init__(
        self,
        message: str | None = None,
        *,
        code: str | None = None,
        http_status: int | None = None,
        retryable: bool | None = None,
        details: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        field_errors: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        super().__init__(
            message,
            code=code,
            http_status=http_status,
            retryable=retryable,
            details=details,
            headers=headers,
        )
        self.field_errors = self._safe_field_errors(field_errors)

    @staticmethod
    def _safe_field_errors(
        field_errors: Mapping[str, Sequence[str]] | None,
    ) -> dict[str, list[str]]:
        """Return bounded, sanitized validation field errors."""
        if not field_errors or not isinstance(field_errors, Mapping):
            return {}

        if len(field_errors) > _MAX_DETAILS_ITEMS:
            return {}

        safe: dict[str, list[str]] = {}

        for raw_field, raw_messages in field_errors.items():
            if not isinstance(raw_field, str):
                continue

            field = raw_field.strip().lower()

            if not field or len(field) > _MAX_DETAIL_KEY_LENGTH:
                continue

            if not isinstance(raw_messages, Sequence) or isinstance(
                raw_messages,
                str | bytes | bytearray,
            ):
                continue

            if len(raw_messages) > _MAX_DETAILS_ITEMS:
                continue

            messages: list[str] = []

            for raw_message in raw_messages:
                message = _sanitize_message(raw_message)

                if message:
                    messages.append(message)

            if messages:
                safe[field] = messages[:_MAX_VALIDATION_ERRORS]

        return safe

    def to_dict(self) -> dict[str, Any]:
        """Return the public error payload including field errors."""
        payload = super().to_dict()

        if self.field_errors:
            payload["error"]["field_errors"] = copy.deepcopy(
                self.field_errors
            )

        return payload


class NotFoundError(AppError):
    """Requested resource does not exist or is not visible to the caller."""

    http_status = 404
    code = "not_found"
    default_message = "The requested resource was not found."


class ConflictError(AppError):
    """Request conflicts with the current resource state."""

    http_status = 409
    code = "conflict"
    default_message = "The request conflicts with the current resource state."


class ResourceAlreadyExistsError(ConflictError):
    """A resource with the supplied unique identifier already exists."""

    code = "resource_already_exists"
    default_message = "A resource with the supplied identifier already exists."


class AuthenticationError(AppError):
    """Authentication is required or supplied credentials are invalid."""

    http_status = 401
    code = "authentication_error"
    default_message = "Authentication is required."
    default_headers = {"WWW-Authenticate": "Bearer"}
    headers = {"WWW-Authenticate": "Bearer"}


class InvalidTokenError(AuthenticationError):
    """A supplied authentication token is invalid, expired, or unusable."""

    default_message = "The supplied authentication token is invalid or expired."


class AuthorizationError(AppError):
    """Authenticated caller is not authorized for the requested operation."""

    http_status = 403
    code = "authorization_error"
    default_message = "You are not authorized to perform this operation."


class PermissionDeniedError(AuthorizationError):
    """Caller lacks a required permission or scope."""

    code = "authorization_error"
    default_message = "You do not have permission to perform this operation."


class TenantAccessDeniedError(AuthorizationError):
    """Caller is not authorized to access the requested tenant resource."""

    code = "authorization_error"
    default_message = (
        "You are not authorized to access this tenant resource."
    )


class RateLimitError(AppError):
    """Caller has exceeded an allowed request rate."""

    http_status = 429
    code = "rate_limit_exceeded"
    default_message = "Too many requests. Please try again later."
    retryable = True

    def __init__(
        self,
        message: str | None = None,
        *,
        code: str | None = None,
        http_status: int | None = None,
        retryable: bool | None = None,
        details: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        retry_after_seconds: int = 60,
    ) -> None:
        validated_retry_after = self._validate_retry_after(
            retry_after_seconds
        )

        super().__init__(
            message,
            code=code,
            http_status=http_status,
            retryable=True if retryable is None else retryable,
            details=details,
            headers=headers,
        )

        self.retry_after_seconds = validated_retry_after
        self.headers["Retry-After"] = str(validated_retry_after)

    @staticmethod
    def _validate_retry_after(value: int) -> int:
        """Validate and bound the Retry-After value."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                "retry_after_seconds must be an integer number of seconds."
            )

        if value < 0 or value > _MAX_RETRY_AFTER_SECONDS:
            raise ValueError(
                "retry_after_seconds must be between 0 and "
                f"{_MAX_RETRY_AFTER_SECONDS}."
            )

        return value

    def to_dict(self) -> dict[str, Any]:
        """Return the public error payload including retry metadata."""
        payload = super().to_dict()
        payload["error"]["retry_after_seconds"] = self.retry_after_seconds
        return payload


class QuotaExceededError(AppError):
    """Caller has exhausted an allowed usage quota."""

    http_status = 429
    code = "quota_exceeded"
    default_message = "The allowed usage quota has been exceeded."
    retryable = False


class ServerError(AppError):
    """Base class for application or infrastructure failures."""

    http_status = 500
    code = "internal_error"
    default_message = "An unexpected error occurred."
    retryable = False


class PersistenceError(AppError):
    """A database or persistence operation could not be completed."""

    http_status = 500
    code = "persistence_error"
    default_message = "The requested operation could not be completed."
    retryable = False


class DatabaseError(PersistenceError):
    """A database operation failed or returned an unexpected result."""

    http_status = 503
    code = "database_error"
    default_message = "The database is temporarily unavailable."
    retryable = True


class DatabaseConnectionError(DatabaseError):
    """The application could not establish or maintain a database connection."""

    code = "database_connection_error"
    default_message = "The database is temporarily unavailable."


class DatabaseIntegrityError(DatabaseError):
    """A database constraint or integrity rule was violated."""

    http_status = 409
    code = "database_integrity_error"
    default_message = "The requested operation violates a data constraint."
    retryable = False


class OptimisticLockError(ConflictError):
    """A concurrent update invalidated the caller's expected resource version."""

    code = "optimistic_lock_error"
    default_message = (
        "The resource was modified by another request. "
        "Please refresh and retry."
    )
    retryable = True


class ConfigurationError(ServerError):
    """Application configuration is missing, invalid, or unsafe."""

    code = "configuration_error"
    default_message = "Application configuration is invalid."


class IntegrationError(AppError):
    """An external integration returned an error or unusable response."""

    http_status = 502
    code = "integration_error"
    default_message = "An external integration could not be completed."
    retryable = False


class ExternalProviderError(AppError):
    """An external provider returned an error or unusable response."""

    http_status = 502
    code = "external_provider_error"
    default_message = "An external service could not be reached."
    retryable = True


class ProviderTimeoutError(ExternalProviderError):
    """An external provider did not respond within the configured deadline."""

    http_status = 504
    code = "provider_timeout"
    default_message = "An external service did not respond in time."


class ProviderRateLimitError(ExternalProviderError):
    """An external provider rejected the request because of its rate limit."""

    http_status = 429
    code = "provider_rate_limit_error"
    default_message = "The external service is temporarily rate limited."

    def __init__(
        self,
        message: str | None = None,
        *,
        code: str | None = None,
        http_status: int | None = None,
        retryable: bool | None = None,
        details: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        retry_after_seconds: int = 60,
    ) -> None:
        validated_retry_after = RateLimitError._validate_retry_after(
            retry_after_seconds
        )

        super().__init__(
            message,
            code=code,
            http_status=http_status,
            retryable=True if retryable is None else retryable,
            details=details,
            headers=headers,
        )

        self.retry_after_seconds = validated_retry_after
        self.headers["Retry-After"] = str(validated_retry_after)

    def to_dict(self) -> dict[str, Any]:
        """Return the public error payload including retry metadata."""
        payload = super().to_dict()
        payload["error"]["retry_after_seconds"] = self.retry_after_seconds
        return payload


class ServiceUnavailableError(ServerError):
    """A required dependency is temporarily unavailable."""

    http_status = 503
    code = "service_unavailable"
    default_message = "The service is temporarily unavailable."
    retryable = True


class TimeoutError(ServerError):
    """An internal operation exceeded its configured deadline."""

    http_status = 504
    code = "timeout"
    default_message = "The operation did not complete in time."
    retryable = True


class WorkflowError(AppError):
    """A workflow operation could not be completed."""

    http_status = 400
    code = "workflow_error"
    default_message = "The workflow operation could not be completed."


class WorkflowStateError(WorkflowError, ValueError):
    """A workflow operation is invalid for its current state."""

    http_status = 409
    code = "workflow_error"
    default_message = "The workflow cannot perform the requested operation."


class WorkflowNotFoundError(NotFoundError):
    """A workflow execution does not exist or is not visible to the caller."""

    code = "workflow_not_found"
    default_message = "The requested workflow execution was not found."


class WorkflowConflictError(WorkflowError):
    """A workflow operation conflicts with its current execution state."""

    http_status = 409
    code = "workflow_conflict"
    default_message = (
        "The workflow cannot perform the requested operation "
        "in its current state."
    )


class WorkflowExecutionError(WorkflowError):
    """A workflow execution could not be completed."""

    http_status = 409
    code = "workflow_execution_error"
    default_message = "The workflow execution could not be completed."
    retryable = False


class ApprovalRequiredError(AppError):
    """An operation cannot proceed until required human approval is granted."""

    http_status = 202
    code = "approval_required"
    default_message = (
        "Human approval is required before this operation can proceed."
    )
    retryable = False


class DocumentNotFoundError(NotFoundError):
    """A document does not exist or is not visible to the caller."""

    code = "document_not_found"
    default_message = "The requested document was not found."


class EmbeddingNotFoundError(NotFoundError):
    """An embedding does not exist or is not visible to the caller."""

    code = "embedding_not_found"
    default_message = "The requested embedding was not found."


class ApprovalNotFoundError(NotFoundError):
    """An approval request does not exist or is not visible to the caller."""

    code = "approval_not_found"
    default_message = "The requested approval was not found."


class IngestionJobNotFoundError(NotFoundError):
    """An ingestion job does not exist or is not visible to the caller."""

    code = "ingestion_job_not_found"
    default_message = "The requested ingestion job was not found."


def translate_unexpected_error(
    error: BaseException,
    *,
    message: str | None = None,
    details: Mapping[str, Any] | None = None,
) -> ServerError:
    """Translate an unexpected exception into a safe server error."""
    translated = ServerError(
        message or "An unexpected error occurred.",
        details=details,
        retryable=False,
    )

    translated.__cause__ = error
    return translated


def translate_validation_error(
    error: BaseException,
    *,
    message: str | None = None,
    details: Mapping[str, Any] | None = None,
    field_errors: Mapping[str, Sequence[str]] | None = None,
) -> ValidationError:
    """Translate a validation-related exception into a safe validation error."""
    translated = ValidationError(
        message or "The request contains invalid data.",
        details=details,
        retryable=False,
        field_errors=field_errors,
    )

    translated.__cause__ = error
    return translated


def translate_persistence_error(
    error: BaseException,
    *,
    message: str | None = None,
    details: Mapping[str, Any] | None = None,
) -> PersistenceError:
    """Translate a database exception into a safe persistence error."""
    translated = PersistenceError(
        message or "The requested operation could not be completed.",
        details=details,
        retryable=False,
    )

    translated.__cause__ = error
    return translated


def translate_provider_timeout(
    error: BaseException,
    *,
    message: str | None = None,
    details: Mapping[str, Any] | None = None,
) -> ProviderTimeoutError:
    """Translate a provider timeout into a safe provider timeout error."""
    translated = ProviderTimeoutError(
        message or "An external service did not respond in time.",
        details=details,
        retryable=True,
    )

    translated.__cause__ = error
    return translated


def build_error_response(error: BaseException) -> dict[str, Any]:
    """Build a safe, JSON-ready API error response."""
    if isinstance(error, AppError):
        return error.to_dict()

    return translate_unexpected_error(error).to_dict()


def get_http_status(error: BaseException) -> int:
    """Return the HTTP status associated with an application error."""
    if isinstance(error, AppError):
        return error.http_status

    return 500


def is_retryable_error(error: BaseException) -> bool:
    """Return whether an application error is explicitly retryable."""
    if isinstance(error, AppError):
        return error.is_retryable

    return False


def get_retry_after_seconds(error: BaseException) -> int | None:
    """Return retry-after metadata when an error provides it."""
    retry_after = getattr(error, "retry_after_seconds", None)

    if isinstance(retry_after, bool) or not isinstance(retry_after, int):
        return None

    if retry_after < 0 or retry_after > _MAX_RETRY_AFTER_SECONDS:
        return None

    return retry_after


__all__ = [
    "AppError",
    "ApprovalNotFoundError",
    "ApprovalRequiredError",
    "AuthenticationError",
    "AuthorizationError",
    "ClientError",
    "ConfigurationError",
    "ConflictError",
    "DatabaseConnectionError",
    "DatabaseError",
    "DatabaseIntegrityError",
    "DocumentNotFoundError",
    "EmbeddingNotFoundError",
    "ExternalProviderError",
    "IngestionJobNotFoundError",
    "IntegrationError",
    "InvalidTokenError",
    "NotFoundError",
    "OptimisticLockError",
    "PermissionDeniedError",
    "PersistenceError",
    "ProviderRateLimitError",
    "ProviderTimeoutError",
    "QuotaExceededError",
    "RateLimitError",
    "ResourceAlreadyExistsError",
    "ServerError",
    "ServiceUnavailableError",
    "TenantAccessDeniedError",
    "TimeoutError",
    "ValidationError",
    "WorkflowConflictError",
    "WorkflowError",
    "WorkflowExecutionError",
    "WorkflowNotFoundError",
    "WorkflowStateError",
    "build_error_response",
    "get_http_status",
    "get_retry_after_seconds",
    "is_retryable_error",
    "translate_persistence_error",
    "translate_provider_timeout",
    "translate_unexpected_error",
    "translate_validation_error",
]