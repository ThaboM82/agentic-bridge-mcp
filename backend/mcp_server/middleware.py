"""
MCP middleware helpers for request correlation, timing, audit logging,
authorization, and rate limiting.


These helpers add observability and policy enforcement at the MCP boundary
without exposing tool arguments, results, credentials, prompts, completions,
embeddings, generated code, or customer content.


Security and reliability rules:
- Authenticate and authorize every MCP tool invocation.
- Enforce tenant isolation through the authenticated principal.
- Treat tool arguments and results as untrusted input.
- Rate-limit by principal and tool name.
- Measure execution duration without recording arguments or results.
- Emit bounded, structured audit events.
- Middleware failures must never expose internal implementation details.
"""


from __future__ import annotations


import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any, Final, Literal, ParamSpec, TypeVar
from uuid import UUID, uuid4


from app.core.exceptions import (
    AppError,
    AuthenticationError,
    AuthorizationError,
    RateLimitError,
    ValidationError,
)
from mcp_server.auth import (
    MCPPrincipal,
    ensure_tenant_access,
    require_scope,
)
from mcp_server.context import (
    MCPRequestContext,
    create_request_context,
    log_context_event,
)
from mcp_server.errors import (
    build_error_response,
    sanitize_tool_arguments,
)
from mcp_server.rate_limit import rate_limiter


logger = logging.getLogger(
    "agentic_bridge.mcp_server.middleware",
)


P = ParamSpec("P")
R = TypeVar("R")


MAX_TOOL_NAME_CHARS: Final[int] = 100
MAX_AUDIT_METADATA_KEYS: Final[int] = 50
MAX_AUDIT_METADATA_VALUE_CHARS: Final[int] = 1_000
MAX_AUDIT_EVENT_NAME_CHARS: Final[int] = 128
MAX_ERROR_CODE_CHARS: Final[int] = 128


VALID_AUDIT_OUTCOMES: Final[frozenset[str]] = frozenset(
    {
        "started",
        "completed",
        "failed",
        "rate_limited",
    }
)


SENSITIVE_METADATA_FRAGMENTS: Final[tuple[str, ...]] = (
    "password",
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
    "prompt",
    "completion",
    "messages",
    "input",
    "output",
    "embedding",
    "vector",
    "generated_code",
    "database_url",
    "connection_string",
)


MIDDLEWARE_ONLY_ARGUMENTS: Final[frozenset[str]] = frozenset(
    {
        "principal",
        "tool_name",
        "required_scope",
        "tenant_id",
        "request_id",
        "correlation_id",
        "audit_metadata",
    }
)


# ---------------------------------------------------------------------------
# Request identity
# ---------------------------------------------------------------------------


def generate_mcp_request_id() -> str:
    """Generate a non-sensitive MCP request correlation ID."""
    return str(uuid4())


def generate_mcp_correlation_id() -> str:
    """Generate a non-sensitive MCP business correlation ID."""
    return str(uuid4())


def normalize_tool_name(
    tool_name: str | None,
) -> str:
    """
    Validate and normalize an MCP tool name.


    Args:
        tool_name: MCP tool name.


    Returns:
        A bounded tool name.


    Raises:
        ValidationError: If the tool name is missing or malformed.
    """
    if not isinstance(tool_name, str):
        raise ValidationError(
            "MCP tool name is required."
        )


    normalized_tool_name = tool_name.strip()


    if not normalized_tool_name:
        raise ValidationError(
            "MCP tool name is required."
        )


    if len(normalized_tool_name) > MAX_TOOL_NAME_CHARS:
        raise ValidationError(
            "MCP tool name exceeds the allowed length."
        )


    return normalized_tool_name


# ---------------------------------------------------------------------------
# Authorization helpers
# ---------------------------------------------------------------------------


def authorize_tool_invocation(
    principal: MCPPrincipal,
    *,
    tool_name: str,
    required_scope: str,
    tenant_id: str | UUID | None = None,
) -> None:
    """
    Authorize an MCP tool invocation.


    Args:
        principal: Authenticated MCP principal.
        tool_name: MCP tool name.
        required_scope: Scope required for the tool.
        tenant_id: Optional tenant identifier for tenant-scoped resources.


    Raises:
        AuthenticationError: If the caller is not authenticated.
        AuthorizationError: If the caller lacks the required scope or attempts
            to access another tenant's resources.
        ValidationError: If authorization inputs are invalid.
    """
    if not isinstance(principal, MCPPrincipal):
        raise AuthenticationError(
            "MCP caller authentication is required."
        )


    normalized_tool_name = normalize_tool_name(tool_name)


    if not isinstance(required_scope, str) or not required_scope.strip():
        raise ValidationError(
            "Required authorization scope is invalid."
        )


    normalized_scope = required_scope.strip()


    require_scope(
        principal,
        scope=normalized_scope,
    )


    if tenant_id is not None:
        ensure_tenant_access(
            principal,
            tenant_id=tenant_id,
        )


    logger.debug(
        "mcp_tool_authorized",
        extra={
            "tool_name": normalized_tool_name,
            "tenant_id": str(principal.tenant_id),
            "user_id": str(principal.user_id),
            "required_scope": normalized_scope,
        },
    )


# ---------------------------------------------------------------------------
# Audit helpers
# ---------------------------------------------------------------------------


def sanitize_audit_metadata(
    metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Sanitize and bound audit metadata.


    Args:
        metadata: Metadata supplied by an MCP tool.


    Returns:
        A bounded metadata dictionary safe for audit logging.
    """
    if not metadata or not isinstance(metadata, dict):
        return {}


    safe_metadata: dict[str, Any] = {}


    for key, value in list(metadata.items())[:MAX_AUDIT_METADATA_KEYS]:
        if not isinstance(key, str):
            continue


        normalized_key = key.strip()


        if not normalized_key:
            continue


        key_lower = normalized_key.lower()


        if any(
            fragment in key_lower
            for fragment in SENSITIVE_METADATA_FRAGMENTS
        ):
            safe_metadata[normalized_key] = "[REDACTED]"
            continue


        if value is None:
            safe_metadata[normalized_key] = None
        elif isinstance(value, bool):
            safe_metadata[normalized_key] = value
        elif isinstance(value, int):
            safe_metadata[normalized_key] = value
        elif isinstance(value, float):
            safe_metadata[normalized_key] = value
        elif isinstance(value, str):
            safe_metadata[normalized_key] = value[
                :MAX_AUDIT_METADATA_VALUE_CHARS
            ]
        elif isinstance(value, UUID):
            safe_metadata[normalized_key] = str(value)
        else:
            safe_metadata[normalized_key] = "[UNSERIALIZABLE]"


    return safe_metadata


def record_audit_event(
    context: MCPRequestContext,
    *,
    event_name: str,
    tool_name: str,
    outcome: Literal[
        "started",
        "completed",
        "failed",
        "rate_limited",
    ],
    duration_ms: float | None = None,
    error_code: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """
    Record a bounded MCP audit event.


    Args:
        context: Request-scoped MCP context.
        event_name: Stable audit event name.
        tool_name: MCP tool name.
        outcome: Invocation outcome.
        duration_ms: Optional execution duration.
        error_code: Optional stable error code.
        metadata: Optional non-sensitive audit metadata.


    Raises:
        ValidationError: If an audit field is invalid.
    """
    if not isinstance(event_name, str) or not event_name.strip():
        raise ValidationError(
            "Audit event name is required."
        )


    normalized_event_name = event_name.strip()


    if len(normalized_event_name) > MAX_AUDIT_EVENT_NAME_CHARS:
        raise ValidationError(
            "Audit event name exceeds the allowed length."
        )


    normalized_tool_name = normalize_tool_name(tool_name)


    if outcome not in VALID_AUDIT_OUTCOMES:
        raise ValidationError(
            "Audit outcome is invalid."
        )


    safe_duration_ms: float | None = None


    if duration_ms is not None:
        if (
            isinstance(duration_ms, bool)
            or not isinstance(duration_ms, (int, float))
        ):
            raise ValidationError(
                "Audit duration must be a number or null."
            )


        if duration_ms < 0:
            raise ValidationError(
                "Audit duration cannot be negative."
            )


        safe_duration_ms = round(float(duration_ms), 3)


    safe_error_code: str | None = None


    if error_code is not None:
        if not isinstance(error_code, str) or not error_code.strip():
            raise ValidationError(
                "Audit error code must be a non-empty string or null."
            )


        safe_error_code = error_code.strip()[:MAX_ERROR_CODE_CHARS]


    audit_metadata = sanitize_audit_metadata(
        {
            **(metadata or {}),
            "outcome": outcome,
            "duration_ms": safe_duration_ms,
            "error_code": safe_error_code,
        }
    )


    log_context_event(
        context,
        normalized_event_name,
        **audit_metadata,
    )


# ---------------------------------------------------------------------------
# Tool execution middleware
# ---------------------------------------------------------------------------


def _extract_tool_arguments(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """
    Extract caller-provided tool arguments for bounded audit metadata.


    Middleware-only arguments are excluded because they are not tool inputs.


    Args:
        args: Positional tool arguments.
        kwargs: Keyword tool arguments.


    Returns:
        A bounded dictionary of caller-provided tool arguments.
    """
    tool_arguments: dict[str, Any] = {}


    for index, value in enumerate(args):
        tool_arguments[f"argument_{index}"] = value


    for key, value in kwargs.items():
        if key in MIDDLEWARE_ONLY_ARGUMENTS:
            continue


        tool_arguments[key] = value


    return tool_arguments


def _extract_error_code(
    exc: Exception,
    *,
    request_id: str,
    tool_name: str,
) -> str | None:
    """
    Extract a stable, non-sensitive error code from an exception.


    Args:
        exc: Exception raised during tool execution.
        request_id: MCP request correlation ID.
        tool_name: MCP tool name.


    Returns:
        A stable error code, or ``None`` when unavailable.
    """
    try:
        error_response = build_error_response(
            exc,
            request_id=request_id,
            tool_name=tool_name,
        )


        if not isinstance(error_response, dict):
            return None


        error = error_response.get("error")


        if not isinstance(error, dict):
            return None


        error_code = error.get("code")


        if not isinstance(error_code, str):
            return None


        return error_code[:MAX_ERROR_CODE_CHARS]
    except Exception:
        logger.debug(
            "mcp_error_code_extraction_failed",
            extra={
                "tool_name": tool_name,
            },
        )


        return None


async def with_mcp_context(
    func: Callable[P, Awaitable[R]],
    *args: P.args,
    principal: MCPPrincipal,
    tool_name: str,
    required_scope: str | None = None,
    tenant_id: str | UUID | None = None,
    request_id: str | None = None,
    correlation_id: str | None = None,
    audit_metadata: dict[str, Any] | None = None,
    **kwargs: P.kwargs,
) -> R:
    """
    Execute an MCP tool with context, authorization, rate limiting, timing,
    and audit telemetry.


    Middleware-only arguments are consumed by this function and are not
    forwarded to the wrapped tool closure. Tool closures should obtain tenant
    identity from the authenticated principal.


    Args:
        func: Async MCP tool function.
        principal: Authenticated MCP principal.
        tool_name: MCP tool name.
        required_scope: Optional scope checked before execution.
        tenant_id: Optional tenant identifier for tenant-scoped resources.
        request_id: Optional request correlation ID.
        correlation_id: Optional business correlation ID.
        audit_metadata: Optional non-sensitive audit metadata.
        args: Positional tool arguments.
        kwargs: Keyword tool arguments.


    Returns:
        The tool result.


    Raises:
        AuthenticationError: If the caller is not authenticated.
        AuthorizationError: If the caller lacks required access.
        RateLimitError: If the caller exceeds the configured limit.
        AppError: If the tool fails.
    """
    if not isinstance(principal, MCPPrincipal):
        raise AuthenticationError(
            "MCP caller authentication is required."
        )


    normalized_tool_name = normalize_tool_name(tool_name)


    context = create_request_context(
        principal=principal,
        request_id=request_id,
        correlation_id=correlation_id,
    )


    if required_scope:
        authorize_tool_invocation(
            principal,
            tool_name=normalized_tool_name,
            required_scope=required_scope,
            tenant_id=tenant_id,
        )


    safe_arguments = sanitize_tool_arguments(
        _extract_tool_arguments(
            args,
            kwargs,
        )
    )


    if not isinstance(safe_arguments, dict):
        safe_arguments = {}


    caller_audit_metadata = (
        audit_metadata
        if isinstance(audit_metadata, dict)
        else {}
    )


    record_audit_event(
        context,
        event_name="mcp_tool_invocation_started",
        tool_name=normalized_tool_name,
        outcome="started",
        metadata={
            **safe_arguments,
            **caller_audit_metadata,
        },
    )


    started_at = time.perf_counter()


    try:
        rate_limit_metadata = rate_limiter.check_rate_limit(
            principal=principal,
            tool_name=normalized_tool_name,
        )


        if not isinstance(rate_limit_metadata, dict):
            rate_limit_metadata = {}


        result = await func(
            *args,
            **kwargs,
        )


        duration_ms = (
            time.perf_counter() - started_at
        ) * 1_000


        record_audit_event(
            context,
            event_name="mcp_tool_invocation_completed",
            tool_name=normalized_tool_name,
            outcome="completed",
            duration_ms=duration_ms,
            metadata={
                **rate_limit_metadata,
                **caller_audit_metadata,
            },
        )


        return result


    except RateLimitError as exc:
        duration_ms = (
            time.perf_counter() - started_at
        ) * 1_000


        record_audit_event(
            context,
            event_name="mcp_tool_invocation_rate_limited",
            tool_name=normalized_tool_name,
            outcome="rate_limited",
            duration_ms=duration_ms,
            error_code="rate_limit_exceeded",
            metadata=caller_audit_metadata,
        )


        raise


    except (AuthenticationError, AuthorizationError) as exc:
        duration_ms = (
            time.perf_counter() - started_at
        ) * 1_000


        error_code = _extract_error_code(
            exc,
            request_id=context.request_id,
            tool_name=normalized_tool_name,
        )


        record_audit_event(
            context,
            event_name="mcp_tool_invocation_failed",
            tool_name=normalized_tool_name,
            outcome="failed",
            duration_ms=duration_ms,
            error_code=error_code,
            metadata=caller_audit_metadata,
        )


        raise


    except Exception as exc:
        duration_ms = (
            time.perf_counter() - started_at
        ) * 1_000


        error_code = _extract_error_code(
            exc,
            request_id=context.request_id,
            tool_name=normalized_tool_name,
        )


        record_audit_event(
            context,
            event_name="mcp_tool_invocation_failed",
            tool_name=normalized_tool_name,
            outcome="failed",
            duration_ms=duration_ms,
            error_code=error_code,
            metadata=caller_audit_metadata,
        )


        raise


# ---------------------------------------------------------------------------
# Decorator middleware
# ---------------------------------------------------------------------------


def mcp_middleware(
    *,
    tool_name: str,
    required_scope: str | None = None,
) -> Callable[
    [Callable[P, Awaitable[R]]],
    Callable[P, Awaitable[R]],
]:
    """
    Decorator that applies MCP context, authorization, rate limiting, and
    audit telemetry to an async tool function.


    The decorated function must accept `principal` as a keyword argument.


    Args:
        tool_name: MCP tool name.
        required_scope: Optional required authorization scope.


    Returns:
        A decorator for an async MCP tool function.
    """
    def decorator(
        func: Callable[P, Awaitable[R]],
    ) -> Callable[P, Awaitable[R]]:
        async def wrapper(
            *args: P.args,
            **kwargs: P.kwargs,
        ) -> R:
            principal = kwargs.get("principal")


            if not isinstance(
                principal,
                MCPPrincipal,
            ):
                raise AuthenticationError(
                    "MCP caller authentication is required."
                )


            return await with_mcp_context(
                func,
                *args,
                principal=principal,
                tool_name=tool_name,
                required_scope=required_scope,
                **kwargs,
            )


        return wrapper


    return decorator


__all__ = [
    "authorize_tool_invocation",
    "generate_mcp_correlation_id",
    "generate_mcp_request_id",
    "mcp_middleware",
    "normalize_tool_name",
    "record_audit_event",
    "sanitize_audit_metadata",
    "with_mcp_context",
]