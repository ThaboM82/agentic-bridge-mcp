"""
MCP request-context handling.

This module provides request and correlation identifiers, authenticated
request context, safe attribute storage, metadata and value sanitization,
and privacy-preserving structured logging.

Security rules:
- Never log credentials, prompts, completions, embeddings, raw provider
  payloads, customer PII, database URLs, storage URLs, or generated files.
- Redact sensitive metadata and unsafe values before storage or logging.
- Validate untrusted context keys and values before use.
- Keep request, correlation, tenant, tool, and safe model metadata available
  for operational correlation.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

from app.core.exceptions import (
    AuthenticationError,
    ValidationError,
)
from mcp_server.auth import MCPPrincipal


logger = logging.getLogger(
    "agentic_bridge.mcp_server.context",
)


REDACTED_VALUE = "[REDACTED]"
UNSERIALIZABLE_VALUE = "[UNSERIALIZABLE]"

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


def generate_mcp_request_id() -> str:
    """Generate a URL-safe MCP request identifier."""
    return str(uuid4())


def generate_mcp_correlation_id() -> str:
    """Generate a URL-safe MCP correlation identifier."""
    return str(uuid4())


def _is_mcp_principal(
    value: object,
) -> bool:
    """Return whether a value is an authenticated MCP principal."""
    return isinstance(
        value,
        MCPPrincipal,
    )


def _validate_principal(
    principal: MCPPrincipal | None,
) -> MCPPrincipal:
    """
    Validate an authenticated MCP principal.

    Args:
        principal: Candidate principal.

    Returns:
        The validated principal.

    Raises:
        AuthenticationError: If the principal is missing, invalid, or
            incomplete.
    """
    if not _is_mcp_principal(principal):
        raise AuthenticationError(
            "A valid authenticated principal is required.",
        )

    if not principal.user_id or not principal.tenant_id:
        raise AuthenticationError(
            "Authenticated principal must include user and tenant identifiers.",
        )

    return principal


def _redact_sensitive_key(
    key: str,
) -> bool:
    """Return whether a metadata key is sensitive."""
    normalized_key = key.strip().lower()

    return normalized_key in SENSITIVE_METADATA_KEYS


def _redact_sensitive_string(
    value: str,
) -> str:
    """Redact known sensitive patterns from an untrusted string."""
    redacted_value = value

    for pattern in SENSITIVE_VALUE_PATTERNS:
        redacted_value = pattern.sub(
            r"\1[REDACTED]",
            redacted_value,
        )

    return redacted_value


def _sanitize_value(
    value: Any,
) -> Any:
    """Sanitize an arbitrary context value."""
    if value is None:
        return None

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)):
        return value

    if isinstance(value, str):
        return _redact_sensitive_string(value)

    if isinstance(value, UUID):
        return str(value)

    if isinstance(value, list):
        return [
            _sanitize_value(item)
            for item in value
        ]

    if isinstance(value, tuple):
        return tuple(
            _sanitize_value(item)
            for item in value
        )

    if isinstance(value, dict):
        sanitized_dict: dict[str, Any] = {}

        for key, item in value.items():
            normalized_key = (
                key
                if isinstance(key, str)
                else str(key)
            )

            if _redact_sensitive_key(normalized_key):
                sanitized_dict[normalized_key] = REDACTED_VALUE
                continue

            sanitized_dict[normalized_key] = _sanitize_value(item)

        return sanitized_dict

    return UNSERIALIZABLE_VALUE


@dataclass
class MCPRequestContext:
    """
    Authenticated MCP request context.

    Attributes:
        tenant_id: Tenant identifier.
        user_id: Authenticated user identifier.
        role: Authenticated role.
        scopes: Authorized scopes.
        request_id: Unique request identifier.
        correlation_id: Cross-service correlation identifier.
        started_at_monotonic: Monotonic request start time.
        attributes: Sanitized request attributes.
    """

    tenant_id: str
    user_id: str
    role: str
    scopes: frozenset[str]
    request_id: str
    correlation_id: str
    started_at_monotonic: float
    attributes: dict[str, Any] = field(
        default_factory=dict,
    )

    def elapsed_ms(self) -> int:
        """Return elapsed request time in milliseconds."""
        return max(
            0,
            int(
                (time.monotonic() - self.started_at_monotonic) * 1_000,
            ),
        )

    def set_attribute(
        self,
        key: str,
        value: Any,
    ) -> None:
        """
        Store a sanitized request attribute.

        Args:
            key: Attribute key.
            value: Attribute value.

        Raises:
            ValidationError: If the key is invalid.
        """
        if not isinstance(key, str):
            raise ValidationError(
                "Attribute key must be a string.",
            )

        normalized_key = key.strip()

        if not normalized_key:
            raise ValidationError(
                "Attribute key is required.",
            )

        self.attributes[normalized_key] = _sanitize_value(value)

    def get_attribute(
        self,
        key: str,
    ) -> Any:
        """Return a stored request attribute."""
        return self.attributes.get(key)

    def __str__(self) -> str:
        """Return a privacy-safe context representation."""
        return (
            "MCPRequestContext("
            f"request_id={self.request_id}, "
            f"correlation_id={self.correlation_id}, "
            f"tenant_id={self.tenant_id}, "
            f"user_id={self.user_id}, "
            f"role={self.role}, "
            f"scopes={sorted(self.scopes)}"
            ")"
        )


def create_request_context(
    principal: MCPPrincipal | None,
    *,
    request_id: UUID | str | None = None,
    correlation_id: UUID | str | None = None,
) -> MCPRequestContext:
    """
    Create an authenticated MCP request context.

    Args:
        principal: Authenticated principal.
        request_id: Optional request identifier.
        correlation_id: Optional correlation identifier.

    Returns:
        A validated request context.

    Raises:
        AuthenticationError: If the principal is invalid or incomplete.
    """
    validated_principal = _validate_principal(principal)

    normalized_request_id = (
        str(request_id)
        if request_id is not None
        else generate_mcp_request_id()
    )

    normalized_correlation_id = (
        str(correlation_id)
        if correlation_id is not None
        else generate_mcp_correlation_id()
    )

    return MCPRequestContext(
        tenant_id=validated_principal.tenant_id,
        user_id=validated_principal.user_id,
        role=validated_principal.role,
        scopes=validated_principal.scopes,
        request_id=normalized_request_id,
        correlation_id=normalized_correlation_id,
        started_at_monotonic=time.monotonic(),
    )


def get_context_principal(
    context: MCPRequestContext | None,
) -> MCPPrincipal:
    """
    Return the principal associated with a request context.

    Args:
        context: Request context.

    Returns:
        The associated principal.

    Raises:
        AuthenticationError: If the context is missing or invalid.
    """
    if not isinstance(
        context,
        MCPRequestContext,
    ):
        raise AuthenticationError(
            "A valid MCP request context is required.",
        )

    principal = getattr(
        context,
        "_principal",
        None,
    )

    if not _is_mcp_principal(principal):
        raise AuthenticationError(
            "A valid authenticated principal is required.",
        )

    return principal


def sanitize_context_metadata(
    metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Sanitize context metadata for safe storage or logging.

    Args:
        metadata: Optional metadata dictionary.

    Returns:
        A privacy-safe metadata dictionary.
    """
    if not isinstance(metadata, dict):
        return {}

    sanitized_metadata = _sanitize_value(metadata)

    if not isinstance(sanitized_metadata, dict):
        return {}

    return sanitized_metadata


def sanitize_context_value(
    value: Any,
) -> Any:
    """
    Sanitize an arbitrary context value.

    Args:
        value: Untrusted value.

    Returns:
        A privacy-safe value.
    """
    return _sanitize_value(value)


def log_context_event(
    context: MCPRequestContext,
    event: str,
    **attributes: Any,
) -> None:
    """
    Log a privacy-safe MCP context event.

    Args:
        context: Active request context.
        event: Event name.
        **attributes: Safe contextual attributes.

    Raises:
        ValidationError: If the event name is invalid.
    """
    if not isinstance(
        context,
        MCPRequestContext,
    ):
        raise ValidationError(
            "A valid MCP request context is required.",
        )

    if not isinstance(event, str) or not event.strip():
        raise ValidationError(
            "Event name is required.",
        )

    safe_attributes = sanitize_context_metadata(attributes)

    safe_tool_name = safe_attributes.get("tool_name")
    safe_metadata = safe_attributes.get("metadata")

    log_message = (
        f"{event.strip()} "
        f"request_id={context.request_id} "
        f"correlation_id={context.correlation_id} "
        f"tenant_id={context.tenant_id}"
    )

    if safe_tool_name is not None:
        log_message += f" tool_name={safe_tool_name}"

    if safe_metadata is not None:
        try:
            serialized_metadata = json.dumps(
                safe_metadata,
                default=str,
                separators=(",", ":"),
                sort_keys=True,
            )
        except (TypeError, ValueError):
            serialized_metadata = UNSERIALIZABLE_VALUE

        log_message += f" metadata={serialized_metadata}"

    logger.info(log_message)