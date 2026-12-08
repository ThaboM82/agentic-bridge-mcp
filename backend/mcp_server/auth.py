"""
Authentication and authorization for the AgenticBridge MCP server.

The HTTP gateway or MCP transport adapter verifies caller identity and supplies
a trusted principal. This module validates that principal, checks required
scopes, and enforces tenant isolation.

Security rules:
- Never trust caller-supplied user or tenant IDs for authorization.
- Require an authenticated principal for every tool invocation.
- Use scope-based authorization for each tool category.
- Validate authorization inputs before authorization decisions.
- Never log tokens, credentials, or raw authentication headers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID

from app.core.exceptions import (
    AuthenticationError,
    AuthorizationError,
    ValidationError,
)


@dataclass(frozen=True)
class MCPPrincipal:
    """Authenticated MCP caller identity and authorization scopes."""

    user_id: str
    tenant_id: str
    role: str
    scopes: frozenset[str]

    @property
    def can_start_workflows(self) -> bool:
        """Whether the caller may start workflow executions."""
        return "workflows:write" in self.scopes

    @property
    def can_read_workflows(self) -> bool:
        """Whether the caller may read workflow execution status."""
        return "workflows:read" in self.scopes

    @property
    def can_cancel_workflows(self) -> bool:
        """Whether the caller may cancel workflow executions."""
        return "workflows:cancel" in self.scopes

    @property
    def can_review_workflows(self) -> bool:
        """Whether the caller may approve or reject workflows."""
        return "workflows:review" in self.scopes

    @property
    def can_read_documents(self) -> bool:
        """Whether the caller may read document metadata."""
        return "documents:read" in self.scopes

    @property
    def can_retrieve_context(self) -> bool:
        """Whether the caller may perform semantic retrieval."""
        return "documents:read" in self.scopes


def _normalize_scopes(
    scopes: Any,
) -> frozenset[str]:
    """
    Normalize trusted scope claims into a bounded lowercase set.

    Args:
        scopes: Scope claims supplied by the authentication adapter.

    Returns:
        A normalized scope set.

    Raises:
        AuthorizationError: If scope claims are malformed.
    """
    if scopes is None:
        return frozenset()

    if isinstance(scopes, str):
        normalized_scopes = {
            scope.strip().lower()
            for scope in scopes.replace(",", " ").split()
            if scope.strip()
        }

        return frozenset(normalized_scopes)

    if isinstance(scopes, (list, tuple, set, frozenset)):
        normalized_scopes: set[str] = set()

        for scope in scopes:
            if not isinstance(scope, str):
                raise AuthorizationError(
                    "Authenticated caller has invalid authorization scopes.",
                )

            normalized_scope = scope.strip().lower()

            if normalized_scope:
                normalized_scopes.add(normalized_scope)

        return frozenset(normalized_scopes)

    raise AuthorizationError(
        "Authenticated caller has invalid authorization scopes.",
    )


def build_principal_from_claims(
    claims: dict[str, Any],
) -> MCPPrincipal:
    """
    Build an MCP principal from trusted authentication claims.

    Args:
        claims: Claims supplied by the verified authentication adapter.

    Returns:
        An authenticated MCP principal.

    Raises:
        AuthenticationError: If required claims are missing.
        AuthorizationError: If scope claims are malformed.
    """
    if not isinstance(claims, dict):
        raise AuthenticationError(
            "Authenticated caller claims must be a mapping.",
        )

    user_id = claims.get("sub") or claims.get("user_id")
    tenant_id = claims.get("tenant_id")
    role = claims.get("role") or "viewer"
    scopes = claims.get("scopes")

    if not user_id or not isinstance(user_id, str):
        raise AuthenticationError(
            "Authenticated caller is missing a user identity.",
        )

    if not tenant_id or not isinstance(tenant_id, str):
        raise AuthenticationError(
            "Authenticated caller is missing a tenant identity.",
        )

    normalized_scopes = _normalize_scopes(scopes)

    return MCPPrincipal(
        user_id=user_id.strip(),
        tenant_id=tenant_id.strip(),
        role=str(role).strip().lower() or "viewer",
        scopes=normalized_scopes,
    )


async def get_authenticated_principal(
    context: Any,
) -> MCPPrincipal:
    """
    Resolve the authenticated MCP principal from a request context.

    Args:
        context: MCP request context.

    Returns:
        An authenticated MCP principal.

    Raises:
        AuthenticationError: If authentication context is unavailable.
    """
    if context is None:
        raise AuthenticationError(
            "MCP request context is required.",
        )

    request_context = getattr(
        context,
        "request_context",
        None,
    )

    if request_context is None:
        raise AuthenticationError(
            "MCP request context is required.",
        )

    principal = getattr(
        request_context,
        "principal",
        None,
    )

    if not isinstance(principal, MCPPrincipal):
        raise AuthenticationError(
            "MCP caller authentication is required.",
        )

    if not principal.user_id or not principal.tenant_id:
        raise AuthenticationError(
            "Authenticated MCP caller is missing tenant or user identity.",
        )

    return principal


def require_scope(
    principal: MCPPrincipal,
    *,
    scope: str,
) -> None:
    """
    Require an authorization scope.

    Args:
        principal: Authenticated MCP principal.
        scope: Required scope.

    Raises:
        ValidationError: If the requested scope is invalid.
        AuthorizationError: If the caller lacks the required scope.
    """
    if not isinstance(principal, MCPPrincipal):
        raise AuthenticationError(
            "A valid authenticated principal is required.",
        )

    if not isinstance(scope, str) or not scope.strip():
        raise ValidationError(
            "Authorization scope is required.",
        )

    normalized_scope = scope.strip().lower()

    if normalized_scope not in principal.scopes:
        raise AuthorizationError(
            "Caller is not authorized to perform this operation.",
        )


def ensure_tenant_access(
    principal: MCPPrincipal,
    *,
    tenant_id: str | UUID,
) -> None:
    """
    Ensure a caller may access a tenant-scoped resource.

    Args:
        principal: Authenticated MCP principal.
        tenant_id: Tenant identifier for the requested resource.

    Raises:
        ValidationError: If the tenant identifier is invalid.
        AuthorizationError: If the tenant does not match the caller.
    """
    if not isinstance(principal, MCPPrincipal):
        raise AuthenticationError(
            "A valid authenticated principal is required.",
        )

    if isinstance(tenant_id, UUID):
        normalized_tenant_id = str(tenant_id)
    elif isinstance(tenant_id, str):
        normalized_tenant_id = tenant_id.strip()
    else:
        normalized_tenant_id = ""

    if not normalized_tenant_id:
        raise ValidationError(
            "Tenant identifier is required.",
        )

    if normalized_tenant_id != principal.tenant_id:
        raise AuthorizationError(
            "Caller is not authorized to access this tenant resource.",
        )