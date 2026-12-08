"""
Authentication and authorization dependencies for AgenticBridge.

This module provides JWT-based authentication, development-mode identity
resolution, role and scope authorization helpers, and normalized current-user
context for API routes.
"""

from __future__ import annotations

import logging
from typing import Annotated, Any, Callable

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import settings


logger = logging.getLogger(__name__)


bearer_scheme = HTTPBearer(
    auto_error=False,
    description="Paste a JWT access token using the Bearer scheme.",
)


class AuthError(Exception):
    """Base authentication or authorization error."""


class InvalidTokenError(AuthError):
    """Raised when a bearer token is missing, malformed, or invalid."""


class InsufficientPermissionsError(AuthError):
    """Raised when an authenticated user lacks a required role or scope."""


class CurrentUser:
    """
    Normalized authenticated identity.

    `raw_claims` retains provider-specific claims, but application code should
    rely on the typed fields wherever possible.
    """

    def __init__(
        self,
        subject: str,
        email: str | None = None,
        tenant_id: str | None = None,
        roles: list[str] | None = None,
        scopes: list[str] | None = None,
        permissions: list[str] | None = None,
        token_type: str | None = None,
        raw_claims: dict[str, Any] | None = None,
    ) -> None:
        self.id = subject
        self.subject = subject
        self.email = email
        self.tenant_id = tenant_id
        self.roles = roles or []
        self.scopes = scopes or []
        self.permissions = permissions or []
        self.token_type = token_type or "access"
        self.raw_claims = raw_claims or {}

    @property
    def is_authenticated(self) -> bool:
        """Return whether the identity represents an authenticated caller."""
        return bool(self.subject)

    @property
    def is_development_user(self) -> bool:
        """Return whether this is the local development identity."""
        return self.raw_claims.get("auth_mode") == "development"

    def has_role(self, *required_roles: str) -> bool:
        """Return whether the user has at least one required role."""
        return any(role in self.roles for role in required_roles)

    def has_all_roles(self, *required_roles: str) -> bool:
        """Return whether the user has every required role."""
        return all(role in self.roles for role in required_roles)

    def has_scope(self, *required_scopes: str) -> bool:
        """Return whether the user has at least one required scope."""
        return any(scope in self.scopes for scope in required_scopes)

    def has_all_scopes(self, *required_scopes: str) -> bool:
        """Return whether the user has every required scope."""
        return all(scope in self.scopes for scope in required_scopes)

    def has_permission(self, *required_permissions: str) -> bool:
        """Return whether the user has at least one required permission."""
        return any(
            permission in self.permissions
            for permission in required_permissions
        )

    def has_all_permissions(self, *required_permissions: str) -> bool:
        """Return whether the user has every required permission."""
        return all(
            permission in self.permissions
            for permission in required_permissions
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe representation of the authenticated user."""
        return {
            "id": self.id,
            "email": self.email,
            "tenant_id": self.tenant_id,
            "roles": self.roles,
            "scopes": self.scopes,
            "permissions": self.permissions,
            "token_type": self.token_type,
        }

    def __repr__(self) -> str:
        """Return a concise representation of the authenticated user."""
        return (
            f"<CurrentUser subject={self.subject!r} "
            f"tenant_id={self.tenant_id!r} "
            f"roles={self.roles!r}>"
        )


def _development_user(
    credentials: HTTPAuthorizationCredentials | None,
) -> CurrentUser:
    """
    Return a development identity when authentication is explicitly disabled.

    Never enable this outside local development or tests.
    """
    if credentials and credentials.credentials:
        logger.warning(
            "Development authentication is enabled; "
            "bearer token was not validated."
        )

    return CurrentUser(
        subject="development-user",
        email="developer@localhost",
        tenant_id="development-tenant",
        roles=["admin", "editor", "reviewer"],
        scopes=[
            "workflow:read",
            "workflow:execute",
            "documents:read",
            "documents:write",
        ],
        permissions=[
            "documents:create",
            "documents:read",
            "documents:update",
            "documents:delete",
            "workflows:execute",
        ],
        token_type="development",
        raw_claims={
            "auth_mode": "development",
            "sub": "development-user",
            "email": "developer@localhost",
            "tenant_id": "development-tenant",
        },
    )


def _decode_jwt(token: str) -> dict[str, Any]:
    """
    Decode and validate a JWT access token.

    Uses a fixed algorithm allowlist and requires expiration, issuer,
    audience, and subject claims.
    """
    try:
        claims = jwt.decode(
            token,
            key=settings.SECRET_KEY,
            algorithms=[settings.JWT_ALGORITHM],
            audience=settings.JWT_AUDIENCE,
            issuer=settings.JWT_ISSUER,
            options={
                "require": ["exp", "iss", "aud", "sub"],
            },
            leeway=settings.JWT_LEEWAY_SECONDS,
        )
    except jwt.ExpiredSignatureError as exc:
        raise InvalidTokenError("Access token has expired.") from exc
    except jwt.InvalidAudienceError as exc:
        raise InvalidTokenError("Access token audience is invalid.") from exc
    except jwt.InvalidIssuerError as exc:
        raise InvalidTokenError("Access token issuer is invalid.") from exc
    except jwt.PyJWTError as exc:
        logger.warning("JWT validation failed: %s", exc)
        raise InvalidTokenError("Access token is invalid.") from exc

    token_type = claims.get("token_type", "access")

    if token_type != "access":
        raise InvalidTokenError(
            "Access token is required for authenticated API requests."
        )

    return claims


def _extract_roles_and_scopes(
    claims: dict[str, Any],
) -> tuple[list[str], list[str], list[str]]:
    """
    Extract roles, scopes, and permissions from common JWT claim formats.

    Supports:
    - roles: ["admin", "editor"]
    - realm_access.roles: ["admin"]
    - scope: "workflow:execute documents:read"
    - scopes: ["workflow:execute"]
    - permissions: ["documents:create"]
    """
    roles: list[str] = claims.get("roles") or []

    realm_access = claims.get("realm_access") or {}
    if isinstance(realm_access, dict):
        roles.extend(realm_access.get("roles") or [])

    scopes: list[str] = claims.get("scopes") or []

    raw_scope = claims.get("scope")
    if isinstance(raw_scope, str):
        scopes.extend(raw_scope.split())

    permissions: list[str] = claims.get("permissions") or []

    return (
        list(dict.fromkeys(roles)),
        list(dict.fromkeys(scopes)),
        list(dict.fromkeys(permissions)),
    )


def _unauthorized(
    detail: str,
) -> HTTPException:
    """Return a standardized bearer-token authentication error."""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


async def get_current_user(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(bearer_scheme),
    ],
) -> CurrentUser:
    """
    Authenticate the caller using a Bearer JWT.

    In development mode, returns a local development identity without
    validating the token.
    """
    if settings.AUTH_MODE.lower() == "development":
        return _development_user(credentials)

    if credentials is None or not credentials.credentials:
        raise _unauthorized("Missing bearer token.")

    claims = _decode_jwt(credentials.credentials)

    subject = claims.get("sub")
    if not subject or not isinstance(subject, str):
        raise _unauthorized("Access token is missing a subject claim.")

    roles, scopes, permissions = _extract_roles_and_scopes(claims)

    tenant_id = claims.get("tenant_id")
    if tenant_id is not None and not isinstance(tenant_id, str):
        tenant_id = str(tenant_id)

    token_type = claims.get("token_type", "access")

    return CurrentUser(
        subject=subject,
        email=claims.get("email"),
        tenant_id=tenant_id,
        roles=roles,
        scopes=scopes,
        permissions=permissions,
        token_type=token_type,
        raw_claims=claims,
    )


CurrentUserDependency = Annotated[CurrentUser, Depends(get_current_user)]


async def get_optional_current_user(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(bearer_scheme),
    ],
) -> CurrentUser | None:
    """
    Resolve an optional authenticated identity.

    Returns `None` when no bearer token is supplied. Invalid tokens still fail
    authentication when JWT mode is enabled.
    """
    if credentials is None or not credentials.credentials:
        return None

    return await get_current_user(credentials)


def require_authentication(
    current_user: CurrentUserDependency,
) -> CurrentUser:
    """Require an authenticated caller."""
    if not current_user.is_authenticated:
        raise _unauthorized("Authentication is required.")

    return current_user


def require_roles(*required_roles: str) -> Callable[..., CurrentUser]:
    """
    Create a dependency that requires at least one of the supplied roles.

    Example:
        dependencies=[Depends(require_roles("admin", "publisher"))]
    """

    async def checker(
        current_user: CurrentUserDependency,
    ) -> CurrentUser:
        if not current_user.has_role(*required_roles):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    "You do not have permission to perform this action."
                ),
            )
        return current_user

    return checker


def require_all_roles(*required_roles: str) -> Callable[..., CurrentUser]:
    """
    Create a dependency that requires every supplied role.

    Example:
        dependencies=[Depends(require_all_roles("admin", "reviewer"))]
    """

    async def checker(
        current_user: CurrentUserDependency,
    ) -> CurrentUser:
        if not current_user.has_all_roles(*required_roles):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    "You do not have permission to perform this action."
                ),
            )
        return current_user

    return checker


def require_scopes(*required_scopes: str) -> Callable[..., CurrentUser]:
    """
    Create a dependency that requires at least one of the supplied scopes.

    Example:
        dependencies=[Depends(require_scopes("workflow:execute"))]
    """

    async def checker(
        current_user: CurrentUserDependency,
    ) -> CurrentUser:
        if not current_user.has_scope(*required_scopes):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient scopes for this operation.",
            )
        return current_user

    return checker


def require_all_scopes(*required_scopes: str) -> Callable[..., CurrentUser]:
    """
    Create a dependency that requires every supplied scope.

    Example:
        dependencies=[Depends(require_all_scopes("documents:read", "documents:write"))]
    """

    async def checker(
        current_user: CurrentUserDependency,
    ) -> CurrentUser:
        if not current_user.has_all_scopes(*required_scopes):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient scopes for this operation.",
            )
        return current_user

    return checker


def require_permissions(
    *required_permissions: str,
) -> Callable[..., CurrentUser]:
    """
    Create a dependency that requires at least one supplied permission.

    Example:
        dependencies=[Depends(require_permissions("documents:create"))]
    """

    async def checker(
        current_user: CurrentUserDependency,
    ) -> CurrentUser:
        if not current_user.has_permission(*required_permissions):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions for this operation.",
            )
        return current_user

    return checker


def require_tenant_access(
    current_user: CurrentUserDependency,
) -> CurrentUser:
    """
    Require a tenant-scoped authenticated caller.

    Development identities receive a local development tenant identifier.
    """
    if not current_user.is_authenticated:
        raise _unauthorized("Authentication is required.")

    if not current_user.tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access token does not include a tenant context.",
        )

    return current_user


__all__ = [
    "AuthError",
    "CurrentUser",
    "CurrentUserDependency",
    "InsufficientPermissionsError",
    "InvalidTokenError",
    "bearer_scheme",
    "get_current_user",
    "get_optional_current_user",
    "require_all_roles",
    "require_all_scopes",
    "require_authentication",
    "require_permissions",
    "require_roles",
    "require_scopes",
    "require_tenant_access",
]