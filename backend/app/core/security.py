"""Security primitives for AgenticBridge-MCP.

Authentication and authorization policy belongs in app/core/auth.py.
HTTP concerns belong in routers and dependencies.

Security rules:
- Passwords are hashed with Argon2id.
- Plaintext passwords, tokens, and keys must not be logged.
- JWT algorithms are configured server-side.
- Standard JWT claims cannot be overridden through additional_claims.
- JWTs include issuer, audience, issuance time, expiry, and a unique jti.
- API keys are returned in plaintext only when generated.
- API-key hashes are compared with constant-time comparison.
- Invalid cryptographic configuration fails closed.

This implementation supports shared-secret HMAC JWT signing only.
Revocation checking is optional and must be supplied by the caller.
"""

from __future__ import annotations

import hashlib
import hmac
import inspect
import logging
import math
import secrets
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import jwt
from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher  # pyright: ignore[reportMissingImports]

from app.core.config import settings
from app.core.exceptions import AuthenticationError

logger = logging.getLogger(__name__)


class SecurityError(Exception):
    """Base class for security-related failures."""


class InvalidCredentialsError(SecurityError):
    """Raised when supplied credentials cannot be verified or accepted."""


class InvalidTokenError(SecurityError, AuthenticationError):
    """Raised when a token is malformed, expired, or fails validation."""


class TokenRevokedError(InvalidTokenError):
    """Raised when a token's jti has been revoked."""


class WeakSecretError(SecurityError):
    """Raised when cryptographic configuration is missing or unsafe."""


def _setting(name: str, default: Any) -> Any:
    """Read an optional settings value without requiring every JWT field."""
    return getattr(settings, name, default)


def _secret_setting(name: str, default: str = "") -> str:
    """Read a secret-like settings value and unwrap Pydantic SecretStr values."""
    value = _setting(name, default)
    if value is None:
        return ""
    if hasattr(value, "get_secret_value"):
        value = value.get_secret_value()
    return value if isinstance(value, str) else ""


def _resolve_jwt_secret() -> str:
    """
    Resolve the JWT signing secret.

    ``JWT_SECRET_KEY`` takes precedence. An unset or empty value falls back
    to ``SECRET_KEY``. Returns an empty string when neither is configured,
    which ``JWTService`` rejects.
    """
    return (
        _secret_setting("JWT_SECRET_KEY").strip()
        or _secret_setting("SECRET_KEY").strip()
    )


class PasswordService:
    """Hash and verify passwords using the configured Argon2id hasher."""

    MIN_PASSWORD_LENGTH = 12
    MAX_PASSWORD_LENGTH = 256

    def __init__(self) -> None:
        self._argon2_hasher = Argon2Hasher()
        self._hasher = PasswordHash([self._argon2_hasher])

    def hash_password(self, password: str | None) -> str:
        """Validate and hash a new plaintext password."""
        self._validate_password(password)
        return self._hasher.hash(password)

    def verify_password(
        self,
        password: str | None,
        password_hash: str | None,
    ) -> bool:
        """Verify an existing password."""
        if not self._valid_verification_input(password, password_hash):
            return False
        try:
            return self._hasher.verify(password, password_hash)
        except Exception:
            logger.warning("password_verification_error")
            return False

    def verify_and_update(
        self,
        password: str | None,
        password_hash: str | None,
    ) -> tuple[bool, str | None]:
        """Verify a password and return an upgraded hash when necessary."""
        if not self._valid_verification_input(password, password_hash):
            return False, None
        try:
            return self._hasher.verify_and_update(password, password_hash)
        except Exception:
            logger.warning("password_verification_update_error")
            return False, None

    def needs_rehash(self, password_hash: str | None) -> bool:
        """Return whether a recognized Argon2 hash needs upgrading."""
        if not isinstance(password_hash, str) or not password_hash:
            return False
        try:
            if not self._argon2_hasher.identify(password_hash):
                return False
            return self._argon2_hasher.check_needs_rehash(password_hash)
        except Exception:
            return False

    def _valid_verification_input(
        self,
        password: str | None,
        password_hash: str | None,
    ) -> bool:
        """Reject missing, malformed, or excessively long input."""
        return (
            isinstance(password, str)
            and bool(password)
            and len(password) <= self.MAX_PASSWORD_LENGTH
            and isinstance(password_hash, str)
            and bool(password_hash)
        )

    def _validate_password(self, password: str | None) -> None:
        """Validate password type and length without altering its contents."""
        if not isinstance(password, str):
            raise InvalidCredentialsError("Password must be a string.")
        if len(password) < self.MIN_PASSWORD_LENGTH:
            raise InvalidCredentialsError(
                "Password must contain at least "
                f"{self.MIN_PASSWORD_LENGTH} characters."
            )
        if len(password) > self.MAX_PASSWORD_LENGTH:
            raise InvalidCredentialsError(
                "Password must contain no more than "
                f"{self.MAX_PASSWORD_LENGTH} characters."
            )


password_service = PasswordService()


TokenType = Literal["access", "refresh", "service"]
RevokedJTIChecker = Callable[[str], bool]


class JWTService:
    """Create and validate HMAC-signed JWTs."""

    REQUIRED_CLAIMS = frozenset({
        "sub", "exp", "iat", "iss", "aud", "jti", "token_type",
    })
    RESERVED_CLAIMS = frozenset({
        "sub", "exp", "iat", "nbf", "iss", "aud", "jti",
        "token_type", "roles", "scopes",
    })
    ALLOWED_TOKEN_TYPES = frozenset({"access", "refresh", "service"})
    HMAC_MIN_SECRET_BYTES = {
        "HS256": 32,
        "HS384": 48,
        "HS512": 64,
    }
    MIN_HS_SECRET_BYTES = 32

    def __init__(
        self,
        secret_key: str | None = None,
        algorithm: str | None = None,
        issuer: str | None = None,
        audience: str | None = None,
        access_token_expire_minutes: int | None = None,
        refresh_token_expire_days: int = 14,
        leeway_seconds: int | None = None,
    ) -> None:
        if secret_key is None:
            secret_key = _resolve_jwt_secret()
        self.secret_key = secret_key
        self.algorithm = (
            _setting("JWT_ALGORITHM", "HS256")
            if algorithm is None
            else algorithm
        )
        self.issuer = (
            _setting("JWT_ISSUER", "agentic-bridge-mcp")
            if issuer is None
            else issuer
        )
        self.audience = (
            _setting("JWT_AUDIENCE", "agentic-bridge-mcp")
            if audience is None
            else audience
        )
        self.access_token_expire_minutes = (
            _setting(
                "JWT_ACCESS_TOKEN_EXPIRE_MINUTES",
                _setting("ACCESS_TOKEN_EXPIRE_MINUTES", 30),
            )
            if access_token_expire_minutes is None
            else access_token_expire_minutes
        )
        self.refresh_token_expire_days = refresh_token_expire_days
        self.leeway_seconds = (
            _setting("JWT_LEEWAY_SECONDS", 0)
            if leeway_seconds is None
            else leeway_seconds
        )
        self._validate_configuration()

    def create_access_token(
        self,
        subject: str | None,
        roles: list[str] | None = None,
        scopes: list[str] | None = None,
        additional_claims: dict[str, Any] | None = None,
        expires_in_minutes: int | None = None,
        expires_in: timedelta | None = None,
    ) -> tuple[str, str]:
        """Create an access token and return (encoded_token, jti)."""
        lifetime = self._resolve_lifetime(
            expires_in=expires_in,
            explicit_value=expires_in_minutes,
            default_value=self.access_token_expire_minutes,
            unit="minutes",
        )
        return self._create_token(
            subject=subject,
            token_type="access",
            expires_delta=lifetime,
            roles=roles,
            scopes=scopes,
            additional_claims=additional_claims,
        )

    def create_refresh_token(
        self,
        subject: str | None,
        roles: list[str] | None = None,
        scopes: list[str] | None = None,
        additional_claims: dict[str, Any] | None = None,
        expires_in_days: int | None = None,
        expires_in: timedelta | None = None,
    ) -> tuple[str, str]:
        """Create a refresh token and return (encoded_token, jti)."""
        lifetime = self._resolve_lifetime(
            expires_in=expires_in,
            explicit_value=expires_in_days,
            default_value=self.refresh_token_expire_days,
            unit="days",
        )
        return self._create_token(
            subject=subject,
            token_type="refresh",
            expires_delta=lifetime,
            roles=roles,
            scopes=scopes,
            additional_claims=additional_claims,
        )

    def create_service_token(
        self,
        subject: str | None,
        scopes: list[str] | None = None,
        expires_in_minutes: int = 15,
        expires_in: timedelta | None = None,
    ) -> tuple[str, str]:
        """Create a service token and return (encoded_token, jti)."""
        lifetime = self._resolve_lifetime(
            expires_in=expires_in,
            explicit_value=expires_in_minutes,
            default_value=15,
            unit="minutes",
        )
        return self._create_token(
            subject=subject,
            token_type="service",
            expires_delta=lifetime,
            roles=["service"],
            scopes=scopes,
            additional_claims=None,
        )

    def decode_token(
        self,
        token: str | None,
        expected_type: TokenType | None = None,
        revoked_jti_checker: RevokedJTIChecker | None = None,
    ) -> dict[str, Any]:
        """Validate signature, claims, token type, and optional revocation."""
        if not isinstance(token, str) or not token.strip():
            raise InvalidTokenError("Token is missing.")
        if expected_type is not None and (
            not isinstance(expected_type, str)
            or expected_type not in self.ALLOWED_TOKEN_TYPES
        ):
            raise InvalidTokenError("Expected token type is invalid.")
        try:
            claims = jwt.decode(
                token,
                key=self.secret_key,
                algorithms=[self.algorithm],
                audience=self.audience,
                issuer=self.issuer,
                leeway=self.leeway_seconds,
                options={
                    "require": sorted(self.REQUIRED_CLAIMS),
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_iat": True,
                    "verify_nbf": True,
                    "verify_aud": True,
                    "verify_iss": True,
                },
            )
        except jwt.ExpiredSignatureError as exc:
            raise InvalidTokenError("Token has expired.") from exc
        except jwt.InvalidAudienceError as exc:
            raise InvalidTokenError("Token audience is invalid.") from exc
        except jwt.InvalidIssuerError as exc:
            raise InvalidTokenError("Token issuer is invalid.") from exc
        except jwt.PyJWTError as exc:
            logger.warning("jwt_validation_failed")
            raise InvalidTokenError("Token is invalid.") from exc
        self._validate_claims(claims)
        if (
            expected_type is not None
            and claims["token_type"] != expected_type
        ):
            raise InvalidTokenError("Token type mismatch.")
        if revoked_jti_checker is not None:
            self._check_revocation(
                claims["jti"],
                revoked_jti_checker,
            )
        return claims

    def _create_token(
        self,
        subject: str | None,
        token_type: TokenType,
        expires_delta: timedelta,
        roles: list[str] | None = None,
        scopes: list[str] | None = None,
        additional_claims: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        """Create a signed JWT without allowing protected-claim overrides."""
        if not isinstance(subject, str) or not subject.strip():
            raise InvalidTokenError("Token subject cannot be empty.")
        if (
            not isinstance(token_type, str)
            or token_type not in self.ALLOWED_TOKEN_TYPES
        ):
            raise InvalidTokenError("Token type is invalid.")
        if not isinstance(expires_delta, timedelta):
            raise InvalidTokenError("Token lifetime must be a timedelta.")
        if expires_delta.total_seconds() < 1:
            raise InvalidTokenError(
                "Token lifetime must be at least one second."
            )
        token_roles = self._validate_string_list(roles, "roles")
        token_scopes = self._validate_string_list(scopes, "scopes")
        if additional_claims is not None:
            if not isinstance(additional_claims, dict):
                raise InvalidTokenError(
                    "Additional claims must be a dictionary."
                )
            if any(
                not isinstance(key, str)
                for key in additional_claims
            ):
                raise InvalidTokenError(
                    "Additional claim names must be strings."
                )
            if self.RESERVED_CLAIMS.intersection(additional_claims):
                raise InvalidTokenError(
                    "Additional claims cannot override protected claims."
                )
        now = datetime.now(timezone.utc)
        try:
            expires_at = now + expires_delta
        except OverflowError as exc:
            raise InvalidTokenError(
                "Token lifetime is out of range."
            ) from exc
        jti = str(uuid.uuid4())
        claims: dict[str, Any] = dict(additional_claims or {})
        claims.update({
            "sub": subject,
            "token_type": token_type,
            "roles": token_roles,
            "scopes": token_scopes,
            "iat": int(now.timestamp()),
            "exp": int(expires_at.timestamp()),
            "iss": self.issuer,
            "aud": self.audience,
            "jti": jti,
        })
        try:
            token = jwt.encode(
                claims,
                key=self.secret_key,
                algorithm=self.algorithm,
            )
        except (jwt.PyJWTError, TypeError, ValueError) as exc:
            raise InvalidTokenError(
                "Token could not be created."
            ) from exc
        return token, jti

    def _validate_claims(self, claims: dict[str, Any]) -> None:
        """Validate claim types and application-specific invariants."""
        for name in ("sub", "jti", "iss"):
            value = claims.get(name)
            if not isinstance(value, str) or not value.strip():
                raise InvalidTokenError(
                    f"Token {name} claim is invalid."
                )
        token_type = claims.get("token_type")
        if (
            not isinstance(token_type, str)
            or token_type not in self.ALLOWED_TOKEN_TYPES
        ):
            raise InvalidTokenError("Token type is invalid.")
        for name in ("iat", "exp", "nbf"):
            if name not in claims:
                continue
            value = claims[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or (
                    isinstance(value, float)
                    and not math.isfinite(value)
                )
            ):
                raise InvalidTokenError(
                    f"Token {name} claim is invalid."
                )
        if claims["exp"] <= claims["iat"]:
            raise InvalidTokenError(
                "Token expiry must be after issuance."
            )
        if "nbf" in claims and claims["nbf"] >= claims["exp"]:
            raise InvalidTokenError(
                "Token validity window is invalid."
            )
        for name in ("roles", "scopes"):
            if name in claims:
                if claims[name] is None:
                    raise InvalidTokenError(
                        f"Token {name} claim is invalid."
                    )
                self._validate_string_list(claims[name], name)

    @staticmethod
    def _validate_string_list(
        values: list[str] | None,
        field_name: str,
    ) -> list[str]:
        """Validate and copy a roles or scopes list."""
        if values is None:
            return []
        if not isinstance(values, list) or any(
            not isinstance(value, str) or not value.strip()
            for value in values
        ):
            raise InvalidTokenError(
                f"Token {field_name} must be a list of non-empty strings."
            )
        return list(values)

    @staticmethod
    def _resolve_lifetime(
        *,
        expires_in: timedelta | None,
        explicit_value: int | None,
        default_value: int,
        unit: Literal["minutes", "days"],
    ) -> timedelta:
        """Resolve expiry overrides without treating zero as absent."""
        if expires_in is not None:
            if not isinstance(expires_in, timedelta):
                raise InvalidTokenError(
                    "expires_in must be a timedelta."
                )
            return expires_in
        value = (
            default_value
            if explicit_value is None
            else explicit_value
        )
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
        ):
            raise InvalidTokenError(
                "Token lifetime must be a positive integer."
            )
        try:
            return timedelta(**{unit: value})
        except OverflowError as exc:
            raise InvalidTokenError(
                "Token lifetime is out of range."
            ) from exc

    @staticmethod
    def _check_revocation(
        jti: str,
        checker: RevokedJTIChecker,
    ) -> None:
        """Fail closed when a revocation check fails or is incompatible."""
        if not callable(checker):
            raise InvalidTokenError(
                "Revocation checker must be callable."
            )
        try:
            revoked = checker(jti)
        except Exception as exc:
            logger.warning("jwt_revocation_check_failed")
            raise InvalidTokenError(
                "Token revocation status could not be verified."
            ) from exc
        if inspect.isawaitable(revoked):
            if inspect.iscoroutine(revoked):
                revoked.close()
            raise InvalidTokenError(
                "Async revocation checkers are not supported "
                "by decode_token."
            )
        if not isinstance(revoked, bool):
            raise InvalidTokenError(
                "Revocation checker must return a boolean."
            )
        if revoked:
            raise TokenRevokedError("Token has been revoked.")

    def _validate_configuration(self) -> None:
        """Validate the shared-secret JWT configuration."""
        if (
            not isinstance(self.algorithm, str)
            or self.algorithm not in self.HMAC_MIN_SECRET_BYTES
        ):
            raise WeakSecretError(
                "JWTService supports only HS256, HS384, and HS512."
            )
        if (
            not isinstance(self.secret_key, str)
            or not self.secret_key.strip()
        ):
            raise WeakSecretError(
                "JWT secret key is not configured. "
                "Set JWT_SECRET_KEY or SECRET_KEY."
            )
        minimum_bytes = self.HMAC_MIN_SECRET_BYTES[self.algorithm]
        if len(self.secret_key.encode("utf-8")) < minimum_bytes:
            raise WeakSecretError(
                f"{self.algorithm} secret keys must contain "
                f"at least {minimum_bytes} bytes."
            )
        if len(set(self.secret_key)) == 1:
            raise WeakSecretError(
                "JWT secret key must not be a repeated character."
            )
        for name, value in (
            ("issuer", self.issuer),
            ("audience", self.audience),
        ):
            if not isinstance(value, str) or not value.strip():
                raise WeakSecretError(
                    f"JWT {name} must be a non-empty string."
                )
        for name, value in (
            (
                "access_token_expire_minutes",
                self.access_token_expire_minutes,
            ),
            (
                "refresh_token_expire_days",
                self.refresh_token_expire_days,
            ),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise WeakSecretError(
                    f"JWT {name} must be a positive integer."
                )
        if (
            isinstance(self.leeway_seconds, bool)
            or not isinstance(self.leeway_seconds, int)
            or self.leeway_seconds < 0
        ):
            raise WeakSecretError(
                "JWT leeway_seconds must be a non-negative integer."
            )


def decode_access_token(
    token: str | None,
    revoked_jti_checker: RevokedJTIChecker | None = None,
) -> dict[str, Any]:
    """Decode and validate an access token."""
    return jwt_service.decode_token(
        token,
        expected_type="access",
        revoked_jti_checker=revoked_jti_checker,
    )


jwt_service = JWTService()


class APIKeyService:
    """Create high-entropy API keys and verify their stored SHA-256 hashes."""

    KEY_PREFIX = "abmcp"
    KEY_BYTES = 32

    def generate_api_key(self) -> tuple[str, str, str]:
        """Return (plaintext_key, key_id, key_hash)."""
        raw_key = secrets.token_urlsafe(self.KEY_BYTES)
        plaintext_key = f"{self.KEY_PREFIX}_{raw_key}"
        key_id = str(uuid.uuid4())
        key_hash = self.hash_api_key(plaintext_key)
        return plaintext_key, key_id, key_hash

    def hash_api_key(self, api_key: str | None) -> str:
        """Hash a plaintext API key for storage."""
        if not isinstance(api_key, str) or not api_key.strip():
            raise InvalidCredentialsError("API key cannot be empty.")
        return hashlib.sha256(
            api_key.encode("utf-8")
        ).hexdigest()

    def verify_api_key(
        self,
        provided_key: str | None,
        stored_hash: str | None,
    ) -> bool:
        """Compare a provided key's hash with a valid stored digest."""
        if (
            not isinstance(provided_key, str)
            or not provided_key.strip()
            or not isinstance(stored_hash, str)
            or len(stored_hash) != 64
            or any(
                character not in "0123456789abcdefABCDEF"
                for character in stored_hash
            )
        ):
            return False
        try:
            provided_hash = self.hash_api_key(provided_key)
        except InvalidCredentialsError:
            return False
        return hmac.compare_digest(
            provided_hash,
            stored_hash.lower(),
        )


api_key_service = APIKeyService()


def generate_secure_token(
    byte_length: int | None = 32,
) -> str:
    """Generate a URL-safe random token using at least 16 random bytes."""
    if isinstance(byte_length, bool) or not isinstance(byte_length, int):
        raise ValueError("Token byte length must be an integer.")
    if byte_length < 16:
        raise ValueError("Token byte length must be at least 16.")
    return secrets.token_urlsafe(byte_length)


def generate_numeric_confirmation_code(
    length: int | None = 6,
) -> str:
    """Generate a random numeric confirmation code."""
    if isinstance(length, bool) or not isinstance(length, int):
        raise ValueError(
            "Confirmation code length must be an integer."
        )
    if not 4 <= length <= 10:
        raise ValueError(
            "Confirmation code length must be between 4 and 10."
        )
    return "".join(
        str(secrets.randbelow(10))
        for _ in range(length)
    )


def constant_time_equals(
    left: str | None,
    right: str | None,
) -> bool:
    """Compare non-empty strings using constant-time byte comparison."""
    if (
        not isinstance(left, str)
        or not isinstance(right, str)
        or not left
        or not right
    ):
        return False
    return hmac.compare_digest(
        left.encode("utf-8"),
        right.encode("utf-8"),
    )


__all__ = [
    "APIKeyService",
    "InvalidCredentialsError",
    "InvalidTokenError",
    "JWTService",
    "PasswordService",
    "SecurityError",
    "TokenRevokedError",
    "TokenType",
    "WeakSecretError",
    "api_key_service",
    "constant_time_equals",
    "decode_access_token",
    "generate_numeric_confirmation_code",
    "generate_secure_token",
    "jwt_service",
    "password_service",
]