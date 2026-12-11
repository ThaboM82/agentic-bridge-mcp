"""
Google Workspace authentication for the agentic-bridge backend.

Two entry points share one hardened core:

- ``GoogleWorkspaceAuth``: the original service-account API used by the
  Google Workspace client and service (``get_access_token``), now with
  scope allow-listing, subject validation, retry with backoff, and bounded
  per-scope credential caching.
- ``GoogleCredentialProvider`` / ``GoogleAuthConfig``: environment-driven
  configuration supporting service accounts (with optional domain-wide
  delegation) and per-user OAuth.

Security rules:
- Scopes are allow-listed. Defaults are read-only; write scopes require an
  explicit opt-in.
- Impersonation requires a valid subject; the provider API additionally
  requires an explicit allow-list of subject domains.
- Token endpoints must be HTTPS Google hosts, so a crafted key file cannot
  redirect credentials elsewhere.
- Private keys, client secrets, refresh tokens, access tokens, and
  delegated user identities are never logged, repr'd, or included in
  exception messages. Only non-sensitive metadata (mode, scope count,
  subject domain) is logged.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from google.auth.exceptions import GoogleAuthError, RefreshError, TransportError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials as UserCredentials
from google.oauth2.service_account import Credentials

from app.core.exceptions import AuthenticationError

logger = logging.getLogger(
    "agentic_bridge.integrations.google_workspace.auth",
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_SCOPES = 20
MAX_CREDENTIAL_FILE_BYTES = 64 * 1024
MAX_BACKOFF_SECONDS = 8.0
MAX_CACHED_SCOPE_SETS = 8
DEFAULT_MAX_REFRESH_ATTEMPTS = 3
DEFAULT_REFRESH_BACKOFF_SECONDS = 0.5
DEFAULT_MAX_CACHED_SUBJECTS = 128
TOKEN_EXPIRY_MARGIN_SECONDS = 300

ALLOWED_TOKEN_HOSTS = frozenset(
    {
        "oauth2.googleapis.com",
        "accounts.google.com",
        "www.googleapis.com",
    }
)

_EMAIL_PATTERN = re.compile(
    r"^[A-Za-z0-9._%+\-']+@(?:[A-Za-z0-9\-]+\.)+[A-Za-z]{2,}$"
)

SERVICE_ACCOUNT_REQUIRED_KEYS = frozenset(
    {"type", "client_email", "private_key", "token_uri"}
)
AUTHORIZED_USER_REQUIRED_KEYS = frozenset(
    {"client_id", "client_secret", "refresh_token"}
)


class GoogleScopes:
    """Known Google Workspace OAuth scopes."""

    DRIVE_READONLY = "https://www.googleapis.com/auth/drive.readonly"
    DOCS_READONLY = "https://www.googleapis.com/auth/documents.readonly"
    SHEETS_READONLY = "https://www.googleapis.com/auth/spreadsheets.readonly"
    CALENDAR_READONLY = "https://www.googleapis.com/auth/calendar.readonly"
    GMAIL_READONLY = "https://www.googleapis.com/auth/gmail.readonly"

    DRIVE_FILE = "https://www.googleapis.com/auth/drive.file"
    DRIVE = "https://www.googleapis.com/auth/drive"
    DOCS = "https://www.googleapis.com/auth/documents"
    SHEETS = "https://www.googleapis.com/auth/spreadsheets"
    CALENDAR_EVENTS = "https://www.googleapis.com/auth/calendar.events"
    CALENDAR = "https://www.googleapis.com/auth/calendar"
    GMAIL_SEND = "https://www.googleapis.com/auth/gmail.send"
    GMAIL_MODIFY = "https://www.googleapis.com/auth/gmail.modify"


READ_ONLY_SCOPES = frozenset(
    {
        GoogleScopes.DRIVE_READONLY,
        GoogleScopes.DOCS_READONLY,
        GoogleScopes.SHEETS_READONLY,
        GoogleScopes.CALENDAR_READONLY,
        GoogleScopes.GMAIL_READONLY,
    }
)

WRITE_SCOPES = frozenset(
    {
        GoogleScopes.DRIVE_FILE,
        GoogleScopes.DRIVE,
        GoogleScopes.DOCS,
        GoogleScopes.SHEETS,
        GoogleScopes.CALENDAR_EVENTS,
        GoogleScopes.CALENDAR,
        GoogleScopes.GMAIL_SEND,
        GoogleScopes.GMAIL_MODIFY,
    }
)

# Names kept for existing callers of GoogleWorkspaceAuth.
DRIVE_READONLY_SCOPE = GoogleScopes.DRIVE_READONLY
CALENDAR_READONLY_SCOPE = GoogleScopes.CALENDAR_READONLY

DEFAULT_GOOGLE_SCOPES = (
    DRIVE_READONLY_SCOPE,
    CALENDAR_READONLY_SCOPE,
)

# Default for the environment-driven provider.
DEFAULT_SCOPES: tuple[str, ...] = (
    GoogleScopes.DRIVE_READONLY,
    GoogleScopes.DOCS_READONLY,
    GoogleScopes.SHEETS_READONLY,
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class GoogleWorkspaceAuthError(AuthenticationError):
    """Base class for Google Workspace authentication failures."""


class GoogleWorkspaceConfigError(GoogleWorkspaceAuthError):
    """Credentials or settings are missing, malformed, or unsafe."""


class GoogleWorkspaceScopeError(GoogleWorkspaceConfigError):
    """A requested scope is not allowed."""


class GoogleWorkspaceDelegationError(GoogleWorkspaceConfigError):
    """Impersonation was requested but is not permitted."""


class GoogleWorkspaceTokenError(GoogleWorkspaceAuthError):
    """A token could not be obtained or refreshed."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


class AuthMode(str, Enum):
    """Supported credential modes."""

    SERVICE_ACCOUNT = "service_account"
    USER_OAUTH = "user_oauth"


def _split_values(raw: str) -> list[str]:
    return [item for item in re.split(r"[,\s]+", raw.strip()) if item]


def validate_scopes(
    scopes: str | Sequence[str],
    *,
    allow_write_scopes: bool = False,
    extra_allowed_scopes: frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    """
    Normalize and validate OAuth scopes against the allow-list.

    Raises:
        GoogleWorkspaceScopeError: If a scope is unknown, a write scope was
            not opted into, or the list is empty or oversized.
    """
    raw_scopes = _split_values(scopes) if isinstance(scopes, str) else list(scopes)

    normalized: list[str] = []

    for scope in raw_scopes:
        if not isinstance(scope, str):
            raise GoogleWorkspaceScopeError("Scopes must be strings.")

        cleaned = scope.strip()

        if cleaned and cleaned not in normalized:
            normalized.append(cleaned)

    if not normalized:
        raise GoogleWorkspaceScopeError("At least one scope is required.")

    if len(normalized) > MAX_SCOPES:
        raise GoogleWorkspaceScopeError(
            f"No more than {MAX_SCOPES} scopes may be requested."
        )

    for scope in normalized:
        if scope in READ_ONLY_SCOPES or scope in extra_allowed_scopes:
            continue

        if scope in WRITE_SCOPES:
            if not allow_write_scopes:
                raise GoogleWorkspaceScopeError(
                    f"Scope grants write access and requires "
                    f"allow_write_scopes: {scope}"
                )
            continue

        raise GoogleWorkspaceScopeError(f"Scope is not in the allow-list: {scope}")

    return tuple(normalized)


def normalize_subject(
    subject: str,
    allowed_domains: frozenset[str],
) -> str:
    """
    Validate an impersonation subject and enforce the domain allow-list.

    Raises:
        GoogleWorkspaceDelegationError: If the subject is malformed or its
            domain is not allowed.
    """
    if not isinstance(subject, str):
        raise GoogleWorkspaceDelegationError("Delegated subject must be a string.")

    cleaned = subject.strip().lower()

    if not _EMAIL_PATTERN.match(cleaned):
        raise GoogleWorkspaceDelegationError(
            "Delegated subject must be a valid email address."
        )

    if not allowed_domains:
        raise GoogleWorkspaceDelegationError(
            "Impersonation requires allowed_subject_domains to be configured."
        )

    if cleaned.rsplit("@", 1)[1] not in allowed_domains:
        raise GoogleWorkspaceDelegationError(
            "Delegated subject domain is not in the allowed domains."
        )

    return cleaned


def _validate_token_uri(token_uri: Any) -> None:
    if not isinstance(token_uri, str):
        raise GoogleWorkspaceConfigError("token_uri must be a string.")

    parsed = urlparse(token_uri)

    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_TOKEN_HOSTS:
        raise GoogleWorkspaceConfigError(
            "token_uri must be an HTTPS Google token endpoint."
        )


def _validate_info(
    mode: AuthMode,
    info: Mapping[str, Any] | None,
) -> None:
    label = "Service-account key" if mode is AuthMode.SERVICE_ACCOUNT else "Authorized-user"

    if not isinstance(info, Mapping) or not info:
        raise GoogleWorkspaceConfigError(f"{label} credentials are required.")

    required = (
        SERVICE_ACCOUNT_REQUIRED_KEYS
        if mode is AuthMode.SERVICE_ACCOUNT
        else AUTHORIZED_USER_REQUIRED_KEYS
    )

    missing = sorted(key for key in required if not info.get(key))

    if missing:
        raise GoogleWorkspaceConfigError(
            f"{label} credentials are missing fields: {', '.join(missing)}."
        )

    if mode is AuthMode.SERVICE_ACCOUNT and info.get("type") != "service_account":
        raise GoogleWorkspaceConfigError(
            "Service-account key must have type 'service_account'."
        )

    if info.get("token_uri"):
        _validate_token_uri(info["token_uri"])


# ---------------------------------------------------------------------------
# Token freshness and refresh
# ---------------------------------------------------------------------------


def _is_usable(credentials: Any) -> bool:
    """Return whether credentials are valid and not about to expire."""
    if not credentials.valid:
        return False

    expiry = getattr(credentials, "expiry", None)

    if isinstance(expiry, datetime):
        now = datetime.now(UTC)

        if expiry.tzinfo is None:
            now = now.replace(tzinfo=None)

        return expiry - now > timedelta(seconds=TOKEN_EXPIRY_MARGIN_SECONDS)

    return True


def _refresh_with_retry(
    credentials: Any,
    *,
    request_factory: Callable[[], Any],
    max_attempts: int,
    backoff_seconds: float,
    sleeper: Callable[[float], None],
    subject_domain: str | None,
) -> None:
    """
    Refresh credentials, retrying transient failures with capped backoff.

    Raises:
        GoogleWorkspaceTokenError: If the token cannot be refreshed. The
            message never includes Google's error text.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            credentials.refresh(request_factory())
            logger.debug(
                "google_workspace_token_refreshed",
                extra={"attempt": attempt, "subject_domain": subject_domain},
            )
            return

        except RefreshError as exc:
            retryable = bool(getattr(exc, "retryable", False))

            if not retryable or attempt == max_attempts:
                logger.warning(
                    "google_workspace_token_refresh_failed",
                    extra={
                        "error_type": type(exc).__name__,
                        "attempt": attempt,
                        "subject_domain": subject_domain,
                    },
                )
                raise GoogleWorkspaceTokenError(
                    "Google rejected the credentials; re-authorize or "
                    "check the delegation grant.",
                    retryable=retryable,
                ) from exc

        except TransportError as exc:
            if attempt == max_attempts:
                logger.warning(
                    "google_workspace_token_refresh_failed",
                    extra={
                        "error_type": type(exc).__name__,
                        "attempt": attempt,
                        "subject_domain": subject_domain,
                    },
                )
                raise GoogleWorkspaceTokenError(
                    "Could not reach Google's token endpoint.",
                    retryable=True,
                ) from exc

        except GoogleAuthError as exc:
            raise GoogleWorkspaceTokenError(
                "Google credentials could not be refreshed.",
            ) from exc

        sleeper(
            min(
                backoff_seconds * (2 ** (attempt - 1)),
                MAX_BACKOFF_SECONDS,
            )
        )


# ---------------------------------------------------------------------------
# Service-account authenticator (existing public API)
# ---------------------------------------------------------------------------


class GoogleWorkspaceAuth:
    """Authenticate Google Workspace API requests with a service account."""

    def __init__(
        self,
        *,
        service_account_file: str,
        delegated_subject: str = "",
        scopes: tuple[str, ...] = DEFAULT_GOOGLE_SCOPES,
        allow_write_scopes: bool = False,
        max_refresh_attempts: int = DEFAULT_MAX_REFRESH_ATTEMPTS,
        refresh_backoff_seconds: float = DEFAULT_REFRESH_BACKOFF_SECONDS,
    ) -> None:
        """Initialize Google Workspace authentication.

        The constructor performs no I/O; the key file is read and all
        inputs are validated on first use.

        Args:
            service_account_file: Path to the service-account JSON key.
            delegated_subject: Workspace user to impersonate. Empty means
                no impersonation.
            scopes: OAuth scopes requested for API access.
            allow_write_scopes: Permit scopes that grant write access.
            max_refresh_attempts: Attempts for a token refresh.
            refresh_backoff_seconds: Base delay between refresh attempts.
        """
        self._service_account_file = service_account_file
        self._delegated_subject = delegated_subject
        self._scopes = scopes
        self._allow_write_scopes = allow_write_scopes
        self._max_refresh_attempts = max(1, max_refresh_attempts)
        self._refresh_backoff_seconds = max(0.0, refresh_backoff_seconds)
        self._credentials: OrderedDict[tuple[str, ...], Any] = OrderedDict()
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return f"GoogleWorkspaceAuth(scopes={len(self._scopes)})"

    async def get_access_token(
        self,
        *,
        scopes: tuple[str, ...] | None = None,
    ) -> str:
        """Obtain a valid Google access token.

        Args:
            scopes: Optional scopes for this request.

        Returns:
            A short-lived OAuth access token.

        Raises:
            AuthenticationError: If credentials are unavailable or invalid.
        """
        requested_scopes = scopes or self._scopes

        credentials = await asyncio.to_thread(
            self._get_credentials,
            requested_scopes,
        )

        if not credentials.token:
            raise GoogleWorkspaceTokenError(
                "Google Workspace access token is unavailable."
            )

        return credentials.token

    def invalidate(self) -> None:
        """Drop cached credentials, e.g. after rotating the key file."""
        with self._lock:
            self._credentials.clear()

    def _get_credentials(
        self,
        scopes: tuple[str, ...],
    ) -> Any:
        """Load, impersonate, and refresh service-account credentials."""
        validated_scopes = validate_scopes(
            scopes,
            allow_write_scopes=self._allow_write_scopes,
        )
        cache_key = tuple(sorted(validated_scopes))

        with self._lock:
            credentials = self._credentials.get(cache_key)

            if credentials is None:
                credentials = self._load_credentials(validated_scopes)
                self._credentials[cache_key] = credentials

                while len(self._credentials) > MAX_CACHED_SCOPE_SETS:
                    self._credentials.popitem(last=False)
            else:
                self._credentials.move_to_end(cache_key)

            if not _is_usable(credentials):
                subject = self._normalized_subject()

                _refresh_with_retry(
                    credentials,
                    request_factory=Request,
                    max_attempts=self._max_refresh_attempts,
                    backoff_seconds=self._refresh_backoff_seconds,
                    sleeper=time.sleep,
                    subject_domain=subject.rsplit("@", 1)[1] if subject else None,
                )

            return credentials

    def _normalized_subject(self) -> str | None:
        subject = (self._delegated_subject or "").strip()

        if not subject:
            return None

        # The operator-configured subject defines its own allowed domain.
        domain = subject.lower().rsplit("@", 1)[-1]

        return normalize_subject(subject, frozenset({domain}))

    def _load_credentials(
        self,
        scopes: tuple[str, ...],
    ) -> Any:
        try:
            credentials = Credentials.from_service_account_file(
                self._service_account_file,
                scopes=scopes,
            )
        except (OSError, ValueError):
            # Parser errors can echo paths or key material.
            raise GoogleWorkspaceConfigError(
                "Google service-account key could not be loaded."
            ) from None

        token_uri = getattr(credentials, "_token_uri", None)

        if isinstance(token_uri, str):
            _validate_token_uri(token_uri)

        subject = self._normalized_subject()

        if subject:
            credentials = credentials.with_subject(subject)

        return credentials


# ---------------------------------------------------------------------------
# Configuration (environment-driven provider)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GoogleAuthConfig:
    """
    Validated Google Workspace authentication settings.

    Secret fields are excluded from ``repr`` and equality so they cannot
    leak through logging or test output.
    """

    mode: AuthMode
    scopes: tuple[str, ...] = DEFAULT_SCOPES
    service_account_info: Mapping[str, Any] | None = field(
        default=None, repr=False, compare=False
    )
    authorized_user_info: Mapping[str, Any] | None = field(
        default=None, repr=False, compare=False
    )
    delegated_subject: str | None = None
    allowed_subject_domains: frozenset[str] = frozenset()
    allow_write_scopes: bool = False
    extra_allowed_scopes: frozenset[str] = frozenset()
    max_refresh_attempts: int = DEFAULT_MAX_REFRESH_ATTEMPTS
    refresh_backoff_seconds: float = DEFAULT_REFRESH_BACKOFF_SECONDS
    max_cached_subjects: int = DEFAULT_MAX_CACHED_SUBJECTS

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "scopes",
            validate_scopes(
                self.scopes,
                allow_write_scopes=self.allow_write_scopes,
                extra_allowed_scopes=self.extra_allowed_scopes,
            ),
        )

        domains = frozenset(
            domain.strip().lower().lstrip("@")
            for domain in self.allowed_subject_domains
            if domain and domain.strip()
        )
        object.__setattr__(self, "allowed_subject_domains", domains)

        if self.max_refresh_attempts < 1:
            raise GoogleWorkspaceConfigError("max_refresh_attempts must be >= 1.")

        if self.refresh_backoff_seconds < 0:
            raise GoogleWorkspaceConfigError("refresh_backoff_seconds must be >= 0.")

        if self.max_cached_subjects < 1:
            raise GoogleWorkspaceConfigError("max_cached_subjects must be >= 1.")

        if self.mode is AuthMode.SERVICE_ACCOUNT:
            _validate_info(self.mode, self.service_account_info)
        else:
            _validate_info(self.mode, self.authorized_user_info)

        if self.delegated_subject is not None:
            if self.mode is not AuthMode.SERVICE_ACCOUNT:
                raise GoogleWorkspaceDelegationError(
                    "Impersonation is only supported for service accounts."
                )

            object.__setattr__(
                self,
                "delegated_subject",
                normalize_subject(self.delegated_subject, domains),
            )

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
    ) -> GoogleAuthConfig:
        """
        Build a configuration from environment variables.

        Raises:
            GoogleWorkspaceConfigError: If settings are missing, ambiguous,
                or unsafe.
        """
        env = os.environ if environ is None else environ

        service_account_info = _load_json_source(
            env,
            file_var="GOOGLE_SERVICE_ACCOUNT_FILE",
            json_var="GOOGLE_SERVICE_ACCOUNT_JSON",
            label="Service-account key",
        )
        authorized_user_info = _load_json_source(
            env,
            file_var="GOOGLE_AUTHORIZED_USER_FILE",
            json_var="GOOGLE_AUTHORIZED_USER_JSON",
            label="Authorized-user credentials",
        )

        mode = _resolve_mode(
            env.get("GOOGLE_WORKSPACE_AUTH_MODE"),
            has_service_account=service_account_info is not None,
            has_authorized_user=authorized_user_info is not None,
        )

        raw_scopes = env.get("GOOGLE_WORKSPACE_SCOPES", "").strip()
        subject = env.get("GOOGLE_WORKSPACE_DELEGATED_SUBJECT", "").strip() or None

        return cls(
            mode=mode,
            scopes=tuple(_split_values(raw_scopes)) if raw_scopes else DEFAULT_SCOPES,
            service_account_info=service_account_info,
            authorized_user_info=authorized_user_info,
            delegated_subject=subject,
            allowed_subject_domains=frozenset(
                _split_values(env.get("GOOGLE_WORKSPACE_ALLOWED_SUBJECT_DOMAINS", ""))
            ),
            allow_write_scopes=_parse_bool(
                env.get("GOOGLE_WORKSPACE_ALLOW_WRITE_SCOPES")
            ),
        )


def _parse_bool(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "y"}


def _resolve_mode(
    raw_mode: str | None,
    *,
    has_service_account: bool,
    has_authorized_user: bool,
) -> AuthMode:
    if raw_mode and raw_mode.strip():
        try:
            return AuthMode(raw_mode.strip().lower())
        except ValueError:
            raise GoogleWorkspaceConfigError(
                "GOOGLE_WORKSPACE_AUTH_MODE must be 'service_account' "
                "or 'user_oauth'."
            ) from None

    if has_service_account and has_authorized_user:
        raise GoogleWorkspaceConfigError(
            "Both credential sources are set; specify GOOGLE_WORKSPACE_AUTH_MODE."
        )

    if has_service_account:
        return AuthMode.SERVICE_ACCOUNT

    if has_authorized_user:
        return AuthMode.USER_OAUTH

    raise GoogleWorkspaceConfigError(
        "No Google Workspace credentials are configured."
    )


def _load_json_source(
    env: Mapping[str, str],
    *,
    file_var: str,
    json_var: str,
    label: str,
) -> dict[str, Any] | None:
    file_value = env.get(file_var, "").strip()
    json_value = env.get(json_var, "").strip()

    if file_value and json_value:
        raise GoogleWorkspaceConfigError(
            f"Set only one of {file_var} or {json_var}."
        )

    if not file_value and not json_value:
        return None

    if file_value:
        path = Path(file_value).expanduser()

        if not path.is_file():
            raise GoogleWorkspaceConfigError(f"{label} file was not found.")

        if path.stat().st_size > MAX_CREDENTIAL_FILE_BYTES:
            raise GoogleWorkspaceConfigError(f"{label} file is too large.")

        try:
            json_value = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            raise GoogleWorkspaceConfigError(
                f"{label} file could not be read."
            ) from None

    if len(json_value) > MAX_CREDENTIAL_FILE_BYTES:
        raise GoogleWorkspaceConfigError(f"{label} is too large.")

    try:
        parsed = json.loads(json_value)
    except json.JSONDecodeError:
        raise GoogleWorkspaceConfigError(f"{label} is not valid JSON.") from None

    if not isinstance(parsed, dict):
        raise GoogleWorkspaceConfigError(f"{label} must be a JSON object.")

    return parsed


# ---------------------------------------------------------------------------
# Credential provider (environment-driven)
# ---------------------------------------------------------------------------


@dataclass
class _CredentialEntry:
    credentials: Any
    lock: threading.Lock = field(default_factory=threading.Lock)


class GoogleCredentialProvider:
    """
    Thread-safe provider of valid, refreshed Google credentials.

    Credentials are cached per impersonated subject (bounded LRU) and
    refreshed on demand with bounded retry for transient failures.
    """

    def __init__(
        self,
        config: GoogleAuthConfig,
        *,
        base_credentials: Any | None = None,
        request_factory: Callable[[], Any] = Request,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self._config = config
        self._request_factory = request_factory
        self._sleeper = sleeper
        self._lock = threading.RLock()
        self._entries: OrderedDict[str | None, _CredentialEntry] = OrderedDict()
        self._base = (
            base_credentials
            if base_credentials is not None
            else _build_base_credentials(config)
        )

        logger.info(
            "google_workspace_auth_initialized",
            extra={
                "mode": config.mode.value,
                "scope_count": len(config.scopes),
                "delegation_enabled": config.delegated_subject is not None,
            },
        )

    def __repr__(self) -> str:
        return (
            f"GoogleCredentialProvider(mode={self._config.mode.value!r}, "
            f"scopes={len(self._config.scopes)})"
        )

    def get_credentials(self, subject: str | None = None) -> Any:
        """
        Return valid credentials, refreshing them if necessary.

        Args:
            subject: Optional Workspace user to impersonate (service-account
                mode only). Defaults to the configured delegated subject.

        Raises:
            GoogleWorkspaceDelegationError: If impersonation is not allowed.
            GoogleWorkspaceTokenError: If a token cannot be obtained.
        """
        key = self._resolve_subject(subject)
        entry = self._get_entry(key)

        with entry.lock:
            if not _is_usable(entry.credentials):
                _refresh_with_retry(
                    entry.credentials,
                    request_factory=self._request_factory,
                    max_attempts=self._config.max_refresh_attempts,
                    backoff_seconds=self._config.refresh_backoff_seconds,
                    sleeper=self._sleeper,
                    subject_domain=key.rsplit("@", 1)[1] if key else None,
                )

            return entry.credentials

    async def aget_credentials(self, subject: str | None = None) -> Any:
        """Async wrapper; token refresh is blocking so it runs in a thread."""
        return await asyncio.to_thread(self.get_credentials, subject)

    def get_access_token(self, subject: str | None = None) -> str:
        """
        Return a current access token. Callers must never log or persist it.
        """
        token = self.get_credentials(subject).token

        if not token:
            raise GoogleWorkspaceTokenError("No access token is available.")

        return str(token)

    def build_service(
        self,
        api_name: str,
        api_version: str,
        *,
        subject: str | None = None,
    ) -> Any:
        """
        Build a googleapiclient service for the given API.

        Service objects are not thread-safe; build one per thread or call.
        """
        from googleapiclient.discovery import build

        return build(
            api_name,
            api_version,
            credentials=self.get_credentials(subject),
            cache_discovery=False,
        )

    def invalidate(self, subject: str | None = None) -> None:
        """Drop cached credentials, forcing a fresh token on next use."""
        key = self._resolve_subject(subject)

        with self._lock:
            self._entries.pop(key, None)

    def clear(self) -> None:
        """Drop all cached credentials."""
        with self._lock:
            self._entries.clear()

    def describe(self) -> dict[str, Any]:
        """Return non-sensitive metadata for logging, audit, and tracing."""
        subject = self._config.delegated_subject

        with self._lock:
            cached = len(self._entries)

        return {
            "provider": "google_workspace",
            "mode": self._config.mode.value,
            "scopes": list(self._config.scopes),
            "delegation_enabled": subject is not None,
            "delegated_subject_domain": subject.rsplit("@", 1)[1] if subject else None,
            "cached_credentials": cached,
        }

    def _resolve_subject(self, subject: str | None) -> str | None:
        if subject is None:
            return self._config.delegated_subject

        if self._config.mode is not AuthMode.SERVICE_ACCOUNT:
            raise GoogleWorkspaceDelegationError(
                "Impersonation is only supported for service accounts."
            )

        return normalize_subject(subject, self._config.allowed_subject_domains)

    def _get_entry(self, key: str | None) -> _CredentialEntry:
        with self._lock:
            entry = self._entries.get(key)

            if entry is not None:
                self._entries.move_to_end(key)
                return entry

            credentials = self._base if key is None else self._base.with_subject(key)
            entry = _CredentialEntry(credentials=credentials)
            self._entries[key] = entry

            while len(self._entries) > self._config.max_cached_subjects:
                self._entries.popitem(last=False)

            return entry


def _build_base_credentials(config: GoogleAuthConfig) -> Any:
    scopes = list(config.scopes)

    try:
        if config.mode is AuthMode.SERVICE_ACCOUNT:
            return Credentials.from_service_account_info(
                dict(config.service_account_info or {}),
                scopes=scopes,
            )

        return UserCredentials.from_authorized_user_info(
            dict(config.authorized_user_info or {}),
            scopes=scopes,
        )

    except (ValueError, KeyError):
        # Parser errors can echo key material; report the category only.
        raise GoogleWorkspaceConfigError(
            "Google credentials could not be loaded; check the key contents."
        ) from None


# ---------------------------------------------------------------------------
# Process-wide default provider
# ---------------------------------------------------------------------------

_default_provider: GoogleCredentialProvider | None = None
_default_provider_lock = threading.Lock()


def get_credential_provider() -> GoogleCredentialProvider:
    """Return the process-wide provider, built from the environment."""
    global _default_provider

    with _default_provider_lock:
        if _default_provider is None:
            _default_provider = GoogleCredentialProvider(GoogleAuthConfig.from_env())

        return _default_provider


def reset_credential_provider() -> None:
    """Discard the process-wide provider (used by tests and key rotation)."""
    global _default_provider

    with _default_provider_lock:
        _default_provider = None


__all__ = [
    "ALLOWED_TOKEN_HOSTS",
    "CALENDAR_READONLY_SCOPE",
    "DEFAULT_GOOGLE_SCOPES",
    "DEFAULT_SCOPES",
    "DRIVE_READONLY_SCOPE",
    "READ_ONLY_SCOPES",
    "TOKEN_EXPIRY_MARGIN_SECONDS",
    "WRITE_SCOPES",
    "AuthMode",
    "GoogleAuthConfig",
    "GoogleCredentialProvider",
    "GoogleScopes",
    "GoogleWorkspaceAuth",
    "GoogleWorkspaceAuthError",
    "GoogleWorkspaceConfigError",
    "GoogleWorkspaceDelegationError",
    "GoogleWorkspaceScopeError",
    "GoogleWorkspaceTokenError",
    "get_credential_provider",
    "normalize_subject",
    "reset_credential_provider",
    "validate_scopes",
]