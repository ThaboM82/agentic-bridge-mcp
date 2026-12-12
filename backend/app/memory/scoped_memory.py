"""Tenant-scoped memory store.

``ScopedMemory`` is the service layer: validation, TTL policy, quotas, audit
logging. Storage sits behind ``MemoryRepository``. ``InMemoryMemoryRepository``
is thread-safe and suitable for tests and single-process use; for production
implement the protocol on Postgres. Suggested schema::

    CREATE TABLE memory_entries (
        entry_id   text PRIMARY KEY,
        tenant_id  text        NOT NULL,
        subject_id text        NOT NULL,
        content    text        NOT NULL,
        source     text        NOT NULL,
        created_at timestamptz NOT NULL,
        expires_at timestamptz
    );
    CREATE INDEX memory_entries_scope_idx
        ON memory_entries (tenant_id, subject_id, created_at DESC);
    CREATE INDEX memory_entries_expiry_idx
        ON memory_entries (expires_at) WHERE expires_at IS NOT NULL;
    -- Enable row-level security keyed on tenant_id as defence in depth, and
    -- enforce max_active_per_subject inside the INSERT transaction.

Design rules:
  * Every read and delete requires a tenant_id; there is no cross-tenant API.
  * Entries are immutable; ``content`` is excluded from ``repr`` so it cannot
    leak into logs or tracebacks.
  * Logs carry counts, entry ids and a short hash of subject ids, never content.
"""
from __future__ import annotations

import hashlib
import logging
import threading
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Protocol
from uuid import uuid4

logger = logging.getLogger("agentic_bridge.memory")

DEFAULT_TTL: timedelta = timedelta(days=90)
MAX_TTL: timedelta = timedelta(days=3650)
MAX_IDENTIFIER_CHARS = 128
MAX_CONTENT_CHARS = 8_000
DEFAULT_MAX_ENTRIES_PER_SUBJECT = 1_000
DEFAULT_RECALL_LIMIT = 100
MAX_RECALL_LIMIT = 1_000

Clock = Callable[[], datetime]


class ScopedMemoryError(Exception):
    """Base class for memory-store errors."""


class MemoryValidationError(ScopedMemoryError, ValueError):
    """Raised when an argument is malformed. Messages never echo input values."""


class MemoryQuotaError(ScopedMemoryError):
    """Raised when a subject already holds the maximum number of active entries."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _fingerprint(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()[:12]


def _validate_identifier(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise MemoryValidationError(f"{name} must be a string.")
    if not value or value != value.strip():
        raise MemoryValidationError(
            f"{name} must be non-empty without leading or trailing whitespace."
        )
    if len(value) > MAX_IDENTIFIER_CHARS:
        raise MemoryValidationError(
            f"{name} must be at most {MAX_IDENTIFIER_CHARS} characters."
        )
    if any(unicodedata.category(ch).startswith("C") for ch in value):
        raise MemoryValidationError(f"{name} contains control or format characters.")
    return value


def _validate_content(value: object, max_chars: int) -> str:
    if not isinstance(value, str):
        raise MemoryValidationError("content must be a string.")
    if not value.strip():
        raise MemoryValidationError("content must not be blank.")
    if len(value) > max_chars:
        raise MemoryValidationError(f"content must be at most {max_chars} characters.")
    for ch in value:
        if ch in "\n\r\t":
            continue
        if unicodedata.category(ch) in {"Cc", "Cs"}:
            raise MemoryValidationError("content contains unsupported characters.")
    return value


def _validate_ttl(value: object) -> timedelta | None:
    if value is None:
        return None
    if not isinstance(value, timedelta):
        raise MemoryValidationError("ttl must be a timedelta or None.")
    if value <= timedelta(0):
        raise MemoryValidationError("ttl must be positive; use None for no expiry.")
    if value > MAX_TTL:
        raise MemoryValidationError("ttl exceeds the maximum allowed.")
    return value


def _validate_limit(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MemoryValidationError("limit must be an integer.")
    if not 1 <= value <= MAX_RECALL_LIMIT:
        raise MemoryValidationError(f"limit must be between 1 and {MAX_RECALL_LIMIT}.")
    return value


@dataclass(frozen=True, slots=True)
class MemoryEntry:
    tenant_id: str
    subject_id: str
    content: str = field(repr=False)
    source: str
    created_at: datetime = field(default_factory=utc_now)
    expires_at: datetime | None = None
    entry_id: str = field(default_factory=lambda: uuid4().hex)

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None:
            raise MemoryValidationError("created_at must be timezone-aware.")
        if self.expires_at is not None:
            if self.expires_at.tzinfo is None:
                raise MemoryValidationError("expires_at must be timezone-aware.")
            if self.expires_at <= self.created_at:
                raise MemoryValidationError("expires_at must be after created_at.")

    def is_expired(self, now: datetime) -> bool:
        return self.expires_at is not None and self.expires_at <= now


class MemoryRepository(Protocol):
    """Storage contract. Every method is scoped by tenant_id except the
    maintenance sweep ``purge_expired``, which is for scheduled jobs only."""

    def add(
        self, entry: MemoryEntry, *, now: datetime, max_active_per_subject: int
    ) -> None:
        """Persist atomically, raising MemoryQuotaError at the per-subject limit."""

    def list_active(
        self, tenant_id: str, subject_id: str | None, *, now: datetime, limit: int
    ) -> list[MemoryEntry]:
        """Return unexpired entries, newest first."""

    def delete_entry(self, tenant_id: str, entry_id: str) -> bool: ...

    def delete_subject(self, tenant_id: str, subject_id: str) -> int:
        """Delete all entries for a subject, expired ones included."""

    def delete_tenant(self, tenant_id: str) -> int: ...

    def purge_expired(self, *, now: datetime) -> int: ...


class InMemoryMemoryRepository:
    """Thread-safe repository indexed by tenant, then subject, then entry id."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._data: dict[str, dict[str, dict[str, MemoryEntry]]] = {}

    def add(
        self, entry: MemoryEntry, *, now: datetime, max_active_per_subject: int
    ) -> None:
        with self._lock:
            bucket = self._data.setdefault(entry.tenant_id, {}).setdefault(
                entry.subject_id, {}
            )
            for key in [k for k, e in bucket.items() if e.is_expired(now)]:
                del bucket[key]
            if len(bucket) >= max_active_per_subject:
                raise MemoryQuotaError(
                    "Subject has reached the maximum number of active entries."
                )
            bucket[entry.entry_id] = entry

    def list_active(
        self, tenant_id: str, subject_id: str | None, *, now: datetime, limit: int
    ) -> list[MemoryEntry]:
        with self._lock:
            tenant = self._data.get(tenant_id)
            if not tenant:
                return []
            buckets = (
                list(tenant.values())
                if subject_id is None
                else [tenant.get(subject_id, {})]
            )
            items = [
                e for bucket in buckets for e in bucket.values() if not e.is_expired(now)
            ]
        items.sort(key=lambda e: (e.created_at, e.entry_id), reverse=True)
        return items[:limit]

    def delete_entry(self, tenant_id: str, entry_id: str) -> bool:
        with self._lock:
            tenant = self._data.get(tenant_id)
            if not tenant:
                return False
            for subject_id, bucket in list(tenant.items()):
                if entry_id in bucket:
                    del bucket[entry_id]
                    if not bucket:
                        del tenant[subject_id]
                    if not tenant:
                        del self._data[tenant_id]
                    return True
            return False

    def delete_subject(self, tenant_id: str, subject_id: str) -> int:
        with self._lock:
            tenant = self._data.get(tenant_id)
            if not tenant:
                return 0
            removed = len(tenant.pop(subject_id, {}))
            if not tenant:
                del self._data[tenant_id]
            return removed

    def delete_tenant(self, tenant_id: str) -> int:
        with self._lock:
            tenant = self._data.pop(tenant_id, {})
            return sum(len(bucket) for bucket in tenant.values())

    def purge_expired(self, *, now: datetime) -> int:
        removed = 0
        with self._lock:
            for tenant_id in list(self._data):
                tenant = self._data[tenant_id]
                for subject_id in list(tenant):
                    bucket = tenant[subject_id]
                    for key in [k for k, e in bucket.items() if e.is_expired(now)]:
                        del bucket[key]
                        removed += 1
                    if not bucket:
                        del tenant[subject_id]
                if not tenant:
                    del self._data[tenant_id]
        return removed


class _UseDefault:
    __slots__ = ()

    def __repr__(self) -> str:
        return "USE_DEFAULT"


USE_DEFAULT = _UseDefault()


class ScopedMemory:
    def __init__(
        self,
        default_ttl: timedelta | None = DEFAULT_TTL,
        *,
        repository: MemoryRepository | None = None,
        max_content_chars: int = MAX_CONTENT_CHARS,
        max_entries_per_subject: int = DEFAULT_MAX_ENTRIES_PER_SUBJECT,
        clock: Clock = utc_now,
    ) -> None:
        if max_content_chars < 1 or max_entries_per_subject < 1:
            raise MemoryValidationError("Limits must be positive integers.")
        self._ttl = _validate_ttl(default_ttl)
        self._repo: MemoryRepository = repository or InMemoryMemoryRepository()
        self._max_content_chars = max_content_chars
        self._max_per_subject = max_entries_per_subject
        self._clock = clock

    def _now(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None:
            raise ScopedMemoryError("Clock must return timezone-aware datetimes.")
        return now

    def add(
        self,
        tenant_id: str,
        subject_id: str,
        content: str,
        source: str,
        *,
        ttl: timedelta | None | _UseDefault = USE_DEFAULT,
    ) -> MemoryEntry:
        _validate_identifier("tenant_id", tenant_id)
        _validate_identifier("subject_id", subject_id)
        _validate_identifier("source", source)
        _validate_content(content, self._max_content_chars)
        effective = self._ttl if isinstance(ttl, _UseDefault) else _validate_ttl(ttl)

        now = self._now()
        entry = MemoryEntry(
            tenant_id,
            subject_id,
            content,
            source,
            created_at=now,
            expires_at=now + effective if effective is not None else None,
        )
        self._repo.add(entry, now=now, max_active_per_subject=self._max_per_subject)
        logger.debug(
            "memory_added tenant=%s subject=%s entry=%s",
            tenant_id,
            _fingerprint(subject_id),
            entry.entry_id,
        )
        return entry

    def recall(
        self,
        tenant_id: str,
        subject_id: str | None = None,
        *,
        limit: int = DEFAULT_RECALL_LIMIT,
    ) -> list[MemoryEntry]:
        _validate_identifier("tenant_id", tenant_id)
        if subject_id is not None:
            _validate_identifier("subject_id", subject_id)
        return self._repo.list_active(
            tenant_id, subject_id, now=self._now(), limit=_validate_limit(limit)
        )

    def delete_entry(self, tenant_id: str, entry_id: str) -> bool:
        _validate_identifier("tenant_id", tenant_id)
        _validate_identifier("entry_id", entry_id)
        deleted = self._repo.delete_entry(tenant_id, entry_id)
        logger.info(
            "memory_entry_deleted tenant=%s entry=%s deleted=%s",
            tenant_id,
            entry_id,
            deleted,
        )
        return deleted

    def delete_subject(self, tenant_id: str, subject_id: str) -> int:
        _validate_identifier("tenant_id", tenant_id)
        _validate_identifier("subject_id", subject_id)
        removed = self._repo.delete_subject(tenant_id, subject_id)
        logger.info(
            "memory_subject_erased tenant=%s subject=%s removed=%d",
            tenant_id,
            _fingerprint(subject_id),
            removed,
        )
        return removed

    def delete_tenant(self, tenant_id: str) -> int:
        _validate_identifier("tenant_id", tenant_id)
        removed = self._repo.delete_tenant(tenant_id)
        logger.info("memory_tenant_erased tenant=%s removed=%d", tenant_id, removed)
        return removed

    def purge_expired(self) -> int:
        removed = self._repo.purge_expired(now=self._now())
        logger.info("memory_expired_purged removed=%d", removed)
        return removed
