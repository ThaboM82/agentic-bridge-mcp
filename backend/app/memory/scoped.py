"""Tenant-scoped memory store. Swap the list for a repository backed by Postgres."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class MemoryEntry:
    tenant_id: str
    subject_id: str
    content: str
    source: str
    created_at: datetime = field(default_factory=_now)
    expires_at: datetime | None = None


class ScopedMemory:
    def __init__(self, default_ttl: timedelta | None = timedelta(days=90)) -> None:
        self._items: list[MemoryEntry] = []
        self._ttl = default_ttl

    def add(self, tenant_id: str, subject_id: str, content: str, source: str) -> MemoryEntry:
        expires = _now() + self._ttl if self._ttl else None
        entry = MemoryEntry(tenant_id, subject_id, content, source, expires_at=expires)
        self._items.append(entry)
        return entry

    def recall(self, tenant_id: str, subject_id: str | None = None) -> list[MemoryEntry]:
        now = _now()
        return [
            e for e in self._items
            if e.tenant_id == tenant_id
            and (subject_id is None or e.subject_id == subject_id)
            and (e.expires_at is None or e.expires_at > now)
        ]

    def purge_expired(self) -> int:
        now = _now()
        before = len(self._items)
        self._items = [e for e in self._items if e.expires_at is None or e.expires_at > now]
        return before - len(self._items)

    def delete_subject(self, tenant_id: str, subject_id: str) -> int:
        before = len(self._items)
        self._items = [
            e for e in self._items
            if not (e.tenant_id == tenant_id and e.subject_id == subject_id)
        ]
        return before - len(self._items)