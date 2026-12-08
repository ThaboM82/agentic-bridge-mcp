"""Cache compatibility utilities.

This module provides a safe health-check hook for the application cache. It
can be replaced by a Redis-backed implementation without changing route or
service call sites.
"""

from __future__ import annotations

import time
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class CacheProtocol(Protocol):
    """Minimal asynchronous cache contract."""

    async def get(self, key: str) -> Any:
        """Return a cached value."""

    async def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        """Store a cached value."""

    async def delete(self, key: str) -> None:
        """Remove a cached value."""


class InMemoryCache:
    """Process-local cache intended for development and compatibility use."""

    def __init__(self) -> None:
        self._values: dict[str, tuple[Any, float | None]] = {}

    async def get(self, key: str) -> Any:
        entry = self._values.get(key)

        if entry is None:
            return None

        value, expires_at = entry

        if expires_at is not None and expires_at <= time.monotonic():
            self._values.pop(key, None)
            return None

        return value

    async def set(
        self,
        key: str,
        value: Any,
        ttl_seconds: int | None = None,
    ) -> None:
        expires_at = (
            time.monotonic() + ttl_seconds
            if ttl_seconds is not None and ttl_seconds > 0
            else None
        )
        self._values[key] = (value, expires_at)

    async def delete(self, key: str) -> None:
        self._values.pop(key, None)

    async def clear(self) -> None:
        self._values.clear()


cache = InMemoryCache()


async def cache_health() -> bool:
    """Return whether the configured cache is reachable.

    The in-memory compatibility cache is always considered healthy because it
    is process-local and does not require an external service.
    """

    try:
        await cache.set("health:probe", "ok", ttl_seconds=5)
        return await cache.get("health:probe") == "ok"
    except Exception:
        return False


__all__ = ["CacheProtocol", "InMemoryCache", "cache", "cache_health"]
