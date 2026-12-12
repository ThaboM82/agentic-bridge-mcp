from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

import pytest

from app.memory.scoped_memory import (
    DEFAULT_TTL,
    MAX_CONTENT_CHARS,
    MAX_IDENTIFIER_CHARS,
    MAX_RECALL_LIMIT,
    USE_DEFAULT,
    InMemoryMemoryRepository,
    MemoryEntry,
    MemoryQuotaError,
    MemoryValidationError,
    ScopedMemory,
    ScopedMemoryError,
    _fingerprint,
)

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


class FakeClock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kw) -> None:
        self.now += timedelta(**kw)


class RecordingRepo:
    """Minimal MemoryRepository used to verify the service's contract."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def add(self, entry, *, now, max_active_per_subject):
        self.calls.append(("add", entry, now, max_active_per_subject))

    def list_active(self, tenant_id, subject_id, *, now, limit):
        self.calls.append(("list", tenant_id, subject_id, now, limit))
        return []

    def delete_entry(self, tenant_id, entry_id):
        self.calls.append(("delete_entry", tenant_id, entry_id))
        return True

    def delete_subject(self, tenant_id, subject_id):
        self.calls.append(("delete_subject", tenant_id, subject_id))
        return 7

    def delete_tenant(self, tenant_id):
        self.calls.append(("delete_tenant", tenant_id))
        return 9

    def purge_expired(self, *, now):
        self.calls.append(("purge", now))
        return 3


def make_entry(tenant="t", subject="u", content="c", ttl=None, created=T0):
    return MemoryEntry(
        tenant,
        subject,
        content,
        "chat",
        created_at=created,
        expires_at=created + ttl if ttl else None,
    )


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def mem(clock) -> ScopedMemory:
    return ScopedMemory(clock=clock)


@pytest.fixture
def repo() -> InMemoryMemoryRepository:
    return InMemoryMemoryRepository()


# ---------------------------------------------------------------------------
# Construction and defaults
# ---------------------------------------------------------------------------


def test_default_constructor_and_positional_ttl_still_work():
    assert ScopedMemory().add("t", "s", "hello", "chat").expires_at is not None
    assert ScopedMemory(None).add("t", "s", "hello", "chat").expires_at is None


def test_default_ttl_is_applied_exactly(mem, clock):
    entry = mem.add("t", "u", "x", "chat")
    assert entry.created_at == clock.now
    assert entry.expires_at == clock.now + DEFAULT_TTL


@pytest.mark.parametrize("bad", [5, "1d", 3600.0, True, timedelta(0), timedelta(days=-1)])
def test_invalid_default_ttl_is_rejected(bad):
    with pytest.raises(MemoryValidationError):
        ScopedMemory(default_ttl=bad)


@pytest.mark.parametrize("kwargs", [{"max_content_chars": 0}, {"max_entries_per_subject": 0}])
def test_invalid_limits_are_rejected_at_construction(kwargs):
    with pytest.raises(MemoryValidationError):
        ScopedMemory(**kwargs)


def test_use_default_sentinel_has_readable_repr():
    assert repr(USE_DEFAULT) == "USE_DEFAULT"


# ---------------------------------------------------------------------------
# Tenant isolation
# ---------------------------------------------------------------------------


def test_tenants_are_isolated(mem):
    mem.add("a", "u1", "secret-a", "chat")
    mem.add("b", "u1", "secret-b", "chat")
    assert [e.content for e in mem.recall("a")] == ["secret-a"]
    assert [e.content for e in mem.recall("b", "u1")] == ["secret-b"]
    assert mem.recall("c") == []


def test_same_subject_in_two_tenants_is_independent(mem):
    mem.add("a", "u1", "x", "chat")
    mem.add("b", "u1", "y", "chat")
    assert mem.delete_subject("a", "u1") == 1
    assert [e.content for e in mem.recall("b", "u1")] == ["y"]


def test_delete_entry_requires_the_owning_tenant(mem):
    entry = mem.add("a", "u", "x", "chat")
    assert mem.delete_entry("b", entry.entry_id) is False
    assert len(mem.recall("a")) == 1
    assert mem.delete_entry("a", entry.entry_id) is True


def test_lookalike_unicode_tenants_are_distinct(mem):
    mem.add("a", "u", "latin", "chat")
    assert mem.recall("\u0430") == []
    assert mem.recall("a") != []


@pytest.mark.parametrize(
    "tenant", ["' OR 1=1 --", "../other", "a/b", "%", "t;DROP TABLE x", "*"]
)
def test_hostile_looking_ids_are_opaque_and_isolated(mem, tenant):
    mem.add(tenant, "u", "x", "chat")
    assert len(mem.recall(tenant)) == 1
    assert mem.recall("t") == []
    assert mem.recall("a") == []


def test_recall_returns_a_copy_not_internal_state(mem):
    mem.add("t", "u", "x", "chat")
    listing = mem.recall("t")
    listing.clear()
    assert len(mem.recall("t")) == 1


# ---------------------------------------------------------------------------
# Recall behaviour
# ---------------------------------------------------------------------------


def test_recall_filters_by_subject_and_orders_newest_first(mem, clock):
    mem.add("t", "u1", "first", "chat")
    clock.advance(seconds=1)
    mem.add("t", "u2", "other", "chat")
    clock.advance(seconds=1)
    mem.add("t", "u1", "second", "chat")
    assert [e.content for e in mem.recall("t", "u1")] == ["second", "first"]
    assert [e.content for e in mem.recall("t")] == ["second", "other", "first"]
    assert [e.content for e in mem.recall("t", limit=1)] == ["second"]


def test_recall_unknown_subject_is_empty(mem):
    mem.add("t", "u", "x", "chat")
    assert mem.recall("t", "nobody") == []


def test_recall_order_is_deterministic_for_equal_timestamps(mem):
    for i in range(5):
        mem.add("t", "u", f"c{i}", "chat")
    first = [e.entry_id for e in mem.recall("t")]
    assert first == [e.entry_id for e in mem.recall("t")]
    assert first == sorted(first, reverse=True)


def test_recall_limit_boundaries(mem):
    mem.add("t", "u", "x", "chat")
    assert len(mem.recall("t", limit=1)) == 1
    assert len(mem.recall("t", limit=MAX_RECALL_LIMIT)) == 1


@pytest.mark.parametrize("limit", [0, -1, MAX_RECALL_LIMIT + 1, True, "5", None, 1.5])
def test_bad_limits_are_rejected(mem, limit):
    with pytest.raises(MemoryValidationError):
        mem.recall("t", limit=limit)


@pytest.mark.parametrize("subject", ["", " u", "u\n", None.__class__, 5])
def test_recall_rejects_bad_subject_ids(mem, subject):
    with pytest.raises(MemoryValidationError):
        mem.recall("t", subject)


def test_recall_with_no_subject_is_allowed(mem):
    mem.add("t", "u", "x", "chat")
    assert len(mem.recall("t", None)) == 1


# ---------------------------------------------------------------------------
# Expiry
# ---------------------------------------------------------------------------


def test_entries_expire_exactly_at_expires_at(mem, clock):
    mem.add("t", "u", "x", "chat", ttl=timedelta(hours=1))
    clock.advance(minutes=59)
    assert len(mem.recall("t")) == 1
    clock.advance(minutes=1)
    assert mem.recall("t") == []


def test_per_call_ttl_overrides_default_in_both_directions(mem, clock):
    short = mem.add("t", "u", "short", "chat", ttl=timedelta(minutes=1))
    long = mem.add("t", "u", "long", "chat", ttl=timedelta(days=400))
    assert short.expires_at == clock.now + timedelta(minutes=1)
    assert long.expires_at == clock.now + timedelta(days=400)


def test_ttl_none_never_expires_and_zero_ttl_is_rejected(mem, clock):
    mem.add("t", "u", "x", "chat", ttl=None)
    clock.advance(days=5000)
    assert len(mem.recall("t")) == 1
    with pytest.raises(MemoryValidationError):
        ScopedMemory(default_ttl=timedelta(0))
    with pytest.raises(MemoryValidationError):
        mem.add("t", "u", "x", "chat", ttl=timedelta(seconds=-1))
    with pytest.raises(MemoryValidationError):
        mem.add("t", "u", "x", "chat", ttl=timedelta(days=100000))


@pytest.mark.parametrize("ttl", [3600, "1h", 1.5, True])
def test_non_timedelta_per_call_ttl_is_rejected(mem, ttl):
    with pytest.raises(MemoryValidationError):
        mem.add("t", "u", "x", "chat", ttl=ttl)


def test_recall_hides_expired_without_deleting_them(mem, clock):
    mem.add("t", "u", "x", "chat", ttl=timedelta(hours=1))
    clock.advance(hours=2)
    assert mem.recall("t") == []
    assert mem.purge_expired() == 1


def test_purge_expired_counts_and_keeps_live_entries(mem, clock):
    mem.add("t", "u", "old", "chat", ttl=timedelta(hours=1))
    mem.add("t", "u", "live", "chat", ttl=None)
    clock.advance(hours=2)
    assert mem.purge_expired() == 1
    assert [e.content for e in mem.recall("t")] == ["live"]
    assert mem.purge_expired() == 0


def test_purge_expired_sweeps_every_tenant(mem, clock):
    for tenant in ("a", "b", "c"):
        mem.add(tenant, "u", "x", "chat", ttl=timedelta(minutes=1))
    clock.advance(minutes=2)
    assert mem.purge_expired() == 3


# ---------------------------------------------------------------------------
# Deletion and erasure
# ---------------------------------------------------------------------------


def test_delete_subject_is_tenant_scoped_and_removes_expired_too(mem, clock):
    mem.add("a", "u1", "x", "chat", ttl=timedelta(hours=1))
    mem.add("a", "u1", "y", "chat")
    mem.add("b", "u1", "z", "chat")
    clock.advance(hours=2)
    assert mem.delete_subject("a", "u1") == 2
    assert mem.delete_subject("a", "u1") == 0
    assert len(mem.recall("b", "u1")) == 1


def test_delete_entry_and_delete_tenant(mem):
    keep = mem.add("a", "u1", "keep", "chat")
    drop = mem.add("a", "u2", "drop", "chat")
    other = mem.add("b", "u1", "other", "chat")
    assert mem.delete_entry("b", drop.entry_id) is False
    assert mem.delete_entry("a", drop.entry_id) is True
    assert [e.entry_id for e in mem.recall("a")] == [keep.entry_id]
    assert mem.delete_tenant("a") == 1
    assert [e.entry_id for e in mem.recall("b")] == [other.entry_id]


def test_delete_tenant_counts_expired_entries_and_is_idempotent(mem, clock):
    mem.add("a", "u1", "x", "chat", ttl=timedelta(minutes=1))
    mem.add("a", "u2", "y", "chat")
    clock.advance(minutes=5)
    assert mem.delete_tenant("a") == 2
    assert mem.delete_tenant("a") == 0


def test_delete_unknown_entry_returns_false(mem):
    assert mem.delete_entry("t", "does-not-exist") is False


@pytest.mark.parametrize("entry_id", ["", " ", None, 5, "x" * 129])
def test_delete_entry_validates_entry_id(mem, entry_id):
    with pytest.raises(MemoryValidationError):
        mem.delete_entry("t", entry_id)


# ---------------------------------------------------------------------------
# Quota
# ---------------------------------------------------------------------------


def test_quota_counts_only_active_entries(clock):
    mem = ScopedMemory(max_entries_per_subject=2, clock=clock)
    mem.add("t", "u", "1", "chat", ttl=timedelta(hours=1))
    mem.add("t", "u", "2", "chat")
    with pytest.raises(MemoryQuotaError):
        mem.add("t", "u", "3", "chat")
    mem.add("t", "other", "ok", "chat")
    clock.advance(hours=2)
    mem.add("t", "u", "3", "chat")
    assert len(mem.recall("t", "u")) == 2


def test_quota_is_per_subject_and_per_tenant():
    mem = ScopedMemory(max_entries_per_subject=1)
    mem.add("a", "u", "x", "chat")
    mem.add("a", "v", "x", "chat")
    mem.add("b", "u", "x", "chat")
    with pytest.raises(MemoryQuotaError):
        mem.add("a", "u", "y", "chat")


def test_deleting_an_entry_frees_quota():
    mem = ScopedMemory(max_entries_per_subject=1)
    entry = mem.add("t", "u", "x", "chat")
    with pytest.raises(MemoryQuotaError):
        mem.add("t", "u", "y", "chat")
    mem.delete_entry("t", entry.entry_id)
    mem.add("t", "u", "y", "chat")


def test_failed_quota_add_leaves_store_unchanged():
    mem = ScopedMemory(max_entries_per_subject=1)
    mem.add("t", "u", "keep", "chat")
    with pytest.raises(MemoryQuotaError):
        mem.add("t", "u", "rejected", "chat")
    assert [e.content for e in mem.recall("t")] == ["keep"]


def test_quota_error_is_not_a_validation_error():
    assert issubclass(MemoryQuotaError, ScopedMemoryError)
    assert not issubclass(MemoryQuotaError, ValueError)
    assert issubclass(MemoryValidationError, ValueError)


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------


def test_quota_is_atomic_under_concurrency():
    mem = ScopedMemory(max_entries_per_subject=50)
    results: list[bool] = []

    def worker(i: int) -> None:
        try:
            mem.add("t", "u", f"c{i}", "chat")
            results.append(True)
        except MemoryQuotaError:
            results.append(False)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(worker, range(200)))
    assert sum(results) == 50
    assert len(mem.recall("t", "u", limit=MAX_RECALL_LIMIT)) == 50


def test_concurrent_mixed_operations_never_raise_or_cross_tenants():
    mem = ScopedMemory(max_entries_per_subject=1000)
    errors: list[BaseException] = []
    barrier = threading.Barrier(16)

    def worker(i: int) -> None:
        tenant, subject = f"t{i % 4}", f"u{i % 7}"
        try:
            barrier.wait(timeout=5) if i < 16 else None
            mem.add(tenant, subject, f"c{i}", "chat")
            mem.recall(tenant)
            if i % 5 == 0:
                mem.delete_subject(tenant, subject)
            if i % 11 == 0:
                mem.purge_expired()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(worker, range(400)))
    assert errors == []
    for k in range(4):
        for entry in mem.recall(f"t{k}", limit=MAX_RECALL_LIMIT):
            assert entry.tenant_id == f"t{k}"


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

BAD_IDS = ["", " ", " a", "a ", "a\x00b", "a\nb", "a\u200bb", "x" * 129, None, 5, b"t"]


@pytest.mark.parametrize("tenant", BAD_IDS)
def test_bad_tenant_ids_are_rejected_everywhere(mem, tenant):
    with pytest.raises(MemoryValidationError):
        mem.add(tenant, "u", "x", "chat")
    with pytest.raises(MemoryValidationError):
        mem.recall(tenant)
    with pytest.raises(MemoryValidationError):
        mem.delete_subject(tenant, "u")
    with pytest.raises(MemoryValidationError):
        mem.delete_tenant(tenant)
    with pytest.raises(MemoryValidationError):
        mem.delete_entry(tenant, "e")


@pytest.mark.parametrize("subject", BAD_IDS)
def test_bad_subject_ids_are_rejected(mem, subject):
    with pytest.raises(MemoryValidationError):
        mem.add("t", subject, "x", "chat")
    with pytest.raises(MemoryValidationError):
        mem.delete_subject("t", subject)


@pytest.mark.parametrize("source", BAD_IDS)
def test_bad_sources_are_rejected(mem, source):
    with pytest.raises(MemoryValidationError):
        mem.add("t", "u", "x", source)


def test_identifier_length_boundary(mem):
    assert mem.add("x" * MAX_IDENTIFIER_CHARS, "u", "x", "chat")
    with pytest.raises(MemoryValidationError):
        mem.add("x" * (MAX_IDENTIFIER_CHARS + 1), "u", "x", "chat")


@pytest.mark.parametrize(
    "content", ["", "   ", "\n\t", "a\x00b", "a\x7fb", "a\ud800b", "a" * 9000, None, b"x", 5]
)
def test_bad_content_is_rejected(mem, content):
    with pytest.raises(MemoryValidationError):
        mem.add("t", "u", content, "chat")


def test_content_length_boundary_and_custom_limit():
    default = ScopedMemory()
    assert default.add("t", "u", "x" * MAX_CONTENT_CHARS, "chat")
    with pytest.raises(MemoryValidationError):
        default.add("t", "u", "x" * (MAX_CONTENT_CHARS + 1), "chat")
    small = ScopedMemory(max_content_chars=5)
    assert small.add("t", "u", "12345", "chat")
    with pytest.raises(MemoryValidationError):
        small.add("t", "u", "123456", "chat")


def test_newlines_tabs_and_unicode_content_are_allowed(mem):
    assert mem.add("t", "u", "line1\nline2\t\U0001F600 caf\u00e9 \u4e2d\u6587", "chat")


def test_validation_errors_never_echo_input(mem):
    with pytest.raises(MemoryValidationError) as err:
        mem.add("t", "u", "a\x00 PRIVATE", "chat")
    assert "PRIVATE" not in str(err.value)
    assert isinstance(err.value, ValueError)
    with pytest.raises(MemoryValidationError) as err2:
        mem.add("SECRET-TENANT\x00", "u", "x", "chat")
    assert "SECRET-TENANT" not in str(err2.value)


@pytest.mark.parametrize(
    "call",
    [
        lambda m: m.add("", "u", "x", "chat"),
        lambda m: m.add("t", "u", "", "chat"),
        lambda m: m.add("t", "u", "x", "chat", ttl=timedelta(0)),
        lambda m: m.recall("t", limit=0),
        lambda m: m.delete_subject("", "u"),
        lambda m: m.delete_tenant(""),
        lambda m: m.delete_entry("t", ""),
    ],
)
def test_invalid_input_never_reaches_the_repository(call, clock):
    repo = RecordingRepo()
    mem = ScopedMemory(repository=repo, clock=clock)
    with pytest.raises(MemoryValidationError):
        call(mem)
    assert repo.calls == []


# ---------------------------------------------------------------------------
# MemoryEntry
# ---------------------------------------------------------------------------


def test_entries_are_immutable_and_repr_hides_content(mem):
    entry = mem.add("t", "u", "TOP-SECRET", "chat")
    with pytest.raises(FrozenInstanceError):
        entry.content = "changed"
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        entry.extra = 1
    assert "TOP-SECRET" not in repr(entry)
    assert "TOP-SECRET" not in str(entry)


def test_entry_ids_are_unique_and_non_empty(mem):
    ids = {mem.add("t", "u", f"c{i}", "chat").entry_id for i in range(50)}
    assert len(ids) == 50
    assert all(ids)


def test_entry_rejects_naive_datetimes():
    with pytest.raises(MemoryValidationError):
        MemoryEntry("t", "u", "c", "chat", created_at=datetime(2026, 1, 1))
    with pytest.raises(MemoryValidationError):
        MemoryEntry("t", "u", "c", "chat", created_at=T0, expires_at=datetime(2027, 1, 1))


def test_entry_rejects_expiry_not_after_creation():
    with pytest.raises(MemoryValidationError):
        MemoryEntry("t", "u", "c", "chat", created_at=T0, expires_at=T0)
    with pytest.raises(MemoryValidationError):
        MemoryEntry("t", "u", "c", "chat", created_at=T0, expires_at=T0 - timedelta(1))


def test_entry_is_expired_boundary():
    entry = make_entry(ttl=timedelta(hours=1))
    assert not entry.is_expired(T0 + timedelta(minutes=59, seconds=59))
    assert entry.is_expired(T0 + timedelta(hours=1))
    assert not make_entry(ttl=None).is_expired(T0 + timedelta(days=99999))


# ---------------------------------------------------------------------------
# Repository contract (InMemoryMemoryRepository)
# ---------------------------------------------------------------------------


def test_repo_lists_unknown_tenant_and_subject_as_empty(repo):
    assert repo.list_active("nope", None, now=T0, limit=10) == []
    repo.add(make_entry(), now=T0, max_active_per_subject=5)
    assert repo.list_active("t", "nope", now=T0, limit=10) == []


def test_repo_orders_by_created_at_then_entry_id_descending(repo):
    older = make_entry(created=T0)
    newer = make_entry(created=T0 + timedelta(seconds=5))
    for entry in (older, newer):
        repo.add(entry, now=T0, max_active_per_subject=5)
    assert [e.entry_id for e in repo.list_active("t", "u", now=T0, limit=10)] == [
        newer.entry_id,
        older.entry_id,
    ]


def test_repo_removes_empty_buckets_after_every_delete_path(repo):
    entry = make_entry()
    repo.add(entry, now=T0, max_active_per_subject=5)
    assert repo.delete_entry("t", entry.entry_id) is True
    assert repo._data == {}

    repo.add(make_entry(), now=T0, max_active_per_subject=5)
    assert repo.delete_subject("t", "u") == 1
    assert repo._data == {}

    repo.add(make_entry(), now=T0, max_active_per_subject=5)
    assert repo.delete_tenant("t") == 1
    assert repo._data == {}

    repo.add(make_entry(ttl=timedelta(minutes=1)), now=T0, max_active_per_subject=5)
    assert repo.purge_expired(now=T0 + timedelta(minutes=2)) == 1
    assert repo._data == {}


def test_repo_failed_quota_add_creates_no_stray_state(repo):
    repo.add(make_entry(), now=T0, max_active_per_subject=1)
    with pytest.raises(MemoryQuotaError):
        repo.add(make_entry(), now=T0, max_active_per_subject=1)
    assert len(repo._data["t"]["u"]) == 1


def test_repo_add_evicts_expired_entries_before_counting(repo):
    repo.add(make_entry(ttl=timedelta(minutes=1)), now=T0, max_active_per_subject=1)
    later = T0 + timedelta(minutes=5)
    repo.add(make_entry(created=later), now=later, max_active_per_subject=1)
    assert len(repo._data["t"]["u"]) == 1


def test_repo_delete_on_missing_data_is_a_safe_no_op(repo):
    assert repo.delete_entry("t", "e") is False
    assert repo.delete_subject("t", "u") == 0
    assert repo.delete_tenant("t") == 0
    assert repo.purge_expired(now=T0) == 0


# ---------------------------------------------------------------------------
# Service/repository contract
# ---------------------------------------------------------------------------


def test_service_passes_clock_time_and_quota_to_the_repository(clock):
    repo = RecordingRepo()
    mem = ScopedMemory(repository=repo, max_entries_per_subject=5, clock=clock)
    entry = mem.add("t", "u", "x", "chat")
    assert repo.calls[0] == ("add", entry, clock.now, 5)
    assert entry.created_at == clock.now

    mem.recall("t", "u", limit=10)
    assert repo.calls[1] == ("list", "t", "u", clock.now, 10)


def test_service_returns_repository_counts(clock):
    mem = ScopedMemory(repository=RecordingRepo(), clock=clock)
    assert mem.delete_subject("t", "u") == 7
    assert mem.delete_tenant("t") == 9
    assert mem.purge_expired() == 3
    assert mem.delete_entry("t", "e") is True


def test_repository_failures_propagate_unchanged(clock):
    class Boom(RecordingRepo):
        def add(self, entry, *, now, max_active_per_subject):
            raise RuntimeError("database down")

    mem = ScopedMemory(repository=Boom(), clock=clock)
    with pytest.raises(RuntimeError, match="database down"):
        mem.add("t", "u", "x", "chat")


def test_naive_clock_is_rejected_on_every_operation():
    mem = ScopedMemory(clock=lambda: datetime(2026, 1, 1))
    for call in (
        lambda: mem.add("t", "u", "x", "chat"),
        lambda: mem.recall("t"),
        lambda: mem.purge_expired(),
    ):
        with pytest.raises(ScopedMemoryError):
            call()


# ---------------------------------------------------------------------------
# Logging and privacy
# ---------------------------------------------------------------------------


def test_fingerprint_is_short_stable_and_distinguishing():
    assert _fingerprint("alice") == _fingerprint("alice")
    assert _fingerprint("alice") != _fingerprint("bob")
    assert len(_fingerprint("alice")) == 12
    int(_fingerprint("alice"), 16)


def test_logs_never_contain_content_or_raw_subject(mem, caplog):
    caplog.set_level(logging.DEBUG, logger="agentic_bridge.memory")
    mem.add("t", "alice@example.com", "TOP-SECRET", "chat")
    mem.delete_subject("t", "alice@example.com")
    text = caplog.text
    assert "TOP-SECRET" not in text
    assert "alice@example.com" not in text
    assert "memory_subject_erased" in text


def test_every_operation_logs_without_leaking(mem, caplog, clock):
    caplog.set_level(logging.DEBUG, logger="agentic_bridge.memory")
    entry = mem.add("t", "bob@example.com", "TOP-SECRET", "chat", ttl=timedelta(minutes=1))
    clock.advance(minutes=5)
    mem.purge_expired()
    mem.delete_entry("t", entry.entry_id)
    mem.delete_tenant("t")
    text = caplog.text
    for needle in ("TOP-SECRET", "bob@example.com"):
        assert needle not in text
    for marker in (
        "memory_added",
        "memory_expired_purged removed=1",
        "memory_entry_deleted",
        "memory_tenant_erased",
    ):
        assert marker in text


def test_add_is_logged_at_debug_only(mem, caplog):
    caplog.set_level(logging.INFO, logger="agentic_bridge.memory")
    mem.add("t", "u", "x", "chat")
    assert "memory_added" not in caplog.text
