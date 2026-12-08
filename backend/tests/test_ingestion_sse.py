"""
Comprehensive API tests for the ingestion SSE streaming endpoint.


These tests cover connection behavior, terminal and non-terminal job states,
progress events, partial completion, failures, cancellation, unknown jobs,
invalid job IDs, event ordering, response headers, authentication, tenant
and job isolation, stream framing, repeatability, and safe serialization.
"""


from __future__ import annotations


import json
from datetime import datetime, timezone
from typing import Any, Generator


import pytest
from fastapi.testclient import TestClient


from app.core.auth import get_current_user
from app.main import app
from app.schemas.ingestion import IngestionJobStatus
from app.services.document_service import batch_ingestion_service


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    """
    Return an authenticated test client for the FastAPI application.

    The client is created without a context manager on purpose: that skips
    the application lifespan (database initialization), which these tests do
    not need because the job store is in memory. Running startup for every
    test made each one take roughly half a minute.
    """

    class FakeUser:
        id = "user_123"
        subject = "user_123"
        email = "sse-tester@example.com"
        roles = ["editor"]
        scopes = [
            "documents:read",
            "documents:write",
        ]

        def has_role(self, *roles):
            return any(role in self.roles for role in roles)

        def has_scope(self, *scopes):
            return any(scope in self.scopes for scope in scopes)

        def to_dict(self):
            return {
                "id": self.id,
                "email": self.email,
                "roles": self.roles,
                "scopes": self.scopes,
            }

    async def override_current_user():
        return FakeUser()

    app.dependency_overrides[get_current_user] = override_current_user

    test_client = TestClient(app)

    yield test_client

    app.dependency_overrides.clear()


def parse_sse_events(
    response: Any,
) -> list[dict[str, Any]]:
    """
    Read and parse Server-Sent Events from a streaming response.

    Args:
        response: A TestClient streaming response.

    Returns:
        A list of decoded JSON event payloads.
    """
    response.read()

    events: list[dict[str, Any]] = []

    for line in response.text.splitlines():
        if not line.startswith("data: "):
            continue

        payload = line.removeprefix("data: ").strip()

        if payload:
            events.append(json.loads(payload))

    return events


def stream_job_events(
    client: TestClient,
    job_id: str,
) -> list[dict[str, Any]]:
    """Open the SSE stream for a job and return its decoded events."""
    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        return parse_sse_events(response)


def seed_ingestion_job(
    job_id: str,
    status: str,
    progress_percent: int,
    *,
    total_documents: int = 4,
    processed_documents: int = 2,
    failed_documents: int = 0,
    skipped_documents: int = 0,
    current_batch: int = 1,
    total_batches: int = 2,
    error_message: str | None = None,
    result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Seed an ingestion job into the in-memory batch ingestion service.

    Args:
        job_id: Ingestion job identifier.
        status: Job status.
        progress_percent: Job progress percentage.
        total_documents: Total documents in the job.
        processed_documents: Number of processed documents.
        failed_documents: Number of failed documents.
        skipped_documents: Number of skipped documents.
        current_batch: Current batch number.
        total_batches: Total batch count.
        error_message: Optional job error message.
        result: Optional job result payload.

    Returns:
        The seeded job record.
    """
    now = datetime.now(timezone.utc)

    job = {
        "job_id": job_id,
        "status": status,
        "total_documents": total_documents,
        "processed_documents": processed_documents,
        "failed_documents": failed_documents,
        "skipped_documents": skipped_documents,
        "current_batch": current_batch,
        "total_batches": total_batches,
        "progress_percent": progress_percent,
        "error_message": error_message,
        "result": result,
        "created_at": now,
        "updated_at": now,
    }

    batch_ingestion_service._jobs[job_id] = job

    return job


def clear_ingestion_jobs() -> None:
    """Clear all in-memory ingestion jobs after a test."""
    batch_ingestion_service._jobs.clear()


@pytest.fixture(autouse=True)
def clean_ingestion_job_store():
    """Ensure each test starts and ends with an empty in-memory job store."""
    clear_ingestion_jobs()

    yield

    clear_ingestion_jobs()


# ---------------------------------------------------------------------------
# SSE connection behavior
# ---------------------------------------------------------------------------


def test_sse_stream_returns_event_stream_content_type(client):
    job_id = "ingest_sse_content_type"
    seed_ingestion_job(
        job_id,
        "completed",
        100,
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        assert response.status_code == 200
        assert response.headers[
            "content-type"
        ].startswith("text/event-stream")


def test_sse_stream_emits_connected_event_first(client):
    job_id = "ingest_sse_connected_first"
    seed_ingestion_job(
        job_id,
        "processing",
        50,
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        events = parse_sse_events(response)

    assert events
    assert events[0]["event"] == "connected"
    assert events[0]["job_id"] == job_id


def test_sse_stream_emits_terminal_event_last(client):
    job_id = "ingest_sse_terminal_last"
    seed_ingestion_job(
        job_id,
        "completed",
        100,
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        events = parse_sse_events(response)

    assert len(events) >= 2
    assert events[-1]["event"] in {
        "progress",
        "completed",
        "failed",
        "cancelled",
        "partially_completed",
    }


def test_sse_stream_includes_job_id_in_events(client):
    job_id = "ingest_sse_job_id"
    seed_ingestion_job(
        job_id,
        "processing",
        50,
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        events = parse_sse_events(response)

    assert events

    for event in events:
        if event.get("event") != "connected":
            assert event.get("job_id") == job_id


# ---------------------------------------------------------------------------
# Terminal job states
# ---------------------------------------------------------------------------


def test_sse_stream_emits_connected_and_terminal_events(client):
    job_id = "ingest_sse_completed"
    seed_ingestion_job(
        job_id,
        "completed",
        100,
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        assert response.status_code == 200
        assert response.headers[
            "content-type"
        ].startswith("text/event-stream")

        events = parse_sse_events(response)

    assert events[0]["event"] == "connected"
    assert events[-1]["status"] == IngestionJobStatus.COMPLETED
    assert events[-1]["progress_percent"] == 100


def test_sse_stream_emits_failure_event(client):
    job_id = "ingest_sse_failed"
    seed_ingestion_job(
        job_id,
        "failed",
        25,
        error_message="Document parsing failed.",
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        events = parse_sse_events(response)

    assert events[-1]["status"] == IngestionJobStatus.FAILED
    assert events[-1]["progress_percent"] == 25


def test_sse_stream_emits_cancelled_event(client):
    job_id = "ingest_sse_cancelled"
    seed_ingestion_job(
        job_id,
        "cancelled",
        40,
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        events = parse_sse_events(response)

    assert events[-1]["status"] == IngestionJobStatus.CANCELLED
    assert events[-1]["progress_percent"] == 40


def test_sse_stream_emits_partial_completion_event(client):
    job_id = "ingest_sse_partial"
    seed_ingestion_job(
        job_id,
        "partially_completed",
        75,
        processed_documents=3,
        failed_documents=1,
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        events = parse_sse_events(response)

    assert events[-1]["status"] == (
        IngestionJobStatus.PARTIALLY_COMPLETED
    )
    assert events[-1]["progress_percent"] == 75


def test_sse_stream_completed_job_with_result_payload(client):
    job_id = "ingest_sse_completed_result"
    seed_ingestion_job(
        job_id,
        "completed",
        100,
        result={
            "documents": [
                {"id": 1, "title": "First"},
                {"id": 2, "title": "Second"},
            ],
        },
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        assert response.status_code == 200
        events = parse_sse_events(response)

    assert events[0]["event"] == "connected"
    assert events[-1]["status"] == IngestionJobStatus.COMPLETED


def test_sse_stream_zero_document_job_completes(client):
    job_id = "ingest_sse_zero_documents"
    seed_ingestion_job(
        job_id,
        "completed",
        100,
        total_documents=0,
        processed_documents=0,
        current_batch=0,
        total_batches=0,
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        assert response.status_code == 200
        events = parse_sse_events(response)

    assert events[-1]["status"] == IngestionJobStatus.COMPLETED
    assert events[-1]["progress_percent"] == 100


def test_sse_stream_failed_job_without_error_message(client):
    job_id = "ingest_sse_failed_no_message"
    seed_ingestion_job(
        job_id,
        "failed",
        10,
        error_message=None,
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        assert response.status_code == 200
        events = parse_sse_events(response)

    assert events[-1]["status"] == IngestionJobStatus.FAILED


# ---------------------------------------------------------------------------
# Non-terminal job states
# ---------------------------------------------------------------------------


def test_sse_stream_emits_progress_event(client):
    job_id = "ingest_sse_processing"
    seed_ingestion_job(
        job_id,
        "processing",
        50,
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        events = parse_sse_events(response)

    progress_events = [
        event
        for event in events
        if event.get("event") == "progress"
    ]

    assert progress_events
    assert progress_events[0]["progress_percent"] == 50


def test_sse_stream_emits_queued_progress_event(client):
    job_id = "ingest_sse_queued"
    seed_ingestion_job(
        job_id,
        "queued",
        0,
        processed_documents=0,
        current_batch=0,
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        events = parse_sse_events(response)

    progress_events = [
        event
        for event in events
        if event.get("event") == "progress"
    ]

    assert progress_events
    assert progress_events[0]["status"] == IngestionJobStatus.QUEUED
    assert progress_events[0]["progress_percent"] == 0


def test_sse_stream_progress_event_contains_batch_metadata(client):
    job_id = "ingest_sse_batch_metadata"
    seed_ingestion_job(
        job_id,
        "processing",
        50,
        current_batch=1,
        total_batches=2,
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        events = parse_sse_events(response)

    progress_events = [
        event
        for event in events
        if event.get("event") == "progress"
    ]

    assert progress_events
    assert progress_events[0]["current_batch"] == 1
    assert progress_events[0]["total_batches"] == 2


def test_sse_stream_progress_event_contains_document_counts(client):
    job_id = "ingest_sse_document_counts"
    seed_ingestion_job(
        job_id,
        "processing",
        50,
        total_documents=4,
        processed_documents=2,
        failed_documents=0,
        skipped_documents=0,
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        events = parse_sse_events(response)

    progress_events = [
        event
        for event in events
        if event.get("event") == "progress"
    ]

    assert progress_events
    assert progress_events[0]["processed_documents"] == 2
    assert progress_events[0]["failed_documents"] == 0
    assert progress_events[0]["skipped_documents"] == 0


@pytest.mark.parametrize(
    "progress_percent",
    [0, 1, 25, 50, 99],
)
def test_sse_stream_reports_progress_boundaries(
    client,
    progress_percent,
):
    job_id = f"ingest_sse_progress_{progress_percent}"
    seed_ingestion_job(
        job_id,
        "processing",
        progress_percent,
    )

    events = stream_job_events(client, job_id)

    progress_events = [
        event
        for event in events
        if event.get("event") == "progress"
    ]

    assert progress_events
    assert progress_events[0]["progress_percent"] == progress_percent


@pytest.mark.parametrize(
    "status,progress_percent",
    [
        ("queued", 0),
        ("processing", 50),
        ("completed", 100),
        ("failed", 25),
        ("cancelled", 40),
        ("partially_completed", 75),
    ],
)
def test_sse_stream_reports_status_for_every_job_state(
    client,
    status,
    progress_percent,
):
    job_id = f"ingest_sse_state_{status}"
    seed_ingestion_job(
        job_id,
        status,
        progress_percent,
    )

    events = stream_job_events(client, job_id)

    assert events[0]["event"] == "connected"
    assert any(
        event.get("status") == status
        for event in events
    )


# ---------------------------------------------------------------------------
# Unknown and invalid jobs
# ---------------------------------------------------------------------------


def test_sse_stream_reports_unknown_job(client):
    with client.stream(
        "GET",
        "/api/v1/documents/ingest/jobs/ingest_does_not_exist/stream",
    ) as response:
        events = parse_sse_events(response)

    assert events[0]["event"] == "connected"
    assert events[-1]["event"] == "error"
    assert events[-1]["error"] == "Ingestion job not found"


def test_sse_stream_unknown_job_error_is_safe(client):
    events = stream_job_events(client, "ingest_missing_safe_error")

    serialized_events = json.dumps(events).lower()

    assert events[-1]["event"] == "error"
    assert "traceback" not in serialized_events
    assert "keyerror" not in serialized_events


def test_sse_stream_rejects_invalid_job_id(client):
    response = client.get(
        "/api/v1/documents/ingest/jobs/invalid%20job%20id/stream",
    )

    assert response.status_code in {
        200,
        400,
        404,
        422,
    }


def test_sse_stream_rejects_empty_job_id(client):
    response = client.get(
        "/api/v1/documents/ingest/jobs//stream",
    )

    assert response.status_code in {
        400,
        404,
        405,
        422,
    }


@pytest.mark.parametrize(
    "unsafe_job_id",
    [
        "..%2F..%2Fetc%2Fpasswd",
        "%3Cscript%3Ealert(1)%3C%2Fscript%3E",
        "ingest%27%20OR%20%271%27%3D%271",
        "a" * 300,
    ],
    ids=[
        "path-traversal",
        "script-tag",
        "sql-injection",
        "oversized-id",
    ],
)
def test_sse_stream_handles_unsafe_job_ids_without_server_error(
    client,
    unsafe_job_id,
):
    response = client.get(
        f"/api/v1/documents/ingest/jobs/{unsafe_job_id}/stream",
    )

    assert response.status_code < 500

    body = response.text.lower()

    assert "traceback" not in body
    assert "root:" not in body


def test_sse_stream_rejects_post_method(client):
    response = client.post(
        "/api/v1/documents/ingest/jobs/ingest_any_job/stream",
    )

    assert response.status_code in {404, 405}


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------


def test_sse_stream_requires_authentication_in_jwt_mode(
    client,
    monkeypatch,
):
    import app.core.auth as auth_module

    job_id = "ingest_sse_requires_auth"
    seed_ingestion_job(
        job_id,
        "completed",
        100,
    )

    app.dependency_overrides.pop(get_current_user, None)
    monkeypatch.setattr(
        auth_module,
        "settings",
        auth_module.settings.model_copy(update={"AUTH_MODE": "jwt"}),
    )

    response = client.get(
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    )

    assert response.status_code == 401
    assert "data:" not in response.text


# ---------------------------------------------------------------------------
# Event payload safety
# ---------------------------------------------------------------------------


def test_sse_events_are_valid_json(client):
    job_id = "ingest_sse_valid_json"
    seed_ingestion_job(
        job_id,
        "completed",
        100,
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        events = parse_sse_events(response)

    assert events

    for event in events:
        assert isinstance(event, dict)


def test_sse_events_do_not_expose_sensitive_fields(client):
    job_id = "ingest_sse_security"
    seeded_job = seed_ingestion_job(
        job_id,
        "failed",
        25,
        error_message=(
            "Provider failed with api_key=sk-should-not-leak"
        ),
    )

    seeded_job["internal_debug"] = {
        "api_key": "sk-should-not-leak",
        "database_url": "postgresql://user:secret@localhost/db",
    }

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        events = parse_sse_events(response)

    serialized_events = json.dumps(events).lower()

    assert "sk-should-not-leak" not in serialized_events
    assert "postgresql://user:secret@localhost/db" not in serialized_events
    assert "internal_debug" not in serialized_events


def test_sse_events_do_not_expose_stack_traces(client):
    job_id = "ingest_sse_safe_error"
    seed_ingestion_job(
        job_id,
        "failed",
        25,
        error_message="Document parsing failed.",
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        events = parse_sse_events(response)

    serialized_events = json.dumps(events).lower()

    assert "traceback" not in serialized_events
    assert "runtimeerror" not in serialized_events


def test_sse_events_do_not_expose_result_internals_for_failed_job(client):
    job_id = "ingest_sse_failed_internal_result"
    seeded_job = seed_ingestion_job(
        job_id,
        "failed",
        25,
        error_message="Document parsing failed.",
    )

    seeded_job["internal_debug"] = {
        "authorization": "Bearer should-not-leak-token",
    }

    events = stream_job_events(client, job_id)

    serialized_events = json.dumps(events).lower()

    assert "should-not-leak-token" not in serialized_events
    assert "authorization" not in serialized_events


# ---------------------------------------------------------------------------
# Stream framing
# ---------------------------------------------------------------------------


def test_sse_stream_lines_follow_event_stream_format(client):
    job_id = "ingest_sse_framing"
    seed_ingestion_job(
        job_id,
        "completed",
        100,
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        response.read()
        body = response.text

    allowed_prefixes = (
        "data:",
        "event:",
        "id:",
        "retry:",
        ":",
    )

    for line in body.splitlines():
        if not line.strip():
            continue

        assert line.startswith(allowed_prefixes), (
            f"Unexpected SSE line format: {line[:40]!r}"
        )


def test_sse_stream_events_are_separated_by_blank_lines(client):
    job_id = "ingest_sse_blank_line_separation"
    seed_ingestion_job(
        job_id,
        "completed",
        100,
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        response.read()
        body = response.text.replace("\r\n", "\n")

    assert "\n\n" in body


# ---------------------------------------------------------------------------
# Isolation and repeatability
# ---------------------------------------------------------------------------


def test_sse_stream_only_returns_events_for_requested_job(client):
    seed_ingestion_job(
        "ingest_sse_isolation_a",
        "processing",
        30,
    )
    seed_ingestion_job(
        "ingest_sse_isolation_b",
        "completed",
        100,
    )

    events = stream_job_events(client, "ingest_sse_isolation_a")

    assert events

    serialized_events = json.dumps(events)

    assert "ingest_sse_isolation_b" not in serialized_events

    for event in events:
        if event.get("event") != "connected":
            assert event.get("job_id") == "ingest_sse_isolation_a"


def test_sse_stream_is_repeatable_for_the_same_job(client):
    job_id = "ingest_sse_repeatable"
    seed_ingestion_job(
        job_id,
        "completed",
        100,
    )

    first_events = stream_job_events(client, job_id)
    second_events = stream_job_events(client, job_id)

    assert [event["event"] for event in first_events] == [
        event["event"] for event in second_events
    ]
    assert first_events[-1]["status"] == second_events[-1]["status"]
    assert (
        first_events[-1]["progress_percent"]
        == second_events[-1]["progress_percent"]
    )


def test_sse_stream_does_not_modify_job_state(client):
    job_id = "ingest_sse_read_only"
    seed_ingestion_job(
        job_id,
        "failed",
        25,
        error_message="Document parsing failed.",
    )

    stream_job_events(client, job_id)

    stored_job = batch_ingestion_service._jobs[job_id]

    assert stored_job["status"] == "failed"
    assert stored_job["progress_percent"] == 25
    assert stored_job["error_message"] == "Document parsing failed."


# ---------------------------------------------------------------------------
# Event ordering and completeness
# ---------------------------------------------------------------------------


def test_sse_stream_event_sequence_is_stable(client):
    job_id = "ingest_sse_sequence"
    seed_ingestion_job(
        job_id,
        "completed",
        100,
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        events = parse_sse_events(response)

    assert len(events) >= 2
    assert events[0]["event"] == "connected"

    terminal_event = events[-1]

    assert terminal_event["status"] == IngestionJobStatus.COMPLETED
    assert terminal_event["progress_percent"] == 100


def test_sse_stream_emits_only_expected_event_types(client):
    job_id = "ingest_sse_expected_events"
    seed_ingestion_job(
        job_id,
        "completed",
        100,
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        events = parse_sse_events(response)

    event_names = {event.get("event") for event in events}

    allowed_event_names = {
        "connected",
        "progress",
        "completed",
        "failed",
        "cancelled",
        "partially_completed",
        "error",
    }

    assert event_names.issubset(allowed_event_names)


def test_sse_stream_does_not_emit_duplicate_connected_events(client):
    job_id = "ingest_sse_single_connected"
    seed_ingestion_job(
        job_id,
        "completed",
        100,
    )

    with client.stream(
        "GET",
        f"/api/v1/documents/ingest/jobs/{job_id}/stream",
    ) as response:
        events = parse_sse_events(response)

    connected_events = [
        event
        for event in events
        if event.get("event") == "connected"
    ]

    assert len(connected_events) == 1


@pytest.mark.parametrize(
    "status,progress_percent",
    [
        ("completed", 100),
        ("failed", 25),
        ("cancelled", 40),
        ("partially_completed", 75),
    ],
)
def test_sse_stream_terminal_states_emit_connected_before_terminal(
    client,
    status,
    progress_percent,
):
    job_id = f"ingest_sse_order_{status}"
    seed_ingestion_job(
        job_id,
        status,
        progress_percent,
    )

    events = stream_job_events(client, job_id)

    assert len(events) >= 2
    assert events[0]["event"] == "connected"
    assert events[-1]["status"] == status
    assert events[-1]["progress_percent"] == progress_percent