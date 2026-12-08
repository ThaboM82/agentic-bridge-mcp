"""
Tests for workflow recovery and routing.

Coverage:
- Workflow route registry and context-retrieval entry routing.
- Terminal-state, cancellation, pause, and approval guards.
- Safe exception classification, including rate-limit failures.
- Retry eligibility, budgets, and bounded exponential backoff.
- Failure recording and bounded, sanitized recovery history.
- Human review, resume, and cancellation updates.
- Sensitive-data exclusion and input-state immutability.

These tests exercise helpers directly. They do not validate LangGraph
conditional-edge mappings, reducers, scheduling, or persisted state.
"""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import UTC, datetime

import pytest

from app.core.enums import JobStatus, WorkflowStep
from app.core.exceptions import (
    AuthenticationError,
    AuthorizationError,
    ExternalProviderError,
    ProviderTimeoutError,
    RateLimitError,
    ValidationError,
    WorkflowStateError,
)
from app.graph.recovery import (
    ERROR_CODE_AUTHENTICATION,
    ERROR_CODE_AUTHORIZATION,
    ERROR_CODE_INVALID_STATE,
    ERROR_CODE_PROVIDER_TIMEOUT,
    ERROR_CODE_PROVIDER_UNAVAILABLE,
    ERROR_CODE_RATE_LIMIT,
    ERROR_CODE_UNEXPECTED,
    ERROR_CODE_VALIDATION_FAILED,
    ERROR_CODE_WORKFLOW_CANCELLED,
    MAX_RECOVERY_HISTORY_ENTRIES,
    calculate_retry_backoff,
    classify_exception,
    decide_recovery_action,
    get_retry_policy,
    is_recoverable_error_code,
    normalize_error_code,
    prepare_cancellation,
    prepare_human_review,
    prepare_resume_after_review,
    prepare_retry,
    record_blocking_failure,
    record_recoverable_failure,
    sanitize_error_message,
    sanitize_recovery_metadata,
    should_retry,
)
from app.graph.routing import (
    ROUTE_AWAITING_REVIEW,
    ROUTE_CANCELLED,
    ROUTE_COMPLETED,
    ROUTE_EXTRACT_REQUIREMENTS,
    ROUTE_FAILED,
    ROUTE_GENERATE_CODE,
    ROUTE_GENERATE_DESIGN,
    ROUTE_HUMAN_REVIEW,
    ROUTE_PUBLISH_ARTIFACTS,
    ROUTE_RETRIEVE_CONTEXT,
    ROUTE_RETRY,
    ROUTE_START,
    ROUTE_VALIDATE_OUTPUT,
    get_workflow_routes,
    route_after_design,
    route_after_generation,
    route_after_publication,
    route_after_requirements,
    route_after_retrieval,
    route_after_review,
    route_after_validation,
    route_on_error,
    route_on_interrupt,
    route_on_start,
)


FIXED_TIME = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
SECRET_MARKER = "customer-secret-must-not-persist"

ROUTERS = (
    route_on_start,
    route_after_retrieval,
    route_after_requirements,
    route_after_design,
    route_after_generation,
    route_after_validation,
    route_after_review,
    route_after_publication,
    route_on_error,
    route_on_interrupt,
)

FORWARD_ROUTERS = (
    route_on_start,
    route_after_retrieval,
    route_after_requirements,
    route_after_design,
    route_after_generation,
    route_after_validation,
    route_after_review,
    route_after_publication,
    route_on_interrupt,
)


# ---------------------------------------------------------------------------
# Fixtures and assertions
# ---------------------------------------------------------------------------


@pytest.fixture
def state() -> dict:
    return {
        "execution_id": "wf_123",
        "brief_id": "brief_456",
        "raw_brief_text": "Build a dashboard.",
        "retry_count": 0,
        "max_retries": 3,
        "retry_backoff_seconds": 2.0,
        "workflow_status": JobStatus.PROCESSING,
        "current_step": WorkflowStep.INITIALIZED,
        "approval_required": False,
        "cancel_requested": False,
        "recovery_history": [],
    }


@pytest.fixture
def retry_state(state) -> dict:
    state.update(
        {
            "error_code": ERROR_CODE_PROVIDER_TIMEOUT,
            "recoverable_error": True,
            "error_step": WorkflowStep.REQUIREMENTS,
        }
    )
    return state


def assert_no_secret(value) -> None:
    serialized = json.dumps(
        value,
        default=str,
        allow_nan=False,
    )
    assert SECRET_MARKER not in serialized


# ---------------------------------------------------------------------------
# Route registry
# ---------------------------------------------------------------------------


def test_get_workflow_routes():
    routes = get_workflow_routes()

    assert routes["START"] == ROUTE_START
    assert routes["START"] == ROUTE_RETRIEVE_CONTEXT
    assert routes["RETRIEVE_CONTEXT"] == ROUTE_RETRIEVE_CONTEXT
    assert routes["HUMAN_REVIEW"] == ROUTE_HUMAN_REVIEW
    assert routes["COMPLETED"] == ROUTE_COMPLETED

    expected = {
        "START",
        "RETRIEVE_CONTEXT",
        "EXTRACT_REQUIREMENTS",
        "GENERATE_DESIGN",
        "GENERATE_CODE",
        "VALIDATE_OUTPUT",
        "HUMAN_REVIEW",
        "PUBLISH_ARTIFACTS",
        "AWAITING_REVIEW",
        "RETRY",
        "COMPLETED",
        "CANCELLED",
        "FAILED",
        "UNKNOWN",
    }

    assert expected.issubset(routes)


def test_route_registry_returns_fresh_dictionary():
    first = get_workflow_routes()
    first["START"] = "modified"

    second = get_workflow_routes()

    assert second["START"] == ROUTE_RETRIEVE_CONTEXT


# ---------------------------------------------------------------------------
# Shared routing guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("router", ROUTERS)
def test_routing_rejects_non_dictionary_state(router):
    assert router(None) == ROUTE_FAILED


@pytest.mark.parametrize("router", ROUTERS)
@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (JobStatus.FAILED, ROUTE_FAILED),
        (JobStatus.TIMED_OUT, ROUTE_FAILED),
        (JobStatus.COMPLETED, ROUTE_COMPLETED),
        (JobStatus.PARTIALLY_COMPLETED, ROUTE_COMPLETED),
        (JobStatus.CANCELLED, ROUTE_CANCELLED),
    ],
)
def test_terminal_workflow_status_takes_precedence(
    state,
    router,
    status,
    expected,
):
    state["workflow_status"] = status

    assert router(state) == expected


@pytest.mark.parametrize("router", ROUTERS)
def test_cancellation_takes_routing_precedence(state, router):
    state.update(
        {
            "cancel_requested": True,
            "extracted_requirements": ["Build a dashboard"],
            "design_tokens": {"primary_color": "#000000"},
            "generated_code_files": {"app/main.py": "pass"},
            "validation_outcome": "passed",
            "review_status": "approved",
            "publishing_status": JobStatus.COMPLETED,
        }
    )

    assert router(state) == ROUTE_CANCELLED


@pytest.mark.parametrize("router", ROUTERS)
def test_routing_rejects_unknown_workflow_status(state, router):
    state["workflow_status"] = "not-a-valid-status"

    assert router(state) == ROUTE_FAILED


@pytest.mark.parametrize("router", FORWARD_ROUTERS)
def test_paused_workflow_waits(state, router):
    state["pause_requested"] = True

    assert router(state) == ROUTE_AWAITING_REVIEW


@pytest.mark.parametrize("router", FORWARD_ROUTERS)
def test_pending_approval_blocks_forward_execution(state, router):
    state.update(
        {
            "approval_required": True,
            "approval_status": "pending",
        }
    )

    assert router(state) == ROUTE_AWAITING_REVIEW


@pytest.mark.parametrize("router", ROUTERS)
def test_routing_does_not_mutate_state(state, router):
    state.update(
        {
            "extracted_requirements": ["Build a dashboard"],
            "design_tokens": {"primary_color": "#000000"},
            "generated_code_files": {"app/main.py": "pass"},
        }
    )
    before = deepcopy(state)

    route = router(state)

    assert state == before
    assert route in get_workflow_routes().values()


# ---------------------------------------------------------------------------
# Start and retrieval routing
# ---------------------------------------------------------------------------


def test_route_on_start_success(state):
    assert route_on_start(state) == ROUTE_RETRIEVE_CONTEXT


@pytest.mark.parametrize(
    "missing_field",
    ["execution_id", "brief_id", "raw_brief_text"],
)
@pytest.mark.parametrize("value", ["", "   ", None, 123])
def test_route_on_start_missing_required_field(
    state,
    missing_field,
    value,
):
    state[missing_field] = value

    assert route_on_start(state) == ROUTE_FAILED


def test_route_on_start_failed_state(state):
    state["workflow_status"] = JobStatus.FAILED

    assert route_on_start(state) == ROUTE_FAILED


def test_route_after_retrieval_success(state):
    assert route_after_retrieval(state) == ROUTE_EXTRACT_REQUIREMENTS


def test_route_after_retrieval_failed(state):
    state["workflow_status"] = JobStatus.FAILED

    assert route_after_retrieval(state) == ROUTE_FAILED


def test_route_after_retrieval_retry(retry_state):
    assert route_after_retrieval(retry_state) == ROUTE_RETRY


def test_route_after_retrieval_exhausted(retry_state):
    retry_state["retry_count"] = 3

    assert route_after_retrieval(retry_state) == ROUTE_HUMAN_REVIEW


# ---------------------------------------------------------------------------
# Requirements, design, and generation routing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("router", "field", "value", "expected"),
    [
        (
            route_after_requirements,
            "extracted_requirements",
            ["Build a dashboard"],
            ROUTE_GENERATE_DESIGN,
        ),
        (
            route_after_design,
            "design_tokens",
            {"primary_color": "#000000"},
            ROUTE_GENERATE_CODE,
        ),
        (
            route_after_generation,
            "generated_code_files",
            {"app/main.py": "print('hello')"},
            ROUTE_VALIDATE_OUTPUT,
        ),
    ],
)
def test_stage_routes_forward(
    state,
    router,
    field,
    value,
    expected,
):
    state[field] = value

    assert router(state) == expected


@pytest.mark.parametrize(
    ("router", "field", "value"),
    [
        (route_after_requirements, "extracted_requirements", []),
        (route_after_requirements, "extracted_requirements", None),
        (route_after_design, "design_tokens", {}),
        (route_after_design, "design_tokens", None),
        (route_after_generation, "generated_code_files", {}),
        (route_after_generation, "generated_code_files", None),
    ],
)
def test_missing_stage_output_requires_review(
    state,
    router,
    field,
    value,
):
    state[field] = value

    assert router(state) == ROUTE_HUMAN_REVIEW


# ---------------------------------------------------------------------------
# Validation routing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("outcome", ["passed", "warning"])
def test_route_after_validation_passed(state, outcome):
    state["validation_outcome"] = outcome

    assert route_after_validation(state) == ROUTE_HUMAN_REVIEW


def test_route_after_validation_retry(retry_state):
    retry_state["validation_outcome"] = "failed"

    assert route_after_validation(retry_state) == ROUTE_RETRY


def test_route_after_validation_exhausted(retry_state):
    retry_state.update(
        {
            "validation_outcome": "failed",
            "retry_count": 3,
        }
    )

    assert route_after_validation(retry_state) == ROUTE_HUMAN_REVIEW


def test_route_after_validation_nonrecoverable(state):
    state.update(
        {
            "validation_outcome": "failed",
            "error_code": ERROR_CODE_UNEXPECTED,
            "recoverable_error": False,
        }
    )

    assert route_after_validation(state) == ROUTE_HUMAN_REVIEW


def test_route_after_validation_failure_without_error_details(state):
    state["validation_outcome"] = "failed"

    assert route_after_validation(state) == ROUTE_HUMAN_REVIEW


# ---------------------------------------------------------------------------
# Review and interrupt routing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("review_status", "approval_required", "expected"),
    [
        ("approved", False, ROUTE_PUBLISH_ARTIFACTS),
        ("pending_approval", True, ROUTE_AWAITING_REVIEW),
        ("rejected", False, ROUTE_FAILED),
        ("changes_requested", False, ROUTE_RETRY),
    ],
)
def test_route_after_review(
    state,
    review_status,
    approval_required,
    expected,
):
    state.update(
        {
            "review_status": review_status,
            "approval_required": approval_required,
        }
    )

    assert route_after_review(state) == expected


@pytest.mark.parametrize(
    "router",
    [route_after_review, route_on_interrupt],
)
def test_missing_review_decision_waits(state, router):
    assert router(state) == ROUTE_AWAITING_REVIEW


@pytest.mark.parametrize(
    "router",
    [route_after_review, route_on_interrupt],
)
def test_rejection_overrides_conflicting_approval(state, router):
    state.update(
        {
            "review_status": "approved",
            "approval_status": "rejected",
        }
    )

    assert router(state) == ROUTE_FAILED


@pytest.mark.parametrize(
    "router",
    [route_after_review, route_on_interrupt],
)
def test_pending_approval_overrides_stale_approval(state, router):
    state.update(
        {
            "review_status": "approved",
            "approval_status": "pending",
            "approval_required": True,
        }
    )

    assert router(state) == ROUTE_AWAITING_REVIEW


def test_review_changes_requested_respects_retry_budget(state):
    state.update(
        {
            "review_status": "changes_requested",
            "retry_count": 3,
        }
    )

    assert route_after_review(state) == ROUTE_HUMAN_REVIEW


def test_active_interrupt_blocks_publication(state):
    state.update(
        {
            "review_status": "approved",
            "current_interrupt": {"status": "pending_review"},
        }
    )

    assert route_on_interrupt(state) == ROUTE_AWAITING_REVIEW


# ---------------------------------------------------------------------------
# Publication routing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("publishing_status", "expected"),
    [
        (JobStatus.COMPLETED, ROUTE_COMPLETED),
        (JobStatus.FAILED, ROUTE_FAILED),
        (JobStatus.TIMED_OUT, ROUTE_FAILED),
        (JobStatus.PROCESSING, ROUTE_AWAITING_REVIEW),
        (JobStatus.QUEUED, ROUTE_AWAITING_REVIEW),
        (JobStatus.CANCELLED, ROUTE_CANCELLED),
        (JobStatus.PARTIALLY_COMPLETED, ROUTE_HUMAN_REVIEW),
    ],
)
def test_route_after_publication(
    state,
    publishing_status,
    expected,
):
    state["publishing_status"] = publishing_status

    assert route_after_publication(state) == expected


def test_publication_failure_retries_only_when_eligible(retry_state):
    retry_state["publishing_status"] = JobStatus.FAILED

    assert route_after_publication(retry_state) == ROUTE_RETRY


def test_publication_failure_exhausted_requires_review(retry_state):
    retry_state.update(
        {
            "publishing_status": JobStatus.FAILED,
            "retry_count": 3,
        }
    )

    assert route_after_publication(retry_state) == ROUTE_HUMAN_REVIEW


def test_unknown_publication_status_requires_review(state):
    state["publishing_status"] = "unknown"

    assert route_after_publication(state) == ROUTE_HUMAN_REVIEW


# ---------------------------------------------------------------------------
# Error routing
# ---------------------------------------------------------------------------


def test_route_on_error_retry(retry_state):
    retry_state["current_error"] = "Provider timeout"

    assert route_on_error(retry_state) == ROUTE_RETRY


def test_route_on_error_exhausted(retry_state):
    retry_state["retry_count"] = 3

    assert route_on_error(retry_state) == ROUTE_HUMAN_REVIEW


def test_route_on_error_invalid_state_fails(state):
    state.update(
        {
            "current_error": "Invalid workflow state",
            "error_code": ERROR_CODE_INVALID_STATE,
            "recoverable_error": False,
        }
    )

    assert route_on_error(state) == ROUTE_FAILED


# ---------------------------------------------------------------------------
# Exception classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("exception_type", "expected_code"),
    [
        (ProviderTimeoutError, ERROR_CODE_PROVIDER_TIMEOUT),
        (ExternalProviderError, ERROR_CODE_PROVIDER_UNAVAILABLE),
        (RateLimitError, ERROR_CODE_RATE_LIMIT),
    ],
)
@pytest.mark.parametrize("retryable", [True, False])
def test_provider_classification_respects_retryable_flag(
    exception_type,
    expected_code,
    retryable,
):
    exc = exception_type(
        SECRET_MARKER,
        retryable=retryable,
    )

    code, recoverable, message = classify_exception(exc)

    assert code == expected_code
    assert recoverable is retryable
    assert message
    assert SECRET_MARKER not in message


@pytest.mark.parametrize(
    ("exception_type", "expected_code"),
    [
        (ValidationError, ERROR_CODE_VALIDATION_FAILED),
        (AuthorizationError, ERROR_CODE_AUTHORIZATION),
        (AuthenticationError, ERROR_CODE_AUTHENTICATION),
        (WorkflowStateError, ERROR_CODE_INVALID_STATE),
    ],
)
def test_blocking_exception_classification_is_safe(
    exception_type,
    expected_code,
):
    code, recoverable, message = classify_exception(
        exception_type(SECRET_MARKER)
    )

    assert code == expected_code
    assert recoverable is False
    assert message
    assert SECRET_MARKER not in message


def test_rate_limit_requires_explicit_recovery_classification():
    exc = RateLimitError(
        SECRET_MARKER,
        retryable=True,
    )

    code, recoverable, message = classify_exception(exc)

    assert code == ERROR_CODE_RATE_LIMIT
    assert recoverable is True
    assert is_recoverable_error_code(code) is True
    assert SECRET_MARKER not in message


@pytest.mark.parametrize(
    "exc",
    [RuntimeError(SECRET_MARKER), None],
)
def test_unknown_exception_uses_fixed_message(exc):
    code, recoverable, message = classify_exception(exc)

    assert code == ERROR_CODE_UNEXPECTED
    assert recoverable is False
    assert message == "An unexpected workflow error occurred."
    assert SECRET_MARKER not in message


# ---------------------------------------------------------------------------
# Error codes and sanitization
# ---------------------------------------------------------------------------


def test_normalize_error_code():
    assert normalize_error_code(" PROVIDER_TIMEOUT ") == (
        ERROR_CODE_PROVIDER_TIMEOUT
    )


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "   ",
        123,
        "invalid code",
        "invalid-code",
        "1invalid",
        "a" * 101,
    ],
)
def test_normalize_error_code_rejects_invalid_input(value):
    with pytest.raises(ValidationError):
        normalize_error_code(value)


def test_error_message_does_not_preserve_arbitrary_text():
    message = sanitize_error_message(
        f"Provider failed with token={SECRET_MARKER}"
    )

    assert SECRET_MARKER not in message
    assert message


def test_metadata_excludes_sensitive_and_arbitrary_content():
    metadata = {
        "api_key": SECRET_MARKER,
        "prompt": SECRET_MARKER,
        "customer_note": SECRET_MARKER,
        "status_code": 503,
        "retry_count": 2,
        "duration_ms": 150.5,
        "recoverable": True,
        "timeout_seconds": SECRET_MARKER,
    }

    safe = sanitize_recovery_metadata(metadata)

    assert safe["status_code"] == 503
    assert safe["retry_count"] == 2
    assert safe["duration_ms"] == 150.5
    assert safe["recoverable"] is True
    assert "customer_note" not in safe
    assert_no_secret(safe)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_metadata_drops_nonfinite_numbers(value):
    safe = sanitize_recovery_metadata({"duration_ms": value})

    assert "duration_ms" not in safe
    json.dumps(safe, allow_nan=False)


# ---------------------------------------------------------------------------
# Retry policy and eligibility
# ---------------------------------------------------------------------------


def test_should_retry(retry_state):
    assert should_retry(retry_state) is True


@pytest.mark.parametrize(
    "updates",
    [
        {"retry_count": 3},
        {"recoverable_error": False},
        {"error_code": ERROR_CODE_UNEXPECTED},
        {"error_code": None},
        {"cancel_requested": True},
        {"workflow_status": JobStatus.CANCELLED},
        {"workflow_status": JobStatus.COMPLETED},
        {"approval_required": True},
        {"approval_status": "pending"},
        {"review_status": "pending_approval"},
    ],
)
def test_should_retry_rejects_ineligible_state(retry_state, updates):
    retry_state.update(updates)

    assert should_retry(retry_state) is False


def test_should_retry_does_not_trust_recoverable_flag_alone(state):
    state.update(
        {
            "error_code": ERROR_CODE_AUTHORIZATION,
            "recoverable_error": True,
        }
    )

    assert should_retry(state) is False


def test_should_retry_rejects_non_dictionary():
    assert should_retry(None) is False


@pytest.mark.parametrize(
    ("retry_count", "remaining", "exhausted"),
    [
        (0, 3, False),
        (2, 1, False),
        (3, 0, True),
        (4, 0, True),
    ],
)
def test_get_retry_policy(state, retry_count, remaining, exhausted):
    state["retry_count"] = retry_count

    policy = get_retry_policy(state)

    assert policy["retry_count"] == retry_count
    assert policy["max_retries"] == 3
    assert policy["remaining_attempts"] == remaining
    assert policy["retries_exhausted"] is exhausted


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("retry_count", -1),
        ("retry_count", True),
        ("retry_count", "0"),
        ("max_retries", -1),
        ("max_retries", True),
        ("max_retries", "3"),
    ],
)
def test_malformed_retry_counters_disable_retry(state, field, value):
    state[field] = value

    policy = get_retry_policy(state)

    assert policy["remaining_attempts"] == 0
    assert policy["retries_exhausted"] is True


# ---------------------------------------------------------------------------
# Retry backoff
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("retry_count", "expected"),
    [(0, 2.0), (1, 4.0), (2, 8.0), (10, 60.0)],
)
def test_calculate_retry_backoff(retry_count, expected):
    assert calculate_retry_backoff(
        retry_count=retry_count
    ) == expected


def test_calculate_retry_backoff_never_negative():
    assert calculate_retry_backoff(retry_count=-5) >= 0


def test_calculate_retry_backoff_custom_base():
    assert calculate_retry_backoff(
        retry_count=0,
        base_backoff_seconds=5.0,
    ) == 5.0


def test_calculate_retry_backoff_custom_maximum():
    assert calculate_retry_backoff(
        retry_count=10,
        base_backoff_seconds=2.0,
        max_backoff_seconds=10.0,
    ) == 10.0


def test_calculate_retry_backoff_cannot_exceed_module_maximum():
    assert calculate_retry_backoff(
        retry_count=100,
        max_backoff_seconds=1_000.0,
    ) == 60.0


def test_calculate_retry_backoff_accepts_zero_maximum():
    assert calculate_retry_backoff(
        retry_count=10,
        max_backoff_seconds=0.0,
    ) == 0.0


@pytest.mark.parametrize(
    "maximum",
    [
        -1,
        True,
        None,
        "10",
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_calculate_retry_backoff_rejects_invalid_maximum(maximum):
    with pytest.raises(ValidationError):
        calculate_retry_backoff(
            retry_count=1,
            max_backoff_seconds=maximum,
        )


@pytest.mark.parametrize("count", [True, "1", None, 1.5])
def test_calculate_retry_backoff_rejects_invalid_count(count):
    with pytest.raises(ValidationError):
        calculate_retry_backoff(retry_count=count)


def test_retry_sequence_does_not_compound_previous_delay(retry_state):
    working = deepcopy(retry_state)
    delays = []

    for _ in range(3):
        working.update(
            {
                "error_code": ERROR_CODE_PROVIDER_TIMEOUT,
                "recoverable_error": True,
            }
        )

        updates = prepare_retry(
            working,
            recorded_at=FIXED_TIME,
        )
        delays.append(updates["retry_backoff_seconds"])
        working.update(updates)

    assert delays == [2.0, 4.0, 8.0]
    assert working["retry_base_backoff_seconds"] == 2.0
    assert working["retry_count"] == 3


# ---------------------------------------------------------------------------
# Failure recording and history
# ---------------------------------------------------------------------------


def test_record_recoverable_failure(state):
    before = deepcopy(state)

    updates = record_recoverable_failure(
        state,
        message=SECRET_MARKER,
        error_step=WorkflowStep.REQUIREMENTS,
        error_code=ERROR_CODE_PROVIDER_TIMEOUT,
        recorded_at=FIXED_TIME,
    )

    assert updates["recoverable_error"] is True
    assert updates["workflow_status"] == JobStatus.PROCESSING
    assert updates["error_code"] == ERROR_CODE_PROVIDER_TIMEOUT
    assert updates["error_step"] == WorkflowStep.REQUIREMENTS
    assert updates["error_occurred_at"] == FIXED_TIME.isoformat()
    assert len(updates["recovery_history"]) == 1
    assert "retry_count" not in updates
    assert state == before
    assert_no_secret(updates)


def test_record_blocking_failure(state):
    before = deepcopy(state)

    updates = record_blocking_failure(
        state,
        message=SECRET_MARKER,
        error_step=WorkflowStep.INITIALIZED,
        error_code=ERROR_CODE_INVALID_STATE,
        recorded_at=FIXED_TIME,
    )

    assert updates["recoverable_error"] is False
    assert updates["workflow_status"] == JobStatus.FAILED
    assert updates["error_code"] == ERROR_CODE_INVALID_STATE
    assert updates["error_step"] == WorkflowStep.INITIALIZED
    assert len(updates["recovery_history"]) == 1
    assert state == before
    assert_no_secret(updates)


def test_recoverable_record_rejects_nonrecoverable_code(state):
    with pytest.raises(ValidationError):
        record_recoverable_failure(
            state,
            message="Not authorized",
            error_code=ERROR_CODE_AUTHORIZATION,
        )


def test_failure_record_appends_valid_history(state):
    first = record_blocking_failure(
        state,
        message="Failure",
        error_code=ERROR_CODE_UNEXPECTED,
        recorded_at=FIXED_TIME,
    )
    state.update(first)

    second = record_blocking_failure(
        state,
        message="Another failure",
        error_code=ERROR_CODE_UNEXPECTED,
        recorded_at=FIXED_TIME,
    )

    assert len(second["recovery_history"]) == 2


def test_failure_record_discards_malformed_history(state):
    state["recovery_history"] = [
        {"event": SECRET_MARKER},
        None,
        "invalid",
    ]

    updates = record_blocking_failure(
        state,
        message=SECRET_MARKER,
        error_code=ERROR_CODE_UNEXPECTED,
        recorded_at=FIXED_TIME,
    )

    assert len(updates["recovery_history"]) == 1
    assert_no_secret(updates)


def test_existing_history_is_resanitized(state):
    state["recovery_history"] = [
        {
            "recorded_at": FIXED_TIME.isoformat(),
            "error_code": ERROR_CODE_UNEXPECTED,
            "message": SECRET_MARKER,
            "raw_payload": SECRET_MARKER,
            "metadata": {"prompt": SECRET_MARKER},
        }
    ]

    updates = record_blocking_failure(
        state,
        message="Failure",
        error_code=ERROR_CODE_UNEXPECTED,
        recorded_at=FIXED_TIME,
    )

    assert len(updates["recovery_history"]) == 2
    assert_no_secret(updates)


def test_recovery_history_is_bounded(state):
    existing = {
        "recorded_at": FIXED_TIME.isoformat(),
        "error_code": ERROR_CODE_UNEXPECTED,
        "message": "An unexpected workflow error occurred.",
    }
    state["recovery_history"] = [
        dict(existing)
        for _ in range(MAX_RECOVERY_HISTORY_ENTRIES + 10)
    ]

    updates = record_blocking_failure(
        state,
        message="Failure",
        error_code=ERROR_CODE_UNEXPECTED,
        recorded_at=FIXED_TIME,
    )

    assert len(updates["recovery_history"]) == (
        MAX_RECOVERY_HISTORY_ENTRIES
    )


# ---------------------------------------------------------------------------
# Retry preparation
# ---------------------------------------------------------------------------


def test_prepare_retry(retry_state):
    before = deepcopy(retry_state)

    updates = prepare_retry(
        retry_state,
        error_step=WorkflowStep.REQUIREMENTS,
        message=SECRET_MARKER,
        recorded_at=FIXED_TIME,
    )

    assert updates["retry_count"] == 1
    assert updates["retry_base_backoff_seconds"] == 2.0
    assert updates["retry_backoff_seconds"] == 2.0
    assert updates["last_retry_at"] == FIXED_TIME.isoformat()
    assert updates["current_error"] is None
    assert updates["error_code"] is None
    assert updates["error_step"] is None
    assert updates["recoverable_error"] is False
    assert retry_state == before
    assert_no_secret(updates)


@pytest.mark.parametrize(
    "updates",
    [
        {"error_code": ERROR_CODE_INVALID_STATE},
        {"recoverable_error": False},
        {"retry_count": 3},
        {"cancel_requested": True},
        {"approval_required": True},
        {"workflow_status": JobStatus.COMPLETED},
    ],
)
def test_prepare_retry_rejects_ineligible_state(retry_state, updates):
    retry_state.update(updates)

    with pytest.raises(ValidationError):
        prepare_retry(retry_state)


def test_prepare_retry_is_deterministic_with_explicit_timestamp(
    retry_state,
):
    first = prepare_retry(retry_state, recorded_at=FIXED_TIME)
    second = prepare_retry(retry_state, recorded_at=FIXED_TIME)

    assert first == second


def test_prepare_retry_rejects_naive_timestamp(retry_state):
    with pytest.raises(ValidationError):
        prepare_retry(
            retry_state,
            recorded_at=datetime(2026, 1, 1),
        )


# ---------------------------------------------------------------------------
# Human review and resume
# ---------------------------------------------------------------------------


def test_prepare_human_review(state):
    before = deepcopy(state)

    updates = prepare_human_review(
        state,
        reason=SECRET_MARKER,
        error_step=WorkflowStep.VALIDATION,
        error_code=ERROR_CODE_VALIDATION_FAILED,
        recorded_at=FIXED_TIME,
    )

    assert updates["approval_required"] is True
    assert updates["approval_status"] == "pending"
    assert updates["review_status"] == "pending_approval"
    assert updates["recoverable_error"] is False
    assert updates["error_code"] == ERROR_CODE_VALIDATION_FAILED
    assert updates["error_step"] == WorkflowStep.VALIDATION
    assert updates["recovery_history"]
    assert state == before
    assert_no_secret(updates)


@pytest.mark.parametrize("reason", ["", "   ", None, 123])
def test_prepare_human_review_rejects_invalid_reason(state, reason):
    with pytest.raises(ValidationError):
        prepare_human_review(
            state,
            reason=reason,
            error_code=ERROR_CODE_VALIDATION_FAILED,
        )


def test_pending_review_prevents_automatic_retry(retry_state):
    updates = prepare_human_review(
        retry_state,
        reason="Review required.",
        recorded_at=FIXED_TIME,
    )
    retry_state.update(updates)

    assert should_retry(retry_state) is False
    assert decide_recovery_action(retry_state) == "human_review"


def test_prepare_resume_after_review(state):
    state.update(
        {
            "approval_required": True,
            "approval_status": "pending",
            "review_status": "pending_approval",
        }
    )
    before = deepcopy(state)

    # The calling boundary must have verified reviewer authorization
    # and the approval decision before invoking this helper.
    updates = prepare_resume_after_review(
        state,
        reviewer_id="user_1",
        comment=SECRET_MARKER,
        recorded_at=FIXED_TIME,
    )

    assert updates["approval_required"] is False
    assert updates["approval_status"] == "approved"
    assert updates["review_status"] == "approved"
    assert updates["approved_by"] == "user_1"
    assert updates["approved_at"] == FIXED_TIME.isoformat()
    assert updates["approval_comment"] is None
    assert updates["current_error"] is None
    assert state == before
    assert_no_secret(updates)


@pytest.mark.parametrize(
    "status",
    [
        JobStatus.CANCELLED,
        JobStatus.COMPLETED,
        JobStatus.PARTIALLY_COMPLETED,
    ],
)
def test_terminal_workflow_cannot_resume(state, status):
    state["workflow_status"] = status

    with pytest.raises(ValidationError):
        prepare_resume_after_review(
            state,
            reviewer_id="user_1",
        )


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------


def test_prepare_cancellation(state):
    before = deepcopy(state)

    updates = prepare_cancellation(
        state,
        cancelled_by="user_1",
        reason=SECRET_MARKER,
        recorded_at=FIXED_TIME,
    )

    assert updates["cancel_requested"] is True
    assert updates["workflow_status"] == JobStatus.CANCELLED
    assert updates["cancelled_by"] == "user_1"
    assert updates["cancelled_at"] == FIXED_TIME.isoformat()
    assert updates["error_code"] == ERROR_CODE_WORKFLOW_CANCELLED
    assert updates["approval_required"] is False
    assert updates["recovery_history"]
    assert state == before
    assert_no_secret(updates)


@pytest.mark.parametrize("reason", ["", "   ", 123])
def test_prepare_cancellation_rejects_invalid_explicit_reason(
    state,
    reason,
):
    with pytest.raises(ValidationError):
        prepare_cancellation(
            state,
            cancelled_by="user_1",
            reason=reason,
        )


def test_prepare_cancellation_allows_omitted_reason(state):
    updates = prepare_cancellation(
        state,
        cancelled_by="user_1",
        recorded_at=FIXED_TIME,
    )

    assert updates["workflow_status"] == JobStatus.CANCELLED
    assert updates["cancellation_reason"]


def test_prepare_cancellation_rejects_empty_actor(state):
    with pytest.raises(ValidationError):
        prepare_cancellation(
            state,
            cancelled_by="",
            reason="No longer needed.",
        )


def test_completed_workflow_cannot_be_cancelled(state):
    state["workflow_status"] = JobStatus.COMPLETED

    with pytest.raises(ValidationError):
        prepare_cancellation(
            state,
            cancelled_by="user_1",
        )


# ---------------------------------------------------------------------------
# Recovery decisions
# ---------------------------------------------------------------------------


def test_decide_recovery_action_retry_then_review(retry_state):
    assert decide_recovery_action(retry_state) == "retry"

    retry_state["retry_count"] = 3

    assert decide_recovery_action(retry_state) == "human_review"


@pytest.mark.parametrize(
    "code",
    [
        ERROR_CODE_AUTHENTICATION,
        ERROR_CODE_AUTHORIZATION,
        ERROR_CODE_INVALID_STATE,
    ],
)
def test_security_and_invalid_state_errors_fail_closed(state, code):
    state.update(
        {
            "error_code": code,
            "recoverable_error": False,
        }
    )

    assert decide_recovery_action(state) == "fail"


def test_other_blocking_failure_requires_review(state):
    state.update(
        {
            "error_code": ERROR_CODE_UNEXPECTED,
            "recoverable_error": False,
        }
    )

    assert decide_recovery_action(state) == "human_review"


def test_explicit_nonrecoverable_flag_prevents_retry(retry_state):
    retry_state["recoverable_error"] = False

    assert decide_recovery_action(retry_state) == "human_review"


def test_decide_recovery_action_cancelled(retry_state):
    retry_state["cancel_requested"] = True

    assert decide_recovery_action(retry_state) == "cancel"


def test_decide_recovery_action_without_error_resumes(state):
    assert decide_recovery_action(state) == "resume"


def test_missing_error_code_with_current_error_requires_review(state):
    state["current_error"] = "Failure recorded without a code"

    assert decide_recovery_action(state) == "human_review"


def test_malformed_error_code_requires_review(state):
    state["error_code"] = {"invalid": "type"}

    assert decide_recovery_action(state) == "human_review"


def test_invalid_state_object_fails_closed():
    assert decide_recovery_action(None) == "fail"