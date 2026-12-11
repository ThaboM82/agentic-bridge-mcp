"""Characterization tests for the live routers in app.graph.routing."""
from __future__ import annotations

import pytest

from app.core.enums import JobStatus, WorkflowStep
from app.graph import recovery
from app.graph import routing as r

ROUTERS = [
    r.route_on_start,
    r.route_after_retrieval,
    r.route_after_requirements,
    r.route_after_design,
    r.route_after_generation,
    r.route_after_validation,
    r.route_after_review,
    r.route_after_publication,
]

NODE_ROUTERS = [
    r.route_after_retrieval,
    r.route_after_requirements,
    r.route_after_design,
    r.route_after_generation,
]

TIMEOUT = recovery.ERROR_CODE_PROVIDER_TIMEOUT


def _retryable(**extra):
    state = {
        "current_error": "provider timed out",
        "error_code": TIMEOUT,
        "recoverable_error": True,
        "retry_count": 0,
        "max_retries": 3,
    }
    state.update(extra)
    return state


@pytest.mark.parametrize("router", ROUTERS)
@pytest.mark.parametrize("bad", [None, [], "x", 0])
def test_non_dict_state_fails_closed(router, bad):
    assert router(bad) == r.ROUTE_FAILED


@pytest.mark.parametrize("router", ROUTERS)
def test_cancel_beats_approval_and_errors(router):
    state = {
        "cancel_requested": True,
        "review_status": "approved",
        "approval_status": "approved",
        "current_error": "boom",
        "recoverable_error": True,
    }
    assert router(state) == r.ROUTE_CANCELLED


@pytest.mark.parametrize("router", ROUTERS)
def test_rejection_beats_conflicting_approval(router):
    state = {"review_status": "rejected", "approval_status": "approved"}
    assert router(state) == r.ROUTE_FAILED


@pytest.mark.parametrize("router", ROUTERS)
def test_unknown_workflow_status_fails_closed(router):
    assert router({"workflow_status": "not-a-status"}) == r.ROUTE_FAILED


@pytest.mark.parametrize("router", ROUTERS)
def test_pause_blocks_forward_progress(router):
    assert router({"pause_requested": True}) == r.ROUTE_AWAITING_REVIEW


def test_paused_run_is_not_published_even_if_approved():
    state = {"pause_requested": True, "review_status": "approved"}
    assert r.route_after_review(state) == r.ROUTE_AWAITING_REVIEW


def test_start_requires_identifiers_and_brief():
    partial = {"execution_id": "e", "brief_id": "b"}
    full = {**partial, "raw_brief_text": "build a thing"}
    assert r.route_on_start(partial) == r.ROUTE_FAILED
    assert r.route_on_start(full) == r.ROUTE_RETRIEVE_CONTEXT


@pytest.mark.parametrize("router", NODE_ROUTERS)
def test_recoverable_error_with_budget_retries(router):
    assert router(_retryable()) == r.ROUTE_RETRY


@pytest.mark.parametrize("router", NODE_ROUTERS)
@pytest.mark.parametrize(
    "budget",
    [
        {"retry_count": 3, "max_retries": 3},
        {"retry_count": 5, "max_retries": 3},
        {"max_retries": None},
        {"retry_count": None},
    ],
)
def test_exhausted_or_invalid_budget_escalates_to_review(router, budget):
    assert router(_retryable(**budget)) == r.ROUTE_REVIEW


def test_recovery_decisions_match_budget():
    assert recovery.decide_recovery_action(_retryable()) == "retry"
    assert (
        recovery.decide_recovery_action(_retryable(retry_count=3))
        == "human_review"
    )
    assert (
        recovery.decide_recovery_action(_retryable(cancel_requested=True))
        == "cancel"
    )


def test_changes_requested_retries_then_returns_to_review():
    base = {"review_status": "changes_requested", "max_retries": 3}
    assert r.route_after_review({**base, "retry_count": 0}) == r.ROUTE_RETRY
    assert r.route_after_review({**base, "retry_count": 3}) == r.ROUTE_REVIEW


def test_malformed_error_value_fails_closed():
    assert r.route_after_retrieval({"current_error": {"a": 1}}) == r.ROUTE_FAILED


@pytest.mark.parametrize(
    "state",
    [
        {},
        {"current_error": "x"},
        {"current_error": ""},
        {"current_error": "   "},
        {"error_code": "x"},
        {"error_code": ""},
        {"error_code": 5},
    ],
)
def test_routing_never_misses_an_error_recovery_sees(state):
    if recovery.has_error(state):
        assert r._has_error(state) or not str(
            state.get("current_error") or state.get("error_code") or ""
        ).strip()


@pytest.mark.parametrize(
    "state",
    [
        {},
        {"cancel_requested": True},
        {"workflow_status": JobStatus.CANCELLED.value},
        {"current_step": WorkflowStep.CANCELLED.value},
    ],
)
def test_routing_never_misses_a_cancel_recovery_sees(state):
    if recovery.is_cancel_requested(state):
        assert r.is_cancelled(state)
