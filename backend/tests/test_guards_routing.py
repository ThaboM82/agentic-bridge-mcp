"""
Routing-guard tests for app.graph.guards.

Covers: cancel-first precedence, retry budgets, exhausted-retry escalation,
guardrail escalation, human-review gating, malformed state, immutability,
fail-closed behaviour, and bounded/non-sensitive logging.
"""

from __future__ import annotations

import copy
import logging

import pytest

from app.core.enums import JobStatus, WorkflowStep
from app.graph.guards import (
    MAX_ROUTE_REASON_CHARS,
    ROUTE_CANCELLED,
    ROUTE_CONTINUE,
    ROUTE_END,
    ROUTE_FAILED,
    ROUTE_HUMAN_REVIEW,
    ROUTE_RETRY,
    _log_route_decision,
    has_blocking_error,
    has_exhausted_retries,
    has_generated_artifacts,
    has_guardrail_block,
    has_requirements,
    has_retrieval_context,
    is_validation_failed,
    is_validation_passed,
    is_workflow_cancelled,
    is_workflow_paused,
    requires_human_approval,
    route_after_design,
    route_after_generation,
    route_after_publication,
    route_after_requirements,
    route_after_retrieval,
    route_after_review,
    route_after_validation,
    route_on_completion,
    route_on_pause,
    route_on_start,
    route_on_workflow_error,
    should_retry,
)

GUARD_LOGGER = "agentic_bridge.graph.guards"

VALID_ROUTES = {
    "continue",
    "retry",
    "human_review",
    "failed",
    "end",
    "cancelled",
    "unknown",
}

ALL_ROUTERS = [
    route_after_retrieval,
    route_after_requirements,
    route_after_design,
    route_after_generation,
    route_after_validation,
    route_after_review,
    route_after_publication,
    route_on_workflow_error,
    route_on_start,
    route_on_pause,
    route_on_completion,
]

# Publication is excluded: once artifacts are published, marking the run
# cancelled would misreport what happened.
CANCEL_FIRST_ROUTERS = [
    router for router in ALL_ROUTERS if router is not route_after_publication
]

# Routers that previously continued or ended silently when a recoverable
# error had used up its retry budget.
EXHAUSTION_ROUTERS = [
    route_after_retrieval,
    route_after_design,
    route_on_start,
    route_after_publication,
]

CANCELLED_OR_END = {ROUTE_CANCELLED, ROUTE_END}

ARTIFACTS = {"a.py": "print('x')"}

RECOVERABLE_EXHAUSTED = {
    "current_error": "boom",
    "recoverable_error": True,
    "retry_count": 3,
}


class ExplodingState(dict):
    """Dict whose reads raise, to prove routers fail closed."""

    def get(self, key, default=None):
        if key == "execution_id":
            return "exec-explode"
        raise RuntimeError("state read failed")


# ---------------------------------------------------------------------------
# Original regression tests (cancel-first, guardrail escalation)
# ---------------------------------------------------------------------------


def test_cancel_beats_reviewer_approval():
    state = {"review_status": "approved", "cancel_requested": True}
    assert route_after_review(state) == ROUTE_CANCELLED


def test_cancelled_workflow_error_is_not_sent_to_review():
    state = {
        "cancel_requested": True,
        "current_error": "boom",
        "recoverable_error": True,
        "retry_count": 3,
    }
    assert route_on_workflow_error(state) == ROUTE_CANCELLED


def test_guardrail_block_routes_to_human_review():
    state = {"generated_code_files": ARTIFACTS, "guardrail_blocked": True}
    assert route_after_generation(state) == ROUTE_HUMAN_REVIEW


# ---------------------------------------------------------------------------
# Cancellation detection
# ---------------------------------------------------------------------------


class TestCancellationDetection:
    @pytest.mark.parametrize(
        "value",
        [True, "true", "TRUE", "1", "yes", " y ", 1, ["pending"]],
    )
    def test_truthy_cancel_flags(self, value):
        assert is_workflow_cancelled({"cancel_requested": value}) is True

    @pytest.mark.parametrize(
        "value",
        [False, "false", "0", "no", "", 0, None, []],
    )
    def test_falsy_cancel_flags(self, value):
        assert is_workflow_cancelled({"cancel_requested": value}) is False

    def test_cancelled_workflow_status_enum(self):
        state = {"workflow_status": JobStatus.CANCELLED}
        assert is_workflow_cancelled(state) is True

    def test_cancelled_status_string_with_whitespace(self):
        state = {"status": f"  {JobStatus.CANCELLED.value}  "}
        assert is_workflow_cancelled(state) is True

    def test_other_status_is_not_cancelled(self):
        assert is_workflow_cancelled({"workflow_status": JobStatus.COMPLETED}) is False

    def test_empty_state_is_not_cancelled(self):
        assert is_workflow_cancelled({}) is False

    @pytest.mark.parametrize("state", [None, [], "state", 42])
    def test_non_dict_state_is_not_cancelled(self, state):
        assert is_workflow_cancelled(state) is False


# ---------------------------------------------------------------------------
# Retry budget
# ---------------------------------------------------------------------------


class TestShouldRetry:
    def test_recoverable_without_error_key_relies_on_flag(self):
        assert should_retry({"recoverable_error": True}) is True

    def test_empty_error_and_no_prior_retries_has_nothing_to_retry(self):
        state = {"recoverable_error": True, "current_error": ""}
        assert should_retry(state) is False

    def test_empty_error_with_prior_retries_uses_budget(self):
        state = {
            "recoverable_error": True,
            "current_error": "",
            "retry_count": 1,
        }
        assert should_retry(state) is True

    def test_default_budget_is_three(self):
        assert should_retry({"recoverable_error": True, "retry_count": 2}) is True
        assert should_retry({"recoverable_error": True, "retry_count": 3}) is False

    def test_custom_budget(self):
        state = {"recoverable_error": True, "retry_count": 2, "max_retries": 5}
        assert should_retry(state) is True

    def test_zero_budget_never_retries(self):
        state = {"recoverable_error": True, "max_retries": 0}
        assert should_retry(state) is False

    def test_non_recoverable_never_retries(self):
        state = {"recoverable_error": False, "current_error": "x"}
        assert should_retry(state) is False

    def test_cancelled_never_retries(self):
        state = {"recoverable_error": True, "cancel_requested": True}
        assert should_retry(state) is False

    def test_string_retry_count_is_ignored(self):
        state = {"recoverable_error": True, "retry_count": "99"}
        assert should_retry(state) is True

    def test_boolean_max_retries_falls_back_to_default(self):
        under = {"recoverable_error": True, "retry_count": 2, "max_retries": True}
        over = {"recoverable_error": True, "retry_count": 3, "max_retries": True}
        assert should_retry(under) is True
        assert should_retry(over) is False

    def test_boolean_retry_count_is_treated_as_zero(self):
        state = {"recoverable_error": True, "retry_count": True, "max_retries": 1}
        assert should_retry(state) is True

    def test_none_state_does_not_retry(self):
        assert should_retry(None) is False


# ---------------------------------------------------------------------------
# State predicates
# ---------------------------------------------------------------------------


class TestStatePredicates:
    @pytest.mark.parametrize(
        ("state", "expected"),
        [
            ({"current_error": "x"}, True),
            ({"current_error": "x", "recoverable_error": True}, False),
            ({"current_error": "", "recoverable_error": False}, False),
            ({}, False),
        ],
    )
    def test_has_blocking_error(self, state, expected):
        assert has_blocking_error(state) is expected

    @pytest.mark.parametrize(
        ("state", "expected"),
        [
            ({"approval_required": True}, True),
            ({"review_status": "pending_approval"}, True),
            ({"review_status": " Pending_Approval "}, True),
            ({"approval_required": "no"}, False),
            ({"review_status": "approved"}, False),
            ({}, False),
        ],
    )
    def test_requires_human_approval(self, state, expected):
        assert requires_human_approval(state) is expected

    @pytest.mark.parametrize(
        ("state", "expected"),
        [
            ({"validation_outcome": "passed"}, True),
            ({"validation_outcome": "warning"}, True),
            ({"validation_status": JobStatus.COMPLETED}, True),
            ({"validation_outcome": "failed"}, False),
            ({}, False),
        ],
    )
    def test_is_validation_passed(self, state, expected):
        assert is_validation_passed(state) is expected

    @pytest.mark.parametrize(
        ("state", "expected"),
        [
            ({"validation_outcome": "failed"}, True),
            ({"validation_status": JobStatus.FAILED}, True),
            ({"validation_outcome": "passed"}, False),
            ({}, False),
        ],
    )
    def test_is_validation_failed(self, state, expected):
        assert is_validation_failed(state) is expected

    @pytest.mark.parametrize(
        ("state", "expected"),
        [
            ({"generated_code_files": ARTIFACTS}, True),
            ({"generated_code_files": {}}, False),
            ({"generated_code_files": ["a.py"]}, False),
            ({"generated_code_files": None}, False),
            ({}, False),
        ],
    )
    def test_has_generated_artifacts(self, state, expected):
        assert has_generated_artifacts(state) is expected

    @pytest.mark.parametrize(
        ("state", "expected"),
        [
            ({"retrieval_matches": [{"id": 1}]}, True),
            ({"retrieval_matches": []}, False),
            ({"retrieval_matches": "text"}, False),
            ({}, False),
        ],
    )
    def test_has_retrieval_context(self, state, expected):
        assert has_retrieval_context(state) is expected

    @pytest.mark.parametrize(
        ("state", "expected"),
        [
            ({"extracted_requirements": ["req"]}, True),
            ({"extracted_requirements": []}, False),
            ({"extracted_requirements": "a requirement"}, False),
            ({}, False),
        ],
    )
    def test_has_requirements(self, state, expected):
        assert has_requirements(state) is expected

    @pytest.mark.parametrize(
        ("state", "expected"),
        [
            ({"guardrail_blocked": True}, True),
            ({"guardrail_blocked": "true"}, True),
            ({"guardrail_blocked": False}, False),
            ({"guardrail_blocked": "false"}, False),
            ({}, False),
        ],
    )
    def test_has_guardrail_block(self, state, expected):
        assert has_guardrail_block(state) is expected

    @pytest.mark.parametrize(
        ("state", "expected"),
        [
            ({"pause_requested": True}, True),
            ({"pause_requested": "yes"}, True),
            ({"pause_requested": "no"}, False),
            ({}, False),
        ],
    )
    def test_is_workflow_paused(self, state, expected):
        assert is_workflow_paused(state) is expected


# ---------------------------------------------------------------------------
# Exhausted retries
# ---------------------------------------------------------------------------


class TestHasExhaustedRetries:
    def test_true_when_budget_is_spent(self):
        assert has_exhausted_retries(dict(RECOVERABLE_EXHAUSTED)) is True

    def test_true_with_custom_budget(self):
        state = {
            "current_error": "boom",
            "recoverable_error": True,
            "retry_count": 1,
            "max_retries": 1,
        }
        assert has_exhausted_retries(state) is True

    def test_false_when_retries_remain(self):
        state = {"current_error": "boom", "recoverable_error": True, "retry_count": 0}
        assert has_exhausted_retries(state) is False

    def test_false_without_a_recorded_error(self):
        state = {"recoverable_error": True, "retry_count": 3}
        assert has_exhausted_retries(state) is False

    def test_false_for_empty_error_text(self):
        state = {"current_error": "", "recoverable_error": True, "retry_count": 3}
        assert has_exhausted_retries(state) is False

    def test_false_for_non_recoverable_error(self):
        assert has_exhausted_retries({"current_error": "boom"}) is False

    def test_false_for_empty_state(self):
        assert has_exhausted_retries({}) is False

    def test_false_for_non_dict_state(self):
        assert has_exhausted_retries(None) is False

    def test_cancelled_state_still_reports_the_exhausted_error(self):
        state = {**RECOVERABLE_EXHAUSTED, "cancel_requested": True}
        assert has_exhausted_retries(state) is True


class TestExhaustedRetriesEscalate:
    @pytest.mark.parametrize("router", EXHAUSTION_ROUTERS)
    def test_exhausted_retries_escalate_to_human_review(self, router):
        assert router(dict(RECOVERABLE_EXHAUSTED)) == ROUTE_HUMAN_REVIEW

    @pytest.mark.parametrize("router", EXHAUSTION_ROUTERS)
    def test_retries_remaining_still_retry(self, router):
        state = {"current_error": "boom", "recoverable_error": True, "retry_count": 0}
        assert router(state) == ROUTE_RETRY

    @pytest.mark.parametrize("router", EXHAUSTION_ROUTERS)
    def test_custom_budget_exhausted_escalates(self, router):
        state = {
            "current_error": "boom",
            "recoverable_error": True,
            "retry_count": 1,
            "max_retries": 1,
        }
        assert router(state) == ROUTE_HUMAN_REVIEW

    @pytest.mark.parametrize("router", EXHAUSTION_ROUTERS)
    def test_non_recoverable_error_still_fails(self, router):
        assert router({"current_error": "boom"}) == ROUTE_FAILED

    def test_requirements_escalate_even_with_requirements_present(self):
        state = {**RECOVERABLE_EXHAUSTED, "extracted_requirements": ["Login form"]}
        assert route_after_requirements(state) == ROUTE_HUMAN_REVIEW

    def test_requirements_escalate_when_none_were_extracted(self):
        assert route_after_requirements(dict(RECOVERABLE_EXHAUSTED)) == ROUTE_HUMAN_REVIEW

    def test_generation_escalates_even_with_artifacts_present(self):
        state = {**RECOVERABLE_EXHAUSTED, "generated_code_files": ARTIFACTS}
        assert route_after_generation(state) == ROUTE_HUMAN_REVIEW

    def test_generation_escalates_when_no_artifacts(self):
        assert route_after_generation(dict(RECOVERABLE_EXHAUSTED)) == ROUTE_HUMAN_REVIEW

    def test_publication_error_escalates_even_if_cancel_requested(self):
        # Publication ignores cancellation; a real failure must not end silently.
        state = {**RECOVERABLE_EXHAUSTED, "cancel_requested": True}
        assert route_after_publication(state) == ROUTE_HUMAN_REVIEW

    @pytest.mark.parametrize(
        "router",
        [route_after_retrieval, route_after_design, route_on_start],
    )
    def test_cancel_still_beats_exhausted_retries(self, router):
        state = {**RECOVERABLE_EXHAUSTED, "cancel_requested": True}
        assert router(state) in CANCELLED_OR_END

    def test_recoverable_flag_without_error_does_not_escalate(self):
        state = {"recoverable_error": True, "retry_count": 3}
        assert route_after_design(state) == ROUTE_CONTINUE


# ---------------------------------------------------------------------------
# Cancellation precedence across routers
# ---------------------------------------------------------------------------


class TestCancellationPrecedence:
    @pytest.mark.parametrize("router", ALL_ROUTERS)
    def test_cancelled_state_never_proceeds(self, router):
        state = {"cancel_requested": True}
        assert router(state) in CANCELLED_OR_END

    @pytest.mark.parametrize("router", CANCEL_FIRST_ROUTERS)
    def test_cancel_beats_blocking_error(self, router):
        state = {
            "cancel_requested": True,
            "current_error": "boom",
            "recoverable_error": False,
        }
        assert router(state) in CANCELLED_OR_END

    @pytest.mark.parametrize("router", CANCEL_FIRST_ROUTERS)
    def test_cancel_beats_recoverable_error_with_retries_left(self, router):
        state = {
            "cancel_requested": True,
            "current_error": "boom",
            "recoverable_error": True,
            "retry_count": 0,
        }
        assert router(state) in CANCELLED_OR_END

    @pytest.mark.parametrize(
        "review_status",
        [
            "approved",
            "changes_requested",
            "rejected",
            "pending_approval",
            None,
        ],
    )
    def test_cancel_beats_every_review_status(self, review_status):
        state = {"review_status": review_status, "cancel_requested": True}
        assert route_after_review(state) == ROUTE_CANCELLED

    def test_cancelled_workflow_status_blocks_approval(self):
        state = {
            "review_status": "approved",
            "workflow_status": JobStatus.CANCELLED,
        }
        assert route_after_review(state) == ROUTE_CANCELLED

    @pytest.mark.parametrize("value", [False, "false", 0, None])
    def test_false_cancel_flag_does_not_block_approval(self, value):
        state = {"review_status": "approved", "cancel_requested": value}
        assert route_after_review(state) == ROUTE_CONTINUE

    def test_cancel_beats_guardrail_block(self):
        state = {
            "generated_code_files": ARTIFACTS,
            "guardrail_blocked": True,
            "cancel_requested": True,
        }
        assert route_after_generation(state) == ROUTE_END

    def test_cancelled_state_with_artifacts_does_not_continue(self):
        state = {"generated_code_files": ARTIFACTS, "cancel_requested": True}
        assert route_after_generation(state) == ROUTE_END

    def test_publication_with_no_error_ends(self):
        assert route_after_publication({}) == ROUTE_END


# ---------------------------------------------------------------------------
# route_after_review
# ---------------------------------------------------------------------------


class TestRouteAfterReview:
    @pytest.mark.parametrize(
        ("review_status", "expected"),
        [
            ("approved", ROUTE_CONTINUE),
            (" APPROVED ", ROUTE_CONTINUE),
            ("changes_requested", ROUTE_RETRY),
            ("rejected", ROUTE_FAILED),
            ("pending_approval", ROUTE_HUMAN_REVIEW),
            ("banana", ROUTE_HUMAN_REVIEW),
            ("", ROUTE_HUMAN_REVIEW),
            (None, ROUTE_HUMAN_REVIEW),
            (5, ROUTE_HUMAN_REVIEW),
        ],
    )
    def test_review_status_mapping(self, review_status, expected):
        assert route_after_review({"review_status": review_status}) == expected

    def test_missing_review_status_waits_for_human(self):
        assert route_after_review({}) == ROUTE_HUMAN_REVIEW


# ---------------------------------------------------------------------------
# route_on_workflow_error
# ---------------------------------------------------------------------------


class TestRouteOnWorkflowError:
    def test_recoverable_with_budget_retries(self):
        state = {"current_error": "boom", "recoverable_error": True}
        assert route_on_workflow_error(state) == ROUTE_RETRY

    def test_recoverable_exhausted_goes_to_human_review(self):
        assert route_on_workflow_error(dict(RECOVERABLE_EXHAUSTED)) == ROUTE_HUMAN_REVIEW

    def test_non_recoverable_fails(self):
        state = {"current_error": "boom", "recoverable_error": False}
        assert route_on_workflow_error(state) == ROUTE_FAILED

    def test_error_without_recoverable_flag_fails(self):
        assert route_on_workflow_error({"current_error": "boom"}) == ROUTE_FAILED

    def test_custom_budget_exhausted(self):
        state = {
            "current_error": "boom",
            "recoverable_error": True,
            "retry_count": 1,
            "max_retries": 1,
        }
        assert route_on_workflow_error(state) == ROUTE_HUMAN_REVIEW

    def test_empty_state_defaults_to_human_review(self):
        assert route_on_workflow_error({}) == ROUTE_HUMAN_REVIEW


# ---------------------------------------------------------------------------
# route_after_generation
# ---------------------------------------------------------------------------


class TestRouteAfterGeneration:
    def test_artifacts_continue(self):
        assert route_after_generation({"generated_code_files": ARTIFACTS}) == ROUTE_CONTINUE

    def test_no_artifacts_go_to_human_review(self):
        assert route_after_generation({}) == ROUTE_HUMAN_REVIEW

    def test_non_dict_artifacts_go_to_human_review(self):
        state = {"generated_code_files": ["a.py"]}
        assert route_after_generation(state) == ROUTE_HUMAN_REVIEW

    def test_blocking_error_beats_guardrail(self):
        state = {
            "generated_code_files": ARTIFACTS,
            "guardrail_blocked": True,
            "current_error": "boom",
        }
        assert route_after_generation(state) == ROUTE_FAILED

    def test_guardrail_beats_retry(self):
        state = {
            "generated_code_files": ARTIFACTS,
            "guardrail_blocked": True,
            "current_error": "boom",
            "recoverable_error": True,
            "retry_count": 0,
        }
        assert route_after_generation(state) == ROUTE_HUMAN_REVIEW

    def test_recoverable_error_retries(self):
        state = {
            "generated_code_files": ARTIFACTS,
            "current_error": "boom",
            "recoverable_error": True,
        }
        assert route_after_generation(state) == ROUTE_RETRY

    @pytest.mark.parametrize("value", [False, "false", 0, None])
    def test_false_guardrail_flag_continues(self, value):
        state = {"generated_code_files": ARTIFACTS, "guardrail_blocked": value}
        assert route_after_generation(state) == ROUTE_CONTINUE

    @pytest.mark.parametrize("value", [True, "true", "yes", 1])
    def test_truthy_guardrail_flag_escalates(self, value):
        state = {"generated_code_files": ARTIFACTS, "guardrail_blocked": value}
        assert route_after_generation(state) == ROUTE_HUMAN_REVIEW


# ---------------------------------------------------------------------------
# route_after_validation
# ---------------------------------------------------------------------------


class TestRouteAfterValidation:
    def test_cancelled(self):
        assert route_after_validation({"cancel_requested": True}) == ROUTE_CANCELLED

    def test_blocking_error_fails(self):
        assert route_after_validation({"current_error": "boom"}) == ROUTE_FAILED

    def test_recoverable_failure_retries(self):
        state = {"validation_outcome": "failed", "recoverable_error": True}
        assert route_after_validation(state) == ROUTE_RETRY

    def test_recoverable_failure_exhausted_goes_to_human_review(self):
        state = {
            "validation_outcome": "failed",
            "recoverable_error": True,
            "retry_count": 3,
        }
        assert route_after_validation(state) == ROUTE_HUMAN_REVIEW

    def test_non_recoverable_failure_fails(self):
        assert route_after_validation({"validation_outcome": "failed"}) == ROUTE_FAILED

    def test_failed_status_enum_fails(self):
        state = {"validation_status": JobStatus.FAILED}
        assert route_after_validation(state) == ROUTE_FAILED

    def test_failure_wins_over_conflicting_pass_signal(self):
        state = {
            "validation_outcome": "failed",
            "validation_status": JobStatus.COMPLETED,
        }
        assert route_after_validation(state) == ROUTE_FAILED

    @pytest.mark.parametrize("outcome", ["passed", "warning"])
    def test_passing_validation_still_needs_human_approval(self, outcome):
        state = {"validation_outcome": outcome}
        assert route_after_validation(state) == ROUTE_HUMAN_REVIEW

    def test_completed_status_needs_human_approval(self):
        state = {"validation_status": JobStatus.COMPLETED}
        assert route_after_validation(state) == ROUTE_HUMAN_REVIEW

    def test_inconclusive_validation_goes_to_human_review(self):
        assert route_after_validation({}) == ROUTE_HUMAN_REVIEW

    @pytest.mark.parametrize("outcome", ["passed", "warning", None])
    def test_validation_never_continues_automatically(self, outcome):
        state = {"validation_outcome": outcome}
        assert route_after_validation(state) != ROUTE_CONTINUE


# ---------------------------------------------------------------------------
# route_after_requirements
# ---------------------------------------------------------------------------


class TestRouteAfterRequirements:
    def test_requirements_present_continue(self):
        state = {"extracted_requirements": ["Login form"]}
        assert route_after_requirements(state) == ROUTE_CONTINUE

    def test_no_requirements_go_to_human_review(self):
        assert route_after_requirements({}) == ROUTE_HUMAN_REVIEW

    def test_string_requirements_are_not_usable(self):
        state = {"extracted_requirements": "Login form"}
        assert route_after_requirements(state) == ROUTE_HUMAN_REVIEW

    def test_blocking_error_fails(self):
        state = {"extracted_requirements": ["x"], "current_error": "boom"}
        assert route_after_requirements(state) == ROUTE_FAILED

    def test_recoverable_error_retries(self):
        state = {
            "extracted_requirements": ["x"],
            "current_error": "boom",
            "recoverable_error": True,
        }
        assert route_after_requirements(state) == ROUTE_RETRY


# ---------------------------------------------------------------------------
# Start, pause, completion, and the remaining step routers
# ---------------------------------------------------------------------------


class TestStartPauseCompletion:
    def test_start_continues(self):
        assert route_on_start({}) == ROUTE_CONTINUE

    def test_start_with_blocking_error_fails(self):
        assert route_on_start({"current_error": "boom"}) == ROUTE_FAILED

    def test_start_with_recoverable_error_retries(self):
        state = {"current_error": "boom", "recoverable_error": True}
        assert route_on_start(state) == ROUTE_RETRY

    def test_start_cancelled_ends(self):
        assert route_on_start({"cancel_requested": True}) == ROUTE_END

    def test_pause_ends(self):
        assert route_on_pause({"pause_requested": True}) == ROUTE_END

    def test_cancel_during_pause_check_ends(self):
        assert route_on_pause({"cancel_requested": True}) == ROUTE_END

    def test_no_pause_continues(self):
        assert route_on_pause({"pause_requested": "no"}) == ROUTE_CONTINUE

    def test_completed_step_ends(self):
        state = {"current_step": WorkflowStep.COMPLETED}
        assert route_on_completion(state) == ROUTE_END

    def test_completed_step_as_string_ends(self):
        state = {"current_step": f" {WorkflowStep.COMPLETED.value} "}
        assert route_on_completion(state) == ROUTE_END

    def test_incomplete_workflow_continues(self):
        assert route_on_completion({}) == ROUTE_CONTINUE

    def test_completed_with_blocking_error_fails(self):
        state = {
            "current_step": WorkflowStep.COMPLETED,
            "current_error": "boom",
        }
        assert route_on_completion(state) == ROUTE_FAILED

    def test_retrieval_continues_without_context(self):
        assert route_after_retrieval({}) == ROUTE_CONTINUE

    def test_retrieval_recoverable_error_retries(self):
        state = {"current_error": "boom", "recoverable_error": True}
        assert route_after_retrieval(state) == ROUTE_RETRY

    def test_design_blocking_error_fails(self):
        assert route_after_design({"current_error": "boom"}) == ROUTE_FAILED

    def test_publication_blocking_error_fails(self):
        assert route_after_publication({"current_error": "boom"}) == ROUTE_FAILED

    def test_publication_recoverable_error_retries(self):
        state = {"current_error": "boom", "recoverable_error": True}
        assert route_after_publication(state) == ROUTE_RETRY


# ---------------------------------------------------------------------------
# Malformed state, immutability, fail-closed behaviour
# ---------------------------------------------------------------------------


class TestRobustness:
    @pytest.mark.parametrize("router", ALL_ROUTERS)
    @pytest.mark.parametrize("state", [None, [], "state", 42])
    def test_non_dict_state_returns_a_valid_route(self, router, state):
        assert router(state) in VALID_ROUTES

    @pytest.mark.parametrize("router", ALL_ROUTERS)
    def test_empty_state_returns_a_valid_route(self, router):
        assert router({}) in VALID_ROUTES

    @pytest.mark.parametrize("router", ALL_ROUTERS)
    def test_routers_do_not_mutate_state(self, router):
        state = {
            "execution_id": "exec-1",
            "current_error": "boom",
            "recoverable_error": True,
            "retry_count": 1,
            "max_retries": 3,
            "review_status": "approved",
            "generated_code_files": dict(ARTIFACTS),
            "extracted_requirements": ["req"],
            "guardrail_blocked": False,
        }
        snapshot = copy.deepcopy(state)

        router(state)

        assert state == snapshot

    @pytest.mark.parametrize("router", ALL_ROUTERS)
    def test_exhausted_state_is_not_mutated(self, router):
        state = {"execution_id": "exec-2", **RECOVERABLE_EXHAUSTED}
        snapshot = copy.deepcopy(state)

        router(state)

        assert state == snapshot

    @pytest.mark.parametrize("router", ALL_ROUTERS)
    def test_unreadable_state_fails_closed(self, router):
        assert router(ExplodingState()) == ROUTE_FAILED

    @pytest.mark.parametrize("router", ALL_ROUTERS)
    def test_routers_are_deterministic(self, router):
        state = {"current_error": "boom", "recoverable_error": True}
        assert router(state) == router(dict(state))


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


class TestLogging:
    def test_route_decision_is_logged_with_execution_id(self, caplog):
        caplog.set_level(logging.INFO, logger=GUARD_LOGGER)

        route_after_review({"execution_id": "exec-42", "review_status": "approved"})

        records = [
            record
            for record in caplog.records
            if record.getMessage() == "workflow_route_selected"
        ]
        assert len(records) == 1
        assert records[0].route == ROUTE_CONTINUE
        assert records[0].execution_id == "exec-42"

    def test_cancelled_review_is_logged_as_cancelled(self, caplog):
        caplog.set_level(logging.INFO, logger=GUARD_LOGGER)

        route_after_review(
            {
                "execution_id": "exec-43",
                "review_status": "approved",
                "cancel_requested": True,
            }
        )

        record = next(
            record
            for record in caplog.records
            if record.getMessage() == "workflow_route_selected"
        )
        assert record.route == ROUTE_CANCELLED

    def test_exhausted_retry_escalation_is_logged(self, caplog):
        caplog.set_level(logging.INFO, logger=GUARD_LOGGER)

        route_after_design({"execution_id": "exec-46", **RECOVERABLE_EXHAUSTED})

        record = next(
            record
            for record in caplog.records
            if record.getMessage() == "workflow_route_selected"
        )
        assert record.route == ROUTE_HUMAN_REVIEW
        assert "exhausted" in record.reason

    def test_reason_is_truncated(self, caplog):
        caplog.set_level(logging.INFO, logger=GUARD_LOGGER)

        _log_route_decision(
            execution_id="exec-44",
            route=ROUTE_CONTINUE,
            reason="x" * (MAX_ROUTE_REASON_CHARS * 3),
        )

        record = next(
            record
            for record in caplog.records
            if record.getMessage() == "workflow_route_selected"
        )
        assert len(record.reason) == MAX_ROUTE_REASON_CHARS

    @pytest.mark.parametrize("router", ALL_ROUTERS)
    def test_logs_never_contain_state_content(self, router, caplog):
        caplog.set_level(logging.DEBUG, logger=GUARD_LOGGER)
        secret = "SECRET-TOKEN-123"
        state = {
            "execution_id": "exec-45",
            "current_error": secret,
            "recoverable_error": True,
            "generated_code_files": {"a.py": secret},
            "extracted_requirements": [secret],
        }

        router(state)

        for record in caplog.records:
            assert secret not in str(record.__dict__)

    @pytest.mark.parametrize("router", ALL_ROUTERS)
    def test_exhausted_logs_never_contain_state_content(self, router, caplog):
        caplog.set_level(logging.DEBUG, logger=GUARD_LOGGER)
        secret = "SECRET-TOKEN-456"
        state = {
            "execution_id": "exec-47",
            "current_error": secret,
            "recoverable_error": True,
            "retry_count": 3,
        }

        router(state)

        for record in caplog.records:
            assert secret not in str(record.__dict__)

    def test_fail_closed_path_logs_the_exception(self, caplog):
        caplog.set_level(logging.ERROR, logger=GUARD_LOGGER)

        route_after_review(ExplodingState())

        assert any(
            record.getMessage() == "workflow_route_after_review_failed"
            for record in caplog.records
        )