"""LangGraph conditional routing for the AgenticBridge workflow.



Routing functions map workflow state to stable conditional-edge names.

They are synchronous, do not mutate state, and perform no logging,

provider calls, database operations, or generated-code execution.



Security and reliability rules:

- Treat workflow state as untrusted input.

- Return only known routes.

- Cancellation takes precedence over normal execution.

- Completed and failed workflow statuses prevent forward execution.

- Retry routes must respect recovery policy and retry budgets.

- Missing approval must never imply approval.

- Incomplete publication must not trigger an automatic repeat.



Integration requirements:

- `awaiting_review` is the existing waiting route. For publication in

  progress, the graph must use it as a wait/interrupt boundary rather

  than automatically treating it as a new approval request.

- The calling boundary must authenticate reviewers and validate approval.

- Workflow nodes and the retry handler must enforce their own execution

  preconditions; routing is not an authorization boundary.

"""



from __future__ import annotations



import math

from typing import Any, Final, Literal

from app.core.enums import JobStatus, WorkflowStep
from app.graph.recovery import (
    decide_recovery_action,
    ERROR_CODE_VALIDATION_FAILED,
    get_retry_policy,
    normalize_error_code,
    should_retry,
)

# ---------------------------------------------------------------------------

# Stable route names

# ---------------------------------------------------------------------------



RouteName = Literal[
    "retrieve_context",
    "extract_requirements",
    "generate_design",
    "generate_code",
    "validate_output",
    "review",
    "publish",
    "retry",
    "failed",
    "completed",
    "cancelled",
    "awaiting_review",
    "paused",
    "unknown",
]



ROUTE_RETRIEVE_CONTEXT: RouteName = "retrieve_context"

ROUTE_EXTRACT_REQUIREMENTS: RouteName = "extract_requirements"

ROUTE_GENERATE_DESIGN: RouteName = "generate_design"

ROUTE_GENERATE_CODE: RouteName = "generate_code"

ROUTE_VALIDATE_OUTPUT: RouteName = "validate_output"

ROUTE_REVIEW: RouteName = "review"

ROUTE_PUBLISH: RouteName = "publish"

ROUTE_RETRY: RouteName = "retry"

ROUTE_FAILED: RouteName = "failed"

ROUTE_COMPLETED: RouteName = "completed"

ROUTE_CANCELLED: RouteName = "cancelled"

ROUTE_AWAITING_REVIEW: RouteName = "awaiting_review"

ROUTE_PAUSED: RouteName = "paused"

ROUTE_UNKNOWN: RouteName = "unknown"



# Compatibility aliases for callers that still use the previous names.

ROUTE_HUMAN_REVIEW: RouteName = ROUTE_REVIEW

ROUTE_PUBLISH_ARTIFACTS: RouteName = ROUTE_PUBLISH



# START is a registry alias for the first executable route, not a new node.

ROUTE_START: RouteName = ROUTE_RETRIEVE_CONTEXT



# Retained for compatibility; routing performs no logging.

MAX_ROUTE_REASON_CHARS = 500



# ---------------------------------------------------------------------------

# Safe state helpers

# ---------------------------------------------------------------------------



def _safe_get(
    state: dict[str, Any],
    key: str,
    default: Any = None,
) -> Any:
    """Read state without coercing malformed objects."""

    if not isinstance(state, dict):
        return default


    return state.get(key, default)



def _is_truthy(value: Any) -> bool:
    """Recognize explicit boolean-like values."""

    if isinstance(value, bool):
        return value


    if isinstance(value, str):
        return value.strip().lower() in {
            "true",
            "1",
            "yes",
            "y",
        }


    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return False


        return value > 0


    return False



def _normalize_step(value: Any) -> str | None:
    """Normalize only recognized workflow steps."""

    if isinstance(value, WorkflowStep):
        return value.value


    if not isinstance(value, str):
        return None


    try:
        return WorkflowStep(value.strip().lower()).value
    except ValueError:
        return None



def _normalize_status(value: Any) -> str | None:
    """Normalize a bounded status-like string."""

    if not isinstance(value, str):
        return None


    normalized = value.strip().lower()


    if not normalized or len(normalized) > 100:
        return None


    return normalized



def _has_text(value: Any) -> bool:
    """Return whether a value is a non-empty string."""

    return isinstance(value, str) and bool(value.strip())



def _has_error(state: dict[str, Any]) -> bool:
    """Recognize recorded errors, including malformed non-empty values."""

    for field in ("current_error", "error_code"):
        value = _safe_get(state, field)


        if value is None:
            continue


        if isinstance(value, str):
            if value.strip():
                return True
        else:
            return True


    return False



# ---------------------------------------------------------------------------

# Shared routing predicates

# ---------------------------------------------------------------------------



def is_cancelled(state: dict[str, Any]) -> bool:
    """Return whether cancellation was requested or completed."""

    return (
        _is_truthy(_safe_get(state, "cancel_requested"))
        or _normalize_status(
            _safe_get(state, "workflow_status")
        )
        == JobStatus.CANCELLED.value
        or _normalize_step(
            _safe_get(state, "current_step")
        )
        == WorkflowStep.CANCELLED.value
    )



def is_paused(state: dict[str, Any]) -> bool:
    """Return whether execution is explicitly paused."""

    return (
        _is_truthy(_safe_get(state, "pause_requested"))
        or _normalize_step(
            _safe_get(state, "current_step")
        )
        == WorkflowStep.PAUSED.value
    )



def has_active_interrupt(state: dict[str, Any]) -> bool:
    """Return whether an interrupt explicitly awaits review."""

    interrupt = _safe_get(state, "current_interrupt")


    return (
        isinstance(interrupt, dict)
        and _normalize_status(
            interrupt.get("status")
        )
        == "pending_review"
    )



def has_blocking_error(state: dict[str, Any]) -> bool:
    """Return whether a recorded error is not marked recoverable."""

    return (
        _has_error(state)
        and not _is_truthy(
            _safe_get(state, "recoverable_error")
        )
    )



def has_recoverable_error(state: dict[str, Any]) -> bool:
    """Return whether an error is marked recoverable.



    This predicate alone does not authorize retry. Route selection also

    checks the recovery policy.

    """

    return (
        _has_error(state)
        and _is_truthy(
            _safe_get(state, "recoverable_error")
        )
    )



def has_requirements(state: dict[str, Any]) -> bool:
    """Return whether a non-empty requirements list exists."""

    requirements = _safe_get(
        state,
        "extracted_requirements",
    )


    return (
        isinstance(requirements, list)
        and len(requirements) > 0
    )



def has_design_context(state: dict[str, Any]) -> bool:
    """Return whether a non-empty design dictionary exists."""

    design = _safe_get(state, "design_tokens")


    return (
        isinstance(design, dict)
        and len(design) > 0
    )



def has_generated_files(state: dict[str, Any]) -> bool:
    """Return whether a non-empty generated-files dictionary exists.



    ``generated_code_files`` is the canonical field. ``generated_files`` is

    accepted as a compatible alias.

    """

    generated_code_files = _safe_get(
        state,
        "generated_code_files",
    )


    if (
        isinstance(generated_code_files, dict)
        and len(generated_code_files) > 0
    ):
        return True


    generated_files = _safe_get(
        state,
        "generated_files",
    )


    return (
        isinstance(generated_files, dict)
        and len(generated_files) > 0
    )



def is_validation_failed(state: dict[str, Any]) -> bool:
    """Treat an explicit validation failure as authoritative."""

    outcome = _normalize_status(
        _safe_get(state, "validation_outcome")
    )

    status = _normalize_status(
        _safe_get(state, "validation_status")
    )


    return (
        outcome == "failed"
        or status == JobStatus.FAILED.value
    )



def is_validation_passed(state: dict[str, Any]) -> bool:
    """Return whether validation passed without a conflicting failure."""

    if is_validation_failed(state):
        return False


    return _normalize_status(
        _safe_get(state, "validation_outcome")
    ) in {"passed", "warning"}



def is_rejected(state: dict[str, Any]) -> bool:
    """Rejection takes precedence over a conflicting approval."""

    return any(
        _normalize_status(
            _safe_get(state, field)
        )
        == "rejected"
        for field in (
            "review_status",
            "approval_status",
        )
    )



def _changes_requested(state: dict[str, Any]) -> bool:
    return any(
        _normalize_status(
            _safe_get(state, field)
        )
        in {"changes_requested", "request_changes"}
        for field in (
            "review_status",
            "approval_status",
        )
    )

def is_pending_approval(state: dict[str, Any]) -> bool:
    """Return whether an approval boundary is explicitly pending."""

    if not _is_truthy(
        _safe_get(state, "approval_required")
    ):
        return False


    approval_status = _normalize_status(
        _safe_get(state, "approval_status")
    )


    review_status = _normalize_status(
        _safe_get(state, "review_status")
    )


    return (
        approval_status == "pending"
        or review_status == "pending_approval"
    )

    return has_active_interrupt(state)


def requires_human_approval(state: dict[str, Any]) -> bool:
    """Return whether an explicitly required approval is still pending."""

    if not _is_truthy(
        _safe_get(state, "approval_required")
    ):
        return False


    if has_active_interrupt(state):
        return True


    review_status = _normalize_status(
        _safe_get(state, "review_status")
    )

    approval_status = _normalize_status(
        _safe_get(state, "approval_status")
    )


    return (
        review_status in {"pending", "pending_approval"}
        or approval_status == "pending"
    )



def is_approved(state: dict[str, Any]) -> bool:
    """Require explicit approval without conflicting review signals."""

    if (
        is_rejected(state)
        or _changes_requested(state)
        or requires_human_approval(state)
        or has_active_interrupt(state)
    ):
        return False


    return any(
        _normalize_status(
            _safe_get(state, field)
        )
        == "approved"
        for field in (
            "review_status",
            "approval_status",
        )
    )



# ---------------------------------------------------------------------------

# Common route guards

# ---------------------------------------------------------------------------



def _terminal_route(
    state: dict[str, Any],
) -> RouteName | None:
    """Resolve invalid input, cancellation, and terminal job statuses."""

    if not isinstance(state, dict):
        return ROUTE_FAILED


    if is_cancelled(state):
        return ROUTE_CANCELLED


    raw_status = state.get("workflow_status")

    status = _normalize_status(raw_status)


    if raw_status is not None:
        known_statuses = {
            member.value for member in JobStatus
        }


        if status not in known_statuses:
            return ROUTE_FAILED


    if status in {
        JobStatus.COMPLETED.value,
        JobStatus.PARTIALLY_COMPLETED.value,
    }:
        return ROUTE_COMPLETED


    if status in {
        JobStatus.FAILED.value,
        JobStatus.TIMED_OUT.value,
    }:
        return ROUTE_FAILED


    return None



def _waiting_route(
    state: dict[str, Any],
) -> RouteName | None:
    """Prevent forward execution while paused or an interrupt is active."""

    if is_paused(state):
        return ROUTE_AWAITING_REVIEW


    if has_active_interrupt(state):
        return ROUTE_AWAITING_REVIEW


    return None



def _recovery_route(
    state: dict[str, Any],
) -> RouteName:
    """Map recovery policy to a known error route."""

    action = decide_recovery_action(state)


    if action == "retry":
        return ROUTE_RETRY


    if action == "cancel":
        return ROUTE_CANCELLED


    if action == "human_review":
        return ROUTE_REVIEW


    if action == "fail":
        return ROUTE_FAILED


    return ROUTE_FAILED



def _node_guard(
    state: dict[str, Any],
) -> RouteName | None:
    """Apply terminal, rejection, approval, waiting, and error guards."""

    terminal = _terminal_route(state)


    if terminal is not None:
        return terminal


    if is_rejected(state):
        return ROUTE_FAILED


    if is_pending_approval(state):
        return ROUTE_AWAITING_REVIEW


    waiting = _waiting_route(state)


    if waiting is not None:
        return waiting


    if _has_error(state):
        return _recovery_route(state)


    return None



# ---------------------------------------------------------------------------

# Entry routing

# ---------------------------------------------------------------------------



def route_on_start(state: dict[str, Any]) -> RouteName:
    """Start with context retrieval after validating required state."""


    terminal = _terminal_route(state)


    if terminal is not None:
        return terminal


    if is_rejected(state):
        return ROUTE_FAILED


    if is_pending_approval(state):
        return ROUTE_AWAITING_REVIEW


    waiting = _waiting_route(state)


    if waiting is not None:
        return waiting


    if _has_error(state):
        return _recovery_route(state)


    if not all(
        _has_text(state.get(field))
        for field in (
            "execution_id",
            "brief_id",
            "raw_brief_text",
        )
    ):
        return ROUTE_FAILED


    return ROUTE_RETRIEVE_CONTEXT



# ---------------------------------------------------------------------------

# Node-exit routing

# ---------------------------------------------------------------------------



def route_after_retrieval(
    state: dict[str, Any],
) -> RouteName:
    """Continue from retrieval to requirements extraction."""

    guarded = _node_guard(state)


    if guarded is not None:
        return guarded


    return ROUTE_EXTRACT_REQUIREMENTS



def route_after_requirements(
    state: dict[str, Any],
) -> RouteName:
    """Continue only when requirements exist."""

    guarded = _node_guard(state)


    if guarded is not None:
        return guarded


    if not has_requirements(state):
        return ROUTE_REVIEW


    return ROUTE_GENERATE_DESIGN



def route_after_design(
    state: dict[str, Any],
) -> RouteName:
    """Continue only when design context exists."""

    guarded = _node_guard(state)


    if guarded is not None:
        return guarded


    if not has_design_context(state):
        return ROUTE_REVIEW


    return ROUTE_GENERATE_CODE


def route_after_generation(
    state: dict[str, Any],
) -> RouteName:
    """Continue only when generated files exist."""

    guarded = _node_guard(state)


    if guarded is not None:
        return guarded


    if not has_generated_files(state):
        return ROUTE_REVIEW


    return ROUTE_VALIDATE_OUTPUT

def route_after_validation(
    state: dict[str, Any],
) -> RouteName:
    """Route validation outcomes through recovery and approval guards."""


    terminal = _terminal_route(state)


    if terminal is not None:
        return terminal


    if is_rejected(state):
        return ROUTE_FAILED


    if is_validation_failed(state):
        policy = get_retry_policy(state)


        if (
            _is_truthy(
                _safe_get(state, "recoverable_error")
            )
            and policy["remaining_attempts"] > 0
        ):
            return ROUTE_RETRY


        error_code = state.get("error_code")


        try:
            normalized_code = normalize_error_code(error_code)
        except Exception:
            normalized_code = None


        if (
            normalized_code == ERROR_CODE_VALIDATION_FAILED
            and not _is_truthy(
                _safe_get(state, "recoverable_error")
            )
        ):
            return ROUTE_FAILED


        return ROUTE_HUMAN_REVIEW


    if _has_error(state):
        return _recovery_route(state)


    waiting = _waiting_route(state)


    if waiting is not None:
        return waiting


    if is_pending_approval(state):
        return ROUTE_AWAITING_REVIEW


    return ROUTE_REVIEW

def route_after_review(
    state: dict[str, Any],
) -> RouteName:
    """Publish only after explicit, non-conflicting approval."""


    terminal = _terminal_route(state)


    if terminal is not None:
        return terminal


    if is_rejected(state):
        return ROUTE_FAILED


    if is_pending_approval(state):
        return ROUTE_AWAITING_REVIEW


    waiting = _waiting_route(state)


    if waiting is not None:
        return waiting


    if _has_error(state):
        return _recovery_route(state)


    if _changes_requested(state):
        policy = get_retry_policy(state)


        if policy["remaining_attempts"] > 0:
            return ROUTE_RETRY


        return ROUTE_REVIEW

    if is_approved(state):
        return ROUTE_PUBLISH

    # Unknown or missing review outcomes must not imply requested changes
    # or approval.
    return ROUTE_AWAITING_REVIEW


def route_after_publication(
    state: dict[str, Any],
) -> RouteName:
    """Distinguish completed, failed, and still-running publication."""


    terminal = _terminal_route(state)


    if terminal is not None:
        return terminal


    if is_rejected(state):
        return ROUTE_FAILED


    if is_pending_approval(state):
        return ROUTE_AWAITING_REVIEW


    waiting = _waiting_route(state)


    if waiting is not None:
        return waiting


    status = _normalize_status(
        state.get("publishing_status")
    )


    if status == JobStatus.CANCELLED.value:
        return ROUTE_CANCELLED


    if _has_error(state):
        return _recovery_route(state)


    if status == JobStatus.COMPLETED.value:
        return ROUTE_COMPLETED


    if status in {
        JobStatus.FAILED.value,
        JobStatus.TIMED_OUT.value,
    }:
        return ROUTE_FAILED


    if status in {
        JobStatus.QUEUED.value,
        JobStatus.PROCESSING.value,
    }:
        return ROUTE_AWAITING_REVIEW


    if status == JobStatus.PARTIALLY_COMPLETED.value:
        return ROUTE_REVIEW


    return ROUTE_REVIEW



# ---------------------------------------------------------------------------

# Error and interrupt routing

# ---------------------------------------------------------------------------

def route_on_error(state: dict[str, Any]) -> RouteName:
    """Route a recorded error through the recovery policy."""


    terminal = _terminal_route(state)


    if terminal is not None:
        return terminal


    if is_rejected(state):
        return ROUTE_FAILED


    error_code = state.get("error_code")


    try:
        normalized_code = normalize_error_code(error_code)
    except Exception:
        normalized_code = None


    if (
        normalized_code == ERROR_CODE_VALIDATION_FAILED
        and not _is_truthy(
            _safe_get(state, "recoverable_error")
        )
    ):
        return ROUTE_FAILED


    return _recovery_route(state)


def route_on_interrupt(state: dict[str, Any]) -> RouteName:
    """Use the same approval and recovery safeguards as review routing."""

    return route_after_review(state)



# ---------------------------------------------------------------------------

# Route registry

# ---------------------------------------------------------------------------



def get_workflow_routes() -> dict[str, str]:
    """Return a fresh mapping of stable route names."""

    return {
        "START": ROUTE_START,
        "RETRIEVE_CONTEXT": ROUTE_RETRIEVE_CONTEXT,
        "EXTRACT_REQUIREMENTS": ROUTE_EXTRACT_REQUIREMENTS,
        "GENERATE_DESIGN": ROUTE_GENERATE_DESIGN,
        "GENERATE_CODE": ROUTE_GENERATE_CODE,
        "VALIDATE_OUTPUT": ROUTE_VALIDATE_OUTPUT,
        "REVIEW": ROUTE_REVIEW,
        "HUMAN_REVIEW": ROUTE_HUMAN_REVIEW,
        "PUBLISH": ROUTE_PUBLISH,
        "PUBLISH_ARTIFACTS": ROUTE_PUBLISH_ARTIFACTS,
        "RETRY": ROUTE_RETRY,
        "FAILED": ROUTE_FAILED,
        "COMPLETED": ROUTE_COMPLETED,
        "CANCELLED": ROUTE_CANCELLED,
        "AWAITING_REVIEW": ROUTE_AWAITING_REVIEW,
        "PAUSED": ROUTE_PAUSED,
        "UNKNOWN": ROUTE_UNKNOWN,
    }



__all__ = [
    "MAX_ROUTE_REASON_CHARS",
    "ROUTE_AWAITING_REVIEW",
    "ROUTE_CANCELLED",
    "ROUTE_COMPLETED",
    "ROUTE_EXTRACT_REQUIREMENTS",
    "ROUTE_FAILED",
    "ROUTE_GENERATE_CODE",
    "ROUTE_GENERATE_DESIGN",
    "ROUTE_HUMAN_REVIEW",
    "ROUTE_PAUSED",
    "ROUTE_PUBLISH",
    "ROUTE_PUBLISH_ARTIFACTS",
    "ROUTE_RETRIEVE_CONTEXT",
    "ROUTE_RETRY",
    "ROUTE_REVIEW",
    "ROUTE_START",
    "ROUTE_UNKNOWN",
    "ROUTE_VALIDATE_OUTPUT",
    "RouteName",
    "get_workflow_routes",
    "has_active_interrupt",
    "has_blocking_error",
    "has_design_context",
    "has_generated_files",
    "has_recoverable_error",
    "has_requirements",
    "is_approved",
    "is_cancelled",
    "is_paused",
    "is_pending_approval",
    "is_rejected",
    "is_validation_failed",
    "is_validation_passed",
    "requires_human_approval",
    "route_after_design",
    "route_after_generation",
    "route_after_publication",
    "route_after_requirements",
    "route_after_retrieval",
    "route_after_review",
    "route_after_validation",
    "route_on_error",
    "route_on_interrupt",
    "route_on_start",
]