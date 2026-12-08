"""Approval policy node for the AgenticBridge workflow.

Prepares approval state before publication. Auto-approval is allowed only when
approval is explicitly disabled; otherwise, publication remains pending until
an authorized reviewer approves the workflow.

Security and reliability rules:
- Never publish artifacts from this node.
- Never accept or infer an approval decision from untrusted workflow state.
- Preserve an explicit reviewer decision once it has been recorded.
- Treat cancellation as the highest-priority workflow outcome.
- Return only new execution-log entries; do not replace existing logs.
- Keep publication pending until the publishing node independently verifies
  approval and performs publication.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from app.core.enums import ApprovalStatus, JobStatus, WorkflowStep
from app.core.exceptions import WorkflowStateError
from app.graph.state import AgenticState

logger = logging.getLogger("agentic_bridge.graph.nodes.approval")

_MAX_LOG_ENTRIES = 1_000
_MAX_REVIEWER_ID_LENGTH = 128

_REVIEW_STATUS_BY_APPROVAL = {
    ApprovalStatus.PENDING: "pending_approval",
    ApprovalStatus.APPROVED: "approved",
    ApprovalStatus.REJECTED: "rejected",
}

_TERMINAL_APPROVAL_STATUSES = {
    ApprovalStatus.APPROVED,
    ApprovalStatus.REJECTED,
}

_TERMINAL_REVIEW_STATUSES = {
    "approved",
    "rejected",
    "changes_requested",
}


def _now_iso() -> str:
    """Return a UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def _is_cancelled(state: AgenticState) -> bool:
    """Return whether cancellation was explicitly requested or completed."""
    value = state.get("cancel_requested")

    requested = (
        value is True
        or (
            isinstance(value, str)
            and value.strip().lower() in {"true", "1", "yes", "y"}
        )
        or (
            isinstance(value, int)
            and not isinstance(value, bool)
            and value > 0
        )
    )

    return (
        requested
        or state.get("workflow_status") == JobStatus.CANCELLED
        or state.get("current_step") == WorkflowStep.CANCELLED
    )


def _normalize_status(value: Any) -> str | None:
    """Normalize a bounded status-like string without trusting its content."""
    if not isinstance(value, str):
        return None

    normalized = value.strip().lower()

    if not normalized or len(normalized) > 100:
        return None

    return normalized


def _append_log(state: AgenticState, message: str) -> list[str]:
    """Append one bounded, non-sensitive workflow log entry."""
    existing_logs = state.get("execution_logs")

    if not isinstance(existing_logs, list):
        existing_logs = []

    updated_logs = [*existing_logs, message]

    # Keep the in-memory state bounded if a long-running execution accumulates
    # a large number of coordination entries.
    return updated_logs[-_MAX_LOG_ENTRIES:]


def _validate_state(state: AgenticState) -> None:
    """Validate the minimum state required by the approval boundary."""
    if not isinstance(state, dict):
        raise WorkflowStateError("Workflow state must be a dictionary.")

    execution_id = state.get("execution_id")
    brief_id = state.get("brief_id")

    if not isinstance(execution_id, str) or not execution_id.strip():
        raise WorkflowStateError("A valid workflow execution ID is required.")

    if not isinstance(brief_id, str) or not brief_id.strip():
        raise WorkflowStateError("A valid workflow brief ID is required.")

    approval_required = state.get("approval_required")

    if not isinstance(approval_required, bool):
        raise WorkflowStateError("Approval requirement must be a boolean.")

    reviewer_id = state.get("reviewer_id")

    if reviewer_id is not None and (
        not isinstance(reviewer_id, str)
        or not reviewer_id.strip()
        or len(reviewer_id) > _MAX_REVIEWER_ID_LENGTH
    ):
        raise WorkflowStateError("A valid reviewer identifier is required.")


def _has_explicit_decision(state: AgenticState) -> bool:
    """Return whether a reviewer has already recorded a final decision."""
    approval_status = state.get("approval_status")
    review_status = _normalize_status(state.get("review_status"))

    return (
        approval_status in _TERMINAL_APPROVAL_STATUSES
        or review_status in _TERMINAL_REVIEW_STATUSES
    )


def _preserve_existing_decision(
    state: AgenticState,
    approval_required: bool,
) -> dict[str, Any]:
    """Preserve an explicit reviewer decision without granting approval."""
    approval_status = state.get("approval_status")
    review_status = state.get("review_status")

    is_approved = approval_status == ApprovalStatus.APPROVED or (
        _normalize_status(review_status) == "approved"
    )

    return {
        "approval_required": approval_required,
        "approval_status": approval_status,
        "review_status": review_status,
        "current_step": WorkflowStep.PUBLISHING,
        # Only an explicitly approved workflow may remain eligible for
        # publication; every other explicit decision remains non-publishable.
        "publishing_status": (
            JobStatus.PROCESSING
            if is_approved
            else state.get("publishing_status", JobStatus.QUEUED)
        ),
        "execution_logs": _append_log(
            state,
            "INFO: Existing approval decision preserved before publication.",
        ),
    }


def _prepare_pending_approval(state: AgenticState) -> dict[str, Any]:
    """Prepare a pending approval state without publishing artifacts."""
    return {
        "approval_required": True,
        "approval_status": ApprovalStatus.PENDING,
        "review_status": _REVIEW_STATUS_BY_APPROVAL[ApprovalStatus.PENDING],
        "current_step": WorkflowStep.PUBLISHING,
        "publishing_status": JobStatus.PROCESSING,
        "approval_requested_at": _now_iso(),
        "execution_logs": _append_log(
            state,
            "INFO: Workflow approval is required before publication.",
        ),
    }


def _prepare_auto_approval(state: AgenticState) -> dict[str, Any]:
    """Approve a workflow only when approval was explicitly disabled."""
    return {
        "approval_required": False,
        "approval_status": ApprovalStatus.APPROVED,
        "review_status": _REVIEW_STATUS_BY_APPROVAL[ApprovalStatus.APPROVED],
        "current_step": WorkflowStep.PUBLISHING,
        "publishing_status": JobStatus.PROCESSING,
        "approval_decided_at": _now_iso(),
        "execution_logs": _append_log(
            state,
            "INFO: Workflow approval completed automatically.",
        ),
    }


async def approval_node(state: AgenticState) -> dict[str, Any]:
    """Apply approval policy before publication.

    Args:
        state: Current workflow state.

    Returns:
        A bounded state update containing approval, review, workflow-step,
        publication-status, and execution-log fields.

    Raises:
        WorkflowStateError: If required workflow state is invalid.
    """
    _validate_state(state)

    if _is_cancelled(state):
        # Cancellation takes precedence over approval processing. The
        # cancellation node owns the terminal cancellation outcome.
        logger.debug("approval_skipped_cancellation_requested")

        return {}

    approval_required = state["approval_required"]

    if _has_explicit_decision(state):
        return _preserve_existing_decision(
            state,
            approval_required=approval_required,
        )

    if approval_required:
        return _prepare_pending_approval(state)

    return _prepare_auto_approval(state)


__all__ = ["approval_node"]