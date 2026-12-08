"""LangGraph ingestion node.

This node validates and normalizes workflow input before downstream nodes
process the request. It is intentionally defensive: ingestion failures are
recorded in workflow state rather than crashing the graph.

Security and reliability rules:
- Validate all workflow input before it reaches downstream nodes.
- Normalize user-provided text without exposing the original raw brief.
- Bound the number of document references accepted by a workflow.
- Return stable, non-recoverable error metadata for invalid input.
- Never include stack traces, credentials, raw document contents, or internal
  exception details in workflow state.
"""

from __future__ import annotations

import logging
from typing import Any, Final

from app.core.enums import (
    JobStatus,
    WorkflowStep,
)
from app.core.exceptions import WorkflowStateError
from app.graph.recovery import record_blocking_failure

logger = logging.getLogger(
    "agentic_bridge.graph.nodes.ingestion",
)

MAX_BRIEF_LENGTH: Final[int] = 20_000
MAX_DOCUMENT_IDS: Final[int] = 100
MAX_EXECUTION_LOG_ENTRIES: Final[int] = 50
MAX_RECOVERY_HISTORY_ENTRIES: Final[int] = 50

INGESTION_VALIDATION_ERROR_CODE: Final[str] = (
    "INGESTION_VALIDATION_FAILED"
)


def _normalize_brief_text(
    raw_brief_text: Any,
) -> str:
    """
    Normalize and validate a workflow brief.

    Whitespace runs, including spaces, tabs, carriage returns, and newlines,
    are collapsed into single spaces. Leading and trailing whitespace is
    removed.

    Args:
        raw_brief_text: Raw brief text supplied by workflow state.

    Returns:
        A normalized brief with collapsed whitespace.

    Raises:
        WorkflowStateError: If the brief is missing, invalid, empty, or
            exceeds the supported length.
    """
    if not isinstance(raw_brief_text, str):
        raise WorkflowStateError(
            "A valid product brief is required."
        )

    normalized_brief = " ".join(
        raw_brief_text.split(),
    )

    if not normalized_brief:
        raise WorkflowStateError(
            "A non-empty product brief is required."
        )

    if len(normalized_brief) > MAX_BRIEF_LENGTH:
        raise WorkflowStateError(
            f"Product brief must be at most {MAX_BRIEF_LENGTH} characters."
        )

    return normalized_brief


def _normalize_document_ids(
    document_ids: Any,
) -> list[str]:
    """
    Normalize, validate, de-duplicate, and bound workflow document IDs.

    An empty-string entry is ignored. A whitespace-only entry is invalid.
    Document IDs are trimmed before de-duplication, and original list order is
    preserved for the first occurrence of each identifier.

    Args:
        document_ids: Raw document identifiers supplied by workflow state.

    Returns:
        A bounded, de-duplicated list of document identifiers.

    Raises:
        WorkflowStateError: If document IDs are invalid, contain blank or
            non-string values, or exceed the supported limit.
    """
    if document_ids is None:
        return []

    if not isinstance(document_ids, list):
        raise WorkflowStateError(
            "Document IDs must be provided as a list."
        )

    if len(document_ids) > MAX_DOCUMENT_IDS:
        raise WorkflowStateError(
            f"A workflow may include at most {MAX_DOCUMENT_IDS} documents."
        )

    normalized_ids: list[str] = []
    seen_ids: set[str] = set()

    for document_id in document_ids:
        if not isinstance(document_id, str):
            raise WorkflowStateError(
                "Each document ID must be a string."
            )

        normalized_id = document_id.strip()

        if document_id == "":
            continue

        if not normalized_id:
            raise WorkflowStateError(
                "Document IDs cannot be blank."
            )

        if normalized_id not in seen_ids:
            seen_ids.add(normalized_id)
            normalized_ids.append(normalized_id)

    return normalized_ids


def _preserve_identity_fields(
    state: dict[str, Any],
) -> dict[str, Any]:
    """
    Preserve workflow identity fields in a partial state update.

    Args:
        state: Current LangGraph workflow state.

    Returns:
        Identity fields that must remain available to downstream nodes.
    """
    return {
        "execution_id": state.get("execution_id"),
        "brief_id": state.get("brief_id"),
        "tenant_id": state.get("tenant_id"),
        "user_id": state.get("user_id"),
    }


def _append_recovery_history(
    state: dict[str, Any],
    error_code: str,
) -> list[dict[str, Any]]:
    """
    Append a bounded ingestion recovery-history entry.

    Args:
        state: Current LangGraph workflow state.
        error_code: Stable error code associated with the recovery event.

    Returns:
        A bounded recovery-history list.
    """
    recovery_history = list(
        state.get("recovery_history") or []
    )

    recovery_history.append(
        {
            "step": WorkflowStep.INGESTION.value,
            "error_code": error_code,
            "recoverable": False,
        }
    )

    return recovery_history[:MAX_RECOVERY_HISTORY_ENTRIES]


def _build_validation_failure_update(
    state: dict[str, Any],
    error_message: str,
    error_code: str,
) -> dict[str, Any]:
    """
    Build a non-recoverable ingestion validation failure update.

    Args:
        state: Current LangGraph workflow state.
        error_message: Safe, user-facing validation error.
        error_code: Stable error code for observability and recovery.

    Returns:
        A partial LangGraph state update.
    """
    recovery_history = _append_recovery_history(
        state=state,
        error_code=error_code,
    )

    execution_logs = [
        f"INGESTION_VALIDATION_FAILED: {error_message}",
    ][
        :MAX_EXECUTION_LOG_ENTRIES
    ]

    return {
        **_preserve_identity_fields(state),
        "current_step": WorkflowStep.INGESTION,
        "workflow_status": JobStatus.FAILED,
        "status": JobStatus.FAILED,
        "ingestion_status": JobStatus.FAILED,
        "document_ids": [],
        "normalized_brief_text": None,
        "document_summaries": [],
        "retrieval_matches": [],
        "ingestion_completed": False,
        "recoverable_error": False,
        "current_error": error_message,
        "error_code": error_code,
        "error_step": WorkflowStep.INGESTION,
        "error_occurred_at": None,
        "recovery_history": recovery_history,
        "execution_logs": execution_logs,
    }


def _build_success_update(
    state: dict[str, Any],
    normalized_brief_text: str,
    document_ids: list[str],
) -> dict[str, Any]:
    """
    Build a successful ingestion state update.

    Args:
        state: Current LangGraph workflow state.
        normalized_brief_text: Validated and normalized brief text.
        document_ids: Validated and normalized document IDs.

    Returns:
        A partial LangGraph state update.
    """
    document_count = len(document_ids)

    execution_logs = [
        (
            "INGESTION_COMPLETED: "
            f"Normalized brief and {document_count} document reference(s)."
        ),
    ][
        :MAX_EXECUTION_LOG_ENTRIES
    ]

    return {
        **_preserve_identity_fields(state),
        "current_step": WorkflowStep.INGESTION,
        "workflow_status": JobStatus.PROCESSING,
        "status": JobStatus.PROCESSING,
        "ingestion_status": JobStatus.COMPLETED,
        "normalized_brief_text": normalized_brief_text,
        "document_ids": document_ids,
        "document_summaries": [],
        "retrieval_matches": [],
        "ingestion_completed": True,
        "recoverable_error": False,
        "current_error": None,
        "error_code": None,
        "error_step": None,
        "error_occurred_at": None,
        "execution_logs": execution_logs,
    }


async def ingestion_node(
    state: dict[str, Any],
) -> dict[str, Any]:
    """
    Prepare ingestion context for the workflow.

    The node validates the product brief and document references, normalizes
    whitespace, and records a bounded state update for downstream workflow
    nodes.

    Args:
        state: Current LangGraph workflow state.

    Returns:
        A partial state update containing ingestion status, normalized brief
        text, document references, execution logs, and error information.

    Raises:
        WorkflowStateError: This node does not propagate validation errors.
            Validation failures are recorded in workflow state instead.
    """
    execution_id = state.get("execution_id")
    tenant_id = state.get("tenant_id")

    logger.info(
        "ingestion_node_started",
        extra={
            "execution_id": execution_id,
            "tenant_id": tenant_id,
        },
    )

    try:
        normalized_brief_text = _normalize_brief_text(
            state.get("raw_brief_text"),
        )
        document_ids = _normalize_document_ids(
            state.get("document_ids"),
        )
    except WorkflowStateError as exc:
        error_message = str(exc)
        error_code = INGESTION_VALIDATION_ERROR_CODE

        logger.warning(
            "ingestion_node_validation_failed",
            extra={
                "execution_id": execution_id,
                "tenant_id": tenant_id,
                "error_code": error_code,
            },
        )

        return _build_validation_failure_update(
            state=state,
            error_message=error_message,
            error_code=error_code,
        )

    logger.info(
        "ingestion_node_completed",
        extra={
            "execution_id": execution_id,
            "tenant_id": tenant_id,
            "document_count": len(document_ids),
        },
    )

    return _build_success_update(
        state=state,
        normalized_brief_text=normalized_brief_text,
        document_ids=document_ids,
    )


__all__ = [
    "ingestion_node",
]