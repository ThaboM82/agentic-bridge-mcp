"""
LangGraph human-review node.

This node prepares a bounded review package for generated workflow output and
requests a human approval decision through a LangGraph interrupt.

The node does not execute generated code, modify persisted data, or grant
implicit approval. A missing, invalid, or ambiguous reviewer response is
treated as a review failure rather than as approval.
"""

from __future__ import annotations

import logging
from typing import Any, Final

from langgraph.types import interrupt


logger = logging.getLogger(
    "agentic_bridge.graph.nodes.review",
)


MAX_REVIEW_SUMMARY_CHARS: Final[int] = 8_000
MAX_REVIEW_COMMENTS_CHARS: Final[int] = 4_000
MAX_REVIEW_NOTES_CHARS: Final[int] = 4_000
MAX_REVIEWER_ID_CHARS: Final[int] = 255


APPROVED_DECISIONS: Final[frozenset[str]] = frozenset(
    {
        "approved",
        "approve",
        "yes",
        "true",
    }
)


REJECTED_DECISIONS: Final[frozenset[str]] = frozenset(
    {
        "rejected",
        "reject",
        "denied",
        "deny",
        "no",
        "false",
    }
)


CHANGES_REQUESTED_DECISIONS: Final[frozenset[str]] = frozenset(
    {
        "changes_requested",
        "changes_requested",
        "request_changes",
        "revision_requested",
        "revise",
    }
)


def _is_non_empty_string(value: Any) -> bool:
    """
    Return whether a value is a non-empty string.

    Args:
        value: Value to inspect.

    Returns:
        True when the value is a string containing non-whitespace characters.
    """
    return isinstance(value, str) and bool(value.strip())


def _normalize_optional_text(
    value: Any,
    max_characters: int,
) -> str | None:
    """
    Normalize optional reviewer or workflow text.

    Args:
        value: Text value supplied by the workflow or reviewer.
        max_characters: Maximum number of characters to retain.

    Returns:
        Normalized text, or None when no usable text is supplied.
    """
    if not isinstance(value, str):
        return None

    normalized = " ".join(value.split())

    if not normalized:
        return None

    return normalized[:max_characters]


def _extract_generated_code(
    state: dict[str, Any],
) -> str | None:
    """
    Extract generated implementation text from common workflow state fields.

    Args:
        state: Current LangGraph workflow state.

    Returns:
        Generated implementation text, or None when unavailable.
    """
    for field_name in (
        "generated_code",
        "code",
        "implementation",
        "output",
    ):
        value = state.get(field_name)

        if _is_non_empty_string(value):
            return value

    return None


def _build_review_package(
    state: dict[str, Any],
) -> dict[str, Any]:
    """
    Build a bounded, non-executable review package.

    The package contains enough context for a reviewer to assess the proposed
    change without including unrestricted workflow state or generated code.

    Args:
        state: Current LangGraph workflow state.

    Returns:
        A review package for human approval.
    """
    generated_code = _extract_generated_code(state) or ""

    validation_errors = state.get("validation_errors") or []

    if not isinstance(validation_errors, list):
        validation_errors = []

    review_summary = _normalize_optional_text(
        state.get("review_summary"),
        MAX_REVIEW_SUMMARY_CHARS,
    )

    if review_summary is None:
        review_summary = (
            "Review the generated implementation, validation results, and "
            "requested changes before approval."
        )

    return {
        "execution_id": state.get("execution_id"),
        "tenant_id": state.get("tenant_id"),
        "current_step": state.get("current_step"),
        "title": state.get("title"),
        "summary": review_summary,
        "generated_code": generated_code[
            :MAX_REVIEW_SUMMARY_CHARS
        ],
        "validation_passed": bool(
            state.get("validation_passed")
        ),
        "validation_errors": [
            str(error)
            for error in validation_errors
            if _is_non_empty_string(error)
        ],
        "review_instructions": (
            "Approve, reject, or request changes. Provide concise, "
            "actionable feedback when changes are requested."
        ),
    }


def _normalize_review_response(
    response: Any,
) -> dict[str, Any]:
    """
    Normalize and validate a human-review interrupt response.

    Args:
        response: Value returned by the LangGraph interrupt.

    Returns:
        A normalized review decision.

    Raises:
        ValueError: If the response is missing or structurally invalid.
    """
    if not isinstance(response, dict):
        raise ValueError(
            "Human review response must be a mapping containing a decision."
        )

    decision = response.get("decision")

    if not isinstance(decision, str):
        raise ValueError(
            "Human review response must include a string decision."
        )

    normalized_decision = decision.strip().lower()

    if normalized_decision in APPROVED_DECISIONS:
        status = "approved"

    elif normalized_decision in REJECTED_DECISIONS:
        status = "rejected"

    elif normalized_decision in CHANGES_REQUESTED_DECISIONS:
        status = "changes_requested"

    else:
        raise ValueError(
            "Human review decision must be approved, rejected, or "
            "changes_requested."
        )

    comments = _normalize_optional_text(
        response.get("comments"),
        MAX_REVIEW_COMMENTS_CHARS,
    )

    reviewer_id = _normalize_optional_text(
        response.get("reviewer_id"),
        MAX_REVIEWER_ID_CHARS,
    )

    notes = _normalize_optional_text(
        response.get("notes"),
        MAX_REVIEW_NOTES_CHARS,
    )

    return {
        "review_decision": status,
        "review_comments": comments,
        "reviewer_id": reviewer_id,
        "review_notes": notes,
    }


def _build_review_update(
    review_response: dict[str, Any],
) -> dict[str, Any]:
    """
    Convert a normalized review response into a workflow state update.

    Args:
        review_response: Normalized reviewer response.

    Returns:
        A partial LangGraph state update.
    """
    decision = review_response["review_decision"]

    if decision == "approved":
        return {
            "review_completed": True,
            "review_required": False,
            "approval_status": "approved",
            "review_decision": "approved",
            "review_comments": (
                review_response["review_comments"]
            ),
            "reviewer_id": (
                review_response["reviewer_id"]
            ),
            "review_notes": (
                review_response["review_notes"]
            ),
            "current_error": None,
            "recoverable_error": False,
        }

    if decision == "changes_requested":
        comments = (
            review_response["review_comments"]
            or review_response["review_notes"]
            or "Changes were requested during human review."
        )

        return {
            "review_completed": True,
            "review_required": False,
            "approval_status": "changes_requested",
            "review_decision": "changes_requested",
            "review_comments": comments,
            "reviewer_id": (
                review_response["reviewer_id"]
            ),
            "review_notes": (
                review_response["review_notes"]
            ),
            "current_error": comments,
            "recoverable_error": True,
        }

    comments = (
        review_response["review_comments"]
        or review_response["review_notes"]
        or "The generated implementation was rejected during review."
    )

    return {
        "review_completed": True,
        "review_required": False,
        "approval_status": "rejected",
        "review_decision": "rejected",
        "review_comments": comments,
        "reviewer_id": (
            review_response["reviewer_id"]
        ),
        "review_notes": (
            review_response["review_notes"]
        ),
        "current_error": comments,
        "recoverable_error": False,
    }


def _build_review_failure_update(
    message: str,
) -> dict[str, Any]:
    """
    Build a partial state update for a failed or unresolved review.

    Args:
        message: Non-sensitive failure description.

    Returns:
        A partial LangGraph state update.
    """
    return {
        "review_completed": False,
        "review_required": True,
        "approval_status": "pending",
        "review_decision": None,
        "review_comments": None,
        "reviewer_id": None,
        "review_notes": None,
        "current_error": message,
        "recoverable_error": True,
    }


async def review_node(
    state: dict[str, Any],
) -> dict[str, Any]:
    """
    Request and process human review of generated workflow output.

    Args:
        state: Current LangGraph workflow state.

    Returns:
        A partial state update containing the reviewer decision, approval
        status, comments, and recovery information.
    """
    execution_id = state.get("execution_id")
    tenant_id = state.get("tenant_id")

    logger.info(
        "review_node_started",
        extra={
            "execution_id": execution_id,
            "tenant_id": tenant_id,
        },
    )

    review_package = _build_review_package(state)

    try:
        reviewer_response = interrupt(
            {
                "type": "human_approval",
                "execution_id": execution_id,
                "tenant_id": tenant_id,
                "review_package": review_package,
            }
        )

        normalized_response = _normalize_review_response(
            reviewer_response
        )

    except ValueError as exc:
        logger.warning(
            "review_node_invalid_response",
            extra={
                "execution_id": execution_id,
                "tenant_id": tenant_id,
                "error_type": type(exc).__name__,
            },
        )

        return _build_review_failure_update(
            "Human review response was invalid."
        )

    except Exception as exc:
        logger.exception(
            "review_node_interrupt_failed",
            extra={
                "execution_id": execution_id,
                "tenant_id": tenant_id,
                "error_type": type(exc).__name__,
            },
        )

        return _build_review_failure_update(
            "Human review could not be completed."
        )

    logger.info(
        "review_node_completed",
        extra={
            "execution_id": execution_id,
            "tenant_id": tenant_id,
            "review_decision": (
                normalized_response["review_decision"]
            ),
        },
    )

    return _build_review_update(normalized_response)


__all__ = [
    "review_node",
]