"""LangGraph human-in-the-loop interrupts.

This module provides safe helpers for pausing workflow execution for human
review, resuming after approval, and recording an immutable interrupt audit
trail. It does not make approval decisions or mutate external systems.

Security rules:
- Never include generated code, document contents, prompts, completions,
  embeddings, credentials, or customer PII in interrupt payloads.
- Treat interrupt metadata, reasons, comments, and reviewer input as
  untrusted.
- Bound all persisted strings and payload sizes.
- Use append-only interrupt history; never overwrite prior decisions.
- Human approval is required before publication or deployment-related
  actions.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID, uuid4

from app.core.exceptions import ValidationError
from app.core.utils import truncate_text

logger = logging.getLogger("agentic_bridge.graph.interrupts")


# ---------------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------------

MAX_INTERRUPT_REASON_CHARS = 1_000
MAX_INTERRUPT_COMMENT_CHARS = 2_000
MAX_INTERRUPT_METADATA_KEYS = 50
MAX_INTERRUPT_METADATA_VALUE_CHARS = 1_000
MAX_INTERRUPT_HISTORY_ENTRIES = 100
MAX_IDENTIFIER_CHARS = 128


# ---------------------------------------------------------------------------
# Allowed values
# ---------------------------------------------------------------------------

VALID_INTERRUPT_TYPES: tuple[str, ...] = (
    "human_review",
    "clarification_required",
    "approval_required",
    "validation_failed",
    "policy_review",
)

VALID_REVIEW_DECISIONS: tuple[str, ...] = (
    "approved",
    "changes_requested",
    "rejected",
)

REVIEW_DECISION_ALIASES: dict[str, str] = {
    "request_changes": "changes_requested",
    "request-changes": "changes_requested",
}


# ---------------------------------------------------------------------------
# Redaction configuration
# ---------------------------------------------------------------------------

SENSITIVE_KEY_FRAGMENTS: tuple[str, ...] = (
    "password",
    "secret",
    "token",
    "api_key",
    "apikey",
    "credential",
    "authorization",
    "cookie",
    "signed_url",
    "storage_url",
    "file_url",
    "download_url",
    "database_url",
    "connection_string",
    "dsn",
    "prompt",
    "completion",
    "messages",
    "input",
    "output",
    "embedding",
    "vector",
    "generated_code",
)

REDACTED_VALUE = "[REDACTED]"

_KEY_VALUE_SECRET_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|apikey|password|passwd|secret|"
    r"access[_-]?token|refresh[_-]?token|token|authorization|"
    r"credential|client[_-]?secret|private[_-]?key)s?\b"
    r"\s*[=:]\s*(?:bearer\s+)?[^\s,;]+"
)

_BEARER_PATTERN = re.compile(
    r"(?i)\bbearer\s+[A-Za-z0-9._\-]+"
)

_PROVIDER_KEY_PATTERN = re.compile(
    r"\bsk-[A-Za-z0-9_\-]{6,}"
)

_URL_CREDENTIAL_PATTERN = re.compile(
    r"(?i)\b([a-z][a-z0-9+.\-]*://)[^\s/@:]+:[^\s/@]+@"
)


InterruptType = Literal[
    "human_review",
    "clarification_required",
    "approval_required",
    "validation_failed",
    "policy_review",
]

ReviewDecision = Literal[
    "approved",
    "changes_requested",
    "rejected",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string.

    Returns:
        The current UTC timestamp.
    """
    return datetime.now(UTC).isoformat()


def _redact_sensitive_text(
    value: str,
) -> str:
    """Redact credential-like patterns from free-form text.

    Args:
        value: Untrusted text.

    Returns:
        The text with key/value secrets, bearer tokens, provider API
        keys, and URL-embedded credentials replaced.
    """
    redacted = _KEY_VALUE_SECRET_PATTERN.sub(
        lambda match: f"{match.group(1)}={REDACTED_VALUE}",
        value,
    )

    redacted = _URL_CREDENTIAL_PATTERN.sub(
        lambda match: f"{match.group(1)}{REDACTED_VALUE}@",
        redacted,
    )

    redacted = _BEARER_PATTERN.sub(
        REDACTED_VALUE,
        redacted,
    )

    redacted = _PROVIDER_KEY_PATTERN.sub(
        REDACTED_VALUE,
        redacted,
    )

    return redacted


def _sanitize_text(
    value: str,
    max_chars: int,
) -> str:
    """Trim, redact, and bound untrusted text.

    Args:
        value: Untrusted text.
        max_chars: Maximum number of characters to keep.

    Returns:
        A trimmed, redacted, bounded string.
    """
    return truncate_text(
        _redact_sensitive_text(value.strip()),
        max_chars,
    )


def _coerce_execution_id(
    value: Any,
) -> str:
    """Normalize and validate a workflow execution identifier.

    The workflow runner uses the public ``wf_<uuid>`` identifier format.
    This function accepts that format or a bare UUID and returns the
    canonical UUID string.

    Args:
        value: Execution identifier supplied by the caller.

    Returns:
        The canonical UUID string.

    Raises:
        ValidationError: If the value is not a valid execution identifier.
    """
    if isinstance(value, UUID):
        return str(value)

    if not isinstance(value, str) or not value.strip():
        raise ValidationError(
            "Execution ID must be a valid UUID.",
            field_errors={
                "execution_id": ["A valid execution ID is required."]
            },
        )

    normalized = value.strip()

    if normalized.lower().startswith("wf_"):
        normalized = normalized[3:]

    try:
        return str(UUID(normalized))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValidationError(
            "Execution ID must be a valid UUID.",
            field_errors={
                "execution_id": ["Execution ID must be a valid UUID."]
            },
        ) from exc


def _validate_interrupt_type(
    interrupt_type: str | None,
) -> str:
    """Validate an interrupt type.

    Args:
        interrupt_type: Interrupt type supplied by a workflow node.

    Returns:
        A supported, normalized interrupt type.

    Raises:
        ValidationError: If the interrupt type is missing or unsupported.
    """
    if not interrupt_type or not isinstance(interrupt_type, str):
        raise ValidationError("Interrupt type is required.")

    normalized_type = interrupt_type.strip().lower()

    if normalized_type not in VALID_INTERRUPT_TYPES:
        raise ValidationError(
            f"Unsupported interrupt type '{normalized_type}'."
        )

    return normalized_type


def _validate_review_decision(
    decision: str | None,
) -> ReviewDecision:
    """Validate a human review decision.

    Args:
        decision: Decision supplied by a human reviewer. The aliases
            ``request_changes`` and ``request-changes`` are accepted for
            ``changes_requested``.

    Returns:
        A supported, normalized review decision.

    Raises:
        ValidationError: If the decision is missing or unsupported.
    """
    if not decision or not isinstance(decision, str):
        raise ValidationError("Review decision is required.")

    normalized_decision = decision.strip().lower()

    normalized_decision = REVIEW_DECISION_ALIASES.get(
        normalized_decision,
        normalized_decision,
    )

    if normalized_decision not in VALID_REVIEW_DECISIONS:
        raise ValidationError(
            f"Unsupported review decision '{normalized_decision}'."
        )

    return normalized_decision  # type: ignore[return-value]


def _validate_reviewer_id(
    reviewer_id: str | UUID | None,
) -> str:
    """Validate a reviewer identifier.

    Args:
        reviewer_id: Reviewer identifier supplied by the caller.

    Returns:
        The normalized reviewer identifier.

    Raises:
        ValidationError: If the reviewer is missing, blank, or too long.
    """
    if reviewer_id is None:
        raise ValidationError("Reviewer ID is required.")

    normalized_reviewer_id = str(reviewer_id).strip()

    if not normalized_reviewer_id:
        raise ValidationError("Reviewer ID is required.")

    if len(normalized_reviewer_id) > MAX_IDENTIFIER_CHARS:
        raise ValidationError(
            f"Reviewer ID must be at most {MAX_IDENTIFIER_CHARS} "
            "characters."
        )

    return normalized_reviewer_id


def _sanitize_interrupt_metadata(
    metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    """Sanitize and bound interrupt metadata.

    Args:
        metadata: Arbitrary metadata supplied by a workflow node or
            reviewer.

    Returns:
        A bounded metadata dictionary with sensitive keys redacted and
        string values scrubbed of credential-like patterns.
    """
    if not metadata or not isinstance(metadata, dict):
        return {}

    safe_metadata: dict[str, Any] = {}

    for key, value in list(metadata.items())[
        :MAX_INTERRUPT_METADATA_KEYS
    ]:
        if not isinstance(key, str):
            continue

        normalized_key = key.strip()

        if not normalized_key:
            continue

        key_lower = normalized_key.lower()

        if any(
            fragment in key_lower
            for fragment in SENSITIVE_KEY_FRAGMENTS
        ):
            safe_metadata[normalized_key] = REDACTED_VALUE
            continue

        if value is None or isinstance(
            value,
            (bool, int, float),
        ):
            safe_metadata[normalized_key] = value
        elif isinstance(value, str):
            safe_metadata[normalized_key] = _sanitize_text(
                value,
                MAX_INTERRUPT_METADATA_VALUE_CHARS,
            )
        elif isinstance(value, UUID):
            safe_metadata[normalized_key] = str(value)
        else:
            safe_metadata[normalized_key] = "[UNSERIALIZABLE]"

    return safe_metadata


def _append_interrupt_history(
    state: dict[str, Any],
    interrupt_record: dict[str, Any],
) -> list[dict[str, Any]]:
    """Append an interrupt record to append-only interrupt history.

    Args:
        state: Current workflow state.
        interrupt_record: Sanitized interrupt record.

    Returns:
        A new, bounded interrupt-history list. The existing history is
        never mutated.
    """
    existing_history = state.get("interrupt_history")

    if not isinstance(existing_history, list):
        existing_history = []

    updated_history = [
        *existing_history,
        interrupt_record,
    ]

    if len(updated_history) > MAX_INTERRUPT_HISTORY_ENTRIES:
        updated_history = updated_history[
            -MAX_INTERRUPT_HISTORY_ENTRIES:
        ]

    return updated_history


# ---------------------------------------------------------------------------
# Interrupt creation
# ---------------------------------------------------------------------------


def create_interrupt_payload(
    *,
    interrupt_type: str,
    reason: str,
    execution_id: str | UUID | None = None,
    workflow_step: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a safe interrupt payload for LangGraph.

    Args:
        interrupt_type: Type of interrupt.
        reason: Human-readable reason for the interrupt. Credential-like
            patterns are redacted.
        execution_id: Optional workflow execution identifier. When
            supplied, ``wf_<uuid>`` and bare UUIDs are accepted.
        workflow_step: Workflow step requesting the interrupt.
        metadata: Optional non-sensitive interrupt metadata.

    Returns:
        A bounded, redacted interrupt payload.

    Raises:
        ValidationError: If interrupt inputs are invalid.
    """
    normalized_execution_id = (
        None
        if execution_id is None
        else _coerce_execution_id(execution_id)
    )

    normalized_interrupt_type = _validate_interrupt_type(
        interrupt_type,
    )

    if (
        not reason
        or not isinstance(reason, str)
        or not reason.strip()
    ):
        raise ValidationError("Interrupt reason is required.")

    safe_reason = _sanitize_text(
        reason,
        MAX_INTERRUPT_REASON_CHARS,
    )

    if not safe_reason:
        raise ValidationError("Interrupt reason is required.")

    safe_metadata = _sanitize_interrupt_metadata(metadata)

    payload: dict[str, Any] = {
        "interrupt_id": str(uuid4()),
        "interrupt_type": normalized_interrupt_type,
        "reason": safe_reason,
        "execution_id": normalized_execution_id,
        "workflow_step": workflow_step,
        "created_at": _utc_now_iso(),
        "status": "pending_review",
        "metadata": safe_metadata,
    }

    logger.info(
        "workflow_interrupt_created interrupt_id=%s interrupt_type=%s "
        "execution_id=%s workflow_step=%s",
        payload["interrupt_id"],
        normalized_interrupt_type,
        normalized_execution_id,
        workflow_step,
    )

    return payload


def request_human_review(
    state: dict[str, Any],
    *,
    reason: str,
    interrupt_type: str = "human_review",
    workflow_step: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create state updates that pause a workflow for human review.

    Args:
        state: Current workflow state.
        reason: Human-readable reason for requesting review.
        interrupt_type: Interrupt type.
        workflow_step: Workflow step requesting review.
        metadata: Optional non-sensitive interrupt metadata.

    Returns:
        State updates that mark the workflow as awaiting approval. The
        history entry for the request carries ``event="requested"``.

    Raises:
        ValidationError: If interrupt inputs are invalid.
    """
    if not isinstance(state, dict):
        raise ValidationError(
            "Workflow state must be an object.",
            field_errors={
                "state": ["Workflow state must be an object."]
            },
        )

    interrupt_payload = create_interrupt_payload(
        interrupt_type=interrupt_type,
        reason=reason,
        execution_id=state.get("execution_id"),
        workflow_step=workflow_step,
        metadata=metadata,
    )

    history_record = {
        **interrupt_payload,
        "event": "requested",
    }

    interrupt_history = _append_interrupt_history(
        state,
        history_record,
    )

    return {
        "approval_required": True,
        "approval_status": "pending",
        "review_status": "pending_approval",
        "current_interrupt": interrupt_payload,
        "interrupt_history": interrupt_history,
        "execution_logs": [
            (
                "INFO: Workflow paused for "
                f"{interrupt_payload['interrupt_type']}: "
                f"{interrupt_payload['reason']}"
            )
        ],
    }


# ---------------------------------------------------------------------------
# Resume and decision handling
# ---------------------------------------------------------------------------


def resolve_human_review(
    state: dict[str, Any],
    *,
    decision: str,
    reviewer_id: str | UUID | None = None,
    comment: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply a human review decision and create resume state updates.

    Args:
        state: Current workflow state containing an active interrupt.
        decision: Reviewer decision: ``approved``, ``changes_requested``
            (alias ``request_changes``), or ``rejected``.
        reviewer_id: Required reviewer identifier.
        comment: Optional reviewer comment. Credential-like patterns are
            redacted.
        metadata: Optional non-sensitive decision metadata.

    Returns:
        State updates that resolve the interrupt and allow the workflow to
        continue, retry, or fail based on the decision. The history entry
        for the resolution carries ``event="resolved"``.

    Raises:
        ValidationError: If the decision, reviewer, or state is invalid,
            or if no interrupt is active.
    """
    if not isinstance(state, dict):
        raise ValidationError(
            "Workflow state must be an object.",
            field_errors={
                "state": ["Workflow state must be an object."]
            },
        )

    normalized_decision = _validate_review_decision(decision)
    normalized_reviewer_id = _validate_reviewer_id(reviewer_id)

    current_interrupt = state.get("current_interrupt")

    if not isinstance(current_interrupt, dict):
        raise ValidationError(
            "Workflow does not have an active human-review interrupt."
        )

    interrupt_id = current_interrupt.get("interrupt_id")

    if not interrupt_id:
        raise ValidationError(
            "Active interrupt is missing an interrupt ID."
        )

    safe_comment = _sanitize_text(
        comment or "",
        MAX_INTERRUPT_COMMENT_CHARS,
    )

    safe_metadata = _sanitize_interrupt_metadata(metadata)

    resolved_at = _utc_now_iso()

    resolved_interrupt: dict[str, Any] = {
        **current_interrupt,
        "event": "resolved",
        "status": "resolved",
        "resolved_at": resolved_at,
        "decision": normalized_decision,
        "reviewer_id": normalized_reviewer_id,
        "comment": safe_comment,
        "decision_metadata": safe_metadata,
    }

    interrupt_history = _append_interrupt_history(
        state,
        resolved_interrupt,
    )

    state_updates: dict[str, Any] = {
        "approval_required": False,
        "approval_status": normalized_decision,
        "review_status": normalized_decision,
        "current_interrupt": None,
        "interrupt_history": interrupt_history,
        "approval_comment": safe_comment or None,
        "approved_by": normalized_reviewer_id,
        "approval_decided_at": resolved_at,
        "execution_logs": [
            (
                "INFO: Human review resolved with decision "
                f"'{normalized_decision}'."
            )
        ],
    }

    if normalized_decision == "approved":
        state_updates["current_error"] = None
        state_updates["error_step"] = None
        state_updates["error_code"] = None

    elif normalized_decision == "changes_requested":
        state_updates["current_error"] = (
            "Human reviewer requested changes."
        )
        state_updates["error_step"] = current_interrupt.get(
            "workflow_step"
        )
        state_updates["error_code"] = "review_changes_requested"
        state_updates["recoverable_error"] = True

    else:
        state_updates["current_error"] = (
            "Workflow rejected by human reviewer."
        )
        state_updates["error_step"] = current_interrupt.get(
            "workflow_step"
        )
        state_updates["error_code"] = "workflow_rejected"
        state_updates["recoverable_error"] = False

    logger.info(
        "workflow_interrupt_resolved interrupt_id=%s decision=%s "
        "execution_id=%s",
        interrupt_id,
        normalized_decision,
        state.get("execution_id"),
    )

    return state_updates


# ---------------------------------------------------------------------------
# Interrupt inspection
# ---------------------------------------------------------------------------


def is_interrupt_active(
    state: dict[str, Any],
) -> bool:
    """Return whether a workflow interrupt is awaiting human review.

    Args:
        state: Current workflow state.

    Returns:
        True when an interrupt with ``pending_review`` status exists.
    """
    if not isinstance(state, dict):
        return False

    current_interrupt = state.get("current_interrupt")

    if not isinstance(current_interrupt, dict):
        return False

    return current_interrupt.get("status") == "pending_review"


def get_active_interrupt(
    state: dict[str, Any],
) -> dict[str, Any] | None:
    """Return the active interrupt payload, if present.

    Args:
        state: Current workflow state.

    Returns:
        The active interrupt payload, or ``None`` when none is pending.
    """
    if not is_interrupt_active(state):
        return None

    current_interrupt = state.get("current_interrupt")

    if not isinstance(current_interrupt, dict):
        return None

    return current_interrupt


def get_interrupt_history(
    state: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return a copy of the bounded interrupt history.

    Args:
        state: Current workflow state.

    Returns:
        A new list, so callers cannot mutate the stored history.
    """
    if not isinstance(state, dict):
        return []

    interrupt_history = state.get("interrupt_history")

    if not isinstance(interrupt_history, list):
        return []

    return list(interrupt_history)