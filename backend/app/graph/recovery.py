"""Recovery policy for the AgenticBridge workflow."""


from __future__ import annotations


import math
import re
from datetime import UTC, datetime
from typing import Any, Final, Literal


from app.core.enums import JobStatus, WorkflowStep
from app.core.exceptions import (
    AppError,
    AuthenticationError,
    AuthorizationError,
    ExternalProviderError,
    ProviderTimeoutError,
    RateLimitError,
    ValidationError,
    WorkflowStateError,
)



ERROR_CODE_PROVIDER_TIMEOUT: Final[str] = "provider_timeout"
ERROR_CODE_PROVIDER_UNAVAILABLE: Final[str] = "provider_unavailable"
ERROR_CODE_RATE_LIMIT: Final[str] = "rate_limit"
ERROR_CODE_VALIDATION_FAILED: Final[str] = "validation_failed"
ERROR_CODE_AUTHENTICATION: Final[str] = "authentication_error"
ERROR_CODE_AUTHORIZATION: Final[str] = "authorization_error"
ERROR_CODE_INVALID_STATE: Final[str] = "invalid_workflow_state"
ERROR_CODE_UNEXPECTED: Final[str] = "unexpected_error"
ERROR_CODE_WORKFLOW_CANCELLED: Final[str] = "workflow_cancelled"
ERROR_CODE_REVIEW_CHANGES_REQUESTED: Final[str] = (
    "review_changes_requested"
)



MAX_ERROR_CODE_CHARS: Final[int] = 100
MAX_ERROR_MESSAGE_CHARS: Final[int] = 2000
MAX_CANCELLATION_REASON_CHARS: Final[int] = 1000
MAX_RECOVERY_HISTORY_ENTRIES: Final[int] = 20


DEFAULT_RETRY_BACKOFF_SECONDS: Final[float] = 2.0
MAX_RETRY_BACKOFF_SECONDS: Final[float] = 60.0



SAFE_RECOVERABLE_FAILURE_MESSAGE: Final[str] = (
    "A recoverable workflow failure was recorded."
)


SAFE_BLOCKING_FAILURE_MESSAGE: Final[str] = (
    "A workflow failure was recorded."
)


SAFE_HUMAN_REVIEW_MESSAGE: Final[str] = (
    "Human review is required."
)


SAFE_CANCELLATION_MESSAGE: Final[str] = (
    "Workflow execution was cancelled."
)



_RECOVERABLE_ERROR_CODES: Final[frozenset[str]] = frozenset(
    {
        ERROR_CODE_PROVIDER_TIMEOUT,
        ERROR_CODE_PROVIDER_UNAVAILABLE,
        ERROR_CODE_RATE_LIMIT,
        ERROR_CODE_VALIDATION_FAILED,
    }
)


_FAIL_CLOSED_ERROR_CODES: Final[frozenset[str]] = frozenset(
    {
        ERROR_CODE_AUTHENTICATION,
        ERROR_CODE_AUTHORIZATION,
        ERROR_CODE_INVALID_STATE,
    }
)


_ERROR_CODE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^[a-z][a-z0-9_]*$"
)



RecoveryAction = Literal[
    "retry",
    "human_review",
    "cancel",
    "fail",
    "resume",
]



def _utc_now() -> datetime:
    return datetime.now(UTC)



def _utc_now_iso() -> str:
    return _utc_now().isoformat()



def _safe_get(
    state: dict[str, Any],
    key: str,
    default: Any = None,
) -> Any:
    if not isinstance(state, dict):
        return default


    return state.get(key, default)



def _is_truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value


    if isinstance(value, str):
        return value.strip().lower() in {
            "true",
            "1",
            "yes",
            "y",
        }


    return False



def _has_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())



def _normalize_status(value: Any) -> str | None:
    if not isinstance(value, str):
        return None


    normalized = value.strip().lower()


    if not normalized or len(normalized) > 100:
        return None


    return normalized



def _normalize_non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None


    return value if value >= 0 else None



def _normalize_non_negative_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None


    if isinstance(value, float) and not math.isfinite(value):
        return None


    number = float(value)


    return number if number >= 0 else None



def _bounded_text(value: Any, max_chars: int) -> str | None:
    if not isinstance(value, str):
        return None


    normalized = value.strip()


    if not normalized:
        return None


    return normalized[:max_chars]



def _require_aware_datetime(
    value: datetime | None,
) -> datetime:
    if value is None:
        return _utc_now()


    if not isinstance(value, datetime):
        raise ValidationError(
            "A valid datetime is required."
        )


    if value.tzinfo is None:
        raise ValidationError(
            "A timezone-aware datetime is required."
        )


    return value



def normalize_error_code(value: Any) -> str:
    """Normalize and validate a stable workflow error-code identifier."""


    if not isinstance(value, str):
        raise ValidationError(
            "Error code must be a string."
        )


    normalized = value.strip().lower()


    if (
        not normalized
        or len(normalized) > MAX_ERROR_CODE_CHARS
        or not _ERROR_CODE_PATTERN.fullmatch(normalized)
    ):
        raise ValidationError(
            "Error code is invalid."
        )


    return normalized



def sanitize_error_message(value: Any) -> str:
    """Return a bounded, client-safe workflow error message."""


    if not _has_text(value):
        return "An unexpected workflow error occurred."


    message = str(value).strip()


    message = re.sub(
        r"traceback[\s\S]*",
        "",
        message,
        flags=re.IGNORECASE,
    )
    message = re.sub(
        r"file\s+[\"']?.+[\"']?,\s*line\s+\d+",
        "",
        message,
        flags=re.IGNORECASE,
    )
    message = re.sub(
        r"(?i)(api[_-]?key|authorization|bearer\s+[^\s]+|password|secret|token)\s*[:=]\s*\S+",
        "[redacted]",
        message,
    )
    message = re.sub(
        r"(?i)(postgresql|postgres|mysql|redis|mongodb)\+?\S*://\S+",
        "[redacted]",
        message,
    )


    message = message.strip()


    if not message:
        return "An unexpected workflow error occurred."


    return message[:MAX_ERROR_MESSAGE_CHARS]



def sanitize_recovery_metadata(
    value: Any,
) -> dict[str, Any]:
    """Return only explicitly safe, bounded recovery metadata."""


    if not isinstance(value, dict):
        return {}


    safe: dict[str, Any] = {}


    status_code = value.get("status_code")


    if (
        isinstance(status_code, int)
        and not isinstance(status_code, bool)
    ):
        safe["status_code"] = status_code


    retry_count = value.get("retry_count")


    if (
        isinstance(retry_count, int)
        and not isinstance(retry_count, bool)
        and retry_count >= 0
    ):
        safe["retry_count"] = retry_count


    duration_ms = value.get("duration_ms")


    if (
        isinstance(duration_ms, (int, float))
        and not isinstance(duration_ms, bool)
        and math.isfinite(float(duration_ms))
    ):
        safe["duration_ms"] = float(duration_ms)


    recoverable = value.get("recoverable")


    if isinstance(recoverable, bool):
        safe["recoverable"] = recoverable


    return safe



def is_recoverable_error_code(value: Any) -> bool:
    """Return whether an error code is explicitly eligible for retry."""


    try:
        normalized = normalize_error_code(value)
    except ValidationError:
        return False


    return normalized in _RECOVERABLE_ERROR_CODES



def is_cancel_requested(state: dict[str, Any]) -> bool:
    return (
        _is_truthy(_safe_get(state, "cancel_requested"))
        or _normalize_status(
            _safe_get(state, "workflow_status")
        )
        == JobStatus.CANCELLED.value
    )



def has_error(state: dict[str, Any]) -> bool:
    return (
        _has_text(state.get("current_error"))
        or state.get("error_code") is not None
    )



def is_recoverable(state: dict[str, Any]) -> bool:
    return (
        has_error(state)
        and _is_truthy(
            state.get("recoverable_error")
        )
    )



def is_terminal_failure(state: dict[str, Any]) -> bool:
    status = _normalize_status(
        _safe_get(state, "workflow_status")
    )


    return status in {
        JobStatus.FAILED.value,
        JobStatus.TIMED_OUT.value,
    }



def is_terminal_state(state: dict[str, Any]) -> bool:
    status = _normalize_status(
        _safe_get(state, "workflow_status")
    )


    return status in {
        JobStatus.FAILED.value,
        JobStatus.TIMED_OUT.value,
        JobStatus.COMPLETED.value,
        JobStatus.PARTIALLY_COMPLETED.value,
        JobStatus.CANCELLED.value,
    }


def is_pending_review(state: dict[str, Any]) -> bool:
    """Return whether approval or review is still pending."""


    return (
        _is_truthy(
            _safe_get(state, "approval_required")
        )
        or _normalize_status(
            _safe_get(state, "approval_status")
        )
        == "pending"
        or _normalize_status(
            _safe_get(state, "review_status")
        )
        == "pending_approval"
    )



def has_active_review_boundary(state: dict[str, Any]) -> bool:
    """Return whether an actual human-review boundary is active."""


    current_interrupt = _safe_get(
        state,
        "current_interrupt",
    )


    if (
        isinstance(current_interrupt, dict)
        and current_interrupt.get("status")
        == "pending_review"
    ):
        return True


    review_status = _normalize_status(
        _safe_get(state, "review_status")
    )


    return review_status == "pending_approval"


def is_review_changes_requested(
    state: dict[str, Any],
    *,
    error_code: str | None = None,
) -> bool:
    """Return whether a reviewer requested changes."""


    if error_code == ERROR_CODE_REVIEW_CHANGES_REQUESTED:
        return True


    review_status = _normalize_status(
        _safe_get(state, "review_status")
    )

    return review_status in {
        "changes_requested",
        "request_changes",
    }

def get_retry_policy(state: dict[str, Any]) -> dict[str, Any]:
    """Return a safe, bounded retry-policy snapshot."""


    if not isinstance(state, dict):
        raise ValidationError(
            "Workflow state must be an object."
        )


    retry_count = _normalize_non_negative_int(
        state.get("retry_count")
    )
    max_retries = _normalize_non_negative_int(
        state.get("max_retries")
    )


    if retry_count is None or max_retries is None:
        return {
            "retry_count": retry_count or 0,
            "max_retries": max_retries or 0,
            "remaining_attempts": 0,
            "retries_exhausted": True,
        }


    remaining = max(0, max_retries - retry_count)


    return {
        "retry_count": retry_count,
        "max_retries": max_retries,
        "remaining_attempts": remaining,
        "retries_exhausted": retry_count >= max_retries,
    }



def calculate_retry_backoff(
    *,
    retry_count: int,
    base_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
    max_backoff_seconds: float = MAX_RETRY_BACKOFF_SECONDS,
) -> float:
    """Calculate bounded exponential retry backoff."""


    if (
        isinstance(retry_count, bool)
        or not isinstance(retry_count, int)
    ):
        raise ValidationError(
            "Retry count is invalid."
        )


    count = max(0, retry_count)


    base = _normalize_non_negative_number(
        base_backoff_seconds
    )


    if base is None:
        raise ValidationError(
            "Retry backoff base is invalid."
        )


    maximum = _normalize_non_negative_number(
        max_backoff_seconds
    )


    if maximum is None:
        raise ValidationError(
            "Retry backoff maximum is invalid."
        )


    delay = base * (2**count)


    return min(
        delay,
        maximum,
        MAX_RETRY_BACKOFF_SECONDS,
    )



def should_retry(
    state: dict[str, Any],
    *,
    error_code: str | None = None,
) -> bool:
    """Return whether the workflow may safely retry."""


    if not isinstance(state, dict):
        return False


    if is_cancel_requested(state):
        return False


    if is_terminal_state(state):
        return False


    if is_pending_review(state):
        return False


    effective_error_code = (
        error_code
        if error_code is not None
        else state.get("error_code")
    )


    if not is_recoverable_error_code(
        effective_error_code
    ):
        return False


    if not _is_truthy(
        state.get("recoverable_error")
    ):
        return False


    policy = get_retry_policy(state)


    return policy["remaining_attempts"] > 0



def classify_exception(
    exc: BaseException | None,
) -> tuple[str, bool, str]:
    """Classify an exception into a safe recovery record."""


    if not isinstance(exc, BaseException):
        return (
            ERROR_CODE_UNEXPECTED,
            False,
            "An unexpected workflow error occurred.",
        )


    retryable = _is_truthy(
        getattr(exc, "retryable", False)
    )


    if isinstance(exc, ProviderTimeoutError):
        return (
            ERROR_CODE_PROVIDER_TIMEOUT,
            retryable,
            "The workflow provider did not respond in time.",
        )


    if isinstance(exc, ExternalProviderError):
        return (
            ERROR_CODE_PROVIDER_UNAVAILABLE,
            retryable,
            "An external workflow provider is unavailable.",
        )


    if isinstance(exc, RateLimitError):
        return (
            ERROR_CODE_RATE_LIMIT,
            retryable,
            "The workflow provider rate limit was exceeded.",
        )


    if isinstance(exc, ValidationError):
        return (
            ERROR_CODE_VALIDATION_FAILED,
            False,
            "The workflow request was invalid.",
        )


    if isinstance(exc, AuthorizationError):
        return (
            ERROR_CODE_AUTHORIZATION,
            False,
            "The caller is not authorized to perform this operation.",
        )


    if isinstance(exc, AuthenticationError):
        return (
            ERROR_CODE_AUTHENTICATION,
            False,
            "Authentication is required or failed.",
        )


    if isinstance(exc, WorkflowStateError):
        return (
            ERROR_CODE_INVALID_STATE,
            False,
            "The workflow state is invalid.",
        )


    if isinstance(exc, AppError):
        return (
            ERROR_CODE_UNEXPECTED,
            False,
            "The workflow could not be completed.",
        )


    return (
        ERROR_CODE_UNEXPECTED,
        False,
        "An unexpected workflow error occurred.",
    )



def _sanitize_history_entry(
    value: Any,
) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None


    recorded_at = value.get("recorded_at")


    if (
        not isinstance(recorded_at, str)
        or not recorded_at.strip()
    ):
        return None


    try:
        error_code = normalize_error_code(
            value.get("error_code")
        )
    except ValidationError:
        return None


    return {
        "recorded_at": recorded_at,
        "error_code": error_code,
        "message": "A workflow failure was recorded.",
    }



def _append_recovery_history(
    state: dict[str, Any],
    *,
    message: str,
    error_code: str,
    recorded_at: datetime,
) -> list[dict[str, Any]]:
    existing = state.get("recovery_history")
    history: list[dict[str, Any]] = []


    if isinstance(existing, list):
        for entry in existing:
            sanitized = _sanitize_history_entry(entry)


            if sanitized is not None:
                history.append(sanitized)


    history.append(
        {
            "recorded_at": recorded_at.isoformat(),
            "error_code": error_code,
            "message": message,
        }
    )


    return history[-MAX_RECOVERY_HISTORY_ENTRIES:]



def record_recoverable_failure(
    state: dict[str, Any],
    *,
    message: str,
    error_step: WorkflowStep | None = None,
    error_code: str,
    recorded_at: datetime | None = None,
) -> dict[str, Any]:
    """Record a recoverable workflow failure without mutating state."""


    if not isinstance(state, dict):
        raise ValidationError(
            "Workflow state must be an object."
        )


    normalized_code = normalize_error_code(error_code)


    if not is_recoverable_error_code(normalized_code):
        raise ValidationError(
            "Error code is not recoverable."
        )


    if not _has_text(message):
        raise ValidationError(
            "Failure message is required."
        )


    recorded = _require_aware_datetime(recorded_at)


    return {
        "current_error": SAFE_RECOVERABLE_FAILURE_MESSAGE,
        "error_code": normalized_code,
        "error_step": error_step,
        "error_occurred_at": recorded.isoformat(),
        "recoverable_error": True,
        "workflow_status": JobStatus.PROCESSING,
        "status": JobStatus.PROCESSING,
        "recovery_history": _append_recovery_history(
            state,
            message=SAFE_RECOVERABLE_FAILURE_MESSAGE,
            error_code=normalized_code,
            recorded_at=recorded,
        ),
    }



def record_blocking_failure(
    state: dict[str, Any],
    *,
    message: str,
    error_step: WorkflowStep | None = None,
    error_code: str | None = None,
    recorded_at: datetime | None = None,
) -> dict[str, Any]:
    """Record a non-recoverable workflow failure without mutating state."""


    if not isinstance(state, dict):
        raise ValidationError(
            "Workflow state must be an object."
        )


    try:
        normalized_code = normalize_error_code(error_code)
    except ValidationError:
        normalized_code = ERROR_CODE_UNEXPECTED


    if not _has_text(message):
        raise ValidationError(
            "Failure message is required."
        )


    recorded = _require_aware_datetime(recorded_at)


    return {
        "current_error": SAFE_BLOCKING_FAILURE_MESSAGE,
        "error_code": normalized_code,
        "error_step": error_step,
        "error_occurred_at": recorded.isoformat(),
        "recoverable_error": False,
        "workflow_status": JobStatus.FAILED,
        "status": JobStatus.FAILED,
        "recovery_history": _append_recovery_history(
            state,
            message=SAFE_BLOCKING_FAILURE_MESSAGE,
            error_code=normalized_code,
            recorded_at=recorded,
        ),
    }



def prepare_retry(
    state: dict[str, Any],
    *,
    error_step: WorkflowStep | None = None,
    message: str | None = None,
    recorded_at: datetime | None = None,
) -> dict[str, Any]:
    """Prepare a bounded retry update for an eligible workflow."""


    if not isinstance(state, dict):
        raise ValidationError(
            "Workflow state must be an object."
        )


    if not should_retry(state):
        raise ValidationError(
            "Workflow retry is not permitted."
        )


    retry_count = _normalize_non_negative_int(
        state.get("retry_count")
    )


    if retry_count is None:
        retry_count = 0


    base_backoff = _normalize_non_negative_number(
        state.get("retry_base_backoff_seconds")
    )


    if base_backoff is None:
        base_backoff = _normalize_non_negative_number(
            state.get("retry_backoff_seconds")
        )


    if base_backoff is None:
        base_backoff = DEFAULT_RETRY_BACKOFF_SECONDS


    recorded = _require_aware_datetime(recorded_at)


    return {
        "retry_count": retry_count + 1,
        "retry_base_backoff_seconds": base_backoff,
        "retry_backoff_seconds": calculate_retry_backoff(
            retry_count=retry_count,
            base_backoff_seconds=base_backoff,
        ),
        "last_retry_at": recorded.isoformat(),
        "current_error": None,
        "error_code": None,
        "error_step": None,
        "error_occurred_at": None,
        "recoverable_error": False,
        "workflow_status": JobStatus.PROCESSING,
        "status": JobStatus.PROCESSING,
    }



def prepare_human_review(
    state: dict[str, Any],
    *,
    reason: str,
    error_step: WorkflowStep | None = None,
    error_code: str | None = None,
    recorded_at: datetime | None = None,
) -> dict[str, Any]:
    """Prepare a human-review update for a workflow."""


    if not isinstance(state, dict):
        raise ValidationError(
            "Workflow state must be an object."
        )


    if not _has_text(reason):
        raise ValidationError(
            "Review reason is required."
        )


    try:
        normalized_code = normalize_error_code(error_code)
    except ValidationError:
        normalized_code = ERROR_CODE_VALIDATION_FAILED


    recorded = _require_aware_datetime(recorded_at)


    return {
        "approval_required": True,
        "approval_status": "pending",
        "review_status": "pending_approval",
        "current_error": SAFE_HUMAN_REVIEW_MESSAGE,
        "error_code": normalized_code,
        "error_step": error_step,
        "error_occurred_at": recorded.isoformat(),
        "recoverable_error": False,
        "recovery_history": _append_recovery_history(
            state,
            message=SAFE_HUMAN_REVIEW_MESSAGE,
            error_code=normalized_code,
            recorded_at=recorded,
        ),
    }



def prepare_resume_after_review(
    state: dict[str, Any],
    *,
    reviewer_id: str,
    comment: str | None = None,
    recorded_at: datetime | None = None,
) -> dict[str, Any]:
    """Prepare a post-review resume update for a workflow."""


    if not isinstance(state, dict):
        raise ValidationError(
            "Workflow state must be an object."
        )


    if not _has_text(reviewer_id):
        raise ValidationError(
            "Reviewer ID is required."
        )


    status = _normalize_status(
        state.get("workflow_status")
    )


    if status in {
        JobStatus.CANCELLED.value,
        JobStatus.COMPLETED.value,
        JobStatus.PARTIALLY_COMPLETED.value,
    }:
        raise ValidationError(
            "A terminal workflow cannot be resumed."
        )


    recorded = _require_aware_datetime(recorded_at)


    return {
        "approval_required": False,
        "approval_status": "approved",
        "review_status": "approved",
        "approved_by": reviewer_id,
        "approved_at": recorded.isoformat(),
        "approval_comment": None,
        "current_error": None,
        "error_code": None,
        "error_step": None,
        "error_occurred_at": None,
        "recoverable_error": False,
        "workflow_status": JobStatus.PROCESSING,
        "status": JobStatus.PROCESSING,
    }



def prepare_cancellation(
    state: dict[str, Any],
    *,
    cancelled_by: str,
    reason: str | None = None,
    recorded_at: datetime | None = None,
) -> dict[str, Any]:
    """Prepare a safe cancellation outcome."""


    if not isinstance(state, dict):
        raise ValidationError(
            "Workflow state must be an object."
        )


    if not _has_text(cancelled_by):
        raise ValidationError(
            "Cancelled-by actor is required."
        )


    status = _normalize_status(
        state.get("workflow_status")
    )


    if status == JobStatus.COMPLETED.value:
        raise ValidationError(
            "A completed workflow cannot be cancelled."
        )


    if reason is not None and not _has_text(reason):
        raise ValidationError(
            "Cancellation reason is invalid."
        )


    recorded = _require_aware_datetime(recorded_at)


    return {
        "cancel_requested": True,
        "cancelled_by": cancelled_by,
        "cancellation_reason": SAFE_CANCELLATION_MESSAGE,
        "cancelled_at": recorded.isoformat(),
        "workflow_status": JobStatus.CANCELLED,
        "status": JobStatus.CANCELLED,
        "current_error": SAFE_CANCELLATION_MESSAGE,
        "error_code": ERROR_CODE_WORKFLOW_CANCELLED,
        "error_occurred_at": recorded.isoformat(),
        "recoverable_error": False,
        "approval_required": False,
        "recovery_history": _append_recovery_history(
            state,
            message=SAFE_CANCELLATION_MESSAGE,
            error_code=ERROR_CODE_WORKFLOW_CANCELLED,
            recorded_at=recorded,
        ),
    }


def decide_recovery_action(
    state: dict[str, Any],
) -> RecoveryAction:
    """Decide the next recovery action for a workflow state."""


    if not isinstance(state, dict):
        return "fail"


    if is_cancel_requested(state):
        return "cancel"


    if has_active_review_boundary(state):
        return "human_review"


    status = _normalize_status(
        state.get("workflow_status")
    )


    if status in {
        JobStatus.FAILED.value,
        JobStatus.TIMED_OUT.value,
    }:
        return "fail"


    if not has_error(state):
        return "resume"


    error_code = state.get("error_code")


    try:
        normalized_code = normalize_error_code(error_code)
    except ValidationError:
        return "human_review"


    if normalized_code in _FAIL_CLOSED_ERROR_CODES:
        return "fail"


    if _is_truthy(
        state.get("recoverable_error")
    ):
        policy = get_retry_policy(state)


        if policy["remaining_attempts"] > 0:
            return "retry"


        return "human_review"


    if normalized_code == ERROR_CODE_VALIDATION_FAILED:
        return "fail"


    return "human_review"


__all__ = [
    "DEFAULT_RETRY_BACKOFF_SECONDS",
    "ERROR_CODE_AUTHENTICATION",
    "ERROR_CODE_AUTHORIZATION",
    "ERROR_CODE_INVALID_STATE",
    "ERROR_CODE_PROVIDER_TIMEOUT",
    "ERROR_CODE_PROVIDER_UNAVAILABLE",
    "ERROR_CODE_RATE_LIMIT",
    "ERROR_CODE_REVIEW_CHANGES_REQUESTED",
    "ERROR_CODE_UNEXPECTED",
    "ERROR_CODE_VALIDATION_FAILED",
    "ERROR_CODE_WORKFLOW_CANCELLED",
    "MAX_CANCELLATION_REASON_CHARS",
    "MAX_ERROR_CODE_CHARS",
    "MAX_ERROR_MESSAGE_CHARS",
    "MAX_RECOVERY_HISTORY_ENTRIES",
    "MAX_RETRY_BACKOFF_SECONDS",
    "RecoveryAction",
    "calculate_retry_backoff",
    "classify_exception",
    "decide_recovery_action",
    "get_retry_policy",
    "is_cancel_requested",
    "is_recoverable",
    "is_recoverable_error_code",
    "is_review_changes_requested",
    "is_terminal_failure",
    "is_pending_review",
    "normalize_error_code",
    "prepare_cancellation",
    "prepare_human_review",
    "prepare_resume_after_review",
    "prepare_retry",
    "record_blocking_failure",
    "record_recoverable_failure",
    "sanitize_error_message",
    "sanitize_recovery_metadata",
    "should_retry",
]