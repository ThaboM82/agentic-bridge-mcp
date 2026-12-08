"""Request, user, tenant, workflow, and job logging context.

Context variables are safe for asyncio: each request, task, and workflow
execution receives its own isolated context, preventing IDs from leaking
between concurrent requests.

Use these helpers in middleware, LangGraph nodes, background jobs, and service
layers so every log line can be correlated back to a request, tenant, user,
workflow execution, ingestion job, or external provider call.
"""

from __future__ import annotations

import re
import uuid
from contextvars import ContextVar
from typing import Any
from uuid import UUID

import structlog

from app.core.exceptions import ValidationError


# ---------------------------------------------------------------------------
# Context variables
# ---------------------------------------------------------------------------

request_id_var: ContextVar[str] = ContextVar("request_id", default="")
correlation_id_var: ContextVar[str] = ContextVar(
    "correlation_id",
    default="",
)
user_id_var: ContextVar[str] = ContextVar("user_id", default="")
tenant_id_var: ContextVar[str] = ContextVar("tenant_id", default="")
workflow_id_var: ContextVar[str] = ContextVar(
    "workflow_id",
    default="",
)
workflow_step_var: ContextVar[str] = ContextVar(
    "workflow_step",
    default="",
)
job_id_var: ContextVar[str] = ContextVar("job_id", default="")
document_id_var: ContextVar[str] = ContextVar(
    "document_id",
    default="",
)
provider_var: ContextVar[str] = ContextVar("provider", default="")
model_var: ContextVar[str] = ContextVar("model", default="")
operation_var: ContextVar[str] = ContextVar("operation", default="")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

_SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")

_SENSITIVE_VALUE_PATTERN = re.compile(
    r"(?i)(?:password|passwd|secret|token|api[_-]?key|apikey|"
    r"authorization|bearer|credential|private[_-]?key)"
)

REDACTED_VALUE = "[REDACTED]"

_UNSET = object()


def _is_sensitive_value(value: str) -> bool:
    """Return whether a value appears to contain sensitive material."""
    return bool(_SENSITIVE_VALUE_PATTERN.search(value))


def _safe_context_value(
    value: Any,
    field_name: str,
    *,
    required: bool = False,
) -> str:
    """
    Validate, normalize, or redact a value before adding it to log context.

    Args:
        value: Value supplied by the caller.
        field_name: Field name used in error messages.
        required: Whether an empty value is allowed.

    Returns:
        A safe context value, or an empty string when optional and absent.

    Raises:
        ValidationError: If a required value is missing or a value is
            malformed or oversized.
    """
    if value is _UNSET:
        if required:
            raise ValidationError(
                f"{field_name} is required."
            )

        return ""

    if value is None:
        if required:
            raise ValidationError(
                f"{field_name} is required."
            )

        return ""

    if isinstance(value, UUID):
        value = str(value)

    if not isinstance(value, str):
        raise ValidationError(
            f"{field_name} must be a string."
        )

    normalized = value.strip()

    if not normalized:
        if required:
            raise ValidationError(
                f"{field_name} is required."
            )

        return ""

    if _is_sensitive_value(normalized):
        return REDACTED_VALUE

    if len(normalized) > 128:
        raise ValidationError(
            f"{field_name} exceeds the maximum allowed length of 128."
        )

    if not _SAFE_ID_PATTERN.fullmatch(normalized):
        raise ValidationError(
            f"{field_name} may contain only letters, numbers, underscores, "
            "hyphens, colons, and periods."
        )

    return normalized


def _required_context_value(
    value: Any,
    field_name: str,
) -> str:
    """
    Require a non-empty, safely formatted context value.

    Args:
        value: Value supplied by the caller.
        field_name: Field name used in error messages.

    Returns:
        The normalized value.

    Raises:
        ValidationError: If the value is missing or invalid.
    """
    return _safe_context_value(
        value,
        field_name,
        required=True,
    )


def _optional_context_value(
    value: Any,
    field_name: str,
) -> str:
    """
    Validate an optional, safely formatted context value.

    Args:
        value: Value supplied by the caller.
        field_name: Field name used in error messages.

    Returns:
        The normalized value, or an empty string when omitted.

    Raises:
        ValidationError: If a supplied value is invalid.
    """
    return _safe_context_value(
        value,
        field_name,
    )


def _bind_contextvars(**values: str) -> None:
    """Bind only non-empty values to structlog's context-local storage."""
    non_empty_values = {
        key: value
        for key, value in values.items()
        if value
    }

    if non_empty_values:
        structlog.contextvars.bind_contextvars(**non_empty_values)


# ---------------------------------------------------------------------------
# ID generation
# ---------------------------------------------------------------------------

def generate_request_id() -> str:
    """Generate a new opaque request identifier."""
    return f"req_{uuid.uuid4().hex[:24]}"


def generate_correlation_id() -> str:
    """Generate a correlation ID for a logical business operation."""
    return f"corr_{uuid.uuid4().hex[:24]}"


def generate_workflow_id() -> str:
    """Generate a workflow execution identifier."""
    return f"wf_{uuid.uuid4().hex[:24]}"


def generate_job_id() -> str:
    """Generate an asynchronous job identifier."""
    return f"job_{uuid.uuid4().hex[:24]}"


def generate_document_id() -> str:
    """Generate a document correlation identifier."""
    return f"doc_{uuid.uuid4().hex[:24]}"


# ---------------------------------------------------------------------------
# Request context
# ---------------------------------------------------------------------------

def bind_request_context(
    request_id: str | UUID | None | Any = _UNSET,
    *,
    correlation_id: str | UUID | None | Any = _UNSET,
    user_id: str | None | Any = _UNSET,
    tenant_id: str | None | Any = _UNSET,
    workflow_id: str | UUID | None | Any = _UNSET,
) -> str:
    """
    Initialize request-scoped logging context.

    Call this once in request middleware before downstream handlers execute.

    Args:
        request_id: Optional request ID. A new ID is generated when omitted.
        correlation_id: Optional correlation ID.
        user_id: Optional authenticated user ID.
        tenant_id: Optional tenant ID.
        workflow_id: Optional workflow execution ID.

    Returns:
        The request ID bound to the current context.

    Raises:
        ValidationError: If a supplied value is missing, empty, malformed, or
            oversized.
    """
    if request_id is _UNSET:
        safe_request_id = generate_request_id()
    else:
        safe_request_id = _required_context_value(
            request_id,
            "request_id",
        )

    structlog.contextvars.clear_contextvars()

    request_id_var.set(safe_request_id)

    safe_correlation_id = _optional_context_value(
        correlation_id,
        "correlation_id",
    )
    safe_user_id = _required_context_value(
        user_id,
        "user_id",
    )
    safe_tenant_id = _required_context_value(
        tenant_id,
        "tenant_id",
    )
    safe_workflow_id = _optional_context_value(
        workflow_id,
        "workflow_id",
    )

    correlation_id_var.set(safe_correlation_id)
    user_id_var.set(safe_user_id)
    tenant_id_var.set(safe_tenant_id)
    workflow_id_var.set(safe_workflow_id)

    _bind_contextvars(
        request_id=safe_request_id,
        correlation_id=safe_correlation_id,
        user_id=safe_user_id,
        tenant_id=safe_tenant_id,
        workflow_id=safe_workflow_id,
    )

    return safe_request_id


def get_request_id() -> str:
    """Return the current request ID."""
    return request_id_var.get()


def get_correlation_id() -> str:
    """Return the current correlation ID."""
    return correlation_id_var.get()


def get_user_id() -> str:
    """Return the authenticated user ID, if available."""
    return user_id_var.get()


def get_tenant_id() -> str:
    """Return the current tenant ID, if available."""
    return tenant_id_var.get()


def get_logging_context() -> dict[str, str]:
    """Return all currently bound context values."""
    return {
        "request_id": request_id_var.get(),
        "correlation_id": correlation_id_var.get(),
        "user_id": user_id_var.get(),
        "tenant_id": tenant_id_var.get(),
        "workflow_id": workflow_id_var.get(),
        "workflow_step": workflow_step_var.get(),
        "job_id": job_id_var.get(),
        "document_id": document_id_var.get(),
        "provider": provider_var.get(),
        "model": model_var.get(),
        "operation": operation_var.get(),
    }


# ---------------------------------------------------------------------------
# Workflow context
# ---------------------------------------------------------------------------

def bind_workflow_context(
    workflow_id: str | UUID | None | Any = _UNSET,
    *,
    workflow_step: str | None | Any = _UNSET,
    tenant_id: str | None | Any = _UNSET,
    user_id: str | None | Any = _UNSET,
) -> str:
    """
    Attach workflow execution context to subsequent logs.

    Args:
        workflow_id: Optional workflow execution ID. A new ID is generated
            when omitted.
        workflow_step: Optional workflow step.
        tenant_id: Optional tenant ID.
        user_id: Optional user ID.

    Returns:
        The workflow ID bound to the current context.

    Raises:
        ValidationError: If a supplied value is empty, malformed, or oversized.
    """
    if workflow_id is _UNSET:
        safe_workflow_id = generate_workflow_id()
    else:
        safe_workflow_id = _required_context_value(
            workflow_id,
            "workflow_id",
        )

    workflow_id_var.set(safe_workflow_id)

    safe_step = _optional_context_value(
        workflow_step,
        "workflow_step",
    )
    safe_tenant_id = _optional_context_value(
        tenant_id,
        "tenant_id",
    )
    safe_user_id = _optional_context_value(
        user_id,
        "user_id",
    )

    if safe_step:
        workflow_step_var.set(safe_step)

    if safe_tenant_id:
        tenant_id_var.set(safe_tenant_id)

    if safe_user_id:
        user_id_var.set(safe_user_id)

    _bind_contextvars(
        workflow_id=safe_workflow_id,
        workflow_step=safe_step,
        tenant_id=safe_tenant_id,
        user_id=safe_user_id,
    )

    return safe_workflow_id


def get_workflow_id() -> str:
    """Return the current workflow execution ID."""
    return workflow_id_var.get()


def get_workflow_step() -> str:
    """Return the current workflow step."""
    return workflow_step_var.get()


def bind_workflow_step(
    workflow_step: str | None | Any = _UNSET,
) -> str:
    """
    Update the current workflow step in logging context.

    Args:
        workflow_step: Workflow step name.

    Returns:
        The normalized workflow step.

    Raises:
        ValidationError: If the workflow step is missing or invalid.
    """
    safe_step = _required_context_value(
        workflow_step,
        "workflow_step",
    )

    workflow_step_var.set(safe_step)
    structlog.contextvars.bind_contextvars(
        workflow_step=safe_step,
    )

    return safe_step


# ---------------------------------------------------------------------------
# Job and document context
# ---------------------------------------------------------------------------

def bind_job_context(
    job_id: str | UUID | None | Any = _UNSET,
    *,
    workflow_id: str | UUID | None | Any = _UNSET,
    tenant_id: str | None | Any = _UNSET,
) -> str:
    """
    Attach an asynchronous job to the current logging context.

    Args:
        job_id: Optional job ID. A new ID is generated when omitted.
        workflow_id: Optional workflow execution ID.
        tenant_id: Optional tenant ID.

    Returns:
        The job ID bound to the current context.

    Raises:
        ValidationError: If a supplied value is empty, malformed, or oversized.
    """
    if job_id is _UNSET:
        safe_job_id = generate_job_id()
    else:
        safe_job_id = _required_context_value(
            job_id,
            "job_id",
        )

    job_id_var.set(safe_job_id)

    safe_workflow_id = _optional_context_value(
        workflow_id,
        "workflow_id",
    )
    safe_tenant_id = _optional_context_value(
        tenant_id,
        "tenant_id",
    )

    if safe_workflow_id:
        workflow_id_var.set(safe_workflow_id)

    if safe_tenant_id:
        tenant_id_var.set(safe_tenant_id)

    _bind_contextvars(
        job_id=safe_job_id,
        workflow_id=safe_workflow_id,
        tenant_id=safe_tenant_id,
    )

    return safe_job_id


def get_job_id() -> str:
    """Return the current asynchronous job ID."""
    return job_id_var.get()


def bind_document_context(
    document_id: str | UUID | None | Any = _UNSET,
) -> str:
    """
    Attach a document ID to the current logging context.

    Args:
        document_id: Optional document ID. A new ID is generated when omitted.

    Returns:
        The document ID bound to the current context.

    Raises:
        ValidationError: If a supplied document ID is empty, malformed, or
            oversized.
    """
    if document_id is _UNSET:
        safe_document_id = generate_document_id()
    else:
        safe_document_id = _required_context_value(
            document_id,
            "document_id",
        )

    document_id_var.set(safe_document_id)
    structlog.contextvars.bind_contextvars(
        document_id=safe_document_id,
    )

    return safe_document_id


def get_document_id() -> str:
    """Return the current document ID."""
    return document_id_var.get()


# ---------------------------------------------------------------------------
# LLM provider context
# ---------------------------------------------------------------------------

def bind_llm_context(
    provider: str | None | Any = _UNSET,
    *,
    model: str | None | Any = _UNSET,
    operation: str | None | Any = _UNSET,
) -> dict[str, str]:
    """
    Attach language-model provider and model metadata to logging context.

    Never bind API keys, prompts, raw completions, or customer content here.

    Args:
        provider: Required LLM provider name.
        model: Optional model name.
        operation: Optional logical operation name, such as ``completion``.

    Returns:
        The provider, model, and operation values bound to context.

    Raises:
        ValidationError: If a supplied value is empty, malformed, or oversized.
    """
    safe_provider = _required_context_value(
        provider,
        "provider",
    )
    safe_model = _required_context_value(
        model,
        "model",
    )
    safe_operation = _optional_context_value(
        operation,
        "operation",
    )

    provider_var.set(safe_provider)

    if safe_model:
        model_var.set(safe_model)

    if safe_operation:
        operation_var.set(safe_operation)

    _bind_contextvars(
        provider=safe_provider,
        model=safe_model,
        operation=safe_operation,
    )

    return {
        "provider": safe_provider,
        "model": safe_model,
        "operation": safe_operation,
    }


def get_llm_context() -> dict[str, str]:
    """Return current language-model context values."""
    return {
        "provider": provider_var.get(),
        "model": model_var.get(),
        "operation": operation_var.get(),
    }


# ---------------------------------------------------------------------------
# Temporary context
# ---------------------------------------------------------------------------

def bind_temporary_context(**values: Any) -> dict[str, str]:
    """
    Bind temporary structured values for the current execution context.

    Values are converted to strings and bounded to 256 characters. Do not use
    this for secrets, raw prompts, tokens, passwords, or large payloads.

    Returns:
        The safe values that were bound.
    """
    safe_values: dict[str, str] = {}

    for key, value in values.items():
        normalized_key = _safe_context_value(
            str(key),
            "context key",
        )

        if not normalized_key:
            continue

        if value is None:
            continue

        normalized_value = str(value).strip()[:256]

        if _is_sensitive_value(normalized_value):
            normalized_value = REDACTED_VALUE

        safe_values[normalized_key] = normalized_value

    if safe_values:
        structlog.contextvars.bind_contextvars(**safe_values)

    return safe_values


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------

def clear_logging_context() -> None:
    """Clear all request-scoped logging context."""
    structlog.contextvars.clear_contextvars()

    request_id_var.set("")
    correlation_id_var.set("")
    user_id_var.set("")
    tenant_id_var.set("")
    workflow_id_var.set("")
    workflow_step_var.set("")
    job_id_var.set("")
    document_id_var.set("")
    provider_var.set("")
    model_var.set("")
    operation_var.set("")