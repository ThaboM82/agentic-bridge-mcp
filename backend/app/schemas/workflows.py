"""Workflow API schemas.


This module defines request and response models for workflow execution,
status retrieval, cancellation, and human review operations.


The schemas provide a stable API contract while allowing workflow services to
validate and normalize incoming requests before executing business logic.
"""


from __future__ import annotations


from datetime import datetime
from typing import Any, Literal


from pydantic import BaseModel, ConfigDict, Field, field_validator




MAX_BRIEF_ID_CHARS = 128
MAX_BRIEF_TEXT_CHARS = 100_000
MAX_TENANT_ID_CHARS = 128
MAX_USER_ID_CHARS = 128
MAX_EXECUTION_ID_CHARS = 128
MAX_STATUS_CHARS = 64
MAX_WORKFLOW_STEP_CHARS = 64
MAX_DETAIL_CHARS = 2_000
MAX_REASON_CHARS = 2_000
MAX_COMMENT_CHARS = 2_000
MAX_REVIEWER_ID_CHARS = 128
MAX_METADATA_JSON_CHARS = 16_000


WorkflowDecision = Literal[
    "approve",
    "reject",
    "request_changes",
]




def _normalize_identifier(
    value: str | None,
) -> str | None:
    """Normalize an optional identifier by trimming surrounding whitespace."""
    if value is None:
        return None


    normalized = value.strip()


    return normalized or None




def _validate_identifier(
    value: str | None,
    field_name: str,
    max_length: int,
) -> str | None:
    """Validate an optional identifier and enforce its maximum length."""
    normalized = _normalize_identifier(value)


    if normalized is None:
        return None


    if len(normalized) > max_length:
        raise ValueError(
            f"{field_name} exceeds the maximum allowed length "
            f"of {max_length} characters."
        )


    return normalized




def _validate_metadata(
    value: dict[str, Any] | None,
) -> dict[str, Any]:
    """Validate optional workflow metadata."""
    if value is None:
        return {}


    if not isinstance(value, dict):
        raise ValueError(
            "Metadata must be an object."
        )


    serialized_size = len(
        str(value),
    )


    if serialized_size > MAX_METADATA_JSON_CHARS:
        raise ValueError(
            "Metadata exceeds the maximum supported size."
        )


    return value




class WorkflowStartRequest(
    BaseModel,
):
    """
    Request model used to start a workflow execution.


    A workflow requires a brief identifier and the raw brief text supplied by
    the caller. Tenant and user context are optional at the schema layer so the
    service can apply authentication and tenant-isolation rules consistently.
    """


    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )


    brief_id: str = Field(
        ...,
        min_length=1,
        max_length=MAX_BRIEF_ID_CHARS,
        description=(
            "Identifier of the brief that initiated the workflow."
        ),
    )


    brief_text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_BRIEF_TEXT_CHARS,
        description=(
            "Raw brief text used as the workflow source material."
        ),
    )


    tenant_id: str | None = Field(
        default=None,
        max_length=MAX_TENANT_ID_CHARS,
        description=(
            "Optional tenant identifier for multi-tenant isolation."
        ),
    )


    user_id: str | None = Field(
        default=None,
        max_length=MAX_USER_ID_CHARS,
        description=(
            "Optional authenticated user identifier."
        ),
    )


    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Optional non-sensitive workflow metadata."
        ),
    )


    @field_validator(
        "brief_id",
    )
    @classmethod
    def validate_brief_id(
        cls,
        value: str,
    ) -> str:
        """Ensure the brief identifier is present after normalization."""
        normalized = _normalize_identifier(value)


        if not normalized:
            raise ValueError(
                "brief_id is required."
            )


        if len(normalized) > MAX_BRIEF_ID_CHARS:
            raise ValueError(
                "brief_id exceeds the maximum allowed length "
                f"of {MAX_BRIEF_ID_CHARS} characters."
            )


        return normalized


    @field_validator(
        "brief_text",
    )
    @classmethod
    def validate_brief_text(
        cls,
        value: str,
    ) -> str:
        """Ensure the brief text is present after normalization."""
        normalized = value.strip()


        if not normalized:
            raise ValueError(
                "brief_text is required."
            )


        if len(normalized) > MAX_BRIEF_TEXT_CHARS:
            raise ValueError(
                "brief_text exceeds the maximum supported size "
                f"of {MAX_BRIEF_TEXT_CHARS} characters."
            )


        return normalized


    @field_validator(
        "tenant_id",
    )
    @classmethod
    def validate_tenant_id(
        cls,
        value: str | None,
    ) -> str | None:
        """Validate the optional tenant identifier."""
        return _validate_identifier(
            value,
            "tenant_id",
            MAX_TENANT_ID_CHARS,
        )


    @field_validator(
        "user_id",
    )
    @classmethod
    def validate_user_id(
        cls,
        value: str | None,
    ) -> str | None:
        """Validate the optional user identifier."""
        return _validate_identifier(
            value,
            "user_id",
            MAX_USER_ID_CHARS,
        )


    @field_validator(
        "metadata",
    )
    @classmethod
    def validate_metadata(
        cls,
        value: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate optional workflow metadata."""
        return _validate_metadata(value)




class WorkflowCancelRequest(
    BaseModel,
):
    """
    Request model used to cancel a workflow execution.


    Cancellation is optional and may include a bounded, human-readable reason.
    The reason is intended for audit and operational context, not for exposing
    credentials or sensitive caller data.
    """


    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )


    reason: str | None = Field(
        default=None,
        max_length=MAX_REASON_CHARS,
        description=(
            "Optional reason explaining why the workflow was cancelled."
        ),
    )


    @field_validator(
        "reason",
    )
    @classmethod
    def validate_reason(
        cls,
        value: str | None,
    ) -> str | None:
        """Normalize and validate the optional cancellation reason."""
        normalized = _normalize_identifier(value)


        if normalized is None:
            return None


        if len(normalized) > MAX_REASON_CHARS:
            raise ValueError(
                "reason exceeds the maximum allowed length "
                f"of {MAX_REASON_CHARS} characters."
            )


        return normalized




class WorkflowReviewRequest(
    BaseModel,
):
    """
    Request model used to submit a human review decision.


    The decision must be one of the supported workflow review outcomes. An
    optional comment and reviewer identifier provide audit context.
    """


    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )


    decision: WorkflowDecision = Field(
        ...,
        description=(
            "Human review decision for the workflow."
        ),
    )


    comment: str | None = Field(
        default=None,
        max_length=MAX_COMMENT_CHARS,
        description=(
            "Optional reviewer comment."
        ),
    )


    reviewer_id: str | None = Field(
        default=None,
        max_length=MAX_REVIEWER_ID_CHARS,
        description=(
            "Optional identifier of the reviewer submitting the decision."
        ),
    )


    @field_validator(
        "decision",
    )
    @classmethod
    def validate_decision(
        cls,
        value: str,
    ) -> str:
        """Normalize and validate the review decision."""
        normalized = value.strip().lower()


        supported_decisions = {
            "approve",
            "reject",
            "request_changes",
        }


        if normalized not in supported_decisions:
            raise ValueError(
                "decision must be one of: "
                "approve, reject, request_changes."
            )


        return normalized


    @field_validator(
        "comment",
    )
    @classmethod
    def validate_comment(
        cls,
        value: str | None,
    ) -> str | None:
        """Normalize and validate the optional review comment."""
        normalized = _normalize_identifier(value)


        if normalized is None:
            return None


        if len(normalized) > MAX_COMMENT_CHARS:
            raise ValueError(
                "comment exceeds the maximum allowed length "
                f"of {MAX_COMMENT_CHARS} characters."
            )


        return normalized


    @field_validator(
        "reviewer_id",
    )
    @classmethod
    def validate_reviewer_id(
        cls,
        value: str | None,
    ) -> str | None:
        """Validate the optional reviewer identifier."""
        return _validate_identifier(
            value,
            "reviewer_id",
            MAX_REVIEWER_ID_CHARS,
        )




class WorkflowStatusResponse(
    BaseModel,
):
    """
    Response model describing the current state of a workflow execution.


    This response exposes only workflow status and bounded operational
    metadata. It must not expose raw brief text, provider prompts, raw model
    output, credentials, or internal exception details.
    """


    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )


    execution_id: str = Field(
        ...,
        min_length=1,
        max_length=MAX_EXECUTION_ID_CHARS,
        description=(
            "Unique identifier of the workflow execution."
        ),
    )


    status: str = Field(
        ...,
        min_length=1,
        max_length=MAX_STATUS_CHARS,
        description=(
            "Current workflow status."
        ),
    )


    current_step: str | None = Field(
        default=None,
        max_length=MAX_WORKFLOW_STEP_CHARS,
        description=(
            "Current workflow step, when available."
        ),
    )


    detail: str | None = Field(
        default=None,
        max_length=MAX_DETAIL_CHARS,
        description=(
            "Optional bounded status detail."
        ),
    )


    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Optional non-sensitive workflow metadata."
        ),
    )


    created_at: datetime | None = Field(
        default=None,
        description=(
            "Optional workflow creation timestamp."
        ),
    )


    updated_at: datetime | None = Field(
        default=None,
        description=(
            "Optional workflow last-update timestamp."
        ),
    )


    @field_validator(
        "execution_id",
    )
    @classmethod
    def validate_execution_id(
        cls,
        value: str,
    ) -> str:
        """Ensure the execution identifier is present after normalization."""
        normalized = _normalize_identifier(value)


        if not normalized:
            raise ValueError(
                "execution_id is required."
            )


        if len(normalized) > MAX_EXECUTION_ID_CHARS:
            raise ValueError(
                "execution_id exceeds the maximum allowed length "
                f"of {MAX_EXECUTION_ID_CHARS} characters."
            )


        return normalized


    @field_validator(
        "status",
    )
    @classmethod
    def validate_status(
        cls,
        value: str,
    ) -> str:
        """Ensure the workflow status is present after normalization."""
        normalized = value.strip().lower()


        if not normalized:
            raise ValueError(
                "status is required."
            )


        if len(normalized) > MAX_STATUS_CHARS:
            raise ValueError(
                "status exceeds the maximum allowed length "
                f"of {MAX_STATUS_CHARS} characters."
            )


        return normalized


    @field_validator(
        "current_step",
    )
    @classmethod
    def validate_current_step(
        cls,
        value: str | None,
    ) -> str | None:
        """Validate the optional current workflow step."""
        return _validate_identifier(
            value,
            "current_step",
            MAX_WORKFLOW_STEP_CHARS,
        )


    @field_validator(
        "detail",
    )
    @classmethod
    def validate_detail(
        cls,
        value: str | None,
    ) -> str | None:
        """Validate the optional bounded status detail."""
        normalized = _normalize_identifier(value)


        if normalized is None:
            return None


        if len(normalized) > MAX_DETAIL_CHARS:
            raise ValueError(
                "detail exceeds the maximum allowed length "
                f"of {MAX_DETAIL_CHARS} characters."
            )


        return normalized


    @field_validator(
        "metadata",
    )
    @classmethod
    def validate_metadata(
        cls,
        value: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate optional workflow metadata."""
        return _validate_metadata(value)




__all__ = [
    "MAX_BRIEF_ID_CHARS",
    "MAX_BRIEF_TEXT_CHARS",
    "MAX_COMMENT_CHARS",
    "MAX_DETAIL_CHARS",
    "MAX_EXECUTION_ID_CHARS",
    "MAX_METADATA_JSON_CHARS",
    "MAX_REASON_CHARS",
    "MAX_REVIEWER_ID_CHARS",
    "MAX_STATUS_CHARS",
    "MAX_TENANT_ID_CHARS",
    "MAX_USER_ID_CHARS",
    "MAX_WORKFLOW_STEP_CHARS",
    "WorkflowCancelRequest",
    "WorkflowDecision",
    "WorkflowReviewRequest",
    "WorkflowStartRequest",
    "WorkflowStatusResponse",
]