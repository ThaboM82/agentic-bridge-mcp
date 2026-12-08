"""Workflow API and persistence schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.enums import JobStatus, WorkflowStep


class WorkflowRequestSchema(BaseModel):
    """Request schema for triggering an AgenticBridge workflow."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    brief_id: Optional[str] = Field(
        default=None,
        max_length=64,
        description=(
            "Optional stable identifier for the source brief."
        ),
    )
    raw_brief_text: str = Field(
        ...,
        min_length=10,
        max_length=100_000,
        description=(
            "Unstructured product brief text to ingest and analyze."
        ),
    )

    @field_validator("brief_id")
    @classmethod
    def validate_brief_id(
        cls,
        value: Optional[str],
    ) -> Optional[str]:
        """Normalize and validate an optional brief identifier."""
        if value is None:
            return None

        normalized_value = value.strip()

        if not normalized_value:
            return None

        return normalized_value

    @field_validator("raw_brief_text")
    @classmethod
    def validate_raw_brief_text(
        cls,
        value: str,
    ) -> str:
        """Normalize and validate raw brief text."""
        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError(
                "raw_brief_text is required."
            )

        return normalized_value


class WorkflowResponseSchema(BaseModel):
    """Response schema for a workflow execution."""

    model_config = ConfigDict(
        extra="forbid",
    )

    execution_id: str = Field(
        ...,
        description="Unique workflow execution identifier.",
    )
    brief_id: str = Field(
        ...,
        description="Source brief identifier.",
    )
    current_step: str = Field(
        ...,
        description="Current workflow step.",
    )
    extracted_requirements: list[str] = Field(
        default_factory=list,
        description="Requirements extracted from the brief.",
    )
    architectural_specification: Optional[dict[str, Any]] = Field(
        default=None,
        description="Generated architectural specification.",
    )
    design_tokens: dict[str, Any] = Field(
        default_factory=dict,
        description="Generated design tokens.",
    )
    execution_logs: list[str] = Field(
        default_factory=list,
        description="Workflow execution log entries.",
    )
    current_error: Optional[str] = Field(
        default=None,
        description="Current workflow error message.",
    )


class WorkflowExecutionCreate(BaseModel):
    """Payload used to create a workflow execution."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    workflow_name: str = Field(
        ...,
        min_length=1,
        max_length=255,
        description="Human-readable workflow name.",
    )
    input_payload: dict[str, Any] = Field(
        default_factory=dict,
        description="Initial workflow input data.",
    )
    extra_metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Non-sensitive workflow metadata.",
    )
    embedding: Optional[list[float]] = Field(
        default=None,
        description="Optional workflow embedding vector.",
    )
    status: Optional[JobStatus] = Field(
        default=JobStatus.QUEUED,
        description="Initial workflow status.",
    )
    current_step: Optional[WorkflowStep] = Field(
        default=WorkflowStep.INITIALIZED,
        description="Initial workflow step.",
    )

    @field_validator("workflow_name")
    @classmethod
    def validate_workflow_name(
        cls,
        value: str,
    ) -> str:
        """Normalize and validate the workflow name."""
        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError(
                "workflow_name is required."
            )

        return normalized_value

    @field_validator("input_payload", "extra_metadata")
    @classmethod
    def validate_metadata_payload(
        cls,
        value: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate a workflow metadata payload."""
        if not isinstance(value, dict):
            raise ValueError(
                "Workflow metadata must be an object."
            )

        return value

    @field_validator("embedding")
    @classmethod
    def validate_embedding(
        cls,
        value: Optional[list[float]],
    ) -> Optional[list[float]]:
        """Validate an optional workflow embedding vector."""
        if value is None:
            return None

        if not isinstance(value, list):
            raise ValueError(
                "embedding must be a list of numbers."
            )

        if any(
            not isinstance(item, (int, float))
            or isinstance(item, bool)
            for item in value
        ):
            raise ValueError(
                "embedding must contain only numeric values."
            )

        return value


class WorkflowExecutionUpdate(BaseModel):
    """Partial update payload for a workflow execution."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    workflow_name: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=255,
        description="Updated workflow name.",
    )
    status: Optional[JobStatus] = Field(
        default=None,
        description="Updated workflow status.",
    )
    current_step: Optional[WorkflowStep] = Field(
        default=None,
        description="Updated workflow step.",
    )
    input_payload: Optional[dict[str, Any]] = Field(
        default=None,
        description="Updated workflow input data.",
    )
    output_payload: Optional[dict[str, Any]] = Field(
        default=None,
        description="Updated workflow output data.",
    )
    extra_metadata: Optional[dict[str, Any]] = Field(
        default=None,
        description="Updated non-sensitive workflow metadata.",
    )
    embedding: Optional[list[float]] = Field(
        default=None,
        description="Updated workflow embedding vector.",
    )
    current_error: Optional[str] = Field(
        default=None,
        description="Current workflow error message.",
    )
    execution_logs: Optional[list[str]] = Field(
        default=None,
        description="Updated workflow execution logs.",
    )
    started_at: Optional[datetime] = Field(
        default=None,
        description="Workflow start timestamp.",
    )
    completed_at: Optional[datetime] = Field(
        default=None,
        description="Workflow completion timestamp.",
    )

    @field_validator("workflow_name")
    @classmethod
    def validate_workflow_name(
        cls,
        value: Optional[str],
    ) -> Optional[str]:
        """Normalize and validate an optional workflow name."""
        if value is None:
            return None

        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError(
                "workflow_name cannot be empty."
            )

        return normalized_value

    @field_validator(
        "input_payload",
        "output_payload",
        "extra_metadata",
    )
    @classmethod
    def validate_metadata_payload(
        cls,
        value: Optional[dict[str, Any]],
    ) -> Optional[dict[str, Any]]:
        """Validate an optional workflow metadata payload."""
        if value is None:
            return None

        if not isinstance(value, dict):
            raise ValueError(
                "Workflow metadata must be an object."
            )

        return value

    @field_validator("embedding")
    @classmethod
    def validate_embedding(
        cls,
        value: Optional[list[float]],
    ) -> Optional[list[float]]:
        """Validate an optional workflow embedding vector."""
        if value is None:
            return None

        if not isinstance(value, list):
            raise ValueError(
                "embedding must be a list of numbers."
            )

        if any(
            not isinstance(item, (int, float))
            or isinstance(item, bool)
            for item in value
        ):
            raise ValueError(
                "embedding must contain only numeric values."
            )

        return value

    @field_validator("execution_logs")
    @classmethod
    def validate_execution_logs(
        cls,
        value: Optional[list[str]],
    ) -> Optional[list[str]]:
        """Validate optional workflow execution logs."""
        if value is None:
            return None

        if not isinstance(value, list):
            raise ValueError(
                "execution_logs must be a list of strings."
            )

        if any(
            not isinstance(item, str)
            for item in value
        ):
            raise ValueError(
                "Each execution log entry must be a string."
            )

        return value


__all__ = [
    "WorkflowExecutionCreate",
    "WorkflowExecutionUpdate",
    "WorkflowRequestSchema",
    "WorkflowResponseSchema",
]