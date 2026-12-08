"""
Figma-related request and response schemas.

These models define bounded, workflow-safe contracts for Figma design context
and frame summaries. They do not expose raw Figma API payloads, source file
contents, image URLs, credentials, prompts, completions, embeddings, or
customer PII.

Security rules:
- Treat all Figma identifiers and query text as untrusted input.
- Bound identifiers, queries, summaries, and response collections.
- Do not include raw provider payloads, source files, image URLs, credentials,
  prompts, completions, embeddings, or customer PII.
- Services remain responsible for authorization, tenant isolation, and
  content sanitization before constructing these responses.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


MAX_FIGMA_FILE_KEY_CHARS = 200
MAX_FIGMA_NODE_ID_CHARS = 200
MAX_FIGMA_QUERY_CHARS = 500
MAX_FIGMA_NAME_CHARS = 500
MAX_FIGMA_NODE_TYPE_CHARS = 100
MAX_FIGMA_SUMMARY_CHARS = 2_000
MAX_FIGMA_COMPONENT_NAME_CHARS = 500
MAX_FIGMA_CONTEXT_ITEMS = 50


class FigmaDesignContextRequest(BaseModel):
    """Request for workflow-safe Figma design context."""

    model_config = {
        "extra": "forbid",
    }

    figma_file_key: str = Field(
        min_length=1,
        max_length=MAX_FIGMA_FILE_KEY_CHARS,
    )
    query: str | None = Field(
        default=None,
        max_length=MAX_FIGMA_QUERY_CHARS,
    )
    limit: int = Field(
        default=20,
        ge=1,
        le=50,
    )

    @field_validator("figma_file_key")
    @classmethod
    def validate_figma_file_key(cls, value: str) -> str:
        """Require a non-whitespace Figma file key."""
        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError("figma_file_key is required.")

        return normalized_value

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str | None) -> str | None:
        """Normalize an optional design-context query."""
        if value is None:
            return None

        normalized_value = value.strip()

        return normalized_value or None


class FigmaDesignContextItem(BaseModel):
    """A bounded, workflow-safe Figma design-context item."""

    model_config = {
        "extra": "forbid",
    }

    node_id: str = Field(
        min_length=1,
        max_length=MAX_FIGMA_NODE_ID_CHARS,
    )
    name: str = Field(
        min_length=1,
        max_length=MAX_FIGMA_NAME_CHARS,
    )
    node_type: str = Field(
        min_length=1,
        max_length=MAX_FIGMA_NODE_TYPE_CHARS,
    )
    summary: str | None = Field(
        default=None,
        max_length=MAX_FIGMA_SUMMARY_CHARS,
    )
    design_intent: str | None = Field(
        default=None,
        max_length=MAX_FIGMA_SUMMARY_CHARS,
    )
    component_name: str | None = Field(
        default=None,
        max_length=MAX_FIGMA_COMPONENT_NAME_CHARS,
    )
    width: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )
    height: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
    )

    @field_validator("node_id")
    @classmethod
    def validate_node_id(cls, value: str) -> str:
        """Require a non-whitespace node identifier."""
        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError("node_id is required.")

        return normalized_value

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        """Require a non-whitespace node name."""
        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError("name is required.")

        return normalized_value

    @field_validator("node_type")
    @classmethod
    def validate_node_type(cls, value: str) -> str:
        """Require a non-whitespace node type."""
        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError("node_type is required.")

        return normalized_value


class FigmaDesignContextResponse(BaseModel):
    """Tenant-safe Figma design-context response."""

    model_config = {
        "extra": "forbid",
    }

    figma_file_key: str = Field(
        min_length=1,
        max_length=MAX_FIGMA_FILE_KEY_CHARS,
    )
    items: list[FigmaDesignContextItem] = Field(
        default_factory=list,
        max_length=MAX_FIGMA_CONTEXT_ITEMS,
    )
    truncated: bool = False

    @field_validator("figma_file_key")
    @classmethod
    def validate_figma_file_key(cls, value: str) -> str:
        """Require a non-whitespace Figma file key."""
        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError("figma_file_key is required.")

        return normalized_value


class FigmaFrameSummaryRequest(BaseModel):
    """Request for a bounded Figma frame summary."""

    model_config = {
        "extra": "forbid",
    }

    figma_file_key: str = Field(
        min_length=1,
        max_length=MAX_FIGMA_FILE_KEY_CHARS,
    )
    figma_node_id: str = Field(
        min_length=1,
        max_length=MAX_FIGMA_NODE_ID_CHARS,
    )

    @field_validator("figma_file_key")
    @classmethod
    def validate_figma_file_key(cls, value: str) -> str:
        """Require a non-whitespace Figma file key."""
        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError("figma_file_key is required.")

        return normalized_value

    @field_validator("figma_node_id")
    @classmethod
    def validate_figma_node_id(cls, value: str) -> str:
        """Require a non-whitespace Figma node identifier."""
        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError("figma_node_id is required.")

        return normalized_value


class FigmaFrameSummaryResponse(BaseModel):
    """Tenant-safe Figma frame summary."""

    model_config = {
        "extra": "forbid",
    }

    figma_file_key: str = Field(
        min_length=1,
        max_length=MAX_FIGMA_FILE_KEY_CHARS,
    )
    node_id: str = Field(
        min_length=1,
        max_length=MAX_FIGMA_NODE_ID_CHARS,
    )
    name: str = Field(
        min_length=1,
        max_length=MAX_FIGMA_NAME_CHARS,
    )
    node_type: str = Field(
        min_length=1,
        max_length=MAX_FIGMA_NODE_TYPE_CHARS,
    )
    summary: str | None = Field(
        default=None,
        max_length=MAX_FIGMA_SUMMARY_CHARS,
    )
    design_intent: str | None = Field(
        default=None,
        max_length=MAX_FIGMA_SUMMARY_CHARS,
    )
    component_name: str | None = Field(
        default=None,
        max_length=MAX_FIGMA_COMPONENT_NAME_CHARS,
    )
    width: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )
    height: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
    )

    @field_validator("figma_file_key")
    @classmethod
    def validate_figma_file_key(cls, value: str) -> str:
        """Require a non-whitespace Figma file key."""
        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError("figma_file_key is required.")

        return normalized_value

    @field_validator("node_id")
    @classmethod
    def validate_node_id(cls, value: str) -> str:
        """Require a non-whitespace node identifier."""
        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError("node_id is required.")

        return normalized_value

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        """Require a non-whitespace frame name."""
        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError("name is required.")

        return normalized_value

    @field_validator("node_type")
    @classmethod
    def validate_node_type(cls, value: str) -> str:
        """Require a non-whitespace node type."""
        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError("node_type is required.")

        return normalized_value


# Backward-compatible aliases for existing callers.

FigmaFrameRequest = FigmaFrameSummaryRequest
FigmaFrameResponse = FigmaFrameSummaryResponse


__all__ = [
    "FigmaDesignContextItem",
    "FigmaDesignContextRequest",
    "FigmaDesignContextResponse",
    "FigmaFrameRequest",
    "FigmaFrameResponse",
    "FigmaFrameSummaryRequest",
    "FigmaFrameSummaryResponse",
    "MAX_FIGMA_CONTEXT_ITEMS",
    "MAX_FIGMA_COMPONENT_NAME_CHARS",
    "MAX_FIGMA_FILE_KEY_CHARS",
    "MAX_FIGMA_NAME_CHARS",
    "MAX_FIGMA_NODE_ID_CHARS",
    "MAX_FIGMA_NODE_TYPE_CHARS",
    "MAX_FIGMA_QUERY_CHARS",
    "MAX_FIGMA_SUMMARY_CHARS",
]