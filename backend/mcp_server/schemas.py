"""
Request and response schemas for AgenticBridge MCP tools.

These models validate argument shapes, lengths, and supported values.

Security boundaries:
- Authentication and tenant authorization belong in the tool/service layers.
- Response schemas are not a substitute for service-side sanitization.
- Never populate responses with credentials, raw provider payloads,
  embeddings, prompts, completions, or generated file contents.
- Treat metadata and text as untrusted even after structural validation.
"""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    Field,
    ValidationError as PydanticValidationError,
    field_validator,
)

from app.core.enums import DocumentStatus, DocumentType
from app.core.exceptions import ValidationError


# ---------------------------------------------------------------------------
# Shared limits
# ---------------------------------------------------------------------------

MAX_BRIEF_TEXT_CHARS = 20_000
MAX_COMMENT_CHARS = 2_000
MAX_DOCUMENT_IDS = 25
MAX_METADATA_KEYS = 50
MAX_METADATA_VALUE_CHARS = 1_000
MAX_PAGE_SIZE = 100
DEFAULT_PAGE_SIZE = 20

MAX_RETRIEVAL_QUERY_CHARS = 1_000
MAX_RETRIEVAL_DOCUMENT_IDS = 50
MAX_RETRIEVAL_DOCUMENT_ID_CHARS = 128
MAX_RETRIEVAL_RESULTS = 100
MAX_RETRIEVAL_CITATIONS = 100

MAX_CMS_TITLE_CHARS = 300
MAX_CMS_CONTENT_CHARS = 50_000
MAX_CMS_QUERY_CHARS = 500
MAX_CMS_TAGS = 25
MAX_CMS_TAG_CHARS = 100

CMS_DEFAULT_SEARCH_LIMIT = 10
CMS_MAX_SEARCH_LIMIT = 50


# ---------------------------------------------------------------------------
# Supported filters
# ---------------------------------------------------------------------------

WorkflowStatusFilter = Literal[
    "queued",
    "processing",
    "completed",
    "partially_completed",
    "failed",
    "cancelled",
    "timed_out",
]

WorkflowStepFilter = Literal[
    "initialized",
    "retrieval",
    "ingestion",
    "requirements",
    "design",
    "code_generation",
    "validation",
    "review",
    "publishing",
    "paused",
    "cancelled",
    "completed",
    "error",
]

ReviewDecisionFilter = Literal[
    "approved",
    "request_changes",
    "rejected",
]

CMS_CONTENT_STATUS_FILTER = Literal[
    "draft",
    "in_review",
    "approved",
    "published",
    "archived",
]

CMS_CONTENT_TYPE_FILTER = Literal[
    "article",
    "documentation",
    "guide",
]


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _format_validation_error(
    error: PydanticValidationError,
) -> str:
    """Convert a Pydantic validation error into a stable user-safe message."""
    messages: list[str] = []

    for issue in error.errors():
        field_name = ".".join(
            str(location)
            for location in issue.get("loc", ())
        )

        message = issue.get("msg", "Invalid value.")

        if field_name:
            messages.append(
                f"{field_name}: {message}",
            )
        else:
            messages.append(message)

    return "; ".join(messages) or "Invalid request."


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

class MCPMetadata(BaseModel):
    """Bounded scalar metadata; callers must enforce sensitivity policy."""

    model_config = {
        "extra": "forbid",
    }

    values: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional metadata approved for the operation.",
    )

    @field_validator("values")
    @classmethod
    def validate_values(
        cls,
        value: dict[str, Any],
    ) -> dict[str, Any]:
        """Bound metadata keys and scalar values."""
        if len(value) > MAX_METADATA_KEYS:
            raise ValueError(
                f"Metadata cannot contain more than "
                f"{MAX_METADATA_KEYS} keys."
            )

        safe_values: dict[str, Any] = {}

        for key, item in value.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(
                    "Metadata keys must be non-empty strings."
                )

            if item is None or isinstance(item, (bool, int, float, str)):
                safe_values[key] = (
                    item[:MAX_METADATA_VALUE_CHARS]
                    if isinstance(item, str)
                    else item
                )
            else:
                raise ValueError(
                    "Metadata values must be strings, numbers, booleans, "
                    "or null."
                )

        return safe_values


# ---------------------------------------------------------------------------
# Workflow requests
# ---------------------------------------------------------------------------

class WorkflowStartRequest(BaseModel):
    """Request to start an AgenticBridge generation workflow."""

    model_config = {
        "extra": "forbid",
    }

    brief_text: str = Field(
        min_length=1,
        max_length=MAX_BRIEF_TEXT_CHARS,
    )
    document_ids: list[UUID] = Field(
        default_factory=list,
        max_length=MAX_DOCUMENT_IDS,
    )
    workflow_name: str = Field(
        default="design_to_code",
        min_length=1,
        max_length=100,
    )
    approval_required: bool = True
    metadata: MCPMetadata = Field(
        default_factory=MCPMetadata,
    )

    def __init__(
        self,
        **data: Any,
    ) -> None:
        try:
            super().__init__(**data)
        except PydanticValidationError as error:
            raise ValidationError(
                _format_validation_error(error),
            ) from error

    @field_validator("brief_text")
    @classmethod
    def validate_brief_text(cls, value: str) -> str:
        """Require non-whitespace brief text."""
        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError("brief_text is required.")

        return normalized_value


class WorkflowStatusRequest(BaseModel):
    """Request to inspect a workflow execution."""

    model_config = {
        "extra": "forbid",
    }

    execution_id: UUID


class WorkflowListRequest(BaseModel):
    """Request to list workflow executions."""

    model_config = {
        "extra": "forbid",
    }

    status: WorkflowStatusFilter | None = None
    current_step: WorkflowStepFilter | None = None
    page: int = Field(
        default=1,
        ge=1,
        le=10_000,
    )
    page_size: int = Field(
        default=DEFAULT_PAGE_SIZE,
        ge=1,
        le=MAX_PAGE_SIZE,
    )


class WorkflowCancelRequest(BaseModel):
    """Request to cancel a workflow execution."""

    model_config = {
        "extra": "forbid",
    }

    execution_id: UUID
    reason: str | None = Field(
        default=None,
        max_length=1_000,
    )


class WorkflowReviewRequest(BaseModel):
    """Request to resolve a workflow human-review interrupt."""

    model_config = {
        "extra": "forbid",
    }

    execution_id: UUID
    decision: ReviewDecisionFilter
    comment: str | None = Field(
        default=None,
        max_length=MAX_COMMENT_CHARS,
    )

    def __init__(
        self,
        **data: Any,
    ) -> None:
        try:
            super().__init__(**data)
        except PydanticValidationError as error:
            raise ValidationError(
                _format_validation_error(error),
            ) from error

    @field_validator("comment")
    @classmethod
    def validate_comment(cls, value: str | None) -> str | None:
        """Normalize optional comments without imposing review policy."""
        if value is None:
            return None

        return value.strip() or None


# ---------------------------------------------------------------------------
# Retrieval requests and responses
# ---------------------------------------------------------------------------

class RetrievalRequest(BaseModel):
    """Request to retrieve workflow-safe context."""

    model_config = {
        "extra": "forbid",
    }

    query: str = Field(
        min_length=1,
        max_length=MAX_RETRIEVAL_QUERY_CHARS,
    )
    document_ids: list[str] = Field(
        default_factory=list,
        max_length=MAX_RETRIEVAL_DOCUMENT_IDS,
    )
    limit: int = Field(
        default=DEFAULT_PAGE_SIZE,
        ge=1,
        le=MAX_RETRIEVAL_RESULTS,
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        """Require non-whitespace query text."""
        normalized_query = value.strip()

        if not normalized_query:
            raise ValueError("query is required.")

        return normalized_query

    @field_validator("document_ids")
    @classmethod
    def validate_document_ids(cls, value: list[str]) -> list[str]:
        """Normalize and deduplicate bounded string identifiers."""
        normalized_ids: list[str] = []
        seen: set[str] = set()

        for document_id in value:
            normalized_id = document_id.strip()

            if not normalized_id:
                raise ValueError("Document IDs must not be empty.")

            if len(normalized_id) > MAX_RETRIEVAL_DOCUMENT_ID_CHARS:
                raise ValueError(
                    "Each document ID must be at most "
                    f"{MAX_RETRIEVAL_DOCUMENT_ID_CHARS} characters."
                )

            if normalized_id not in seen:
                seen.add(normalized_id)
                normalized_ids.append(normalized_id)

        return normalized_ids


class RetrievalMatch(BaseModel):
    """
    Structurally bounded retrieval match.

    Text and metadata must already be sanitized by the retrieval service.
    """

    model_config = {
        "extra": "forbid",
    }

    document_id: str = Field(min_length=1, max_length=128)
    chunk_id: str | None = Field(default=None, max_length=128)
    title: str | None = Field(default=None, max_length=300)
    snippet: str | None = Field(default=None, max_length=1_000)
    score: float | None = Field(default=None, allow_inf_nan=False)
    document_type: str | None = Field(default=None, max_length=100)
    source_type: str | None = Field(default=None, max_length=100)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("metadata")
    @classmethod
    def validate_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        """Reuse the existing bounded scalar-metadata contract."""
        return MCPMetadata(values=value).values


class RetrievalCitation(BaseModel):
    """Bounded citation metadata approved for the caller."""

    model_config = {
        "extra": "forbid",
    }

    document_id: str = Field(min_length=1, max_length=128)
    chunk_id: str | None = Field(default=None, max_length=128)
    title: str | None = Field(default=None, max_length=300)
    page_number: int | None = Field(default=None, ge=1)
    section: str | None = Field(default=None, max_length=300)
    citation_label: str | None = Field(default=None, max_length=300)


class RetrievalResponse(BaseModel):
    """
    Retrieval matches, citations, and result metadata.

    Do not log this model: its query and text fields may be sensitive.
    """

    model_config = {
        "extra": "forbid",
    }

    query: str = Field(
        min_length=1,
        max_length=MAX_RETRIEVAL_QUERY_CHARS,
    )
    retrieval_purpose: str = Field(
        min_length=1,
        max_length=100,
    )
    matches: list[RetrievalMatch] = Field(
        default_factory=list,
        max_length=MAX_RETRIEVAL_RESULTS,
    )
    citations: list[RetrievalCitation] = Field(
        default_factory=list,
        max_length=MAX_RETRIEVAL_CITATIONS,
    )
    total_count: int = Field(default=0, ge=0)
    truncated: bool = False


# ---------------------------------------------------------------------------
# Document requests
# ---------------------------------------------------------------------------

class DocumentSummaryRequest(BaseModel):
    """Request to inspect document metadata."""

    model_config = {
        "extra": "forbid",
    }

    document_id: UUID


class DocumentListRequest(BaseModel):
    """Request to list tenant-visible document summaries."""

    model_config = {
        "extra": "forbid",
    }

    document_status: DocumentStatus | None = None
    document_type: DocumentType | None = None
    page: int = Field(
        default=1,
        ge=1,
        le=10_000,
    )
    page_size: int = Field(
        default=DEFAULT_PAGE_SIZE,
        ge=1,
        le=MAX_PAGE_SIZE,
    )


class DocumentCitationsRequest(BaseModel):
    """Request to retrieve bounded citations for a document."""

    model_config = {
        "extra": "forbid",
    }

    document_id: UUID
    limit: int = Field(
        default=DEFAULT_PAGE_SIZE,
        ge=1,
        le=MAX_PAGE_SIZE,
    )


# ---------------------------------------------------------------------------
# Workflow acknowledgement
# ---------------------------------------------------------------------------

class WorkflowAcknowledgement(BaseModel):
    """Acknowledgement containing only application-approved status fields."""

    model_config = {
        "extra": "forbid",
    }

    execution_id: UUID
    status: str
    current_step: str | None = None
    approval_required: bool = False
    review_status: str | None = None
    interrupt_pending: bool = False
    error_code: str | None = None
    error_message: str | None = None
    recoverable_error: bool = False
    duration_ms: float | None = None
    requirement_count: int = 0
    artifact_count: int = 0
    citation_count: int = 0


# ---------------------------------------------------------------------------
# CMS validation helpers
# ---------------------------------------------------------------------------

def _normalize_cms_tags(value: list[str]) -> list[str]:
    """Trim tags and deduplicate case-insensitively, preserving first casing."""
    normalized_tags: list[str] = []
    seen: set[str] = set()

    for tag in value:
        normalized_tag = tag.strip()

        if not normalized_tag:
            continue

        if len(normalized_tag) > MAX_CMS_TAG_CHARS:
            raise ValueError(
                f"Each tag must be at most {MAX_CMS_TAG_CHARS} characters."
            )

        comparison_key = normalized_tag.casefold()

        if comparison_key not in seen:
            seen.add(comparison_key)
            normalized_tags.append(normalized_tag)

    return normalized_tags


# ---------------------------------------------------------------------------
# CMS requests
# ---------------------------------------------------------------------------

class CMSContentListRequest(BaseModel):
    """Request to list tenant-scoped CMS content."""

    model_config = {
        "extra": "forbid",
    }

    content_status: CMS_CONTENT_STATUS_FILTER | None = None
    content_type: CMS_CONTENT_TYPE_FILTER | None = None
    page: int = Field(
        default=1,
        ge=1,
        le=10_000,
    )
    page_size: int = Field(
        default=DEFAULT_PAGE_SIZE,
        ge=1,
        le=MAX_PAGE_SIZE,
    )

    @field_validator("page", mode="before")
    @classmethod
    def normalize_page(cls, value: Any) -> int:
        """Clamp integer page numbers to the supported range."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("page must be an integer.")

        return min(max(value, 1), 10_000)

    @field_validator("page_size", mode="before")
    @classmethod
    def normalize_page_size(cls, value: Any) -> int:
        """Clamp integer page sizes to the supported range."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("page_size must be an integer.")

        return min(max(value, 1), MAX_PAGE_SIZE)


class CMSContentSummaryRequest(BaseModel):
    """Request to inspect a CMS content item."""

    model_config = {
        "extra": "forbid",
    }

    content_id: UUID


class CMSContentSearchRequest(BaseModel):
    """Request to search authorized CMS content."""

    model_config = {
        "extra": "forbid",
    }

    query: str = Field(
        min_length=1,
        max_length=MAX_CMS_QUERY_CHARS,
    )
    content_type: CMS_CONTENT_TYPE_FILTER | None = None
    limit: int = Field(
        default=CMS_DEFAULT_SEARCH_LIMIT,
        ge=1,
        le=CMS_MAX_SEARCH_LIMIT,
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        """Require non-whitespace search text."""
        normalized_query = value.strip()

        if not normalized_query:
            raise ValueError("query is required.")

        return normalized_query

    @field_validator("limit", mode="before")
    @classmethod
    def normalize_limit(cls, value: Any) -> int:
        """Clamp integer search limits to the supported range."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("limit must be an integer.")

        return min(max(value, 1), CMS_MAX_SEARCH_LIMIT)


class CMSContentCreateRequest(BaseModel):
    """Request to create a CMS draft."""

    model_config = {
        "extra": "forbid",
    }

    title: str = Field(
        min_length=1,
        max_length=MAX_CMS_TITLE_CHARS,
    )
    content: str = Field(
        min_length=1,
        max_length=MAX_CMS_CONTENT_CHARS,
    )
    content_type: CMS_CONTENT_TYPE_FILTER = "article"
    tags: list[str] = Field(
        default_factory=list,
        max_length=MAX_CMS_TAGS,
    )
    metadata: MCPMetadata = Field(
        default_factory=MCPMetadata,
    )

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        """Trim and require a non-empty title."""
        normalized_title = value.strip()

        if not normalized_title:
            raise ValueError("title is required.")

        return normalized_title

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        """Trim and require non-empty draft content."""
        normalized_content = value.strip()

        if not normalized_content:
            raise ValueError("content is required.")

        return normalized_content

    @field_validator("tags", mode="before")
    @classmethod
    def normalize_none_tags(cls, value: Any) -> Any:
        """Treat explicitly supplied null tags as an empty list."""
        return [] if value is None else value

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, value: list[str]) -> list[str]:
        """Normalize and deduplicate content tags."""
        return _normalize_cms_tags(value)


class CMSContentUpdateRequest(BaseModel):
    """Request to update an editable CMS draft."""

    model_config = {
        "extra": "forbid",
    }

    content_id: UUID
    title: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_CMS_TITLE_CHARS,
    )
    content: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_CMS_CONTENT_CHARS,
    )
    tags: list[str] | None = Field(
        default=None,
        max_length=MAX_CMS_TAGS,
    )
    metadata: MCPMetadata | None = None

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str | None) -> str | None:
        """Require a non-whitespace title when supplied."""
        if value is None:
            return None

        normalized_title = value.strip()

        if not normalized_title:
            raise ValueError("title cannot be empty.")

        return normalized_title

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str | None) -> str | None:
        """Trim and require non-empty content when supplied."""
        if value is None:
            return None

        normalized_content = value.strip()

        if not normalized_content:
            raise ValueError("content cannot be empty.")

        return normalized_content

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, value: list[str] | None) -> list[str] | None:
        """Preserve None versus an explicitly empty tag list."""
        if value is None:
            return None

        return _normalize_cms_tags(value)


class CMSPublishRequest(BaseModel):
    """Request to submit CMS content for publication review."""

    model_config = {
        "extra": "forbid",
    }

    content_id: UUID
    comment: str | None = Field(
        default=None,
        max_length=MAX_COMMENT_CHARS,
    )

    @field_validator("comment")
    @classmethod
    def normalize_comment(
        cls,
        value: str | None,
    ) -> str | None:
        """Trim whitespace while preserving an explicitly empty comment."""
        if value is None:
            return None

        return value.strip()


# ---------------------------------------------------------------------------
# Public exports — module scope
# ---------------------------------------------------------------------------

__all__ = [
    "CMSContentCreateRequest",
    "CMSContentListRequest",
    "CMSContentSearchRequest",
    "CMSContentSummaryRequest",
    "CMSContentUpdateRequest",
    "CMSPublishRequest",
    "CMS_CONTENT_STATUS_FILTER",
    "CMS_CONTENT_TYPE_FILTER",
    "CMS_DEFAULT_SEARCH_LIMIT",
    "CMS_MAX_SEARCH_LIMIT",
    "DEFAULT_PAGE_SIZE",
    "MAX_BRIEF_TEXT_CHARS",
    "MAX_COMMENT_CHARS",
    "MAX_DOCUMENT_IDS",
    "MAX_METADATA_KEYS",
    "MAX_METADATA_VALUE_CHARS",
    "MAX_PAGE_SIZE",
    "MAX_RETRIEVAL_QUERY_CHARS",
    "MAX_RETRIEVAL_DOCUMENT_IDS",
    "MAX_RETRIEVAL_DOCUMENT_ID_CHARS",
    "MAX_RETRIEVAL_RESULTS",
    "MAX_RETRIEVAL_CITATIONS",
    "MAX_CMS_TITLE_CHARS",
    "MAX_CMS_CONTENT_CHARS",
    "MAX_CMS_QUERY_CHARS",
    "MAX_CMS_TAGS",
    "MAX_CMS_TAG_CHARS",
    "DocumentCitationsRequest",
    "DocumentListRequest",
    "DocumentSummaryRequest",
    "MCPMetadata",
    "RetrievalCitation",
    "RetrievalMatch",
    "RetrievalRequest",
    "RetrievalResponse",
    "ReviewDecisionFilter",
    "WorkflowAcknowledgement",
    "WorkflowCancelRequest",
    "WorkflowListRequest",
    "WorkflowReviewRequest",
    "WorkflowStartRequest",
    "WorkflowStatusFilter",
    "WorkflowStatusRequest",
    "WorkflowStepFilter",
]