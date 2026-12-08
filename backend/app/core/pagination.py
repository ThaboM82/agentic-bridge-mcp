"""Shared pagination contracts and helpers.


Provides offset/limit pagination for list endpoints, reusable FastAPI query
dependencies, response envelopes, and helpers for building pagination links.


For very large or rapidly changing collections, prefer cursor-based pagination;
this module also includes a cursor contract for those cases.


Security and reliability rules:
- Validate untrusted pagination input before it reaches a database query.
- Clamp out-of-range offset values to configured database-safe bounds.
- Reject invalid page sizes rather than silently accepting them.
- Keep cursor values opaque, versioned, and integrity-protected.
- Do not expose customer content, credentials, prompts, model completions,
  embeddings, generated code, or internal implementation details.
"""


from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import math
from dataclasses import dataclass
from typing import Any, Final, Generic, Sequence, TypeVar

from fastapi import Query
from pydantic import BaseModel, Field, field_validator

from app.core.constants import (
    DEFAULT_PAGE_SIZE,
    DEFAULT_SKIP,
    MAX_PAGE_SIZE,
    MAX_SKIP,
    MIN_PAGE_SIZE,
)


ItemT = TypeVar("ItemT")
CursorT = TypeVar("CursorT", bound=str)


# ---------------------------------------------------------------------------
# Cursor constants
# ---------------------------------------------------------------------------


_CURSOR_VERSION: Final[str] = "v1"
_CURSOR_INTEGRITY_KEY: Final[bytes] = (
    b"agentic-bridge-cursor-integrity-v1"
)
_CURSOR_SIGNATURE_LENGTH: Final[int] = 32
_MAX_CURSOR_LENGTH: Final[int] = 1024


# ---------------------------------------------------------------------------
# Internal validation helpers
# ---------------------------------------------------------------------------


def _validate_integer(
    value: Any,
    *,
    field_name: str,
) -> int:
    """Validate that a value is an integer rather than a boolean."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{field_name} must be an integer."
        )

    return value


def _validate_non_negative_integer(
    value: Any,
    *,
    field_name: str,
) -> int:
    """Validate a non-negative integer value."""
    integer_value = _validate_integer(
        value,
        field_name=field_name,
    )

    if integer_value < 0:
        raise ValueError(
            f"{field_name} must be greater than or equal to zero."
        )

    return integer_value


def _validate_positive_integer(
    value: Any,
    *,
    field_name: str,
) -> int:
    """Validate a positive integer value."""
    integer_value = _validate_integer(
        value,
        field_name=field_name,
    )

    if integer_value <= 0:
        raise ValueError(
            f"{field_name} must be greater than zero."
        )

    return integer_value


def _sign_cursor_payload(
    payload: str,
) -> str:
    """
    Create a bounded HMAC-SHA256 integrity signature for a cursor payload.

    Args:
        payload: URL-safe Base64 cursor payload.

    Returns:
        A lowercase hexadecimal signature.
    """
    return hmac.new(
        _CURSOR_INTEGRITY_KEY,
        payload.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()[:_CURSOR_SIGNATURE_LENGTH]


# ---------------------------------------------------------------------------
# Offset pagination models
# ---------------------------------------------------------------------------


class PageMeta(BaseModel):
    """Metadata describing an offset/limit paginated result set."""

    total: int = Field(
        ...,
        ge=0,
        description="Total number of matching records.",
    )
    skip: int = Field(
        ...,
        ge=0,
        description="Number of records skipped.",
    )
    limit: int = Field(
        ...,
        ge=1,
        description="Maximum number of records returned.",
    )
    returned: int = Field(
        ...,
        ge=0,
        description="Number of records in this page.",
    )
    has_next: bool = Field(
        ...,
        description="Whether another page is available.",
    )
    has_previous: bool = Field(
        ...,
        description="Whether a previous page is available.",
    )
    next_skip: int | None = Field(
        None,
        ge=0,
        description="Skip value for the next page.",
    )
    previous_skip: int | None = Field(
        None,
        ge=0,
        description="Skip value for the previous page.",
    )

    @field_validator("next_skip", "previous_skip", mode="before")
    @classmethod
    def validate_optional_skip(
        cls,
        value: Any,
    ) -> int | None:
        """Normalize optional skip values."""
        if value is None:
            return None

        return _validate_non_negative_integer(
            value,
            field_name="skip value",
        )


class Page(BaseModel, Generic[ItemT]):
    """Standard paginated response envelope."""

    items: list[ItemT] = Field(default_factory=list)
    meta: PageMeta

    @classmethod
    def create(
        cls,
        *,
        items: list[ItemT],
        total: int,
        skip: int,
        limit: int,
    ) -> "Page[ItemT]":
        """Create a paginated response from a result page and total count."""
        safe_total = _validate_non_negative_integer(
            total,
            field_name="total",
        )
        safe_skip = _validate_non_negative_integer(
            skip,
            field_name="skip",
        )
        safe_limit = _validate_positive_integer(
            limit,
            field_name="limit",
        )

        has_next = safe_skip + safe_limit < safe_total
        has_previous = safe_skip > 0

        next_skip = (
            safe_skip + safe_limit
            if has_next
            else None
        )
        previous_skip = (
            max(
                0,
                safe_skip - safe_limit,
            )
            if has_previous
            else None
        )

        return cls(
            items=items,
            meta=PageMeta(
                total=safe_total,
                skip=safe_skip,
                limit=safe_limit,
                returned=len(items),
                has_next=has_next,
                has_previous=has_previous,
                next_skip=next_skip,
                previous_skip=previous_skip,
            ),
        )


class PaginationParams:
    """
    Reusable FastAPI dependency for offset/limit pagination.

    Example:
        @router.get("/documents")
        async def list_documents(
            pagination: Annotated[PaginationParams, Depends()],
        ):
            ...
    """

    def __init__(
        self,
        skip: int = Query(
            default=DEFAULT_SKIP,
            ge=0,
            le=MAX_SKIP,
            description="Number of records to skip.",
        ),
        limit: int = Query(
            default=DEFAULT_PAGE_SIZE,
            ge=MIN_PAGE_SIZE,
            le=MAX_PAGE_SIZE,
            description="Maximum number of records to return.",
        ),
    ) -> None:
        self.skip = skip
        self.limit = limit

    @property
    def offset(self) -> int:
        """SQLAlchemy-compatible offset value."""
        return self.skip

    @property
    def page_size(self) -> int:
        """Alias for `limit`."""
        return self.limit

    @property
    def page_number(self) -> int:
        """One-based page number represented by the current skip/limit pair."""
        return (self.skip // self.limit) + 1

    def next_page(self) -> "PaginationParams":
        """Return pagination parameters for the next page."""
        return PaginationParams(
            skip=self.skip + self.limit,
            limit=self.limit,
        )

    def previous_page(self) -> "PaginationParams":
        """Return pagination parameters for the previous page."""
        previous_skip = max(
            0,
            self.skip - self.limit,
        )

        return PaginationParams(
            skip=previous_skip,
            limit=self.limit,
        )

    def build_meta(
        self,
        total: int,
        returned_count: int | None = None,
    ) -> PageMeta:
        """Build pagination metadata for a query result."""
        safe_total = _validate_non_negative_integer(
            total,
            field_name="total",
        )

        safe_returned = (
            0
            if returned_count is None
            else _validate_non_negative_integer(
                returned_count,
                field_name="returned_count",
            )
        )

        has_next = self.skip + self.limit < safe_total
        has_previous = self.skip > 0

        return PageMeta(
            total=safe_total,
            skip=self.skip,
            limit=self.limit,
            returned=safe_returned,
            has_next=has_next,
            has_previous=has_previous,
            next_skip=(
                self.skip + self.limit
                if has_next
                else None
            ),
            previous_skip=(
                max(
                    0,
                    self.skip - self.limit,
                )
                if has_previous
                else None
            ),
        )


# ---------------------------------------------------------------------------
# Cursor pagination
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Cursor:
    """
    Opaque, integrity-protected pagination cursor.

    The cursor encodes a sort value and record ID, then adds a version and
    HMAC-SHA256 integrity signature. This prevents malformed or truncated
    cursor values from being accepted by cursor-aware endpoints.

    Security notes:
    - Cursor values are opaque to clients.
    - The signature detects truncation and accidental corruption.
    - Cursor values do not encode tenant, user, credential, prompt, model
      completion, embedding, generated-code, or customer-content data.
    """

    sort_value: str
    record_id: str

    def __post_init__(self) -> None:
        """Validate cursor fields after dataclass initialization."""
        sort_value = self.sort_value
        record_id = self.record_id

        if not isinstance(sort_value, str) or not sort_value.strip():
            raise ValueError(
                "Cursor sort_value is required."
            )

        if (
            record_id is None
            or not isinstance(record_id, str)
            or not record_id.strip()
        ):
            raise ValueError(
                "Cursor record_id is required."
            )

        if len(sort_value) > 512:
            raise ValueError(
                "Cursor sort_value exceeds the maximum allowed length."
            )

        if len(record_id) > 128:
            raise ValueError(
                "Cursor record_id exceeds the maximum allowed length."
            )

    def encode(self) -> str:
        """
        Encode the cursor as a URL-safe, integrity-protected opaque string.

        Returns:
            A cursor in the following format:

                v1.<url-safe payload>.<HMAC-SHA256 signature>
        """
        raw_value = f"{self.sort_value}|{self.record_id}"

        payload = base64.urlsafe_b64encode(
            raw_value.encode("utf-8"),
        ).decode("ascii").rstrip("=")

        signature = _sign_cursor_payload(
            payload,
        )

        return (
            f"{_CURSOR_VERSION}."
            f"{payload}."
            f"{signature}"
        )

    @classmethod
    def decode(
        cls,
        cursor: str,
    ) -> "Cursor":
        """
        Decode and verify an opaque cursor string.

        Args:
            cursor: Cursor value returned by a previous page.

        Returns:
            A validated cursor.

        Raises:
            ValueError: If the cursor is empty, malformed, truncated,
                incorrectly versioned, or fails integrity verification.
        """
        if not isinstance(cursor, str) or not cursor.strip():
            raise ValueError(
                "Cursor cannot be empty."
            )

        normalized_cursor = cursor.strip()

        if len(normalized_cursor) > _MAX_CURSOR_LENGTH:
            raise ValueError(
                "Cursor exceeds the maximum allowed length."
            )

        cursor_parts = normalized_cursor.split(".")

        if len(cursor_parts) != 3:
            raise ValueError(
                "Invalid pagination cursor."
            )

        version, payload, signature = cursor_parts

        if version != _CURSOR_VERSION:
            raise ValueError(
                "Unsupported pagination cursor version."
            )

        if not payload or not signature:
            raise ValueError(
                "Invalid pagination cursor."
            )

        expected_signature = _sign_cursor_payload(
            payload,
        )

        if not hmac.compare_digest(
            signature,
            expected_signature,
        ):
            raise ValueError(
                "Invalid pagination cursor."
            )

        try:
            padding = "=" * (-len(payload) % 4)
            decoded_value = base64.urlsafe_b64decode(
                payload + padding,
            ).decode("utf-8")

        except (
            binascii.Error,
            UnicodeDecodeError,
            ValueError,
        ) as exc:
            raise ValueError(
                "Invalid pagination cursor."
            ) from exc

        if "|" not in decoded_value:
            raise ValueError(
                "Invalid pagination cursor."
            )

        sort_value, record_id = decoded_value.split(
            "|",
            1,
        )

        if not sort_value.strip():
            raise ValueError(
                "Invalid pagination cursor: sort_value is required."
            )

        if not record_id.strip():
            raise ValueError(
                "Invalid pagination cursor: record_id is required."
            )

        return cls(
            sort_value=sort_value,
            record_id=record_id,
        )


class CursorPageMeta(BaseModel):
    """Metadata describing a cursor-paginated result set."""

    limit: int = Field(..., ge=1)
    returned: int = Field(..., ge=0)
    has_next: bool
    next_cursor: str | None = None


class CursorPage(BaseModel, Generic[ItemT]):
    """Standard cursor-paginated response envelope."""

    items: list[ItemT] = Field(default_factory=list)
    meta: CursorPageMeta

    @classmethod
    def create(
        cls,
        *,
        items: list[ItemT],
        limit: int,
        next_cursor: str | None,
    ) -> "CursorPage[ItemT]":
        """Create a cursor-paginated response."""
        safe_limit = _validate_positive_integer(
            limit,
            field_name="limit",
        )

        return cls(
            items=items,
            meta=CursorPageMeta(
                limit=safe_limit,
                returned=len(items),
                has_next=next_cursor is not None,
                next_cursor=next_cursor,
            ),
        )


class CursorPaginationParams:
    """
    Reusable FastAPI dependency for cursor pagination.

    Example:
        @router.get("/documents/cursor")
        async def list_documents_cursor(
            pagination: Annotated[CursorPaginationParams, Depends()],
        ):
            ...
    """

    def __init__(
        self,
        cursor: str | None = Query(
            default=None,
            max_length=1024,
            description="Opaque cursor returned by the previous page.",
        ),
        limit: int = Query(
            default=DEFAULT_PAGE_SIZE,
            ge=MIN_PAGE_SIZE,
            le=MAX_PAGE_SIZE,
            description="Maximum number of records to return.",
        ),
    ) -> None:
        self.cursor = cursor
        self.limit = limit

    @property
    def decoded_cursor(self) -> Cursor | None:
        """Decode the supplied cursor, if present."""
        if not self.cursor:
            return None

        return Cursor.decode(
            self.cursor,
        )

    def build_meta(
        self,
        next_cursor: str | None,
    ) -> CursorPageMeta:
        """Build metadata for a cursor-paginated response."""
        return CursorPageMeta(
            limit=self.limit,
            returned=0,
            has_next=next_cursor is not None,
            next_cursor=next_cursor,
        )


# ---------------------------------------------------------------------------
# HTTP pagination helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PaginationPageMeta:
    """Pagination metadata used by HTTP list responses."""

    skip: int
    limit: int
    total_count: int
    returned_count: int
    current_page: int
    total_pages: int
    has_more: bool
    has_previous: bool
    next_skip: int | None
    previous_skip: int | None


def calculate_page(
    skip: int,
    limit: int,
) -> int:
    """
    Calculate a one-based page number from offset pagination values.

    Args:
        skip: Number of records skipped.
        limit: Maximum number of records returned.

    Returns:
        A one-based page number.
    """
    safe_skip, safe_limit = normalize_pagination(
        skip=skip,
        limit=limit,
    )

    return (safe_skip // safe_limit) + 1


def build_page_meta(
    *,
    skip: int,
    limit: int,
    total_count: int,
    returned_count: int,
) -> PaginationPageMeta:
    """
    Build pagination metadata for an offset/limit HTTP response.

    Args:
        skip: Number of records skipped.
        limit: Maximum number of records returned.
        total_count: Total number of matching records.
        returned_count: Number of records in the current page.

    Returns:
        HTTP pagination metadata.
    """
    safe_skip, safe_limit = normalize_pagination(
        skip=skip,
        limit=limit,
    )

    safe_total_count = _validate_non_negative_integer(
        total_count,
        field_name="total_count",
    )

    safe_returned_count = _validate_non_negative_integer(
        returned_count,
        field_name="returned_count",
    )

    current_page = calculate_page(
        skip=safe_skip,
        limit=safe_limit,
    )

    total_pages = calculate_total_pages(
        total=safe_total_count,
        limit=safe_limit,
    )

    has_more = safe_skip + safe_limit < safe_total_count
    has_previous = safe_skip > 0

    next_skip = (
        safe_skip + safe_limit
        if has_more
        else None
    )

    previous_skip = (
        max(
            0,
            safe_skip - safe_limit,
        )
        if has_previous
        else None
    )

    return PaginationPageMeta(
        skip=safe_skip,
        limit=safe_limit,
        total_count=safe_total_count,
        returned_count=safe_returned_count,
        current_page=current_page,
        total_pages=total_pages,
        has_more=has_more,
        has_previous=has_previous,
        next_skip=next_skip,
        previous_skip=previous_skip,
    )


def build_paginated_response(
    items: Sequence[ItemT],
    *,
    skip: int,
    limit: int,
    total_count: int,
) -> Page[ItemT]:
    """
    Build a standard paginated response envelope.

    Args:
        items: Items included in the current page.
        skip: Number of records skipped.
        limit: Maximum number of records returned.
        total_count: Total number of matching records.

    Returns:
        A paginated response envelope.
    """
    safe_skip, safe_limit = normalize_pagination(
        skip=skip,
        limit=limit,
    )

    return Page.create(
        items=list(items),
        total=total_count,
        skip=safe_skip,
        limit=safe_limit,
    )


@dataclass(frozen=True, slots=True)
class CursorPaginationPageMeta:
    """Pagination metadata used by cursor-based HTTP responses."""

    limit: int
    returned: int
    has_next: bool
    next_cursor: str | None
    previous_cursor: str | None


class CursorPaginatedResponse(BaseModel, Generic[ItemT]):
    """Cursor-based HTTP pagination envelope."""

    items: list[ItemT] = Field(default_factory=list)
    meta: CursorPaginationPageMeta


def build_cursor_paginated_response(
    items: Sequence[ItemT],
    *,
    limit: int,
    has_more: bool,
    next_cursor: str | None,
    previous_cursor: str | None = None,
) -> CursorPaginatedResponse[ItemT]:
    """
    Build a cursor-based HTTP pagination envelope.

    Args:
        items: Items included in the current page.
        limit: Maximum number of records returned.
        has_more: Whether another page is available.
        next_cursor: Opaque cursor for the next page, if available.
        previous_cursor: Opaque cursor for the previous page, if available.

    Returns:
        A cursor-paginated response envelope.
    """
    safe_limit = _validate_positive_integer(
        limit,
        field_name="limit",
    )

    return CursorPaginatedResponse[ItemT](
        items=list(items),
        meta=CursorPaginationPageMeta(
            limit=safe_limit,
            returned=len(items),
            has_next=has_more,
            next_cursor=next_cursor,
            previous_cursor=previous_cursor,
        ),
    )


def build_cursor_page_meta(
    *,
    limit: int,
    returned_count: int,
    next_cursor: str | None,
) -> CursorPageMeta:
    """
    Build metadata for a cursor-paginated HTTP response.

    Args:
        limit: Maximum number of records returned.
        returned_count: Number of records included in the current page.
        next_cursor: Opaque cursor for the next page, if available.

    Returns:
        Cursor pagination metadata.
    """
    safe_limit = _validate_positive_integer(
        limit,
        field_name="limit",
    )

    safe_returned_count = _validate_non_negative_integer(
        returned_count,
        field_name="returned_count",
    )

    return CursorPageMeta(
        limit=safe_limit,
        returned=safe_returned_count,
        has_next=next_cursor is not None,
        next_cursor=next_cursor,
    )


# ---------------------------------------------------------------------------
# Pagination helpers
# ---------------------------------------------------------------------------


def normalize_pagination(
    skip: int | None,
    limit: int | None,
) -> tuple[int, int]:
    """
    Normalize pagination inputs to safe database bounds.

    Valid values are preserved. Out-of-range values are clamped to configured
    bounds. Invalid types and non-positive limits raise ValueError.

    Args:
        skip: Optional skip value.
        limit: Optional page-size value.

    Returns:
        A `(skip, limit)` tuple.

    Raises:
        ValueError: If either value has an invalid type, or if `limit` is
            non-positive.
    """
    if skip is None:
        safe_skip = DEFAULT_SKIP

    else:
        if isinstance(skip, bool) or not isinstance(skip, int):
            raise ValueError(
                "skip must be an integer."
            )

        safe_skip = max(
            0,
            min(
                skip,
                MAX_SKIP,
            ),
        )

    if limit is None:
        safe_limit = DEFAULT_PAGE_SIZE

    else:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(
                "limit must be an integer."
            )

        if limit <= 0:
            raise ValueError(
                "limit must be greater than zero."
            )

        safe_limit = min(
            limit,
            MAX_PAGE_SIZE,
        )

    return safe_skip, safe_limit


def calculate_total_pages(
    total: int,
    limit: int,
) -> int:
    """
    Calculate the total number of pages for a result set.

    Args:
        total: Non-negative total record count.
        limit: Positive page size.

    Returns:
        The total number of pages.

    Raises:
        ValueError: If either value has an invalid type or `limit` is
            non-positive.
    """
    safe_total = _validate_non_negative_integer(
        total,
        field_name="total",
    )
    safe_limit = _validate_positive_integer(
        limit,
        field_name="limit",
    )

    if safe_total == 0:
        return 0

    return math.ceil(
        safe_total / safe_limit,
    )


# ---------------------------------------------------------------------------
# Public exports
# ---------------------------------------------------------------------------


__all__ = [
    "Cursor",
    "CursorPage",
    "CursorPageMeta",
    "CursorPaginationPageMeta",
    "CursorPaginationParams",
    "CursorPaginatedResponse",
    "Page",
    "PageMeta",
    "PaginationPageMeta",
    "PaginationParams",
    "build_cursor_page_meta",
    "build_cursor_paginated_response",
    "build_page_meta",
    "build_paginated_response",
    "calculate_page",
    "calculate_total_pages",
    "normalize_pagination",
]