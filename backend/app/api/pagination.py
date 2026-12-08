"""FastAPI pagination dependencies and response helpers.


This module provides a consistent HTTP pagination contract for list endpoints.


It supports:

- Offset/limit pagination through `skip` and `limit` query parameters.
- Page-based pagination through `page` and `page_size` query parameters.
- Cursor-based pagination through an opaque `cursor` query parameter.
- Standard response envelopes with bounded pagination metadata.


Security and reliability rules:
- Validate and bound every pagination query parameter.
- Clamp out-of-range offset values to configured database-safe bounds.
- Reject invalid page sizes rather than silently accepting them.
- Keep cursor values opaque and bounded.
- Do not expose customer content, credentials, prompts, model completions,
  embeddings, generated code, or internal implementation details.
"""


from __future__ import annotations
from typing import Annotated, Any, Final, Generic, Sequence, TypeVar

from fastapi import Query
from pydantic import BaseModel, Field

from app.core.constants import (
    DEFAULT_PAGE_SIZE,
    DEFAULT_SKIP,
    MAX_PAGE_SIZE,
    MAX_SKIP,
    MIN_PAGE_SIZE,
)
from app.core.pagination import (
    Cursor,
    build_cursor_page_meta,
    build_cursor_paginated_response,
    build_page_meta,
    build_paginated_response,
    calculate_page,
    calculate_total_pages,
    normalize_pagination,
)


ItemType = TypeVar(
    "ItemType",
)



# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------



DEFAULT_API_PAGE_SIZE: Final[int] = DEFAULT_PAGE_SIZE
MAX_API_PAGE_SIZE: Final[int] = MAX_PAGE_SIZE
MIN_API_PAGE_SIZE: Final[int] = MIN_PAGE_SIZE
DEFAULT_API_SKIP: Final[int] = DEFAULT_SKIP
MAX_API_SKIP: Final[int] = MAX_SKIP
MAX_CURSOR_LENGTH: Final[int] = 512



# ---------------------------------------------------------------------------
# Query dependencies
# ---------------------------------------------------------------------------



class OffsetPaginationParams:
    """
    Reusable FastAPI dependency for offset/limit pagination.


    Example:
        @router.get("/documents")
        async def list_documents(
            pagination: Annotated[
                OffsetPaginationParams,
                Depends(),
            ],
        ) -> PaginatedResponse[DocumentSummary]:
            ...
    """


    def __init__(
        self,
        skip: Annotated[
            int,
            Query(
                ge=0,
                le=MAX_API_SKIP,
                description="Number of records to skip.",
            ),
        ] = DEFAULT_API_SKIP,
        limit: Annotated[
            int,
            Query(
                ge=MIN_API_PAGE_SIZE,
                le=MAX_API_PAGE_SIZE,
                description="Maximum number of records to return.",
            ),
        ] = DEFAULT_API_PAGE_SIZE,
    ) -> None:
        """
        Initialize validated offset/limit pagination parameters.


        Args:
            skip: Number of records to skip.
            limit: Maximum number of records to return.
        """
        self.skip = skip
        self.limit = limit


    @property
    def offset(self) -> int:
        """Return the database-compatible offset value."""
        return self.skip


    @property
    def page_size(self) -> int:
        """Return the database-compatible page-size value."""
        return self.limit


    @property
    def page_number(self) -> int:
        """Return the one-based page number represented by this request."""
        return calculate_page(
            skip=self.skip,
            limit=self.limit,
        )


    def build_response(
        self,
        items: Sequence[ItemType],
        *,
        total_count: int,
    ) -> PaginatedResponse[ItemType]:
        """
        Build a paginated HTTP response envelope.


        Args:
            items: Items included in the current page.
            total_count: Total number of matching records.


        Returns:
            A paginated response envelope.
        """
        return build_paginated_response(
            items=items,
            skip=self.skip,
            limit=self.limit,
            total_count=total_count,
        )



class PagePaginationParams:
    """
    Reusable FastAPI dependency for page-based pagination.


    Example:
        @router.get("/workflow-executions")
        async def list_workflow_executions(
            pagination: Annotated[
                PagePaginationParams,
                Depends(),
            ],
        ) -> PaginatedResponse[WorkflowExecutionSummary]:
            ...
    """


    def __init__(
        self,
        page: Annotated[
            int,
            Query(
                ge=1,
                description="One-based page number.",
            ),
        ] = 1,
        page_size: Annotated[
            int,
            Query(
                ge=MIN_API_PAGE_SIZE,
                le=MAX_API_PAGE_SIZE,
                description="Number of records to return per page.",
            ),
        ] = DEFAULT_API_PAGE_SIZE,
    ) -> None:
        """
        Initialize validated page-based pagination parameters.


        Args:
            page: One-based page number.
            page_size: Number of records to return per page.
        """
        self.page = page
        self.page_size = page_size


    @property
    def skip(self) -> int:
        """Return the database-compatible offset value."""
        return (self.page - 1) * self.page_size


    @property
    def limit(self) -> int:
        """Return the database-compatible page-size value."""
        return self.page_size


    def build_response(
        self,
        items: Sequence[ItemType],
        *,
        total_count: int,
    ) -> PaginatedResponse[ItemType]:
        """
        Build a paginated HTTP response envelope.


        Args:
            items: Items included in the current page.
            total_count: Total number of matching records.


        Returns:
            A paginated response envelope.
        """
        return build_paginated_response(
            items=items,
            skip=self.skip,
            limit=self.limit,
            total_count=total_count,
        )



class CursorPaginationParams:
    """
    Reusable FastAPI dependency for cursor-based pagination.


    Example:
        @router.get("/documents/cursor")
        async def list_documents_cursor(
            pagination: Annotated[
                CursorPaginationParams,
                Depends(),
            ],
        ) -> CursorPaginatedResponse[DocumentSummary]:
            ...
    """


    def __init__(
        self,
        cursor: Annotated[
            str | None,
            Query(
                max_length=MAX_CURSOR_LENGTH,
                description=(
                    "Opaque cursor returned by the previous page."
                ),
            ),
        ] = None,
        limit: Annotated[
            int,
            Query(
                ge=MIN_API_PAGE_SIZE,
                le=MAX_API_PAGE_SIZE,
                description="Maximum number of records to return.",
            ),
        ] = DEFAULT_API_PAGE_SIZE,
    ) -> None:
        """
        Initialize validated cursor pagination parameters.


        Args:
            cursor: Opaque cursor from the previous page.
            limit: Maximum number of records to return.
        """
        self.cursor = cursor
        self.limit = limit


    @property
    def decoded_cursor(self) -> Cursor | None:
        """
        Decode the supplied cursor, if present.


        Returns:
            A decoded cursor, or None when no cursor was supplied.


        Raises:
            ValueError: If the supplied cursor is malformed.
        """
        if not self.cursor:
            return None


        return Cursor.decode(
            self.cursor,
        )


    def build_response(
        self,
        items: Sequence[ItemType],
        *,
        next_cursor: str | None,
        previous_cursor: str | None = None,
    ) -> CursorPaginatedResponse[ItemType]:
        """
        Build a cursor-paginated HTTP response envelope.


        Args:
            items: Items included in the current page.
            next_cursor: Opaque cursor for the next page, if available.
            previous_cursor: Opaque cursor for the previous page, if available.


        Returns:
            A cursor-paginated response envelope.
        """
        return build_cursor_paginated_response(
            items=items,
            limit=self.limit,
            has_more=next_cursor is not None,
            next_cursor=next_cursor,
            previous_cursor=previous_cursor,
        )



# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------



class PaginationLinks(BaseModel):
    """Stable pagination link metadata for HTTP list responses."""


    next_skip: int | None = Field(
        default=None,
        ge=0,
        description="Skip value for the next page, if available.",
    )
    previous_skip: int | None = Field(
        default=None,
        ge=0,
        description="Skip value for the previous page, if available.",
    )
    next_page: int | None = Field(
        default=None,
        ge=1,
        description="One-based page number for the next page, if available.",
    )
    previous_page: int | None = Field(
        default=None,
        ge=1,
        description=(
            "One-based page number for the previous page, if available."
        ),
    )



class ApiPaginationMeta(BaseModel):
    """HTTP-specific pagination metadata."""


    skip: int = Field(
        ge=0,
        description="Number of records skipped.",
    )
    limit: int = Field(
        ge=1,
        description="Maximum number of records returned.",
    )
    total_count: int = Field(
        ge=0,
        description="Total number of matching records.",
    )
    returned_count: int = Field(
        ge=0,
        description="Number of records returned in this page.",
    )
    current_page: int = Field(
        ge=1,
        description="One-based page number.",
    )
    total_pages: int = Field(
        ge=0,
        description="Total number of available pages.",
    )
    has_more: bool = Field(
        description="Whether additional records exist.",
    )
    has_previous: bool = Field(
        description="Whether a previous page exists.",
    )
    links: PaginationLinks = Field(
        description="Stable pagination navigation metadata.",
    )



class ApiPaginatedResponse(
    BaseModel,
    Generic[ItemType],
):
    """HTTP paginated response envelope with navigation metadata."""


    items: list[ItemType]
    meta: ApiPaginationMeta



# ---------------------------------------------------------------------------
# HTTP response builders
# ---------------------------------------------------------------------------



def build_api_paginated_response(
    items: Sequence[ItemType],
    *,
    skip: int,
    limit: int,
    total_count: int,
) -> ApiPaginatedResponse[ItemType]:
    """
    Build an HTTP pagination envelope with navigation metadata.


    Args:
        items: Items included in the current page.
        skip: Number of records skipped.
        limit: Maximum number of records returned.
        total_count: Total number of matching records.


    Returns:
        An HTTP paginated response envelope.
    """
    safe_skip, safe_limit = normalize_pagination(
        skip=skip,
        limit=limit,
    )


    item_list = list(
        items,
    )


    page_meta = build_page_meta(
        skip=safe_skip,
        limit=safe_limit,
        total_count=total_count,
        returned_count=len(
            item_list,
        ),
    )


    next_page = (
        page_meta.current_page + 1
        if page_meta.has_more
        else None
    )


    previous_page = (
        page_meta.current_page - 1
        if page_meta.has_previous
        else None
    )


    return ApiPaginatedResponse[ItemType](
        items=item_list,
        meta=ApiPaginationMeta(
            skip=page_meta.skip,
            limit=page_meta.limit,
            total_count=page_meta.total_count,
            returned_count=page_meta.returned_count,
            current_page=page_meta.current_page,
            total_pages=page_meta.total_pages,
            has_more=page_meta.has_more,
            has_previous=page_meta.has_previous,
            links=PaginationLinks(
                next_skip=page_meta.next_skip,
                previous_skip=page_meta.previous_skip,
                next_page=next_page,
                previous_page=previous_page,
            ),
        ),
    )



def build_api_cursor_paginated_response(
    items: Sequence[ItemType],
    *,
    limit: int,
    next_cursor: str | None,
    previous_cursor: str | None = None,
) -> CursorPaginatedResponse[ItemType]:
    """
    Build an HTTP cursor pagination envelope.


    Args:
        items: Items included in the current page.
        limit: Maximum number of records returned.
        next_cursor: Opaque cursor for the next page, if available.
        previous_cursor: Opaque cursor for the previous page, if available.


    Returns:
        An HTTP cursor-paginated response envelope.
    """
    return build_cursor_paginated_response(
        items=items,
        limit=limit,
        has_more=next_cursor is not None,
        next_cursor=next_cursor,
        previous_cursor=previous_cursor,
    )



# ---------------------------------------------------------------------------
# Public exports
# ---------------------------------------------------------------------------


__all__ = [
    "ApiPaginatedResponse",
    "ApiPaginationMeta",
    "CursorPaginationParams",
    "OffsetPaginationParams",
    "PagePaginationParams",
    "PaginationLinks",
    "build_api_cursor_paginated_response",
    "build_api_paginated_response",
]