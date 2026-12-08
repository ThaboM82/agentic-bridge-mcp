"""
Shared pagination schemas.

These schemas provide a stable, tenant-safe pagination contract for CRUD
operations and API responses.

The offset-based contract is intentional:

- `skip` identifies how many matching records to omit.
- `limit` identifies the maximum number of records to return.
- `Page` preserves both values with the matching items and total count.

This module deliberately avoids embedding tenant, user, or business-record
data in pagination metadata.
"""


from __future__ import annotations


from typing import Any, Generic, TypeVar


from pydantic import BaseModel, ConfigDict, Field, field_validator


ItemT = TypeVar("ItemT")


DEFAULT_PAGE_LIMIT = 20
MAX_PAGE_LIMIT = 100
MIN_PAGE_LIMIT = 1
MIN_SKIP = 0


class PaginationParams(BaseModel):
    """
    Validated offset-based pagination parameters.

    Attributes:
        skip: Number of matching records to omit before returning results.
        limit: Maximum number of records to return.

    Examples:
        >>> params = PaginationParams(skip=20, limit=20)
        >>> params.skip
        20
        >>> params.limit
        20
    """

    skip: int = Field(
        default=MIN_SKIP,
        ge=MIN_SKIP,
        description="Number of records to skip before returning results.",
    )

    limit: int = Field(
        default=DEFAULT_PAGE_LIMIT,
        ge=MIN_PAGE_LIMIT,
        le=MAX_PAGE_LIMIT,
        description="Maximum number of records to return.",
    )

    @field_validator("skip", mode="before")
    @classmethod
    def validate_skip(cls, value: Any) -> int:
        """Validate and normalize the pagination offset."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("skip must be an integer.")

        if value < MIN_SKIP:
            raise ValueError(
                f"skip must be greater than or equal to {MIN_SKIP}."
            )

        return value

    @field_validator("limit", mode="before")
    @classmethod
    def validate_limit(cls, value: Any) -> int:
        """Validate and normalize the maximum page size."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("limit must be an integer.")

        if value < MIN_PAGE_LIMIT:
            raise ValueError(
                f"limit must be greater than or equal to {MIN_PAGE_LIMIT}."
            )

        if value > MAX_PAGE_LIMIT:
            raise ValueError(
                f"limit must be less than or equal to {MAX_PAGE_LIMIT}."
            )

        return value

    @property
    def offset(self) -> int:
        """Return the database query offset."""
        return self.skip

    @property
    def page(self) -> int:
        """Return the one-based page number represented by `skip`."""
        return (self.skip // self.limit) + 1

    @property
    def page_size(self) -> int:
        """Return the requested number of records per page."""
        return self.limit

    @classmethod
    def from_page(
        cls,
        *,
        page: int,
        page_size: int,
    ) -> "PaginationParams":
        """
        Create pagination parameters from one-based page values.

        Args:
            page: One-based page number.
            page_size: Number of records per page.

        Returns:
            A `PaginationParams` instance.

        Raises:
            ValueError: If page or page-size values are invalid.
        """
        if isinstance(page, bool) or not isinstance(page, int):
            raise ValueError("page must be an integer.")

        if page < 1:
            raise ValueError("page must be greater than or equal to 1.")

        return cls(
            skip=(page - 1) * page_size,
            limit=page_size,
        )

    @classmethod
    def from_limit_offset(
        cls,
        *,
        limit: int,
        offset: int,
    ) -> "PaginationParams":
        """
        Create pagination parameters from limit and offset values.

        Args:
            limit: Maximum number of records to return.
            offset: Number of records to skip.

        Returns:
            A `PaginationParams` instance.

        Raises:
            ValueError: If limit or offset values are invalid.
        """
        return cls(
            skip=offset,
            limit=limit,
        )


class Page(BaseModel, Generic[ItemT]):
    """
    Paginated result container.

    This model preserves the requested offset and page size alongside the
    matching items and total record count.

    Type parameters:
        ItemT: The type of records contained in `items`.
    """

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        from_attributes=True,
    )

    items: list[ItemT] = Field(
        default_factory=list,
        description="Records included in the current page.",
    )

    total: int = Field(
        ge=0,
        description="Total number of records matching the query.",
    )

    skip: int = Field(
        ge=MIN_SKIP,
        description="Number of records skipped before this page.",
    )

    limit: int = Field(
        ge=MIN_PAGE_LIMIT,
        description="Maximum number of records requested for this page.",
    )

    @field_validator("items", mode="before")
    @classmethod
    def validate_items(cls, value: Any) -> list[ItemT]:
        """Ensure that `items` is a list."""
        if value is None:
            return []

        if not isinstance(value, list):
            raise ValueError("items must be a list.")

        return value

    @field_validator("total", mode="before")
    @classmethod
    def validate_total(cls, value: Any) -> int:
        """Validate the total matching-record count."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("total must be an integer.")

        if value < 0:
            raise ValueError(
                "total must be greater than or equal to 0."
            )

        return value

    @field_validator("skip", mode="before")
    @classmethod
    def validate_skip(cls, value: Any) -> int:
        """Validate the pagination offset."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("skip must be an integer.")

        if value < MIN_SKIP:
            raise ValueError(
                f"skip must be greater than or equal to {MIN_SKIP}."
            )

        return value

    @field_validator("limit", mode="before")
    @classmethod
    def validate_limit(cls, value: Any) -> int:
        """Validate the requested page size."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("limit must be an integer.")

        if value < MIN_PAGE_LIMIT:
            raise ValueError(
                f"limit must be greater than or equal to {MIN_PAGE_LIMIT}."
            )

        if value > MAX_PAGE_LIMIT:
            raise ValueError(
                f"limit must be less than or equal to {MAX_PAGE_LIMIT}."
            )

        return value

    @property
    def page(self) -> int:
        """Return the one-based page number."""
        return (self.skip // self.limit) + 1

    @property
    def page_size(self) -> int:
        """Return the requested page size."""
        return self.limit

    @property
    def offset(self) -> int:
        """Return the database query offset."""
        return self.skip

    @property
    def pages(self) -> int:
        """Return the total number of pages."""
        if self.limit <= 0:
            return 0

        return (self.total + self.limit - 1) // self.limit

    @property
    def has_next(self) -> bool:
        """Return whether another page is available."""
        return self.skip + self.limit < self.total

    @property
    def has_previous(self) -> bool:
        """Return whether a previous page is available."""
        return self.skip > 0

    @property
    def is_empty(self) -> bool:
        """Return whether the current page contains no records."""
        return len(self.items) == 0

    @property
    def next_skip(self) -> int | None:
        """Return the offset for the next page, if one exists."""
        if not self.has_next:
            return None

        return self.skip + self.limit

    @property
    def previous_skip(self) -> int | None:
        """Return the offset for the previous page, if one exists."""
        if not self.has_previous:
            return None

        return max(
            MIN_SKIP,
            self.skip - self.limit,
        )

    def pagination_metadata(self) -> dict[str, int | bool]:
        """
        Return safe, non-sensitive pagination metadata.

        Returns:
            A dictionary containing pagination counters and navigation flags.
        """
        return {
            "total": self.total,
            "skip": self.skip,
            "limit": self.limit,
            "page": self.page,
            "page_size": self.page_size,
            "pages": self.pages,
            "has_next": self.has_next,
            "has_previous": self.has_previous,
        }

    @classmethod
    def create(
        cls,
        *,
        items: list[ItemT],
        total: int,
        skip: int,
        limit: int,
    ) -> "Page[ItemT]":
        """
        Create a validated paginated result.

        Args:
            items: Records included in the current page.
            total: Total number of matching records.
            skip: Number of records skipped before this page.
            limit: Maximum number of records requested.

        Returns:
            A `Page` instance.

        Raises:
            ValueError: If pagination values are invalid.
        """
        if not isinstance(items, list):
            raise ValueError("items must be a list.")

        if isinstance(total, bool) or not isinstance(total, int):
            raise ValueError("total must be an integer.")

        if total < 0:
            raise ValueError(
                "total must be greater than or equal to 0."
            )

        if isinstance(skip, bool) or not isinstance(skip, int):
            raise ValueError("skip must be an integer.")

        if skip < MIN_SKIP:
            raise ValueError(
                f"skip must be greater than or equal to {MIN_SKIP}."
            )

        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer.")

        if limit < MIN_PAGE_LIMIT:
            raise ValueError(
                f"limit must be greater than or equal to {MIN_PAGE_LIMIT}."
            )

        if limit > MAX_PAGE_LIMIT:
            raise ValueError(
                f"limit must be less than or equal to {MAX_PAGE_LIMIT}."
            )

        return cls(
            items=items,
            total=total,
            skip=skip,
            limit=limit,
        )

    @classmethod
    def empty(
        cls,
        *,
        skip: int = MIN_SKIP,
        limit: int = DEFAULT_PAGE_LIMIT,
    ) -> "Page[ItemT]":
        """
        Create an empty paginated result.

        Args:
            skip: Number of records skipped before this page.
            limit: Maximum number of records requested.

        Returns:
            An empty `Page` instance.
        """
        return cls.create(
            items=[],
            total=0,
            skip=skip,
            limit=limit,
        )


__all__ = [
    "DEFAULT_PAGE_LIMIT",
    "MAX_PAGE_LIMIT",
    "MIN_PAGE_LIMIT",
    "MIN_SKIP",
    "Page",
    "PaginationParams",
]