"""WordPress compatibility service.

This module provides the service interface expected by the WordPress HTTP
routes. It is intentionally non-persistent and must be replaced with a real
WordPress integration before production use.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Final
from uuid import UUID, uuid4

MAX_TITLE_CHARS: Final[int] = 300
MAX_CONTENT_CHARS: Final[int] = 200_000
MAX_EXCERPT_CHARS: Final[int] = 1_000
MAX_SLUG_CHARS: Final[int] = 200
MAX_TAG_COUNT: Final[int] = 30
MAX_CATEGORY_COUNT: Final[int] = 20
MAX_METADATA_KEYS: Final[int] = 50
MAX_METADATA_VALUE_CHARS: Final[int] = 1_000

_SLUG_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^[a-z0-9]+(?:-[a-z0-9]+)*$",
)


class WordPressServiceError(Exception):
    """Raised when a WordPress operation cannot be completed."""


class WordPressDraftNotFoundError(WordPressServiceError):
    """Raised when a requested WordPress draft does not exist."""


class WordPressDraftValidationError(WordPressServiceError):
    """Raised when a WordPress draft payload is invalid."""


class WordPressService:
    """Compatibility WordPress service used by the HTTP route layer.

    The service is tenant-scoped and stores drafts only in process memory. It
    is suitable for local development and integration testing, but must be
    replaced with a durable, WordPress-backed implementation before production
    use.
    """

    def __init__(self) -> None:
        self._drafts: dict[tuple[UUID, UUID], dict[str, Any]] = {}

    async def list_drafts(
        self,
        *,
        tenant_id: UUID,
        limit: int,
        offset: int,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return a tenant-scoped, paginated collection of WordPress drafts."""

        self._validate_tenant_id(tenant_id)
        self._validate_pagination(limit=limit, offset=offset)

        matching_drafts = [
            self._public_draft(draft)
            for (_, draft_tenant_id), draft in self._drafts.items()
            if draft_tenant_id == tenant_id
        ]

        total = len(matching_drafts)
        page = matching_drafts[offset : offset + limit]

        return page, total

    async def get_draft(
        self,
        *,
        tenant_id: UUID,
        draft_id: UUID,
    ) -> dict[str, Any]:
        """Return one tenant-scoped WordPress draft."""

        self._validate_tenant_id(tenant_id)
        self._validate_draft_id(draft_id)

        draft = self._drafts.get((draft_id, tenant_id))

        if draft is None:
            raise WordPressDraftNotFoundError("WordPress draft not found.")

        return self._public_draft(draft)

    async def create_draft(
        self,
        *,
        tenant_id: UUID,
        payload: Any,
    ) -> dict[str, Any]:
        """Create a tenant-scoped WordPress draft."""

        self._validate_tenant_id(tenant_id)

        data = self._extract_payload(payload)
        self._validate_draft_data(data)

        now = datetime.now(timezone.utc)
        draft_id = uuid4()

        draft: dict[str, Any] = {
            "id": draft_id,
            "tenant_id": tenant_id,
            "status": "draft",
            "created_at": now,
            "updated_at": now,
            "title": data["title"],
            "content": data["content"],
            "excerpt": data.get("excerpt"),
            "slug": data.get("slug") or self._slugify(data["title"]),
            "tags": self._normalize_string_list(data.get("tags"), MAX_TAG_COUNT),
            "categories": self._normalize_string_list(
                data.get("categories"),
                MAX_CATEGORY_COUNT,
            ),
            "metadata": self._normalize_metadata(data.get("metadata")),
            "wordpress_post_id": None,
            "permalink": None,
        }

        self._drafts[(draft_id, tenant_id)] = draft

        return self._public_draft(draft)

    async def update_draft(
        self,
        *,
        tenant_id: UUID,
        draft_id: UUID,
        payload: Any,
    ) -> dict[str, Any]:
        """Apply a partial update to a tenant-scoped WordPress draft."""

        self._validate_tenant_id(tenant_id)
        self._validate_draft_id(draft_id)

        draft = self._drafts.get((draft_id, tenant_id))

        if draft is None:
            raise WordPressDraftNotFoundError("WordPress draft not found.")

        updates = self._extract_payload(
            payload,
            exclude_unset=True,
            exclude_none=True,
        )

        if not updates:
            raise WordPressDraftValidationError(
                "At least one field must be supplied.",
            )

        if "title" in updates:
            self._validate_title(updates["title"])

        if "content" in updates:
            self._validate_content(updates["content"])

        if "slug" in updates:
            self._validate_slug(updates["slug"])

        if "excerpt" in updates:
            self._validate_excerpt(updates["excerpt"])

        if "tags" in updates:
            updates["tags"] = self._normalize_string_list(
                updates["tags"],
                MAX_TAG_COUNT,
            )

        if "categories" in updates:
            updates["categories"] = self._normalize_string_list(
                updates["categories"],
                MAX_CATEGORY_COUNT,
            )

        if "metadata" in updates:
            updates["metadata"] = self._normalize_metadata(updates["metadata"])

        draft.update(updates)
        draft["updated_at"] = datetime.now(timezone.utc)

        return self._public_draft(draft)

    async def publish_draft(
        self,
        *,
        tenant_id: UUID,
        draft_id: UUID,
        payload: Any,
    ) -> dict[str, Any]:
        """Publish a WordPress draft or submit it for review."""

        self._validate_tenant_id(tenant_id)
        self._validate_draft_id(draft_id)

        draft = self._drafts.get((draft_id, tenant_id))

        if draft is None:
            raise WordPressDraftNotFoundError("WordPress draft not found.")

        publish = getattr(payload, "publish", True)

        if not isinstance(publish, bool):
            raise WordPressDraftValidationError(
                "The publish flag must be a boolean.",
            )

        now = datetime.now(timezone.utc)
        draft["status"] = "published" if publish else "pending_review"
        draft["updated_at"] = now

        if publish:
            draft["wordpress_post_id"] = str(uuid4())

        return {
            "id": draft["id"],
            "status": draft["status"],
            "wordpress_post_id": draft.get("wordpress_post_id"),
            "permalink": draft.get("permalink"),
            "published_at": now if publish else None,
        }

    async def delete_draft(
        self,
        *,
        tenant_id: UUID,
        draft_id: UUID,
    ) -> bool:
        """Delete a tenant-scoped WordPress draft."""

        self._validate_tenant_id(tenant_id)
        self._validate_draft_id(draft_id)

        return self._drafts.pop((draft_id, tenant_id), None) is not None

    def _extract_payload(
        self,
        payload: Any,
        *,
        exclude_unset: bool = False,
        exclude_none: bool = False,
    ) -> dict[str, Any]:
        """Safely extract a dictionary from a Pydantic model or mapping."""

        if hasattr(payload, "model_dump"):
            return payload.model_dump(
                exclude_unset=exclude_unset,
                exclude_none=exclude_none,
            )

        if isinstance(payload, dict):
            data = dict(payload)

            if exclude_none:
                data = {
                    key: value
                    for key, value in data.items()
                    if value is not None
                }

            return data

        raise WordPressDraftValidationError(
            "The WordPress draft payload must be an object.",
        )

    def _validate_draft_data(self, data: dict[str, Any]) -> None:
        """Validate required fields for a new WordPress draft."""

        self._validate_title(data.get("title"))
        self._validate_content(data.get("content"))

        if "slug" in data and data["slug"] is not None:
            self._validate_slug(data["slug"])

        if "excerpt" in data and data["excerpt"] is not None:
            self._validate_excerpt(data["excerpt"])

    def _validate_tenant_id(self, tenant_id: Any) -> None:
        """Validate the tenant identifier."""

        if not isinstance(tenant_id, UUID):
            raise WordPressDraftValidationError(
                "A valid tenant identifier is required.",
            )

    def _validate_draft_id(self, draft_id: Any) -> None:
        """Validate the WordPress draft identifier."""

        if not isinstance(draft_id, UUID):
            raise WordPressDraftValidationError(
                "A valid WordPress draft identifier is required.",
            )

    def _validate_pagination(self, *, limit: Any, offset: Any) -> None:
        """Validate list pagination arguments."""

        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise WordPressDraftValidationError(
                "Limit must be a positive integer.",
            )

        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise WordPressDraftValidationError(
                "Offset must be a non-negative integer.",
            )

    def _validate_title(self, title: Any) -> None:
        """Validate the WordPress draft title."""

        if not isinstance(title, str) or not title.strip():
            raise WordPressDraftValidationError(
                "WordPress draft title is required.",
            )

        if len(title) > MAX_TITLE_CHARS:
            raise WordPressDraftValidationError(
                f"WordPress draft title must not exceed {MAX_TITLE_CHARS} characters.",
            )

    def _validate_content(self, content: Any) -> None:
        """Validate the WordPress draft content."""

        if not isinstance(content, str) or not content.strip():
            raise WordPressDraftValidationError(
                "WordPress draft content is required.",
            )

        if len(content) > MAX_CONTENT_CHARS:
            raise WordPressDraftValidationError(
                f"WordPress draft content must not exceed {MAX_CONTENT_CHARS} characters.",
            )

    def _validate_slug(self, slug: Any) -> None:
        """Validate the WordPress draft slug."""

        if not isinstance(slug, str) or not slug.strip():
            raise WordPressDraftValidationError(
                "WordPress draft slug is required.",
            )

        if len(slug) > MAX_SLUG_CHARS:
            raise WordPressDraftValidationError(
                f"WordPress draft slug must not exceed {MAX_SLUG_CHARS} characters.",
            )

        if not _SLUG_PATTERN.fullmatch(slug):
            raise WordPressDraftValidationError(
                "WordPress draft slug must be URL-safe.",
            )

    def _validate_excerpt(self, excerpt: Any) -> None:
        """Validate the WordPress draft excerpt."""

        if not isinstance(excerpt, str):
            raise WordPressDraftValidationError(
                "WordPress draft excerpt must be a string.",
            )

        if len(excerpt) > MAX_EXCERPT_CHARS:
            raise WordPressDraftValidationError(
                f"WordPress draft excerpt must not exceed {MAX_EXCERPT_CHARS} characters.",
            )

    def _slugify(self, value: str) -> str:
        """Create a conservative URL-safe slug from a title."""

        normalized = "".join(
            character if character.isalnum() else "-"
            for character in value.lower().strip()
        )

        while "--" in normalized:
            normalized = normalized.replace("--", "-")

        slug = normalized.strip("-")

        if not slug:
            slug = uuid4().hex[:12]

        return slug[:MAX_SLUG_CHARS]

    def _normalize_string_list(
        self,
        values: Any,
        maximum_count: int,
    ) -> list[str]:
        """Normalize and bound a list of string labels."""

        if values is None:
            return []

        if not isinstance(values, list):
            raise WordPressDraftValidationError(
                "WordPress draft labels must be provided as a list.",
            )

        normalized: list[str] = []

        for value in values:
            if not isinstance(value, str):
                raise WordPressDraftValidationError(
                    "WordPress draft labels must contain only strings.",
                )

            cleaned = value.strip()

            if cleaned:
                normalized.append(cleaned)

        if len(normalized) > maximum_count:
            raise WordPressDraftValidationError(
                f"WordPress draft labels must not exceed {maximum_count} items.",
            )

        return normalized

    def _normalize_metadata(self, metadata: Any) -> dict[str, str]:
        """Normalize and bound non-sensitive WordPress metadata."""

        if metadata is None:
            return {}

        if not isinstance(metadata, dict):
            raise WordPressDraftValidationError(
                "WordPress draft metadata must be an object.",
            )

        if len(metadata) > MAX_METADATA_KEYS:
            raise WordPressDraftValidationError(
                f"WordPress draft metadata must not exceed {MAX_METADATA_KEYS} keys.",
            )

        normalized: dict[str, str] = {}

        for key, value in metadata.items():
            if not isinstance(key, str) or not key.strip():
                raise WordPressDraftValidationError(
                    "WordPress draft metadata keys must be non-empty strings.",
                )

            if not isinstance(value, str):
                raise WordPressDraftValidationError(
                    "WordPress draft metadata values must be strings.",
                )

            if len(value) > MAX_METADATA_VALUE_CHARS:
                raise WordPressDraftValidationError(
                    "WordPress draft metadata values are too large.",
                )

            normalized[key.strip()] = value

        return normalized

    def _public_draft(self, draft: dict[str, Any]) -> dict[str, Any]:
        """Return a copy of a draft without exposing internal storage state."""

        return dict(draft)


wordpress_service = WordPressService()


__all__ = [
    "WordPressDraftNotFoundError",
    "WordPressDraftValidationError",
    "WordPressService",
    "WordPressServiceError",
    "wordpress_service",
]