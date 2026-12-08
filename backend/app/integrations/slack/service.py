"""Tenant-scoped Slack application service."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from app.core.exceptions import ValidationError
from app.integrations.slack.client import SlackClient
from app.integrations.slack.schemas import (
    SlackChannel,
    SlackChannelMetadata,
    SlackChannelsResponse,
    SlackMessageSearchResponse,
    SlackMessageSummary,
)


logger = logging.getLogger(
    "agentic_bridge.integrations.slack.service",
)


MAX_SLACK_QUERY_CHARS = 200
MAX_SLACK_RESULTS = 100
DEFAULT_SLACK_LIMIT = 20


class SlackService:
    """Provide tenant-scoped, read-only Slack operations."""

    def __init__(
        self,
        *,
        client: SlackClient,
    ) -> None:
        """Initialize the Slack service.

        Args:
            client: Authenticated Slack HTTP client.
        """
        self._client = client

    async def list_channels(
        self,
        *,
        tenant_id: str,
        user_id: str,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> SlackChannelsResponse:
        """List Slack channels accessible to the integration.

        Args:
            tenant_id: Authenticated tenant identifier.
            user_id: Authenticated user identifier.
            limit: Maximum number of channels.
            cursor: Optional Slack pagination cursor.

        Returns:
            A bounded Slack channel response.

        Raises:
            ValidationError: If arguments are invalid.
        """
        normalized_limit = self._validate_limit(
            limit,
        )

        response = await self._client.list_channels(
            tenant_id=tenant_id,
            limit=normalized_limit,
            cursor=cursor,
        )

        channels = [
            SlackChannel(
                id=item["id"],
                name=item.get("name"),
                is_private=item.get("is_private", False),
                is_archived=item.get("is_archived", False),
                member_count=item.get("num_members"),
            )
            for item in response.get("channels", [])
        ]

        return SlackChannelsResponse(
            tenant_id=tenant_id,
            channels=channels,
            next_cursor=response.get(
                "response_metadata",
                {},
            ).get("next_cursor"),
            result_count=len(channels),
        )

    async def get_channel(
        self,
        *,
        tenant_id: str,
        user_id: str,
        channel_id: str,
    ) -> SlackChannelMetadata:
        """Read metadata for a Slack channel.

        Args:
            tenant_id: Authenticated tenant identifier.
            user_id: Authenticated user identifier.
            channel_id: Slack channel identifier.

        Returns:
            Bounded Slack channel metadata.

        Raises:
            ValidationError: If the channel identifier is invalid.
        """
        normalized_channel_id = self._validate_channel_id(
            channel_id,
        )

        response = await self._client.get_channel(
            tenant_id=tenant_id,
            channel_id=normalized_channel_id,
        )

        channel = response.get("channel", {})

        return SlackChannelMetadata(
            tenant_id=tenant_id,
            id=channel.get("id", normalized_channel_id),
            name=channel.get("name"),
            is_private=channel.get("is_private", False),
            is_archived=channel.get("is_archived", False),
            created_at=self._parse_slack_timestamp(
                channel.get("created")
            ),
        )

    async def search_messages(
        self,
        *,
        tenant_id: str,
        user_id: str,
        query: str,
        limit: int | None = None,
        page: int | None = None,
    ) -> SlackMessageSearchResponse:
        """Search Slack messages.

        Args:
            tenant_id: Authenticated tenant identifier.
            user_id: Authenticated user identifier.
            query: Search query.
            limit: Maximum number of results.
            page: One-based result page.

        Returns:
            A bounded Slack message-search response.

        Raises:
            ValidationError: If arguments are invalid.
        """
        normalized_query = self._validate_query(query)
        normalized_limit = self._validate_limit(limit)
        normalized_page = self._validate_page(page)

        response = await self._client.search_messages(
            tenant_id=tenant_id,
            query=normalized_query,
            limit=normalized_limit,
            page=normalized_page,
        )

        messages_response = response.get("messages", {})
        matches = messages_response.get("matches", [])

        messages = [
            SlackMessageSummary(
                channel_id=item.get("channel", {}).get("id"),
                channel_name=item.get("channel", {}).get("name"),
                message_ts=item.get("ts"),
                permalink=item.get("permalink"),
                snippet=self._sanitize_snippet(
                    item.get("text")
                ),
                sent_at=self._parse_slack_timestamp(
                    item.get("ts")
                ),
            )
            for item in matches
        ]

        return SlackMessageSearchResponse(
            tenant_id=tenant_id,
            query=normalized_query,
            messages=messages,
            total_count=int(
                messages_response.get("total", 0)
            ),
            page=normalized_page,
        )

    def _validate_query(self, query: str) -> str:
        """Validate a Slack search query."""
        if not isinstance(query, str):
            raise ValidationError(
                "Slack search query must be a string."
            )

        normalized_query = query.strip()

        if not normalized_query:
            raise ValidationError(
                "Slack search query is required."
            )

        if len(normalized_query) > MAX_SLACK_QUERY_CHARS:
            raise ValidationError(
                f"Slack search query must not exceed "
                f"{MAX_SLACK_QUERY_CHARS} characters."
            )

        return normalized_query

    def _validate_channel_id(self, channel_id: str) -> str:
        """Validate a Slack channel identifier."""
        if not isinstance(channel_id, str):
            raise ValidationError(
                "Slack channel ID must be a string."
            )

        normalized_channel_id = channel_id.strip()

        if not normalized_channel_id:
            raise ValidationError(
                "Slack channel ID is required."
            )

        if len(normalized_channel_id) > 64:
            raise ValidationError(
                "Slack channel ID is invalid."
            )

        return normalized_channel_id

    def _validate_limit(
        self,
        limit: int | None,
    ) -> int:
        """Validate a bounded Slack result limit."""
        if limit is None:
            return DEFAULT_SLACK_LIMIT

        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValidationError(
                "Slack result limit must be an integer."
            )

        if limit < 1:
            raise ValidationError(
                "Slack result limit must be at least 1."
            )

        if limit > MAX_SLACK_RESULTS:
            raise ValidationError(
                f"Slack result limit must not exceed "
                f"{MAX_SLACK_RESULTS}."
            )

        return limit

    def _validate_page(self, page: int | None) -> int:
        """Validate a Slack search page number."""
        if page is None:
            return 1

        if isinstance(page, bool) or not isinstance(page, int):
            raise ValidationError(
                "Slack search page must be an integer."
            )

        if page < 1:
            raise ValidationError(
                "Slack search page must be at least 1."
            )

        if page > 100:
            raise ValidationError(
                "Slack search page must not exceed 100."
            )

        return page

    def _sanitize_snippet(
        self,
        value: str | None,
    ) -> str | None:
        """Return a bounded, non-sensitive message snippet."""
        if not value:
            return None

        return value[:280]

    def _parse_slack_timestamp(
        self,
        value: str | int | float | None,
    ) -> datetime | None:
        """Parse a Slack Unix timestamp into an aware datetime."""
        if value in (None, ""):
            return None

        try:
            return datetime.fromtimestamp(
                float(value),
                tz=UTC,
            )
        except (TypeError, ValueError, OSError):
            return None