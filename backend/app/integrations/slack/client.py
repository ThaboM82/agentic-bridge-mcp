"""HTTP client for Slack Web API read operations."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from app.integrations.slack.auth import SlackAuth


logger = logging.getLogger(
    "agentic_bridge.integrations.slack.client",
)


SLACK_API_BASE_URL = "https://slack.com/api"
DEFAULT_TIMEOUT_SECONDS = 30.0


class SlackClient:
    """Thin HTTP client for Slack read-only Web API operations."""

    def __init__(
        self,
        *,
        auth: SlackAuth,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        """Initialize the Slack HTTP client.

        Args:
            auth: Slack authentication provider.
            timeout_seconds: HTTP request timeout in seconds.
        """
        self._auth = auth
        self._timeout_seconds = timeout_seconds
        self._http_client = httpx.AsyncClient(
            timeout=timeout_seconds,
        )

    async def close(self) -> None:
        """Release the underlying HTTP connection pool."""
        await self._http_client.aclose()

    async def list_channels(
        self,
        *,
        tenant_id: str,
        limit: int,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        """List Slack channels accessible to the integration.

        Args:
            tenant_id: Authenticated tenant identifier.
            limit: Maximum number of channels.
            cursor: Optional Slack pagination cursor.

        Returns:
            A raw Slack API response dictionary.
        """
        params: dict[str, Any] = {
            "limit": limit,
            "types": "public_channel,private_channel",
            "exclude_archived": True,
        }

        if cursor:
            params["cursor"] = cursor

        return await self._request(
            tenant_id=tenant_id,
            method="GET",
            path="/conversations.list",
            params=params,
        )

    async def get_channel(
        self,
        *,
        tenant_id: str,
        channel_id: str,
    ) -> dict[str, Any]:
        """Read metadata for a Slack channel.

        Args:
            tenant_id: Authenticated tenant identifier.
            channel_id: Slack channel identifier.

        Returns:
            A raw Slack API response dictionary.
        """
        return await self._request(
            tenant_id=tenant_id,
            method="GET",
            path="/conversations.info",
            params={
                "channel": channel_id,
                "include_locale": False,
            },
        )

    async def search_messages(
        self,
        *,
        tenant_id: str,
        query: str,
        limit: int,
        page: int,
    ) -> dict[str, Any]:
        """Search Slack messages.

        Args:
            tenant_id: Authenticated tenant identifier.
            query: Sanitized Slack search query.
            limit: Maximum number of results.
            page: One-based result page.

        Returns:
            A raw Slack API response dictionary.
        """
        return await self._request(
            tenant_id=tenant_id,
            method="GET",
            path="/search.messages",
            params={
                "query": query,
                "count": limit,
                "page": page,
            },
        )

    async def _request(
        self,
        *,
        tenant_id: str,
        method: str,
        path: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute an authenticated Slack Web API request."""
        bot_token = await self._auth.get_bot_token(
            tenant_id=tenant_id,
        )

        response = await self._http_client.request(
            method=method,
            url=f"{SLACK_API_BASE_URL}{path}",
            params=params,
            headers={
                "Authorization": f"Bearer {bot_token}",
                "Accept": "application/json",
            },
        )

        if response.status_code >= 400:
            logger.warning(
                "slack_request_failed",
                extra={
                    "status_code": response.status_code,
                    "url_path": path,
                },
            )

            response.raise_for_status()

        payload = response.json()

        if not payload.get("ok", False):
            logger.warning(
                "slack_api_error",
                extra={
                    "url_path": path,
                    "error": payload.get("error"),
                },
            )

            raise RuntimeError(
                "Slack API request failed."
            )

        return payload