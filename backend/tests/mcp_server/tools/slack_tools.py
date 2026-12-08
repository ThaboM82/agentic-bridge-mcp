"""MCP tools for read-only Slack workspace context.

These tools expose tenant-scoped Slack channel and message-search
capabilities. They never return credentials, raw Slack API responses,
full message bodies, or customer PII.
"""

from __future__ import annotations

import logging
from typing import Any

from fastmcp import Context, FastMCP

from app.integrations.slack.auth import SlackAuth
from app.integrations.slack.client import SlackClient
from app.integrations.slack.service import SlackService
from mcp_server.auth import (
    get_authenticated_principal,
    require_scope,
)
from mcp_server.errors import mcp_tool_error_boundary
from mcp_server.middleware import with_mcp_context
from mcp_server.rate_limit import rate_limiter


logger = logging.getLogger(
    "agentic_bridge.mcp_server.tools.slack",
)


REQUIRED_SLACK_SCOPE = "slack:read"


def _create_slack_service() -> SlackService:
    """Create a Slack service from configured credentials."""
    auth = SlackAuth(
        bot_token="",
    )

    client = SlackClient(
        auth=auth,
    )

    return SlackService(
        client=client,
    )


@mcp_tool_error_boundary
async def list_slack_channels(
    limit: int | None = None,
    cursor: str | None = None,
    context: Context | None = None,
) -> dict[str, Any]:
    """List Slack channels accessible to the integration.

    Args:
        limit: Optional maximum number of channels.
        cursor: Optional Slack pagination cursor.
        context: MCP request context.

    Returns:
        Bounded Slack channel summaries.
    """
    principal = await get_authenticated_principal(context)

    require_scope(
        principal,
        scope=REQUIRED_SLACK_SCOPE,
    )

    service = _create_slack_service()

    async def load_channels() -> Any:
        return await service.list_channels(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            limit=limit,
            cursor=cursor,
        )

    result = await with_mcp_context(
        load_channels,
        principal=principal,
        tool_name="list_slack_channels",
        required_scope=REQUIRED_SLACK_SCOPE,
        tenant_id=principal.tenant_id,
        user_id=principal.user_id,
    )

    logger.info(
        "slack_channels_listed",
        extra={
            "tenant_id": principal.tenant_id,
            "user_id": principal.user_id,
            "result_count": result.result_count,
        },
    )

    return result.model_dump(
        mode="json",
        exclude_none=True,
    )


@mcp_tool_error_boundary
async def get_slack_channel(
    channel_id: str,
    context: Context | None = None,
) -> dict[str, Any]:
    """Read bounded metadata for a Slack channel.

    Args:
        channel_id: Slack channel identifier.
        context: MCP request context.

    Returns:
        Bounded Slack channel metadata.
    """
    principal = await get_authenticated_principal(context)

    require_scope(
        principal,
        scope=REQUIRED_SLACK_SCOPE,
    )

    service = _create_slack_service()

    async def load_channel() -> Any:
        return await service.get_channel(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            channel_id=channel_id,
        )

    result = await with_mcp_context(
        load_channel,
        principal=principal,
        tool_name="get_slack_channel",
        required_scope=REQUIRED_SLACK_SCOPE,
        tenant_id=principal.tenant_id,
        user_id=principal.user_id,
    )

    logger.info(
        "slack_channel_retrieved",
        extra={
            "tenant_id": principal.tenant_id,
            "user_id": principal.user_id,
            "channel_id": result.id,
        },
    )

    return result.model_dump(
        mode="json",
        exclude_none=True,
    )


@mcp_tool_error_boundary
async def search_slack_messages(
    query: str,
    limit: int | None = None,
    page: int | None = None,
    context: Context | None = None,
) -> dict[str, Any]:
    """Search Slack messages.

    Args:
        query: Slack search query.
        limit: Optional maximum number of results.
        page: Optional one-based result page.
        context: MCP request context.

    Returns:
        Bounded Slack message-search results.
    """
    principal = await get_authenticated_principal(context)

    require_scope(
        principal,
        scope=REQUIRED_SLACK_SCOPE,
    )

    service = _create_slack_service()

    async def search_messages() -> Any:
        return await service.search_messages(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            query=query,
            limit=limit,
            page=page,
        )

    result = await with_mcp_context(
        search_messages,
        principal=principal,
        tool_name="search_slack_messages",
        required_scope=REQUIRED_SLACK_SCOPE,
        tenant_id=principal.tenant_id,
        user_id=principal.user_id,
    )

    logger.info(
        "slack_messages_searched",
        extra={
            "tenant_id": principal.tenant_id,
            "user_id": principal.user_id,
            "result_count": result.result_count,
        },
    )

    return result.model_dump(
        mode="json",
        exclude_none=True,
    )


def register_slack_tools(
    mcp: FastMCP,
) -> None:
    """Register Slack MCP tools."""
    mcp.tool()(list_slack_channels)
    mcp.tool()(get_slack_channel)
    mcp.tool()(search_slack_messages)


__all__ = [
    "get_slack_channel",
    "list_slack_channels",
    "register_slack_tools",
    "search_slack_messages",
]