"""
MCP tools for workflow-safe Slack workspace context.


These tools expose only bounded, tenant-scoped channel and message-search
metadata. They never expose raw Slack API responses, full message bodies,
provider credentials, or customer PII.


Security and architecture rules:
- Authenticate and authorize every Slack operation.
- Enforce tenant isolation through the authenticated principal.
- Treat query text and pagination arguments as untrusted input.
- Validate and bound every argument before it reaches the Slack service.
- Rate-limit Slack operations to protect provider quota and downstream
  capacity.
- Return only sanitized channel summaries and bounded message-search metadata.
- Never return or log raw Slack API payloads, full message bodies, file
  contents, credentials, embeddings, prompts, completions, or customer PII.
- Keep this module thin: Slack API access, normalization, caching, and
  business rules belong in the Slack application service.
"""


from __future__ import annotations


import logging
from typing import Any


from fastmcp import Context, FastMCP


from app.core.exceptions import ValidationError
from mcp_server.auth import get_authenticated_principal
from mcp_server.errors import mcp_tool_error_boundary
from mcp_server.middleware import with_mcp_context
from mcp_server.rate_limit import rate_limiter
from mcp_server.tool_registry import (
    SharedToolManagerCompatibilityShim,
    register_tool_names,
)


logger = logging.getLogger(
    "agentic_bridge.mcp_server.tools.slack",
)


REQUIRED_SLACK_READ_SCOPE = "slack:read"


MAX_QUERY_CHARS = 256
MAX_PAGE_SIZE = 50
DEFAULT_PAGE_SIZE = 20
MAX_RESPONSE_DEPTH = 10
MAX_RESPONSE_STRING_CHARS = 20_000
MAX_RESPONSE_ITEMS = 1_000


SLACK_TOOL_FAMILY = "slack"


SLACK_CHANNELS_TOOL_NAME = "list_slack_channels"
SLACK_MESSAGES_TOOL_NAME = "search_slack_messages"


EXPECTED_TOOL_NAMES = [
    SLACK_CHANNELS_TOOL_NAME,
    SLACK_MESSAGES_TOOL_NAME,
]


SENSITIVE_SLACK_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "bot_token",
        "client",
        "client_secret",
        "completion",
        "content",
        "cookie",
        "credential",
        "credentials",
        "database_url",
        "document_content",
        "download_url",
        "embedding",
        "file_content",
        "file_url",
        "image_url",
        "message_body",
        "message_text",
        "messages",
        "password",
        "permalink",
        "private_key",
        "prompt",
        "raw_content",
        "raw_response",
        "refresh_token",
        "secret",
        "signed_url",
        "source_content",
        "storage_path",
        "storage_url",
        "text",
        "token",
        "vector",
    }
)


def _is_sensitive_key(
    key: Any,
) -> bool:
    """
    Determine whether a Slack response key must be removed.


    Args:
        key: Response key.


    Returns:
        True when the key is sensitive or unsafe to expose.
    """
    normalized_key = str(key).strip().lower()


    return normalized_key in SENSITIVE_SLACK_KEYS


def _sanitize_value(
    value: Any,
    *,
    depth: int = 0,
) -> Any:
    """
    Recursively sanitize and bound a Slack-service response value.


    Args:
        value: Response value.
        depth: Current recursion depth.


    Returns:
        A bounded, JSON-safe value.


    Raises:
        ValidationError: If the response nesting exceeds the allowed limit.
    """
    if depth > MAX_RESPONSE_DEPTH:
        raise ValidationError(
            "Slack response nesting exceeds the allowed limit.",
        )


    if value is None or isinstance(value, bool):
        return value


    if isinstance(value, (int, float)):
        return value


    if isinstance(value, str):
        return value[:MAX_RESPONSE_STRING_CHARS]


    if isinstance(value, dict):
        sanitized_value: dict[str, Any] = {}


        for key, item in value.items():
            if _is_sensitive_key(key):
                continue


            sanitized_value[str(key)] = _sanitize_value(
                item,
                depth=depth + 1,
            )


        return sanitized_value


    if isinstance(value, (list, tuple)):
        if len(value) > MAX_RESPONSE_ITEMS:
            raise ValidationError(
                "Slack response contains too many items.",
            )


        return [
            _sanitize_value(
                item,
                depth=depth + 1,
            )
            for item in value
        ]


    if hasattr(value, "model_dump"):
        return _sanitize_value(
            value.model_dump(
                mode="json",
                exclude_none=True,
            ),
            depth=depth + 1,
        )


    if hasattr(value, "__dict__"):
        return _sanitize_value(
            {
                key: item
                for key, item in vars(value).items()
                if not key.startswith("_")
            },
            depth=depth + 1,
        )


    try:
        import json


        json.dumps(value)
    except (TypeError, ValueError):
        return "[UNSERIALIZABLE]"


    return str(value)[:MAX_RESPONSE_STRING_CHARS]


def _serialize_slack_response(
    response: Any,
) -> dict[str, Any]:
    """
    Convert a Slack-service response into a sanitized JSON-safe dictionary.


    Args:
        response: A dictionary, Pydantic model, or simple response object.


    Returns:
        A bounded, sanitized response dictionary.


    Raises:
        ValidationError: If the response type is unsupported.
    """
    if isinstance(response, dict):
        sanitized_response = _sanitize_value(response)


        if not isinstance(sanitized_response, dict):
            raise ValidationError(
                "Slack service returned an invalid response.",
            )


        return sanitized_response


    if hasattr(response, "model_dump"):
        sanitized_response = _sanitize_value(
            response.model_dump(
                mode="json",
                exclude_none=True,
            ),
        )


        if not isinstance(sanitized_response, dict):
            raise ValidationError(
                "Slack service returned an invalid response.",
            )


        return sanitized_response


    if hasattr(response, "__dict__"):
        sanitized_response = _sanitize_value(
            {
                key: value
                for key, value in vars(response).items()
                if not key.startswith("_")
            },
        )


        if not isinstance(sanitized_response, dict):
            raise ValidationError(
                "Slack service returned an invalid response.",
            )


        return sanitized_response


    raise ValidationError(
        "Slack service returned an unsupported response type.",
    )


def _get_slack_service() -> Any:
    """
    Return a Slack service instance.


    The service is imported lazily so MCP tool registration and test
    collection do not require the Slack integration implementation to be
    loaded before its dependencies are available.


    Returns:
        A Slack service instance.


    Raises:
        ImportError: If the Slack service module is unavailable.
    """
    from app.integrations.slack.service import (
        SlackService,
    )


    return SlackService()


def _normalize_query(
    value: Any,
) -> str:
    """
    Normalize and bound a Slack search query.


    Args:
        value: Raw query value.


    Returns:
        A bounded query string.


    Raises:
        ValidationError: If the query is invalid.
    """
    if not isinstance(value, str):
        raise ValidationError(
            "Query must be a string."
        )


    query = value.strip()


    if not query:
        raise ValidationError(
            "Query is required."
        )


    if len(query) > MAX_QUERY_CHARS:
        raise ValidationError(
            f"Query must be at most {MAX_QUERY_CHARS} characters."
        )


    return query


def _normalize_page_size(
    value: Any,
) -> int:
    """
    Normalize and bound a page size.


    Args:
        value: Raw page-size value.


    Returns:
        A bounded page size.


    Raises:
        ValidationError: If page size is invalid.
    """
    if value is None:
        return DEFAULT_PAGE_SIZE


    if not isinstance(value, int) or isinstance(value, bool):
        raise ValidationError(
            "Page size must be an integer."
        )


    if value < 1 or value > MAX_PAGE_SIZE:
        raise ValidationError(
            f"Page size must be between 1 and {MAX_PAGE_SIZE}."
        )


    return value


def register_slack_tools(
    mcp: FastMCP,
) -> None:
    """
    Register Slack MCP tools.


    Args:
        mcp: FastMCP server instance.
    """
    @mcp.tool()
    @mcp_tool_error_boundary
    async def list_slack_channels(
        context: Context,
        *,
        page_size: int | None = None,
    ) -> dict[str, Any]:
        """
        List Slack channels available to the authorized tenant.


        Args:
            context: MCP request context.
            page_size: Maximum number of channels to return.


        Returns:
            Bounded, tenant-scoped Slack channel summaries.


        Raises:
            AuthenticationError: If the caller is not authenticated.
            AuthorizationError: If the caller lacks required access.
            ValidationError: If arguments are invalid.
            RateLimitError: If the caller exceeds the configured limit.
        """
        principal = await get_authenticated_principal(context)


        normalized_page_size = _normalize_page_size(page_size)


        async def list_channels(
            *,
            user_id: str,
        ) -> dict[str, Any]:
            slack_service = _get_slack_service()


            response = await slack_service.list_channels(
                tenant_id=principal.tenant_id,
                user_id=user_id,
                page_size=normalized_page_size,
            )


            return _serialize_slack_response(response)


        response = await with_mcp_context(
            list_channels,
            principal=principal,
            tool_name=SLACK_CHANNELS_TOOL_NAME,
            required_scope=REQUIRED_SLACK_READ_SCOPE,
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
        )


        serialized_response = _serialize_slack_response(response)


        channel_count = len(
            serialized_response.get("channels", [])
            if isinstance(serialized_response.get("channels"), list)
            else []
        )


        logger.info(
            "mcp_slack_channels_listed",
            extra={
                "tenant_id": principal.tenant_id,
                "user_id": principal.user_id,
                "channel_count": channel_count,
                "page_size": normalized_page_size,
            },
        )


        return serialized_response


    @mcp.tool()
    @mcp_tool_error_boundary
    async def search_slack_messages(
        context: Context,
        *,
        query: str,
        page_size: int | None = None,
    ) -> dict[str, Any]:
        """
        Search tenant-scoped Slack messages.


        Args:
            context: MCP request context.
            query: Search query.
            page_size: Maximum number of results to return.


        Returns:
            Bounded, tenant-scoped Slack message-search metadata.


        Raises:
            AuthenticationError: If the caller is not authenticated.
            AuthorizationError: If the caller lacks required access.
            ValidationError: If arguments are invalid.
            RateLimitError: If the caller exceeds the configured limit.
        """
        principal = await get_authenticated_principal(context)


        normalized_query = _normalize_query(query)
        normalized_page_size = _normalize_page_size(page_size)


        async def search_messages(
            *,
            user_id: str,
        ) -> dict[str, Any]:
            slack_service = _get_slack_service()


            response = await slack_service.search_messages(
                tenant_id=principal.tenant_id,
                user_id=user_id,
                query=normalized_query,
                page_size=normalized_page_size,
            )


            return _serialize_slack_response(response)


        response = await with_mcp_context(
            search_messages,
            principal=principal,
            tool_name=SLACK_MESSAGES_TOOL_NAME,
            required_scope=REQUIRED_SLACK_READ_SCOPE,
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
        )


        serialized_response = _serialize_slack_response(response)


        result_count = len(
            serialized_response.get("messages", [])
            if isinstance(serialized_response.get("messages"), list)
            else []
        )


        logger.info(
            "mcp_slack_messages_searched",
            extra={
                "tenant_id": principal.tenant_id,
                "user_id": principal.user_id,
                "result_count": result_count,
                "page_size": normalized_page_size,
            },
        )


        return serialized_response


    register_tool_names(
        EXPECTED_TOOL_NAMES,
        family=SLACK_TOOL_FAMILY,
    )


    if not isinstance(
        getattr(mcp, "_tool_manager", None),
        SharedToolManagerCompatibilityShim,
    ):
        mcp._tool_manager = SharedToolManagerCompatibilityShim()


    logger.info(
        "slack_tools_registered",
        extra={
            "tool_family": SLACK_TOOL_FAMILY,
            "tool_count": len(EXPECTED_TOOL_NAMES),
        },
    )


# Configure conservative Slack rate limits.
rate_limiter.configure_tool(
    tool_name=SLACK_CHANNELS_TOOL_NAME,
    requests_per_minute=30,
    burst=10,
)


rate_limiter.configure_tool(
    tool_name=SLACK_MESSAGES_TOOL_NAME,
    requests_per_minute=30,
    burst=10,
)