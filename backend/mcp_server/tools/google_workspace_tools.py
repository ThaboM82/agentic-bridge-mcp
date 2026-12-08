"""
MCP tools for workflow-safe Google Workspace context.


These tools expose only bounded, tenant-scoped metadata and calendar
information. They never expose raw Google API responses, file contents,
storage URLs, provider credentials, or customer PII.


Security and architecture rules:
- Authenticate and authorize every Google Workspace operation.
- Enforce tenant isolation through the authenticated principal.
- Treat query text, file identifiers, and pagination arguments as untrusted
  input.
- Validate and bound every argument before it reaches the Google Workspace
  service.
- Rate-limit Google Workspace operations to protect provider quota and
  downstream capacity.
- Return only sanitized file metadata and calendar summaries.
- Never return or log raw Google API payloads, file contents, download URLs,
  embeddings, credentials, prompts, completions, or customer PII.
- Keep this module thin: Google Workspace API access, normalization, caching,
  and business rules belong in the Google Workspace application service.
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
    "agentic_bridge.mcp_server.tools.google_workspace",
)


REQUIRED_GOOGLE_WORKSPACE_READ_SCOPE = "google_workspace:read"


MAX_QUERY_CHARS = 256
MAX_PAGE_SIZE = 50
MAX_RESULTS = 50
MAX_TIME_RANGE_DAYS = 90
DEFAULT_PAGE_SIZE = 10
DEFAULT_TIME_RANGE_DAYS = 7
MAX_FILE_ID_CHARS = 128
MAX_RESPONSE_DEPTH = 10
MAX_RESPONSE_STRING_CHARS = 20_000
MAX_RESPONSE_ITEMS = 1_000


GOOGLE_WORKSPACE_TOOL_FAMILY = "google_workspace"


GOOGLE_DRIVE_SEARCH_TOOL_NAME = "search_google_drive_files"
GOOGLE_DRIVE_METADATA_TOOL_NAME = "get_google_drive_file_metadata"
GOOGLE_CALENDAR_EVENTS_TOOL_NAME = "list_google_calendar_events"


EXPECTED_TOOL_NAMES = [
    GOOGLE_DRIVE_SEARCH_TOOL_NAME,
    GOOGLE_DRIVE_METADATA_TOOL_NAME,
    GOOGLE_CALENDAR_EVENTS_TOOL_NAME,
]


SENSITIVE_GOOGLE_WORKSPACE_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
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
        "messages",
        "password",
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
        "token",
        "vector",
        "web_content_link",
    }
)


def _is_sensitive_key(
    key: Any,
) -> bool:
    """
    Determine whether a Google Workspace response key must be removed.


    Args:
        key: Response key.


    Returns:
        True when the key is sensitive or unsafe to expose.
    """
    normalized_key = str(key).strip().lower()


    return normalized_key in SENSITIVE_GOOGLE_WORKSPACE_KEYS


def _sanitize_value(
    value: Any,
    *,
    depth: int = 0,
) -> Any:
    """
    Recursively sanitize and bound a Google Workspace response value.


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
            "Google Workspace response nesting exceeds the allowed limit.",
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
                "Google Workspace response contains too many items.",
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


def _serialize_google_workspace_response(
    response: Any,
) -> dict[str, Any]:
    """
    Convert a Google Workspace response into a sanitized JSON-safe dictionary.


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
                "Google Workspace service returned an invalid response.",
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
                "Google Workspace service returned an invalid response.",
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
                "Google Workspace service returned an invalid response.",
            )


        return sanitized_response


    raise ValidationError(
        "Google Workspace service returned an unsupported response type.",
    )


def _get_google_workspace_service() -> Any:
    """
    Return a Google Workspace service instance.


    The service is imported lazily so MCP tool registration and test
    collection do not require the Google Workspace integration implementation
    to be loaded before its dependencies are available.


    Returns:
        A Google Workspace service instance.


    Raises:
        ImportError: If the Google Workspace service module is unavailable.
    """
    from app.integrations.google_workspace.service import (
        GoogleWorkspaceService,
    )


    return GoogleWorkspaceService()


def _normalize_query(
    value: Any,
) -> str:
    """
    Normalize and bound a search query.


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


def _normalize_days(
    value: Any,
) -> int:
    """
    Normalize and bound a time range in days.


    Args:
        value: Raw day-count value.


    Returns:
        A bounded day count.


    Raises:
        ValidationError: If the day count is invalid.
    """
    if value is None:
        return DEFAULT_TIME_RANGE_DAYS


    if not isinstance(value, int) or isinstance(value, bool):
        raise ValidationError(
            "Days must be an integer."
        )


    if value < 1 or value > MAX_TIME_RANGE_DAYS:
        raise ValidationError(
            f"Days must be between 1 and {MAX_TIME_RANGE_DAYS}."
        )


    return value


def _normalize_file_id(
    value: Any,
) -> str:
    """
    Normalize and validate a Google Drive file identifier.


    Args:
        value: Untrusted file identifier.


    Returns:
        A normalized file identifier.


    Raises:
        ValidationError: If the file identifier is invalid.
    """
    if not isinstance(value, str):
        raise ValidationError(
            "File ID must be a string."
        )


    normalized_file_id = value.strip()


    if not normalized_file_id:
        raise ValidationError(
            "File ID is required."
        )


    if len(normalized_file_id) > MAX_FILE_ID_CHARS:
        raise ValidationError(
            f"File ID must be at most {MAX_FILE_ID_CHARS} characters."
        )


    return normalized_file_id


def register_google_workspace_tools(
    mcp: FastMCP,
) -> None:
    """
    Register Google Workspace MCP tools.


    Args:
        mcp: FastMCP server instance.
    """
    @mcp.tool()
    @mcp_tool_error_boundary
    async def search_google_drive_files(
        context: Context,
        *,
        query: str,
        page_size: int | None = None,
    ) -> dict[str, Any]:
        """
        Search Google Drive file metadata.


        Args:
            context: MCP request context.
            query: Search query.
            page_size: Maximum number of results to return.


        Returns:
            Bounded, tenant-scoped file metadata.


        Raises:
            AuthenticationError: If the caller is not authenticated.
            AuthorizationError: If the caller lacks required access.
            ValidationError: If arguments are invalid.
            RateLimitError: If the caller exceeds the configured limit.
        """
        principal = await get_authenticated_principal(context)


        normalized_query = _normalize_query(query)
        normalized_page_size = _normalize_page_size(page_size)


        async def search_drive_files(
            *,
            user_id: str,
        ) -> dict[str, Any]:
            google_workspace_service = _get_google_workspace_service()


            response = await google_workspace_service.search_drive_files(
                tenant_id=principal.tenant_id,
                user_id=user_id,
                query=normalized_query,
                page_size=normalized_page_size,
            )


            return _serialize_google_workspace_response(response)


        response = await with_mcp_context(
            search_drive_files,
            principal=principal,
            tool_name=GOOGLE_DRIVE_SEARCH_TOOL_NAME,
            required_scope=REQUIRED_GOOGLE_WORKSPACE_READ_SCOPE,
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
        )


        serialized_response = _serialize_google_workspace_response(response)


        result_count = len(
            serialized_response.get("files", [])
            if isinstance(serialized_response.get("files"), list)
            else []
        )


        logger.info(
            "mcp_google_drive_files_searched",
            extra={
                "tenant_id": principal.tenant_id,
                "user_id": principal.user_id,
                "result_count": result_count,
                "page_size": normalized_page_size,
            },
        )


        return serialized_response


    @mcp.tool()
    @mcp_tool_error_boundary
    async def get_google_drive_file_metadata(
        context: Context,
        *,
        file_id: str,
    ) -> dict[str, Any]:
        """
        Get bounded Google Drive file metadata.


        Args:
            context: MCP request context.
            file_id: Google Drive file identifier.


        Returns:
            Bounded, tenant-scoped file metadata.


        Raises:
            AuthenticationError: If the caller is not authenticated.
            AuthorizationError: If the caller lacks required access.
            ValidationError: If arguments are invalid.
            RateLimitError: If the caller exceeds the configured limit.
        """
        principal = await get_authenticated_principal(context)


        normalized_file_id = _normalize_file_id(file_id)


        async def load_file_metadata(
            *,
            user_id: str,
        ) -> dict[str, Any]:
            google_workspace_service = _get_google_workspace_service()


            response = await google_workspace_service.get_file_metadata(
                tenant_id=principal.tenant_id,
                user_id=user_id,
                file_id=normalized_file_id,
            )


            return _serialize_google_workspace_response(response)


        response = await with_mcp_context(
            load_file_metadata,
            principal=principal,
            tool_name=GOOGLE_DRIVE_METADATA_TOOL_NAME,
            required_scope=REQUIRED_GOOGLE_WORKSPACE_READ_SCOPE,
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
        )


        logger.info(
            "mcp_google_drive_file_metadata_retrieved",
            extra={
                "tenant_id": principal.tenant_id,
                "user_id": principal.user_id,
            },
        )


        return _serialize_google_workspace_response(response)


    @mcp.tool()
    @mcp_tool_error_boundary
    async def list_google_calendar_events(
        context: Context,
        *,
        days: int | None = None,
    ) -> dict[str, Any]:
        """
        List upcoming Google Calendar events.


        Args:
            context: MCP request context.
            days: Number of days ahead to include.


        Returns:
            Bounded, tenant-scoped calendar event summaries.


        Raises:
            AuthenticationError: If the caller is not authenticated.
            AuthorizationError: If the caller lacks required access.
            ValidationError: If arguments are invalid.
            RateLimitError: If the caller exceeds the configured limit.
        """
        principal = await get_authenticated_principal(context)


        normalized_days = _normalize_days(days)


        async def list_calendar_events(
            *,
            user_id: str,
        ) -> dict[str, Any]:
            google_workspace_service = _get_google_workspace_service()


            response = await google_workspace_service.list_calendar_events(
                tenant_id=principal.tenant_id,
                user_id=user_id,
                days=normalized_days,
            )


            return _serialize_google_workspace_response(response)


        response = await with_mcp_context(
            list_calendar_events,
            principal=principal,
            tool_name=GOOGLE_CALENDAR_EVENTS_TOOL_NAME,
            required_scope=REQUIRED_GOOGLE_WORKSPACE_READ_SCOPE,
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
        )


        serialized_response = _serialize_google_workspace_response(response)


        event_count = len(
            serialized_response.get("events", [])
            if isinstance(serialized_response.get("events"), list)
            else []
        )


        logger.info(
            "mcp_google_calendar_events_listed",
            extra={
                "tenant_id": principal.tenant_id,
                "user_id": principal.user_id,
                "event_count": event_count,
                "days": normalized_days,
            },
        )


        return serialized_response


    register_tool_names(
        EXPECTED_TOOL_NAMES,
        family=GOOGLE_WORKSPACE_TOOL_FAMILY,
    )


    if not isinstance(
        getattr(mcp, "_tool_manager", None),
        SharedToolManagerCompatibilityShim,
    ):
        mcp._tool_manager = SharedToolManagerCompatibilityShim()


    logger.info(
        "google_workspace_tools_registered",
        extra={
            "tool_family": GOOGLE_WORKSPACE_TOOL_FAMILY,
            "tool_count": len(EXPECTED_TOOL_NAMES),
        },
    )


# Configure conservative Google Workspace rate limits.
rate_limiter.configure_tool(
    tool_name=GOOGLE_DRIVE_SEARCH_TOOL_NAME,
    requests_per_minute=30,
    burst=10,
)


rate_limiter.configure_tool(
    tool_name=GOOGLE_DRIVE_METADATA_TOOL_NAME,
    requests_per_minute=60,
    burst=20,
)


rate_limiter.configure_tool(
    tool_name=GOOGLE_CALENDAR_EVENTS_TOOL_NAME,
    requests_per_minute=30,
    burst=10,
)