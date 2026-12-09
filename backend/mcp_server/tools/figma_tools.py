"""
Figma MCP tools.


This module exposes secure, tenant-scoped MCP tools for retrieving
workflow-safe Figma design context and frame summaries.


Security and architecture rules:
- Authenticate and authorize every tool invocation.
- Enforce tenant isolation for every Figma operation.
- Treat all MCP tool arguments as untrusted input.
- Validate and bound every argument before it reaches the Figma service.
- Never expose Figma credentials, raw provider responses, source file
  contents, image URLs, customer PII, prompts, completions, or embeddings.
- Never log tool arguments or results that may contain sensitive material.
- Keep MCP tools thin: Figma API access, normalization, caching, and
  business rules belong in the Figma application service.
"""


from __future__ import annotations


import json
import logging
from typing import Any


from fastmcp import Context, FastMCP


from app.core.exceptions import ValidationError
from app.schemas.figma import (
    FigmaDesignContextRequest,
    FigmaDesignContextResponse,
    FigmaFrameSummaryRequest,
    FigmaFrameSummaryResponse,
)
from app.services.figma_service import FigmaService
from mcp_server.auth import get_authenticated_principal
from mcp_server.middleware import with_mcp_context
from mcp_server.tool_registry import (
    SharedToolManagerCompatibilityShim,
    register_tool_names,
)


logger = logging.getLogger(
    "agentic_bridge.mcp_server.tools.figma",
)


REQUIRED_FIGMA_READ_SCOPE = "figma:read"


MAX_FIGMA_FILE_KEY_CHARS = 200
MAX_FIGMA_NODE_ID_CHARS = 200
MAX_FIGMA_QUERY_CHARS = 500
MAX_FIGMA_LIMIT = 50
DEFAULT_FIGMA_LIMIT = 20
MAX_RESPONSE_DEPTH = 10
MAX_RESPONSE_STRING_CHARS = 20_000
MAX_RESPONSE_ITEMS = 1_000


FIGMA_DESIGN_CONTEXT_TOOL_NAME = "get_figma_design_context"
FIGMA_FRAME_SUMMARY_TOOL_NAME = "get_figma_frame_summary"


FIGMA_TOOL_FAMILY = "figma"


SENSITIVE_FIGMA_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "client",
        "client_secret",
        "completion",
        "content",
        "credential",
        "credentials",
        "document_content",
        "download_url",
        "embedding",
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
    }
)


def _get_figma_service() -> FigmaService:
    """
    Create the Figma application service.


    Returns:
        A Figma application service instance.
    """
    return FigmaService()


def _is_sensitive_key(
    key: Any,
) -> bool:
    """
    Determine whether a response key must be removed.


    Args:
        key: Response key.


    Returns:
        True when the key is sensitive or unsafe to expose.
    """
    normalized_key = str(key).strip().lower()

    return normalized_key in SENSITIVE_FIGMA_KEYS


def _truncate_string(
    value: str,
) -> str:
    """
    Bound a response string without exposing unbounded provider content.


    Args:
        value: Response string.


    Returns:
        A bounded string.
    """
    return value[:MAX_RESPONSE_STRING_CHARS]


def _sanitize_value(
    value: Any,
    *,
    depth: int = 0,
) -> Any:
    """
    Recursively sanitize and bound a Figma-service response value.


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
            "Figma response nesting exceeds the allowed limit.",
        )

    if value is None or isinstance(value, bool):
        return value

    if isinstance(value, (int, float)):
        return value

    if isinstance(value, str):
        return _truncate_string(value)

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
                "Figma response contains too many items.",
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

    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return "[UNSERIALIZABLE]"

    return _truncate_string(str(value))


def _serialize_figma_response(
    response: Any,
) -> dict[str, Any]:
    """
    Convert a Figma-service response into a sanitized JSON-safe dictionary.


    Args:
        response: A Pydantic response model or dictionary.


    Returns:
        A bounded, sanitized response dictionary.


    Raises:
        ValidationError: If the response type is unsupported.
    """
    if isinstance(response, dict):
        sanitized_response = _sanitize_value(response)

        if not isinstance(sanitized_response, dict):
            raise ValidationError(
                "Figma service returned an invalid response.",
            )

        return sanitized_response

    if hasattr(response, "model_dump"):
        serialized_response = response.model_dump(
            mode="json",
            exclude_none=True,
        )

        sanitized_response = _sanitize_value(serialized_response)

        if not isinstance(sanitized_response, dict):
            raise ValidationError(
                "Figma service returned an invalid response.",
            )

        return sanitized_response

    raise ValidationError(
        "Figma service returned an unsupported response type.",
    )


def _validate_required_string(
    value: str,
    *,
    field_name: str,
    max_length: int,
) -> str:
    """
    Validate a required, bounded string value.


    Args:
        value: Untrusted string input.
        field_name: Field name used in validation errors.
        max_length: Maximum accepted character count after trimming.


    Returns:
        The normalized string value.


    Raises:
        ValidationError: If the value is absent, empty, or too long.
    """
    if not isinstance(value, str):
        raise ValidationError(
            f"{field_name} must be a string.",
        )

    normalized_value = value.strip()

    if not normalized_value:
        raise ValidationError(
            f"{field_name} is required.",
        )

    if len(normalized_value) > max_length:
        raise ValidationError(
            f"{field_name} must be at most {max_length} characters.",
        )

    return normalized_value


def _validate_optional_query(
    value: str | None,
) -> str | None:
    """
    Validate an optional Figma design-context query.


    Args:
        value: Optional untrusted query text.


    Returns:
        A normalized query string, or ``None`` when no query was supplied.


    Raises:
        ValidationError: If the query is empty or exceeds its bound.
    """
    if value is None:
        return None

    return _validate_required_string(
        value,
        field_name="query",
        max_length=MAX_FIGMA_QUERY_CHARS,
    )


def _validate_optional_limit(
    value: int | None,
) -> int:
    """
    Validate an optional bounded result limit.


    Args:
        value: Optional untrusted limit value.


    Returns:
        A validated result limit.


    Raises:
        ValidationError: If the limit is not an integer or is out of range.
    """
    if value is None:
        return DEFAULT_FIGMA_LIMIT

    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(
            "limit must be an integer.",
        )

    if value < 1 or value > MAX_FIGMA_LIMIT:
        raise ValidationError(
            f"limit must be between 1 and {MAX_FIGMA_LIMIT}.",
        )

    return value


def _validate_figma_file_key(
    figma_file_key: str,
) -> str:
    """
    Validate and normalize a Figma file key.


    Args:
        figma_file_key: Untrusted Figma file identifier.


    Returns:
        A normalized Figma file key.


    Raises:
        ValidationError: If the file key is invalid.
    """
    return _validate_required_string(
        figma_file_key,
        field_name="figma_file_key",
        max_length=MAX_FIGMA_FILE_KEY_CHARS,
    )


def _validate_figma_node_id(
    figma_node_id: str,
) -> str:
    """
    Validate and normalize a Figma node identifier.


    Args:
        figma_node_id: Untrusted Figma node identifier.


    Returns:
        A normalized Figma node identifier.


    Raises:
        ValidationError: If the node identifier is invalid.
    """
    return _validate_required_string(
        figma_node_id,
        field_name="figma_node_id",
        max_length=MAX_FIGMA_NODE_ID_CHARS,
    )


async def get_figma_design_context(
    context: Context,
    *,
    figma_file_key: str,
    query: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """
    Retrieve workflow-safe Figma design context.


    Args:
        context: MCP request context.
        figma_file_key: Figma file identifier.
        query: Optional design-context query.
        limit: Optional maximum number of context items.


    Returns:
        A bounded, tenant-safe Figma design-context response.


    Raises:
        AuthenticationError: If the caller is not authenticated.
        AuthorizationError: If the caller lacks required access.
        ValidationError: If arguments are invalid.
        RateLimitError: If the caller exceeds the configured limit.
    """
    principal = await get_authenticated_principal(context)

    validated_file_key = _validate_figma_file_key(figma_file_key)
    validated_query = _validate_optional_query(query)
    validated_limit = _validate_optional_limit(limit)

    request = FigmaDesignContextRequest(
        figma_file_key=validated_file_key,
        query=validated_query,
        limit=validated_limit,
    )
    async def load_design_context(
        *,
        user_id: str,
        request: FigmaDesignContextRequest,
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        # tenant_id is accepted for middleware/test-handler compatibility only.
        # Tenant identity always comes from the authenticated principal.
        del tenant_id

        figma_service = _get_figma_service()

        response = await figma_service.get_design_context(
            tenant_id=principal.tenant_id,
            user_id=user_id,
            request=request,
        )

        return _serialize_figma_response(response)

    response = await with_mcp_context(
        load_design_context,
        principal=principal,
        tool_name=FIGMA_DESIGN_CONTEXT_TOOL_NAME,
        required_scope=REQUIRED_FIGMA_READ_SCOPE,
        tenant_id=principal.tenant_id,
        user_id=principal.user_id,
        request=request,
    )

    logger.info(
        "figma_design_context_retrieved",
        extra={
            "tenant_id": principal.tenant_id,
            "user_id": principal.user_id,
            "item_count": len(
                response.get("items", [])
                if isinstance(response.get("items"), list)
                else []
            ),
            "truncated": bool(
                response.get("truncated", False)
            ),
        },
    )

    return response

async def get_figma_frame_summary(
    context: Context,
    *,
    figma_file_key: str,
    figma_node_id: str,
) -> dict[str, Any]:
    """
    Retrieve a workflow-safe Figma frame summary.


    Args:
        context: MCP request context.
        figma_file_key: Figma file identifier.
        figma_node_id: Figma node identifier.


    Returns:
        A bounded, tenant-safe Figma frame-summary response.


    Raises:
        AuthenticationError: If the caller is not authenticated.
        AuthorizationError: If the caller lacks required access.
        ValidationError: If arguments are invalid.
        RateLimitError: If the caller exceeds the configured limit.
    """
    principal = await get_authenticated_principal(context)

    validated_file_key = _validate_figma_file_key(figma_file_key)
    validated_node_id = _validate_figma_node_id(figma_node_id)

    request = FigmaFrameSummaryRequest(
        figma_file_key=validated_file_key,
        figma_node_id=validated_node_id,
    )

    async def load_frame_summary(
        *,
        user_id: str,
        request: FigmaFrameSummaryRequest,
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        # tenant_id is accepted for middleware/test-handler compatibility only.
        # Tenant identity always comes from the authenticated principal.
        del tenant_id

        figma_service = _get_figma_service()

        response = await figma_service.get_frame_summary(
            tenant_id=principal.tenant_id,
            user_id=user_id,
            request=request,
        )

        return _serialize_figma_response(response)

    response = await with_mcp_context(
        load_frame_summary,
        principal=principal,
        tool_name=FIGMA_FRAME_SUMMARY_TOOL_NAME,
        required_scope=REQUIRED_FIGMA_READ_SCOPE,
        tenant_id=principal.tenant_id,
        user_id=principal.user_id,
        request=request,
    )

    logger.info(
        "figma_frame_summary_retrieved",
        extra={
            "tenant_id": principal.tenant_id,
            "user_id": principal.user_id,
        },
    )

    return response  
  
def register_figma_tools(
    mcp: FastMCP,
) -> None:
    """
    Register Figma-related MCP tools.


    Args:
        mcp: The MCP server instance.
    """
    tool_names = [
        FIGMA_DESIGN_CONTEXT_TOOL_NAME,
        FIGMA_FRAME_SUMMARY_TOOL_NAME,
    ]

    mcp.tool()(get_figma_design_context)
    mcp.tool()(get_figma_frame_summary)

    register_tool_names(
        tool_names,
        family=FIGMA_TOOL_FAMILY,
    )

    if not isinstance(
        getattr(mcp, "_tool_manager", None),
        SharedToolManagerCompatibilityShim,
    ):
        mcp._tool_manager = SharedToolManagerCompatibilityShim()

    logger.info(
        "figma_tools_registered",
        extra={
            "tool_family": FIGMA_TOOL_FAMILY,
            "tool_count": len(tool_names),
        },
    )