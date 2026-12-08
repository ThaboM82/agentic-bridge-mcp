"""
MCP CMS tools.


These tools expose a narrow, authenticated interface to AgenticBridge CMS
content: listing, inspecting, searching, creating drafts, and requesting
publication of approved content.


Security and architecture rules:
- Authenticate and authorize every CMS operation.
- Enforce tenant isolation through the authenticated principal.
- Treat all CMS arguments and content as untrusted input.
- Validate and bound every argument before it reaches a CMS service.
- Never return or log raw storage URLs, signed URLs, credentials, internal
  identifiers, customer PII, or unpublished draft contents unless explicitly
  authorized.
- CMS publication remains governed by workflow approval and CMS policy.
- Keep this module thin: content business rules belong in the CMS service.
"""


from __future__ import annotations


import logging
from typing import Any


from fastmcp import Context, FastMCP


from app.core.exceptions import AuthorizationError, ValidationError
from mcp_server.auth import (
    get_authenticated_principal,
    require_scope,
)
from mcp_server.dependencies import get_cms_service
from mcp_server.errors import mcp_tool_error_boundary
from mcp_server.middleware import with_mcp_context
from mcp_server.rate_limit import rate_limiter
from mcp_server.schemas import (
    CMSContentCreateRequest,
    CMSContentListRequest,
    CMSContentSearchRequest,
    CMSContentSummaryRequest,
    CMSContentUpdateRequest,
    CMSPublishRequest,
)
from mcp_server.tool_registry import (
    SharedToolManagerCompatibilityShim,
    register_tool_names,
)


logger = logging.getLogger(
    "agentic_bridge.mcp_server.tools.cms",
)


REQUIRED_CMS_READ_SCOPE = "cms:read"
REQUIRED_CMS_WRITE_SCOPE = "cms:write"
REQUIRED_CMS_PUBLISH_SCOPE = "cms:publish"


DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100


DEFAULT_SEARCH_LIMIT = 10
MAX_SEARCH_LIMIT = 50


MAX_TITLE_LENGTH = 200
MAX_CONTENT_LENGTH = 100_000
MAX_TAG_COUNT = 50
MAX_TAG_LENGTH = 100
MAX_METADATA_KEYS = 50
MAX_METADATA_DEPTH = 10
MAX_METADATA_STRING_LENGTH = 1_000
MAX_COMMENT_LENGTH = 2_000
MAX_CONTENT_ID_LENGTH = 128


SUPPORTED_CMS_CONTENT_TYPES = frozenset(
    {
        "article",
        "documentation",
        "guide",
    }
)


CMS_TOOL_FAMILY = "cms"


CMS_LIST_TOOL_NAME = "list_cms_content"
CMS_GET_TOOL_NAME = "get_cms_content"
CMS_SEARCH_TOOL_NAME = "search_cms_content"
CMS_CREATE_TOOL_NAME = "create_cms_draft"
CMS_UPDATE_TOOL_NAME = "update_cms_draft"
CMS_PUBLISH_TOOL_NAME = "request_cms_publication"


SENSITIVE_CMS_KEYS = frozenset(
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
        "database_url",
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


def _is_sensitive_key(
    key: Any,
) -> bool:
    """
    Determine whether a CMS response key must be removed.


    Args:
        key: Response key.


    Returns:
        True when the key is sensitive or unsafe to expose.
    """
    normalized_key = str(key).strip().lower()


    return normalized_key in SENSITIVE_CMS_KEYS


def _sanitize_value(
    value: Any,
    *,
    depth: int = 0,
) -> Any:
    """
    Recursively sanitize and bound a CMS-service response value.


    Args:
        value: Response value.
        depth: Current recursion depth.


    Returns:
        A bounded, JSON-safe value.


    Raises:
        ValidationError: If the response nesting exceeds the allowed limit.
    """
    max_response_items = 1_000
    max_response_string_chars = 20_000


    if depth > MAX_METADATA_DEPTH:
        raise ValidationError(
            "CMS response nesting exceeds the allowed limit.",
        )


    if value is None or isinstance(value, bool):
        return value


    if isinstance(value, (int, float)):
        return value


    if isinstance(value, str):
        return value[:max_response_string_chars]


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
        if len(value) > max_response_items:
            raise ValidationError(
                "CMS response contains too many items.",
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


    return str(value)[:max_response_string_chars]


def _serialize_cms_response(
    response: Any,
) -> dict[str, Any]:
    """
    Convert a CMS-service response into a sanitized JSON-safe dictionary.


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
                "CMS service returned an invalid response.",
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
                "CMS service returned an invalid response.",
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
                "CMS service returned an invalid response.",
            )


        return sanitized_response


    raise ValidationError(
        "CMS service returned an unsupported response type.",
    )


def _validate_content_id(
    content_id: Any,
) -> str:
    """
    Validate and normalize a CMS content identifier.


    Args:
        content_id: Untrusted CMS content identifier.


    Returns:
        A normalized content identifier.


    Raises:
        ValidationError: If the identifier is invalid.
    """
    if not isinstance(content_id, str):
        raise ValidationError(
            "content_id must be a string."
        )


    normalized_content_id = content_id.strip()


    if not normalized_content_id:
        raise ValidationError(
            "content_id is required."
        )


    if len(normalized_content_id) > MAX_CONTENT_ID_LENGTH:
        raise ValidationError(
            "content_id exceeds the maximum allowed length.",
        )


    return normalized_content_id


def _validate_title(
    title: Any,
) -> str:
    """
    Validate and normalize a CMS content title.


    Args:
        title: Untrusted CMS content title.


    Returns:
        A normalized title.


    Raises:
        ValidationError: If the title is invalid.
    """
    if not isinstance(title, str):
        raise ValidationError(
            "title must be a string."
        )


    normalized_title = title.strip()


    if not normalized_title:
        raise ValidationError(
            "title is required."
        )


    if len(normalized_title) > MAX_TITLE_LENGTH:
        raise ValidationError(
            f"title must be at most {MAX_TITLE_LENGTH} characters.",
        )


    return normalized_title


def _validate_content(
    content: Any,
) -> str:
    """
    Validate and normalize CMS body content.


    Args:
        content: Untrusted CMS body content.


    Returns:
        A normalized content value.


    Raises:
        ValidationError: If the content is invalid.
    """
    if not isinstance(content, str):
        raise ValidationError(
            "content must be a string."
        )


    normalized_content = content.strip()


    if not normalized_content:
        raise ValidationError(
            "content is required."
        )


    if len(normalized_content) > MAX_CONTENT_LENGTH:
        raise ValidationError(
            f"content must be at most {MAX_CONTENT_LENGTH} characters.",
        )


    return normalized_content


def _validate_content_type(
    content_type: Any,
) -> str:
    """
    Validate and normalize a CMS content type.


    Args:
        content_type: Caller-supplied content type.


    Returns:
        A bounded content-type identifier.


    Raises:
        ValidationError: If the content type is invalid.
    """
    if content_type is None:
        return "article"


    if not isinstance(content_type, str):
        raise ValidationError(
            "content_type must be a string."
        )


    normalized_content_type = content_type.strip().lower()


    if normalized_content_type not in SUPPORTED_CMS_CONTENT_TYPES:
        raise ValidationError(
            "CMS content type is not supported.",
        )


    return normalized_content_type


def _validate_tags(
    tags: list[str] | None,
) -> list[str]:
    """
    Validate and normalize optional CMS content tags.


    Args:
        tags: Optional untrusted tags.


    Returns:
        A bounded, de-duplicated list of tags.


    Raises:
        ValidationError: If tags are invalid.
    """
    if tags is None:
        return []


    if not isinstance(tags, list):
        raise ValidationError(
            "tags must be a list.",
        )


    if len(tags) > MAX_TAG_COUNT:
        raise ValidationError(
            f"tags may contain at most {MAX_TAG_COUNT} items.",
        )


    normalized_tags: list[str] = []
    seen_tags: set[str] = set()


    for tag in tags:
        if not isinstance(tag, str):
            raise ValidationError(
                "tags must contain string values."
            )


        normalized_tag = tag.strip()


        if not normalized_tag:
            raise ValidationError(
                "tags may not contain empty values."
            )


        if len(normalized_tag) > MAX_TAG_LENGTH:
            raise ValidationError(
                "A tag exceeds the maximum allowed length."
            )


        if normalized_tag not in seen_tags:
            seen_tags.add(normalized_tag)
            normalized_tags.append(normalized_tag)


    return normalized_tags


def _validate_metadata(
    metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Validate and normalize optional CMS metadata.


    Args:
        metadata: Optional untrusted metadata.


    Returns:
        A bounded metadata dictionary.


    Raises:
        ValidationError: If metadata is invalid.
    """
    if metadata is None:
        return {}


    if not isinstance(metadata, dict):
        raise ValidationError(
            "metadata must be an object."
        )


    if len(metadata) > MAX_METADATA_KEYS:
        raise ValidationError(
            f"metadata may contain at most {MAX_METADATA_KEYS} keys."
        )


    return metadata


def _validate_comment(
    comment: str | None,
) -> str | None:
    """
    Validate and normalize an optional publication comment.


    Args:
        comment: Optional untrusted comment.


    Returns:
        A normalized comment, or ``None``.


    Raises:
        ValidationError: If the comment is invalid.
    """
    if comment is None:
        return None


    if not isinstance(comment, str):
        raise ValidationError(
            "comment must be a string."
        )


    normalized_comment = comment.strip()


    if not normalized_comment:
        return None


    if len(normalized_comment) > MAX_COMMENT_LENGTH:
        raise ValidationError(
            f"comment must be at most {MAX_COMMENT_LENGTH} characters."
        )


    return normalized_comment


def register_cms_tools(
    mcp: FastMCP,
) -> None:
    """
    Register CMS MCP tools.


    Args:
        mcp: The MCP server instance.
    """
    @mcp.tool()
    @mcp_tool_error_boundary
    async def list_cms_content(
        content_status: str | None = None,
        content_type: str | None = None,
        page: int | None = None,
        page_size: int | None = None,
        context: Context | None = None,
    ) -> dict[str, Any]:
        """
        List CMS content visible to the authenticated tenant.


        Args:
            content_status: Optional content-status filter.
            content_type: Optional content-type filter.
            page: Optional one-based page number.
            page_size: Optional page size.
            context: MCP request context.


        Returns:
            A bounded, paginated list of CMS content summaries.
        """
        principal = await get_authenticated_principal(context)


        require_scope(
            principal,
            scope=REQUIRED_CMS_READ_SCOPE,
        )


        normalized_page = (
            page
            if isinstance(page, int)
            and not isinstance(page, bool)
            and page > 0
            else 1
        )


        normalized_page_size = (
            page_size
            if isinstance(page_size, int)
            and not isinstance(page_size, bool)
            and 0 < page_size <= MAX_PAGE_SIZE
            else DEFAULT_PAGE_SIZE
        )


        request = CMSContentListRequest(
            content_status=content_status,
            content_type=content_type,
            page=normalized_page,
            page_size=normalized_page_size,
        )


        cms_service = get_cms_service()


        async def list_content() -> Any:
            return await cms_service.list_content(
                tenant_id=principal.tenant_id,
                user_id=principal.user_id,
                content_status=request.content_status,
                content_type=request.content_type,
                page=request.page,
                page_size=request.page_size,
            )


        result = await with_mcp_context(
            list_content,
            principal=principal,
            tool_name=CMS_LIST_TOOL_NAME,
        )


        logger.info(
            "mcp_cms_content_listed",
            extra={
                "tenant_id": principal.tenant_id,
                "user_id": principal.user_id,
                "page": request.page,
                "page_size": request.page_size,
            },
        )


        return _serialize_cms_response(result)


    @mcp.tool()
    @mcp_tool_error_boundary
    async def get_cms_content(
        content_id: str,
        context: Context | None = None,
    ) -> dict[str, Any]:
        """
        Get workflow-safe metadata and content for a CMS item.


        Args:
            content_id: CMS content identifier.
            context: MCP request context.


        Returns:
            A bounded CMS content response.


        Raises:
            AuthorizationError: If the caller cannot access the content.
        """
        principal = await get_authenticated_principal(context)


        require_scope(
            principal,
            scope=REQUIRED_CMS_READ_SCOPE,
        )


        normalized_content_id = _validate_content_id(content_id)


        request = CMSContentSummaryRequest(
            content_id=normalized_content_id,
        )


        cms_service = get_cms_service()


        async def load_content() -> Any:
            return await cms_service.get_content(
                content_id=request.content_id,
                tenant_id=principal.tenant_id,
                user_id=principal.user_id,
            )


        result = await with_mcp_context(
            load_content,
            principal=principal,
            tool_name=CMS_GET_TOOL_NAME,
        )


        logger.info(
            "mcp_cms_content_retrieved",
            extra={
                "tenant_id": principal.tenant_id,
                "user_id": principal.user_id,
            },
        )


        return _serialize_cms_response(result)


    @mcp.tool()
    @mcp_tool_error_boundary
    async def search_cms_content(
        query: str,
        content_type: str | None = None,
        limit: int | None = None,
        context: Context | None = None,
    ) -> dict[str, Any]:
        """
        Search published or authorized CMS content.


        Args:
            query: Natural-language search query.
            content_type: Optional content-type filter.
            limit: Optional maximum number of results.
            context: MCP request context.


        Returns:
            Bounded CMS search results and citations.
        """
        principal = await get_authenticated_principal(context)


        require_scope(
            principal,
            scope=REQUIRED_CMS_READ_SCOPE,
        )


        if not isinstance(query, str):
            raise ValidationError(
                "query must be a string."
            )


        normalized_query = query.strip()


        if not normalized_query:
            raise ValidationError(
                "query is required."
            )


        normalized_limit = (
            limit
            if isinstance(limit, int)
            and not isinstance(limit, bool)
            and 0 < limit <= MAX_SEARCH_LIMIT
            else DEFAULT_SEARCH_LIMIT
        )


        request = CMSContentSearchRequest(
            query=normalized_query,
            content_type=content_type,
            limit=normalized_limit,
        )


        cms_service = get_cms_service()


        async def search_content() -> Any:
            return await cms_service.search_content(
                query=request.query,
                tenant_id=principal.tenant_id,
                user_id=principal.user_id,
                content_type=request.content_type,
                limit=request.limit,
            )


        result = await with_mcp_context(
            search_content,
            principal=principal,
            tool_name=CMS_SEARCH_TOOL_NAME,
        )


        serialized_result = _serialize_cms_response(result)


        result_count = len(
            serialized_result.get("results", [])
            if isinstance(serialized_result.get("results"), list)
            else []
        )


        logger.info(
            "mcp_cms_content_searched",
            extra={
                "tenant_id": principal.tenant_id,
                "user_id": principal.user_id,
                "result_count": result_count,
            },
        )


        return serialized_result


    @mcp.tool()
    @mcp_tool_error_boundary
    async def create_cms_draft(
        title: str,
        content: str,
        content_type: str = "article",
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        context: Context | None = None,
    ) -> dict[str, Any]:
        """
        Create a CMS draft.


        Args:
            title: Content title.
            content: Draft body content.
            content_type: Content type.
            tags: Optional content tags.
            metadata: Optional non-sensitive metadata.
            context: MCP request context.


        Returns:
            A bounded CMS draft acknowledgement.
        """
        principal = await get_authenticated_principal(context)


        require_scope(
            principal,
            scope=REQUIRED_CMS_WRITE_SCOPE,
        )


        request = CMSContentCreateRequest(
            title=_validate_title(title),
            content=_validate_content(content),
            content_type=_validate_content_type(content_type),
            tags=_validate_tags(tags),
            metadata=_validate_metadata(metadata),
        )


        cms_service = get_cms_service()


        async def create_draft() -> Any:
            return await cms_service.create_draft(
                tenant_id=principal.tenant_id,
                user_id=principal.user_id,
                title=request.title,
                content=request.content,
                content_type=request.content_type,
                tags=request.tags,
                metadata=request.metadata,
            )


        result = await with_mcp_context(
            create_draft,
            principal=principal,
            tool_name=CMS_CREATE_TOOL_NAME,
        )


        serialized_result = _serialize_cms_response(result)


        logger.info(
            "mcp_cms_draft_created",
            extra={
                "tenant_id": principal.tenant_id,
                "user_id": principal.user_id,
                "content_type": request.content_type,
            },
        )


        return {
            "content_id": serialized_result.get("content_id"),
            "title": serialized_result.get("title"),
            "status": serialized_result.get("status"),
        }


    @mcp.tool()
    @mcp_tool_error_boundary
    async def update_cms_draft(
        content_id: str,
        title: str | None = None,
        content: str | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        context: Context | None = None,
    ) -> dict[str, Any]:
        """
        Update an editable CMS draft.


        Args:
            content_id: CMS content identifier.
            title: Optional updated title.
            content: Optional updated body content.
            tags: Optional updated tags.
            metadata: Optional updated non-sensitive metadata.
            context: MCP request context.


        Returns:
            A bounded CMS update acknowledgement.
        """
        principal = await get_authenticated_principal(context)


        require_scope(
            principal,
            scope=REQUIRED_CMS_WRITE_SCOPE,
        )


        normalized_content_id = _validate_content_id(content_id)


        normalized_title = (
            _validate_title(title)
            if title is not None
            else None
        )


        normalized_content = (
            _validate_content(content)
            if content is not None
            else None
        )


        request = CMSContentUpdateRequest(
            content_id=normalized_content_id,
            title=normalized_title,
            content=normalized_content,
            tags=_validate_tags(tags),
            metadata=_validate_metadata(metadata),
        )


        cms_service = get_cms_service()


        async def update_draft() -> Any:
            return await cms_service.update_draft(
                content_id=request.content_id,
                tenant_id=principal.tenant_id,
                user_id=principal.user_id,
                title=request.title,
                content=request.content,
                tags=request.tags,
                metadata=request.metadata,
            )


        result = await with_mcp_context(
            update_draft,
            principal=principal,
            tool_name=CMS_UPDATE_TOOL_NAME,
        )


        serialized_result = _serialize_cms_response(result)


        logger.info(
            "mcp_cms_draft_updated",
            extra={
                "tenant_id": principal.tenant_id,
                "user_id": principal.user_id,
            },
        )


        return {
            "content_id": serialized_result.get("content_id"),
            "title": serialized_result.get("title"),
            "status": serialized_result.get("status"),
        }


    @mcp.tool()
    @mcp_tool_error_boundary
    async def request_cms_publication(
        content_id: str,
        comment: str | None = None,
        context: Context | None = None,
    ) -> dict[str, Any]:
        """
        Request publication of CMS content.


        This tool requests publication; it does not publish content directly.
        Publication remains subject to CMS policy and workflow approval.


        Args:
            content_id: CMS content identifier.
            comment: Optional publication request comment.
            context: MCP request context.


        Returns:
            A publication-request acknowledgement.
        """
        principal = await get_authenticated_principal(context)


        require_scope(
            principal,
            scope=REQUIRED_CMS_PUBLISH_SCOPE,
        )


        normalized_content_id = _validate_content_id(content_id)
        normalized_comment = _validate_comment(comment)


        request = CMSPublishRequest(
            content_id=normalized_content_id,
            comment=normalized_comment,
        )


        cms_service = get_cms_service()


        async def request_publication() -> Any:
            return await cms_service.request_publication(
                content_id=request.content_id,
                tenant_id=principal.tenant_id,
                user_id=principal.user_id,
                comment=request.comment,
            )


        result = await with_mcp_context(
            request_publication,
            principal=principal,
            tool_name=CMS_PUBLISH_TOOL_NAME,
        )


        serialized_result = _serialize_cms_response(result)


        logger.info(
            "mcp_cms_publication_requested",
            extra={
                "tenant_id": principal.tenant_id,
                "user_id": principal.user_id,
            },
        )


        return {
            "content_id": serialized_result.get("content_id"),
            "status": serialized_result.get("status"),
        }


    register_tool_names(
        [
            CMS_LIST_TOOL_NAME,
            CMS_GET_TOOL_NAME,
            CMS_SEARCH_TOOL_NAME,
            CMS_CREATE_TOOL_NAME,
            CMS_UPDATE_TOOL_NAME,
            CMS_PUBLISH_TOOL_NAME,
        ],
        family=CMS_TOOL_FAMILY,
    )


    if not isinstance(
        getattr(mcp, "_tool_manager", None),
        SharedToolManagerCompatibilityShim,
    ):
        mcp._tool_manager = SharedToolManagerCompatibilityShim()


    logger.info(
        "cms_tools_registered",
        extra={
            "tool_family": CMS_TOOL_FAMILY,
            "tool_count": 6,
        },
    )


# Configure conservative CMS rate limits.
rate_limiter.configure_tool(
    tool_name=CMS_SEARCH_TOOL_NAME,
    requests_per_minute=30,
    burst=10,
)


rate_limiter.configure_tool(
    tool_name=CMS_CREATE_TOOL_NAME,
    requests_per_minute=10,
    burst=5,
)


rate_limiter.configure_tool(
    tool_name=CMS_UPDATE_TOOL_NAME,
    requests_per_minute=30,
    burst=10,
)


rate_limiter.configure_tool(
    tool_name=CMS_PUBLISH_TOOL_NAME,
    requests_per_minute=10,
    burst=5,
)