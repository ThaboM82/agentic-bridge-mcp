"""
WordPress MCP tools.


These tools expose a secure, tenant-scoped MCP interface for searching,
creating, updating, and requesting publication of WordPress content. They
never expose WordPress credentials, raw provider responses, database URLs,
storage URLs, customer PII, or unpublished content to unauthorized callers.


Security and architecture rules:
- Authenticate and authorize every tool invocation.
- Enforce tenant isolation on every WordPress operation.
- Treat all MCP tool arguments as untrusted input.
- Validate and bound every argument before it reaches the WordPress service.
- Never return raw WordPress API payloads, credentials, database URLs,
  storage URLs, customer PII, prompts, completions, embeddings, or generated
  file contents.
- Never log tool arguments or results that may contain sensitive material.
- Keep tools thin: WordPress API access, normalization, caching, publishing
  policy, and business rules belong in the WordPress application service.
- Human approval remains required before publication when configured.
"""


from __future__ import annotations


import logging
from typing import Any
from uuid import UUID


from fastmcp import Context, FastMCP


from app.core.exceptions import ValidationError
from app.core.utils import truncate_text
from mcp_server.auth import (
    get_authenticated_principal,
)
from mcp_server.errors import mcp_tool_error_boundary
from mcp_server.middleware import with_mcp_context
from mcp_server.tool_registry import (
    SharedToolManagerCompatibilityShim,
    register_tool_names,
)
from mcp_server.validation import (
    validate_optional_positive_int,
    validate_required_string,
)
from app.schemas.wordpress import (
    WordPressContentSearchRequest,
    WordPressContentSearchResponse,
    WordPressCreateDraftRequest,
    WordPressCreateDraftResponse,
    WordPressPostRequest,
    WordPressPostResponse,
    WordPressUpdateDraftRequest,
    WordPressUpdateDraftResponse,
)
from app.services import wordpress_service as wordpress_service_module


logger = logging.getLogger(
    "agentic_bridge.mcp_server.wordpress_tools",
)


EXPECTED_TOOL_NAMES = [
    "search_wordpress_content",
    "create_wordpress_draft",
    "update_wordpress_draft",
    "request_wordpress_publication",
]


MAX_WORDPRESS_QUERY_CHARS = 500
MAX_WORDPRESS_TITLE_CHARS = 300
MAX_WORDPRESS_SLUG_CHARS = 200
MAX_WORDPRESS_CONTENT_CHARS = 50_000
MAX_WORDPRESS_EXCERPT_CHARS = 1_000
MAX_WORDPRESS_TAG_CHARS = 100
MAX_WORDPRESS_TAGS = 25
MAX_WORDPRESS_CATEGORY_IDS = 25
MAX_WORDPRESS_LIMIT = 50
DEFAULT_WORDPRESS_LIMIT = 20
MAX_WORDPRESS_CONTENT_ID_CHARS = 128
MAX_RESPONSE_DEPTH = 10
MAX_RESPONSE_STRING_CHARS = 20_000
MAX_RESPONSE_ITEMS = 1_000


WORDPRESS_TOOL_FAMILY = "wordpress"


WORDPRESS_SEARCH_TOOL_NAME = "search_wordpress_content"
WORDPRESS_CREATE_TOOL_NAME = "create_wordpress_draft"
WORDPRESS_UPDATE_TOOL_NAME = "update_wordpress_draft"
WORDPRESS_PUBLISH_TOOL_NAME = "request_wordpress_publication"


SENSITIVE_WORDPRESS_KEYS = frozenset(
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
    Determine whether a WordPress response key must be removed.


    Args:
        key: Response key.


    Returns:
        True when the key is sensitive or unsafe to expose.
    """
    normalized_key = str(key).strip().lower()


    return normalized_key in SENSITIVE_WORDPRESS_KEYS


def _sanitize_value(
    value: Any,
    *,
    depth: int = 0,
) -> Any:
    """
    Recursively sanitize and bound a WordPress-service response value.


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
            "WordPress response nesting exceeds the allowed limit.",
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
                "WordPress response contains too many items.",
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


def _serialize_wordpress_response(
    response: Any,
) -> dict[str, Any]:
    """
    Convert a WordPress-service response into a sanitized JSON-safe dictionary.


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
                "WordPress service returned an invalid response.",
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
                "WordPress service returned an invalid response.",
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
                "WordPress service returned an invalid response.",
            )


        return sanitized_response


    raise ValidationError(
        "WordPress service returned an unsupported response type.",
    )


def _get_wordpress_service() -> Any:
    """
    Return a WordPress service instance.


    The service is resolved through its containing module so test patches of
    ``app.services.wordpress_service.WordPressService`` remain effective.


    Returns:
        A WordPress service instance.


    Raises:
        ImportError: If the WordPress service module is unavailable.
    """
    return wordpress_service_module.WordPressService()


def _validate_tags(
    tags: list[str] | None,
) -> list[str]:
    """
    Validate and bound WordPress tags.


    Args:
        tags: Optional list of tags.


    Returns:
        A bounded list of normalized tags.


    Raises:
        ValidationError: If tags are malformed.
    """
    if tags is None:
        return []


    if not isinstance(tags, list):
        raise ValidationError(
            "tags must be a list of strings.",
        )


    if len(tags) > MAX_WORDPRESS_TAGS:
        raise ValidationError(
            f"tags cannot contain more than {MAX_WORDPRESS_TAGS} items.",
        )


    normalized_tags: list[str] = []


    for tag in tags:
        if not isinstance(tag, str):
            raise ValidationError(
                "Each tag must be a string.",
            )


        normalized_tag = tag.strip()


        if not normalized_tag:
            continue


        normalized_tags.append(
            truncate_text(
                normalized_tag,
                MAX_WORDPRESS_TAG_CHARS,
            )
        )


    return normalized_tags


def _validate_category_ids(
    category_ids: list[str | UUID] | None,
) -> list[str]:
    """
    Validate and bound WordPress category identifiers.


    Args:
        category_ids: Optional list of category IDs.


    Returns:
        A bounded list of category ID strings.


    Raises:
        ValidationError: If category IDs are malformed.
    """
    if category_ids is None:
        return []


    if not isinstance(category_ids, list):
        raise ValidationError(
            "category_ids must be a list of IDs.",
        )


    if len(category_ids) > MAX_WORDPRESS_CATEGORY_IDS:
        raise ValidationError(
            "category_ids cannot contain more than "
            f"{MAX_WORDPRESS_CATEGORY_IDS} items.",
        )


    normalized_category_ids: list[str] = []


    for category_id in category_ids:
        if isinstance(category_id, UUID):
            normalized_category_ids.append(str(category_id))
            continue


        if not isinstance(category_id, str):
            raise ValidationError(
                "Each category ID must be a string or UUID.",
            )


        normalized_category_id = category_id.strip()


        if not normalized_category_id:
            continue


        normalized_category_ids.append(
            truncate_text(
                normalized_category_id,
                100,
            )
        )


    return normalized_category_ids


def register_wordpress_tools(
    mcp: FastMCP,
) -> None:
    """
    Register WordPress-related MCP tools.


    Args:
        mcp: MCP server instance.
    """
    @mcp.tool()
    @mcp_tool_error_boundary
    async def search_wordpress_content(
        context: Context,
        *,
        query: str,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """
        Search tenant-scoped WordPress content.


        Args:
            context: MCP request context.
            query: Search query.
            limit: Optional maximum number of results.


        Returns:
            Tenant-safe WordPress search results, including bounded titles,
            excerpts, status, and content identifiers.


        Raises:
            AuthenticationError: If the caller is not authenticated.
            AuthorizationError: If the caller lacks required access.
            ValidationError: If arguments are invalid.
            RateLimitError: If the caller exceeds the configured limit.
        """
        principal = await get_authenticated_principal(context)


        validated_query = validate_required_string(
            query,
            field_name="query",
            max_length=MAX_WORDPRESS_QUERY_CHARS,
        )


        validated_limit = validate_optional_positive_int(
            limit,
            field_name="limit",
            default_value=DEFAULT_WORDPRESS_LIMIT,
            max_value=MAX_WORDPRESS_LIMIT,
        )


        request = WordPressContentSearchRequest(
            query=validated_query,
            limit=validated_limit,
        )


        async def search_content(
            *,
            user_id: str,
            request: WordPressContentSearchRequest,
        ) -> dict[str, Any]:
            wordpress_service = _get_wordpress_service()


            response = await wordpress_service.search_content(
                tenant_id=principal.tenant_id,
                user_id=user_id,
                request=request,
            )


            return _serialize_wordpress_response(response)


        response = await with_mcp_context(
            search_content,
            principal=principal,
            tool_name=WORDPRESS_SEARCH_TOOL_NAME,
            required_scope="wordpress:read",
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            request=request,
        )


        return _serialize_wordpress_response(response)


    @mcp.tool()
    @mcp_tool_error_boundary
    async def create_wordpress_draft(
        context: Context,
        *,
        title: str,
        content: str,
        excerpt: str | None = None,
        slug: str | None = None,
        tags: list[str] | None = None,
        category_ids: list[str | UUID] | None = None,
    ) -> dict[str, Any]:
        """
        Create a WordPress draft.


        Args:
            context: MCP request context.
            title: Draft title.
            content: Draft body content.
            excerpt: Optional draft excerpt.
            slug: Optional URL slug.
            tags: Optional list of tags.
            category_ids: Optional list of category IDs.


        Returns:
            A tenant-safe draft response containing the WordPress content ID,
            title, status, slug, and bounded metadata.


        Raises:
            AuthenticationError: If the caller is not authenticated.
            AuthorizationError: If the caller lacks required access.
            ValidationError: If arguments are invalid.
            RateLimitError: If the caller exceeds the configured limit.
        """
        principal = await get_authenticated_principal(context)


        validated_title = validate_required_string(
            title,
            field_name="title",
            max_length=MAX_WORDPRESS_TITLE_CHARS,
        )


        validated_content = validate_required_string(
            content,
            field_name="content",
            max_length=MAX_WORDPRESS_CONTENT_CHARS,
        )


        validated_excerpt = None


        if excerpt is not None:
            validated_excerpt = validate_required_string(
                excerpt,
                field_name="excerpt",
                max_length=MAX_WORDPRESS_EXCERPT_CHARS,
            )


        validated_slug = None


        if slug is not None:
            validated_slug = validate_required_string(
                slug,
                field_name="slug",
                max_length=MAX_WORDPRESS_SLUG_CHARS,
            )


        validated_tags = _validate_tags(tags)
        validated_category_ids = _validate_category_ids(category_ids)


        request = WordPressCreateDraftRequest(
            title=validated_title,
            content=validated_content,
            excerpt=validated_excerpt,
            slug=validated_slug,
            tags=validated_tags,
            category_ids=validated_category_ids,
        )


        async def create_draft(
            *,
            user_id: str,
            request: WordPressCreateDraftRequest,
        ) -> dict[str, Any]:
            wordpress_service = _get_wordpress_service()


            response = await wordpress_service.create_draft(
                tenant_id=principal.tenant_id,
                user_id=user_id,
                request=request,
            )


            return _serialize_wordpress_response(response)


        response = await with_mcp_context(
            create_draft,
            principal=principal,
            tool_name=WORDPRESS_CREATE_TOOL_NAME,
            required_scope="wordpress:write",
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            request=request,
        )


        return _serialize_wordpress_response(response)


    @mcp.tool()
    @mcp_tool_error_boundary
    async def update_wordpress_draft(
        context: Context,
        *,
        wordpress_content_id: str,
        title: str | None = None,
        content: str | None = None,
        excerpt: str | None = None,
        slug: str | None = None,
        tags: list[str] | None = None,
        category_ids: list[str | UUID] | None = None,
    ) -> dict[str, Any]:
        """
        Update an existing WordPress draft.


        Args:
            context: MCP request context.
            wordpress_content_id: WordPress content identifier.
            title: Optional updated title.
            content: Optional updated body content.
            excerpt: Optional updated excerpt.
            slug: Optional updated URL slug.
            tags: Optional updated tags.
            category_ids: Optional updated category IDs.


        Returns:
            A tenant-safe draft update response containing the WordPress
            content ID, title, status, slug, and bounded metadata.


        Raises:
            AuthenticationError: If the caller is not authenticated.
            AuthorizationError: If the caller lacks required access.
            ValidationError: If arguments are invalid.
            NotFoundError: If the draft cannot be found.
            RateLimitError: If the caller exceeds the configured limit.
        """
        principal = await get_authenticated_principal(context)


        validated_content_id = validate_required_string(
            wordpress_content_id,
            field_name="wordpress_content_id",
            max_length=MAX_WORDPRESS_CONTENT_ID_CHARS,
        )


        validated_title = None


        if title is not None:
            validated_title = validate_required_string(
                title,
                field_name="title",
                max_length=MAX_WORDPRESS_TITLE_CHARS,
            )


        validated_content = None


        if content is not None:
            validated_content = validate_required_string(
                content,
                field_name="content",
                max_length=MAX_WORDPRESS_CONTENT_CHARS,
            )


        validated_excerpt = None


        if excerpt is not None:
            validated_excerpt = validate_required_string(
                excerpt,
                field_name="excerpt",
                max_length=MAX_WORDPRESS_EXCERPT_CHARS,
            )


        validated_slug = None


        if slug is not None:
            validated_slug = validate_required_string(
                slug,
                field_name="slug",
                max_length=MAX_WORDPRESS_SLUG_CHARS,
            )


        validated_tags = _validate_tags(tags)
        validated_category_ids = _validate_category_ids(category_ids)


        if (
            validated_title is None
            and validated_content is None
            and validated_excerpt is None
            and validated_slug is None
            and not validated_tags
            and not validated_category_ids
        ):
            raise ValidationError(
                "At least one field must be provided to update a draft.",
            )


        request = WordPressUpdateDraftRequest(
            wordpress_content_id=validated_content_id,
            title=validated_title,
            content=validated_content,
            excerpt=validated_excerpt,
            slug=validated_slug,
            tags=validated_tags,
            category_ids=validated_category_ids,
        )


        async def update_draft(
            *,
            user_id: str,
            request: WordPressUpdateDraftRequest,
        ) -> dict[str, Any]:
            wordpress_service = _get_wordpress_service()


            response = await wordpress_service.update_draft(
                tenant_id=principal.tenant_id,
                user_id=user_id,
                request=request,
            )


            return _serialize_wordpress_response(response)


        response = await with_mcp_context(
            update_draft,
            principal=principal,
            tool_name=WORDPRESS_UPDATE_TOOL_NAME,
            required_scope="wordpress:write",
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            request=request,
        )


        return _serialize_wordpress_response(response)


    @mcp.tool()
    @mcp_tool_error_boundary
    async def request_wordpress_publication(
        context: Context,
        *,
        wordpress_content_id: str,
    ) -> dict[str, Any]:
        """
        Request publication of a WordPress draft.


        Publication remains subject to the configured human-approval policy.
        This tool never publishes content directly.


        Args:
            context: MCP request context.
            wordpress_content_id: WordPress content identifier.


        Returns:
            A tenant-safe publication-request response containing the content
            ID, requested status, and approval state.


        Raises:
            AuthenticationError: If the caller is not authenticated.
            AuthorizationError: If the caller lacks required access.
            ValidationError: If arguments are invalid.
            NotFoundError: If the draft cannot be found.
            WorkflowStateError: If the draft cannot be submitted for review.
            RateLimitError: If the caller exceeds the configured limit.
        """
        principal = await get_authenticated_principal(context)


        validated_content_id = validate_required_string(
            wordpress_content_id,
            field_name="wordpress_content_id",
            max_length=MAX_WORDPRESS_CONTENT_ID_CHARS,
        )


        request = WordPressPostRequest(
            wordpress_content_id=validated_content_id,
        )


        async def request_publication(
            *,
            user_id: str,
            request: WordPressPostRequest,
        ) -> dict[str, Any]:
            wordpress_service = _get_wordpress_service()


            response = await wordpress_service.request_publication(
                tenant_id=principal.tenant_id,
                user_id=user_id,
                request=request,
            )


            return _serialize_wordpress_response(response)


        response = await with_mcp_context(
            request_publication,
            principal=principal,
            tool_name=WORDPRESS_PUBLISH_TOOL_NAME,
            required_scope="wordpress:publish",
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            request=request,
        )


        return _serialize_wordpress_response(response)


    register_tool_names(
        EXPECTED_TOOL_NAMES,
        family=WORDPRESS_TOOL_FAMILY,
    )


    if not isinstance(
        getattr(mcp, "_tool_manager", None),
        SharedToolManagerCompatibilityShim,
    ):
        mcp._tool_manager = SharedToolManagerCompatibilityShim()


    logger.info(
        "wordpress_tools_registered",
        extra={
            "tool_family": WORDPRESS_TOOL_FAMILY,
            "tool_count": len(EXPECTED_TOOL_NAMES),
        },
    )