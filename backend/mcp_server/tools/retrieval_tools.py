"""
MCP retrieval tools.


These tools expose bounded, tenant-scoped semantic retrieval. They return
workflow-safe matches and citations, never embeddings, raw document text,
storage URLs, signed URLs, credentials, or customer PII.


Security and architecture rules:
- Authenticate and authorize every retrieval request.
- Enforce tenant isolation through the authenticated principal.
- Treat query text, document IDs, and retrieval parameters as untrusted input.
- Validate and bound all arguments before calling application services.
- Rate-limit retrieval to protect embedding and vector-database capacity.
- Return only sanitized retrieval matches and citations.
- Never return or log embeddings, vectors, document contents, prompts,
  completions, storage paths, or credentials.
"""


from __future__ import annotations


import logging
from typing import Any


from fastmcp import Context, FastMCP


from app.core.enums import RetrievalPurpose
from app.core.exceptions import AuthorizationError, ValidationError
from mcp_server.auth import (
    get_authenticated_principal,
    require_scope,
)
from mcp_server.dependencies import get_workflow_service
from mcp_server.errors import mcp_tool_error_boundary
from mcp_server.middleware import with_mcp_context
from mcp_server.rate_limit import rate_limiter
from mcp_server.schemas import (
    RetrievalRequest,
    RetrievalResponse,
)
from mcp_server.tool_registry import (
    SharedToolManagerCompatibilityShim,
    register_tool_names,
)
from app.services import retrieval_service as retrieval_service_module


logger = logging.getLogger(
    "agentic_bridge.mcp_server.tools.retrieval",
)


REQUIRED_RETRIEVAL_SCOPE = "documents:read"


DEFAULT_RETRIEVAL_LIMIT = 20
MAX_RETRIEVAL_LIMIT = 100
MAX_QUERY_CHARS = 1_000
MAX_DOCUMENT_IDS = 50
MAX_DOCUMENT_ID_CHARS = 128
MAX_RESPONSE_DEPTH = 10
MAX_RESPONSE_STRING_CHARS = 20_000
MAX_RESPONSE_ITEMS = 1_000


RETRIEVAL_TOOL_FAMILY = "retrieval"


TOOL_NAME = "retrieve_workflow_context"
SEARCH_DESIGN_KNOWLEDGE_TOOL_NAME = "search_design_knowledge"
SEARCH_DOMAIN_KNOWLEDGE_TOOL_NAME = "search_domain_knowledge"


SENSITIVE_RESULT_KEYS = frozenset(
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
        "file_url",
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
        "text",
        "token",
        "vector",
    }
)


def _is_sensitive_key(
    key: Any,
) -> bool:
    """
    Determine whether a retrieval-response key must be removed.


    Args:
        key: Response key.


    Returns:
        True when the key is sensitive or unsafe to expose.
    """
    normalized_key = str(key).strip().lower()


    return normalized_key in SENSITIVE_RESULT_KEYS


def _sanitize_value(
    value: Any,
    *,
    depth: int = 0,
) -> Any:
    """
    Recursively sanitize and bound a retrieval-service response value.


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
            "Retrieval response nesting exceeds the allowed limit.",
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
                "Retrieval response contains too many items.",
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


def _serialize_retrieval_response(
    response: Any,
) -> dict[str, Any]:
    """
    Convert a retrieval-service response into a sanitized JSON-safe dictionary.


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
                "Retrieval service returned an invalid response.",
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
                "Retrieval service returned an invalid response.",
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
                "Retrieval service returned an invalid response.",
            )


        return sanitized_response


    raise ValidationError(
        "Retrieval service returned an unsupported response type.",
    )


def _count_results(
    result: dict[str, Any],
) -> int:
    """
    Count retrieval matches without exposing result contents.


    Args:
        result: Sanitized retrieval result.


    Returns:
        The number of retrieval matches, or zero when unavailable.
    """
    results = result.get("results")


    if isinstance(results, list):
        return len(results)


    matches = result.get("matches")


    if isinstance(matches, list):
        return len(matches)


    return 0


def _validate_query(
    query: str,
) -> str:
    """
    Validate and normalize an untrusted retrieval query.


    Args:
        query: Caller-supplied natural-language query.


    Returns:
        A bounded, stripped query string.


    Raises:
        ValidationError: If the query is missing, is not a string,
            or exceeds the configured maximum length.
    """
    if not isinstance(query, str):
        raise ValidationError(
            "Retrieval query must be a string."
        )


    normalized_query = query.strip()


    if not normalized_query:
        raise ValidationError(
            "Retrieval query must not be empty."
        )


    if len(normalized_query) > MAX_QUERY_CHARS:
        raise ValidationError(
            f"Retrieval query must not exceed "
            f"{MAX_QUERY_CHARS} characters."
        )


    return normalized_query


def _validate_document_ids(
    document_ids: list[str] | None,
) -> list[str]:
    """
    Validate and normalize optional document-ID filters.


    Args:
        document_ids: Caller-supplied document identifiers.


    Returns:
        A bounded list of non-empty, trimmed, deduplicated identifiers.


    Raises:
        ValidationError: If the identifiers are not strings, exceed
            configured limits, or contain invalid values.
    """
    if document_ids is None:
        return []


    if not isinstance(document_ids, list):
        raise ValidationError(
            "Document IDs must be provided as a list."
        )


    if len(document_ids) > MAX_DOCUMENT_IDS:
        raise ValidationError(
            f"Retrieval request may include at most "
            f"{MAX_DOCUMENT_IDS} document IDs."
        )


    normalized_ids: list[str] = []


    for document_id in document_ids:
        if not isinstance(document_id, str):
            raise ValidationError(
                "Each document ID must be a string."
            )


        normalized_id = document_id.strip()


        if not normalized_id:
            raise ValidationError(
                "Document IDs must not be empty."
            )


        if len(normalized_id) > MAX_DOCUMENT_ID_CHARS:
            raise ValidationError(
                f"Each document ID must not exceed "
                f"{MAX_DOCUMENT_ID_CHARS} characters."
            )


        if normalized_id not in normalized_ids:
            normalized_ids.append(normalized_id)


    return normalized_ids


def _validate_limit(
    limit: int | None,
) -> int:
    """
    Validate and normalize the requested result limit.


    Args:
        limit: Caller-supplied maximum result count.


    Returns:
        A positive result limit within the configured maximum.


    Raises:
        ValidationError: If the limit is not a positive integer or
            exceeds the configured maximum.
    """
    if limit is None:
        return DEFAULT_RETRIEVAL_LIMIT


    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValidationError(
            "Retrieval limit must be an integer."
        )


    if limit < 1:
        raise ValidationError(
            "Retrieval limit must be at least 1."
        )


    if limit > MAX_RETRIEVAL_LIMIT:
        raise ValidationError(
            f"Retrieval limit must not exceed "
            f"{MAX_RETRIEVAL_LIMIT}."
        )


    return limit


def _validate_retrieval_purpose(
    retrieval_purpose: str | None,
) -> RetrievalPurpose:
    """
    Validate an optional retrieval-purpose label.


    Args:
        retrieval_purpose: Caller-supplied retrieval purpose.


    Returns:
        A supported retrieval purpose.


    Raises:
        ValidationError: If the purpose is not recognized.
    """
    if retrieval_purpose is None:
        return RetrievalPurpose.DESIGN_CONTEXT


    if not isinstance(retrieval_purpose, str):
        raise ValidationError(
            "Retrieval purpose must be a string."
        )


    normalized_purpose = retrieval_purpose.strip().lower()


    if not normalized_purpose:
        return RetrievalPurpose.DESIGN_CONTEXT


    try:
        return RetrievalPurpose(normalized_purpose)
    except ValueError as exc:
        raise ValidationError(
            "Retrieval purpose is not recognized."
        ) from exc


def register_retrieval_tools(
    mcp: FastMCP,
) -> None:
    """
    Register retrieval MCP tools.


    Args:
        mcp: FastMCP server instance.
    """
    @mcp.tool()
    @mcp_tool_error_boundary
    async def retrieve_workflow_context(
        query: str,
        document_ids: list[str] | None = None,
        limit: int | None = None,
        retrieval_purpose: str | None = None,
        context: Context | None = None,
    ) -> dict[str, Any]:
        """
        Retrieve workflow-safe design or domain context.


        Args:
            query: Natural-language retrieval query.
            document_ids: Optional document IDs used to restrict retrieval.
            limit: Optional maximum number of matches.
            retrieval_purpose: Optional retrieval purpose label.
            context: MCP request context.


        Returns:
            Bounded retrieval matches, citations, and retrieval metadata.


        Raises:
            AuthenticationError: If the caller is not authenticated.
            AuthorizationError: If the caller lacks retrieval permission.
            ValidationError: If arguments are invalid.
            RateLimitError: If the retrieval rate limit is exceeded.
        """
        principal = await get_authenticated_principal(context)


        require_scope(
            principal,
            scope=REQUIRED_RETRIEVAL_SCOPE,
        )


        normalized_query = _validate_query(query)
        normalized_document_ids = _validate_document_ids(
            document_ids,
        )
        normalized_limit = _validate_limit(limit)
        normalized_purpose = _validate_retrieval_purpose(
            retrieval_purpose,
        )


        request = RetrievalRequest(
            query=normalized_query,
            document_ids=normalized_document_ids,
            limit=normalized_limit,
        )


        workflow_service = get_workflow_service()


        async def retrieve() -> Any:
            """
            Execute the tenant-scoped retrieval request.
            """
            return await workflow_service.retrieve_workflow_context(
                query=request.query,
                tenant_id=principal.tenant_id,
                user_id=principal.user_id,
                document_ids=request.document_ids,
                limit=request.limit,
                retrieval_purpose=normalized_purpose,
            )


        result = await with_mcp_context(
            retrieve,
            principal=principal,
            tool_name=TOOL_NAME,
        )


        serialized_result = _serialize_retrieval_response(result)


        logger.info(
            "mcp_retrieval_completed",
            extra={
                "tenant_id": principal.tenant_id,
                "user_id": principal.user_id,
                "match_count": _count_results(serialized_result),
                "retrieval_purpose": normalized_purpose.value,
                "document_filter_count": len(request.document_ids),
                "requested_limit": request.limit,
            },
        )


        return serialized_result


    @mcp.tool()
    @mcp_tool_error_boundary
    async def search_design_knowledge(
        query: str,
        document_ids: list[str] | None = None,
        limit: int | None = None,
        context: Context | None = None,
    ) -> dict[str, Any]:
        """
        Search tenant-scoped design knowledge.


        Args:
            query: Natural-language design-knowledge query.
            document_ids: Optional document IDs used to restrict retrieval.
            limit: Optional maximum number of matches.
            context: MCP request context.


        Returns:
            A sanitized dictionary of retrieval matches and metadata.


        Raises:
            AuthenticationError: If the caller is not authenticated.
            AuthorizationError: If the caller lacks retrieval permission.
            ValidationError: If arguments are invalid.
            RateLimitError: If the retrieval rate limit is exceeded.
        """
        principal = await get_authenticated_principal(context)


        require_scope(
            principal,
            scope=REQUIRED_RETRIEVAL_SCOPE,
        )


        normalized_query = _validate_query(query)
        normalized_document_ids = _validate_document_ids(
            document_ids,
        )
        normalized_limit = _validate_limit(limit)


        retrieval_service = retrieval_service_module.RetrievalService()


        async def search() -> Any:
            """
            Execute the tenant-scoped design-knowledge search.
            """
            return await retrieval_service.search_design_knowledge(
                query=normalized_query,
                tenant_id=principal.tenant_id,
                user_id=principal.user_id,
                document_ids=normalized_document_ids,
                limit=normalized_limit,
            )


        result = await with_mcp_context(
            search,
            principal=principal,
            tool_name=SEARCH_DESIGN_KNOWLEDGE_TOOL_NAME,
        )


        sanitized_result = _serialize_retrieval_response(result)


        logger.info(
            "mcp_design_knowledge_search_completed",
            extra={
                "tenant_id": principal.tenant_id,
                "user_id": principal.user_id,
                "match_count": _count_results(sanitized_result),
                "document_filter_count": len(normalized_document_ids),
                "requested_limit": normalized_limit,
            },
        )


        return sanitized_result


    @mcp.tool()
    @mcp_tool_error_boundary
    async def search_domain_knowledge(
        query: str,
        document_ids: list[str] | None = None,
        limit: int | None = None,
        context: Context | None = None,
    ) -> dict[str, Any]:
        """
        Search tenant-scoped domain knowledge.


        Args:
            query: Natural-language domain-knowledge query.
            document_ids: Optional document IDs used to restrict retrieval.
            limit: Optional maximum number of matches.
            context: MCP request context.


        Returns:
            A sanitized dictionary of retrieval matches and metadata.


        Raises:
            AuthenticationError: If the caller is not authenticated.
            AuthorizationError: If the caller lacks retrieval permission.
            ValidationError: If arguments are invalid.
            RateLimitError: If the retrieval rate limit is exceeded.
        """
        principal = await get_authenticated_principal(context)


        require_scope(
            principal,
            scope=REQUIRED_RETRIEVAL_SCOPE,
        )


        normalized_query = _validate_query(query)
        normalized_document_ids = _validate_document_ids(
            document_ids,
        )
        normalized_limit = _validate_limit(limit)


        retrieval_service = retrieval_service_module.RetrievalService()


        async def search() -> Any:
            """
            Execute the tenant-scoped domain-knowledge search.
            """
            return await retrieval_service.search_domain_knowledge(
                query=normalized_query,
                tenant_id=principal.tenant_id,
                user_id=principal.user_id,
                document_ids=normalized_document_ids,
                limit=normalized_limit,
            )


        result = await with_mcp_context(
            search,
            principal=principal,
            tool_name=SEARCH_DOMAIN_KNOWLEDGE_TOOL_NAME,
        )


        sanitized_result = _serialize_retrieval_response(result)


        logger.info(
            "mcp_domain_knowledge_search_completed",
            extra={
                "tenant_id": principal.tenant_id,
                "user_id": principal.user_id,
                "match_count": _count_results(sanitized_result),
                "document_filter_count": len(normalized_document_ids),
                "requested_limit": normalized_limit,
            },
        )


        return sanitized_result


    register_tool_names(
        [
            TOOL_NAME,
            SEARCH_DESIGN_KNOWLEDGE_TOOL_NAME,
            SEARCH_DOMAIN_KNOWLEDGE_TOOL_NAME,
        ],
        family=RETRIEVAL_TOOL_FAMILY,
    )


    if not isinstance(
        getattr(mcp, "_tool_manager", None),
        SharedToolManagerCompatibilityShim,
    ):
        mcp._tool_manager = SharedToolManagerCompatibilityShim()


    logger.info(
        "retrieval_tools_registered",
        extra={
            "tool_family": RETRIEVAL_TOOL_FAMILY,
            "tool_count": 3,
        },
    )


# Configure a conservative retrieval limit to protect vector-database and
# embedding capacity.
rate_limiter.configure_tool(
    tool_name=TOOL_NAME,
    requests_per_minute=30,
    burst=10,
)


rate_limiter.configure_tool(
    tool_name=SEARCH_DESIGN_KNOWLEDGE_TOOL_NAME,
    requests_per_minute=30,
    burst=10,
)


rate_limiter.configure_tool(
    tool_name=SEARCH_DOMAIN_KNOWLEDGE_TOOL_NAME,
    requests_per_minute=30,
    burst=10,
)