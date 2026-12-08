"""
MCP workflow tools.


These tools expose a narrow, authenticated interface for starting, inspecting,
listing, and cancelling AgenticBridge workflow executions.


Security rules:
- Every operation is authenticated and scope-authorized.
- Tenant and user identity are derived from the authenticated principal.
- Tool arguments are treated as untrusted input.
- Raw workflow state, generated files, prompts, model completions, embeddings,
  credentials, database URLs, and customer PII are never returned.
"""


from __future__ import annotations


import logging
from typing import Any, Final
from uuid import UUID, uuid4


from fastmcp import Context, FastMCP


from app.core.enums import JobStatus, WorkflowStep
from app.core.exceptions import AuthorizationError
from app.graph.runner import WorkflowRunResult
from mcp_server.auth import (
    MCPPrincipal,
    require_scope,
)
from mcp_server.dependencies import (
    get_workflow_runner,
    get_workflow_service,
)
from mcp_server.errors import mcp_tool_error_boundary
from mcp_server.middleware import with_mcp_context
from mcp_server.rate_limit import rate_limiter
from mcp_server.schemas import (
    WorkflowCancelRequest,
    WorkflowListRequest,
    WorkflowStartRequest,
    WorkflowStatusRequest,
)
from mcp_server.tool_registry import (
    SharedToolManagerCompatibilityShim,
    register_tool_names,
)


logger = logging.getLogger(
    "agentic_bridge.mcp_server.tools.workflow",
)


MAX_DOCUMENT_IDS: Final[int] = 50
MAX_DOCUMENT_ID_LENGTH: Final[int] = 128
MAX_BRIEF_TEXT_LENGTH: Final[int] = 100_000
MAX_WORKFLOW_NAME_LENGTH: Final[int] = 128
MAX_METADATA_KEYS: Final[int] = 50
MAX_CANCEL_REASON_LENGTH: Final[int] = 2_000
MAX_PAGE_SIZE: Final[int] = 100
DEFAULT_PAGE_SIZE: Final[int] = 20
DEFAULT_WORKFLOW_NAME: Final[str] = "design_to_code"
MAX_EXECUTION_ID_LENGTH: Final[int] = 128


WORKFLOW_TOOL_FAMILY = "workflow"


WORKFLOW_START_TOOL_NAME = "start_generation_workflow"
WORKFLOW_STATUS_TOOL_NAME = "get_workflow_status"
WORKFLOW_LIST_TOOL_NAME = "list_workflow_executions"
WORKFLOW_CANCEL_TOOL_NAME = "cancel_workflow"
WORKFLOW_CONTEXT_TOOL_NAME = "retrieve_workflow_context"


SENSITIVE_WORKFLOW_KEYS = frozenset(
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
        "file_content",
        "generated_code",
        "generated_code_files",
        "messages",
        "password",
        "private_key",
        "prompt",
        "raw_content",
        "raw_response",
        "raw_state",
        "refresh_token",
        "secret",
        "signed_url",
        "source_content",
        "state",
        "storage_path",
        "storage_url",
        "token",
        "vector",
    }
)


def _require_authenticated_principal(
    principal: MCPPrincipal | None,
) -> MCPPrincipal:
    """
    Validate and return the authenticated MCP principal.


    Args:
        principal: MCP principal supplied by the tool caller.


    Returns:
        A validated authenticated principal.


    Raises:
        AuthorizationError: If the principal or its identity is invalid.
    """
    if not isinstance(principal, MCPPrincipal):
        raise AuthorizationError(
            "MCP authentication is required."
        )


    tenant_id = getattr(
        principal,
        "tenant_id",
        None,
    )


    user_id = getattr(
        principal,
        "user_id",
        None,
    )


    if not str(tenant_id or "").strip():
        raise AuthorizationError(
            "MCP principal tenant is required."
        )


    if not str(user_id or "").strip():
        raise AuthorizationError(
            "MCP principal user is required."
        )


    return principal


def _normalize_document_ids(
    document_ids: list[str] | None,
) -> list[str]:
    """
    Normalize and bound optional document identifiers.


    Args:
        document_ids: Optional untrusted document identifiers.


    Returns:
        A bounded, de-duplicated list of document identifiers.


    Raises:
        TypeError: If document identifiers have an invalid type.
        ValueError: If identifiers are empty, too long, or too numerous.
    """
    if document_ids is None:
        return []


    if not isinstance(document_ids, list):
        raise ValueError(
            "document_ids must be a list."
        )


    if len(document_ids) > MAX_DOCUMENT_IDS:
        raise ValueError(
            f"document_ids may contain at most {MAX_DOCUMENT_IDS} items."
        )


    normalized_ids: list[str] = []
    seen_ids: set[str] = set()


    for document_id in document_ids:
        if not isinstance(document_id, str):
            raise ValueError(
                "document_ids must contain string identifiers."
            )


        normalized_id = document_id.strip()


        if not normalized_id:
            raise ValueError(
                "document_ids may not contain empty identifiers."
            )


        if len(normalized_id) > MAX_DOCUMENT_ID_LENGTH:
            raise ValueError(
                "A document identifier exceeds the allowed length."
            )


        if normalized_id not in seen_ids:
            seen_ids.add(normalized_id)
            normalized_ids.append(normalized_id)


    return normalized_ids


def _normalize_metadata(
    metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Normalize and bound optional workflow metadata.


    Args:
        metadata: Optional untrusted workflow metadata.


    Returns:
        A bounded metadata dictionary.


    Raises:
        TypeError: If metadata has an invalid type.
        ValueError: If metadata contains too many keys.
    """
    if metadata is None:
        return {}


    if not isinstance(metadata, dict):
        raise ValueError(
            "metadata must be an object."
        )


    if len(metadata) > MAX_METADATA_KEYS:
        raise ValueError(
            f"metadata may contain at most {MAX_METADATA_KEYS} keys."
        )


    return metadata


def _normalize_execution_id(
    execution_id: Any,
) -> str:
    """
    Normalize and validate a workflow execution identifier.


    Args:
        execution_id: Untrusted workflow execution identifier.


    Returns:
        A normalized execution identifier.


    Raises:
        TypeError: If the execution identifier is not a string.
        ValueError: If the execution identifier is empty or too long.
    """
    if not isinstance(execution_id, str):
        raise ValueError(
            "execution_id must be a string."
        )


    normalized_execution_id = execution_id.strip()


    if not normalized_execution_id:
        raise ValueError(
            "execution_id is required."
        )


    if len(normalized_execution_id) > MAX_EXECUTION_ID_LENGTH:
        raise ValueError(
            "execution_id exceeds the maximum allowed length."
        )


    return normalized_execution_id


def _is_sensitive_key(
    key: Any,
) -> bool:
    """
    Determine whether a workflow-response key must be removed.


    Args:
        key: Response key.


    Returns:
        True when the key is sensitive or unsafe to expose.
    """
    normalized_key = str(key).strip().lower()


    return normalized_key in SENSITIVE_WORKFLOW_KEYS


def _sanitize_value(
    value: Any,
    *,
    depth: int = 0,
) -> Any:
    """
    Recursively sanitize and bound a workflow-service response value.


    Args:
        value: Response value.
        depth: Current recursion depth.


    Returns:
        A bounded, JSON-safe value.


    Raises:
        ValueError: If the response nesting exceeds the allowed limit.
    """
    max_response_depth = 10
    max_response_string_chars = 20_000
    max_response_items = 1_000


    if depth > max_response_depth:
        raise ValueError(
            "Workflow response nesting exceeds the allowed limit."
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
            raise ValueError(
                "Workflow response contains too many items."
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


    if hasattr(value, "to_dict"):
        return _sanitize_value(
            value.to_dict(),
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


def _serialize_workflow_response(
    response: Any,
) -> dict[str, Any]:
    """
    Convert a workflow response into a sanitized JSON-safe dictionary.


    Args:
        response: A dictionary, Pydantic model, workflow result, or simple
            response object.


    Returns:
        A bounded, sanitized response dictionary.


    Raises:
        ValueError: If the response type is unsupported.
    """
    if isinstance(response, dict):
        sanitized_response = _sanitize_value(response)


        if not isinstance(sanitized_response, dict):
            raise ValueError(
                "Workflow service returned an invalid response."
            )


        return sanitized_response


    if hasattr(response, "to_dict"):
        sanitized_response = _sanitize_value(
            response.to_dict(),
        )


        if not isinstance(sanitized_response, dict):
            raise ValueError(
                "Workflow service returned an invalid response."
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
            raise ValueError(
                "Workflow service returned an invalid response."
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
            raise ValueError(
                "Workflow service returned an invalid response."
            )


        return sanitized_response


    raise ValueError(
        "Workflow service returned an unsupported response type."
    )


def register_workflow_tools(
    mcp: FastMCP,
) -> None:
    """
    Register workflow MCP tools.


    Args:
        mcp: The MCP server instance.
    """
    workflow_runner = get_workflow_runner()
    workflow_service = get_workflow_service()


    @mcp.tool()
    @mcp_tool_error_boundary
    async def start_generation_workflow(
        brief_text: str,
        document_ids: list[str] | None = None,
        workflow_name: str | None = None,
        approval_required: bool = True,
        metadata: dict[str, Any] | None = None,
        *,
        principal: MCPPrincipal,
        context: Context | None = None,
    ) -> dict[str, Any]:
        """Start an AgenticBridge generation workflow."""
        authenticated_principal = _require_authenticated_principal(
            principal,
        )


        require_scope(
            authenticated_principal,
            scope="workflows:write",
        )


        if not isinstance(brief_text, str):
            raise ValueError(
                "brief_text must be a string."
            )


        normalized_brief_text = brief_text.strip()


        if not normalized_brief_text:
            raise ValueError(
                "brief_text is required."
            )


        if len(normalized_brief_text) > MAX_BRIEF_TEXT_LENGTH:
            raise ValueError(
                "brief_text exceeds the maximum supported size."
            )


        if workflow_name is None:
            normalized_workflow_name = DEFAULT_WORKFLOW_NAME


        elif isinstance(workflow_name, str) and workflow_name.strip():
            normalized_workflow_name = workflow_name.strip()


        else:
            raise ValueError(
                "workflow_name must be a non-empty string when supplied."
            )


        if len(normalized_workflow_name) > MAX_WORKFLOW_NAME_LENGTH:
            raise ValueError(
                "workflow_name exceeds the maximum allowed length."
            )


        request = WorkflowStartRequest(
            brief_text=normalized_brief_text,
            document_ids=_normalize_document_ids(
                document_ids,
            ),
            workflow_name=normalized_workflow_name,
            approval_required=approval_required,
            metadata=_normalize_metadata(
                metadata,
            ),
        )


        execution_id = uuid4()
        brief_id = uuid4()


        result: WorkflowRunResult = await with_mcp_context(
            workflow_runner.run,
            principal=authenticated_principal,
            tool_name=WORKFLOW_START_TOOL_NAME,
            required_scope="workflows:write",
            execution_id=execution_id,
            brief_id=brief_id,
            raw_brief_text=request.brief_text,
            tenant_id=authenticated_principal.tenant_id,
            user_id=authenticated_principal.user_id,
            workflow_name=request.workflow_name,
            approval_required=request.approval_required,
            initial_state_overrides={
                "document_ids": request.document_ids,
                "mcp_metadata": request.metadata,
            },
        )


        return _serialize_workflow_response(result)


    @mcp.tool()
    @mcp_tool_error_boundary
    async def get_workflow_status(
        execution_id: str,
        *,
        principal: MCPPrincipal,
        context: Context | None = None,
    ) -> dict[str, Any]:
        """Get safe workflow execution status."""
        authenticated_principal = _require_authenticated_principal(
            principal,
        )


        require_scope(
            authenticated_principal,
            scope="workflows:read",
        )


        normalized_execution_id = _normalize_execution_id(
            execution_id,
        )


        request = WorkflowStatusRequest(
            execution_id=normalized_execution_id,
        )


        async def load_status() -> Any:
            return await workflow_service.get_workflow_status(
                execution_id=request.execution_id,
                tenant_id=authenticated_principal.tenant_id,
                user_id=authenticated_principal.user_id,
            )


        result = await with_mcp_context(
            load_status,
            principal=authenticated_principal,
            tool_name=WORKFLOW_STATUS_TOOL_NAME,
            required_scope="workflows:read",
        )


        return _serialize_workflow_response(result)


    @mcp.tool()
    @mcp_tool_error_boundary
    async def list_workflow_executions(
        status: str | None = None,
        current_step: str | None = None,
        page: int | None = None,
        page_size: int | None = None,
        *,
        principal: MCPPrincipal,
        context: Context | None = None,
    ) -> dict[str, Any]:
        """List tenant-visible workflow executions."""
        authenticated_principal = _require_authenticated_principal(
            principal,
        )


        require_scope(
            authenticated_principal,
            scope="workflows:read",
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


        request = WorkflowListRequest(
            status=status,
            current_step=current_step,
            page=normalized_page,
            page_size=normalized_page_size,
        )


        async def load_executions() -> Any:
            return await workflow_service.list_workflow_executions(
                tenant_id=authenticated_principal.tenant_id,
                user_id=authenticated_principal.user_id,
                status=(
                    JobStatus(request.status)
                    if request.status
                    else None
                ),
                current_step=(
                    WorkflowStep(request.current_step)
                    if request.current_step
                    else None
                ),
                page=request.page,
                page_size=request.page_size,
            )


        result = await with_mcp_context(
            load_executions,
            principal=authenticated_principal,
            tool_name=WORKFLOW_LIST_TOOL_NAME,
            required_scope="workflows:read",
        )


        return _serialize_workflow_response(result)


    @mcp.tool()
    @mcp_tool_error_boundary
    async def cancel_workflow(
        execution_id: str,
        reason: str | None = None,
        *,
        principal: MCPPrincipal,
        context: Context | None = None,
    ) -> dict[str, Any]:
        """Request cancellation of a workflow execution."""
        authenticated_principal = _require_authenticated_principal(
            principal,
        )


        require_scope(
            authenticated_principal,
            scope="workflows:cancel",
        )


        normalized_execution_id = _normalize_execution_id(
            execution_id,
        )


        if reason is None:
            normalized_reason = None


        elif isinstance(reason, str) and reason.strip():
            normalized_reason = reason.strip()


        else:
            normalized_reason = None


        if normalized_reason and len(normalized_reason) > MAX_CANCEL_REASON_LENGTH:
            raise ValueError(
                "reason exceeds the maximum allowed length."
            )


        request = WorkflowCancelRequest(
            execution_id=normalized_execution_id,
            reason=normalized_reason,
        )


        async def cancel() -> Any:
            return await workflow_service.cancel_workflow(
                request=request,
                tenant_id=authenticated_principal.tenant_id,
                user_id=authenticated_principal.user_id,
            )


        result = await with_mcp_context(
            cancel,
            principal=authenticated_principal,
            tool_name=WORKFLOW_CANCEL_TOOL_NAME,
            required_scope="workflows:cancel",
        )


        return _serialize_workflow_response(result)


    register_tool_names(
        [
            WORKFLOW_START_TOOL_NAME,
            WORKFLOW_STATUS_TOOL_NAME,
            WORKFLOW_LIST_TOOL_NAME,
            WORKFLOW_CANCEL_TOOL_NAME,
        ],
        family=WORKFLOW_TOOL_FAMILY,
    )


    if not isinstance(
        getattr(mcp, "_tool_manager", None),
        SharedToolManagerCompatibilityShim,
    ):
        mcp._tool_manager = SharedToolManagerCompatibilityShim()


    logger.info(
        "workflow_tools_registered",
        extra={
            "tool_family": WORKFLOW_TOOL_FAMILY,
            "tool_count": 4,
        },
    )


# Configure a conservative default limit for workflow-start operations.
rate_limiter.configure_tool(
    tool_name=WORKFLOW_START_TOOL_NAME,
    requests_per_minute=10,
    burst=5,
)