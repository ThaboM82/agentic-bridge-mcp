"""
MCP human-review tools.


These tools allow authorized reviewers to approve, reject, or request changes
for a workflow. They do not make approval decisions autonomously.


Security and architecture rules:
- Authenticate and authorize every review operation.
- Enforce tenant isolation through the authenticated principal.
- Treat execution identifiers and review comments as untrusted input.
- Validate and bound every argument before it reaches the workflow service.
- Require an explicit human-review scope for every operation.
- Never expose raw workflow state, generated files, prompts, completions,
  embeddings, credentials, database URLs, or customer PII.
- Never log review comments or workflow results that may contain sensitive
  material.
- Keep this module thin: review policy and workflow state transitions belong
  in the workflow application service.
"""


from __future__ import annotations


import logging
from typing import Any


from fastmcp import Context, FastMCP


from app.core.enums import ApprovalDecision
from app.core.exceptions import ValidationError
from mcp_server.auth import (
    get_authenticated_principal,
    require_scope,
)
from mcp_server.dependencies import get_workflow_service
from mcp_server.errors import mcp_tool_error_boundary
from mcp_server.middleware import with_mcp_context
from mcp_server.rate_limit import rate_limiter
from mcp_server.schemas import WorkflowReviewRequest
from mcp_server.tool_registry import (
    SharedToolManagerCompatibilityShim,
    register_tool_names,
)


logger = logging.getLogger(
    "agentic_bridge.mcp_server.tools.review",
)


REQUIRED_REVIEW_SCOPE = "workflows:review"


MAX_EXECUTION_ID_LENGTH = 128
MAX_REVIEW_COMMENT_LENGTH = 2_000
MAX_RESPONSE_DEPTH = 10
MAX_RESPONSE_STRING_CHARS = 20_000
MAX_RESPONSE_ITEMS = 1_000


REVIEW_TOOL_FAMILY = "review"


APPROVE_WORKFLOW_TOOL_NAME = "approve_workflow"
REJECT_WORKFLOW_TOOL_NAME = "reject_workflow"
REQUEST_CHANGES_TOOL_NAME = "request_workflow_changes"


EXPECTED_TOOL_NAMES = [
    APPROVE_WORKFLOW_TOOL_NAME,
    REJECT_WORKFLOW_TOOL_NAME,
    REQUEST_CHANGES_TOOL_NAME,
]


SENSITIVE_REVIEW_KEYS = frozenset(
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
        "file_url",
        "generated_code",
        "generated_code_files",
        "image_url",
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


def _is_sensitive_key(
    key: Any,
) -> bool:
    """
    Determine whether a review-response key must be removed.


    Args:
        key: Response key.


    Returns:
        True when the key is sensitive or unsafe to expose.
    """
    normalized_key = str(key).strip().lower()


    return normalized_key in SENSITIVE_REVIEW_KEYS


def _sanitize_value(
    value: Any,
    *,
    depth: int = 0,
) -> Any:
    """
    Recursively sanitize and bound a workflow-review response value.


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
            "Workflow review response nesting exceeds the allowed limit.",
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
                "Workflow review response contains too many items.",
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


def _serialize_review_response(
    response: Any,
) -> dict[str, Any]:
    """
    Convert a workflow-review response into a sanitized JSON-safe dictionary.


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
                "Workflow review service returned an invalid response.",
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
                "Workflow review service returned an invalid response.",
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
                "Workflow review service returned an invalid response.",
            )


        return sanitized_response


    raise ValidationError(
        "Workflow review service returned an unsupported response type.",
    )


def _validate_execution_id(
    execution_id: Any,
) -> str:
    """
    Validate and normalize a workflow execution identifier.


    Args:
        execution_id: Untrusted workflow execution identifier.


    Returns:
        A normalized execution identifier.


    Raises:
        ValidationError: If the execution identifier is invalid.
    """
    if not isinstance(execution_id, str):
        raise ValidationError(
            "execution_id must be a string."
        )


    normalized_execution_id = execution_id.strip()


    if not normalized_execution_id:
        raise ValidationError(
            "execution_id is required."
        )


    if len(normalized_execution_id) > MAX_EXECUTION_ID_LENGTH:
        raise ValidationError(
            f"execution_id must be at most "
            f"{MAX_EXECUTION_ID_LENGTH} characters."
        )


    return normalized_execution_id


def _validate_optional_comment(
    comment: str | None,
) -> str | None:
    """
    Validate and normalize an optional review comment.


    Args:
        comment: Optional untrusted review comment.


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


    if len(normalized_comment) > MAX_REVIEW_COMMENT_LENGTH:
        raise ValidationError(
            f"comment must be at most "
            f"{MAX_REVIEW_COMMENT_LENGTH} characters."
        )


    return normalized_comment


def _validate_required_comment(
    comment: Any,
) -> str:
    """
    Validate and normalize a required review comment.


    Args:
        comment: Untrusted review comment.


    Returns:
        A normalized comment.


    Raises:
        ValidationError: If the comment is invalid.
    """
    if not isinstance(comment, str):
        raise ValidationError(
            "comment must be a string."
        )


    normalized_comment = comment.strip()


    if not normalized_comment:
        raise ValidationError(
            "comment is required."
        )


    if len(normalized_comment) > MAX_REVIEW_COMMENT_LENGTH:
        raise ValidationError(
            f"comment must be at most "
            f"{MAX_REVIEW_COMMENT_LENGTH} characters."
        )


    return normalized_comment


def register_review_tools(
    mcp: FastMCP,
) -> None:
    """
    Register human-review MCP tools.


    Args:
        mcp: The MCP server instance.
    """
    workflow_service = get_workflow_service()


    @mcp.tool()
    @mcp_tool_error_boundary
    async def approve_workflow(
        execution_id: str,
        comment: str | None = None,
        context: Context | None = None,
    ) -> dict[str, Any]:
        """Approve a workflow for publication."""
        principal = await get_authenticated_principal(context)


        require_scope(
            principal,
            scope=REQUIRED_REVIEW_SCOPE,
        )


        normalized_execution_id = _validate_execution_id(execution_id)
        normalized_comment = _validate_optional_comment(comment)


        request = WorkflowReviewRequest(
            execution_id=normalized_execution_id,
            decision=ApprovalDecision.APPROVED,
            comment=normalized_comment,
        )


        async def approve() -> Any:
            return await workflow_service.resolve_review(
                request=request,
                tenant_id=principal.tenant_id,
                reviewer_id=principal.user_id,
            )


        result = await with_mcp_context(
            approve,
            principal=principal,
            tool_name=APPROVE_WORKFLOW_TOOL_NAME,
        )


        logger.info(
            "mcp_workflow_review_approved",
            extra={
                "tenant_id": principal.tenant_id,
                "reviewer_id": principal.user_id,
            },
        )


        return _serialize_review_response(result)


    @mcp.tool()
    @mcp_tool_error_boundary
    async def reject_workflow(
        execution_id: str,
        comment: str,
        context: Context | None = None,
    ) -> dict[str, Any]:
        """Reject a workflow execution."""
        principal = await get_authenticated_principal(context)


        require_scope(
            principal,
            scope=REQUIRED_REVIEW_SCOPE,
        )


        normalized_execution_id = _validate_execution_id(execution_id)
        normalized_comment = _validate_required_comment(comment)


        request = WorkflowReviewRequest(
            execution_id=normalized_execution_id,
            decision=ApprovalDecision.REJECTED,
            comment=normalized_comment,
        )


        async def reject() -> Any:
            return await workflow_service.resolve_review(
                request=request,
                tenant_id=principal.tenant_id,
                reviewer_id=principal.user_id,
            )


        result = await with_mcp_context(
            reject,
            principal=principal,
            tool_name=REJECT_WORKFLOW_TOOL_NAME,
        )


        logger.info(
            "mcp_workflow_review_rejected",
            extra={
                "tenant_id": principal.tenant_id,
                "reviewer_id": principal.user_id,
            },
        )


        return _serialize_review_response(result)


    @mcp.tool()
    @mcp_tool_error_boundary
    async def request_workflow_changes(
        execution_id: str,
        comment: str,
        context: Context | None = None,
    ) -> dict[str, Any]:
        """Request changes during human review."""
        principal = await get_authenticated_principal(context)


        require_scope(
            principal,
            scope=REQUIRED_REVIEW_SCOPE,
        )


        normalized_execution_id = _validate_execution_id(execution_id)
        normalized_comment = _validate_required_comment(comment)


        request = WorkflowReviewRequest(
            execution_id=normalized_execution_id,
            decision=ApprovalDecision.REQUEST_CHANGES,
            comment=normalized_comment,
        )


        async def request_changes() -> Any:
            return await workflow_service.resolve_review(
                request=request,
                tenant_id=principal.tenant_id,
                reviewer_id=principal.user_id,
            )


        result = await with_mcp_context(
            request_changes,
            principal=principal,
            tool_name=REQUEST_CHANGES_TOOL_NAME,
        )


        logger.info(
            "mcp_workflow_changes_requested",
            extra={
                "tenant_id": principal.tenant_id,
                "reviewer_id": principal.user_id,
            },
        )


        return _serialize_review_response(result)


    register_tool_names(
        EXPECTED_TOOL_NAMES,
        family=REVIEW_TOOL_FAMILY,
    )


    if not isinstance(
        getattr(mcp, "_tool_manager", None),
        SharedToolManagerCompatibilityShim,
    ):
        mcp._tool_manager = SharedToolManagerCompatibilityShim()


    logger.info(
        "review_tools_registered",
        extra={
            "tool_family": REVIEW_TOOL_FAMILY,
            "tool_count": len(EXPECTED_TOOL_NAMES),
        },
    )


# Configure conservative review-tool rate limits.
rate_limiter.configure_tool(
    tool_name=APPROVE_WORKFLOW_TOOL_NAME,
    requests_per_minute=30,
    burst=10,
)


rate_limiter.configure_tool(
    tool_name=REJECT_WORKFLOW_TOOL_NAME,
    requests_per_minute=30,
    burst=10,
)


rate_limiter.configure_tool(
    tool_name=REQUEST_CHANGES_TOOL_NAME,
    requests_per_minute=30,
    burst=10,
)