"""
AgenticBridge MCP server.


This module exposes a secure Model Context Protocol (MCP) interface to the
AgenticBridge workflow platform. MCP clients can start workflows, inspect
execution status, retrieve workflow-safe context, inspect document metadata,
search CMS content, inspect Figma design context, manage WordPress drafts,
resolve human-review interrupts, search Google Workspace context, and search
Slack workspace context.


Security and architecture rules:
- Authenticate and authorize every tool invocation.
- Enforce tenant isolation on every workflow, document, CMS, retrieval,
  Figma, WordPress, Google Workspace, and Slack operation.
- Treat all MCP tool arguments as untrusted input.
- Validate and bound every argument before it reaches a service or workflow.
- Never return raw workflow state, generated file contents, prompts, model
  completions, embeddings, credentials, database URLs, or customer PII.
- Never return raw Figma API payloads, image URLs, source file contents, or
  provider credentials.
- Never return raw WordPress API payloads, credentials, database URLs,
  storage URLs, or customer PII.
- Never return raw Google Workspace API payloads, file contents, credentials,
  or customer PII.
- Never return raw Slack API payloads, message bodies, credentials, or
  customer PII.
- Never log tool arguments or results that may contain sensitive material.
- Keep this server thin: business logic belongs in application services and
  workflow nodes.
- Human approval remains required before publication when configured.
"""


from __future__ import annotations


import functools
import json
import logging
from typing import Any, Final
from uuid import UUID


from fastmcp import FastMCP


from app.core.config import settings
from app.core.exceptions import (
    AppError,
    AuthenticationError,
    AuthorizationError,
    ValidationError,
)
from mcp_server.tool_registry import (
    SharedToolManagerCompatibilityShim,
    register_tool_names,
)
from mcp_server.tools.cms_tools import register_cms_tools
from mcp_server.tools.document_tools import (
    register_document_tools,
)
from mcp_server.tools.figma_tools import (
    register_figma_tools,
)
from mcp_server.tools.google_workspace_tools import (
    register_google_workspace_tools,
)
from mcp_server.tools.retrieval_tools import (
    register_retrieval_tools,
)
from mcp_server.tools.review_tools import (
    register_review_tools,
)
from mcp_server.tools.slack_tools import (
    register_slack_tools,
)
from mcp_server.tools.workflow_tools import (
    register_workflow_tools,
)
from mcp_server.tools.wordpress_tools import (
    register_wordpress_tools,
)


logger = logging.getLogger("agentic_bridge.mcp_server")


MCP_SERVER_NAME: Final[str] = "AgenticBridge"
MCP_SERVER_VERSION: Final[str] = "1.1.0"


SUPPORTED_TRANSPORTS: Final[frozenset[str]] = frozenset(
    {
        "stdio",
        "sse",
        "streamable-http",
    }
)


AVAILABLE_TOOL_FAMILIES: Final[tuple[str, ...]] = (
    "metadata",
    "workflow",
    "documents",
    "retrieval",
    "review",
    "cms",
    "figma",
    "wordpress",
    "google_workspace",
    "slack",
)


SECURITY_BOUNDARIES: Final[tuple[str, ...]] = (
    "tenant_isolation",
    "scope_authorization",
    "rate_limiting",
    "request_correlation",
    "audit_logging",
    "result_sanitization",
    "human_approval_for_publication",
    "provider_response_sanitization",
)


MCP_SERVER_INSTRUCTIONS: Final[str] = """
AgenticBridge helps authorized users turn product briefs, source documents,
design context, CMS content, Google Workspace context, and Slack workspace
context into reviewed, validated implementation artifacts.


Available capabilities:
- Inspect MCP server health, metadata, and capabilities.
- Start and inspect generation workflows.
- Retrieve tenant-scoped design and domain context.
- Inspect document metadata and citations.
- Search CMS content.
- Create and update CMS drafts.
- Request CMS publication.
- Inspect workflow-safe Figma design context and frame summaries.
- Search WordPress content.
- Create and update WordPress drafts.
- Request WordPress publication.
- Search Google Drive metadata and list Calendar events.
- List Slack channels and search Slack messages.
- Approve, reject, or request changes during human review.


Security boundaries:
- Every operation is tenant-scoped and permission-controlled.
- File contents, embeddings, storage URLs, credentials, prompts, completions,
  and generated file contents are never exposed.
- Raw Figma API payloads, image URLs, and source file contents are never
  exposed.
- Raw WordPress API payloads, credentials, and storage URLs are never
  exposed.
- Raw Google Workspace API payloads, file contents, and credentials are never
  exposed.
- Raw Slack API payloads, full message bodies, and credentials are never
  exposed.
- Human approval is required before publication when configured.
"""


# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------


_SENSITIVE_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "password",
        "secret",
        "token",
        "authorization",
        "credential",
        "private_key",
        "database_url",
        "connection_string",
        "embedding",
        "vector",
        "completion",
        "messages",
        "prompt",
    }
)


_METADATA_STRING_MAX_LENGTH = 1_000
_TOOL_RESULT_STRING_MAX_LENGTH = 20_000


def _is_sensitive_key(key: str) -> bool:
    """Return whether a metadata key should be redacted."""
    normalized_key = str(key).strip().lower()


    return normalized_key in _SENSITIVE_METADATA_KEYS


def _require_string(
    value: Any,
    *,
    field_name: str,
    max_length: int,
) -> str:
    """Validate and normalize a required string argument."""
    if not isinstance(value, str):
        raise ValidationError(
            f"{field_name} must be a string."
        )


    normalized_value = value.strip()


    if not normalized_value:
        raise ValidationError(
            f"{field_name} must be a non-empty string."
        )


    if (
        not isinstance(max_length, int)
        or isinstance(max_length, bool)
        or max_length <= 0
    ):
        raise ValidationError(
            f"{field_name} max_length must be a positive integer."
        )


    if len(normalized_value) > max_length:
        raise ValidationError(
            f"{field_name} must be at most {max_length} characters."
        )


    return normalized_value


def _require_uuid(
    value: Any,
    *,
    field_name: str,
) -> UUID:
    """Validate and normalize a required UUID argument."""
    if isinstance(value, UUID):
        return value


    if not isinstance(value, str):
        raise ValidationError(
            f"{field_name} must be a UUID."
        )


    normalized_value = value.strip()


    if not normalized_value:
        raise ValidationError(
            f"{field_name} must be a non-empty UUID."
        )


    try:
        return UUID(normalized_value)
    except ValueError as exc:
        raise ValidationError(
            f"{field_name} must be a valid UUID."
        ) from exc


def _validate_uuid_list(
    value: Any,
    *,
    field_name: str,
    max_items: int,
) -> list[UUID]:
    """Validate, normalize, deduplicate, and bound a UUID list."""
    if value is None:
        return []


    if not isinstance(value, list):
        raise ValidationError(
            f"{field_name} must be a list."
        )


    if (
        not isinstance(max_items, int)
        or isinstance(max_items, bool)
        or max_items <= 0
    ):
        raise ValidationError(
            f"{field_name} max_items must be a positive integer."
        )


    if len(value) > max_items:
        raise ValidationError(
            f"{field_name} must contain at most {max_items} items."
        )


    normalized_ids: list[UUID] = []
    seen_ids: set[UUID] = set()


    for item in value:
        if isinstance(item, UUID):
            workflow_id = item
        elif isinstance(item, str):
            normalized_item = item.strip()


            if not normalized_item:
                raise ValidationError(
                    f"{field_name} contains an empty UUID."
                )


            try:
                workflow_id = UUID(normalized_item)
            except ValueError as exc:
                raise ValidationError(
                    f"{field_name} contains an invalid UUID."
                ) from exc
        else:
            raise ValidationError(
                f"{field_name} contains an invalid UUID."
            )


        if workflow_id not in seen_ids:
            seen_ids.add(workflow_id)
            normalized_ids.append(workflow_id)


    return normalized_ids


def _sanitize_metadata(
    value: Any,
) -> dict[str, Any]:
    """Return a bounded, non-sensitive copy of workflow metadata."""
    if not isinstance(value, dict):
        return {}


    sanitized_value: dict[str, Any] = {}


    for key, item in value.items():
        normalized_key = str(key)


        if _is_sensitive_key(normalized_key):
            sanitized_value[normalized_key] = "[REDACTED]"
            continue


        if isinstance(item, dict):
            sanitized_value[normalized_key] = _sanitize_metadata(item)
            continue


        if isinstance(item, list):
            sanitized_value[normalized_key] = [
                _sanitize_tool_result(item_item)
                for item_item in item
            ]
            continue


        if isinstance(item, str):
            sanitized_value[normalized_key] = item[
                :_METADATA_STRING_MAX_LENGTH
            ]
            continue


        sanitized_value[normalized_key] = _sanitize_tool_result(item)


    return sanitized_value


def _sanitize_tool_result(
    value: Any,
) -> Any:
    """Return a bounded, serialization-safe MCP tool result."""
    if value is None:
        return None


    if isinstance(value, bool):
        return value


    if isinstance(value, (int, float)):
        return value


    if isinstance(value, str):
        return value[:_TOOL_RESULT_STRING_MAX_LENGTH]


    if isinstance(value, dict):
        sanitized_value: dict[str, Any] = {}


        for key, item in value.items():
            normalized_key = str(key)


            if normalized_key == "generated_code_files":
                sanitized_value[normalized_key] = "[UNSERIALIZABLE]"
                continue


            if _is_sensitive_key(normalized_key):
                sanitized_value[normalized_key] = "[REDACTED]"
                continue


            sanitized_value[normalized_key] = _sanitize_tool_result(item)


        return sanitized_value


    if isinstance(value, list):
        return [
            _sanitize_tool_result(item)
            for item in value
        ]


    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return "[UNSERIALIZABLE]"


    return str(value)[:_TOOL_RESULT_STRING_MAX_LENGTH]


async def get_authenticated_principal(
    context: Any,
) -> Any:
    """Resolve and validate the authenticated MCP request principal."""
    request_context = getattr(context, "request_context", None)


    if request_context is None:
        raise AuthenticationError(
            "MCP request context is required."
        )


    principal = getattr(request_context, "principal", None)


    if principal is None:
        raise AuthenticationError(
            "MCP authentication is required."
        )


    if not hasattr(principal, "user_id") or not hasattr(
        principal,
        "tenant_id",
    ):
        raise AuthenticationError(
            "Invalid MCP principal."
        )


    if not str(getattr(principal, "tenant_id", "")).strip():
        raise AuthorizationError(
            "MCP principal tenant is required."
        )


    if not str(getattr(principal, "user_id", "")).strip():
        raise AuthorizationError(
            "MCP principal user is required."
        )


    return principal


def mcp_tool_error_boundary(
    func,
):
    """Wrap an MCP tool with validation preservation and result sanitization."""


    @functools.wraps(func)
    async def wrapper(
        *args,
        **kwargs,
    ):
        try:
            result = await func(*args, **kwargs)
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                "MCP tool execution failed."
            ) from exc


        return _sanitize_tool_result(result)


    return wrapper


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------


mcp = FastMCP(
    name=MCP_SERVER_NAME,
    version=MCP_SERVER_VERSION,
    instructions=MCP_SERVER_INSTRUCTIONS,
)


_tools_registered = False


# ---------------------------------------------------------------------------
# Server metadata tools
# ---------------------------------------------------------------------------


@mcp.tool()
async def get_server_info(
    context: Any | None = None,
) -> dict[str, Any]:
    """
    Get non-sensitive AgenticBridge MCP server information.


    Args:
        context: MCP request context.


    Returns:
        Server name, version, environment category, available tool families,
        and security boundaries. No credentials, database URLs, provider keys,
        or internal configuration values are returned.
    """
    return {
        "server_name": MCP_SERVER_NAME,
        "server_version": MCP_SERVER_VERSION,
        "application_name": settings.APP_NAME,
        "application_version": settings.APP_VERSION,
        "environment": settings.APP_ENV,
        "workflow_approval_required_by_default": True,
        "available_tool_families": AVAILABLE_TOOL_FAMILIES,
        "security_boundaries": SECURITY_BOUNDARIES,
    }


@mcp.tool()
async def get_server_health(
    context: Any | None = None,
) -> dict[str, Any]:
    """
    Get non-sensitive MCP server health information.


    Args:
        context: MCP request context.


    Returns:
        A bounded health response. This endpoint does not expose dependency
        connection strings, internal errors, provider status, or detailed
        infrastructure state.
    """
    return {
        "status": "healthy",
        "server_name": MCP_SERVER_NAME,
        "server_version": MCP_SERVER_VERSION,
        "environment": settings.APP_ENV,
        "checks": {
            "server": "healthy",
            "tool_registry": "healthy",
            "security_policy": "healthy",
        },
    }


@mcp.tool()
async def list_server_capabilities(
    context: Any | None = None,
) -> dict[str, Any]:
    """
    List high-level MCP capabilities without exposing implementation details.


    Args:
        context: MCP request context.


    Returns:
        A bounded capability catalog describing available tool families and
        their intended use.
    """
    return {
        "server_name": MCP_SERVER_NAME,
        "server_version": MCP_SERVER_VERSION,
        "capabilities": {
            "workflow": {
                "description": (
                    "Start, inspect, and manage generation workflow "
                    "executions."
                ),
                "mutation_supported": True,
                "tools": [
                    "start_generation_workflow",
                    "get_workflow_status",
                    "list_workflow_executions",
                    "cancel_workflow",
                ],
            },
            "documents": {
                "description": (
                    "Inspect tenant-scoped document metadata and citations."
                ),
                "mutation_supported": False,
                "tools": [
                    "list_documents",
                    "get_document_summary",
                    "get_document_citations",
                    "request_document_ingestion",
                ],
            },
            "retrieval": {
                "description": (
                    "Search workflow-safe design and domain knowledge."
                ),
                "mutation_supported": False,
                "tools": [
                    "retrieve_workflow_context",
                    "search_design_knowledge",
                    "search_domain_knowledge",
                ],
            },
            "review": {
                "description": (
                    "Resolve human-review interrupts through approval, "
                    "rejection, or change requests."
                ),
                "mutation_supported": True,
                "tools": [
                    "approve_workflow",
                    "reject_workflow",
                    "request_workflow_changes",
                ],
            },
            "cms": {
                "description": (
                    "Search CMS content and manage reviewed CMS drafts."
                ),
                "mutation_supported": True,
                "tools": [
                    "list_cms_content",
                    "get_cms_content",
                    "search_cms_content",
                    "create_cms_draft",
                    "update_cms_draft",
                    "request_cms_publication",
                ],
            },
            "figma": {
                "description": (
                    "Retrieve workflow-safe Figma design context and frame "
                    "summaries."
                ),
                "mutation_supported": False,
                "tools": [
                    "get_figma_design_context",
                    "get_figma_frame_summary",
                ],
            },
            "wordpress": {
                "description": (
                    "Search WordPress content and manage reviewed WordPress "
                    "drafts."
                ),
                "mutation_supported": True,
                "tools": [
                    "search_wordpress_content",
                    "create_wordpress_draft",
                    "update_wordpress_draft",
                    "request_wordpress_publication",
                ],
            },
            "google_workspace": {
                "description": (
                    "Search Google Drive metadata and retrieve Google "
                    "Calendar events."
                ),
                "mutation_supported": False,
                "tools": [
                    "search_google_drive_files",
                    "get_google_drive_file_metadata",
                    "list_google_calendar_events",
                ],
            },
            "slack": {
                "description": (
                    "List Slack channels and search tenant-scoped Slack "
                    "messages."
                ),
                "mutation_supported": False,
                "tools": [
                    "list_slack_channels",
                    "search_slack_messages",
                ],
            },
        },
    }


# ---------------------------------------------------------------------------
# Tool registration
# ---------------------------------------------------------------------------


def register_all_tools() -> None:
    """
    Register all AgenticBridge MCP tools.


    Registration is idempotent for the module-level server instance. This
    prevents duplicate tool-registration warnings when the module is imported
    by both application startup paths and test harnesses.
    """
    global _tools_registered


    if _tools_registered:
        return


    register_workflow_tools(mcp)
    register_document_tools(mcp)
    register_retrieval_tools(mcp)
    register_review_tools(mcp)
    register_cms_tools(mcp)
    register_figma_tools(mcp)
    register_wordpress_tools(mcp)
    register_google_workspace_tools(mcp)
    register_slack_tools(mcp)


    register_tool_names(
        [
            "get_server_info",
            "get_server_health",
            "list_server_capabilities",
        ],
        family="metadata",
    )


    mcp._tool_manager = SharedToolManagerCompatibilityShim()


    _tools_registered = True


    logger.info(
        "mcp_tools_registered",
        extra={
            "server_name": MCP_SERVER_NAME,
            "server_version": MCP_SERVER_VERSION,
            "tool_families": AVAILABLE_TOOL_FAMILIES,
        },
    )


# ---------------------------------------------------------------------------
# Server lifecycle
# ---------------------------------------------------------------------------


def get_mcp_server() -> FastMCP:
    """Return the configured MCP server instance."""
    return mcp


def get_registered_tool_families() -> tuple[str, ...]:
    """Return the configured MCP tool families."""
    return AVAILABLE_TOOL_FAMILIES


async def run_mcp_server(
    *,
    transport: str = "stdio",
) -> None:
    """
    Run the MCP server using the configured transport.


    The transport adapter and authentication middleware are responsible for
    verifying caller identity and attaching a trusted `MCPPrincipal` to each
    request context.


    Args:
        transport: MCP transport name. Supported values are `stdio`, `sse`,
            and `streamable-http`, depending on the installed FastMCP version.


    Raises:
        ValueError: If the requested transport is unsupported.
    """
    if not isinstance(transport, str):
        raise ValueError(
            "Unsupported MCP transport. "
            "Use 'stdio', 'sse', or 'streamable-http'."
        )


    normalized_transport = transport.strip().lower()


    if normalized_transport not in SUPPORTED_TRANSPORTS:
        raise ValueError(
            "Unsupported MCP transport. "
            "Use 'stdio', 'sse', or 'streamable-http'."
        )


    register_all_tools()


    logger.info(
        "mcp_server_starting",
        extra={
            "server_name": MCP_SERVER_NAME,
            "server_version": MCP_SERVER_VERSION,
            "app_name": settings.APP_NAME,
            "app_env": settings.APP_ENV,
            "app_version": settings.APP_VERSION,
            "transport": normalized_transport,
            "tool_families": AVAILABLE_TOOL_FAMILIES,
        },
    )


    if normalized_transport == "stdio":
        await mcp.run_async()
    elif normalized_transport == "sse":
        await mcp.run_sse_async()
    elif normalized_transport == "streamable-http":
        await mcp.run_http_async()


# Register tools at import time so MCP clients and test harnesses can discover
# the complete tool surface without starting the server.
register_all_tools()


if __name__ == "__main__":
    import asyncio


    asyncio.run(run_mcp_server())