"""
Dependency factories for the AgenticBridge MCP server.

This module keeps MCP tools thin by centralizing construction of services,
workflow runners, and authenticated request contexts.

Services are constructed lazily and cached for the lifetime of the process.
This avoids unnecessary initialization during MCP tool registration while
keeping shared service instances stable across requests.
"""


from __future__ import annotations


from functools import lru_cache
from typing import Any


from app.graph.runner import WorkflowRunner, create_workflow_runner
from app.graph.workflow import app_workflow
from mcp_server.auth import MCPPrincipal
from mcp_server.context import (
    MCPRequestContext,
    create_request_context,
)
from app.services.workflow_service import WorkflowService



@lru_cache
def get_workflow_service() -> WorkflowService:
    """
    Return the shared workflow service instance.


    Returns:
        The configured workflow service.
    """
    return WorkflowService()



@lru_cache
def get_workflow_runner() -> WorkflowRunner:
    """
    Return the shared workflow runner instance.


    Returns:
        The configured workflow runner.
    """
    return create_workflow_runner(
        app_workflow,
    )



@lru_cache
def get_cms_service() -> Any:
    """
    Return the shared CMS service instance.


    The CMS service is imported lazily so MCP tool registration and test
    collection do not require a concrete CMS implementation to be loaded
    before its dependencies are available.


    Returns:
        The configured CMS service instance.


    Raises:
        ImportError: If the CMS service module or class is unavailable.
    """
    from app.services.cms_service import CMSService


    return CMSService()



def build_request_context(
    *,
    principal: MCPPrincipal,
    request_id: str | None = None,
    correlation_id: str | None = None,
) -> MCPRequestContext:
    """
    Build a request-scoped MCP context.


    Args:
        principal: Authenticated MCP principal.
        request_id: Optional request correlation ID.
        correlation_id: Optional business correlation ID.


    Returns:
        A request-scoped MCP context.
    """
    return create_request_context(
        principal=principal,
        request_id=request_id,
        correlation_id=correlation_id,
    )



def get_tool_dependencies() -> dict[str, Any]:
    """
    Return shared dependencies available to MCP tools.


    Returns:
        A dictionary of shared service instances.
    """
    return {
        "workflow_service": get_workflow_service(),
        "workflow_runner": get_workflow_runner(),
    }