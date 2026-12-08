"""
Tests for the Figma MCP tool boundary.


These tests verify that Figma tools are securely registered, authorize
callers, enforce tenant isolation, validate untrusted arguments, delegate to
the Figma application service, and return only workflow-safe serialized
responses.
"""


from __future__ import annotations


import inspect
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4


import pytest


from app.core.exceptions import ValidationError
from mcp_server.auth import MCPPrincipal
from mcp_server.tools.figma_tools import (
    get_figma_design_context,
    get_figma_frame_summary,
    register_figma_tools,
)



pytestmark = pytest.mark.asyncio



def _principal(
    *,
    scopes: frozenset[str] | None = None,
) -> MCPPrincipal:
    """Create an authenticated principal for Figma tool tests."""
    return MCPPrincipal(
        user_id=str(uuid4()),
        tenant_id=str(uuid4()),
        role="designer",
        scopes=scopes or frozenset({"figma:read"}),
    )



def _service_response() -> MagicMock:
    """Create a service response with a safe serialization contract."""
    response = MagicMock()
    response.model_dump.return_value = {
        "items": [],
    }


    return response



async def _registered_tool_names(mcp: object) -> set[str]:
    """Read registered tool names without assuming a private API shape."""
    tool_manager = getattr(mcp, "_tool_manager", None)


    if tool_manager is None:
        return set()


    listed_tools = tool_manager.list_tools()


    if inspect.isawaitable(listed_tools):
        listed_tools = await listed_tools


    return {
        tool.name
        for tool in listed_tools
    }



@pytest.fixture
def principal() -> MCPPrincipal:
    """Provide an authenticated Figma reader."""
    return _principal()



@pytest.fixture
def figma_service():
    """Patch the Figma service constructed by the tool module."""
    with patch(
        "mcp_server.tools.figma_tools.FigmaService"
    ) as service_class:
        service = AsyncMock()
        service_class.return_value = service


        yield service



@pytest.fixture
def authenticated_principal(
    principal: MCPPrincipal,
):
    """Patch MCP authentication to return the test principal."""
    with patch(
        "mcp_server.tools.figma_tools.get_authenticated_principal",
        new=AsyncMock(return_value=principal),
    ) as authentication:
        yield authentication



@pytest.fixture
def mcp_context_passthrough(principal: MCPPrincipal):
    """Pass tool requests directly to the configured loader."""


    async def passthrough(
        loader,
        *,
        principal: MCPPrincipal,
        tool_name: str,
        required_scope: str,
        tenant_id: str,
        user_id: str,
        request,
    ):
        assert required_scope == "figma:read"
        assert tenant_id == principal.tenant_id
        assert user_id == principal.user_id


        return await loader(
            tenant_id=tenant_id,
            user_id=user_id,
            request=request,
        )


    context_handler = AsyncMock(side_effect=passthrough)


    with patch(
        "mcp_server.tools.figma_tools.with_mcp_context",
        new=context_handler,
    ):
        yield context_handler



async def test_register_figma_tools_registers_expected_tools() -> None:
    """Both Figma tools are registered with the MCP server."""
    from mcp_server.server import mcp


    register_figma_tools(mcp)


    tool_names = await _registered_tool_names(mcp)


    assert "get_figma_design_context" in tool_names
    assert "get_figma_frame_summary" in tool_names



async def test_register_figma_tools_is_idempotent() -> None:
    """Registering Figma tools twice does not remove registered tools."""
    from mcp_server.server import mcp


    register_figma_tools(mcp)
    register_figma_tools(mcp)


    tool_names = await _registered_tool_names(mcp)


    assert "get_figma_design_context" in tool_names
    assert "get_figma_frame_summary" in tool_names



async def test_get_design_context_returns_safe_serialized_response(
    authenticated_principal,
    mcp_context_passthrough,
    figma_service,
) -> None:
    """Design-context retrieval delegates to the Figma service safely."""
    expected_response = {
        "items": [],
    }


    figma_service.get_design_context.return_value = _service_response()
    figma_service.get_design_context.return_value.model_dump.return_value = (
        expected_response
    )


    result = await get_figma_design_context(
        context=MagicMock(),
        figma_file_key="valid-file-key",
        query="  dashboard layout  ",
        limit=10,
    )


    assert result == expected_response


    figma_service.get_design_context.assert_awaited_once()


    call_kwargs = figma_service.get_design_context.await_args.kwargs


    assert call_kwargs["tenant_id"] == (
        authenticated_principal.return_value.tenant_id
    )
    assert call_kwargs["user_id"] == (
        authenticated_principal.return_value.user_id
    )
    assert call_kwargs["request"].figma_file_key == "valid-file-key"
    assert call_kwargs["request"].query == "dashboard layout"
    assert call_kwargs["request"].limit == 10



async def test_get_design_context_uses_default_limit(
    authenticated_principal,
    mcp_context_passthrough,
    figma_service,
) -> None:
    """Omitted limits use the configured default limit."""
    figma_service.get_design_context.return_value = _service_response()


    await get_figma_design_context(
        context=MagicMock(),
        figma_file_key="valid-file-key",
    )


    call_kwargs = figma_service.get_design_context.await_args.kwargs


    assert call_kwargs["request"].limit == 20



@pytest.mark.parametrize(
    "valid_limit",
    [1, 20, 50],
)
async def test_get_design_context_accepts_valid_limits(
    authenticated_principal,
    mcp_context_passthrough,
    figma_service,
    valid_limit: int,
) -> None:
    """Valid boundary and normal limits are accepted."""
    figma_service.get_design_context.return_value = _service_response()


    await get_figma_design_context(
        context=MagicMock(),
        figma_file_key="valid-file-key",
        limit=valid_limit,
    )


    call_kwargs = figma_service.get_design_context.await_args.kwargs


    assert call_kwargs["request"].limit == valid_limit



async def test_get_frame_summary_returns_safe_serialized_response(
    authenticated_principal,
    mcp_context_passthrough,
    figma_service,
) -> None:
    """Frame-summary retrieval delegates to the Figma service safely."""
    expected_response = {
        "frame": {
            "name": "Dashboard",
        },
    }


    figma_service.get_frame_summary.return_value = _service_response()
    figma_service.get_frame_summary.return_value.model_dump.return_value = (
        expected_response
    )


    result = await get_figma_frame_summary(
        context=MagicMock(),
        figma_file_key="valid-file-key",
        figma_node_id="node-123",
    )


    assert result == expected_response


    figma_service.get_frame_summary.assert_awaited_once()


    call_kwargs = figma_service.get_frame_summary.await_args.kwargs


    assert call_kwargs["tenant_id"] == (
        authenticated_principal.return_value.tenant_id
    )
    assert call_kwargs["user_id"] == (
        authenticated_principal.return_value.user_id
    )
    assert call_kwargs["request"].figma_file_key == "valid-file-key"
    assert call_kwargs["request"].figma_node_id == "node-123"



async def test_design_context_requires_figma_read_scope(
    authenticated_principal,
    mcp_context_passthrough,
    figma_service,
) -> None:
    """Design-context retrieval requires the Figma read scope."""
    figma_service.get_design_context.return_value = _service_response()


    await get_figma_design_context(
        context=MagicMock(),
        figma_file_key="valid-file-key",
    )


    assert mcp_context_passthrough.await_count == 1
    assert mcp_context_passthrough.call_count == 1


    call_kwargs = mcp_context_passthrough.call_args.kwargs


    assert call_kwargs["required_scope"] == "figma:read"



async def test_frame_summary_requires_figma_read_scope(
    authenticated_principal,
    mcp_context_passthrough,
    figma_service,
) -> None:
    """Frame-summary retrieval requires the Figma read scope."""
    figma_service.get_frame_summary.return_value = _service_response()


    await get_figma_frame_summary(
        context=MagicMock(),
        figma_file_key="valid-file-key",
        figma_node_id="node-123",
    )


    assert mcp_context_passthrough.await_count == 1
    assert mcp_context_passthrough.call_count == 1


    call_kwargs = mcp_context_passthrough.call_args.kwargs


    assert call_kwargs["required_scope"] == "figma:read"



async def test_design_context_enforces_tenant_isolation(
    authenticated_principal,
    mcp_context_passthrough,
    figma_service,
) -> None:
    """Design-context requests use the authenticated caller's tenant."""
    figma_service.get_design_context.return_value = _service_response()


    await get_figma_design_context(
        context=MagicMock(),
        figma_file_key="valid-file-key",
    )


    call_kwargs = figma_service.get_design_context.await_args.kwargs


    assert call_kwargs["tenant_id"] == (
        authenticated_principal.return_value.tenant_id
    )
    assert call_kwargs["user_id"] == (
        authenticated_principal.return_value.user_id
    )



async def test_frame_summary_enforces_tenant_isolation(
    authenticated_principal,
    mcp_context_passthrough,
    figma_service,
) -> None:
    """Frame-summary requests use the authenticated caller's tenant."""
    figma_service.get_frame_summary.return_value = _service_response()


    await get_figma_frame_summary(
        context=MagicMock(),
        figma_file_key="valid-file-key",
        figma_node_id="node-123",
    )


    call_kwargs = figma_service.get_frame_summary.await_args.kwargs


    assert call_kwargs["tenant_id"] == (
        authenticated_principal.return_value.tenant_id
    )
    assert call_kwargs["user_id"] == (
        authenticated_principal.return_value.user_id
    )



@pytest.mark.parametrize(
    "invalid_limit",
    [0, -1, 51, 1_000],
)
async def test_design_context_rejects_invalid_limit(
    authenticated_principal,
    mcp_context_passthrough,
    figma_service,
    invalid_limit: int,
) -> None:
    """Out-of-range limits are rejected before Figma service access."""
    with pytest.raises(ValidationError):
        await get_figma_design_context(
            context=MagicMock(),
            figma_file_key="valid-file-key",
            limit=invalid_limit,
        )


    figma_service.get_design_context.assert_not_called()



@pytest.mark.parametrize(
    "invalid_limit",
    ["10", 10.5, True, False],
)
async def test_design_context_rejects_non_integer_limits(
    authenticated_principal,
    mcp_context_passthrough,
    figma_service,
    invalid_limit: object,
) -> None:
    """Non-integer limits are rejected before Figma service access."""
    with pytest.raises(ValidationError):
        await get_figma_design_context(
            context=MagicMock(),
            figma_file_key="valid-file-key",
            limit=invalid_limit,
        )


    figma_service.get_design_context.assert_not_called()



@pytest.mark.parametrize(
    "invalid_file_key",
    ["", "   "],
)
async def test_design_context_rejects_invalid_file_key(
    authenticated_principal,
    mcp_context_passthrough,
    figma_service,
    invalid_file_key: str,
) -> None:
    """Empty or whitespace-only file keys are rejected."""
    with pytest.raises(ValidationError):
        await get_figma_design_context(
            context=MagicMock(),
            figma_file_key=invalid_file_key,
        )


    figma_service.get_design_context.assert_not_called()



@pytest.mark.parametrize(
    "invalid_node_id",
    ["", "   "],
)
async def test_frame_summary_rejects_invalid_node_id(
    authenticated_principal,
    mcp_context_passthrough,
    figma_service,
    invalid_node_id: str,
) -> None:
    """Empty or whitespace-only node IDs are rejected."""
    with pytest.raises(ValidationError):
        await get_figma_frame_summary(
            context=MagicMock(),
            figma_file_key="valid-file-key",
            figma_node_id=invalid_node_id,
        )


    figma_service.get_frame_summary.assert_not_called()



@pytest.mark.parametrize(
    "invalid_file_key",
    ["", "   "],
)
async def test_frame_summary_rejects_invalid_file_key(
    authenticated_principal,
    mcp_context_passthrough,
    figma_service,
    invalid_file_key: str,
) -> None:
    """Empty or whitespace-only Figma file keys are rejected."""
    with pytest.raises(ValidationError):
        await get_figma_frame_summary(
            context=MagicMock(),
            figma_file_key=invalid_file_key,
            figma_node_id="node-123",
        )


    figma_service.get_frame_summary.assert_not_called()



async def test_design_context_does_not_log_query(
    authenticated_principal,
    mcp_context_passthrough,
    figma_service,
    caplog,
) -> None:
    """The design query is never written to operational logs."""
    figma_service.get_design_context.return_value = _service_response()


    with caplog.at_level("INFO"):
        await get_figma_design_context(
            context=MagicMock(),
            figma_file_key="valid-file-key",
            query="confidential customer requirement",
        )


    assert "confidential customer requirement" not in caplog.text



async def test_frame_summary_does_not_log_node_payload(
    authenticated_principal,
    mcp_context_passthrough,
    figma_service,
    caplog,
) -> None:
    """Frame-summary logs do not expose node-level design payloads."""
    figma_service.get_frame_summary.return_value = _service_response()


    with caplog.at_level("INFO"):
        await get_figma_frame_summary(
            context=MagicMock(),
            figma_file_key="valid-file-key",
            figma_node_id="node-123",
        )


    assert "node-123" not in caplog.text