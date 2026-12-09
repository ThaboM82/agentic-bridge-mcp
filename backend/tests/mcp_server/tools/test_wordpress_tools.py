"""
Tests for WordPress MCP tool registration and input validation.


These tests verify the public WordPress tool surface, bounded validation
helpers, tenant-safe identifier normalization, and privacy-preserving
registration telemetry. They do not make real WordPress API calls.
"""


from __future__ import annotations


import asyncio
import inspect
import logging
from uuid import UUID, uuid4


import pytest
from fastmcp import FastMCP


from app.core.exceptions import ValidationError
from mcp_server.auth import MCPPrincipal
from mcp_server.tools.wordpress_tools import (
    _validate_category_ids,
    _validate_tags,
    register_wordpress_tools,
)


EXPECTED_TOOL_NAMES = {
    "search_wordpress_content",
    "create_wordpress_draft",
    "update_wordpress_draft",
    "request_wordpress_publication",
}

OTHER_DOMAIN_TOOL_NAMES = [
    "get_document_summary",
    "retrieve_workflow_context",
    "approve_workflow",
    "cancel_workflow",
    "create_cms_draft",
    "get_cms_content",
    "get_figma_frame_summary",
    "get_google_drive_file_metadata",
    "list_google_calendar_events",
    "list_slack_channels",
    "search_slack_messages",
]

MAX_TAGS = 25
MAX_TAG_LENGTH = 100
MAX_CATEGORY_IDS = 25


async def _resolve(value):
    return await value


def _run(value):
    """Resolve an awaitable synchronously; pass other values through."""
    if inspect.isawaitable(value):
        return asyncio.run(_resolve(value))

    return value


def _registered_tool_names(mcp: FastMCP) -> set[str]:
    """
    List tool names through the public FastMCP API.

    FastMCP 3 exposes ``list_tools()``; older versions expose ``get_tools()``
    or an internal tool manager.
    """
    list_tools = getattr(mcp, "list_tools", None)

    if callable(list_tools):
        return {tool.name for tool in _run(list_tools())}

    get_tools = getattr(mcp, "get_tools", None)

    if callable(get_tools):
        tools = _run(get_tools())

        if isinstance(tools, dict):
            return set(tools)

        return {tool.name for tool in tools}

    tool_manager = getattr(mcp, "_tool_manager", None)

    if tool_manager is not None:
        return {tool.name for tool in _run(tool_manager.list_tools())}

    raise AssertionError("Cannot list tools on this FastMCP version.")


@pytest.fixture
def principal() -> MCPPrincipal:
    """Provide an authenticated WordPress content editor."""
    return MCPPrincipal(
        user_id=str(uuid4()),
        tenant_id=str(uuid4()),
        role="content_editor",
        scopes=frozenset(
            {
                "wordpress:read",
                "wordpress:write",
                "wordpress:publish",
            }
        ),
    )


@pytest.fixture
def wordpress_mcp() -> FastMCP:
    """Provide an isolated FastMCP server for WordPress tool registration."""
    return FastMCP("wordpress-tools-test")


# ---------------------------------------------------------------------------
# Tool registration
# ---------------------------------------------------------------------------


def test_fresh_server_has_no_registered_tools(
    wordpress_mcp: FastMCP,
) -> None:
    """A new FastMCP server starts without tools."""
    assert _registered_tool_names(wordpress_mcp) == set()


def test_register_wordpress_tools_registers_expected_tools(
    wordpress_mcp: FastMCP,
) -> None:
    """All supported WordPress tools are registered with MCP."""
    register_wordpress_tools(wordpress_mcp)

    assert _registered_tool_names(wordpress_mcp) == EXPECTED_TOOL_NAMES


def test_register_wordpress_tools_registers_exactly_four_tools(
    wordpress_mcp: FastMCP,
) -> None:
    """The public WordPress tool surface stays intentionally small."""
    register_wordpress_tools(wordpress_mcp)

    assert len(_registered_tool_names(wordpress_mcp)) == 4


def test_register_wordpress_tools_is_idempotent_per_server(
    wordpress_mcp: FastMCP,
) -> None:
    """Registering the same tool set does not create duplicate tool names."""
    register_wordpress_tools(wordpress_mcp)
    first_tool_names = _registered_tool_names(wordpress_mcp)

    register_wordpress_tools(wordpress_mcp)
    second_tool_names = _registered_tool_names(wordpress_mcp)

    assert first_tool_names == EXPECTED_TOOL_NAMES
    assert second_tool_names == EXPECTED_TOOL_NAMES


def test_register_wordpress_tools_does_not_share_state_between_servers() -> None:
    """Each server receives its own tool set."""
    first_server = FastMCP("wordpress-tools-first")
    second_server = FastMCP("wordpress-tools-second")

    register_wordpress_tools(first_server)

    assert _registered_tool_names(first_server) == EXPECTED_TOOL_NAMES
    assert _registered_tool_names(second_server) == set()

    register_wordpress_tools(second_server)

    assert _registered_tool_names(second_server) == EXPECTED_TOOL_NAMES


@pytest.mark.parametrize("other_tool_name", OTHER_DOMAIN_TOOL_NAMES)
def test_wordpress_registration_does_not_register_other_domain_tools(
    wordpress_mcp: FastMCP,
    other_tool_name: str,
) -> None:
    """WordPress registration does not accidentally register other domains."""
    register_wordpress_tools(wordpress_mcp)

    assert other_tool_name not in _registered_tool_names(wordpress_mcp)


def test_register_wordpress_tools_logs_only_safe_metadata(
    wordpress_mcp: FastMCP,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Registration telemetry contains only safe, aggregate metadata."""
    with caplog.at_level(logging.INFO):
        register_wordpress_tools(wordpress_mcp)

    registration_records = [
        record
        for record in caplog.records
        if record.getMessage() == "wordpress_tools_registered"
    ]

    assert len(registration_records) == 1

    record = registration_records[0]

    assert record.__dict__.get("tool_family") == "wordpress"
    assert record.__dict__.get("tool_count") == len(EXPECTED_TOOL_NAMES)


def test_register_wordpress_tools_does_not_log_credentials(
    wordpress_mcp: FastMCP,
    principal: MCPPrincipal,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Registration telemetry does not expose credentials or tenant data."""
    with caplog.at_level(logging.INFO):
        register_wordpress_tools(wordpress_mcp)

    log_text = caplog.text.lower()

    assert "api_key" not in log_text
    assert "password" not in log_text
    assert "bearer" not in log_text
    assert principal.tenant_id not in caplog.text
    assert principal.user_id not in caplog.text


# ---------------------------------------------------------------------------
# Tag validation
# ---------------------------------------------------------------------------


def test_validate_tags_returns_empty_list_for_none() -> None:
    """A missing tag collection is treated as an empty filter."""
    assert _validate_tags(None) == []


def test_validate_tags_returns_empty_list_for_empty_list() -> None:
    """An empty tag collection remains empty after validation."""
    assert _validate_tags([]) == []


def test_validate_tags_strips_and_bounds_values() -> None:
    """Tags are stripped, bounded, and returned in caller order."""
    tags = _validate_tags(["  seo  ", "content", "x" * 250])

    assert tags[0] == "seo"
    assert tags[1] == "content"
    assert len(tags[2]) == MAX_TAG_LENGTH


def test_validate_tags_accepts_exact_maximum_tag_length() -> None:
    """A tag at the maximum length is preserved unchanged."""
    tag = "t" * MAX_TAG_LENGTH

    assert _validate_tags([tag]) == [tag]


def test_validate_tags_bounds_tag_just_over_maximum_length() -> None:
    """An over-long tag is shortened to the maximum length."""
    result = _validate_tags(["t" * (MAX_TAG_LENGTH + 1)])[0]

    assert len(result) == MAX_TAG_LENGTH
    assert set(result.rstrip(".")) == {"t"}


def test_validate_tags_preserves_caller_order() -> None:
    """Tag ordering is preserved after normalization."""
    tags = _validate_tags(["  performance  ", "accessibility", "seo"])

    assert tags == ["performance", "accessibility", "seo"]


def test_validate_tags_preserves_duplicate_values() -> None:
    """Duplicate tags are preserved in caller order."""
    tags = _validate_tags(["seo", "  seo  ", "content", "content"])

    assert tags == ["seo", "seo", "content", "content"]


def test_validate_tags_preserves_internal_whitespace() -> None:
    """Whitespace inside a tag is not collapsed."""
    assert _validate_tags(["  web   design  "]) == ["web   design"]


def test_validate_tags_returns_new_list_without_mutating_input() -> None:
    """The caller's tag list is not modified."""
    original = ["  seo  ", "", "content"]
    snapshot = list(original)

    result = _validate_tags(original)

    assert original == snapshot
    assert result is not original


def test_validate_tags_rejects_non_list_input() -> None:
    """A non-list tag collection is rejected."""
    with pytest.raises(ValidationError):
        _validate_tags("seo")


@pytest.mark.parametrize("invalid_collection", [123, 1.5, {"a": "b"}, object()])
def test_validate_tags_rejects_other_non_collection_inputs(
    invalid_collection,
) -> None:
    """Scalars and mappings are rejected as tag collections."""
    with pytest.raises(ValidationError):
        _validate_tags(invalid_collection)


@pytest.mark.parametrize(
    "invalid_tag",
    [123, 1.5, True, None, ["seo"], {"tag": "seo"}, b"seo", object()],
)
def test_validate_tags_rejects_non_string_tags(invalid_tag) -> None:
    """Non-string tags are rejected before service access."""
    with pytest.raises(ValidationError):
        _validate_tags(["seo", invalid_tag])


def test_validate_tags_rejects_too_many_tags() -> None:
    """More than 25 tags are rejected."""
    with pytest.raises(ValidationError):
        _validate_tags([f"tag-{index}" for index in range(MAX_TAGS + 1)])


def test_validate_tags_accepts_maximum_tag_count() -> None:
    """Exactly 25 tags are accepted."""
    tags = _validate_tags([f"tag-{index}" for index in range(MAX_TAGS)])

    assert len(tags) == MAX_TAGS


def test_validate_tags_ignores_empty_values() -> None:
    """Empty and whitespace-only tags are removed."""
    assert _validate_tags(["", "   ", "\t", "\n"]) == []


def test_validate_tags_mixed_empty_and_valid_values() -> None:
    """Empty values are removed without affecting valid values."""
    tags = _validate_tags(["", "  seo  ", "   ", "content"])

    assert tags == ["seo", "content"]


# ---------------------------------------------------------------------------
# Category identifier validation
# ---------------------------------------------------------------------------


def test_validate_category_ids_returns_empty_list_for_none() -> None:
    """A missing category collection is treated as an empty filter."""
    assert _validate_category_ids(None) == []


def test_validate_category_ids_returns_empty_list_for_empty_list() -> None:
    """An empty category collection remains empty after validation."""
    assert _validate_category_ids([]) == []


def test_validate_category_ids_normalizes_uuid_values() -> None:
    """UUID category identifiers are converted to strings."""
    category_id = uuid4()

    assert _validate_category_ids([category_id]) == [str(category_id)]


def test_validate_category_ids_returns_strings_for_uuid_values() -> None:
    """Normalized identifiers are plain strings, not UUID objects."""
    result = _validate_category_ids([uuid4()])

    assert all(isinstance(value, str) for value in result)
    assert not any(isinstance(value, UUID) for value in result)


def test_validate_category_ids_strips_string_values() -> None:
    """String category identifiers are stripped before use."""
    category_id = str(uuid4())

    assert _validate_category_ids([f"  {category_id}  "]) == [category_id]


def test_validate_category_ids_accepts_mixed_uuid_and_string_values() -> None:
    """UUID objects and strings can be mixed in one request."""
    first_id = uuid4()
    second_id = str(uuid4())

    assert _validate_category_ids([first_id, f"  {second_id}  "]) == [
        str(first_id),
        second_id,
    ]


def test_validate_category_ids_preserves_caller_order() -> None:
    """Category identifier ordering is preserved after normalization."""
    first_category_id = str(uuid4())
    second_category_id = str(uuid4())

    category_ids = _validate_category_ids(
        [f"  {first_category_id}  ", second_category_id]
    )

    assert category_ids == [first_category_id, second_category_id]


def test_validate_category_ids_preserves_duplicate_values() -> None:
    """Duplicate category identifiers are preserved in caller order."""
    category_id = str(uuid4())

    category_ids = _validate_category_ids(
        [category_id, f"  {category_id}  ", category_id]
    )

    assert category_ids == [category_id, category_id, category_id]


def test_validate_category_ids_does_not_mutate_input() -> None:
    """The caller's category list is not modified."""
    category_id = str(uuid4())
    original = [f"  {category_id}  ", ""]
    snapshot = list(original)

    result = _validate_category_ids(original)

    assert original == snapshot
    assert result == [category_id]
    assert result is not original


def test_validate_category_ids_rejects_non_list_input() -> None:
    """A non-list category collection is rejected."""
    with pytest.raises(ValidationError):
        _validate_category_ids("category-id")


@pytest.mark.parametrize("invalid_collection", [123, 1.5, {"a": "b"}, object()])
def test_validate_category_ids_rejects_other_non_collection_inputs(
    invalid_collection,
) -> None:
    """Scalars and mappings are rejected as category collections."""
    with pytest.raises(ValidationError):
        _validate_category_ids(invalid_collection)


@pytest.mark.parametrize(
    "invalid_value",
    [123, 1.5, None, True, ["x"], {"id": "x"}, b"x", object()],
)
def test_validate_category_ids_rejects_invalid_value_types(
    invalid_value,
) -> None:
    """Category identifiers must be strings or UUIDs."""
    with pytest.raises(ValidationError):
        _validate_category_ids([str(uuid4()), invalid_value])


def test_validate_category_ids_rejects_too_many_values() -> None:
    """More than 25 category identifiers are rejected."""
    with pytest.raises(ValidationError):
        _validate_category_ids(
            [str(uuid4()) for _ in range(MAX_CATEGORY_IDS + 1)]
        )


def test_validate_category_ids_accepts_maximum_count() -> None:
    """Exactly 25 category identifiers are accepted."""
    category_ids = _validate_category_ids(
        [str(uuid4()) for _ in range(MAX_CATEGORY_IDS)]
    )

    assert len(category_ids) == MAX_CATEGORY_IDS


def test_validate_category_ids_ignores_empty_values() -> None:
    """Empty and whitespace-only category identifiers are removed."""
    assert _validate_category_ids(["", "   ", "\t"]) == []


def test_validate_category_ids_mixed_empty_and_valid_values() -> None:
    """Empty values are removed without affecting valid category IDs."""
    category_id = str(uuid4())

    category_ids = _validate_category_ids(
        ["", f"  {category_id}  ", "   "]
    )

    assert category_ids == [category_id]