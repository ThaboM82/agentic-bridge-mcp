"""
Tests for WordPress MCP tool registration and input validation.

These tests verify the public WordPress tool surface, bounded validation
helpers, tenant-safe identifier normalization, and privacy-preserving
registration telemetry. They do not make real WordPress API calls.
"""

from __future__ import annotations

import inspect
import logging
from unittest.mock import patch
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

MAX_TAGS = 25
MAX_TAG_LENGTH = 100
MAX_CATEGORY_IDS = 25


def _registered_tool_names(mcp: FastMCP) -> set[str]:
    """Read registered tool names without assuming a private API shape."""
    tool_manager = getattr(mcp, "_tool_manager", None)

    if tool_manager is None:
        return set()

    listed_tools = tool_manager.list_tools()

    if inspect.isawaitable(listed_tools):
        raise AssertionError(
            "WordPress tool registration tests require a synchronous "
            "tool-listing interface."
        )

    return {
        tool.name
        for tool in listed_tools
    }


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


def test_register_wordpress_tools_registers_expected_tools(
    wordpress_mcp: FastMCP,
) -> None:
    """All supported WordPress tools are registered with MCP."""
    register_wordpress_tools(wordpress_mcp)

    tool_names = _registered_tool_names(wordpress_mcp)

    assert tool_names == EXPECTED_TOOL_NAMES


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


def test_register_wordpress_tools_logs_only_safe_metadata(
    wordpress_mcp: FastMCP,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Registration telemetry contains safe tool metadata."""
    with caplog.at_level(logging.INFO):
        register_wordpress_tools(wordpress_mcp)

    registration_records = [
        record
        for record in caplog.records
        if record.getMessage() == "wordpress_tools_registered"
    ]

    assert len(registration_records) == 1

    logged_tools = registration_records[0].__dict__.get("tools")

    assert logged_tools == sorted(EXPECTED_TOOL_NAMES)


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


def test_wordpress_tools_do_not_register_document_tools(
    wordpress_mcp: FastMCP,
) -> None:
    """WordPress registration does not accidentally register other domains."""
    register_wordpress_tools(wordpress_mcp)

    tool_names = _registered_tool_names(wordpress_mcp)

    assert tool_names == EXPECTED_TOOL_NAMES
    assert "get_document_summary" not in tool_names
    assert "retrieve_workflow_context" not in tool_names


def test_wordpress_tools_do_not_register_google_workspace_tools(
    wordpress_mcp: FastMCP,
) -> None:
    """WordPress registration does not register Google Workspace tools."""
    register_wordpress_tools(wordpress_mcp)

    tool_names = _registered_tool_names(wordpress_mcp)

    assert "get_google_drive_file_metadata" not in tool_names
    assert "get_google_calendar_events" not in tool_names


def test_wordpress_tools_do_not_register_slack_tools(
    wordpress_mcp: FastMCP,
) -> None:
    """WordPress registration does not register Slack tools."""
    register_wordpress_tools(wordpress_mcp)

    tool_names = _registered_tool_names(wordpress_mcp)

    assert "list_slack_channels" not in tool_names
    assert "search_slack_messages" not in tool_names


def test_validate_tags_returns_empty_list_for_none() -> None:
    """A missing tag collection is treated as an empty filter."""
    assert _validate_tags(None) == []


def test_validate_tags_returns_empty_list_for_empty_list() -> None:
    """An empty tag collection remains empty after validation."""
    assert _validate_tags([]) == []


def test_validate_tags_strips_and_bounds_values() -> None:
    """Tags are stripped, bounded, and returned in caller order."""
    tags = _validate_tags(
        [
            "  seo  ",
            "content",
            "x" * 250,
        ]
    )

    assert tags[0] == "seo"
    assert tags[1] == "content"
    assert len(tags[2]) == 100


def test_validate_tags_preserves_caller_order() -> None:
    """Tag ordering is preserved after normalization."""
    tags = _validate_tags(
        [
            "  performance  ",
            "accessibility",
            "seo",
        ]
    )

    assert tags == [
        "performance",
        "accessibility",
        "seo",
    ]


def test_validate_tags_preserves_duplicate_values() -> None:
    """Duplicate tags are preserved in caller order."""
    tags = _validate_tags(
        [
            "seo",
            "  seo  ",
            "content",
            "content",
        ]
    )

    assert tags == [
        "seo",
        "seo",
        "content",
        "content",
    ]


def test_validate_tags_rejects_non_list_input() -> None:
    """A non-list tag collection is rejected."""
    with pytest.raises(ValidationError):
        _validate_tags("seo")


def test_validate_tags_rejects_non_string_tag() -> None:
    """Non-string tags are rejected before service access."""
    with pytest.raises(ValidationError):
        _validate_tags([123])


def test_validate_tags_rejects_none_tag() -> None:
    """A ``None`` tag value is rejected before service access."""
    with pytest.raises(ValidationError):
        _validate_tags([None])


def test_validate_tags_rejects_too_many_tags() -> None:
    """More than 25 tags are rejected."""
    with pytest.raises(ValidationError):
        _validate_tags(
            [f"tag-{index}" for index in range(26)]
        )


def test_validate_tags_accepts_maximum_tag_count() -> None:
    """Exactly 25 tags are accepted."""
    tags = _validate_tags(
        [f"tag-{index}" for index in range(MAX_TAGS)]
    )

    assert len(tags) == MAX_TAGS


def test_validate_tags_ignores_empty_values() -> None:
    """Empty and whitespace-only tags are removed."""
    assert _validate_tags(["", "   "]) == []


def test_validate_tags_mixed_empty_and_valid_values() -> None:
    """Empty values are removed without affecting valid values."""
    tags = _validate_tags(
        [
            "",
            "  seo  ",
            "   ",
            "content",
        ]
    )

    assert tags == [
        "seo",
        "content",
    ]


def test_validate_category_ids_returns_empty_list_for_none() -> None:
    """A missing category collection is treated as an empty filter."""
    assert _validate_category_ids(None) == []


def test_validate_category_ids_returns_empty_list_for_empty_list() -> None:
    """An empty category collection remains empty after validation."""
    assert _validate_category_ids([]) == []


def test_validate_category_ids_normalizes_uuid_values() -> None:
    """UUID category identifiers are converted to strings."""
    category_id = uuid4()

    assert _validate_category_ids([category_id]) == [
        str(category_id)
    ]


def test_validate_category_ids_strips_string_values() -> None:
    """String category identifiers are stripped before use."""
    category_id = str(uuid4())

    assert _validate_category_ids(
        [f"  {category_id}  "]
    ) == [category_id]


def test_validate_category_ids_preserves_caller_order() -> None:
    """Category identifier ordering is preserved after normalization."""
    first_category_id = str(uuid4())
    second_category_id = str(uuid4())

    category_ids = _validate_category_ids(
        [
            f"  {first_category_id}  ",
            second_category_id,
        ]
    )

    assert category_ids == [
        first_category_id,
        second_category_id,
    ]


def test_validate_category_ids_preserves_duplicate_values() -> None:
    """Duplicate category identifiers are preserved in caller order."""
    category_id = str(uuid4())

    category_ids = _validate_category_ids(
        [
            category_id,
            f"  {category_id}  ",
            category_id,
        ]
    )

    assert category_ids == [
        category_id,
        category_id,
        category_id,
    ]


def test_validate_category_ids_rejects_non_list_input() -> None:
    """A non-list category collection is rejected."""
    with pytest.raises(ValidationError):
        _validate_category_ids("category-id")


def test_validate_category_ids_rejects_invalid_value_type() -> None:
    """Category identifiers must be strings or UUIDs."""
    with pytest.raises(ValidationError):
        _validate_category_ids([123])


def test_validate_category_ids_rejects_none_value() -> None:
    """A ``None`` category identifier is rejected."""
    with pytest.raises(ValidationError):
        _validate_category_ids([None])


def test_validate_category_ids_rejects_too_many_values() -> None:
    """More than 25 category identifiers are rejected."""
    with pytest.raises(ValidationError):
        _validate_category_ids(
            [str(uuid4()) for _ in range(26)]
        )


def test_validate_category_ids_accepts_maximum_count() -> None:
    """Exactly 25 category identifiers are accepted."""
    category_ids = _validate_category_ids(
        [str(uuid4()) for _ in range(MAX_CATEGORY_IDS)]
    )

    assert len(category_ids) == MAX_CATEGORY_IDS


def test_validate_category_ids_ignores_empty_values() -> None:
    """Empty and whitespace-only category identifiers are removed."""
    assert _validate_category_ids(["", "   "]) == []


def test_validate_category_ids_mixed_empty_and_valid_values() -> None:
    """Empty values are removed without affecting valid category IDs."""
    category_id = str(uuid4())

    category_ids = _validate_category_ids(
        [
            "",
            f"  {category_id}  ",
            "   ",
        ]
    )

    assert category_ids == [category_id]