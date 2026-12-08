"""
Shared MCP tool registry.


This module provides a stable, test-friendly registry of MCP tool names.


It prevents individual MCP tool modules from replacing or shadowing the
MCP server's internal tool manager. Tool modules should register the names
of the tools they expose, while tests and operational diagnostics can query
the registry without depending on FastMCP private APIs.


Security and architecture rules:
- Never store tool arguments, credentials, tenant identifiers, user
  identifiers, prompts, completions, embeddings, or provider responses.
- Store only non-sensitive tool metadata required for registration and
  diagnostics.
- Use immutable snapshots when exposing registry state.
- Keep registration idempotent: registering the same tool name twice must
  not create duplicate tools.
- Reject conflicting registrations where the same tool name is associated
  with more than one tool family.
- Do not log tool names together with request context or sensitive data.
"""


from __future__ import annotations


import logging
import threading
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Mapping


logger = logging.getLogger(
    "agentic_bridge.mcp_server.tool_registry",
)


_REGISTRY_LOCK: Final = threading.RLock()


@dataclass(frozen=True, slots=True)
class RegisteredTool:
    """
    Immutable metadata describing a registered MCP tool.


    Attributes:
        name: Unique MCP tool name.
        family: Logical tool family, such as ``workflow`` or ``cms``.
        description: Optional non-sensitive tool description.
    """


    name: str
    family: str
    description: str | None = None


    def __post_init__(
        self,
    ) -> None:
        """
        Validate immutable tool metadata.
        """
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(
                "Tool name must be a non-empty string.",
            )


        if not isinstance(self.family, str) or not self.family.strip():
            raise ValueError(
                "Tool family must be a non-empty string.",
            )


        if self.description is not None and not isinstance(
            self.description,
            str,
        ):
            raise ValueError(
                "Tool description must be a string or None.",
            )


_REGISTERED_TOOLS: Final[dict[str, RegisteredTool]] = {}


class SharedToolManagerCompatibilityShim:
    """
    Compatibility adapter exposing the shared registry through the
    ``_tool_manager.list_tools()`` interface used by existing MCP tests.


    This adapter is intentionally stateless. It always returns the complete
    shared registry, rather than the tools registered by one individual MCP
    tool module.
    """


    def list_tools(self) -> list[Any]:
        """
        Return all tools registered in the shared MCP tool registry.


        Returns:
            A list of lightweight registered-tool representations.
        """
        return list_registered_tools()


def _normalize_tool_name(
    tool_name: str,
) -> str:
    """
    Normalize and validate an MCP tool name.


    Args:
        tool_name: Untrusted tool name.


    Returns:
        A normalized tool name.


    Raises:
        TypeError: If the tool name is not a string.
        ValueError: If the tool name is empty or contains whitespace.
    """
    if not isinstance(tool_name, str):
        raise TypeError(
            "Tool name must be a string.",
        )


    normalized_name = tool_name.strip()


    if not normalized_name:
        raise ValueError(
            "Tool name must not be empty.",
        )


    if any(character.isspace() for character in normalized_name):
        raise ValueError(
            "Tool name must not contain whitespace.",
        )


    return normalized_name


def _normalize_tool_family(
    tool_family: str,
) -> str:
    """
    Normalize and validate an MCP tool family name.


    Args:
        tool_family: Untrusted tool family name.


    Returns:
        A normalized tool family name.


    Raises:
        TypeError: If the tool family is not a string.
        ValueError: If the tool family is empty or contains whitespace.
    """
    if not isinstance(tool_family, str):
        raise TypeError(
            "Tool family must be a string.",
        )


    normalized_family = tool_family.strip().lower()


    if not normalized_family:
        raise ValueError(
            "Tool family must not be empty.",
        )


    if any(character.isspace() for character in normalized_family):
        raise ValueError(
            "Tool family must not contain whitespace.",
        )


    return normalized_family


def _normalize_description(
    description: str | None,
) -> str | None:
    """
    Normalize an optional, non-sensitive tool description.


    Args:
        description: Optional tool description.


    Returns:
        A normalized description, or ``None``.


    Raises:
        TypeError: If the description is not a string or ``None``.
    """
    if description is None:
        return None


    if not isinstance(description, str):
        raise TypeError(
            "Tool description must be a string or None.",
        )


    normalized_description = description.strip()


    return normalized_description or None


def register_tool(
    *,
    name: str,
    family: str,
    description: str | None = None,
) -> RegisteredTool:
    """
    Register a single MCP tool.


    Registration is idempotent when the tool name and family match an
    existing registration. A conflicting family for the same tool name is
    rejected to prevent accidental tool-name collisions.


    Args:
        name: Unique MCP tool name.
        family: Logical tool family.
        description: Optional non-sensitive tool description.


    Returns:
        The immutable registered-tool metadata.


    Raises:
        TypeError: If a metadata value has an invalid type.
        ValueError: If metadata is empty, malformed, or conflicts with an
            existing registration.
    """
    normalized_name = _normalize_tool_name(name)
    normalized_family = _normalize_tool_family(family)
    normalized_description = _normalize_description(description)


    tool = RegisteredTool(
        name=normalized_name,
        family=normalized_family,
        description=normalized_description,
    )


    with _REGISTRY_LOCK:
        existing_tool = _REGISTERED_TOOLS.get(normalized_name)


        if existing_tool is not None:
            if existing_tool.family != normalized_family:
                raise ValueError(
                    (
                        "Tool name is already registered by another "
                        "tool family."
                    ),
                )


            if (
                normalized_description is not None
                and existing_tool.description != normalized_description
            ):
                raise ValueError(
                    (
                        "Tool name is already registered with a "
                        "different description."
                    ),
                )


            return existing_tool


        _REGISTERED_TOOLS[normalized_name] = tool


    logger.debug(
        "mcp_tool_registered",
        extra={
            "tool_name": normalized_name,
            "tool_family": normalized_family,
        },
    )


    return tool


def register_tool_names(
    tool_names: list[str] | tuple[str, ...],
    *,
    family: str,
) -> None:
    """
    Register multiple MCP tool names for one tool family.


    Args:
        tool_names: Tool names exposed by a tool family.
        family: Logical tool family shared by all supplied tools.


    Raises:
        TypeError: If tool names or the family have invalid types.
        ValueError: If any tool name is empty, malformed, or conflicts with
            an existing registration.
    """
    if not isinstance(tool_names, (list, tuple)):
        raise TypeError(
            "tool_names must be a list or tuple of strings.",
        )


    normalized_family = _normalize_tool_family(family)


    for tool_name in tool_names:
        register_tool(
            name=tool_name,
            family=normalized_family,
        )


def is_tool_registered(
    tool_name: str,
) -> bool:
    """
    Determine whether an MCP tool name is registered.


    Args:
        tool_name: MCP tool name.


    Returns:
        True when the tool name is registered.
    """
    normalized_name = _normalize_tool_name(tool_name)


    with _REGISTRY_LOCK:
        return normalized_name in _REGISTERED_TOOLS


def get_registered_tool(
    tool_name: str,
) -> RegisteredTool | None:
    """
    Return metadata for a registered MCP tool.


    Args:
        tool_name: MCP tool name.


    Returns:
        Immutable tool metadata, or ``None`` when the tool is not registered.
    """
    normalized_name = _normalize_tool_name(tool_name)


    with _REGISTRY_LOCK:
        tool = _REGISTERED_TOOLS.get(normalized_name)


    return tool


def list_registered_tools() -> list[Any]:
    """
    Return lightweight representations of all registered MCP tools.


    This method preserves the interface expected by the existing MCP
    integration tests. Each returned object exposes a ``name`` attribute.


    Returns:
        A deterministic, snapshot list of registered-tool representations.
    """
    with _REGISTRY_LOCK:
        registered_tools = tuple(
            sorted(
                _REGISTERED_TOOLS.values(),
                key=lambda tool: tool.name,
            )
        )


    return [
        type(
            "RegisteredTool",
            (),
            {
                "name": tool.name,
                "family": tool.family,
                "description": tool.description,
            },
        )()
        for tool in registered_tools
    ]


def list_registered_tool_metadata() -> tuple[RegisteredTool, ...]:
    """
    Return an immutable snapshot of registered MCP tool metadata.


    Returns:
        A tuple of registered tools sorted by tool name.
    """
    with _REGISTRY_LOCK:
        registered_tools = tuple(
            sorted(
                _REGISTERED_TOOLS.values(),
                key=lambda tool: tool.name,
            )
        )


    return registered_tools


def list_tool_names() -> tuple[str, ...]:
    """
    Return an immutable snapshot of registered MCP tool names.


    Returns:
        A tuple of registered tool names sorted alphabetically.
    """
    with _REGISTRY_LOCK:
        tool_names = tuple(
            sorted(_REGISTERED_TOOLS.keys())
        )


    return tool_names


def get_registry_snapshot() -> Mapping[str, RegisteredTool]:
    """
    Return an immutable snapshot of the complete tool registry.


    Returns:
        A read-only mapping from tool name to registered-tool metadata.
    """
    with _REGISTRY_LOCK:
        return MappingProxyType(
            dict(_REGISTERED_TOOLS)
        )


def clear_registered_tools() -> None:
    """
    Clear the registry.


    This function is intended for test isolation only. Production code must
    not clear the registry during normal server operation because doing so
    can make registered tools invisible to diagnostics and tests.
    """
    with _REGISTRY_LOCK:
        _REGISTERED_TOOLS.clear()


    logger.debug(
        "mcp_tool_registry_cleared",
    )


__all__ = [
    "RegisteredTool",
    "SharedToolManagerCompatibilityShim",
    "clear_registered_tools",
    "get_registered_tool",
    "get_registry_snapshot",
    "is_tool_registered",
    "list_registered_tool_metadata",
    "list_registered_tools",
    "list_tool_names",
    "register_tool",
    "register_tool_names",
]