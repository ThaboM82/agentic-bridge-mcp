"""Compatibility module for the AgenticBridge code-generation workflow node.

This module preserves the public import path expected by consumers and
tests:

    from app.graph.nodes.generation_node import generation_node

The production implementation remains in:

    app.graph.nodes.code_generation_node

Do not add business logic, provider calls, persistence, generated-code
execution, or state mutation to this compatibility module. It exists only
to provide a stable public API boundary while retaining a single source of
truth for the code-generation node.
"""

from __future__ import annotations

from typing import Any

from app.graph.nodes.code_generation_node import (
    GeneratedCodeFile,
    MultiFileCodeGenerationSchema,
    code_generation_node,
)

__all__ = [
    "GeneratedCodeFile",
    "MultiFileCodeGenerationSchema",
    "code_generation_node",
    "generation_node",
]


def generation_node(state: Any) -> Any:
    """Execute the production code-generation node.

    This wrapper preserves the expected public symbol name without
    duplicating implementation logic. It delegates directly to the
    production async node.

    Args:
        state: Current immutable workflow state.

    Returns:
        A partial workflow-state update produced by the production node.

    Raises:
        WorkflowStateError: If required workflow prerequisites are missing.
        ProviderTimeoutError: If the language-model provider times out.
        ExternalProviderError: If the language-model provider fails.
    """
    return code_generation_node(state)