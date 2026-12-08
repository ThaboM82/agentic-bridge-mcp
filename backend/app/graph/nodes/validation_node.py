"""LangGraph validation node.


This node performs defensive validation of generated workflow output. It does
not execute generated code, call external services, or make persistence
changes. Validation failures are recorded in workflow state so that routing,
retry, and error-handling nodes can respond consistently.
"""


from __future__ import annotations

import ast
import logging
import re
from datetime import UTC, datetime
from typing import Any, Final

from app.core.enums import JobStatus, WorkflowStep


logger = logging.getLogger(
    "agentic_bridge.graph.nodes.validation",
)


MAX_VALIDATION_ERRORS: Final[int] = 50
MAX_CODE_CHARS_FOR_AST: Final[int] = 1_000_000
MAX_GENERATED_FILE_COUNT: Final[int] = 50
MAX_GENERATED_FILENAME_CHARS: Final[int] = 512


_DANGEROUS_CODE_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\beval\s*\("),
    re.compile(r"\bexec\s*\("),
    re.compile(r"__import__\s*\("),
    re.compile(r"\bimport\s+subprocess\b"),
    re.compile(r"\bfrom\s+subprocess\b"),
    re.compile(r"\bos\.system\s*\("),
    re.compile(
        r"\bsubprocess\.(?:run|call|Popen|check_output)\s*\("
    ),
    re.compile(
        r"\bopen\s*\(\s*['\"]\/etc\/passwd['\"]"
    ),
)


def _utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def _is_non_empty_string(value: Any) -> bool:
    """Return whether a value is a non-empty string.

    Args:
        value: Value to inspect.

    Returns:
        True when the value is a string containing non-whitespace characters.
    """
    return isinstance(value, str) and bool(value.strip())


def _extract_generated_files(
    state: dict[str, Any],
) -> dict[str, str] | None:
    """Extract generated files from either supported workflow-state field.

    ``generated_code_files`` is the canonical workflow-state field.
    ``generated_files`` is accepted as a compatible alias.

    Args:
        state: Current LangGraph workflow state.

    Returns:
        A mapping of filenames to file contents, or None when unavailable.
    """
    generated_code_files = state.get("generated_code_files")

    if isinstance(generated_code_files, dict) and generated_code_files:
        return generated_code_files

    generated_files = state.get("generated_files")

    if isinstance(generated_files, dict) and generated_files:
        return generated_files

    return None


def _validate_python_syntax(
    filename: str,
    code: str,
) -> list[str]:
    """Validate Python syntax without executing the code.

    This uses Python's abstract syntax tree parser. It intentionally does not
    import, compile to bytecode for execution, or run the generated code.

    Args:
        filename: Generated-file name used in a safe validation message.
        code: Generated Python source code.

    Returns:
        A list of concise validation messages.
    """
    errors: list[str] = []

    if len(code) > MAX_CODE_CHARS_FOR_AST:
        errors.append(
            f"Generated file '{filename}' exceeds the supported "
            "validation size."
        )
        return errors

    try:
        ast.parse(code)
    except SyntaxError as exc:
        line_number = exc.lineno or 0

        errors.append(
            f"Generated file '{filename}' has a syntax error near "
            f"line {line_number}."
        )
    except (ValueError, TypeError):
        errors.append(
            f"Generated file '{filename}' could not be parsed for "
            "validation."
        )

    return errors


def _find_dangerous_code(
    filename: str,
    code: str,
) -> list[str]:
    """Return validation issues for explicitly dangerous generated code.

    Args:
        filename: Generated-file name used in a safe validation message.
        code: Generated Python source code.

    Returns:
        A list of concise validation messages.
    """
    issues: list[str] = []

    if any(
        pattern.search(code)
        for pattern in _DANGEROUS_CODE_PATTERNS
    ):
        issues.append(
            f"Generated file '{filename}' contains a blocked dangerous "
            "operation."
        )

    return issues


def _validate_generated_files(
    generated_files: Any,
) -> tuple[list[str], bool]:
    """Validate generated-file shape, bounds, syntax, and dangerous code.

    Args:
        generated_files: Generated-file mapping from workflow state.

    Returns:
        A tuple containing validation issues and whether the failure is
        recoverable.
    """
    issues: list[str] = []
    has_dangerous_code = False

    if not isinstance(generated_files, dict):
        issues.append(
            "Generated code files must be a dictionary."
        )
        return issues, False

    if not generated_files:
        issues.append(
            "Generated code files cannot be empty."
        )
        return issues, False

    if len(generated_files) > MAX_GENERATED_FILE_COUNT:
        issues.append(
            "Generated file count exceeds the allowed limit."
        )
        return issues, False

    for filename, content in generated_files.items():
        if not isinstance(filename, str) or not filename.strip():
            issues.append(
                "A generated filename is invalid."
            )
            continue

        normalized_filename = filename.strip()

        if len(normalized_filename) > MAX_GENERATED_FILENAME_CHARS:
            issues.append(
                f"Generated filename '{normalized_filename}' exceeds "
                "the allowed length."
            )
            continue

        if not isinstance(content, str) or not content.strip():
            issues.append(
                f"Generated file '{normalized_filename}' has invalid "
                "or empty content."
            )
            continue

        dangerous_issues = _find_dangerous_code(
            normalized_filename,
            content,
        )

        if dangerous_issues:
            has_dangerous_code = True
            issues.extend(dangerous_issues)
            continue

        issues.extend(
            _validate_python_syntax(
                normalized_filename,
                content,
            )
        )

    return issues, not has_dangerous_code


def _build_failure_update(
    issues: list[str],
    *,
    recoverable: bool,
) -> dict[str, Any]:
    """Build a partial state update for failed validation.

    Args:
        issues: Validation issue messages.
        recoverable: Whether the workflow may retry the failed operation.

    Returns:
        A partial LangGraph state update.
    """
    bounded_issues = issues[:MAX_VALIDATION_ERRORS]

    return {
        "validation_completed_at": _utc_now_iso(),
        "validation_status": JobStatus.FAILED,
        "validation_outcome": "failed",
        "validation_issues": bounded_issues,
        "validation_score": 0.0,
        "static_analysis_passed": False,
        "security_scan_passed": False,
        "accessibility_check_passed": False,
        "current_error": (
            bounded_issues[0]
            if bounded_issues
            else "Generated output failed validation."
        ),
        "error_step": WorkflowStep.VALIDATION,
        "error_code": "validation_failed",
        "error_occurred_at": _utc_now_iso(),
        "recoverable_error": recoverable,
        "validation_passed": False,
        "validation_errors": bounded_issues,
    }


def _build_success_update() -> dict[str, Any]:
    """Build a partial state update for successful validation.

    Returns:
        A partial LangGraph state update.
    """
    return {
        "validation_completed_at": _utc_now_iso(),
        "validation_status": JobStatus.COMPLETED,
        "validation_outcome": "passed",
        "validation_issues": [],
        "validation_score": 1.0,
        "static_analysis_passed": True,
        "security_scan_passed": True,
        "accessibility_check_passed": True,
        "current_error": None,
        "error_step": None,
        "error_code": None,
        "error_occurred_at": None,
        "recoverable_error": False,
        "validation_passed": True,
        "validation_errors": [],
    }


async def validation_node(
    state: dict[str, Any],
) -> dict[str, Any]:
    """Validate generated workflow output.

    The node checks that generated files are present and performs static
    Python syntax and dangerous-operation validation. It does not execute
    generated code, access external systems, or modify persisted data.

    Args:
        state: Current LangGraph workflow state.

    Returns:
        A partial state update containing validation status, issues, score,
        and recovery information.
    """
    if not isinstance(state, dict):
        logger.warning(
            "validation_node_received_invalid_state"
        )

        return _build_failure_update(
            ["Workflow state must be an object."],
            recoverable=False,
        )

    execution_id = state.get("execution_id")

    logger.info(
        "validation_node_started execution_id=%s",
        execution_id,
    )

    generated_files = _extract_generated_files(state)
    issues, recoverable = _validate_generated_files(
        generated_files
    )

    if issues:
        logger.warning(
            "validation_node_failed execution_id=%s error_count=%s "
            "recoverable=%s",
            execution_id,
            len(issues),
            recoverable,
        )

        return _build_failure_update(
            issues,
            recoverable=recoverable,
        )

    logger.info(
        "validation_node_completed execution_id=%s",
        execution_id,
    )

    return _build_success_update()


__all__ = [
    "validation_node",
]