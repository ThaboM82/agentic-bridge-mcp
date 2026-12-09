"""Publishing node for the AgenticBridge workflow.

Validates generated code, creates bounded per-file artifact references, and
either prepares artifacts for approval or marks them published.

Security rules:
- Never execute generated code.
- Never publish an approval-required workflow without explicit approval.
- Never store generated file contents in artifact metadata.
- Block dangerous generated code before publication.
- Return only new workflow-state fields from the node.
"""

from __future__ import annotations

import hashlib
import logging
import re
from datetime import UTC, datetime
from typing import Any, Final

from app.core.constants import MAX_GENERATED_FILE_COUNT
from app.core.enums import ApprovalStatus, JobStatus, WorkflowStep
from app.core.exceptions import (
    WorkflowExecutionError,
    WorkflowStateError,
)
from app.core.logging_context import bind_workflow_context
from app.graph.state import AgenticState
from app.graph.tools.code_tools import (
    has_blocking_issues,
    validate_generated_files,
)


logger = logging.getLogger("agentic_bridge.graph.nodes.publishing")


MAX_ARTIFACT_FILENAME_CHARS: Final[int] = 512
MAX_ARTIFACT_COUNT: Final[int] = MAX_GENERATED_FILE_COUNT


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


def _calculate_checksum(content: str) -> str:
    """Return a deterministic SHA-256 checksum for generated content."""
    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def _append_log(
    state: AgenticState,
    message: str,
) -> list[str]:
    """Return a bounded execution-log update containing the new message."""
    existing_logs = state.get("execution_logs")

    if not isinstance(existing_logs, list):
        existing_logs = []

    return [
        *existing_logs,
        message,
    ]


def _get_generated_files(
    state: AgenticState,
) -> Any:
    """Return generated files from either supported state field.

    ``generated_code_files`` is the canonical workflow-state field. The
    ``generated_files`` field is accepted for compatibility with workflow
    states and tests that populate only that alias.
    """
    generated_code_files = state.get("generated_code_files")

    if isinstance(generated_code_files, dict) and generated_code_files:
        return generated_code_files

    return state.get("generated_files")


def _validate_generated_files(
    generated_files: Any,
) -> dict[str, str]:
    """Validate generated-file shape and configured bounds."""
    if not isinstance(generated_files, dict):
        raise WorkflowStateError(
            "Publishing cannot continue because generated files are malformed."
        )

    if not generated_files:
        raise WorkflowStateError(
            "Publishing cannot continue without generated code files."
        )

    if len(generated_files) > MAX_ARTIFACT_COUNT:
        raise WorkflowStateError(
            "Publishing cannot continue because the generated file count "
            "exceeds the allowed limit."
        )

    validated_files: dict[str, str] = {}

    for filename, content in generated_files.items():
        if not isinstance(filename, str) or not filename.strip():
            raise WorkflowStateError(
                "Publishing cannot continue because a generated filename "
                "is invalid."
            )

        normalized_filename = filename.strip()

        if len(normalized_filename) > MAX_ARTIFACT_FILENAME_CHARS:
            raise WorkflowStateError(
                "Publishing cannot continue because a generated filename "
                "exceeds the allowed length."
            )

        if not isinstance(content, str) or not content.strip():
            raise WorkflowStateError(
                "Publishing cannot continue because generated file content "
                "is invalid."
            )

        validated_files[normalized_filename] = content

    return validated_files


def _find_dangerous_files(
    generated_files: dict[str, str],
) -> list[dict[str, str]]:
    """Identify generated files containing explicitly dangerous operations."""
    dangerous_files: list[dict[str, str]] = []

    for path, content in generated_files.items():
        if any(
            pattern.search(content)
            for pattern in _DANGEROUS_CODE_PATTERNS
        ):
            dangerous_files.append(
                {
                    "path": path,
                    "code": "dangerous_generated_code",
                    "message": (
                        "Generated file contains a blocked dangerous "
                        "operation."
                    ),
                }
            )

    return dangerous_files


def _build_artifacts(
    execution_id: str,
    generated_files: dict[str, str],
    status: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Create bounded per-file artifact references without file contents."""
    artifacts: list[dict[str, Any]] = []
    artifact_ids: list[str] = []

    for index, (path, content) in enumerate(
        sorted(generated_files.items())
    ):
        artifact_id = (
            f"artifact_{execution_id}_{index}"
        )

        artifacts.append(
            {
                "artifact_id": artifact_id,
                "artifact_type": "generated_code_file",
                "path": path,
                "status": status,
                "size_chars": len(content),
                "checksum": _calculate_checksum(content),
                "created_at": _utc_now_iso(),
                "uri": None,
            }
        )

        artifact_ids.append(artifact_id)

    return artifacts, artifact_ids


def _build_validation_failure_update(
    state: AgenticState,
    validation_issues: list[Any],
) -> dict[str, Any]:
    """Build a safe failure update for blocked or invalid generated code."""
    return {
        "execution_id": state.get("execution_id"),
        "brief_id": state.get("brief_id"),
        "current_step": WorkflowStep.PUBLISHING,
        "publishing_status": JobStatus.FAILED,
        "workflow_status": JobStatus.FAILED,
        "status": JobStatus.FAILED,
        "review_status": "rejected",
        "approval_status": ApprovalStatus.PENDING,
        "approval_required": True,
        "artifacts": [],
        "published_artifact_ids": [],
        "validation_issues": validation_issues,
        "current_error": (
            "Publishing failed because generated artifacts failed "
            "validation."
        ),
        "error_step": WorkflowStep.PUBLISHING,
        "error_code": "artifact_validation_failed",
        "recoverable_error": True,
        "completed_at": _utc_now_iso(),
        "execution_logs": _append_log(
            state,
            "ERROR: Generated artifacts failed pre-publication validation.",
        ),
    }


def _build_ready_for_approval_update(
    state: AgenticState,
    artifacts: list[dict[str, Any]],
    artifact_ids: list[str],
    generated_file_count: int,
) -> dict[str, Any]:
    """Prepare artifacts for authorized human review without publishing.

    ``validation_issues`` is intentionally omitted: it is only returned when
    validation actually finds issues.
    """
    return {
        "execution_id": state.get("execution_id"),
        "brief_id": state.get("brief_id"),
        "current_step": WorkflowStep.PUBLISHING,
        "publishing_status": JobStatus.PROCESSING,
        "workflow_status": JobStatus.PROCESSING,
        "status": JobStatus.PROCESSING,
        "review_status": "pending_approval",
        "approval_status": ApprovalStatus.PENDING,
        "approval_required": True,
        "artifacts": artifacts,
        "published_artifact_ids": [],
        "current_error": None,
        "error_step": None,
        "error_code": None,
        "error_occurred_at": None,
        "recoverable_error": False,
        "execution_logs": _append_log(
            state,
            (
                "SUCCESS: Publishing preparation completed. "
                f"Prepared {generated_file_count} files for human approval."
            ),
        ),
    }


def _build_published_update(
    state: AgenticState,
    artifacts: list[dict[str, Any]],
    artifact_ids: list[str],
    generated_file_count: int,
) -> dict[str, Any]:
    """Mark explicitly approved artifacts as published."""
    return {
        "execution_id": state.get("execution_id"),
        "brief_id": state.get("brief_id"),
        "current_step": WorkflowStep.PUBLISHING,
        "publishing_status": JobStatus.COMPLETED,
        "workflow_status": JobStatus.COMPLETED,
        "status": JobStatus.COMPLETED,
        "review_status": "approved",
        "approval_status": ApprovalStatus.APPROVED,
        "approval_required": False,
        "artifacts": artifacts,
        "published_artifact_ids": artifact_ids,
        "publishing_completed_at": _utc_now_iso(),
        "validation_issues": [],
        "current_error": None,
        "error_step": None,
        "error_code": None,
        "error_occurred_at": None,
        "recoverable_error": False,
        "execution_logs": _append_log(
            state,
            (
                "SUCCESS: Publishing preparation completed. "
                f"Published {generated_file_count} files."
            ),
        ),
    }


def _build_unexpected_failure_update(
    state: AgenticState,
) -> dict[str, Any]:
    """Build a safe failure update for an unexpected publishing error."""
    return {
        "execution_id": state.get("execution_id"),
        "brief_id": state.get("brief_id"),
        "current_step": WorkflowStep.PUBLISHING,
        "publishing_status": JobStatus.FAILED,
        "workflow_status": JobStatus.FAILED,
        "status": JobStatus.FAILED,
        "review_status": "pending_approval",
        "approval_status": ApprovalStatus.PENDING,
        "approval_required": True,
        "artifacts": [],
        "published_artifact_ids": [],
        "validation_issues": [],
        "current_error": (
            "Publishing preparation failed due to an unexpected workflow "
            "error."
        ),
        "error_step": WorkflowStep.PUBLISHING,
        "error_code": "publishing_preparation_error",
        "recoverable_error": True,
        "completed_at": _utc_now_iso(),
        "execution_logs": _append_log(
            state,
            "ERROR: Publishing preparation failed unexpectedly.",
        ),
    }


def _is_explicitly_approved(
    state: AgenticState,
) -> bool:
    """Return whether a human has explicitly approved publication.

    The ``approval_required`` flag alone never authorizes publication; both
    the approval status and the review status must record an approval.
    """
    return (
        state.get("approval_status") == ApprovalStatus.APPROVED
        and state.get("review_status") == "approved"
    )


async def publishing_node(
    state: AgenticState,
) -> dict[str, Any]:
    """Validate generated artifacts and prepare them for review or publication."""
    if not isinstance(state, dict):
        raise WorkflowStateError(
            "Workflow state must be a dictionary."
        )

    execution_id = str(
        state.get("execution_id") or "unknown-execution"
    )
    brief_id = str(
        state.get("brief_id") or "unknown-brief"
    )

    bind_workflow_context(
        execution_id,
        workflow_step=WorkflowStep.PUBLISHING,
        tenant_id=state.get("tenant_id"),
        user_id=state.get("user_id"),
    )

    logger.info(
        "publishing_started",
        extra={
            "execution_id": execution_id,
            "brief_id": brief_id,
        },
    )

    generated_files = _validate_generated_files(
        _get_generated_files(state)
    )

    try:
        validation_issues = validate_generated_files(state)
        dangerous_files = _find_dangerous_files(
            generated_files
        )

        if dangerous_files:
            validation_issues = [
                *validation_issues,
                *dangerous_files,
            ]

        if has_blocking_issues(validation_issues) or dangerous_files:
            logger.warning(
                "publishing_validation_failed",
                extra={
                    "execution_id": execution_id,
                    "brief_id": brief_id,
                    "issue_count": len(validation_issues),
                },
            )

            return _build_validation_failure_update(
                state,
                validation_issues,
            )

        if _is_explicitly_approved(state):
            artifacts, artifact_ids = _build_artifacts(
                execution_id=execution_id,
                generated_files=generated_files,
                status="published",
            )

            return _build_published_update(
                state,
                artifacts=artifacts,
                artifact_ids=artifact_ids,
                generated_file_count=len(generated_files),
            )

        artifacts, artifact_ids = _build_artifacts(
            execution_id=execution_id,
            generated_files=generated_files,
            status="ready_for_review",
        )

        return _build_ready_for_approval_update(
            state,
            artifacts=artifacts,
            artifact_ids=artifact_ids,
            generated_file_count=len(generated_files),
        )

    except WorkflowExecutionError as exc:
        logger.exception(
            "publishing_execution_failed",
            extra={
                "execution_id": execution_id,
                "brief_id": brief_id,
                "error_type": type(exc).__name__,
            },
        )

        return _build_unexpected_failure_update(state)

    except Exception as exc:
        logger.exception(
            "publishing_unexpected_failure",
            extra={
                "execution_id": execution_id,
                "brief_id": brief_id,
                "error_type": type(exc).__name__,
            },
        )

        return _build_unexpected_failure_update(state)


__all__ = [
    "publishing_node",
]