"""
Tests for the publishing workflow node.

These tests cover generated-file validation, dangerous-code detection,
approval gating, artifact preparation, workflow-state transitions, and
prevention of generated-source leakage.
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
from uuid import uuid4

import pytest

from app.core.enums import (
    ApprovalStatus,
    JobStatus,
    WorkflowStep,
)
from app.core.exceptions import WorkflowStateError
from app.graph.nodes.publishing_node import publishing_node
from app.graph.state import create_initial_state


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def state():
    """Return a valid initial workflow state requiring approval."""
    return create_initial_state(
        execution_id="wf_123",
        brief_id="brief_456",
        raw_brief_text="Build a dashboard.",
        tenant_id=str(uuid4()),
        user_id=str(uuid4()),
        approval_required=True,
    )


@pytest.fixture
def state_with_safe_files(state):
    """Return workflow state containing safe generated files."""
    return {
        **state,
        "generated_code_files": {
            "app/main.py": "print('hello')",
        },
    }


@pytest.fixture
def state_without_approval(state_with_safe_files):
    """Return workflow state where approval is not required."""
    return {
        **state_with_safe_files,
        "approval_required": False,
    }


@pytest.fixture
def state_explicitly_approved(state_with_safe_files):
    """Return workflow state explicitly approved for publication."""
    return {
        **state_with_safe_files,
        "approval_required": False,
        "approval_status": ApprovalStatus.APPROVED,
        "review_status": "approved",
    }


# ---------------------------------------------------------------------------
# Validation and state guards
# ---------------------------------------------------------------------------


def test_publishing_requires_generated_files(state):
    with pytest.raises(WorkflowStateError):
        asyncio.run(publishing_node(state))


async def test_publishing_rejects_empty_generated_files(state):
    state_with_empty_files = {
        **state,
        "generated_code_files": {},
    }

    with pytest.raises(WorkflowStateError):
        await publishing_node(state_with_empty_files)


async def test_publishing_rejects_none_generated_files(state):
    state_with_none_files = {
        **state,
        "generated_code_files": None,
    }

    with pytest.raises(WorkflowStateError):
        await publishing_node(state_with_none_files)


async def test_publishing_rejects_invalid_generated_files_type(state):
    state_with_invalid_files = {
        **state,
        "generated_code_files": ["not-a-dict"],
    }

    with pytest.raises(WorkflowStateError):
        await publishing_node(state_with_invalid_files)


async def test_publishing_rejects_unsafe_generated_path(state):
    unsafe_files_state = {
        **state,
        "generated_code_files": {
            "../secret.py": "print('hello')",
        },
    }

    result = await publishing_node(unsafe_files_state)

    assert result["publishing_status"] == JobStatus.FAILED
    assert result["workflow_status"] == JobStatus.FAILED
    assert result["review_status"] == "rejected"
    assert result["approval_status"] == ApprovalStatus.PENDING
    assert result["current_error"]
    assert result["validation_issues"]


async def test_publishing_rejects_empty_generated_content(state):
    empty_content_state = {
        **state,
        "generated_code_files": {
            "app/main.py": "   ",
        },
    }

    with pytest.raises(WorkflowStateError):
        await publishing_node(empty_content_state)


# ---------------------------------------------------------------------------
# Approval-required publishing
# ---------------------------------------------------------------------------


async def test_publishing_prepares_approval(
    state_with_safe_files,
):
    result = await publishing_node(
        state_with_safe_files
    )

    assert result["review_status"] == "pending_approval"
    assert result["approval_status"] == ApprovalStatus.PENDING
    assert result["approval_required"] is True
    assert result["publishing_status"] == JobStatus.PROCESSING
    assert result["workflow_status"] == JobStatus.PROCESSING
    assert result["current_step"] == WorkflowStep.PUBLISHING
    assert result["artifacts"]
    assert result["published_artifact_ids"] == []
    assert result["current_error"] is None
    assert "validation_issues" not in result


async def test_publishing_creates_artifact_metadata(
    state_with_safe_files,
):
    result = await publishing_node(
        state_with_safe_files
    )

    artifacts = result["artifacts"]

    assert isinstance(artifacts, list)
    assert len(artifacts) == 1

    artifact = artifacts[0]

    assert artifact["artifact_type"] == "generated_code_file"
    assert artifact["path"] == "app/main.py"
    assert artifact["status"] == "ready_for_review"
    assert artifact["size_chars"] == len("print('hello')")
    assert artifact["checksum"]
    assert artifact["created_at"]
    assert artifact["uri"] is None


async def test_publishing_does_not_publish_when_approval_required(
    state_with_safe_files,
):
    result = await publishing_node(
        state_with_safe_files
    )

    assert result["publishing_status"] != JobStatus.COMPLETED
    assert result["approval_status"] == ApprovalStatus.PENDING
    assert result["published_artifact_ids"] == []


async def test_publishing_artifacts_do_not_contain_source_content(
    state_with_safe_files,
):
    result = await publishing_node(
        state_with_safe_files
    )

    serialized_artifacts = str(result["artifacts"])

    assert "print('hello')" not in serialized_artifacts


# ---------------------------------------------------------------------------
# Approval gating
# ---------------------------------------------------------------------------


async def test_approval_not_required_alone_does_not_publish(
    state_without_approval,
):
    result = await publishing_node(
        state_without_approval
    )

    assert result["review_status"] == "pending_approval"
    assert result["approval_status"] == ApprovalStatus.PENDING
    assert result["publishing_status"] == JobStatus.PROCESSING
    assert result["artifacts"][0]["status"] == "ready_for_review"
    assert result["published_artifact_ids"] == []


async def test_explicit_approval_publishes_generated_files(
    state_explicitly_approved,
):
    result = await publishing_node(
        state_explicitly_approved
    )

    assert result["review_status"] == "approved"
    assert result["approval_status"] == ApprovalStatus.APPROVED
    assert result["approval_required"] is False
    assert result["publishing_status"] == JobStatus.COMPLETED
    assert result["workflow_status"] == JobStatus.COMPLETED
    assert result["current_step"] == WorkflowStep.PUBLISHING
    assert result["artifacts"]
    assert result["artifacts"][0]["status"] == "published"
    assert result["published_artifact_ids"]
    assert result["current_error"] is None


# ---------------------------------------------------------------------------
# Dangerous generated code
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dangerous_code",),
    [
        ("eval('print(1)')",),
        ("exec('print(1)')",),
        ("__import__('os').system('ls')",),
        ("import subprocess",),
        ("open('/etc/passwd')",),
    ],
)
async def test_publishing_flags_dangerous_code(
    state,
    dangerous_code,
):
    state_with_dangerous_code = {
        **state,
        "generated_code_files": {
            "app/dangerous.py": dangerous_code,
        },
    }

    result = await publishing_node(
        state_with_dangerous_code
    )

    assert result["publishing_status"] == JobStatus.FAILED
    assert result["workflow_status"] == JobStatus.FAILED
    assert result["current_error"]
    assert result["validation_issues"]
    assert result["review_status"] == "rejected"
    assert result["approval_status"] == ApprovalStatus.PENDING
    assert result["artifacts"] == []
    assert result["published_artifact_ids"] == []


async def test_dangerous_code_blocks_explicit_approval(state):
    state_with_dangerous_code = {
        **state,
        "approval_required": False,
        "approval_status": ApprovalStatus.APPROVED,
        "review_status": "approved",
        "generated_code_files": {
            "app/dangerous.py": "eval('print(1)')",
        },
    }

    result = await publishing_node(
        state_with_dangerous_code
    )

    assert result["publishing_status"] == JobStatus.FAILED
    assert result["workflow_status"] == JobStatus.FAILED
    assert result["current_error"]
    assert result["validation_issues"]
    assert result["review_status"] == "rejected"
    assert result["published_artifact_ids"] == []


# ---------------------------------------------------------------------------
# Validation issue reporting
# ---------------------------------------------------------------------------


async def test_publishing_records_validation_issues(
    state,
):
    state_with_dangerous_code = {
        **state,
        "generated_code_files": {
            "app/dangerous.py": "eval('print(1)')",
        },
    }

    result = await publishing_node(
        state_with_dangerous_code
    )

    validation_issues = result["validation_issues"]

    assert isinstance(validation_issues, list)
    assert validation_issues


async def test_safe_code_has_no_validation_issue_field(
    state_with_safe_files,
):
    result = await publishing_node(
        state_with_safe_files
    )

    assert "validation_issues" not in result
    assert result["current_error"] is None


# ---------------------------------------------------------------------------
# Workflow state transitions
# ---------------------------------------------------------------------------


async def test_publishing_sets_current_step(
    state_with_safe_files,
):
    result = await publishing_node(
        state_with_safe_files
    )

    assert result["current_step"] == WorkflowStep.PUBLISHING


async def test_publishing_does_not_mutate_original_state(
    state_with_safe_files,
):
    original_state = deepcopy(state_with_safe_files)

    await publishing_node(state_with_safe_files)

    assert state_with_safe_files == original_state


async def test_publishing_does_not_expose_generated_file_contents(
    state_with_safe_files,
):
    result = await publishing_node(
        state_with_safe_files
    )

    serialized_result = str(result)

    assert "print('hello')" not in serialized_result


# ---------------------------------------------------------------------------
# Convenience runner
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    raise SystemExit(
        pytest.main(
            [
                __file__,
                "-v",
            ]
        )
    )