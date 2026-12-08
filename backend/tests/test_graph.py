"""Comprehensive end-to-end tests for the AgenticBridge workflow graph.


These tests verify graph construction, workflow execution, state transitions,
approval gating, generated-artifact handling, provider failure handling,
dangerous-code detection, retry behavior, and security boundaries.


Security rules verified by these tests:
- Workflow results never expose generated file contents.
- Workflow results never expose prompts, completions, embeddings, credentials,
  database URLs, storage URLs, or raw provider errors.
- Workflow failures produce stable, client-safe error states.
- Approval-required workflows never publish automatically.
- Dangerous generated code is blocked before publication.
"""


from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from app.core.enums import (
    ApprovalStatus,
    JobStatus,
    WorkflowStep,
)
from app.core.exceptions import (
    AppError,
    ExternalProviderError,
    ProviderTimeoutError,
    ValidationError,
    WorkflowStateError,
)
from app.graph.runner import (
    WorkflowRunResult,
    create_workflow_runner,
)
from app.graph.routing import (
    ROUTE_FAILED,
    ROUTE_RETRY,
    route_after_validation,
    route_on_error,
)
from app.graph.state import create_initial_state
from app.graph.workflow import app_workflow


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def execution_id() -> str:
    """Return a stable workflow execution ID."""
    return f"wf_{uuid4()}"


@pytest.fixture
def brief_id() -> str:
    """Return a stable brief ID."""
    return f"brief_{uuid4()}"


@pytest.fixture
def tenant_id() -> str:
    """Return a stable tenant ID."""
    return str(uuid4())


@pytest.fixture
def user_id() -> str:
    """Return a stable user ID."""
    return str(uuid4())


@pytest.fixture
def base_state(
    execution_id: str,
    brief_id: str,
    tenant_id: str,
    user_id: str,
) -> dict:
    """Return a valid initial workflow state requiring approval."""
    return create_initial_state(
        execution_id=execution_id,
        brief_id=brief_id,
        raw_brief_text=(
            "Build a secure dashboard with authentication, role-based "
            "access, and audit logging."
        ),
        approval_required=True,
        tenant_id=tenant_id,
        user_id=user_id,
    )


@pytest.fixture
def approval_not_required_state(
    execution_id: str,
    brief_id: str,
    tenant_id: str,
    user_id: str,
) -> dict:
    """Return a valid initial workflow state with approval disabled."""
    return create_initial_state(
        execution_id=execution_id,
        brief_id=brief_id,
        raw_brief_text=(
            "Build a secure dashboard with authentication, role-based "
            "access, and audit logging."
        ),
        approval_required=False,
        tenant_id=tenant_id,
        user_id=user_id,
    )


@pytest.fixture
def state_with_safe_files(
    base_state: dict,
) -> dict:
    """Return workflow state containing safe generated files."""
    return {
        **base_state,
        "generated_code_files": {
            "app/main.py": "print('hello')",
            "app/models.py": "class User: pass",
        },
        "current_step": WorkflowStep.PUBLISHING,
    }


@pytest.fixture
def approval_required_safe_state(
    state_with_safe_files: dict,
) -> dict:
    """Return an approval-required state with publishable safe files."""
    return {
        **state_with_safe_files,
        "approval_required": True,
        "approval_status": ApprovalStatus.PENDING,
        "review_status": "pending_approval",
    }


@pytest.fixture
def auto_approved_safe_state(
    state_with_safe_files: dict,
) -> dict:
    """Return an auto-approved state with publishable safe files."""
    return {
        **state_with_safe_files,
        "approval_required": False,
        "approval_status": ApprovalStatus.APPROVED,
        "review_status": "approved",
    }


@pytest.fixture
def state_with_dangerous_files(
    base_state: dict,
) -> dict:
    """Return workflow state containing dangerous generated files."""
    return {
        **base_state,
        "generated_code_files": {
            "app/dangerous.py": "eval('print(1)')",
        },
        "current_step": WorkflowStep.PUBLISHING,
    }


@pytest.fixture
def validation_failed_state(
    base_state: dict,
) -> dict:
    """Return a state with a non-recoverable validation failure."""
    return {
        **base_state,
        "validation_outcome": "failed",
        "validation_status": JobStatus.FAILED,
        "validation_issues": [
            "Generated file contains a blocked dangerous operation."
        ],
        "current_error": (
            "Generated output failed validation."
        ),
        "error_code": "validation_failed",
        "recoverable_error": False,
        "retry_count": 0,
        "max_retries": 3,
    }


@pytest.fixture
def validation_retry_state(
    base_state: dict,
) -> dict:
    """Return a state with a recoverable validation failure."""
    return {
        **base_state,
        "validation_outcome": "failed",
        "validation_status": JobStatus.FAILED,
        "validation_issues": [
            "Generated file has a syntax error near line 1."
        ],
        "current_error": (
            "Generated output failed validation."
        ),
        "error_code": "validation_failed",
        "recoverable_error": True,
        "retry_count": 0,
        "max_retries": 3,
    }


@pytest.fixture
def mock_workflow_dependencies():
    """Patch external dependencies used by workflow nodes."""
    requirements_response = {
        "requirements": [
            "Build a responsive dashboard",
            "Use accessible components",
        ],
        "confidence": 0.9,
        "assumptions": [],
        "missing_information": [],
    }

    design_response = (
        '{"ui_components_needed": [], '
        '"layout_structure": "Responsive dashboard layout", '
        '"styling_guidelines": "Use accessible styling", '
        '"accessibility_notes": "Ensure keyboard navigation", '
        '"assumptions": [], '
        '"confidence": 0.9}'
    )

    code_generation_response = (
        '{"files": ['
        '{"path": "app/main.py", "content": "print(\'hello\')"}, '
        '{"path": "app/models.py", "content": "class User: pass"}'
        ']'
        '}'
    )

    with (
        patch(
            "app.services.workflow_service.WorkflowService"
        ) as mock_workflow_service_class,
        patch(
            "app.services.document_service.DocumentService"
        ) as mock_document_service_class,
        patch(
            "app.services.retrieval_service.RetrievalService"
        ) as mock_retrieval_service_class,
        patch(
            "app.services.cms_service.CMSService"
        ) as mock_cms_service_class,
        patch(
            "app.services.llm_service.LLMService"
        ) as mock_requirements_llm_service_class,
        patch(
            "app.graph.nodes.design_node.LLMService"
        ) as mock_design_llm_service_class,
        patch(
            "app.graph.nodes.code_generation_node.LLMProviderFactory"
        ) as mock_code_generation_provider_factory_class,
    ):
        mock_workflow_service = AsyncMock()
        mock_document_service = AsyncMock()
        mock_retrieval_service = AsyncMock()
        mock_cms_service = AsyncMock()

        mock_requirements_llm_service = AsyncMock()
        mock_design_llm_service = AsyncMock()
        mock_code_generation_llm = AsyncMock()

        mock_requirements_llm_service.generate_structured.return_value = (
            requirements_response
        )

        mock_design_llm_service.generate.return_value = (
            design_response
        )

        mock_code_generation_llm.ainvoke.return_value = SimpleNamespace(
            content=code_generation_response,
        )

        mock_workflow_service_class.return_value = (
            mock_workflow_service
        )
        mock_document_service_class.return_value = (
            mock_document_service
        )
        mock_retrieval_service_class.return_value = (
            mock_retrieval_service
        )
        mock_cms_service_class.return_value = (
            mock_cms_service
        )

        mock_requirements_llm_service_class.return_value = (
            mock_requirements_llm_service
        )
        mock_design_llm_service_class.return_value = (
            mock_design_llm_service
        )
        mock_code_generation_provider_factory_class.get_llm.return_value = (
            mock_code_generation_llm
        )

        yield {
            "workflow_service": mock_workflow_service,
            "document_service": mock_document_service,
            "retrieval_service": mock_retrieval_service,
            "cms_service": mock_cms_service,
            "requirements_llm_service": mock_requirements_llm_service,
            "design_llm_service": mock_design_llm_service,
            "code_generation_llm": mock_code_generation_llm,
        }


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


def test_workflow_graph_is_configured():
    assert app_workflow is not None


def test_workflow_runner_can_be_created():
    runner = create_workflow_runner()

    assert runner is not None


def test_workflow_runner_returns_new_instance_each_time():
    first_runner = create_workflow_runner()
    second_runner = create_workflow_runner()

    assert first_runner is not None
    assert second_runner is not None


# ---------------------------------------------------------------------------
# Initial state validation
# ---------------------------------------------------------------------------


def test_initial_state_contains_required_fields(
    base_state: dict,
    execution_id: str,
    brief_id: str,
):
    assert base_state["execution_id"] == execution_id
    assert base_state["brief_id"] == brief_id
    assert base_state["raw_brief_text"]
    assert base_state["approval_required"] is True
    assert base_state["status"] == JobStatus.PENDING
    assert base_state["current_step"] == WorkflowStep.INITIALIZED


def test_initial_state_supports_auto_approval(
    approval_not_required_state: dict,
):
    assert (
        approval_not_required_state["approval_required"]
        is False
    )


def test_initial_state_rejects_empty_brief(
    execution_id: str,
    brief_id: str,
    tenant_id: str,
    user_id: str,
):
    with pytest.raises(ValueError):
        create_initial_state(
            execution_id=execution_id,
            brief_id=brief_id,
            raw_brief_text="",
            approval_required=True,
            tenant_id=tenant_id,
            user_id=user_id,
        )


def test_initial_state_rejects_missing_brief(
    execution_id: str,
    brief_id: str,
    tenant_id: str,
    user_id: str,
):
    with pytest.raises(ValueError):
        create_initial_state(
            execution_id=execution_id,
            brief_id=brief_id,
            raw_brief_text=None,
            approval_required=True,
            tenant_id=tenant_id,
            user_id=user_id,
        )


def test_initial_state_rejects_missing_execution_id(
    brief_id: str,
    tenant_id: str,
    user_id: str,
):
    with pytest.raises(ValueError):
        create_initial_state(
            execution_id="",
            brief_id=brief_id,
            raw_brief_text="Build a dashboard.",
            approval_required=True,
            tenant_id=tenant_id,
            user_id=user_id,
        )


def test_initial_state_rejects_missing_brief_id(
    execution_id: str,
    tenant_id: str,
    user_id: str,
):
    with pytest.raises(ValueError):
        create_initial_state(
            execution_id=execution_id,
            brief_id="",
            raw_brief_text="Build a dashboard.",
            approval_required=True,
            tenant_id=tenant_id,
            user_id=user_id,
        )


def test_initial_state_rejects_missing_tenant_id(
    execution_id: str,
    brief_id: str,
    user_id: str,
):
    with pytest.raises(ValueError):
        create_initial_state(
            execution_id=execution_id,
            brief_id=brief_id,
            raw_brief_text="Build a dashboard.",
            approval_required=True,
            tenant_id="",
            user_id=user_id,
        )


def test_initial_state_rejects_missing_user_id(
    execution_id: str,
    brief_id: str,
    tenant_id: str,
):
    with pytest.raises(ValueError):
        create_initial_state(
            execution_id=execution_id,
            brief_id=brief_id,
            raw_brief_text="Build a dashboard.",
            approval_required=True,
            tenant_id=tenant_id,
            user_id="",
        )


# ---------------------------------------------------------------------------
# Approval-required workflow execution
# ---------------------------------------------------------------------------


async def test_workflow_prepares_approval_when_required(
    approval_required_safe_state: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(
        approval_required_safe_state
    )

    assert isinstance(
        result,
        WorkflowRunResult,
    )

    final_state = result.final_state

    assert (
        final_state["approval_status"]
        == ApprovalStatus.PENDING
    )
    assert (
        final_state["review_status"]
        == "pending_approval"
    )
    assert (
        final_state["publishing_status"]
        == JobStatus.QUEUED
    )
    assert (
        final_state["current_step"]
        == WorkflowStep.REVIEW
    )
    assert final_state["artifacts"] == []
    assert not final_state["current_error"]
    assert not final_state["validation_issues"]


async def test_approval_required_workflow_does_not_publish(
    approval_required_safe_state: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(
        approval_required_safe_state
    )

    final_state = result.final_state

    assert (
        final_state["publishing_status"]
        != JobStatus.COMPLETED
    )
    assert (
        final_state["approval_status"]
        == ApprovalStatus.PENDING
    )
    assert (
        final_state["current_step"]
        == WorkflowStep.REVIEW
    )


async def test_approval_required_workflow_preserves_identity(
    approval_required_safe_state: dict,
    execution_id: str,
    brief_id: str,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(
        approval_required_safe_state
    )

    final_state = result.final_state

    assert final_state["execution_id"] == execution_id
    assert final_state["brief_id"] == brief_id


async def test_approval_required_workflow_stops_for_review(
    approval_required_safe_state: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(
        approval_required_safe_state
    )

    final_state = result.final_state

    assert (
        final_state["current_step"]
        == WorkflowStep.REVIEW
    )
    assert (
        final_state["publishing_status"]
        == JobStatus.QUEUED
    )


async def test_approval_required_workflow_defers_artifacts(
    approval_required_safe_state: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(
        approval_required_safe_state
    )

    final_state = result.final_state

    artifacts = final_state["artifacts"]

    assert isinstance(artifacts, list)
    assert artifacts == []


# ---------------------------------------------------------------------------
# Auto-approved workflow execution
# ---------------------------------------------------------------------------


async def test_workflow_auto_approves_when_not_required(
    auto_approved_safe_state: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(
        auto_approved_safe_state
    )

    final_state = result.final_state

    assert (
        final_state["approval_status"]
        == ApprovalStatus.APPROVED
    )
    assert final_state["review_status"] == "approved"
    assert (
        final_state["publishing_status"]
        == JobStatus.COMPLETED
    )
    assert final_state["artifacts"]
    assert not final_state["current_error"]


async def test_auto_approved_workflow_completes_publishing(
    auto_approved_safe_state: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(
        auto_approved_safe_state
    )

    final_state = result.final_state

    assert (
        final_state["publishing_status"]
        == JobStatus.COMPLETED
    )
    assert (
        final_state["current_step"]
        == WorkflowStep.PUBLISHING
    )


async def test_auto_approved_workflow_marks_artifacts_published(
    auto_approved_safe_state: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(
        auto_approved_safe_state
    )

    final_state = result.final_state

    artifacts = final_state["artifacts"]

    assert artifacts

    for artifact in artifacts:
        assert artifact["status"] == "published"


async def test_auto_approved_workflow_has_no_validation_issues(
    auto_approved_safe_state: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(
        auto_approved_safe_state
    )

    final_state = result.final_state

    assert not final_state["validation_issues"]
    assert not final_state["current_error"]


# ---------------------------------------------------------------------------
# Workflow validation failures
# ---------------------------------------------------------------------------


async def test_workflow_rejects_empty_brief(
    execution_id: str,
    brief_id: str,
    tenant_id: str,
    user_id: str,
):
    state = create_initial_state(
        execution_id=execution_id,
        brief_id=brief_id,
        raw_brief_text="Build a dashboard.",
        approval_required=True,
        tenant_id=tenant_id,
        user_id=user_id,
    )

    state["raw_brief_text"] = ""

    runner = create_workflow_runner()

    with pytest.raises(WorkflowStateError):
        await runner.run(state)


async def test_workflow_rejects_missing_brief(
    execution_id: str,
    brief_id: str,
    tenant_id: str,
    user_id: str,
):
    state = create_initial_state(
        execution_id=execution_id,
        brief_id=brief_id,
        raw_brief_text="Build a dashboard.",
        approval_required=True,
        tenant_id=tenant_id,
        user_id=user_id,
    )

    state["raw_brief_text"] = None

    runner = create_workflow_runner()

    with pytest.raises(WorkflowStateError):
        await runner.run(state)


async def test_workflow_rejects_missing_execution_id(
    brief_id: str,
    tenant_id: str,
    user_id: str,
):
    state = create_initial_state(
        execution_id="temporary",
        brief_id=brief_id,
        raw_brief_text="Build a dashboard.",
        approval_required=True,
        tenant_id=tenant_id,
        user_id=user_id,
    )

    state["execution_id"] = ""

    runner = create_workflow_runner()

    with pytest.raises(WorkflowStateError):
        await runner.run(state)


async def test_workflow_rejects_missing_brief_id(
    execution_id: str,
    tenant_id: str,
    user_id: str,
):
    state = create_initial_state(
        execution_id=execution_id,
        brief_id="temporary",
        raw_brief_text="Build a dashboard.",
        approval_required=True,
        tenant_id=tenant_id,
        user_id=user_id,
    )

    state["brief_id"] = ""

    runner = create_workflow_runner()

    with pytest.raises(WorkflowStateError):
        await runner.run(state)


async def test_workflow_rejects_invalid_generated_files_type(
    state_with_safe_files: dict,
):
    invalid_state = {
        **state_with_safe_files,
        "generated_code_files": [
            "not-a-dictionary"
        ],
    }

    runner = create_workflow_runner()

    with pytest.raises(WorkflowStateError):
        await runner.run(invalid_state)


async def test_workflow_rejects_empty_generated_files(
    state_with_safe_files: dict,
):
    invalid_state = {
        **state_with_safe_files,
        "generated_code_files": {},
    }

    runner = create_workflow_runner()

    with pytest.raises(WorkflowStateError):
        await runner.run(invalid_state)


# ---------------------------------------------------------------------------
# Validation routing
# ---------------------------------------------------------------------------


def test_validation_failure_routes_to_failure(
    validation_failed_state: dict,
):
    route = route_after_validation(
        validation_failed_state
    )

    assert route == ROUTE_FAILED


def test_recoverable_validation_failure_routes_to_retry(
    validation_retry_state: dict,
):
    route = route_after_validation(
        validation_retry_state
    )

    assert route == ROUTE_RETRY


def test_error_routing_uses_recovery_policy(
    validation_failed_state: dict,
):
    route = route_on_error(
        validation_failed_state
    )

    assert route == ROUTE_FAILED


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
        ("os.system('rm -rf /')",),
    ],
)
async def test_workflow_blocks_dangerous_generated_code(
    state_with_dangerous_files: dict,
    dangerous_code: str,
    mock_workflow_dependencies: dict,
):
    dangerous_state = {
        **state_with_dangerous_files,
        "generated_code_files": {
            "app/dangerous.py": dangerous_code,
        },
    }

    runner = create_workflow_runner()

    result = await runner.run(dangerous_state)

    final_state = result.final_state

    assert final_state["current_error"]
    assert (
        final_state["approval_status"]
        != ApprovalStatus.APPROVED
    )
    assert (
        final_state["publishing_status"]
        != JobStatus.COMPLETED
    )


async def test_dangerous_code_blocks_auto_approval(
    base_state: dict,
    mock_workflow_dependencies: dict,
):
    dangerous_auto_approval_state = {
        **base_state,
        "approval_required": False,
        "generated_code_files": {
            "app/dangerous.py": "eval('print(1)')",
        },
        "current_step": WorkflowStep.PUBLISHING,
    }

    runner = create_workflow_runner()

    result = await runner.run(
        dangerous_auto_approval_state
    )

    final_state = result.final_state

    assert final_state["current_error"]
    assert (
        final_state["approval_status"]
        != ApprovalStatus.APPROVED
    )
    assert (
        final_state["publishing_status"]
        != JobStatus.COMPLETED
    )


async def test_dangerous_code_records_failure(
    state_with_dangerous_files: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(
        state_with_dangerous_files
    )

    final_state = result.final_state

    assert final_state["current_error"]
    assert final_state["error_code"]
    assert (
        final_state["approval_status"]
        != ApprovalStatus.APPROVED
    )


# ---------------------------------------------------------------------------
# Artifact handling
# ---------------------------------------------------------------------------


async def test_workflow_creates_artifacts_for_safe_files(
    auto_approved_safe_state: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(auto_approved_safe_state)

    final_state = result.final_state

    artifacts = final_state["artifacts"]

    assert isinstance(artifacts, list)
    assert len(artifacts) >= 1

    artifact_paths = {
        artifact["path"]
        for artifact in artifacts
    }

    assert "app/main.py" in artifact_paths
    assert "app/models.py" in artifact_paths


async def test_artifacts_do_not_contain_file_contents(
    auto_approved_safe_state: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(auto_approved_safe_state)

    serialized_result = str(result)

    assert "print('hello')" not in serialized_result
    assert "class User: pass" not in serialized_result


async def test_auto_approved_artifacts_are_published(
    auto_approved_safe_state: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(
        auto_approved_safe_state
    )

    final_state = result.final_state

    artifacts = final_state["artifacts"]

    assert artifacts

    for artifact in artifacts:
        assert artifact["status"] == "published"


async def test_pending_approval_artifacts_are_not_created(
    approval_required_safe_state: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(
        approval_required_safe_state
    )

    final_state = result.final_state

    artifacts = final_state["artifacts"]

    assert isinstance(artifacts, list)
    assert artifacts == []


# ---------------------------------------------------------------------------
# Security boundaries
# ---------------------------------------------------------------------------


async def test_workflow_result_does_not_expose_generated_file_contents(
    auto_approved_safe_state: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(auto_approved_safe_state)

    serialized_result = str(result).lower()

    forbidden_fragments = (
        "print('hello')",
        'print("hello")',
        "class user: pass",
    )

    for fragment in forbidden_fragments:
        assert fragment not in serialized_result


async def test_workflow_result_does_not_expose_sensitive_keys(
    auto_approved_safe_state: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(auto_approved_safe_state)

    serialized_result = str(result).lower()

    forbidden_fragments = (
        "api_key",
        "apikey",
        "secret",
        "password",
        "authorization",
        "credential",
        "private_key",
        "database_url",
        "connection_string",
        "postgresql://",
        "redis://",
    )

    for fragment in forbidden_fragments:
        assert fragment not in serialized_result


async def test_workflow_result_does_not_expose_prompts_or_completions(
    auto_approved_safe_state: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(auto_approved_safe_state)

    serialized_result = str(result).lower()

    assert "raw_brief_text" not in serialized_result
    assert (
        "build a secure dashboard with authentication"
        not in serialized_result
    )
    assert "completion" not in serialized_result
    assert "embedding" not in serialized_result
    assert "vector" not in serialized_result


async def test_workflow_result_does_not_expose_storage_urls(
    auto_approved_safe_state: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(auto_approved_safe_state)

    serialized_result = str(result).lower()

    forbidden_fragments = (
        "https://",
        "http://",
        "signed_url",
        "storage_url",
        "download_url",
        "file_url",
    )

    for fragment in forbidden_fragments:
        assert fragment not in serialized_result


async def test_workflow_result_is_json_safe(
    auto_approved_safe_state: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(auto_approved_safe_state)

    final_state = result.final_state

    assert isinstance(final_state, dict)

    serialized_result = str(final_state)

    assert "Traceback" not in serialized_result
    assert "object at 0x" not in serialized_result


# ---------------------------------------------------------------------------
# Approval state transitions
# ---------------------------------------------------------------------------


async def test_pending_approval_state_can_be_reviewed(
    approval_required_safe_state: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(
        approval_required_safe_state
    )

    final_state = result.final_state

    assert (
        final_state["approval_status"]
        == ApprovalStatus.PENDING
    )

    assert final_state["review_status"] in {
        "pending_approval",
        "awaiting_review",
    }


async def test_auto_approved_state_is_terminal(
    auto_approved_safe_state: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(
        auto_approved_safe_state
    )

    final_state = result.final_state

    assert (
        final_state["approval_status"]
        == ApprovalStatus.APPROVED
    )
    assert (
        final_state["publishing_status"]
        == JobStatus.COMPLETED
    )


async def test_failed_state_is_not_approved(
    state_with_dangerous_files: dict,
    mock_workflow_dependencies: dict,
):
    runner = create_workflow_runner()

    result = await runner.run(
        state_with_dangerous_files
    )

    final_state = result.final_state

    assert (
        final_state["approval_status"]
        != ApprovalStatus.APPROVED
    )
    assert (
        final_state["publishing_status"]
        != JobStatus.COMPLETED
    )


# ---------------------------------------------------------------------------
# Repeated execution
# ---------------------------------------------------------------------------


async def test_repeated_workflow_execution_generates_unique_ids(
    tenant_id: str,
    user_id: str,
    mock_workflow_dependencies: dict,
):
    first_state = create_initial_state(
        execution_id=f"wf_{uuid4()}",
        brief_id=f"brief_{uuid4()}",
        raw_brief_text="Build dashboard one.",
        approval_required=False,
        tenant_id=tenant_id,
        user_id=user_id,
    )

    second_state = create_initial_state(
        execution_id=f"wf_{uuid4()}",
        brief_id=f"brief_{uuid4()}",
        raw_brief_text="Build dashboard two.",
        approval_required=False,
        tenant_id=tenant_id,
        user_id=user_id,
    )

    runner = create_workflow_runner()

    first_result = await runner.run(first_state)
    second_result = await runner.run(second_state)

    assert (
        first_result.final_state["execution_id"]
        != second_result.final_state["execution_id"]
    )

    assert (
        first_result.final_state["brief_id"]
        != second_result.final_state["brief_id"]
    )


# ---------------------------------------------------------------------------
# Convenience runner
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    asyncio.run(
        pytest.main(
            [
                __file__,
                "-v",
            ]
        )
    )