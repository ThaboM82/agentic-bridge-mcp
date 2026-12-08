"""LangGraph workflow orchestrator for AgenticBridge MCP.

Connects workflow nodes through the shared routing contract, coordinates
recovery and retry dispatch, and marks terminal workflow outcomes.

Business nodes own providers, persistence, and domain validation. Routing,
recovery, and telemetry remain in their dedicated modules.

Approval and publication policy are enforced by their nodes. Static
breakpoints are intentionally disabled because they return pre-node state and
prevent approval, artifact, and publication updates.
"""

from __future__ import annotations


import asyncio
import logging
from datetime import UTC, datetime
from threading import Lock
from typing import Any, Callable


from langgraph.graph import END, StateGraph


from app.core.enums import ApprovalStatus, JobStatus, WorkflowStep
from app.core.exceptions import ValidationError, WorkflowStateError
from app.graph.checkpoints import _get_configured_backend, create_checkpointer
from app.graph.interrupts import create_interrupt_payload, request_human_review
from app.graph.nodes.approval_node import approval_node
from app.graph.nodes.code_generation_node import code_generation_node
from app.graph.nodes.design_node import design_analysis_node
from app.graph.nodes.ingestion_node import ingestion_node
from app.graph.nodes.publishing_node import publishing_node
from app.graph.nodes.requirements_node import requirements_node
from app.graph.nodes.retrieval_node import retrieval_node
from app.graph.nodes.validation_node import validation_node
from app.graph.recovery import (
    ERROR_CODE_INVALID_STATE,
    ERROR_CODE_REVIEW_CHANGES_REQUESTED,
    ERROR_CODE_UNEXPECTED,
    normalize_error_code,
    prepare_cancellation,
    prepare_retry,
    record_blocking_failure,
    sanitize_error_message,
    should_retry,
)
from app.graph.routing import (
    ROUTE_AWAITING_REVIEW,
    ROUTE_CANCELLED,
    ROUTE_COMPLETED,
    ROUTE_EXTRACT_REQUIREMENTS,
    ROUTE_FAILED,
    ROUTE_GENERATE_CODE,
    ROUTE_GENERATE_DESIGN,
    ROUTE_HUMAN_REVIEW,
    ROUTE_PAUSED,
    ROUTE_PUBLISH_ARTIFACTS,
    ROUTE_RETRIEVE_CONTEXT,
    ROUTE_RETRY,
    ROUTE_VALIDATE_OUTPUT,
    has_generated_files,
    is_pending_approval,
    route_after_design,
    route_after_generation,
    route_after_publication,
    route_after_requirements,
    route_after_retrieval,
    route_after_review,
    route_on_start,
)
from app.graph.state import AgenticState
from app.graph.telemetry import (
    emit_human_review_requested,
    emit_workflow_cancelled,
    emit_workflow_completed,
    emit_workflow_failed,
    emit_workflow_started,
)



logger = logging.getLogger("agentic_bridge.graph.workflow")



WORKFLOW_NAME = "agentic_bridge_generation_workflow"
WORKFLOW_VERSION = "1.0.0"



_RETRY_TARGETS = {
    WorkflowStep.RETRIEVAL: "retrieve_context",
    WorkflowStep.INGESTION: "ingest",
    WorkflowStep.REQUIREMENTS: "extract_requirements",
    WorkflowStep.DESIGN: "design_analysis",
    WorkflowStep.CODE_GENERATION: "generate_code",
    WorkflowStep.VALIDATION: "validate_output",
    WorkflowStep.PUBLISHING: "publish",
}



def _now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()



def _require_state(state: AgenticState) -> None:
    """Require a dictionary workflow state."""
    if not isinstance(state, dict):
        raise WorkflowStateError(
            "Workflow state must be a dictionary."
        )



def _step(value: Any) -> WorkflowStep | None:
    """Normalize a workflow-step value without raising."""
    try:
        return WorkflowStep(value)
    except (TypeError, ValueError):
        return None



def _cancel_requested(state: AgenticState) -> bool:
    """Return whether workflow cancellation was requested or completed."""
    value = state.get("cancel_requested")


    requested = (
        value is True
        or (
            isinstance(value, str)
            and value.strip().lower() in {"true", "1", "yes", "y"}
        )
        or (
            isinstance(value, int)
            and not isinstance(value, bool)
            and value > 0
        )
    )


    return (
        requested
        or state.get("workflow_status") == JobStatus.CANCELLED
    )



def _safe_error_code(value: Any) -> str:
    """Return a safe, normalized workflow error code."""
    return normalize_error_code(value)



def _artifact_count(state: AgenticState) -> int:
    """Return the number of tracked workflow artifacts."""
    artifacts = state.get("artifacts")


    if isinstance(artifacts, (list, tuple, dict)):
        return len(artifacts)


    return 0



def _emit(
    function: Callable[..., Any],
    **fields: Any,
) -> None:
    """Emit telemetry without allowing a telemetry failure to fail the graph."""
    try:
        function(**fields)
    except Exception:
        logger.warning("workflow_telemetry_failed")



def _failure_update(
    state: AgenticState,
    *,
    code: str = ERROR_CODE_INVALID_STATE,
) -> dict[str, Any]:
    """Build a safe workflow-coordination failure update."""
    updates = record_blocking_failure(
        state,
        message="Workflow coordination failed.",
        error_step=_step(state.get("current_step")),
        error_code=code,
    )


    return {
        **updates,
        "current_step": WorkflowStep.ERROR,
    }



def route_workflow_start(state: AgenticState) -> str:
    """Resume an approval-held workflow at its validation boundary."""


    route = route_on_start(state)


    if (
        route == ROUTE_AWAITING_REVIEW
        and is_pending_approval(state)
        and has_generated_files(state)
    ):
        return "validate_output"


    return route



def route_after_ingestion(state: AgenticState) -> str:
    """Route ingestion errors before extracted requirements."""
    if (
        state.get("current_error")
        or state.get("error_code")
        or state.get("recoverable_error")
    ):
        return "handle_error"


    requirements = state.get("extracted_requirements")


    if isinstance(requirements, (list, tuple)) and requirements:
        return "extract_requirements"


    return "handle_error"



def route_after_validation(state: AgenticState) -> str:
    """Route successful validation to the review boundary."""
    if (
        state.get("current_error")
        or state.get("error_code")
        or state.get("recoverable_error")
    ):
        return "handle_error"


    outcome = state.get("validation_outcome")


    if outcome in {"passed", "warning"}:
        return "review"


    return "handle_error"



def route_after_approval(state: AgenticState) -> str:
    """Publish only after explicit approval."""
    if state.get("approval_status") == ApprovalStatus.APPROVED:
        return "publish"


    return "handle_error"



def route_after_error(state: AgenticState) -> str:
    """Route recoverable errors through the retry policy."""
    if _cancel_requested(state):
        return END


    status = state.get("workflow_status")


    if status in {JobStatus.COMPLETED, JobStatus.CANCELLED}:
        return END


    if not state.get("recoverable_error") or not state.get("current_error"):
        return END


    try:
        retry_count = int(state.get("retry_count") or 0)
        max_retries = int(state.get("max_retries") or 0)
    except (TypeError, ValueError):
        return END


    if retry_count >= max_retries:
        return END


    return "retry"



async def begin_workflow_node(
    state: AgenticState,
) -> dict[str, Any]:
    """Initialize only a valid, startable execution."""
    _require_state(state)


    if route_workflow_start(state) != ROUTE_RETRIEVE_CONTEXT:
        return {
            "workflow_status": state.get(
                "workflow_status",
                JobStatus.PENDING,
            ),
        }


    timestamp = state.get("started_at")


    if not isinstance(timestamp, str) or not timestamp:
        timestamp = _now_iso()


    _emit(
        emit_workflow_started,
        execution_id=state.get("execution_id"),
        brief_id=state.get("brief_id"),
        tenant_id=state.get("tenant_id"),
        user_id=state.get("user_id"),
        workflow_name=state.get("workflow_name") or WORKFLOW_NAME,
        workflow_version=state.get("workflow_version") or WORKFLOW_VERSION,
    )


    return {
        "workflow_status": JobStatus.PROCESSING,
        "current_step": WorkflowStep.INITIALIZED,
        "started_at": timestamp,
        "execution_logs": [
            "INFO: Workflow execution started."
        ],
    }



async def cancellation_node(
    state: AgenticState,
) -> dict[str, Any]:
    """Apply a safe cancellation outcome."""
    _require_state(state)


    updates = prepare_cancellation(
        state,
        cancelled_by=state.get("cancelled_by"),
    )


    _emit(
        emit_workflow_cancelled,
        execution_id=state.get("execution_id"),
        brief_id=state.get("brief_id"),
        tenant_id=state.get("tenant_id"),
        user_id=state.get("cancelled_by"),
        workflow_name=state.get("workflow_name") or WORKFLOW_NAME,
        cancelled_by=state.get("cancelled_by"),
    )


    return {
        **updates,
        "current_step": WorkflowStep.CANCELLED,
        "completed_at": updates["cancelled_at"],
    }



async def pause_node(
    state: AgenticState,
) -> dict[str, Any]:
    """Prepare an explicitly authorized pause boundary."""
    _require_state(state)


    if _cancel_requested(state):
        return {}


    return {
        "pause_requested": True,
        "execution_logs": [
            "INFO: Workflow execution paused."
        ],
    }



async def resume_node(
    state: AgenticState,
) -> dict[str, Any]:
    """Clear an authorized pause without resetting the current stage."""
    _require_state(state)


    if _cancel_requested(state):
        return {}


    return {
        "pause_requested": False,
        "execution_logs": [
            "INFO: Workflow execution resumed."
        ],
    }



async def review_node(
    state: AgenticState,
) -> dict[str, Any]:
    """Create review state once before the approval boundary."""
    _require_state(state)


    if _cancel_requested(state):
        return {}


    if not state.get("approval_required", False):
        return {
            "approval_required": False,
            "approval_status": ApprovalStatus.APPROVED,
            "review_status": "approved",
            "current_step": WorkflowStep.REVIEW,
            "current_error": None,
            "error_step": None,
            "error_code": None,
            "error_occurred_at": None,
            "recoverable_error": False,
            "execution_logs": [
                "INFO: Workflow automatically approved for publication."
            ],
        }


    current = state.get("current_interrupt")


    if (
        isinstance(current, dict)
        and current.get("status") == "pending_review"
    ):
        return {}


    artifacts = _artifact_count(state)


    payload = create_interrupt_payload(
        interrupt_type="human_review",
        reason="Workflow output requires human review.",
        execution_id=state.get("execution_id"),
        workflow_step=WorkflowStep.REVIEW.value,
        metadata={"artifact_count": artifacts},
    )


    updates = request_human_review(
        state,
        reason="Workflow output requires human review.",
        interrupt_type="human_review",
        workflow_step=WorkflowStep.REVIEW.value,
        metadata={"artifact_count": artifacts},
    )


    _emit(
        emit_human_review_requested,
        execution_id=state.get("execution_id"),
        reason="Workflow output requires human review.",
        workflow_step=WorkflowStep.REVIEW.value,
        tenant_id=state.get("tenant_id"),
        interrupt_id=payload.get("interrupt_id"),
    )


    return {
        **updates,
        "current_step": WorkflowStep.REVIEW,
        "current_interrupt": payload,
    }



async def retry_node(
    state: AgenticState,
) -> dict[str, Any]:
    """Prepare retry updates and retain the dispatch stage."""
    _require_state(state)


    if _cancel_requested(state):
        return {}


    target_step = _step(
        state.get("error_step") or state.get("current_step")
    )


    if target_step == WorkflowStep.REVIEW:
        target_step = WorkflowStep.CODE_GENERATION


    if target_step not in _RETRY_TARGETS:
        return _failure_update(state)


    if not should_retry(state):
        return _failure_update(state)


    try:
        updates = prepare_retry(
            state,
            error_step=target_step,
            error_code=state.get("error_code"),
        )
    except ValidationError:
        return _failure_update(state)


    delay = updates["retry_backoff_seconds"]


    if delay > 0:
        await asyncio.sleep(delay)


    return {
        **updates,
        "current_step": target_step,
    }



async def error_handler_node(
    state: AgenticState,
) -> dict[str, Any]:
    """Mark failure without retaining arbitrary error text."""
    _require_state(state)


    code = _safe_error_code(state.get("error_code"))
    error_step = _step(state.get("error_step"))


    _emit(
        emit_workflow_failed,
        execution_id=state.get("execution_id"),
        brief_id=state.get("brief_id"),
        tenant_id=state.get("tenant_id"),
        user_id=state.get("user_id"),
        workflow_name=state.get("workflow_name") or WORKFLOW_NAME,
        error_code=code,
        error_step=error_step.value if error_step else None,
        recoverable=False,
    )


    return {
        "workflow_status": JobStatus.FAILED,
        "current_step": WorkflowStep.ERROR,
        "current_error": sanitize_error_message(
            state.get("current_error")
        ),
        "error_code": code,
        "error_step": error_step,
        "recoverable_error": False,
        "completed_at": _now_iso(),
        "execution_logs": [
            "ERROR: Workflow execution failed safely."
        ],
    }



async def complete_workflow_node(
    state: AgenticState,
) -> dict[str, Any]:
    """Mark an execution complete."""
    _require_state(state)


    _emit(
        emit_workflow_completed,
        execution_id=state.get("execution_id"),
        brief_id=state.get("brief_id"),
        tenant_id=state.get("tenant_id"),
        user_id=state.get("user_id"),
        workflow_name=state.get("workflow_name") or WORKFLOW_NAME,
        duration_ms=state.get("duration_ms"),
        token_usage=state.get("provider_token_usage"),
        estimated_cost_usd=state.get("estimated_cost_usd"),
    )


    completed_at = state.get("publishing_completed_at")


    if not isinstance(completed_at, str) or not completed_at:
        completed_at = _now_iso()


    current_step = state.get("current_step")


    if current_step != WorkflowStep.PUBLISHING:
        current_step = WorkflowStep.COMPLETED


    return {
        "workflow_status": JobStatus.COMPLETED,
        "current_step": current_step,
        "completed_at": completed_at,
        "current_error": None,
        "error_step": None,
        "error_code": None,
        "error_occurred_at": None,
        "recoverable_error": False,
        "execution_logs": [
            "INFO: Workflow execution completed successfully."
        ],
    }



def _route_retry_target(
    state: AgenticState,
) -> str:
    """Return the retry destination for the current workflow step."""
    if _cancel_requested(state):
        return "cancelled"


    if state.get("workflow_status") == JobStatus.FAILED:
        return "handle_error"


    step = _step(state.get("current_step"))


    return _RETRY_TARGETS.get(step, "handle_error")



def build_workflow(
    *,
    checkpointer: Any | None = None,
    interrupt_before_review: bool = True,
) -> Any:
    """Build and compile the workflow using node-enforced approval policy."""
    if checkpointer is None:
        raise WorkflowStateError(
            "An initialized workflow checkpointer is required."
        )


    if not callable(
        getattr(checkpointer, "get_next_version", None)
    ):
        raise WorkflowStateError(
            "checkpointer must be an initialized checkpoint saver. "
            "Enter checkpoint context managers in application lifespan."
        )


    workflow = StateGraph(AgenticState)


    workflow.add_node("begin", begin_workflow_node)
    workflow.add_node("retrieve_context", retrieval_node)
    workflow.add_node("ingest", ingestion_node)
    workflow.add_node("extract_requirements", requirements_node)
    workflow.add_node("design_analysis", design_analysis_node)
    workflow.add_node("generate_code", code_generation_node)
    workflow.add_node("validate_output", validation_node)
    workflow.add_node("approval", approval_node)
    workflow.add_node("review", review_node)
    workflow.add_node("publish", publishing_node)
    workflow.add_node("retry", retry_node)
    workflow.add_node("pause", pause_node)
    workflow.add_node("resume", resume_node)
    workflow.add_node("complete", complete_workflow_node)
    workflow.add_node("cancelled", cancellation_node)
    workflow.add_node("handle_error", error_handler_node)


    workflow.set_entry_point("begin")


    normal_destinations = {
        ROUTE_RETRIEVE_CONTEXT: "retrieve_context",
        ROUTE_EXTRACT_REQUIREMENTS: "extract_requirements",
        ROUTE_GENERATE_DESIGN: "design_analysis",
        ROUTE_GENERATE_CODE: "generate_code",
        ROUTE_VALIDATE_OUTPUT: "validate_output",
        ROUTE_HUMAN_REVIEW: "review",
        ROUTE_PUBLISH_ARTIFACTS: "approval",
        ROUTE_RETRY: "retry",
        ROUTE_FAILED: "handle_error",
        ROUTE_COMPLETED: "complete",
        ROUTE_CANCELLED: "cancelled",
        ROUTE_PAUSED: "pause",
        ROUTE_AWAITING_REVIEW: END,
        "retrieve_context": "retrieve_context",
        "extract_requirements": "extract_requirements",
        "design_analysis": "design_analysis",
        "generate_code": "generate_code",
        "validate_output": "validate_output",
        "approval": "approval",
        "publish_artifacts": "approval",
        "publish": "publish",
        "review": "review",
        "retry": "retry",
        "handle_error": "handle_error",
        "complete": "complete",
        "cancelled": "cancelled",
        "pause": "pause",
    }


    boundaries = (
        ("begin", route_workflow_start),
        ("retrieve_context", route_after_retrieval),
        ("ingest", route_after_ingestion),
        ("extract_requirements", route_after_requirements),
        ("design_analysis", route_after_design),
        ("generate_code", route_after_generation),
        ("validate_output", route_after_validation),
    )


    for node_name, router in boundaries:
        workflow.add_conditional_edges(
            node_name,
            router,
            normal_destinations,
        )


    workflow.add_edge("approval", "publish")


    review_destinations = {
        **normal_destinations,
        ROUTE_AWAITING_REVIEW: END,
        "approval": "approval",
    }


    workflow.add_conditional_edges(
        "review",
        route_after_review,
        review_destinations,
    )


    publication_destinations = {
        **normal_destinations,
        ROUTE_AWAITING_REVIEW: END,
        "approval": END,
    }


    workflow.add_conditional_edges(
        "publish",
        route_after_publication,
        publication_destinations,
    )


    retry_destinations = {
        target: target
        for target in _RETRY_TARGETS.values()
    }


    retry_destinations.update(
        {
            "cancelled": "cancelled",
            "handle_error": "handle_error",
            "retrieve_context": "retrieve_context",
            "ingest": "ingest",
            "extract_requirements": "extract_requirements",
            "design_analysis": "design_analysis",
            "generate_code": "generate_code",
            "validate_output": "validate_output",
            "approval": "approval",
            "publish": "publish",
        }
    )


    workflow.add_conditional_edges(
        "retry",
        _route_retry_target,
        retry_destinations,
    )


    workflow.add_conditional_edges(
        "resume",
        _route_retry_target,
        retry_destinations,
    )


    workflow.add_edge("pause", "resume")


    workflow.add_edge("complete", END)
    workflow.add_edge("cancelled", END)
    workflow.add_edge("handle_error", END)


    compile_kwargs = {
        "checkpointer": checkpointer,
        "interrupt_before": [],
    }


    try:
        return workflow.compile(**compile_kwargs)
    except Exception as exc:
        logger.error("workflow_graph_build_failed")
        raise WorkflowStateError(
            "The workflow graph could not be built."
        ) from exc



def create_default_checkpointer() -> Any:
    """Create the configured saver without silently disabling persistence."""
    try:
        checkpointer = create_checkpointer(
            backend=_get_configured_backend(),
        )
    except Exception as exc:
        logger.error("workflow_checkpointer_unavailable")
        raise WorkflowStateError(
            "The workflow checkpointer could not be initialized."
        ) from exc

    if checkpointer is None:
        raise WorkflowStateError(
            "A workflow checkpointer is required."
        )

    return checkpointer



class _LazyWorkflowApp:
    """Lazily construct and cache the default workflow application."""


    def __init__(self) -> None:
        self._instance: Any | None = None
        self._lock = Lock()


    def _get_instance(self) -> Any:
        with self._lock:
            if self._instance is None:
                self._instance = build_workflow(
                    checkpointer=create_default_checkpointer(),
                )


        return self._instance


    def __getattr__(self, name: Any) -> Any:
        return getattr(self._get_instance(), name)



workflow_app = _LazyWorkflowApp()
app_workflow = workflow_app



__all__ = [
    "WORKFLOW_NAME",
    "WORKFLOW_VERSION",
    "app_workflow",
    "workflow_app",
    "build_workflow",
    "create_default_checkpointer",
    "begin_workflow_node",
    "cancellation_node",
    "pause_node",
    "resume_node",
    "review_node",
    "retry_node",
    "error_handler_node",
    "complete_workflow_node",
    "route_after_ingestion",
    "route_after_validation",
    "route_after_approval",
    "route_after_error",
    "route_workflow_start",
    "END",
]