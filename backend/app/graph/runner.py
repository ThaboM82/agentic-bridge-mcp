"""LangGraph workflow runner for AgenticBridge.

This module owns workflow execution orchestration: it validates initial state,
creates checkpoint-backed graph execution, applies workflow callbacks, records
telemetry, handles cancellation and pause requests, and maps execution outcomes
to a safe API response.

Security and reliability rules:
- Never log prompts, completions, generated code, document contents,
  embeddings, credentials, database URLs, API keys, or customer PII.
- Treat workflow state and external service responses as untrusted input.
- Use checkpoint thread IDs bound to the workflow execution ID.
- Enforce execution timeouts and bounded concurrency.
- Never expose internal stack traces, provider payloads, or raw state in errors.
- Human approval is required before publication when configured.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from langgraph.graph.state import CompiledStateGraph

from app.core.config import settings
from app.core.enums import JobStatus, WorkflowStep
from app.core.exceptions import (
    ConfigurationError,
    ExternalProviderError,
    ProviderTimeoutError,
    WorkflowStateError,
)
from app.core.logging_context import bind_workflow_context
from app.graph.callbacks import create_workflow_callbacks
from app.graph.recovery import classify_exception, prepare_cancellation
from app.graph.state import AgenticState, create_initial_state
from app.graph.telemetry import (
    emit_workflow_cancelled,
    emit_workflow_completed,
    emit_workflow_failed,
    emit_workflow_started,
)

logger = logging.getLogger("agentic_bridge.graph.runner")

MAX_CONCURRENT_EXECUTIONS = 100
MIN_EXECUTION_TIMEOUT_SECONDS = 30
MAX_EXECUTION_TIMEOUT_SECONDS = 7_200


def _prepare_state(state: AgenticState) -> AgenticState:
    """Validate and copy a caller-provided workflow state."""
    if not isinstance(state, dict):
        raise WorkflowStateError("Workflow state must be a dictionary.")

    execution_id = state.get("execution_id")
    brief_id = state.get("brief_id")
    raw_brief_text = state.get("raw_brief_text")

    if not isinstance(execution_id, (str, UUID)) or (
        isinstance(execution_id, str) and not execution_id.strip()
    ):
        raise WorkflowStateError("A valid workflow execution ID is required.")

    if not isinstance(brief_id, (str, UUID)) or (
        isinstance(brief_id, str) and not brief_id.strip()
    ):
        raise WorkflowStateError("A valid workflow brief ID is required.")

    if not isinstance(raw_brief_text, str) or not raw_brief_text.strip():
        raise WorkflowStateError("Workflow brief text is required.")

    generated_files = state.get("generated_code_files")

    if generated_files is not None and not isinstance(generated_files, dict):
        raise WorkflowStateError("Generated code files must be a dictionary.")

    # Initial workflows may have no generated files yet. Reject an empty
    # dictionary only when publication is already imminent.
    if generated_files == {} and state.get("current_step") == WorkflowStep.PUBLISHING:
        raise WorkflowStateError("Generated code files cannot be empty.")

    return {
        **state,
        "execution_id": str(execution_id),
        "brief_id": str(brief_id),
    }


@dataclass(frozen=True)
class WorkflowRunResult:
    """Safe workflow execution result returned to API and service layers."""

    execution_id: str
    status: JobStatus
    current_step: WorkflowStep | None
    review_status: str | None
    approval_required: bool
    error_code: str | None
    error_message: str | None
    recoverable_error: bool
    duration_ms: float
    token_usage: dict[str, int]
    estimated_cost_usd: float | None
    artifact_count: int
    citation_count: int
    requirement_count: int
    interrupt_pending: bool
    final_state: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable, API-safe result dictionary."""
        return {
            "execution_id": self.execution_id,
            "status": self.status.value,
            "current_step": self.current_step.value if self.current_step else None,
            "review_status": self.review_status,
            "approval_required": self.approval_required,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "recoverable_error": self.recoverable_error,
            "duration_ms": self.duration_ms,
            "token_usage": self.token_usage,
            "estimated_cost_usd": self.estimated_cost_usd,
            "artifact_count": self.artifact_count,
            "citation_count": self.citation_count,
            "requirement_count": self.requirement_count,
            "interrupt_pending": self.interrupt_pending,
        }

    def __str__(self) -> str:
        """Prevent internal workflow state from entering string output."""
        return str(self.to_dict())


class WorkflowRunner:
    """Execute a compiled LangGraph workflow with production safeguards."""

    def __init__(
        self,
        graph: CompiledStateGraph | Any,
        *,
        max_concurrent_executions: int | None = None,
        execution_timeout_seconds: int | None = None,
    ) -> None:
        if graph is None:
            raise ConfigurationError("A compiled LangGraph workflow is required.")

        configured_concurrency = (
            max_concurrent_executions or settings.WORKFLOW_MAX_CONCURRENT_EXECUTIONS
        )

        if not isinstance(configured_concurrency, int) or configured_concurrency < 1:
            raise ConfigurationError("Workflow concurrency must be a positive integer.")

        self._max_concurrent_executions = min(
            configured_concurrency,
            MAX_CONCURRENT_EXECUTIONS,
        )

        configured_timeout = (
            execution_timeout_seconds or settings.WORKFLOW_EXECUTION_TIMEOUT_SECONDS
        )

        if not isinstance(configured_timeout, int) or configured_timeout < MIN_EXECUTION_TIMEOUT_SECONDS:
            raise ConfigurationError("Workflow execution timeout is too low.")

        self._execution_timeout_seconds = min(
            configured_timeout,
            MAX_EXECUTION_TIMEOUT_SECONDS,
        )

        self._graph = graph
        self._semaphore = asyncio.Semaphore(self._max_concurrent_executions)

        logger.info(
            "workflow_runner_initialized max_concurrent_executions=%s execution_timeout_seconds=%s",
            self._max_concurrent_executions,
            self._execution_timeout_seconds,
        )

    async def run(
        self,
        state: AgenticState | None = None,
        *,
        execution_id: str | UUID | None = None,
        brief_id: str | UUID | None = None,
        raw_brief_text: str | None = None,
        tenant_id: str | UUID | None = None,
        user_id: str | UUID | None = None,
        request_id: str | UUID | None = None,
        correlation_id: str | UUID | None = None,
        workflow_name: str | None = None,
        workflow_version: str | None = "1.0.0",
        max_retries: int = 3,
        approval_required: bool = False,
        initial_state_overrides: dict[str, Any] | None = None,
    ) -> WorkflowRunResult:
        """Execute the workflow from an initial state."""
        started_at = time.perf_counter()

        if state is not None:
            initial_state = _prepare_state(state)
        else:
            if execution_id is None:
                raise WorkflowStateError("A workflow execution ID is required.")

            if brief_id is None:
                raise WorkflowStateError("A workflow brief ID is required.")

            if raw_brief_text is None:
                raise WorkflowStateError("Workflow brief text is required.")

            initial_state = create_initial_state(
                execution_id=str(execution_id),
                brief_id=str(brief_id),
                raw_brief_text=raw_brief_text,
                tenant_id=str(tenant_id) if tenant_id else None,
                user_id=str(user_id) if user_id else None,
                request_id=str(request_id) if request_id else None,
                correlation_id=str(correlation_id) if correlation_id else None,
                workflow_name=workflow_name,
                workflow_version=workflow_version,
                max_retries=max_retries,
                approval_required=approval_required,
            )

            if initial_state_overrides:
                initial_state = {**initial_state, **initial_state_overrides}

        normalized_execution_id = str(initial_state["execution_id"])
        normalized_brief_id = str(initial_state["brief_id"])
        normalized_tenant_id = initial_state.get("tenant_id")
        normalized_user_id = initial_state.get("user_id")
        workflow_name = initial_state.get("workflow_name")

        bind_workflow_context(
            normalized_execution_id,
            tenant_id=normalized_tenant_id,
            user_id=normalized_user_id,
        )

        try:
            emit_workflow_started(
                execution_id=normalized_execution_id,
                brief_id=normalized_brief_id,
                tenant_id=normalized_tenant_id,
                user_id=normalized_user_id,
                workflow_name=workflow_name,
                workflow_version=initial_state.get("workflow_version"),
            )

            async with self._semaphore:
                final_state = await self._execute_graph(
                    initial_state=initial_state,
                    execution_id=normalized_execution_id,
                    tenant_id=normalized_tenant_id,
                    user_id=normalized_user_id,
                    workflow_name=workflow_name,
                )

            duration_ms = (time.perf_counter() - started_at) * 1_000
            return self._build_result(final_state=final_state, duration_ms=duration_ms)

        except asyncio.TimeoutError:
            duration_ms = (time.perf_counter() - started_at) * 1_000

            logger.error(
                "workflow_execution_timeout execution_id=%s brief_id=%s timeout_seconds=%s duration_ms=%s",
                normalized_execution_id,
                normalized_brief_id,
                self._execution_timeout_seconds,
                round(duration_ms, 3),
            )

            emit_workflow_failed(
                execution_id=normalized_execution_id,
                brief_id=normalized_brief_id,
                tenant_id=normalized_tenant_id,
                user_id=normalized_user_id,
                workflow_name=workflow_name,
                error_code="workflow_timeout",
                error_step=None,
                recoverable=False,
            )

            raise WorkflowStateError(
                "Workflow execution exceeded the allowed time limit."
            ) from None

        except (ProviderTimeoutError, ExternalProviderError) as exc:
            duration_ms = (time.perf_counter() - started_at) * 1_000
            error_code, recoverable, safe_message = classify_exception(exc)

            logger.error(
                "workflow_execution_provider_failure execution_id=%s brief_id=%s error_code=%s duration_ms=%s",
                normalized_execution_id,
                normalized_brief_id,
                error_code,
                round(duration_ms, 3),
            )

            emit_workflow_failed(
                execution_id=normalized_execution_id,
                brief_id=normalized_brief_id,
                tenant_id=normalized_tenant_id,
                user_id=normalized_user_id,
                workflow_name=workflow_name,
                error_code=error_code,
                recoverable=recoverable,
            )

            raise ExternalProviderError(safe_message) from None

        except WorkflowStateError:
            duration_ms = (time.perf_counter() - started_at) * 1_000

            logger.warning(
                "workflow_execution_invalid_state execution_id=%s brief_id=%s duration_ms=%s",
                normalized_execution_id,
                normalized_brief_id,
                round(duration_ms, 3),
            )

            raise

        except Exception as exc:
            duration_ms = (time.perf_counter() - started_at) * 1_000
            error_code, recoverable, safe_message = classify_exception(exc)

            logger.exception(
                "workflow_execution_unexpected_failure execution_id=%s brief_id=%s error_code=%s duration_ms=%s",
                normalized_execution_id,
                normalized_brief_id,
                error_code,
                round(duration_ms, 3),
            )

            emit_workflow_failed(
                execution_id=normalized_execution_id,
                brief_id=normalized_brief_id,
                tenant_id=normalized_tenant_id,
                user_id=normalized_user_id,
                workflow_name=workflow_name,
                error_code=error_code,
                recoverable=recoverable,
            )

            raise WorkflowStateError(safe_message) from exc

    async def cancel(
        self,
        state: AgenticState,
        *,
        cancelled_by: str | UUID | None = None,
        reason: str | None = None,
    ) -> AgenticState:
        """Mark a workflow as cancellation-requested."""
        execution_id = str(state.get("execution_id") or "unknown-execution")
        brief_id = str(state.get("brief_id") or "unknown-brief")
        tenant_id = state.get("tenant_id")

        cancellation_updates = prepare_cancellation(
            state,
            cancelled_by=str(cancelled_by) if cancelled_by else None,
            reason=reason,
        )

        updated_state = {**state, **cancellation_updates}

        emit_workflow_cancelled(
            execution_id=execution_id,
            brief_id=brief_id,
            tenant_id=str(tenant_id) if tenant_id else None,
            user_id=str(cancelled_by) if cancelled_by else None,
            workflow_name=state.get("workflow_name"),
        )

        logger.warning(
            "workflow_cancellation_requested execution_id=%s brief_id=%s",
            execution_id,
            brief_id,
        )

        return updated_state

    async def _execute_graph(
        self,
        *,
        initial_state: AgenticState,
        execution_id: str,
        tenant_id: str | None,
        user_id: str | None,
        workflow_name: str | None,
    ) -> AgenticState:
        """Execute the compiled graph once; approval policy is node-enforced."""
        callbacks = create_workflow_callbacks(
            execution_id=execution_id,
            tenant_id=tenant_id,
        )

        runnable_config = {
            "configurable": {"thread_id": execution_id},
            "callbacks": callbacks,
            "tags": [
                f"execution:{execution_id}",
                f"tenant:{tenant_id}" if tenant_id else None,
                f"workflow:{workflow_name}" if workflow_name else None,
            ],
        }

        runnable_config["tags"] = [tag for tag in runnable_config["tags"] if tag]

        final_state = await asyncio.wait_for(
            self._graph.ainvoke(initial_state, config=runnable_config),
            timeout=self._execution_timeout_seconds,
        )

        if not isinstance(final_state, dict):
            raise WorkflowStateError("Workflow execution returned an invalid state.")

        # Workflow nodes maintain the canonical `workflow_status` field. The
        # public `status` field is synchronized here so API callers and tests
        # observe the same terminal outcome without exposing raw internal state.
        normalized_state = {
            **final_state,
            "status": final_state.get(
                "workflow_status",
                final_state.get("status", JobStatus.PENDING),
            ),
        }

        return normalized_state

    def _build_result(
        self,
        *,
        final_state: AgenticState,
        duration_ms: float,
    ) -> WorkflowRunResult:
        """Build a safe workflow result from final graph state."""
        execution_id = str(final_state.get("execution_id") or "unknown-execution")
        brief_id = str(final_state.get("brief_id") or "unknown-brief")
        tenant_id = final_state.get("tenant_id")
        user_id = final_state.get("user_id")
        workflow_name = final_state.get("workflow_name")

        workflow_status = final_state.get("workflow_status", JobStatus.FAILED)
        current_step = final_state.get("current_step")
        current_error = final_state.get("current_error")
        error_code = final_state.get("error_code")
        recoverable_error = bool(final_state.get("recoverable_error", False))

        token_usage = final_state.get("provider_token_usage", {})

        if not isinstance(token_usage, dict):
            token_usage = {}

        current_interrupt = final_state.get("current_interrupt")

        interrupt_pending = (
            isinstance(current_interrupt, dict)
            and current_interrupt.get("status") == "pending_review"
        )

        if workflow_status == JobStatus.COMPLETED:
            emit_workflow_completed(
                execution_id=execution_id,
                brief_id=brief_id,
                tenant_id=str(tenant_id) if tenant_id else None,
                user_id=str(user_id) if user_id else None,
                workflow_name=workflow_name,
                duration_ms=round(duration_ms, 3),
                token_usage=token_usage,
                estimated_cost_usd=final_state.get("estimated_cost_usd"),
            )

        elif workflow_status == JobStatus.CANCELLED:
            emit_workflow_cancelled(
                execution_id=execution_id,
                brief_id=brief_id,
                tenant_id=str(tenant_id) if tenant_id else None,
                user_id=str(user_id) if user_id else None,
                workflow_name=workflow_name,
                cancelled_by=final_state.get("cancelled_by"),
            )

        elif workflow_status == JobStatus.FAILED:
            emit_workflow_failed(
                execution_id=execution_id,
                brief_id=brief_id,
                tenant_id=str(tenant_id) if tenant_id else None,
                user_id=str(user_id) if user_id else None,
                workflow_name=workflow_name,
                error_code=error_code,
                error_step=(
                    final_state.get("error_step").value
                    if final_state.get("error_step")
                    else None
                ),
                recoverable=recoverable_error,
            )

        return WorkflowRunResult(
            execution_id=execution_id,
            status=workflow_status,
            current_step=current_step,
            review_status=final_state.get("review_status"),
            approval_required=bool(final_state.get("approval_required", False)),
            error_code=error_code,
            error_message=str(current_error) if current_error else None,
            recoverable_error=recoverable_error,
            duration_ms=round(duration_ms, 3),
            token_usage={
                key: int(value)
                for key, value in token_usage.items()
                if isinstance(value, (int, float))
            },
            estimated_cost_usd=final_state.get("estimated_cost_usd"),
            artifact_count=len(final_state.get("artifacts", [])),
            citation_count=len(final_state.get("citations", [])),
            requirement_count=len(final_state.get("extracted_requirements", [])),
            interrupt_pending=interrupt_pending,
            final_state=final_state,
        )


def create_workflow_runner(
    graph: CompiledStateGraph | Any | None = None,
    *,
    max_concurrent_executions: int | None = None,
    execution_timeout_seconds: int | None = None,
) -> WorkflowRunner:
    """Create a configured workflow runner."""
    if graph is None:
        from app.graph.workflow import app_workflow

        graph = app_workflow

    return WorkflowRunner(
        graph,
        max_concurrent_executions=max_concurrent_executions,
        execution_timeout_seconds=execution_timeout_seconds,
    )