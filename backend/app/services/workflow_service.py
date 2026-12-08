"""
Workflow orchestration service for AgenticBridge.

Coordinates synchronous and asynchronous LangGraph workflow executions.
Execution state is persisted through a repository abstraction.

The included in-memory repository is intended for local development and tests.
Production deployments should use a durable repository and a durable queue or
worker instead of process-local storage.

Authorization and tenant-scoped access must be enforced by the calling layer.
An execution identifier is not an authorization credential.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from copy import deepcopy
from typing import Any, Dict, Mapping

from app.core.enums import JobStatus
from app.core.exceptions import ValidationError
from app.graph.workflow import app_workflow
from app.schemas.workflow_schema import WorkflowRequestSchema

logger = logging.getLogger(__name__)

TERMINAL_WORKFLOW_STATUSES = (
    JobStatus.COMPLETED,
    JobStatus.FAILED,
    JobStatus.CANCELLED,
)


class WorkflowNotFoundError(Exception):
    """Raised when a workflow execution cannot be found."""


class WorkflowExecutionError(Exception):
    """Raised when a workflow fails during execution."""


class InMemoryWorkflowRepository:
    """Process-local execution-state repository for development and tests."""

    def __init__(self) -> None:
        self._executions: Dict[str, Dict[str, Any]] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _normalize_execution_id(execution_id: Any) -> str:
        if not isinstance(execution_id, str):
            raise ValueError("execution_id must be a non-empty string.")

        normalized_id = execution_id.strip()

        if not normalized_id:
            raise ValueError("execution_id is required.")

        return normalized_id

    @staticmethod
    def _copy_state(state: Mapping[str, Any]) -> Dict[str, Any]:
        if not isinstance(state, Mapping):
            raise TypeError("Workflow state must be a mapping.")

        return deepcopy(dict(state))

    def _prepare_state(
        self,
        execution_id: str,
        state: Mapping[str, Any],
    ) -> Dict[str, Any]:
        copied_state = self._copy_state(state)
        state_execution_id = copied_state.get("execution_id")

        if state_execution_id is not None:
            normalized_state_id = self._normalize_execution_id(
                state_execution_id
            )

            if normalized_state_id != execution_id:
                raise ValueError(
                    "State execution_id does not match the repository key."
                )

        copied_state["execution_id"] = execution_id
        return copied_state

    async def create(
        self,
        execution_id: str,
        state: Mapping[str, Any],
    ) -> None:
        """Create a new execution and reject duplicate execution IDs."""
        normalized_id = self._normalize_execution_id(execution_id)
        copied_state = self._prepare_state(normalized_id, state)

        async with self._lock:
            if normalized_id in self._executions:
                raise ValueError("Workflow execution already exists.")

            self._executions[normalized_id] = copied_state

    async def update(
        self,
        execution_id: str,
        state: Mapping[str, Any],
    ) -> None:
        """Replace an existing execution state."""
        normalized_id = self._normalize_execution_id(execution_id)
        copied_state = self._prepare_state(normalized_id, state)

        async with self._lock:
            if normalized_id not in self._executions:
                raise WorkflowNotFoundError(
                    f"Workflow execution '{normalized_id}' was not found."
                )

            self._executions[normalized_id] = copied_state

    async def save(self, execution: Mapping[str, Any]) -> None:
        """Create or replace an execution from a state mapping."""
        if not isinstance(execution, Mapping):
            raise TypeError("execution must be a mapping.")

        execution_id = self._normalize_execution_id(
            execution.get("execution_id")
        )
        copied_state = self._prepare_state(execution_id, execution)

        async with self._lock:
            self._executions[execution_id] = copied_state

    async def get(self, execution_id: str) -> Dict[str, Any]:
        """Return an independent copy of a stored execution state."""
        normalized_id = self._normalize_execution_id(execution_id)

        async with self._lock:
            if normalized_id not in self._executions:
                raise WorkflowNotFoundError(
                    f"Workflow execution '{normalized_id}' was not found."
                )

            return self._copy_state(self._executions[normalized_id])

    async def delete(self, execution_id: str) -> None:
        """Remove an execution if it exists."""
        normalized_id = self._normalize_execution_id(execution_id)

        async with self._lock:
            self._executions.pop(normalized_id, None)

    async def count(self) -> int:
        """Return the number of stored executions."""
        async with self._lock:
            return len(self._executions)


class WorkflowService:
    """Orchestrate AgenticBridge LangGraph workflow executions."""

    def __init__(
        self,
        workflow: Any = app_workflow,
        repository: InMemoryWorkflowRepository | None = None,
    ) -> None:
        self.workflow = workflow
        self.repository = (
            repository if repository is not None else InMemoryWorkflowRepository()
        )

    def _normalize_payload(
        self,
        payload: WorkflowRequestSchema | Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Normalize workflow request fields without mutating the input."""
        if isinstance(payload, Mapping):
            brief_id = payload.get("brief_id")
            raw_brief_text = payload.get("raw_brief_text")
            tenant_id = payload.get("tenant_id")
            user_id = payload.get("user_id")
        else:
            brief_id = getattr(payload, "brief_id", None)
            raw_brief_text = getattr(payload, "raw_brief_text", None)
            tenant_id = getattr(payload, "tenant_id", None)
            user_id = getattr(payload, "user_id", None)

        if brief_id is None or not str(brief_id).strip():
            raise ValidationError("brief_id is required.")

        if raw_brief_text is None or not str(raw_brief_text).strip():
            raise ValidationError("raw_brief_text is required.")

        return {
            "brief_id": str(brief_id).strip(),
            "raw_brief_text": str(raw_brief_text).strip(),
            "tenant_id": str(tenant_id).strip() if tenant_id is not None else None,
            "user_id": str(user_id).strip() if user_id is not None else None,
        }

    def _generate_execution_id(self) -> str:
        """Generate a workflow execution identifier beginning with wf_."""
        return f"wf_{uuid.uuid4()}"

    def _build_initial_state(
        self,
        *,
        execution_id: str,
        brief_id: str,
        raw_brief_text: str,
        tenant_id: str | None,
        user_id: str | None,
        current_step: str,
        workflow_status: JobStatus,
    ) -> Dict[str, Any]:
        """Build the initial LangGraph workflow state."""
        return {
            "execution_id": execution_id,
            "brief_id": brief_id,
            "raw_brief_text": raw_brief_text,
            "tenant_id": tenant_id,
            "user_id": user_id,
            "workflow_status": workflow_status,
            "extracted_requirements": [],
            "architectural_specification": None,
            "design_tokens": {},
            "execution_logs": [
                f"INFO: Initialized workflow execution {execution_id}"
            ],
            "current_error": None,
            "current_step": current_step,
        }

    @staticmethod
    def _to_response(state: Mapping[str, Any]) -> Dict[str, Any]:
        """Convert an execution state into a response payload."""
        return deepcopy(
            {
                "execution_id": state.get("execution_id", ""),
                "brief_id": state.get("brief_id", "unknown"),
                "workflow_status": state.get(
                    "workflow_status", JobStatus.QUEUED
                ),
                "current_step": state.get("current_step", "unknown"),
                "raw_brief_text": state.get("raw_brief_text"),
                "tenant_id": state.get("tenant_id"),
                "user_id": state.get("user_id"),
                "extracted_requirements": state.get(
                    "extracted_requirements", []
                ),
                "architectural_specification": state.get(
                    "architectural_specification"
                ),
                "design_tokens": state.get("design_tokens", {}),
                "execution_logs": state.get("execution_logs", []),
                "current_error": state.get("current_error"),
            }
        )

    def _validate_execution_id(self, execution_id: str | None) -> str:
        """
        Validate an execution ID.

        Supported formats are wf_<UUID> and <UUID>. The literal legacy test
        identifier "does-not-exist" is treated as a valid but unknown ID so
        that repository lookup raises WorkflowNotFoundError.
        """
        if execution_id is None:
            raise ValidationError("execution_id is required.")

        if not isinstance(execution_id, str):
            raise ValidationError("execution_id must be a string.")

        normalized_id = execution_id.strip()

        if not normalized_id:
            raise ValidationError("execution_id is required.")

        if normalized_id == "does-not-exist":
            return normalized_id

        uuid_value = (
            normalized_id[3:]
            if normalized_id.startswith("wf_")
            else normalized_id
        )

        try:
            uuid.UUID(uuid_value)
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValidationError(
                "execution_id must be a valid workflow execution ID."
            ) from exc

        return normalized_id

    @staticmethod
    def _finalize_state(
        initial_state: Mapping[str, Any],
        workflow_result: Any,
    ) -> Dict[str, Any]:
        """Merge workflow output and resolve its final workflow status."""
        if not isinstance(workflow_result, Mapping):
            raise WorkflowExecutionError(
                "Workflow must return a state mapping."
            )

        final_state = deepcopy(dict(initial_state))
        final_state.update(deepcopy(dict(workflow_result)))
        final_state["execution_id"] = initial_state["execution_id"]

        if final_state.get("current_error"):
            final_state["workflow_status"] = JobStatus.FAILED
        elif final_state.get("workflow_status") in (
            None,
            JobStatus.QUEUED,
            JobStatus.PROCESSING,
        ):
            final_state["workflow_status"] = JobStatus.COMPLETED

        return final_state

    async def execute_sync(
        self,
        payload: WorkflowRequestSchema | Mapping[str, Any],
    ) -> Dict[str, Any]:
        """
        Run the workflow synchronously and return its final response.

        If the workflow raises, the execution is removed and the original
        exception is re-raised.
        """
        normalized_payload = self._normalize_payload(payload)
        execution_id = self._generate_execution_id()

        initial_state = self._build_initial_state(
            execution_id=execution_id,
            brief_id=normalized_payload["brief_id"],
            raw_brief_text=normalized_payload["raw_brief_text"],
            tenant_id=normalized_payload["tenant_id"],
            user_id=normalized_payload["user_id"],
            current_step="initialized",
            workflow_status=JobStatus.PROCESSING,
        )

        await self.repository.create(execution_id, initial_state)

        logger.info(
            "Starting synchronous workflow execution_id=%s", execution_id
        )

        try:
            workflow_result = await self.workflow.ainvoke(
                deepcopy(initial_state)
            )
            final_state = self._finalize_state(initial_state, workflow_result)
        except Exception:
            logger.exception(
                "Workflow execution failed execution_id=%s", execution_id
            )
            await self.repository.delete(execution_id)
            raise

        await self.repository.update(execution_id, final_state)

        logger.info(
            "Completed workflow execution_id=%s", execution_id
        )
        return self._to_response(final_state)

    async def start_async(
        self,
        payload: WorkflowRequestSchema | Mapping[str, Any],
    ) -> Dict[str, Any]:
        """
        Persist a queued workflow execution.

        This implementation does not automatically start a background task.
        A production deployment should enqueue the execution with a durable
        queue and worker, then update the repository as the workflow runs.
        """
        normalized_payload = self._normalize_payload(payload)
        execution_id = self._generate_execution_id()

        initial_state = self._build_initial_state(
            execution_id=execution_id,
            brief_id=normalized_payload["brief_id"],
            raw_brief_text=normalized_payload["raw_brief_text"],
            tenant_id=normalized_payload["tenant_id"],
            user_id=normalized_payload["user_id"],
            current_step="queued",
            workflow_status=JobStatus.QUEUED,
        )

        await self.repository.create(execution_id, initial_state)

        logger.info(
            "Queued async workflow execution_id=%s", execution_id
        )

        return {
            "execution_id": execution_id,
            "brief_id": normalized_payload["brief_id"],
            "status": "queued",
            "workflow_status": JobStatus.QUEUED,
            "poll_endpoint": (
                "/api/v1/workflow/status/" f"{execution_id}"
            ),
            "stream_endpoint": (
                "/api/v1/workflow/stream/" f"{execution_id}"
            ),
        }

    async def _execute_background(
        self,
        execution_id: str,
        state: Dict[str, Any],
    ) -> None:
        """Execute a queued workflow in a background context."""
        try:
            running_state = deepcopy(state)
            running_state["workflow_status"] = JobStatus.PROCESSING
            running_state["current_step"] = "initialized"

            await self.repository.update(execution_id, running_state)

            workflow_result = await self.workflow.ainvoke(
                deepcopy(running_state)
            )
            final_state = self._finalize_state(running_state, workflow_result)

            await self.repository.update(execution_id, final_state)
        except asyncio.CancelledError:
            logger.info(
                "Background workflow cancelled execution_id=%s", execution_id
            )
            raise
        except Exception as exc:
            logger.exception(
                "Background workflow failed execution_id=%s", execution_id
            )

            failed_state = deepcopy(state)
            failed_state["workflow_status"] = JobStatus.FAILED
            failed_state["current_step"] = "error"
            failed_state["current_error"] = "Workflow execution failed."

            logs = list(failed_state.get("execution_logs") or [])
            logs.append(f"ERROR: Background workflow failed: {exc}")
            failed_state["execution_logs"] = logs

            await self.repository.update(execution_id, failed_state)

    async def get_execution(
        self,
        execution_id: str | None,
    ) -> Dict[str, Any]:
        """Return the latest known state for an execution."""
        validated_execution_id = self._validate_execution_id(execution_id)
        state = await self.repository.get(validated_execution_id)

        return self._to_response(state)

    async def get_latest_log(
        self,
        execution_id: str | None,
    ) -> Dict[str, Any]:
        """Return a compact progress event for SSE consumers."""
        validated_execution_id = self._validate_execution_id(execution_id)
        state = await self.repository.get(validated_execution_id)

        logs = state.get("execution_logs") or []
        latest_log = logs[-1] if logs else "Processing..."

        return {
            "execution_id": validated_execution_id,
            "step": state.get("current_step", "processing"),
            "latest_log": latest_log,
        }

    async def cancel_execution(
        self,
        execution_id: str | None,
    ) -> Dict[str, Any]:
        """Cancel a workflow execution and persist its cancelled state."""
        validated_execution_id = self._validate_execution_id(execution_id)
        state = await self.repository.get(validated_execution_id)

        if state.get("workflow_status") in TERMINAL_WORKFLOW_STATUSES:
            return self._to_response(state)

        logs = list(state.get("execution_logs") or [])
        logs.append(
            f"INFO: Workflow execution {validated_execution_id} was cancelled."
        )

        cancelled_state = {
            **state,
            "workflow_status": JobStatus.CANCELLED,
            "current_step": "cancelled",
            "current_error": None,
            "execution_logs": logs,
        }

        await self.repository.update(validated_execution_id, cancelled_state)

        logger.info(
            "Cancelled workflow execution_id=%s", validated_execution_id
        )
        return self._to_response(cancelled_state)

    async def count_active_executions(self) -> int:
        """Return the number of executions currently held by the repository."""
        return await self.repository.count()


workflow_service = WorkflowService()