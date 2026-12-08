"""Workflow HTTP API routes.


This module exposes a versioned, service-backed workflow execution API. It is
designed to be included by the application router and remains compatible with
the legacy ``app.api.routes`` import path.
"""


from __future__ import annotations


from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Protocol, runtime_checkable
from uuid import UUID


from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field, HttpUrl


router = APIRouter(
    prefix="/workflows",
    tags=["Workflows"],
    responses={
        status.HTTP_400_BAD_REQUEST: {"description": "The workflow request is invalid."},
        status.HTTP_401_UNAUTHORIZED: {"description": "Authentication is required."},
        status.HTTP_403_FORBIDDEN: {"description": "The caller lacks required permissions."},
        status.HTTP_404_NOT_FOUND: {"description": "The requested workflow execution was not found."},
        status.HTTP_409_CONFLICT: {"description": "The workflow execution cannot be modified in its current state."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "The workflow request payload is invalid."},
        status.HTTP_429_TOO_MANY_REQUESTS: {"description": "The workflow rate limit was exceeded."},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "The workflow service is unavailable."},
    },
)



class WorkflowStatus(StrEnum):
    """Supported workflow execution lifecycle statuses."""


    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_REVIEW = "awaiting_review"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"



class WorkflowStep(StrEnum):
    """Supported workflow execution steps."""


    INITIALIZED = "initialized"
    INGESTION = "ingestion"
    RETRIEVAL = "retrieval"
    REQUIREMENTS = "requirements"
    DESIGN = "design"
    GENERATION = "generation"
    VALIDATION = "validation"
    HUMAN_REVIEW = "human_review"
    PUBLISHING = "publishing"



class WorkflowStartRequest(BaseModel):
    """Request payload used to start a workflow execution."""


    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


    brief_id: Annotated[
        str,
        Field(
            min_length=1,
            max_length=200,
            description="Identifier of the source brief.",
            examples=["brief_123"],
        ),
    ]
    raw_brief_text: Annotated[
        str,
        Field(
            min_length=1,
            max_length=100_000,
            description="Raw brief text used to initialize the workflow.",
        ),
    ]
    tenant_id: Annotated[
        UUID,
        Field(description="Tenant that owns the workflow execution."),
    ]
    user_id: Annotated[
        UUID,
        Field(description="User initiating the workflow execution."),
    ]
    requires_approval: Annotated[
        bool,
        Field(
            default=True,
            description="Whether the workflow requires human approval before publishing.",
        ),
    ]
    metadata: Annotated[
        dict[str, str],
        Field(
            default_factory=dict,
            description="Non-sensitive workflow metadata.",
        ),
    ]



class WorkflowCancelRequest(BaseModel):
    """Request payload used to cancel a workflow execution."""


    model_config = ConfigDict(extra="forbid")


    reason: Annotated[
        str | None,
        Field(
            default=None,
            min_length=1,
            max_length=1_000,
            description="Optional, non-sensitive cancellation reason.",
        ),
    ]



class WorkflowExecutionResponse(BaseModel):
    """Workflow execution returned by the API."""


    model_config = ConfigDict(extra="forbid")


    execution_id: Annotated[
        UUID,
        Field(description="Stable workflow execution identifier."),
    ]
    tenant_id: Annotated[
        UUID,
        Field(description="Tenant that owns the workflow execution."),
    ]
    user_id: Annotated[
        UUID,
        Field(description="User that initiated the workflow execution."),
    ]
    brief_id: Annotated[
        str,
        Field(description="Identifier of the source brief."),
    ]
    status: Annotated[
        WorkflowStatus,
        Field(description="Current workflow execution status."),
    ]
    current_step: Annotated[
        WorkflowStep,
        Field(description="Current workflow step."),
    ]
    requires_approval: Annotated[
        bool,
        Field(description="Whether the workflow requires human approval."),
    ]
    created_at: Annotated[
        datetime,
        Field(description="Execution creation timestamp in UTC."),
    ]
    updated_at: Annotated[
        datetime,
        Field(description="Execution last-update timestamp in UTC."),
    ]
    status_url: Annotated[
        HttpUrl | None,
        Field(
            default=None,
            description="Relative or absolute URL for retrieving execution status.",
        ),
    ]
    stream_url: Annotated[
        HttpUrl | None,
        Field(
            default=None,
            description="Relative or absolute URL for streaming execution events.",
        ),
    ]
    metadata: Annotated[
        dict[str, str],
        Field(
            default_factory=dict,
            description="Safe, non-sensitive workflow metadata.",
        ),
    ]



class WorkflowCollectionResponse(BaseModel):
    """Paginated workflow execution collection."""


    model_config = ConfigDict(extra="forbid")


    items: Annotated[
        list[WorkflowExecutionResponse],
        Field(description="Workflow executions for the requested page."),
    ]
    total: Annotated[
        int,
        Field(ge=0, description="Total number of matching workflow executions."),
    ]
    limit: Annotated[
        int,
        Field(ge=1, le=100, description="Maximum number of executions returned."),
    ]
    offset: Annotated[
        int,
        Field(ge=0, description="Number of executions skipped."),
    ]



class WorkflowCancelResponse(BaseModel):
    """Result of a workflow cancellation request."""


    model_config = ConfigDict(extra="forbid")


    execution_id: UUID
    status: WorkflowStatus
    cancelled: bool = True



@runtime_checkable
class WorkflowServiceProtocol(Protocol):
    """Contract required by the workflow route layer."""


    async def start_async(
        self,
        *,
        payload: WorkflowStartRequest,
    ) -> Any:
        """Start an asynchronous workflow execution."""


    async def list_executions(
        self,
        *,
        tenant_id: UUID,
        limit: int,
        offset: int,
    ) -> tuple[list[Any], int]:
        """Return a page of workflow executions and the total matching count."""


    async def get_execution(
        self,
        *,
        tenant_id: UUID,
        execution_id: UUID,
    ) -> Any:
        """Return one workflow execution."""


    async def cancel_execution(
        self,
        *,
        tenant_id: UUID,
        execution_id: UUID,
        payload: WorkflowCancelRequest,
    ) -> Any:
        """Cancel a workflow execution."""



async def get_workflow_service() -> WorkflowServiceProtocol:
    """Resolve the application workflow service.


    The import is performed lazily so route-module import remains safe when the
    service implementation is not yet configured.
    """


    try:
        from app.services.workflow_service import workflow_service
    except ImportError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Workflow service is not available.",
        ) from error


    return workflow_service



WorkflowServiceDependency = Annotated[
    WorkflowServiceProtocol,
    Depends(get_workflow_service),
]



def _serialize_execution(execution: Any) -> WorkflowExecutionResponse:
    """Convert a service execution into the public API response model."""


    if isinstance(execution, WorkflowExecutionResponse):
        return execution


    if not isinstance(execution, dict):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Workflow service returned an unsupported execution format.",
        )


    try:
        return WorkflowExecutionResponse.model_validate(execution)
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Workflow service returned an invalid execution.",
        ) from error



@router.post(
    "",
    response_model=WorkflowExecutionResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start a workflow",
    description="Starts a new tenant-scoped workflow execution.",
)
async def start_workflow(
    payload: WorkflowStartRequest,
    service: WorkflowServiceDependency,
) -> WorkflowExecutionResponse:
    """Start a workflow execution."""


    try:
        execution = await service.start_async(payload=payload)
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The workflow request is invalid.",
        ) from error
    except PermissionError as error:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="The caller does not have permission to start this workflow.",
        ) from error
    except TimeoutError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The workflow service did not respond in time.",
        ) from error


    return _serialize_execution(execution)



@router.get(
    "",
    response_model=WorkflowCollectionResponse,
    status_code=status.HTTP_200_OK,
    summary="List workflow executions",
    description="Returns a tenant-scoped, paginated collection of workflow executions.",
)
async def list_workflows(
    service: WorkflowServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant identifier used to scope workflow executions."),
    ],
    limit: Annotated[
        int,
        Query(ge=1, le=100, description="Maximum executions per page."),
    ] = 20,
    offset: Annotated[
        int,
        Query(ge=0, description="Number of executions to skip."),
    ] = 0,
) -> WorkflowCollectionResponse:
    """List workflow executions for a tenant."""


    executions, total = await service.list_executions(
        tenant_id=tenant_id,
        limit=limit,
        offset=offset,
    )


    return WorkflowCollectionResponse(
        items=[_serialize_execution(execution) for execution in executions],
        total=total,
        limit=limit,
        offset=offset,
    )



@router.get(
    "/{execution_id}",
    response_model=WorkflowExecutionResponse,
    status_code=status.HTTP_200_OK,
    summary="Get a workflow execution",
    description="Returns one tenant-scoped workflow execution by identifier.",
)
async def get_workflow(
    execution_id: UUID,
    service: WorkflowServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant identifier used to scope workflow executions."),
    ],
) -> WorkflowExecutionResponse:
    """Retrieve a workflow execution."""


    try:
        execution = await service.get_execution(
            tenant_id=tenant_id,
            execution_id=execution_id,
        )
    except LookupError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Workflow execution not found.",
        ) from error


    return _serialize_execution(execution)



@router.post(
    "/{execution_id}/cancel",
    response_model=WorkflowCancelResponse,
    status_code=status.HTTP_200_OK,
    summary="Cancel a workflow execution",
    description="Cancels a tenant-scoped workflow execution by identifier.",
)
async def cancel_workflow(
    execution_id: UUID,
    payload: WorkflowCancelRequest,
    service: WorkflowServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant identifier used to scope workflow executions."),
    ],
) -> WorkflowCancelResponse:
    """Cancel a workflow execution."""


    try:
        execution = await service.cancel_execution(
            tenant_id=tenant_id,
            execution_id=execution_id,
            payload=payload,
        )
    except LookupError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Workflow execution not found.",
        ) from error
    except PermissionError as error:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="The caller does not have permission to cancel this workflow.",
        ) from error
    except RuntimeError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The workflow execution cannot be cancelled in its current state.",
        ) from error


    serialized = _serialize_execution(execution)


    return WorkflowCancelResponse(
        execution_id=serialized.execution_id,
        status=serialized.status,
    )



__all__ = ["router"]