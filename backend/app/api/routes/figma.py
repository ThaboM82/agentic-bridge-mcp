"""Figma HTTP API routes.


This module exposes a versioned, service-backed Figma design-context API. It
is designed to be included by the application router and remains compatible
with the legacy ``app.api.routes`` import path.
"""


from __future__ import annotations


from datetime import datetime
from typing import Annotated, Any, Protocol, runtime_checkable
from uuid import UUID


from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field, HttpUrl


router = APIRouter(
    prefix="/figma",
    tags=["Figma"],
    responses={
        status.HTTP_401_UNAUTHORIZED: {"description": "Authentication is required."},
        status.HTTP_403_FORBIDDEN: {"description": "The caller lacks required permissions."},
        status.HTTP_404_NOT_FOUND: {"description": "The requested Figma resource was not found."},
        status.HTTP_409_CONFLICT: {"description": "The request conflicts with the current resource state."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "The request payload is invalid."},
        status.HTTP_429_TOO_MANY_REQUESTS: {"description": "The Figma API rate limit was exceeded."},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "The Figma service is unavailable."},
    },
)



class FigmaFrameSummary(BaseModel):
    """Summary metadata for a Figma frame."""


    model_config = ConfigDict(extra="forbid")


    frame_id: Annotated[
        str,
        Field(
            min_length=1,
            max_length=200,
            description="Figma frame identifier.",
            examples=["1:23"],
        ),
    ]
    name: Annotated[
        str,
        Field(
            min_length=1,
            max_length=300,
            description="Frame name.",
            examples=["Dashboard - Desktop"],
        ),
    ]
    width: Annotated[
        int,
        Field(gt=0, le=100_000, description="Frame width in Figma units."),
    ]
    height: Annotated[
        int,
        Field(gt=0, le=100_000, description="Frame height in Figma units."),
    ]
    page_name: Annotated[
        str | None,
        Field(default=None, max_length=300, description="Figma page containing the frame."),
    ]
    thumbnail_url: Annotated[
        HttpUrl | None,
        Field(default=None, description="Public frame thumbnail URL, when available."),
    ]



class FigmaDesignContextResponse(BaseModel):
    """Design context returned for a Figma file or frame."""


    model_config = ConfigDict(extra="forbid")


    file_id: Annotated[
        str,
        Field(
            min_length=1,
            max_length=200,
            description="Figma file identifier.",
        ),
    ]
    frame: Annotated[
        FigmaFrameSummary | None,
        Field(default=None, description="Selected frame summary, when available."),
    ]
    design_tokens: Annotated[
        dict[str, str],
        Field(
            default_factory=dict,
            description="Non-sensitive design tokens relevant to the selected context.",
        ),
    ]
    components: Annotated[
        list[str],
        Field(
            default_factory=list,
            max_length=200,
            description="Component names detected in the selected context.",
        ),
    ]
    retrieved_at: Annotated[
        datetime,
        Field(description="Timestamp when the design context was retrieved, in UTC."),
    ]



class FigmaResourceResponse(BaseModel):
    """A Figma resource available to a tenant."""


    model_config = ConfigDict(extra="forbid")


    id: Annotated[
        UUID,
        Field(description="Stable internal resource identifier."),
    ]
    tenant_id: Annotated[
        UUID,
        Field(description="Tenant that owns the Figma resource."),
    ]
    file_id: Annotated[
        str,
        Field(min_length=1, max_length=200, description="Figma file identifier."),
    ]
    name: Annotated[
        str,
        Field(min_length=1, max_length=300, description="Resource name."),
    ]
    resource_url: Annotated[
        HttpUrl | None,
        Field(default=None, description="Public Figma resource URL, when available."),
    ]
    created_at: Annotated[
        datetime,
        Field(description="Resource creation timestamp in UTC."),
    ]
    updated_at: Annotated[
        datetime,
        Field(description="Resource last-update timestamp in UTC."),
    ]



class FigmaResourceCollectionResponse(BaseModel):
    """Paginated Figma resource collection."""


    model_config = ConfigDict(extra="forbid")


    items: Annotated[
        list[FigmaResourceResponse],
        Field(description="Figma resources for the requested page."),
    ]
    total: Annotated[
        int,
        Field(ge=0, description="Total number of matching Figma resources."),
    ]
    limit: Annotated[
        int,
        Field(ge=1, le=100, description="Maximum number of resources returned."),
    ]
    offset: Annotated[
        int,
        Field(ge=0, description="Number of resources skipped."),
    ]



class FigmaDesignContextRequest(BaseModel):
    """Request payload used to retrieve Figma design context."""


    model_config = ConfigDict(extra="forbid")


    file_id: Annotated[
        str,
        Field(
            min_length=1,
            max_length=200,
            description="Figma file identifier.",
            examples=["FigmaFile123"],
        ),
    ]
    frame_id: Annotated[
        str | None,
        Field(
            default=None,
            min_length=1,
            max_length=200,
            description="Optional Figma frame identifier.",
            examples=["1:23"],
        ),
    ]



@runtime_checkable
class FigmaServiceProtocol(Protocol):
    """Contract required by the Figma route layer."""


    async def list_resources(
        self,
        *,
        tenant_id: UUID,
        limit: int,
        offset: int,
    ) -> tuple[list[Any], int]:
        """Return a page of Figma resources and the total matching count."""


    async def get_resource(
        self,
        *,
        tenant_id: UUID,
        resource_id: UUID,
    ) -> Any:
        """Return one Figma resource."""


    async def get_design_context(
        self,
        *,
        tenant_id: UUID,
        payload: FigmaDesignContextRequest,
    ) -> Any:
        """Return design context for a Figma file or frame."""



async def get_figma_service() -> FigmaServiceProtocol:
    """Resolve the application Figma service.


    The import is performed lazily so route-module import remains safe when the
    service implementation is not yet configured.
    """


    try:
        from app.services.figma_service import figma_service
    except ImportError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Figma service is not available.",
        ) from error


    return figma_service



FigmaServiceDependency = Annotated[
    FigmaServiceProtocol,
    Depends(get_figma_service),
]



def _serialize_resource(resource: Any) -> FigmaResourceResponse:
    """Convert a service resource into the public API response model."""


    if isinstance(resource, FigmaResourceResponse):
        return resource


    if not isinstance(resource, dict):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Figma service returned an unsupported resource format.",
        )


    try:
        return FigmaResourceResponse.model_validate(resource)
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Figma service returned an invalid resource.",
        ) from error



def _serialize_design_context(context: Any) -> FigmaDesignContextResponse:
    """Convert a service context into the public API response model."""


    if isinstance(context, FigmaDesignContextResponse):
        return context


    if not isinstance(context, dict):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Figma service returned an unsupported design-context format.",
        )


    try:
        return FigmaDesignContextResponse.model_validate(context)
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Figma service returned an invalid design context.",
        ) from error



@router.get(
    "",
    response_model=FigmaResourceCollectionResponse,
    status_code=status.HTTP_200_OK,
    summary="List Figma resources",
    description="Returns a tenant-scoped, paginated collection of connected Figma resources.",
)
async def list_figma_resources(
    service: FigmaServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant identifier used to scope Figma resources."),
    ],
    limit: Annotated[
        int,
        Query(ge=1, le=100, description="Maximum resources per page."),
    ] = 20,
    offset: Annotated[
        int,
        Query(ge=0, description="Number of resources to skip."),
    ] = 0,
) -> FigmaResourceCollectionResponse:
    """List Figma resources for a tenant."""


    resources, total = await service.list_resources(
        tenant_id=tenant_id,
        limit=limit,
        offset=offset,
    )


    return FigmaResourceCollectionResponse(
        items=[_serialize_resource(resource) for resource in resources],
        total=total,
        limit=limit,
        offset=offset,
    )



@router.get(
    "/{resource_id}",
    response_model=FigmaResourceResponse,
    status_code=status.HTTP_200_OK,
    summary="Get a Figma resource",
    description="Returns one tenant-scoped Figma resource by identifier.",
)
async def get_figma_resource(
    resource_id: UUID,
    service: FigmaServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant identifier used to scope Figma resources."),
    ],
) -> FigmaResourceResponse:
    """Retrieve a Figma resource."""


    try:
        resource = await service.get_resource(
            tenant_id=tenant_id,
            resource_id=resource_id,
        )
    except LookupError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Figma resource not found.",
        ) from error


    return _serialize_resource(resource)



@router.post(
    "/design-context",
    response_model=FigmaDesignContextResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Figma design context",
    description=(
        "Returns sanitized design context for a Figma file or selected frame. "
        "The response is suitable for downstream design-analysis workflows."
    ),
)
async def get_figma_design_context(
    payload: FigmaDesignContextRequest,
    service: FigmaServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant identifier used to scope the Figma request."),
    ],
) -> FigmaDesignContextResponse:
    """Retrieve sanitized Figma design context."""


    try:
        context = await service.get_design_context(
            tenant_id=tenant_id,
            payload=payload,
        )
    except LookupError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Figma file or frame not found.",
        ) from error
    except PermissionError as error:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="The caller does not have access to the requested Figma resource.",
        ) from error
    except TimeoutError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The Figma service did not respond in time.",
        ) from error


    return _serialize_design_context(context)



__all__ = ["router"]