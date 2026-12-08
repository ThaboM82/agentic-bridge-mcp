"""CMS HTTP API routes.


This module exposes a versioned, service-backed CMS resource API. It is
designed to be included by the application router and to remain compatible
with the project's legacy ``app.api.routes`` import path.
"""


from __future__ import annotations


from datetime import datetime, timezone
from typing import Annotated, Any, Protocol, runtime_checkable
from uuid import UUID, uuid4


from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field, HttpUrl


router = APIRouter(
    prefix="/cms",
    tags=["CMS"],
    responses={
        status.HTTP_401_UNAUTHORIZED: {"description": "Authentication is required."},
        status.HTTP_403_FORBIDDEN: {"description": "The caller lacks required permissions."},
        status.HTTP_404_NOT_FOUND: {"description": "The requested CMS item was not found."},
        status.HTTP_409_CONFLICT: {"description": "The request conflicts with the current resource state."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "The request payload is invalid."},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "The CMS service is unavailable."},
    },
)



class CMSItemBase(BaseModel):
    """Shared CMS item fields."""


    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


    title: Annotated[
        str,
        Field(
            min_length=1,
            max_length=200,
            description="Human-readable CMS item title.",
            examples=["Enterprise Password Reset"],
        ),
    ]
    content: Annotated[
        str,
        Field(
            min_length=1,
            max_length=100_000,
            description="CMS item body content.",
            examples=["Use the password-reset portal to restore account access."],
        ),
    ]
    slug: Annotated[
        str | None,
        Field(
            default=None,
            min_length=1,
            max_length=200,
            pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$",
            description="URL-safe identifier. Generated from the title when omitted.",
            examples=["enterprise-password-reset"],
        ),
    ]
    tags: Annotated[
        list[str],
        Field(
            default_factory=list,
            max_length=25,
            description="Optional content tags.",
        ),
    ]
    metadata: Annotated[
        dict[str, str],
        Field(
            default_factory=dict,
            description="Non-sensitive CMS metadata.",
        ),
    ]



class CMSCreateRequest(CMSItemBase):
    """Request payload used to create a CMS item."""



class CMSUpdateRequest(BaseModel):
    """Partial update payload for a CMS item."""


    model_config = ConfigDict(extra="forbid")


    title: Annotated[
        str | None,
        Field(default=None, min_length=1, max_length=200),
    ]
    content: Annotated[
        str | None,
        Field(default=None, min_length=1, max_length=100_000),
    ]
    slug: Annotated[
        str | None,
        Field(
            default=None,
            min_length=1,
            max_length=200,
            pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$",
        ),
    ]
    tags: Annotated[
        list[str] | None,
        Field(default=None, max_length=25),
    ]
    metadata: Annotated[
        dict[str, str] | None,
        Field(default=None),
    ]



class CMSItemResponse(CMSItemBase):
    """CMS item returned by the API."""


    id: Annotated[
        UUID,
        Field(description="Stable CMS item identifier."),
    ]
    tenant_id: Annotated[
        UUID,
        Field(description="Tenant that owns the CMS item."),
    ]
    created_at: Annotated[
        datetime,
        Field(description="Item creation timestamp in UTC."),
    ]
    updated_at: Annotated[
        datetime,
        Field(description="Item last-update timestamp in UTC."),
    ]
    canonical_url: Annotated[
        HttpUrl | None,
        Field(default=None, description="Public canonical URL, when available."),
    ]


    model_config = ConfigDict(
        extra="forbid",
        json_encoders={datetime: lambda value: value.isoformat()},
    )



class CMSCollectionResponse(BaseModel):
    """Paginated CMS item collection."""


    model_config = ConfigDict(extra="forbid")


    items: Annotated[
        list[CMSItemResponse],
        Field(description="CMS items for the requested page."),
    ]
    total: Annotated[
        int,
        Field(ge=0, description="Total number of matching CMS items."),
    ]
    limit: Annotated[
        int,
        Field(ge=1, le=100, description="Maximum number of items returned."),
    ]
    offset: Annotated[
        int,
        Field(ge=0, description="Number of items skipped."),
    ]



class CMSDeleteResponse(BaseModel):
    """Confirmation payload for a deleted CMS item."""


    model_config = ConfigDict(extra="forbid")


    id: UUID
    deleted: bool = True



@runtime_checkable
class CMSServiceProtocol(Protocol):
    """Contract required by the CMS route layer."""


    async def list_items(
        self,
        *,
        tenant_id: UUID,
        limit: int,
        offset: int,
    ) -> tuple[list[Any], int]:
        """Return a page of CMS items and the total matching count."""


    async def get_item(
        self,
        *,
        tenant_id: UUID,
        item_id: UUID,
    ) -> Any:
        """Return one CMS item."""


    async def create_item(
        self,
        *,
        tenant_id: UUID,
        payload: CMSCreateRequest,
    ) -> Any:
        """Create a CMS item."""


    async def update_item(
        self,
        *,
        tenant_id: UUID,
        item_id: UUID,
        payload: CMSUpdateRequest,
    ) -> Any:
        """Update a CMS item."""


    async def delete_item(
        self,
        *,
        tenant_id: UUID,
        item_id: UUID,
    ) -> bool:
        """Delete a CMS item and return whether it existed."""



async def get_cms_service() -> CMSServiceProtocol:
    """Resolve the application CMS service.


    The import is performed lazily so route-module import remains safe when the
    service implementation is not yet configured.
    """


    try:
        from app.services.cms_service import cms_service
    except ImportError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CMS service is not available.",
        ) from error


    return cms_service



CMSServiceDependency = Annotated[CMSServiceProtocol, Depends(get_cms_service)]



def _serialize_item(item: Any) -> CMSItemResponse:
    """Convert a service item into the public API response model."""


    if isinstance(item, CMSItemResponse):
        return item


    if not isinstance(item, dict):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CMS service returned an unsupported item format.",
        )


    try:
        return CMSItemResponse.model_validate(item)
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CMS service returned an invalid item.",
        ) from error



def _slugify(value: str) -> str:
    """Create a conservative URL-safe slug."""


    normalized = "".join(
        character if character.isalnum() else "-"
        for character in value.lower().strip()
    )


    while "--" in normalized:
        normalized = normalized.replace("--", "-")


    return normalized.strip("-") or uuid4().hex[:12]



@router.get(
    "",
    response_model=CMSCollectionResponse,
    status_code=status.HTTP_200_OK,
    summary="List CMS items",
    description="Returns a tenant-scoped, paginated collection of CMS items.",
)
async def list_cms_items(
    service: CMSServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant identifier used to scope CMS items."),
    ],
    limit: Annotated[
        int,
        Query(ge=1, le=100, description="Maximum items per page."),
    ] = 20,
    offset: Annotated[
        int,
        Query(ge=0, description="Number of items to skip."),
    ] = 0,
) -> CMSCollectionResponse:
    """List CMS items for a tenant."""


    items, total = await service.list_items(
        tenant_id=tenant_id,
        limit=limit,
        offset=offset,
    )


    return CMSCollectionResponse(
        items=[_serialize_item(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )



@router.get(
    "/{item_id}",
    response_model=CMSItemResponse,
    status_code=status.HTTP_200_OK,
    summary="Get a CMS item",
    description="Returns one tenant-scoped CMS item by identifier.",
)
async def get_cms_item(
    item_id: UUID,
    service: CMSServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant identifier used to scope CMS items."),
    ],
) -> CMSItemResponse:
    """Retrieve a CMS item."""


    try:
        item = await service.get_item(
            tenant_id=tenant_id,
            item_id=item_id,
        )
    except LookupError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="CMS item not found.",
        ) from error


    return _serialize_item(item)



@router.post(
    "",
    response_model=CMSItemResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a CMS item",
    description="Creates a new tenant-scoped CMS item.",
)
async def create_cms_item(
    payload: CMSCreateRequest,
    service: CMSServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant that will own the CMS item."),
    ],
) -> CMSItemResponse:
    """Create a CMS item."""


    if payload.slug is None:
        payload = payload.model_copy(
            update={"slug": _slugify(payload.title)},
        )


    try:
        item = await service.create_item(
            tenant_id=tenant_id,
            payload=payload,
        )
    except LookupError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A CMS item with the supplied identifier already exists.",
        ) from error


    return _serialize_item(item)



@router.patch(
    "/{item_id}",
    response_model=CMSItemResponse,
    status_code=status.HTTP_200_OK,
    summary="Update a CMS item",
    description="Applies a partial update to a tenant-scoped CMS item.",
)
async def update_cms_item(
    item_id: UUID,
    payload: CMSUpdateRequest,
    service: CMSServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant identifier used to scope CMS items."),
    ],
) -> CMSItemResponse:
    """Update a CMS item."""


    if payload.model_dump(exclude_unset=True, exclude_none=True) == {}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="At least one field must be supplied.",
        )


    try:
        item = await service.update_item(
            tenant_id=tenant_id,
            item_id=item_id,
            payload=payload,
        )
    except LookupError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="CMS item not found.",
        ) from error


    return _serialize_item(item)



@router.delete(
    "/{item_id}",
    response_model=CMSDeleteResponse,
    status_code=status.HTTP_200_OK,
    summary="Delete a CMS item",
    description="Deletes a tenant-scoped CMS item by identifier.",
)
async def delete_cms_item(
    item_id: UUID,
    service: CMSServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant identifier used to scope CMS items."),
    ],
) -> CMSDeleteResponse:
    """Delete a CMS item."""


    try:
        deleted = await service.delete_item(
            tenant_id=tenant_id,
            item_id=item_id,
        )
    except LookupError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="CMS item not found.",
        ) from error


    return CMSDeleteResponse(id=item_id, deleted=deleted)



__all__ = ["router"]