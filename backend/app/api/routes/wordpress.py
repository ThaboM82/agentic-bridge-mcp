"""WordPress HTTP API routes.


This module exposes a versioned, service-backed WordPress draft API. It is
designed to be included by the application router and remains compatible with
the legacy ``app.api.routes`` import path.
"""


from __future__ import annotations


from datetime import datetime
from enum import StrEnum
import importlib
from typing import Annotated, Any, Protocol, runtime_checkable
from uuid import UUID


from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field, HttpUrl


router = APIRouter(
    prefix="/wordpress",
    tags=["WordPress"],
    responses={
        status.HTTP_401_UNAUTHORIZED: {"description": "Authentication is required."},
        status.HTTP_403_FORBIDDEN: {"description": "The caller lacks required permissions."},
        status.HTTP_404_NOT_FOUND: {"description": "The requested WordPress resource was not found."},
        status.HTTP_409_CONFLICT: {"description": "The request conflicts with the current resource state."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "The request payload is invalid."},
        status.HTTP_429_TOO_MANY_REQUESTS: {"description": "The WordPress API rate limit was exceeded."},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "The WordPress service is unavailable."},
    },
)



class WordPressPostStatus(StrEnum):
    """Supported WordPress post lifecycle statuses."""


    DRAFT = "draft"
    PENDING_REVIEW = "pending_review"
    PUBLISHED = "published"
    FAILED = "failed"



class WordPressDraftBase(BaseModel):
    """Shared WordPress draft fields."""


    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


    title: Annotated[
        str,
        Field(
            min_length=1,
            max_length=300,
            description="WordPress post title.",
            examples=["Enterprise Password Reset"],
        ),
    ]
    content: Annotated[
        str,
        Field(
            min_length=1,
            max_length=200_000,
            description="WordPress post HTML or block-editor content.",
        ),
    ]
    excerpt: Annotated[
        str | None,
        Field(
            default=None,
            max_length=1_000,
            description="Optional post excerpt.",
        ),
    ]
    slug: Annotated[
        str | None,
        Field(
            default=None,
            min_length=1,
            max_length=200,
            pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$",
            description="URL-safe post slug.",
        ),
    ]
    tags: Annotated[
        list[str],
        Field(
            default_factory=list,
            max_length=30,
            description="Optional post tags.",
        ),
    ]
    categories: Annotated[
        list[str],
        Field(
            default_factory=list,
            max_length=20,
            description="Optional post categories.",
        ),
    ]
    metadata: Annotated[
        dict[str, str],
        Field(
            default_factory=dict,
            description="Non-sensitive WordPress metadata.",
        ),
    ]



class WordPressDraftCreateRequest(WordPressDraftBase):
    """Request payload used to create a WordPress draft."""



class WordPressDraftUpdateRequest(BaseModel):
    """Partial update payload for a WordPress draft."""


    model_config = ConfigDict(extra="forbid")


    title: Annotated[
        str | None,
        Field(default=None, min_length=1, max_length=300),
    ]
    content: Annotated[
        str | None,
        Field(default=None, min_length=1, max_length=200_000),
    ]
    excerpt: Annotated[
        str | None,
        Field(default=None, max_length=1_000),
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
        Field(default=None, max_length=30),
    ]
    categories: Annotated[
        list[str] | None,
        Field(default=None, max_length=20),
    ]
    metadata: Annotated[
        dict[str, str] | None,
        Field(default=None),
    ]



class WordPressDraftResponse(WordPressDraftBase):
    """WordPress draft returned by the API."""


    id: Annotated[
        UUID,
        Field(description="Stable internal WordPress draft identifier."),
    ]
    tenant_id: Annotated[
        UUID,
        Field(description="Tenant that owns the WordPress draft."),
    ]
    status: Annotated[
        WordPressPostStatus,
        Field(description="WordPress draft lifecycle status."),
    ]
    wordpress_post_id: Annotated[
        str | None,
        Field(
            default=None,
            max_length=100,
            description="Remote WordPress post identifier, when published or synced.",
        ),
    ]
    permalink: Annotated[
        HttpUrl | None,
        Field(default=None, description="Public WordPress permalink, when available."),
    ]
    created_at: Annotated[
        datetime,
        Field(description="Draft creation timestamp in UTC."),
    ]
    updated_at: Annotated[
        datetime,
        Field(description="Draft last-update timestamp in UTC."),
    ]


    model_config = ConfigDict(
        extra="forbid",
        json_encoders={datetime: lambda value: value.isoformat()},
    )



class WordPressDraftCollectionResponse(BaseModel):
    """Paginated WordPress draft collection."""


    model_config = ConfigDict(extra="forbid")


    items: Annotated[
        list[WordPressDraftResponse],
        Field(description="WordPress drafts for the requested page."),
    ]
    total: Annotated[
        int,
        Field(ge=0, description="Total number of matching WordPress drafts."),
    ]
    limit: Annotated[
        int,
        Field(ge=1, le=100, description="Maximum number of drafts returned."),
    ]
    offset: Annotated[
        int,
        Field(ge=0, description="Number of drafts skipped."),
    ]



class WordPressPublishRequest(BaseModel):
    """Request payload used to publish a WordPress draft."""


    model_config = ConfigDict(extra="forbid")


    publish: Annotated[
        bool,
        Field(
            default=True,
            description="Publish the draft. When false, submit it for review.",
        ),
    ]



class WordPressPublishResponse(BaseModel):
    """Result of a WordPress publish operation."""


    model_config = ConfigDict(extra="forbid")


    id: UUID
    status: WordPressPostStatus
    wordpress_post_id: str | None = None
    permalink: HttpUrl | None = None
    published_at: datetime | None = None



class WordPressDeleteResponse(BaseModel):
    """Confirmation payload for a deleted WordPress draft."""


    model_config = ConfigDict(extra="forbid")


    id: UUID
    deleted: bool = True



@runtime_checkable
class WordPressServiceProtocol(Protocol):
    """Contract required by the WordPress route layer."""


    async def list_drafts(
        self,
        *,
        tenant_id: UUID,
        limit: int,
        offset: int,
    ) -> tuple[list[Any], int]:
        """Return a page of WordPress drafts and the total matching count."""


    async def get_draft(
        self,
        *,
        tenant_id: UUID,
        draft_id: UUID,
    ) -> Any:
        """Return one WordPress draft."""


    async def create_draft(
        self,
        *,
        tenant_id: UUID,
        payload: WordPressDraftCreateRequest,
    ) -> Any:
        """Create a WordPress draft."""


    async def update_draft(
        self,
        *,
        tenant_id: UUID,
        draft_id: UUID,
        payload: WordPressDraftUpdateRequest,
    ) -> Any:
        """Update a WordPress draft."""


    async def publish_draft(
        self,
        *,
        tenant_id: UUID,
        draft_id: UUID,
        payload: WordPressPublishRequest,
    ) -> Any:
        """Publish or submit a WordPress draft for review."""


    async def delete_draft(
        self,
        *,
        tenant_id: UUID,
        draft_id: UUID,
    ) -> bool:
        """Delete a WordPress draft and return whether it existed."""



async def get_wordpress_service() -> WordPressServiceProtocol:
    """Resolve the application WordPress service.


    The import is performed lazily so route-module import remains safe when the
    service implementation is not yet configured.
    """


    try:
        from app.services.wordpress_service import wordpress_service
    except ImportError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="WordPress service is not available.",
        ) from error


    return wordpress_service



WordPressServiceDependency = Annotated[
    WordPressServiceProtocol,
    Depends(get_wordpress_service),
]



def _serialize_draft(draft: Any) -> WordPressDraftResponse:
    """Convert a service draft into the public API response model."""


    if isinstance(draft, WordPressDraftResponse):
        return draft


    if not isinstance(draft, dict):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="WordPress service returned an unsupported draft format.",
        )


    try:
        return WordPressDraftResponse.model_validate(draft)
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="WordPress service returned an invalid draft.",
        ) from error



def _serialize_publish_result(result: Any) -> WordPressPublishResponse:
    """Convert a service publish result into the public API response model."""


    if isinstance(result, WordPressPublishResponse):
        return result


    if not isinstance(result, dict):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="WordPress service returned an unsupported publish result.",
        )


    try:
        return WordPressPublishResponse.model_validate(result)
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="WordPress service returned an invalid publish result.",
        ) from error



@router.get(
    "",
    response_model=WordPressDraftCollectionResponse,
    status_code=status.HTTP_200_OK,
    summary="List WordPress drafts",
    description="Returns a tenant-scoped, paginated collection of WordPress drafts.",
)
async def list_wordpress_drafts(
    service: WordPressServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant identifier used to scope WordPress drafts."),
    ],
    limit: Annotated[
        int,
        Query(ge=1, le=100, description="Maximum drafts per page."),
    ] = 20,
    offset: Annotated[
        int,
        Query(ge=0, description="Number of drafts to skip."),
    ] = 0,
) -> WordPressDraftCollectionResponse:
    """List WordPress drafts for a tenant."""


    drafts, total = await service.list_drafts(
        tenant_id=tenant_id,
        limit=limit,
        offset=offset,
    )


    return WordPressDraftCollectionResponse(
        items=[_serialize_draft(draft) for draft in drafts],
        total=total,
        limit=limit,
        offset=offset,
    )



@router.get(
    "/{draft_id}",
    response_model=WordPressDraftResponse,
    status_code=status.HTTP_200_OK,
    summary="Get a WordPress draft",
    description="Returns one tenant-scoped WordPress draft by identifier.",
)
async def get_wordpress_draft(
    draft_id: UUID,
    service: WordPressServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant identifier used to scope WordPress drafts."),
    ],
) -> WordPressDraftResponse:
    """Retrieve a WordPress draft."""


    try:
        draft = await service.get_draft(
            tenant_id=tenant_id,
            draft_id=draft_id,
        )
    except LookupError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="WordPress draft not found.",
        ) from error


    return _serialize_draft(draft)



@router.post(
    "",
    response_model=WordPressDraftResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a WordPress draft",
    description="Creates a new tenant-scoped WordPress draft.",
)
async def create_wordpress_draft(
    payload: WordPressDraftCreateRequest,
    service: WordPressServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant that will own the WordPress draft."),
    ],
) -> WordPressDraftResponse:
    """Create a WordPress draft."""


    try:
        draft = await service.create_draft(
            tenant_id=tenant_id,
            payload=payload,
        )
    except LookupError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A WordPress draft with the supplied identifier already exists.",
        ) from error


    return _serialize_draft(draft)



@router.patch(
    "/{draft_id}",
    response_model=WordPressDraftResponse,
    status_code=status.HTTP_200_OK,
    summary="Update a WordPress draft",
    description="Applies a partial update to a tenant-scoped WordPress draft.",
)
async def update_wordpress_draft(
    draft_id: UUID,
    payload: WordPressDraftUpdateRequest,
    service: WordPressServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant identifier used to scope WordPress drafts."),
    ],
) -> WordPressDraftResponse:
    """Update a WordPress draft."""


    if payload.model_dump(exclude_unset=True, exclude_none=True) == {}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="At least one field must be supplied.",
        )


    try:
        draft = await service.update_draft(
            tenant_id=tenant_id,
            draft_id=draft_id,
            payload=payload,
        )
    except LookupError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="WordPress draft not found.",
        ) from error


    return _serialize_draft(draft)



@router.post(
    "/{draft_id}/publish",
    response_model=WordPressPublishResponse,
    status_code=status.HTTP_200_OK,
    summary="Publish a WordPress draft",
    description=(
        "Publishes a tenant-scoped WordPress draft, or submits it for review "
        "when publishing is not requested."
    ),
)
async def publish_wordpress_draft(
    draft_id: UUID,
    payload: WordPressPublishRequest,
    service: WordPressServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant identifier used to scope WordPress drafts."),
    ],
) -> WordPressPublishResponse:
    """Publish a WordPress draft."""


    try:
        result = await service.publish_draft(
            tenant_id=tenant_id,
            draft_id=draft_id,
            payload=payload,
        )
    except LookupError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="WordPress draft not found.",
        ) from error
    except PermissionError as error:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="The caller does not have permission to publish this draft.",
        ) from error
    except TimeoutError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The WordPress service did not respond in time.",
        ) from error


    return _serialize_publish_result(result)



@router.delete(
    "/{draft_id}",
    response_model=WordPressDeleteResponse,
    status_code=status.HTTP_200_OK,
    summary="Delete a WordPress draft",
    description="Deletes a tenant-scoped WordPress draft by identifier.",
)
async def delete_wordpress_draft(
    draft_id: UUID,
    service: WordPressServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant identifier used to scope WordPress drafts."),
    ],
) -> WordPressDeleteResponse:
    """Delete a WordPress draft."""


    try:
        deleted = await service.delete_draft(
            tenant_id=tenant_id,
            draft_id=draft_id,
        )
    except LookupError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="WordPress draft not found.",
        ) from error


    return WordPressDeleteResponse(id=draft_id, deleted=deleted)



__all__ = ["router"]