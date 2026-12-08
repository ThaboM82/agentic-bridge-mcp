"""Document HTTP API routes.


This module exposes a versioned, service-backed document API. It is designed
to be included by the application router and remains compatible with the
legacy ``app.api.routes`` import path.
"""


from __future__ import annotations


from datetime import datetime
from typing import Annotated, Any, Protocol, runtime_checkable
from uuid import UUID


from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field, HttpUrl


router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
    responses={
        status.HTTP_401_UNAUTHORIZED: {"description": "Authentication is required."},
        status.HTTP_403_FORBIDDEN: {"description": "The caller lacks required permissions."},
        status.HTTP_404_NOT_FOUND: {"description": "The requested document was not found."},
        status.HTTP_409_CONFLICT: {"description": "The request conflicts with the current resource state."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "The request payload is invalid."},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "The document service is unavailable."},
    },
)



class DocumentBase(BaseModel):
    """Shared document fields."""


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
            description="Human-readable document title.",
            examples=["Enterprise Password Reset"],
        ),
    ]
    content: Annotated[
        str,
        Field(
            min_length=1,
            max_length=1_000_000,
            description="Document source content.",
            examples=["Use the password-reset portal to restore account access."],
        ),
    ]
    tags: Annotated[
        list[str],
        Field(
            default_factory=list,
            max_length=50,
            description="Optional document tags.",
        ),
    ]
    metadata: Annotated[
        dict[str, str],
        Field(
            default_factory=dict,
            description="Non-sensitive document metadata.",
        ),
    ]



class DocumentCreateRequest(DocumentBase):
    """Request payload used to create a document."""



class DocumentUpdateRequest(BaseModel):
    """Partial update payload for a document."""


    model_config = ConfigDict(extra="forbid")


    title: Annotated[
        str | None,
        Field(default=None, min_length=1, max_length=300),
    ]
    content: Annotated[
        str | None,
        Field(default=None, min_length=1, max_length=1_000_000),
    ]
    tags: Annotated[
        list[str] | None,
        Field(default=None, max_length=50),
    ]
    metadata: Annotated[
        dict[str, str] | None,
        Field(default=None),
    ]



class DocumentResponse(DocumentBase):
    """Document returned by the API."""


    id: Annotated[
        UUID,
        Field(description="Stable document identifier."),
    ]
    tenant_id: Annotated[
        UUID,
        Field(description="Tenant that owns the document."),
    ]
    created_at: Annotated[
        datetime,
        Field(description="Document creation timestamp in UTC."),
    ]
    updated_at: Annotated[
        datetime,
        Field(description="Document last-update timestamp in UTC."),
    ]
    source_url: Annotated[
        HttpUrl | None,
        Field(default=None, description="Original source URL, when available."),
    ]


    model_config = ConfigDict(
        extra="forbid",
        json_encoders={datetime: lambda value: value.isoformat()},
    )



class DocumentCollectionResponse(BaseModel):
    """Paginated document collection."""


    model_config = ConfigDict(extra="forbid")


    items: Annotated[
        list[DocumentResponse],
        Field(description="Documents for the requested page."),
    ]
    total: Annotated[
        int,
        Field(ge=0, description="Total number of matching documents."),
    ]
    limit: Annotated[
        int,
        Field(ge=1, le=100, description="Maximum number of documents returned."),
    ]
    offset: Annotated[
        int,
        Field(ge=0, description="Number of documents skipped."),
    ]



class DocumentDeleteResponse(BaseModel):
    """Confirmation payload for a deleted document."""


    model_config = ConfigDict(extra="forbid")


    id: UUID
    deleted: bool = True



@runtime_checkable
class DocumentServiceProtocol(Protocol):
    """Contract required by the document route layer."""


    async def list_documents(
        self,
        *,
        tenant_id: UUID,
        limit: int,
        offset: int,
    ) -> tuple[list[Any], int]:
        """Return a page of documents and the total matching count."""


    async def get_document(
        self,
        *,
        tenant_id: UUID,
        document_id: UUID,
    ) -> Any:
        """Return one document."""


    async def create_document(
        self,
        *,
        tenant_id: UUID,
        payload: DocumentCreateRequest,
    ) -> Any:
        """Create a document."""


    async def update_document(
        self,
        *,
        tenant_id: UUID,
        document_id: UUID,
        payload: DocumentUpdateRequest,
    ) -> Any:
        """Update a document."""


    async def delete_document(
        self,
        *,
        tenant_id: UUID,
        document_id: UUID,
    ) -> bool:
        """Delete a document and return whether it existed."""



async def get_document_service() -> DocumentServiceProtocol:
    """Resolve the application document service.


    The import is performed lazily so route-module import remains safe when the
    service implementation is not yet configured.
    """


    try:
        from app.services.document_service import document_service
    except ImportError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document service is not available.",
        ) from error


    return document_service



DocumentServiceDependency = Annotated[
    DocumentServiceProtocol,
    Depends(get_document_service),
]



def _serialize_document(document: Any) -> DocumentResponse:
    """Convert a service document into the public API response model."""


    if isinstance(document, DocumentResponse):
        return document


    if not isinstance(document, dict):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document service returned an unsupported document format.",
        )


    try:
        return DocumentResponse.model_validate(document)
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document service returned an invalid document.",
        ) from error



@router.get(
    "",
    response_model=DocumentCollectionResponse,
    status_code=status.HTTP_200_OK,
    summary="List documents",
    description="Returns a tenant-scoped, paginated collection of documents.",
)
async def list_documents(
    service: DocumentServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant identifier used to scope documents."),
    ],
    limit: Annotated[
        int,
        Query(ge=1, le=100, description="Maximum documents per page."),
    ] = 20,
    offset: Annotated[
        int,
        Query(ge=0, description="Number of documents to skip."),
    ] = 0,
) -> DocumentCollectionResponse:
    """List documents for a tenant."""


    documents, total = await service.list_documents(
        tenant_id=tenant_id,
        limit=limit,
        offset=offset,
    )


    return DocumentCollectionResponse(
        items=[_serialize_document(document) for document in documents],
        total=total,
        limit=limit,
        offset=offset,
    )



@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    status_code=status.HTTP_200_OK,
    summary="Get a document",
    description="Returns one tenant-scoped document by identifier.",
)
async def get_document(
    document_id: UUID,
    service: DocumentServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant identifier used to scope documents."),
    ],
) -> DocumentResponse:
    """Retrieve a document."""


    try:
        document = await service.get_document(
            tenant_id=tenant_id,
            document_id=document_id,
        )
    except LookupError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from error


    return _serialize_document(document)



@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a document",
    description="Creates a new tenant-scoped document.",
)
async def create_document(
    payload: DocumentCreateRequest,
    service: DocumentServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant that will own the document."),
    ],
) -> DocumentResponse:
    """Create a document."""


    try:
        document = await service.create_document(
            tenant_id=tenant_id,
            payload=payload,
        )
    except LookupError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A document with the supplied identifier already exists.",
        ) from error


    return _serialize_document(document)



@router.patch(
    "/{document_id}",
    response_model=DocumentResponse,
    status_code=status.HTTP_200_OK,
    summary="Update a document",
    description="Applies a partial update to a tenant-scoped document.",
)
async def update_document(
    document_id: UUID,
    payload: DocumentUpdateRequest,
    service: DocumentServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant identifier used to scope documents."),
    ],
) -> DocumentResponse:
    """Update a document."""


    if payload.model_dump(exclude_unset=True, exclude_none=True) == {}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="At least one field must be supplied.",
        )


    try:
        document = await service.update_document(
            tenant_id=tenant_id,
            document_id=document_id,
            payload=payload,
        )
    except LookupError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from error


    return _serialize_document(document)



@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    status_code=status.HTTP_200_OK,
    summary="Delete a document",
    description="Deletes a tenant-scoped document by identifier.",
)
async def delete_document(
    document_id: UUID,
    service: DocumentServiceDependency,
    tenant_id: Annotated[
        UUID,
        Query(description="Tenant identifier used to scope documents."),
    ],
) -> DocumentDeleteResponse:
    """Delete a document."""


    try:
        deleted = await service.delete_document(
            tenant_id=tenant_id,
            document_id=document_id,
        )
    except LookupError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from error


    return DocumentDeleteResponse(id=document_id, deleted=deleted)



__all__ = ["router"]