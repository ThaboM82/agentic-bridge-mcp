"""
Document retrieval tools for workflow nodes.


These helpers provide a narrow, node-safe interface to document persistence.
They enforce tenant scoping, validate identifiers, bound batch operations, and
return only the document fields that workflow nodes need.


Security and policy rules:
- Every lookup is tenant-scoped when a tenant identifier is supplied.
- Never expose raw file bytes, storage URLs, signed URLs, or internal storage
  metadata to workflow nodes.
- Never log document content, extracted text, customer PII, or storage paths.
- Treat document IDs as untrusted input and validate them before persistence.
- Keep this module free of workflow policy, retrieval ranking, embedding, and
  LLM logic.
"""


from __future__ import annotations


import logging
from collections.abc import Sequence
from typing import Any
from uuid import UUID, uuid4


from fastmcp import Context, FastMCP
from sqlalchemy.ext.asyncio import AsyncSession


from app.core.constants import MAX_DOCUMENT_BATCH_SIZE
from app.core.exceptions import NotFoundError, ValidationError
from app.core.logging_context import bind_workflow_context
from app.core.utils import truncate_text
from app.crud.document_crud import get_document_or_404
from app.models.documents import DocumentModel
from mcp_server.auth import (
    get_authenticated_principal,
    require_scope,
)
from mcp_server.dependencies import get_workflow_service
from mcp_server.errors import mcp_tool_error_boundary
from mcp_server.middleware import with_mcp_context
from mcp_server.tool_registry import (
    SharedToolManagerCompatibilityShim,
    register_tool_names,
)


logger = logging.getLogger("agentic_bridge.graph.tools.document")


MAX_DOCUMENT_TITLE_CHARS = 500
MAX_DOCUMENT_SUMMARY_CHARS = 2_000
MAX_DOCUMENT_TAG_COUNT = 50
MAX_DOCUMENT_TAG_LENGTH = 100
MAX_DOCUMENT_METADATA_KEYS = 50
MAX_DOCUMENT_METADATA_VALUE_CHARS = 1_000
MAX_DOCUMENT_METADATA_DEPTH = 10


SENSITIVE_METADATA_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "client",
        "client_secret",
        "completion",
        "content",
        "credential",
        "credentials",
        "database_url",
        "document_content",
        "download_url",
        "embedding",
        "file_bytes",
        "file_content",
        "file_url",
        "generated_code",
        "image_url",
        "messages",
        "password",
        "private_key",
        "prompt",
        "raw_content",
        "raw_response",
        "raw_text",
        "refresh_token",
        "secret",
        "signed_url",
        "source_content",
        "storage_path",
        "storage_url",
        "text",
        "token",
        "vector",
    }
)


DOCUMENT_TOOL_FAMILY = "documents"
DOCUMENT_SUMMARY_TOOL_NAME = "get_document_summary"
REQUIRED_DOCUMENT_SCOPE = "documents:read"


DOCUMENT_SUMMARY_SENSITIVE_KEYS = frozenset(
    {
        "content",
        "document_content",
        "embedding",
        "file_bytes",
        "file_content",
        "file_url",
        "raw_content",
        "raw_text",
        "signed_url",
        "source_content",
        "storage_path",
        "storage_url",
        "text",
        "vector",
    }
)


# ---------------------------------------------------------------------------
# Identifier validation
# ---------------------------------------------------------------------------


def _coerce_document_id(
    document_id: str | UUID,
) -> UUID:
    """
    Validate and normalize a document identifier.


    Args:
        document_id: Document identifier supplied by a workflow node.


    Returns:
        A validated UUID.


    Raises:
        ValidationError: If the identifier is missing or invalid.
    """
    if document_id is None:
        raise ValidationError("Document ID is required.")


    if isinstance(document_id, UUID):
        return document_id


    if not isinstance(document_id, str):
        raise ValidationError(
            "Document ID must be a UUID or UUID string."
        )


    normalized_document_id = document_id.strip()


    if not normalized_document_id:
        raise ValidationError("Document ID is required.")


    try:
        return UUID(normalized_document_id)
    except (ValueError, AttributeError, TypeError) as exc:
        raise ValidationError(
            "Document ID must be a valid UUID."
        ) from exc


def _coerce_tenant_id(
    tenant_id: str | UUID | None,
) -> str:
    """
    Validate and normalize a tenant identifier.


    Args:
        tenant_id: Tenant identifier supplied by a workflow node.


    Returns:
        A normalized tenant identifier.


    Raises:
        ValidationError: If the tenant identifier is missing or invalid.
    """
    if tenant_id is None:
        raise ValidationError("Tenant ID is required.")


    if isinstance(tenant_id, UUID):
        return str(tenant_id)


    if not isinstance(tenant_id, str):
        raise ValidationError(
            "Tenant ID must be a UUID or UUID string."
        )


    normalized_tenant_id = tenant_id.strip()


    if not normalized_tenant_id:
        raise ValidationError("Tenant ID is required.")


    try:
        return str(UUID(normalized_tenant_id))
    except (ValueError, AttributeError, TypeError) as exc:
        raise ValidationError(
            "Tenant ID must be a valid UUID."
        ) from exc


def _coerce_document_ids(
    document_ids: Any,
) -> list[UUID]:
    """
    Validate, normalize, and deduplicate document identifiers.


    Args:
        document_ids: A non-empty list of document identifiers.


    Returns:
        A bounded list of unique document UUIDs in request order.


    Raises:
        ValidationError: If the input is not a list, no IDs are supplied, the
            batch is too large, or an identifier is invalid.
    """
    if not isinstance(document_ids, list):
        raise ValidationError(
            "document_ids must be a list."
        )


    if not document_ids:
        raise ValidationError(
            "At least one document ID is required."
        )


    if len(document_ids) > MAX_DOCUMENT_BATCH_SIZE:
        raise ValidationError(
            f"Cannot retrieve more than {MAX_DOCUMENT_BATCH_SIZE} "
            "documents in one workflow operation."
        )


    normalized_ids: list[UUID] = []
    seen_ids: set[UUID] = set()


    for document_id in document_ids:
        normalized_id = _coerce_document_id(document_id)


        if normalized_id in seen_ids:
            continue


        seen_ids.add(normalized_id)
        normalized_ids.append(normalized_id)


    if not normalized_ids:
        raise ValidationError(
            "At least one valid document ID is required."
        )


    return normalized_ids


# ---------------------------------------------------------------------------
# Safe document projections
# ---------------------------------------------------------------------------


def _safe_metadata_value(
    value: Any,
    *,
    depth: int = 0,
) -> Any:
    """
    Sanitize and bound a document metadata value.


    Args:
        value: Metadata value.
        depth: Current recursion depth.


    Returns:
        A JSON-safe metadata value, or ``None`` for unsupported values.
    """
    if depth > MAX_DOCUMENT_METADATA_DEPTH:
        return None


    if value is None or isinstance(value, bool):
        return value


    if isinstance(value, (int, float)):
        return value


    if isinstance(value, str):
        return truncate_text(
            value,
            MAX_DOCUMENT_METADATA_VALUE_CHARS,
        )


    if isinstance(value, dict):
        if len(value) > MAX_DOCUMENT_METADATA_KEYS:
            return None


        sanitized_value: dict[str, Any] = {}


        for key, item in value.items():
            normalized_key = str(key).strip().lower()


            if normalized_key in SENSITIVE_METADATA_KEYS:
                continue


            sanitized_item = _safe_metadata_value(
                item,
                depth=depth + 1,
            )


            if sanitized_item is not None:
                sanitized_value[str(key)] = sanitized_item


        return sanitized_value


    if isinstance(value, (list, tuple, set, frozenset)):
        if len(value) > MAX_DOCUMENT_METADATA_KEYS:
            return None


        sanitized_items = [
            _safe_metadata_value(
                item,
                depth=depth + 1,
            )
            for item in value
        ]


        return [
            item
            for item in sanitized_items
            if item is not None
        ]


    if hasattr(value, "model_dump"):
        return _safe_metadata_value(
            value.model_dump(
                mode="json",
                exclude_none=True,
            ),
            depth=depth + 1,
        )


    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            return None


    try:
        import json


        json.dumps(value)
    except (TypeError, ValueError):
        return None


    return truncate_text(
        str(value),
        MAX_DOCUMENT_METADATA_VALUE_CHARS,
    )


def _safe_metadata(
    metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Return a bounded, workflow-safe copy of document metadata.


    Sensitive keys are removed rather than exposed. Values are recursively
    bounded and converted to JSON-safe representations where possible.


    Args:
        metadata: Untrusted document metadata.


    Returns:
        A sanitized metadata dictionary.
    """
    if not metadata:
        return {}


    if not isinstance(metadata, dict):
        return {}


    sanitized_metadata: dict[str, Any] = {}


    for key, value in list(metadata.items())[:MAX_DOCUMENT_METADATA_KEYS]:
        if not isinstance(key, str):
            continue


        normalized_key = key.strip().lower()


        if not normalized_key:
            continue


        if normalized_key in SENSITIVE_METADATA_KEYS:
            continue


        sanitized_value = _safe_metadata_value(value)


        if sanitized_value is not None:
            sanitized_metadata[key] = sanitized_value


    return sanitized_metadata


def _safe_tags(
    tags: Sequence[str] | None,
) -> list[str]:
    """Return bounded, normalized document tags."""
    if not tags:
        return []


    normalized_tags: list[str] = []
    seen_tags: set[str] = set()


    for tag in list(tags)[:MAX_DOCUMENT_TAG_COUNT]:
        if not isinstance(tag, str):
            continue


        normalized_tag = tag.strip()[:MAX_DOCUMENT_TAG_LENGTH]


        if not normalized_tag:
            continue


        tag_key = normalized_tag.lower()


        if tag_key not in seen_tags:
            seen_tags.add(tag_key)
            normalized_tags.append(normalized_tag)


    return normalized_tags


def get_document_summary(
    document: DocumentModel,
) -> dict[str, Any]:
    """
    Build a workflow-safe summary of a document.


    This projection intentionally excludes raw file bytes, extracted document
    text, storage paths, signed URLs, and internal storage metadata.


    Args:
        document: A tenant-scoped document model instance.


    Returns:
        A dictionary containing safe document metadata for workflow use.
    """
    return {
        "id": str(document.id),
        "document_id": str(document.id),
        "title": truncate_text(
            str(document.title or ""),
            MAX_DOCUMENT_TITLE_CHARS,
        ),
        "summary": truncate_text(
            str(getattr(document, "summary", "") or ""),
            MAX_DOCUMENT_SUMMARY_CHARS,
        ),
        "status": getattr(document, "status", None),
        "document_type": getattr(document, "document_type", None),
        "mime_type": getattr(document, "mime_type", None),
        "file_size_bytes": getattr(document, "file_size_bytes", None),
        "page_count": getattr(document, "page_count", None),
        "tags": _safe_tags(getattr(document, "tags", None)),
        "metadata": _safe_metadata(
            getattr(document, "metadata", None)
        ),
        "created_at": getattr(document, "created_at", None),
        "updated_at": getattr(document, "updated_at", None),
    }


def get_document_summaries(
    documents: Sequence[DocumentModel],
) -> list[dict[str, Any]]:
    """
    Build workflow-safe summaries for multiple documents.


    Args:
        documents: Tenant-scoped document model instances.


    Returns:
        A list of safe document summaries.
    """
    return [
        get_document_summary(document)
        for document in documents
    ]


# ---------------------------------------------------------------------------
# Retrieval helpers
# ---------------------------------------------------------------------------


async def get_document_for_workflow(
    db: AsyncSession,
    document_id: str | UUID,
    *,
    tenant_id: str | UUID | None = None,
    execution_id: str | None = None,
) -> DocumentModel:
    """
    Retrieve a tenant-scoped document for a workflow node.


    Args:
        db: Active database session.
        document_id: Document identifier.
        tenant_id: Tenant identifier used for row-level isolation.
        execution_id: Optional workflow execution ID for traceability.


    Returns:
        The requested document model.


    Raises:
        ValidationError: If identifiers are invalid.
        NotFoundError: If the document does not exist or is not accessible.
    """
    normalized_document_id = _coerce_document_id(document_id)
    normalized_tenant_id = _coerce_tenant_id(tenant_id)


    if execution_id:
        bind_workflow_context(
            execution_id,
            tenant_id=normalized_tenant_id,
        )


    document = await get_document_or_404(
        db,
        normalized_document_id,
        tenant_id=normalized_tenant_id,
    )


    logger.debug(
        "workflow_document_retrieved",
        document_id=str(document.id),
        tenant_id=normalized_tenant_id,
        execution_id=execution_id,
    )


    return document


async def get_documents_for_workflow(
    db: AsyncSession,
    document_ids: Sequence[str | UUID],
    *,
    tenant_id: str | UUID | None = None,
    execution_id: str | None = None,
) -> list[DocumentModel]:
    """
    Retrieve multiple tenant-scoped documents.


    Duplicate identifiers are removed while preserving request order. The
    function fails if any requested document cannot be found, preventing
    partial document sets from silently entering a workflow.


    Args:
        db: Active database session.
        document_ids: Document identifiers.
        tenant_id: Tenant identifier used for row-level isolation.
        execution_id: Optional workflow execution ID for traceability.


    Returns:
        A list of requested document models.


    Raises:
        ValidationError: If identifiers are invalid or the batch is too large.
        NotFoundError: If any requested document cannot be found.
    """
    normalized_document_ids = _coerce_document_ids(document_ids)
    normalized_tenant_id = _coerce_tenant_id(tenant_id)


    if execution_id:
        bind_workflow_context(
            execution_id,
            tenant_id=normalized_tenant_id,
        )


    documents: list[DocumentModel] = []


    for document_id in normalized_document_ids:
        documents.append(
            await get_document_for_workflow(
                db,
                document_id,
                tenant_id=normalized_tenant_id,
                execution_id=execution_id,
            )
        )


    logger.debug(
        "workflow_documents_retrieved",
        document_count=len(documents),
        tenant_id=normalized_tenant_id,
        execution_id=execution_id,
    )


    return documents


async def get_document_summary_for_workflow(
    db: AsyncSession,
    document_id: str | UUID,
    *,
    tenant_id: str | UUID | None = None,
    execution_id: str | None = None,
) -> dict[str, Any]:
    """
    Retrieve a workflow-safe summary for one document.


    Args:
        db: Active database session.
        document_id: Document identifier.
        tenant_id: Tenant identifier used for row-level isolation.
        execution_id: Optional workflow execution ID for traceability.


    Returns:
        A workflow-safe document summary.


    Raises:
        ValidationError: If identifiers are invalid.
        NotFoundError: If the document does not exist or is not accessible.
    """
    document = await get_document_for_workflow(
        db,
        document_id,
        tenant_id=tenant_id,
        execution_id=execution_id,
    )


    return get_document_summary(document)


async def get_document_summaries_for_workflow(
    db: AsyncSession,
    document_ids: Sequence[str | UUID],
    *,
    tenant_id: str | UUID | None = None,
    execution_id: str | None = None,
) -> list[dict[str, Any]]:
    """
    Retrieve workflow-safe summaries for multiple documents.


    Args:
        db: Active database session.
        document_ids: Document identifiers.
        tenant_id: Tenant identifier used for row-level isolation.
        execution_id: Optional workflow execution ID for traceability.


    Returns:
        A list of workflow-safe document summaries.


    Raises:
        ValidationError: If identifiers are invalid or the batch is too large.
        NotFoundError: If any requested document cannot be found.
    """
    documents = await get_documents_for_workflow(
        db,
        document_ids,
        tenant_id=tenant_id,
        execution_id=execution_id,
    )


    return get_document_summaries(documents)


def generate_document_tool_call_id() -> str:
    """
    Generate a stable, non-sensitive tool-call correlation ID.


    Workflow nodes can use this ID in logs and provider telemetry without
    exposing document content or customer identifiers.
    """
    return f"doc_tool_{uuid4()}"


# ---------------------------------------------------------------------------
# MCP tool registration
# ---------------------------------------------------------------------------


def _safe_document_summary_payload(
    result: Any,
) -> dict[str, Any]:
    """
    Convert a workflow-service document summary into a safe MCP payload.


    Args:
        result: Document summary returned by the workflow service.


    Returns:
        A JSON-safe dictionary without sensitive document fields.
    """
    if isinstance(result, dict):
        payload = dict(result)
    else:
        payload = {
            "document_id": getattr(result, "document_id", None),
            "title": getattr(result, "title", None),
            "status": getattr(result, "status", None),
            "citation_count": getattr(result, "citation_count", None),
        }


        if payload["document_id"] is None:
            document_id = getattr(result, "id", None)


            if document_id is not None:
                payload["document_id"] = str(document_id)


    for key in DOCUMENT_SUMMARY_SENSITIVE_KEYS:
        payload.pop(key, None)


    return payload


def register_document_tools(
    mcp: FastMCP,
) -> None:
    """
    Register document MCP tools.


    Args:
        mcp: FastMCP server instance.
    """

    @mcp.tool()
    @mcp_tool_error_boundary
    async def get_document_summary(
        document_id: str,
        context: Context | None = None,
    ) -> dict[str, Any]:
        """
        Retrieve a workflow-safe summary for a document.


        Args:
            document_id: Document identifier.
            context: MCP request context.


        Returns:
            A sanitized document summary without document content, storage
            paths, signed URLs, or internal storage metadata.


        Raises:
            AuthenticationError: If the caller is not authenticated.
            AuthorizationError: If the caller lacks document-read permission.
            ValidationError: If the document identifier is invalid.
            NotFoundError: If the document cannot be found.
        """
        principal = await get_authenticated_principal(context)

        require_scope(
            principal,
            scope=REQUIRED_DOCUMENT_SCOPE,
        )

        normalized_document_id = _coerce_document_id(document_id)

        workflow_service = get_workflow_service()

        async def retrieve_summary() -> Any:
            """
            Execute the tenant-scoped document-summary lookup.
            """
            return await workflow_service.get_document_summary(
                document_id=normalized_document_id,
                tenant_id=principal.tenant_id,
            )

        result = await with_mcp_context(
            retrieve_summary,
            principal=principal,
            tool_name=DOCUMENT_SUMMARY_TOOL_NAME,
        )

        safe_summary = _safe_document_summary_payload(result)

        logger.info(
            "mcp_document_summary_completed",
            extra={
                "tenant_id": principal.tenant_id,
                "user_id": principal.user_id,
                "document_id": str(normalized_document_id),
            },
        )

        return safe_summary

    register_tool_names(
        [
            DOCUMENT_SUMMARY_TOOL_NAME,
        ],
        family=DOCUMENT_TOOL_FAMILY,
    )

    if not isinstance(
        getattr(mcp, "_tool_manager", None),
        SharedToolManagerCompatibilityShim,
    ):
        mcp._tool_manager = SharedToolManagerCompatibilityShim()

    logger.info(
        "document_tools_registered",
        extra={
            "tool_family": DOCUMENT_TOOL_FAMILY,
            "tool_count": 1,
        },
    )