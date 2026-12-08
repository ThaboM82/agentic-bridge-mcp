"""
Compatibility helpers for creating and searching document chunks.

Prefer importing concrete service modules directly for new application code.
These helpers remain available for existing callers.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.documents import (
    EMBEDDING_DIMENSIONS,
    Document,
    DocumentChunk,
)


def _parse_uuid(value: UUID | str, field_name: str) -> UUID:
    """Validate and normalize a UUID without exposing its value."""
    if isinstance(value, UUID):
        return value

    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a UUID or UUID string.")

    try:
        return UUID(value.strip())
    except ValueError:
        raise ValueError(
            f"{field_name} must be a valid UUID."
        ) from None


def _validate_embedding(
    embedding: Sequence[float],
) -> list[float]:
    """Validate a finite, nonzero vector against the stored dimensions."""
    if isinstance(embedding, (str, bytes)) or not isinstance(
        embedding, Sequence
    ):
        raise ValueError("embedding must be a sequence of numbers.")

    if len(embedding) != EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"embedding must contain {EMBEDDING_DIMENSIONS} values."
        )

    values: list[float] = []

    for value in embedding:
        if isinstance(value, (bool, str, bytes)):
            raise ValueError("embedding must contain finite numbers.")

        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                "embedding must contain finite numbers."
            ) from None

        if not math.isfinite(number):
            raise ValueError("embedding must contain finite numbers.")

        values.append(number)

    if not any(value != 0.0 for value in values):
        raise ValueError(
            "embedding must not be a zero vector for cosine search."
        )

    return values


async def create_document(
    db: AsyncSession,
    document_id: UUID | str,
    content: str,
    chunk_index: int = 0,
    embedding: Sequence[float] | None = None,
    meta_data: Mapping[str, Any] | None = None,
    *,
    tenant_id: UUID | str | None = None,
    title: str | None = None,
) -> DocumentChunk:
    """
    Create and commit one chunk belonging to an existing document.

    If tenant_id is supplied, the parent lookup enforces that tenant.
    Otherwise, ownership is inherited from the parent document. Callers
    remain responsible for authorizing access to the parent document.

    This helper commits the session, including any other pending changes.
    It does not update document chunk/embedding counters.
    """
    parent_id = _parse_uuid(document_id, "document_id")

    if not isinstance(content, str) or not content.strip():
        raise ValueError("content must be a non-empty string.")

    if (
        isinstance(chunk_index, bool)
        or not isinstance(chunk_index, int)
        or chunk_index < 0
    ):
        raise ValueError("chunk_index must be a non-negative integer.")

    if meta_data is not None and not isinstance(meta_data, Mapping):
        raise ValueError("meta_data must be a mapping or None.")

    if title is not None and (
        not isinstance(title, str)
        or not title.strip()
        or len(title.strip()) > 300
    ):
        raise ValueError(
            "title must be a non-empty string of at most 300 characters."
        )

    vector = (
        _validate_embedding(embedding)
        if embedding is not None
        else None
    )

    statement = select(Document).where(Document.id == parent_id)

    if tenant_id is not None:
        owner_id = _parse_uuid(tenant_id, "tenant_id")
        statement = statement.where(Document.tenant_id == owner_id)

    result = await db.execute(statement)
    parent = result.scalar_one_or_none()

    if parent is None:
        raise ValueError(
            "Parent document was not found in the requested scope."
        )

    if parent.is_deleted or parent.is_expired:
        raise ValueError(
            "Cannot add chunks to a deleted or expired document."
        )

    chunk_title = title.strip() if title is not None else parent.title

    if not isinstance(chunk_title, str) or not chunk_title.strip():
        raise ValueError("Parent document must have a valid title.")

    db_chunk = DocumentChunk(
        document_id=parent.id,
        tenant_id=parent.tenant_id,
        title=chunk_title,
        content=content,
        chunk_index=chunk_index,
        embedding=vector,
        embedding_dimensions=(
            EMBEDDING_DIMENSIONS if vector is not None else None
        ),
        embedding_status="ready" if vector is not None else "pending",
        meta_data=dict(meta_data) if meta_data is not None else {},
        is_active=True,
    )

    try:
        db.add(db_chunk)
        await db.commit()
    except Exception:
        await db.rollback()
        raise

    # A refresh failure cannot undo an already successful commit.
    await db.refresh(db_chunk)
    return db_chunk


async def search_documents(
    db: AsyncSession,
    query_embedding: Sequence[float],
    limit: int = 5,
    *,
    tenant_id: UUID | str,
) -> list[DocumentChunk]:
    """
    Return active, ready chunks in nearest-first cosine-distance order.

    Results are scoped to the requested tenant and exclude chunks whose
    parent document is deleted or expired.

    Returns ORM chunks, not similarity-score dictionaries.
    """
    owner_id = _parse_uuid(tenant_id, "tenant_id")
    vector = _validate_embedding(query_embedding)

    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not 1 <= limit <= 50
    ):
        raise ValueError("limit must be an integer between 1 and 50.")

    distance = DocumentChunk.embedding.cosine_distance(vector)

    statement = (
        select(DocumentChunk)
        .join(
            Document,
            Document.id == DocumentChunk.document_id,
        )
        .where(
            DocumentChunk.tenant_id == owner_id,
            Document.tenant_id == owner_id,
            DocumentChunk.is_active.is_(True),
            DocumentChunk.embedding_status == "ready",
            DocumentChunk.embedding.is_not(None),
            Document.deleted_at.is_(None),
            (
                Document.retention_expires_at.is_(None)
                | (Document.retention_expires_at > func.now())
            ),
        )
        .order_by(distance)
        .limit(limit)
    )

    result = await db.execute(statement)
    return list(result.scalars().all())


__all__ = [
    "create_document",
    "search_documents",
]