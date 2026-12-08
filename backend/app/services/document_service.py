"""
Document service for AgenticBridge.


This module owns document ingestion, persistence, semantic search, and
workflow-oriented document summaries. API routers and workflow nodes should
not construct database queries or call embedding providers directly.
"""


from __future__ import annotations


import asyncio
import logging
import math
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from typing import Any, Sequence


from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession


from app.core.database import AsyncSessionLocal
from app.models import Document, DocumentChunk
from app.schemas.documents import DocumentCreate
from app.schemas.search import SearchQuery, SearchResultItem
from app.services.embedding_service import embedding_service



logger = logging.getLogger(__name__)



TERMINAL_JOB_STATUSES = {
    "completed",
    "failed",
    "cancelled",
    "partially_completed",
}



class DocumentServiceError(Exception):
    """Base error for document service failures."""



class EmbeddingError(DocumentServiceError):
    """Raised when an embedding cannot be generated."""



class DocumentPersistenceError(DocumentServiceError):
    """Raised when a document cannot be persisted or queried."""



class DocumentService:
    """
    Creates, stores, and searches document embeddings.


    This service owns document business logic. API routers should not call
    embedding providers or construct database queries directly.
    """


    def __init__(
        self,
        embeddings=embedding_service,
        default_min_similarity: float = 0.0,
    ) -> None:
        self.embeddings = embeddings
        self.default_min_similarity = default_min_similarity


    @staticmethod
    def _normalize_text(text: str) -> str:
        """Normalize whitespace before embedding or storage."""
        return " ".join(text.split())


    @staticmethod
    def _build_metadata(
        payload: DocumentCreate,
    ) -> dict[str, Any]:
        """
        Build stable document metadata.


        Extend this with tenant_id, source_url, document_type, and ACL data
        as AgenticBridge grows.
        """
        return {
            "source": payload.model_extra.get("source", "manual"),
            "ingested_at": datetime.now(timezone.utc).isoformat(),
        }


    async def create_document(
        self,
        db: AsyncSession,
        payload: DocumentCreate,
    ) -> DocumentChunk:
        """
        Generate an embedding and persist a document chunk.


        The database transaction is rolled back if embedding generation or
        persistence fails, preventing a partially written record.
        """
        content = self._normalize_text(payload.content)


        if not content:
            raise ValueError("Document content cannot be empty.")


        try:
            vector = await self.embeddings.generate_embedding(content)
        except Exception as exc:
            logger.exception(
                "Embedding generation failed for document title=%r",
                payload.title,
            )
            raise EmbeddingError(
                "Unable to generate document embedding."
            ) from exc


        document = DocumentChunk(
            title=payload.title.strip(),
            content=content,
            embedding=vector,
            document_metadata=self._build_metadata(payload),
        )


        try:
            db.add(document)
            await db.commit()
            await db.refresh(document)
        except SQLAlchemyError as exc:
            await db.rollback()
            logger.exception(
                "Failed to persist document title=%r", payload.title
            )
            raise DocumentPersistenceError(
                "Unable to store document."
            ) from exc


        logger.info(
            "Created document id=%s title=%r embedding_dimensions=%s",
            document.id,
            document.title,
            len(vector),
        )


        return document


    async def create_documents(
        self,
        db: AsyncSession,
        payloads: Sequence[DocumentCreate],
    ) -> list[DocumentChunk]:
        """
        Ingest multiple documents in one database transaction.


        Embeddings are generated first. If any embedding fails, no documents
        are written.
        """
        if not payloads:
            return []


        normalized_payloads: list[DocumentCreate] = []


        for payload in payloads:
            content = self._normalize_text(payload.content)


            if not content:
                raise ValueError(
                    f"Document content cannot be empty for title={payload.title!r}."
                )


            normalized_payloads.append(
                payload.model_copy(update={"content": content})
            )


        try:
            vectors = await self.embeddings.generate_embeddings(
                [payload.content for payload in normalized_payloads]
            )
        except Exception as exc:
            logger.exception(
                "Batch embedding generation failed for %s documents.",
                len(normalized_payloads),
            )
            raise EmbeddingError(
                "Unable to generate embeddings for document batch."
            ) from exc


        documents = [
            DocumentChunk(
                title=payload.title.strip(),
                content=payload.content,
                embedding=vector,
                document_metadata=self._build_metadata(payload),
            )
            for payload, vector in zip(
                normalized_payloads,
                vectors,
                strict=True,
            )
        ]


        try:
            db.add_all(documents)
            await db.commit()


            for document in documents:
                await db.refresh(document)
        except SQLAlchemyError as exc:
            await db.rollback()
            logger.exception(
                "Failed to persist document batch of size=%s",
                len(documents),
            )
            raise DocumentPersistenceError(
                "Unable to store document batch."
            ) from exc


        logger.info("Created %s document chunks.", len(documents))
        return documents


    async def search_documents(
        self,
        db: AsyncSession,
        payload: SearchQuery,
        min_similarity: float | None = None,
    ) -> list[SearchResultItem]:
        """
        Perform semantic search using pgvector cosine distance.


        Cosine distance ranges from 0 (identical direction) to 2 (opposite
        direction). Similarity is reported as `1 - distance`.
        """
        query = self._normalize_text(payload.query)


        if not query:
            raise ValueError("Search query cannot be empty.")


        threshold = (
            self.default_min_similarity
            if min_similarity is None
            else min_similarity
        )


        if not 0.0 <= threshold <= 1.0:
            raise ValueError("min_similarity must be between 0.0 and 1.0.")


        try:
            query_vector = await self.embeddings.generate_embedding(query)
        except Exception as exc:
            logger.exception(
                "Query embedding generation failed query=%r", payload.query
            )
            raise EmbeddingError(
                "Unable to generate search embedding."
            ) from exc


        distance = DocumentChunk.embedding.cosine_distance(query_vector)


        statement = (
            select(DocumentChunk, distance.label("distance"))
            .order_by(distance)
            .limit(payload.limit)
        )


        try:
            result = await db.execute(statement)
            rows = result.all()
        except SQLAlchemyError as exc:
            logger.exception("Semantic search query failed.")
            raise DocumentPersistenceError(
                "Unable to execute semantic search."
            ) from exc


        results: list[SearchResultItem] = []


        for document, row_distance in rows:
            similarity = 1.0 - float(row_distance)


            if similarity < threshold:
                continue


            results.append(
                SearchResultItem(
                    id=document.id,
                    title=document.title,
                    content=document.content,
                    similarity_score=similarity,
                )
            )


        logger.info(
            "Semantic search completed query_length=%s limit=%s results=%s",
            len(query),
            payload.limit,
            len(results),
        )


        return results


    async def get_document(
        self,
        db: AsyncSession,
        document_id: int,
    ) -> DocumentChunk | None:
        """Retrieve one document by ID."""
        statement = select(DocumentChunk).where(
            DocumentChunk.id == document_id
        )


        try:
            result = await db.execute(statement)
            return result.scalar_one_or_none()
        except SQLAlchemyError as exc:
            logger.exception(
                "Failed to retrieve document id=%s", document_id
            )
            raise DocumentPersistenceError(
                "Unable to retrieve document."
            ) from exc


    async def list_documents(
        self,
        db: AsyncSession,
        skip: int = 0,
        limit: int = 25,
    ) -> list[DocumentChunk]:
        """Return a deterministic, paginated list of documents."""
        if skip < 0:
            raise ValueError("skip must be greater than or equal to 0.")


        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100.")


        statement = (
            select(DocumentChunk)
            .order_by(
                DocumentChunk.created_at.desc(),
                DocumentChunk.id.desc(),
            )
            .offset(skip)
            .limit(limit)
        )


        try:
            result = await db.execute(statement)
            return list(result.scalars().all())
        except SQLAlchemyError as exc:
            logger.exception("Failed to list documents.")
            raise DocumentPersistenceError(
                "Unable to list documents."
            ) from exc



class BatchIngestionService:
    """
    Coordinates asynchronous document-ingestion jobs.


    This initial implementation retains job progress in process memory. A
    production deployment should replace this with a durable queue and
    database-backed job store.
    """


    def __init__(self) -> None:
        self._jobs: dict[str, dict[str, Any]] = {}


    @staticmethod
    def _calculate_batch_count(
        total_documents: int,
        batch_size: int,
    ) -> int:
        """Calculate the number of embedding batches for a job."""
        return max(
            1,
            math.ceil(total_documents / batch_size),
        )


    @staticmethod
    def _public_job_snapshot(
        job: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Return only safe, client-facing ingestion-job fields.


        Internal debugging data, provider errors, credentials, stack traces,
        and raw job results are intentionally excluded.
        """
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "total_documents": job["total_documents"],
            "processed_documents": job["processed_documents"],
            "failed_documents": job["failed_documents"],
            "skipped_documents": job["skipped_documents"],
            "current_batch": job["current_batch"],
            "total_batches": job["total_batches"],
            "progress_percent": job["progress_percent"],
        }


    async def create_job(
        self,
        payload: Any,
        *,
        current_user: Any | None = None,
    ) -> dict[str, Any]:
        """
        Create and queue an asynchronous ingestion job.


        Args:
            payload: Validated batch-ingestion request.
            current_user: Authenticated user initiating the job.


        Returns:
            A dictionary matching `IngestionJobResponse`.


        Raises:
            ValueError: If the batch contains no documents.
        """
        documents = list(payload.documents)


        if not documents:
            raise ValueError(
                "At least one document is required."
            )


        job_id = f"ingest_{uuid.uuid4().hex[:12]}"
        now = datetime.now(timezone.utc)
        total_batches = self._calculate_batch_count(
            len(documents),
            payload.batch_size,
        )


        job = {
            "job_id": job_id,
            "status": "queued",
            "total_documents": len(documents),
            "processed_documents": 0,
            "failed_documents": 0,
            "skipped_documents": 0,
            "current_batch": 0,
            "total_batches": total_batches,
            "progress_percent": 0,
            "error_message": None,
            "result": None,
            "created_at": now,
            "updated_at": now,
        }


        self._jobs[job_id] = job


        logger.info(
            "Batch ingestion job created.",
            extra={
                "job_id": job_id,
                "document_count": len(documents),
                "total_batches": total_batches,
            },
        )


        return dict(job)


    async def get_job(
        self,
        job_id: str,
    ) -> dict[str, Any]:
        """
        Retrieve an ingestion job by ID.


        Args:
            job_id: Ingestion-job identifier.


        Returns:
            A dictionary matching `IngestionJobResponse`.


        Raises:
            KeyError: If the job does not exist.
        """
        job = self._jobs.get(job_id)


        if job is None:
            raise KeyError(
                "Ingestion job not found."
            )


        return dict(job)


    async def stream_job(
        self,
        job_id: str,
    ) -> AsyncIterator[dict[str, Any]]:
        """
        Stream the current state of an ingestion job as SSE-compatible events.


        The first event is always `connected`. A known terminal job emits one
        terminal event. A known non-terminal job emits one progress event. An
        unknown job emits an `error` event after connection.


        Error messages, internal diagnostics, raw results, and credentials are
        intentionally excluded from stream payloads.
        """
        yield {
            "event": "connected",
            "job_id": job_id,
        }


        job = self._jobs.get(job_id)


        if job is None:
            yield {
                "event": "error",
                "error": "Ingestion job not found",
            }
            return


        snapshot = self._public_job_snapshot(job)
        status = snapshot["status"]


        if status in TERMINAL_JOB_STATUSES:
            event_name = status
        else:
            event_name = "progress"


        yield {
            "event": event_name,
            **snapshot,
        }



async def get_document_summary_for_workflow(
    *,
    tenant_id: uuid.UUID | str,
    document_id: uuid.UUID | str,
    execution_id: uuid.UUID | str | None = None,
) -> dict[str, Any]:
    """
    Return a bounded ingestion summary for one tenant-scoped document.


    This function is used by the LangGraph ingestion node. It does not
    generate embeddings or perform retrieval; retrieval matches are initially
    empty and can be populated by a dedicated retrieval stage.


    Args:
        tenant_id: Tenant that owns the document.
        document_id: Identifier of the document to summarize.
        execution_id: Optional workflow correlation identifier.


    Returns:
        A workflow-compatible document summary, or an empty dictionary when
        the document cannot be found in the requested tenant scope.


    Raises:
        ValueError: If an identifier is invalid.
        DocumentPersistenceError: If the document cannot be loaded.
    """


    def _parse_id(
        value: uuid.UUID | str,
        field_name: str,
    ) -> uuid.UUID:
        """Validate and normalize a UUID identifier."""
        if isinstance(value, uuid.UUID):
            return value


        if not isinstance(value, str):
            raise ValueError(
                f"{field_name} must be a UUID or UUID string."
            )


        try:
            return uuid.UUID(value.strip())
        except ValueError:
            raise ValueError(
                f"{field_name} must be a valid UUID."
            ) from None


    owner_id = _parse_id(tenant_id, "tenant_id")
    target_document_id = _parse_id(document_id, "document_id")


    statement = select(Document).where(
        Document.id == target_document_id,
        Document.tenant_id == owner_id,
    )


    try:
        async with AsyncSessionLocal() as session:
            result = await session.execute(statement)
            document = result.scalar_one_or_none()


    except SQLAlchemyError as exc:
        logger.exception(
            "workflow_document_summary_query_failed",
            extra={
                "execution_id": execution_id,
                "tenant_id": str(owner_id),
                "document_id": str(target_document_id),
            },
        )
        raise DocumentPersistenceError(
            "Unable to load document for workflow ingestion."
        ) from exc


    if document is None:
        logger.warning(
            "workflow_document_not_found",
            extra={
                "execution_id": execution_id,
                "tenant_id": str(owner_id),
                "document_id": str(target_document_id),
            },
        )
        return {}


    summary_text = document.description or document.title or ""
    summary_text = " ".join(summary_text.split())[:8_000]


    return {
        "document_id": str(document.id),
        "title": document.title,
        "summary": summary_text,
        "source": document.source,
        "document_type": document.document_type,
        "metadata": document.metadata_json or {},
        "retrieval_matches": [],
    }



document_service = DocumentService()
batch_ingestion_service = BatchIngestionService()



__all__ = [
    "BatchIngestionService",
    "DocumentService",
    "DocumentServiceError",
    "EmbeddingError",
    "DocumentPersistenceError",
    "batch_ingestion_service",
    "document_service",
    "get_document_summary_for_workflow",
]