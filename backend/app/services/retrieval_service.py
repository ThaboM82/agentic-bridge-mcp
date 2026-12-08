"""
Retrieval service for tenant-scoped semantic and hybrid knowledge search.

This service combines pgvector cosine similarity with lightweight keyword
matching. All searches are constrained to the caller's tenant and operate on
active, non-archived document embeddings.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Sequence
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ValidationError
from app.models.vector_model import DocumentEmbedding
from app.services.embedding_service import (
    EmbeddingError,
    embedding_service,
)


logger = logging.getLogger(
    "agentic_bridge.services.retrieval"
)


@dataclass(frozen=True)
class RetrievalResult:
    """A normalized retrieval result returned to the API layer."""

    chunk_id: UUID
    document_id: UUID
    title: str
    content: str
    score: float
    document_type: str | None
    source: str | None
    metadata: dict[str, Any]


class RetrievalService:
    """
    Tenant-scoped semantic and hybrid retrieval service.

    Semantic search uses pgvector cosine distance. Hybrid search combines that
    similarity score with a deterministic keyword-overlap score.
    """

    @staticmethod
    def _normalize_query(
        query: str,
    ) -> str:
        """Validate and normalize a retrieval query."""
        if not isinstance(
            query,
            str,
        ):
            raise ValidationError(
                "query must be a string."
            )

        normalized_query = " ".join(
            query.split(),
        )

        if not normalized_query:
            raise ValidationError(
                "query must not be empty."
            )

        if len(normalized_query) > 2_000:
            raise ValidationError(
                "query must not exceed 2,000 characters."
            )

        return normalized_query

    @staticmethod
    def _normalize_top_k(
        top_k: int,
    ) -> int:
        """Validate the requested result count."""
        if not isinstance(
            top_k,
            int,
        ) or isinstance(
            top_k,
            bool,
        ):
            raise ValidationError(
                "top_k must be an integer."
            )

        if top_k < 1 or top_k > 50:
            raise ValidationError(
                "top_k must be between 1 and 50."
            )

        return top_k

    @staticmethod
    def _normalize_filters(
        document_type: str | None,
        source: str | None,
        created_after: datetime | None,
        created_before: datetime | None,
        metadata_filters: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Validate optional retrieval filters."""
        if document_type is not None and not isinstance(
            document_type,
            str,
        ):
            raise ValidationError(
                "document_type must be a string."
            )

        if source is not None and not isinstance(
            source,
            str,
        ):
            raise ValidationError(
                "source must be a string."
            )

        if created_after is not None and not isinstance(
            created_after,
            datetime,
        ):
            raise ValidationError(
                "created_after must be a datetime."
            )

        if created_before is not None and not isinstance(
            created_before,
            datetime,
        ):
            raise ValidationError(
                "created_before must be a datetime."
            )

        if (
            created_after is not None
            and created_before is not None
            and created_after > created_before
        ):
            raise ValidationError(
                "created_after must not be later than created_before."
            )

        if metadata_filters is None:
            return {}

        if not isinstance(
            metadata_filters,
            dict,
        ):
            raise ValidationError(
                "metadata_filters must be a dictionary."
            )

        return metadata_filters

    @staticmethod
    def _extract_query_terms(
        query: str,
    ) -> list[str]:
        """Extract lowercase alphanumeric terms from a query."""
        return [
            term
            for term in re.findall(
                r"[a-z0-9]+",
                query.lower(),
            )
            if len(term) > 1
        ]

    @staticmethod
    def _keyword_score(
        query: str,
        title: str | None,
        content: str,
    ) -> float:
        """
        Calculate a deterministic keyword-overlap score.

        The score is the proportion of unique query terms found in the title or
        content. It is intentionally simple, transparent, and database-free.
        """
        query_terms = set(
            RetrievalService._extract_query_terms(
                query,
            )
        )

        if not query_terms:
            return 0.0

        searchable_text = " ".join(
            (
                title or "",
                content or "",
            ),
        ).lower()

        matched_terms = {
            term
            for term in query_terms
            if re.search(
                rf"\b{re.escape(term)}\b",
                searchable_text,
            )
        }

        return (
            len(matched_terms)
            / len(query_terms)
        )

    @staticmethod
    def _distance_to_score(
        distance: float | None,
    ) -> float:
        """Convert pgvector cosine distance to a 0-1 relevance score."""
        if distance is None:
            return 0.0

        return max(
            0.0,
            min(
                1.0,
                1.0 - float(distance),
            ),
        )

    async def _semantic_candidates(
        self,
        db: AsyncSession,
        tenant_id: str | UUID,
        query: str,
        top_k: int,
        document_type: str | None,
        source: str | None,
        created_after: datetime | None,
        created_before: datetime | None,
        metadata_filters: dict[str, Any] | None,
    ) -> list[
        tuple[
            DocumentEmbedding,
            float,
        ]
    ]:
        """Return semantic candidates ordered by cosine similarity."""
        normalized_query = self._normalize_query(
            query,
        )
        normalized_top_k = self._normalize_top_k(
            top_k,
        )
        normalized_filters = self._normalize_filters(
            document_type=document_type,
            source=source,
            created_after=created_after,
            created_before=created_before,
            metadata_filters=metadata_filters,
        )

        try:
            query_embedding = (
                await embedding_service.generate_embedding(
                    normalized_query,
                )
            )
        except EmbeddingError as exc:
            logger.exception(
                "Query embedding generation failed.",
                extra={
                    "tenant_id": str(
                        tenant_id,
                    ),
                },
            )

            raise ValidationError(
                "Unable to generate a query embedding."
            ) from exc

        filters = [
            DocumentEmbedding.tenant_id
            == tenant_id,
            DocumentEmbedding.is_active.is_(True),
            DocumentEmbedding.is_archived.is_(False),
            DocumentEmbedding.embedding_status
            == "ready",
        ]

        if document_type is not None:
            filters.append(
                DocumentEmbedding.document_type
                == document_type,
            )

        if source is not None:
            filters.append(
                DocumentEmbedding.source
                == source,
            )

        if created_after is not None:
            filters.append(
                DocumentEmbedding.created_at
                >= created_after,
            )

        if created_before is not None:
            filters.append(
                DocumentEmbedding.created_at
                <= created_before,
            )

        if normalized_filters:
            filters.append(
                DocumentEmbedding.metadata_json.contains(
                    normalized_filters,
                ),
            )

        stmt = (
            select(
                DocumentEmbedding,
                DocumentEmbedding.embedding.cosine_distance(
                    query_embedding,
                ).label(
                    "cosine_distance",
                ),
            )
            .where(*filters)
            .order_by(
                DocumentEmbedding.embedding.cosine_distance(
                    query_embedding,
                ).asc(),
            )
            .limit(normalized_top_k)
        )

        result = await db.execute(stmt)
        rows = result.all()

        return [
            (
                record,
                self._distance_to_score(
                    distance,
                ),
            )
            for record, distance in rows
        ]

    @staticmethod
    def _to_retrieval_result(
        record: DocumentEmbedding,
        score: float,
    ) -> RetrievalResult:
        """Convert an embedding record into an API retrieval result."""
        return RetrievalResult(
            chunk_id=record.id,
            document_id=record.document_id
            or record.id,
            title=record.title
            or "",
            content=record.content,
            score=round(
                float(score),
                6,
            ),
            document_type=record.document_type,
            source=record.source,
            metadata=record.metadata_json
            or {},
        )

    async def semantic_search(
        self,
        db: AsyncSession,
        *,
        tenant_id: str | UUID,
        query: str,
        top_k: int = 5,
        document_type: str | None = None,
        source: str | None = None,
        created_after: datetime | None = None,
        created_before: datetime | None = None,
        metadata_filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        """Perform tenant-scoped semantic retrieval."""
        candidates = await self._semantic_candidates(
            db,
            tenant_id=tenant_id,
            query=query,
            top_k=top_k,
            document_type=document_type,
            source=source,
            created_after=created_after,
            created_before=created_before,
            metadata_filters=metadata_filters,
        )

        return [
            self._to_retrieval_result(
                record,
                score,
            )
            for record, score in candidates
        ]

    async def hybrid_search(
        self,
        db: AsyncSession,
        *,
        tenant_id: str | UUID,
        query: str,
        top_k: int = 5,
        keyword_weight: float = 0.3,
        semantic_weight: float = 0.7,
        document_type: str | None = None,
        source: str | None = None,
        created_after: datetime | None = None,
        created_before: datetime | None = None,
        metadata_filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        """Perform tenant-scoped hybrid semantic and keyword retrieval."""
        if not isinstance(
            keyword_weight,
            (int, float),
        ) or isinstance(
            keyword_weight,
            bool,
        ):
            raise ValidationError(
                "keyword_weight must be a number."
            )

        if not isinstance(
            semantic_weight,
            (int, float),
        ) or isinstance(
            semantic_weight,
            bool,
        ):
            raise ValidationError(
                "semantic_weight must be a number."
            )

        if keyword_weight < 0 or keyword_weight > 1:
            raise ValidationError(
                "keyword_weight must be between 0.0 and 1.0."
            )

        if semantic_weight < 0 or semantic_weight > 1:
            raise ValidationError(
                "semantic_weight must be between 0.0 and 1.0."
            )

        total_weight = (
            keyword_weight
            + semantic_weight
        )

        if total_weight <= 0:
            raise ValidationError(
                "At least one of keyword_weight or semantic_weight "
                "must be greater than zero."
            )

        normalized_top_k = self._normalize_top_k(
            top_k,
        )

        candidates = await self._semantic_candidates(
            db,
            tenant_id=tenant_id,
            query=query,
            top_k=max(
                normalized_top_k * 3,
                10,
            ),
            document_type=document_type,
            source=source,
            created_after=created_after,
            created_before=created_before,
            metadata_filters=metadata_filters,
        )

        scored_results: list[
            RetrievalResult
        ] = []

        for record, semantic_score in candidates:
            keyword_score = self._keyword_score(
                query,
                record.title,
                record.content,
            )

            combined_score = (
                (
                    semantic_weight
                    * semantic_score
                    + keyword_weight
                    * keyword_score
                )
                / total_weight
            )

            scored_results.append(
                self._to_retrieval_result(
                    record,
                    combined_score,
                ),
            )

        scored_results.sort(
            key=lambda result: result.score,
            reverse=True,
        )

        return scored_results[
            :normalized_top_k
        ]

    async def suggest_queries(
        self,
        db: AsyncSession,
        *,
        tenant_id: str | UUID,
        query: str,
        limit: int = 5,
    ) -> list[str]:
        """Return lightweight, tenant-safe query suggestions."""
        normalized_query = self._normalize_query(
            query,
        )

        if not isinstance(
            limit,
            int,
        ) or isinstance(
            limit,
            bool,
        ):
            raise ValidationError(
                "limit must be an integer."
            )

        if limit < 1 or limit > 20:
            raise ValidationError(
                "limit must be between 1 and 20."
            )

        terms = self._extract_query_terms(
            normalized_query,
        )

        if not terms:
            return []

        primary_term = terms[0]

        suggestions = [
            f"{normalized_query} overview",
            f"{normalized_query} summary",
            f"{normalized_query} {primary_term} details",
            f"latest {primary_term} information",
            f"{primary_term} key findings",
        ]

        unique_suggestions: list[str] = []

        for suggestion in suggestions:
            if (
                suggestion
                not in unique_suggestions
            ):
                unique_suggestions.append(
                    suggestion,
                )

        return unique_suggestions[:limit]


retrieval_service = RetrievalService()


__all__ = [
    "RetrievalResult",
    "RetrievalService",
    "retrieval_service",
]