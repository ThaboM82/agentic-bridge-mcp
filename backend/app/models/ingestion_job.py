"""
Asynchronous ingestion-job database models.

Tracks tenant-scoped ingestion batches, per-document outcomes, attempts,
worker progress, cancellation requests, idempotency, and audit events.

Compatibility:
- Existing tables, columns, indexes, relationships, and UUID keys are retained.
- IngestionJobModel is an alias, not a second mapped model.
- Existing status strings are retained without depending on unverified enums.
- processed_documents means successfully processed documents; failed and
  skipped documents are separate, mutually exclusive outcome counts.

Boundaries:
- Services must enforce tenant authorization and matching tenant IDs on
  jobs, items, documents, and audit records.
- Existing foreign keys enforce parent existence, not matching tenant IDs.
- Retry eligibility does not establish that an error is transient.
- Workers must enforce retry policy, scheduling, parent-job state, and
  cancellation within an atomic claim/update transaction.
- Helpers do not lock records, commit transactions, or prevent concurrent
  workers from overwriting each other's changes.
- Replace JSON dictionaries after nested modifications.
- Sanitize errors, results, and metadata before persistence or API exposure.
- Audit records require external append-only enforcement.
- Existing hard-delete cascades also delete job audit records.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column, relationship, synonym

from app.core.database import Base
from app.models.base import JSONB, generate_uuid, utc_now


_JOB_TERMINAL_STATUSES = frozenset(
    {"completed", "failed", "cancelled"}
)
_ITEM_TERMINAL_STATUSES = frozenset(
    {"completed", "failed", "skipped", "cancelled"}
)
_ACTIVE_STATUSES = frozenset({"queued", "processing"})


def _as_utc(value: datetime) -> datetime:
    """Treat legacy naive timestamps as UTC."""
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _nonnegative_count(
    value: Any,
    field_name: str,
    *,
    default: int = 0,
) -> int:
    """
    Read a counter without confusing booleans with integers.

    An unflushed ORM object may not yet have its column default.
    Missing values use the supplied default; corrupt values raise.
    """
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer.")
    return value


def _has_attempt_budget(attempt_count: Any, max_attempts: Any) -> bool:
    """Fail closed on missing or invalid retry-budget configuration."""
    return (
        isinstance(attempt_count, int)
        and not isinstance(attempt_count, bool)
        and attempt_count >= 0
        and isinstance(max_attempts, int)
        and not isinstance(max_attempts, bool)
        and max_attempts > 0
        and attempt_count < max_attempts
    )


def _is_due(value: datetime | None, now: datetime) -> bool:
    """Whether an optional scheduling deadline has arrived."""
    return value is None or _as_utc(value) <= now


def _safe_repr(instance: Any) -> str:
    """Avoid loading expired fields or exposing content, errors, or metadata."""
    values = instance.__dict__
    parts = [f"id={values.get('id')!r}"]
    for name in ("tenant_id", "ingestion_job_id"):
        if name in values:
            parts.append(f"{name}={values[name]!r}")
    return f"<{type(instance).__name__} {' '.join(parts)}>"


class IngestionJob(Base):
    """Tenant-scoped asynchronous document-ingestion batch."""

    __tablename__ = "ingestion_jobs"

    # Identity and ownership
    id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        default=generate_uuid,
        nullable=False,
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=False,
        index=True,
    )
    created_by: Mapped[uuid.UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=True,
        index=True,
    )
    job_type: Mapped[str] = mapped_column(
        String(100),
        default="document_ingestion",
        nullable=False,
        index=True,
    )
    title: Mapped[str | None] = mapped_column(
        String(300),
        nullable=True,
    )
    description: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    # Queue and lifecycle
    status: Mapped[str] = mapped_column(
        String(32),
        default="queued",
        nullable=False,
        index=True,
    )
    priority: Mapped[int] = mapped_column(
        Integer,
        default=5,
        nullable=False,
        index=True,
    )
    attempt_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )
    max_attempts: Mapped[int] = mapped_column(
        Integer,
        default=3,
        nullable=False,
    )
    idempotency_key: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
        index=True,
    )
    correlation_id: Mapped[uuid.UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=True,
        index=True,
    )
    is_cancel_requested: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
        index=True,
    )
    cancelled_by: Mapped[uuid.UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=True,
    )
    cancellation_reason: Mapped[str | None] = mapped_column(
        String(500),
        nullable=True,
    )

    # Batch progress
    total_documents: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )
    processed_documents: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )
    failed_documents: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )
    skipped_documents: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )
    current_batch: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )
    total_batches: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )
    progress_percent: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )

    # Processing telemetry
    total_chunks: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )
    total_embeddings: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )
    processing_duration_ms: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    worker_id: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
        index=True,
    )
    worker_version: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    # Errors and results
    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )
    error_code: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
        index=True,
    )
    result: Mapped[dict[str, Any] | None] = mapped_column(
        JSONB,
        nullable=True,
    )
    job_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        nullable=False,
    )
    metadata_json = synonym("job_metadata")

    # Timestamps
    scheduled_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        index=True,
    )
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    failed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    cancelled_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    next_retry_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    # Relationships
    items: Mapped[list["IngestionJobItem"]] = relationship(
        back_populates="ingestion_job",
        cascade="all, delete-orphan",
        lazy="selectin",
    )
    audit_events: Mapped[list["IngestionJobAuditEvent"]] = relationship(
        back_populates="ingestion_job",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "idempotency_key",
            name="uq_ingestion_jobs_tenant_idempotency_key",
        ),
        Index(
            "ix_ingestion_jobs_tenant_status_created",
            "tenant_id",
            "status",
            "created_at",
        ),
        Index(
            "ix_ingestion_jobs_status_retry",
            "status",
            "next_retry_at",
        ),
        Index(
            "ix_ingestion_jobs_tenant_job_type",
            "tenant_id",
            "job_type",
        ),
        Index(
            "ix_ingestion_jobs_tenant_priority_status",
            "tenant_id",
            "priority",
            "status",
        ),
        Index("ix_ingestion_jobs_worker", "worker_id"),
    )

    @property
    def is_terminal(self) -> bool:
        """
        Whether the recorded attempt has a terminal lifecycle status.

        A failed job can still be eligible for an explicit retry.
        """
        return self.status in _JOB_TERMINAL_STATUSES

    @property
    def is_active(self) -> bool:
        """
        Whether the job is queued or processing.

        A cancellation request does not establish that a worker has stopped.
        """
        return self.status in _ACTIVE_STATUSES

    @property
    def resolved_documents(self) -> int:
        """Return successful, failed, and skipped outcome counts combined."""
        return (
            _nonnegative_count(
                self.processed_documents,
                "processed_documents",
            )
            + _nonnegative_count(
                self.failed_documents,
                "failed_documents",
            )
            + _nonnegative_count(
                self.skipped_documents,
                "skipped_documents",
            )
        )

    @property
    def pending_documents(self) -> int:
        """
        Return documents without a counted outcome, bounded at zero.

        Cancelled items have no dedicated aggregate column in this schema.
        Consequently, a cancelled job may still have pending_documents > 0.
        """
        total = _nonnegative_count(
            self.total_documents,
            "total_documents",
        )
        return max(total - self.resolved_documents, 0)

    @property
    def can_retry(self) -> bool:
        """
        Whether local job state and attempt budget allow consideration of retry.

        Does not evaluate backoff timing or classify error recoverability.
        """
        return (
            self.status == "failed"
            and self.is_cancel_requested is False
            and self.cancelled_at is None
            and self.completed_at is None
            and _has_attempt_budget(
                self.attempt_count,
                self.max_attempts,
            )
        )

    @property
    def retry_is_due(self) -> bool:
        """Whether a locally eligible retry has reached its scheduling times."""
        if not self.can_retry:
            return False
        now = _as_utc(utc_now())
        return (
            _is_due(self.next_retry_at, now)
            and _is_due(self.scheduled_at, now)
        )

    @property
    def success_rate(self) -> float:
        """Return successful documents as a bounded percentage of the batch."""
        total = _nonnegative_count(
            self.total_documents,
            "total_documents",
        )
        processed = _nonnegative_count(
            self.processed_documents,
            "processed_documents",
        )
        if total == 0:
            return 0.0
        return round(min(processed, total) / total * 100, 2)

    def calculate_progress(self) -> int:
        """Calculate resolved-document progress without changing stored state."""
        total = _nonnegative_count(
            self.total_documents,
            "total_documents",
        )
        resolved = self.resolved_documents
        if total == 0:
            return 0
        return min(resolved, total) * 100 // total

    def refresh_progress(self) -> int:
        """Update the persisted percentage from aggregate outcome counters."""
        progress = self.calculate_progress()
        self.progress_percent = progress
        return progress

    def validate_progress(self) -> None:
        """
        Validate aggregate counters before a service persists an update.

        Explicit validation avoids rejecting valid intermediate assignments.
        It is not a database constraint and does not run automatically.
        """
        total = _nonnegative_count(
            self.total_documents,
            "total_documents",
        )
        if self.resolved_documents > total:
            raise ValueError(
                "Resolved document count cannot exceed total_documents."
            )

        current_batch = _nonnegative_count(
            self.current_batch,
            "current_batch",
        )
        total_batches = _nonnegative_count(
            self.total_batches,
            "total_batches",
        )
        if current_batch > total_batches:
            raise ValueError(
                "current_batch cannot exceed total_batches."
            )

        progress = _nonnegative_count(
            self.progress_percent,
            "progress_percent",
        )
        if progress > 100:
            raise ValueError("progress_percent cannot exceed 100.")

        _nonnegative_count(self.total_chunks, "total_chunks")
        _nonnegative_count(self.total_embeddings, "total_embeddings")

    def __repr__(self) -> str:
        return _safe_repr(self)


class IngestionJobItem(Base):
    """One source document and its ingestion outcome within a job."""

    __tablename__ = "ingestion_job_items"

    # Identity and ownership
    id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        default=generate_uuid,
        nullable=False,
    )
    ingestion_job_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("ingestion_jobs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=False,
        index=True,
    )
    document_id: Mapped[uuid.UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=True,
        index=True,
    )
    source_document_id: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
        index=True,
    )
    title: Mapped[str | None] = mapped_column(
        String(300),
        nullable=True,
    )
    source: Mapped[str | None] = mapped_column(
        String(300),
        nullable=True,
        index=True,
    )
    document_type: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
        index=True,
    )

    # Lifecycle
    status: Mapped[str] = mapped_column(
        String(32),
        default="queued",
        nullable=False,
        index=True,
    )
    attempt_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )
    max_attempts: Mapped[int] = mapped_column(
        Integer,
        default=3,
        nullable=False,
    )
    next_retry_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        index=True,
    )

    # Processing telemetry
    chunk_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )
    embedding_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )
    embedding_model: Mapped[str | None] = mapped_column(
        String(150),
        nullable=True,
    )
    file_size_bytes: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    processing_duration_ms: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    worker_id: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )

    # Errors and metadata
    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )
    error_code: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
        index=True,
    )
    item_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        nullable=False,
    )
    metadata_json = synonym("item_metadata")

    # Timestamps
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    failed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    ingestion_job: Mapped["IngestionJob"] = relationship(
        back_populates="items",
    )

    __table_args__ = (
        UniqueConstraint(
            "ingestion_job_id",
            "source_document_id",
            name="uq_ingestion_job_items_job_source_document",
        ),
        Index(
            "ix_ingestion_job_items_tenant_status",
            "tenant_id",
            "status",
        ),
        Index(
            "ix_ingestion_job_items_job_status",
            "ingestion_job_id",
            "status",
        ),
        Index(
            "ix_ingestion_job_items_tenant_document",
            "tenant_id",
            "document_id",
        ),
        Index(
            "ix_ingestion_job_items_retry",
            "status",
            "next_retry_at",
        ),
    )

    @property
    def is_successful(self) -> bool:
        """Whether the item completed successfully."""
        return self.status == "completed"

    @property
    def is_failed(self) -> bool:
        """Whether the item has a failed outcome."""
        return self.status == "failed"

    @property
    def is_terminal(self) -> bool:
        """Whether the current item attempt has a terminal outcome."""
        return self.status in _ITEM_TERMINAL_STATUSES

    @property
    def can_retry(self) -> bool:
        """
        Whether local item state permits consideration of another attempt.

        Deliberately does not load the parent job. The worker must separately
        enforce parent cancellation, lifecycle state, and tenant ownership.
        """
        return (
            self.status == "failed"
            and self.completed_at is None
            and _has_attempt_budget(
                self.attempt_count,
                self.max_attempts,
            )
        )

    @property
    def retry_is_due(self) -> bool:
        """Whether an eligible item retry has reached its backoff deadline."""
        return self.can_retry and _is_due(
            self.next_retry_at,
            _as_utc(utc_now()),
        )

    def __repr__(self) -> str:
        return _safe_repr(self)


class IngestionJobAuditEvent(Base):
    """
    Ingestion-job audit record.

    Append-only behavior requires database permissions or triggers.
    Hard-deleting the parent job deletes these records under this schema.
    """

    __tablename__ = "ingestion_job_audit_events"

    id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        default=generate_uuid,
        nullable=False,
    )
    ingestion_job_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("ingestion_jobs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=False,
        index=True,
    )
    actor_id: Mapped[uuid.UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=True,
        index=True,
    )
    event_type: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
    )
    action: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )
    outcome: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )
    request_id: Mapped[uuid.UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=True,
        index=True,
    )
    event_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        nullable=False,
    )
    metadata_json = synonym("event_metadata")

    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
    )

    ingestion_job: Mapped["IngestionJob"] = relationship(
        back_populates="audit_events",
    )

    __table_args__ = (
        Index(
            "ix_ingestion_job_audit_events_tenant_time",
            "tenant_id",
            "occurred_at",
        ),
        Index(
            "ix_ingestion_job_audit_events_job_time",
            "ingestion_job_id",
            "occurred_at",
        ),
        Index(
            "ix_ingestion_job_audit_events_actor",
            "tenant_id",
            "actor_id",
        ),
    )

    def __repr__(self) -> str:
        return _safe_repr(self)


# Compatibility alias; do not create a second mapped subclass.
IngestionJobModel = IngestionJob


__all__ = [
    "IngestionJob",
    "IngestionJobAuditEvent",
    "IngestionJobItem",
    "IngestionJobModel",
]