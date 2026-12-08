"""
Workflow checkpoint database model.

This model persists durable graph-state snapshots so an interrupted workflow
execution can be resumed from its last successfully persisted checkpoint.
"""

from __future__ import annotations

import uuid
from datetime import datetime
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
from app.models.base import JSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import (
    Mapped,
    mapped_column,
)

from app.core.database import Base


def _generate_uuid() -> uuid.UUID:
    """Generate a database-side UUID default."""
    return uuid.uuid4()


class WorkflowCheckpointModel(Base):
    """
    Tenant-scoped workflow checkpoint.

    Each record stores one resumable graph-state snapshot for a workflow
    execution. Checkpoints are intended to support recovery after interruption,
    failure, retry, or process restart.

    The `checkpoint_data` field contains the serializable graph state required
    to resume execution. The `checkpoint_metadata` field contains operational
    or diagnostic information and is persisted in the database column named
    `metadata`.
    """

    __tablename__ = "workflow_checkpoints"

    # -------------------------------------------------------------------------
    # Identity
    # -------------------------------------------------------------------------

    id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        default=_generate_uuid,
        nullable=False,
        index=True,
    )

    # -------------------------------------------------------------------------
    # Ownership and execution context
    # -------------------------------------------------------------------------

    tenant_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=False,
        index=True,
    )

    execution_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            "workflow_executions.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    # -------------------------------------------------------------------------
    # Checkpoint identity
    # -------------------------------------------------------------------------

    checkpoint_id: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
        index=True,
    )

    workflow_step: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
        index=True,
    )

    # -------------------------------------------------------------------------
    # Graph state
    # -------------------------------------------------------------------------

    checkpoint_data: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
    )

    state_version: Mapped[int] = mapped_column(
        Integer,
        default=1,
        nullable=False,
    )

    # -------------------------------------------------------------------------
    # Lifecycle and recovery
    # -------------------------------------------------------------------------

    is_resumable: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        nullable=False,
        index=True,
    )

    is_final: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
        index=True,
    )

    resume_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )

    last_resumed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    # -------------------------------------------------------------------------
    # Diagnostics
    # -------------------------------------------------------------------------

    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    checkpoint_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        nullable=False,
    )

    # -------------------------------------------------------------------------
    # Timestamps
    # -------------------------------------------------------------------------

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
    )

    updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        onupdate=func.now(),
        nullable=True,
    )

    # -------------------------------------------------------------------------
    # Constraints and indexes
    # -------------------------------------------------------------------------

    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "execution_id",
            "checkpoint_id",
            name="uq_workflow_checkpoints_tenant_execution_checkpoint",
        ),
        Index(
            "ix_workflow_checkpoints_tenant_execution_created",
            "tenant_id",
            "execution_id",
            "created_at",
        ),
        Index(
            "ix_workflow_checkpoints_execution_created",
            "execution_id",
            "created_at",
        ),
        Index(
            "ix_workflow_checkpoints_tenant_step",
            "tenant_id",
            "workflow_step",
        ),
        Index(
            "ix_workflow_checkpoints_resumable",
            "tenant_id",
            "execution_id",
            "is_resumable",
            "created_at",
        ),
    )

    # -------------------------------------------------------------------------
    # Domain helpers
    # -------------------------------------------------------------------------

    @property
    def is_recoverable(self) -> bool:
        """Return whether this checkpoint can currently be used for recovery."""
        return self.is_resumable and not self.is_final

    def mark_resumed(self) -> None:
        """Record that this checkpoint was used to resume an execution."""
        self.resume_count += 1
        self.last_resumed_at = datetime.now(
            self.created_at.tzinfo
            if self.created_at is not None
            else None,
        )

    def mark_final(self) -> None:
        """Mark this checkpoint as terminal and no longer resumable."""
        self.is_final = True
        self.is_resumable = False

    def __repr__(self) -> str:
        """Return a concise representation of the checkpoint."""
        return (
            f"<WorkflowCheckpointModel id={self.id} "
            f"tenant_id={self.tenant_id} "
            f"execution_id={self.execution_id} "
            f"checkpoint_id={self.checkpoint_id!r} "
            f"workflow_step={self.workflow_step!r}>"
        )


__all__ = [
    "WorkflowCheckpointModel",
]
