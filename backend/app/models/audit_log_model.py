"""
Immutable audit-log database model.

This model records security-relevant and business-critical events without
storing passwords, API keys, tokens, raw prompts, or full request bodies.

Audit records are append-only from the application's perspective. Normal
application flows must not update or delete audit events.
"""


from __future__ import annotations


import uuid
from datetime import datetime
from typing import Any


from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Index,
    String,
    func,
)
from app.models.base import JSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import (
    Mapped,
    mapped_column,
)


from app.core.database import Base
from app.models.base import UUIDPrimaryKeyMixin


MAX_EVENT_TYPE_CHARS = 100
MAX_ACTOR_ID_CHARS = 128
MAX_ACTOR_TYPE_CHARS = 50
MAX_RESOURCE_TYPE_CHARS = 100
MAX_RESOURCE_ID_CHARS = 128
MAX_ACTION_CHARS = 100
MAX_OUTCOME_CHARS = 50
MAX_IP_ADDRESS_CHARS = 64
MAX_USER_AGENT_CHARS = 512
MAX_REQUEST_ID_CHARS = 128


class AuditLogModel(UUIDPrimaryKeyMixin, Base):
    """
    Immutable audit event for a security-relevant or business-critical action.

    The Python attribute is `event_metadata`; the persisted database column
    remains `metadata` for compatibility with the audit CRUD contract.
    """

    __tablename__ = "audit_logs"

    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=True,
        index=True,
        doc="Owning tenant identifier, when the event is tenant-scoped.",
    )

    event_type: Mapped[str] = mapped_column(
        String(MAX_EVENT_TYPE_CHARS),
        nullable=False,
        index=True,
        doc="Stable, machine-readable event name.",
    )

    actor_id: Mapped[str | None] = mapped_column(
        String(MAX_ACTOR_ID_CHARS),
        nullable=True,
        index=True,
        doc="Identifier for the user, service, or system actor.",
    )

    actor_type: Mapped[str] = mapped_column(
        String(MAX_ACTOR_TYPE_CHARS),
        default="user",
        nullable=False,
        index=True,
        doc="Actor category, such as user, service, or system.",
    )

    resource_type: Mapped[str | None] = mapped_column(
        String(MAX_RESOURCE_TYPE_CHARS),
        nullable=True,
        index=True,
        doc="Category of the affected resource.",
    )

    resource_id: Mapped[str | None] = mapped_column(
        String(MAX_RESOURCE_ID_CHARS),
        nullable=True,
        index=True,
        doc="Identifier of the affected resource.",
    )

    action: Mapped[str | None] = mapped_column(
        String(MAX_ACTION_CHARS),
        nullable=True,
        index=True,
        doc="Specific action performed on the resource.",
    )

    outcome: Mapped[str] = mapped_column(
        String(MAX_OUTCOME_CHARS),
        default="success",
        nullable=False,
        index=True,
        doc="Result of the action.",
    )

    ip_address: Mapped[str | None] = mapped_column(
        String(MAX_IP_ADDRESS_CHARS),
        nullable=True,
        doc="Client IP address, when available and appropriate to retain.",
    )

    user_agent: Mapped[str | None] = mapped_column(
        String(MAX_USER_AGENT_CHARS),
        nullable=True,
        doc="Bounded client user-agent string.",
    )

    request_id: Mapped[str | None] = mapped_column(
        String(MAX_REQUEST_ID_CHARS),
        nullable=True,
        index=True,
        doc="HTTP request correlation identifier.",
    )

    workflow_id: Mapped[uuid.UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=True,
        index=True,
        doc="Related workflow-execution identifier, when applicable.",
    )

    event_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        nullable=False,
        doc="Non-sensitive structured event context.",
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
        doc="Time at which the audit event was recorded.",
    )

    __table_args__ = (
        CheckConstraint(
            "length(event_type) > 0",
            name="ck_audit_logs_event_type_not_empty",
        ),
        CheckConstraint(
            "length(actor_type) > 0",
            name="ck_audit_logs_actor_type_not_empty",
        ),
        CheckConstraint(
            "length(outcome) > 0",
            name="ck_audit_logs_outcome_not_empty",
        ),
        Index(
            "ix_audit_logs_tenant_created",
            "tenant_id",
            "created_at",
        ),
        Index(
            "ix_audit_logs_tenant_event_created",
            "tenant_id",
            "event_type",
            "created_at",
        ),
        Index(
            "ix_audit_logs_actor_created",
            "actor_id",
            "created_at",
        ),
        Index(
            "ix_audit_logs_actor_type_created",
            "actor_type",
            "created_at",
        ),
        Index(
            "ix_audit_logs_resource",
            "tenant_id",
            "resource_type",
            "resource_id",
        ),
        Index(
            "ix_audit_logs_resource_action",
            "resource_type",
            "action",
        ),
        Index(
            "ix_audit_logs_outcome_created",
            "outcome",
            "created_at",
        ),
        Index(
            "ix_audit_logs_request_created",
            "request_id",
            "created_at",
        ),
        Index(
            "ix_audit_logs_workflow_created",
            "workflow_id",
            "created_at",
        ),
    )

    @property
    def is_successful(self) -> bool:
        """Return whether the audit event recorded a successful outcome."""
        return self.outcome == "success"

    @property
    def is_failure(self) -> bool:
        """Return whether the audit event recorded a failed outcome."""
        return self.outcome == "failure"

    @property
    def is_denied(self) -> bool:
        """Return whether the audit event recorded a denied outcome."""
        return self.outcome == "denied"

    @property
    def is_workflow_event(self) -> bool:
        """Return whether the audit event is associated with a workflow."""
        return self.workflow_id is not None

    @property
    def is_tenant_scoped(self) -> bool:
        """Return whether the audit event belongs to a tenant."""
        return self.tenant_id is not None

    @property
    def has_resource(self) -> bool:
        """Return whether the audit event identifies an affected resource."""
        return (
            self.resource_type is not None
            and self.resource_id is not None
        )

    @property
    def has_actor(self) -> bool:
        """Return whether the audit event identifies an actor."""
        return self.actor_id is not None

    @property
    def has_request_context(self) -> bool:
        """Return whether the audit event includes request-correlation data."""
        return (
            self.request_id is not None
            or self.ip_address is not None
            or self.user_agent is not None
        )

    def matches_event_type(
        self,
        event_type: str,
    ) -> bool:
        """Return whether the event matches a normalized event type."""
        if not isinstance(event_type, str):
            return False

        return (
            self.event_type.strip().lower()
            == event_type.strip().lower()
        )

    def matches_outcome(
        self,
        outcome: str,
    ) -> bool:
        """Return whether the event matches a normalized outcome."""
        if not isinstance(outcome, str):
            return False

        return (
            self.outcome.strip().lower()
            == outcome.strip().lower()
        )

    def __repr__(self) -> str:
        """Return a concise, non-sensitive audit-event representation."""
        return (
            f"<AuditLogModel id={self.id} "
            f"event_type={self.event_type!r} "
            f"outcome={self.outcome!r}>"
        )


__all__ = [
    "MAX_ACTOR_ID_CHARS",
    "MAX_ACTOR_TYPE_CHARS",
    "MAX_ACTION_CHARS",
    "MAX_EVENT_TYPE_CHARS",
    "MAX_IP_ADDRESS_CHARS",
    "MAX_OUTCOME_CHARS",
    "MAX_REQUEST_ID_CHARS",
    "MAX_RESOURCE_ID_CHARS",
    "MAX_RESOURCE_TYPE_CHARS",
    "MAX_USER_AGENT_CHARS",
    "AuditLogModel",
]
