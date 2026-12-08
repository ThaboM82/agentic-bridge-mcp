"""
Tenant workspace, settings, invitation, domain, usage, and audit models.


Security and persistence boundaries:
- Tenant IDs and ORM relationships do not replace authorization checks.
- Services must enforce tenant-scoped queries and allowed role assignments.
- Invitation acceptance requires token verification by the calling service.
- Invitation state transitions require transaction-level concurrency control.
- Invitation tokens should be stored as digests, not plaintext.
- Domain verification must be performed by a trusted verification service.
- JSON dictionaries must be replaced after nested modifications.
- Audit records are not immutable merely because they use this model.
- Existing hard-delete cascades for tenant-owned records are preserved.
  Use soft deletion and an independent audit store where retention requires it.
"""


from __future__ import annotations


import uuid
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any


from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column, relationship, synonym


from app.core.database import Base
from app.models.base import (
    JSONB,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
    utc_now,
)


def _as_utc(value: datetime) -> datetime:
    """Treat legacy naive timestamps as UTC."""
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _now_utc() -> datetime:
    """Return the shared application clock normalized to UTC."""
    return _as_utc(utc_now())


def _safe_repr(instance: Any) -> str:
    """Represent identity without loading expired fields or exposing content."""
    values = instance.__dict__
    identity = f"id={values.get('id')!r}"

    if "tenant_id" in values:
        identity += f" tenant_id={values['tenant_id']!r}"

    return f"<{type(instance).__name__} {identity}>"


def _validate_setting_key(key: str) -> None:
    """Require a non-empty setting key."""
    if not isinstance(key, str) or not key.strip():
        raise ValueError("Setting key must be a non-empty string.")


class Tenant(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Tenant workspace and logical isolation boundary."""

    __tablename__ = "tenants"

    name: Mapped[str] = mapped_column(String(200), nullable=False)
    slug: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
    )
    display_name: Mapped[str | None] = mapped_column(
        String(200),
        nullable=True,
    )
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    external_id: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
        index=True,
    )

    contact_email: Mapped[str | None] = mapped_column(
        String(320),
        nullable=True,
    )
    contact_name: Mapped[str | None] = mapped_column(
        String(200),
        nullable=True,
    )
    billing_email: Mapped[str | None] = mapped_column(
        String(320),
        nullable=True,
    )
    country_code: Mapped[str | None] = mapped_column(
        String(2),
        nullable=True,
    )
    timezone: Mapped[str | None] = mapped_column(
        String(100),
        default="UTC",
        nullable=True,
    )

    status: Mapped[str] = mapped_column(
        String(50),
        default="active",
        nullable=False,
        index=True,
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        nullable=False,
        index=True,
    )
    trial_ends_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        index=True,
    )
    suspended_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    suspended_by: Mapped[uuid.UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=True,
    )
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    plan: Mapped[str] = mapped_column(
        String(50),
        default="standard",
        nullable=False,
        index=True,
    )
    billing_status: Mapped[str | None] = mapped_column(
        String(50),
        default="active",
        nullable=True,
        index=True,
    )
    subscription_external_id: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
        index=True,
    )

    max_users: Mapped[int | None] = mapped_column(Integer, nullable=True)
    max_documents: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    max_storage_bytes: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    max_monthly_api_calls: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    settings: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )
    feature_flags: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )

    settings_record: Mapped["TenantSettings | None"] = relationship(
        "TenantSettings",
        back_populates="tenant",
        uselist=False,
        cascade="all, delete-orphan",
        lazy="selectin",
    )
    invitations: Mapped[list["TenantInvitation"]] = relationship(
        "TenantInvitation",
        back_populates="tenant",
        cascade="all, delete-orphan",
        lazy="selectin",
    )
    domains: Mapped[list["TenantDomain"]] = relationship(
        "TenantDomain",
        back_populates="tenant",
        cascade="all, delete-orphan",
        lazy="selectin",
    )
    usage_records: Mapped[list["TenantUsageRecord"]] = relationship(
        "TenantUsageRecord",
        back_populates="tenant",
        cascade="all, delete-orphan",
        lazy="selectin",
    )
    audit_events: Mapped[list["TenantAuditEvent"]] = relationship(
        "TenantAuditEvent",
        back_populates="tenant",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    __table_args__ = (
        UniqueConstraint("slug", name="uq_tenants_slug"),
        UniqueConstraint("external_id", name="uq_tenants_external_id"),
        Index("ix_tenants_status_created", "status", "created_at"),
        Index("ix_tenants_plan_status", "plan", "status"),
    )

    @property
    def is_deleted(self) -> bool:
        """Whether either deletion marker identifies this tenant as deleted."""
        return self.deleted_at is not None or self.status == "deleted"

    @property
    def is_suspended(self) -> bool:
        """Whether suspension markers identify this tenant as suspended."""
        return self.status == "suspended" or self.suspended_at is not None

    @property
    def is_operational(self) -> bool:
        """Whether lifecycle state permits normal tenant operations."""
        return (
            self.status == "active"
            and self.is_active is True
            and not self.is_deleted
            and not self.is_suspended
        )

    @property
    def is_trial(self) -> bool:
        """Whether an operational tenant's trial period remains active."""
        deadline = self.trial_ends_at
        return (
            deadline is not None
            and self.is_operational
            and _now_utc() < _as_utc(deadline)
        )

    def suspend(self, suspended_by: uuid.UUID | None = None) -> None:
        """Suspend a tenant without overwriting an existing suspension actor."""
        if self.is_deleted:
            raise ValueError("Deleted tenants cannot be suspended.")

        if self.suspended_at is None:
            self.suspended_at = _now_utc()
            self.suspended_by = suspended_by

        self.status = "suspended"
        self.is_active = False

    def reactivate(self) -> None:
        """Reactivate a suspended tenant, but never restore a deleted tenant."""
        if self.is_deleted:
            raise ValueError("Deleted tenants cannot be reactivated.")

        if self.status not in {"active", "suspended"}:
            raise ValueError(
                "Tenant lifecycle state does not allow reactivation."
            )

        self.status = "active"
        self.is_active = True
        self.suspended_at = None
        self.suspended_by = None

    def mark_deleted(self) -> None:
        """Soft-delete while preserving the first deletion timestamp."""
        if self.deleted_at is None:
            self.deleted_at = _now_utc()

        self.status = "deleted"
        self.is_active = False

    def __repr__(self) -> str:
        return _safe_repr(self)


class TenantSettings(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Structured tenant configuration stored separately from Tenant.settings."""

    __tablename__ = "tenant_settings"

    tenant_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    default_language: Mapped[str | None] = mapped_column(
        String(20),
        default="en",
        nullable=True,
    )
    default_timezone: Mapped[str | None] = mapped_column(
        String(100),
        default="UTC",
        nullable=True,
    )
    require_mfa: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )
    allow_public_signup: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )
    session_timeout_minutes: Mapped[int] = mapped_column(
        Integer,
        default=480,
        nullable=False,
    )
    password_policy: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )
    notification_settings: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )
    security_settings: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )
    ai_settings: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )
    settings: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )

    tenant: Mapped["Tenant"] = relationship(
        "Tenant",
        back_populates="settings_record",
    )

    def get_setting(self, key: str, default: Any = None) -> Any:
        """Read a setting and return an isolated copy."""
        _validate_setting_key(key)

        current = self.settings

        if current is None:
            return deepcopy(default)

        if not isinstance(current, dict):
            raise ValueError("Tenant settings must be a dictionary.")

        return deepcopy(current.get(key, default))

    def set_setting(self, key: str, value: Any) -> None:
        """Replace the settings dictionary so SQLAlchemy observes the update."""
        _validate_setting_key(key)

        current = self.settings

        if current is not None and not isinstance(current, dict):
            raise ValueError("Tenant settings must be a dictionary.")

        updated = deepcopy(current) if current is not None else {}
        updated[key] = deepcopy(value)
        self.settings = updated

    def __repr__(self) -> str:
        return _safe_repr(self)


class TenantInvitation(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Invitation to join a tenant."""

    __tablename__ = "tenant_invitations"

    tenant_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    email: Mapped[str] = mapped_column(
        String(320),
        nullable=False,
        index=True,
    )
    role: Mapped[str] = mapped_column(
        String(100),
        default="member",
        nullable=False,
        index=True,
    )
    status: Mapped[str] = mapped_column(
        String(50),
        default="pending",
        nullable=False,
        index=True,
    )
    invitation_token: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        unique=True,
    )
    invited_by: Mapped[uuid.UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=True,
        index=True,
    )
    expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        index=True,
    )
    accepted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    accepted_by: Mapped[uuid.UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=True,
    )
    revoked_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    revoked_by: Mapped[uuid.UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=True,
    )
    invitation_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        nullable=False,
    )
    metadata_json = synonym("invitation_metadata")

    tenant: Mapped["Tenant"] = relationship(
        "Tenant",
        back_populates="invitations",
    )

    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "email",
            name="uq_tenant_invitations_tenant_email",
        ),
        Index(
            "ix_tenant_invitations_tenant_status",
            "tenant_id",
            "status",
        ),
        Index("ix_tenant_invitations_expiry", "expires_at"),
    )

    @property
    def is_expired(self) -> bool:
        """Whether the invitation is explicitly or chronologically expired."""
        if self.status == "expired":
            return True

        deadline = self.expires_at
        return deadline is not None and _now_utc() >= _as_utc(deadline)

    @property
    def is_acceptable(self) -> bool:
        """Whether local invitation state permits acceptance."""
        return (
            self.status == "pending"
            and self.expires_at is not None
            and not self.is_expired
            and self.accepted_at is None
            and self.revoked_at is None
        )

    def accept(self, accepted_by: uuid.UUID | None = None) -> None:
        """Record acceptance after service-level token and tenant checks."""
        if not isinstance(accepted_by, uuid.UUID):
            raise ValueError("An accepting user UUID is required.")

        if not self.is_acceptable:
            raise ValueError("Invitation cannot be accepted.")

        self.status = "accepted"
        self.accepted_at = _now_utc()
        self.accepted_by = accepted_by

    def revoke(self, revoked_by: uuid.UUID | None = None) -> None:
        """Revoke a pending invitation; repeated revocation is a no-op."""
        if self.status == "revoked":
            return

        if self.status != "pending" or self.accepted_at is not None:
            raise ValueError("Only pending invitations can be revoked.")

        self.status = "revoked"
        self.revoked_at = _now_utc()
        self.revoked_by = revoked_by

    def __repr__(self) -> str:
        return _safe_repr(self)


class TenantDomain(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Custom domain whose ownership must be verified externally."""

    __tablename__ = "tenant_domains"

    tenant_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    domain: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        unique=True,
        index=True,
    )
    is_primary: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )
    is_verified: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
        index=True,
    )
    verification_token: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )
    verified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    domain_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        nullable=False,
    )
    metadata_json = synonym("domain_metadata")

    tenant: Mapped["Tenant"] = relationship(
        "Tenant",
        back_populates="domains",
    )

    def mark_verified(self) -> None:
        """Record successful verification performed by a trusted service."""
        if self.is_verified is not True or self.verified_at is None:
            self.verified_at = _now_utc()

        self.is_verified = True

    def __repr__(self) -> str:
        return _safe_repr(self)


class TenantUsageRecord(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Exact-decimal usage aggregate for a tenant and metering period."""

    __tablename__ = "tenant_usage_records"

    tenant_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    usage_type: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
    )
    period_start: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
    )
    period_end: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
    )
    usage_amount: Mapped[Decimal] = mapped_column(
        Numeric(20, 4, asdecimal=True),
        default=Decimal("0"),
        nullable=False,
    )
    usage_unit: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
    )
    usage_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        nullable=False,
    )
    metadata_json = synonym("usage_metadata")

    tenant: Mapped["Tenant"] = relationship(
        "Tenant",
        back_populates="usage_records",
    )

    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "usage_type",
            "period_start",
            "period_end",
            name="uq_tenant_usage_records_tenant_type_period",
        ),
        Index(
            "ix_tenant_usage_records_tenant_period",
            "tenant_id",
            "period_start",
            "period_end",
        ),
    )

    def __repr__(self) -> str:
        return _safe_repr(self)


class TenantAuditEvent(UUIDPrimaryKeyMixin, Base):
    """Tenant lifecycle and administrative audit record."""

    __tablename__ = "tenant_audit_events"

    tenant_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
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

    tenant: Mapped["Tenant"] = relationship(
        "Tenant",
        back_populates="audit_events",
    )

    __table_args__ = (
        Index(
            "ix_tenant_audit_events_tenant_time",
            "tenant_id",
            "occurred_at",
        ),
        Index(
            "ix_tenant_audit_events_actor",
            "tenant_id",
            "actor_id",
        ),
        Index(
            "ix_tenant_audit_events_type_time",
            "event_type",
            "occurred_at",
        ),
    )

    def __repr__(self) -> str:
        return _safe_repr(self)


__all__ = [
    "Tenant",
    "TenantAuditEvent",
    "TenantDomain",
    "TenantInvitation",
    "TenantSettings",
    "TenantUsageRecord",
]