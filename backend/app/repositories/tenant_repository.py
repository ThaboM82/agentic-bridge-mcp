"""
Tenant repository.

Provides tenant-scoped persistence and lookup operations for tenant records.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ValidationError
from app.models.tenant import Tenant
from app.repositories.base_repository import BaseRepository


logger = logging.getLogger(
    "agentic_bridge.repositories.tenant"
)


class TenantRepository(
    BaseRepository[Tenant]
):
    """Persistence and lookup operations for tenants."""

    model = Tenant

    @classmethod
    async def get_by_id(
        cls,
        db: AsyncSession,
        record_id: str | UUID,
    ) -> Optional[Tenant]:
        """Retrieve a tenant by its identifier."""
        normalized_record_id = (
            cls.normalize_uuid(
                record_id,
                "record_id",
            )
        )

        return await super().get_by_id(
            db,
            record_id=normalized_record_id,
        )

    @classmethod
    async def get_active_tenant(
        cls,
        db: AsyncSession,
        tenant_id: str | UUID,
    ) -> Optional[Tenant]:
        """Retrieve an active tenant by its identifier."""
        normalized_tenant_id = (
            cls.normalize_uuid(
                tenant_id,
                "tenant_id",
            )
        )

        stmt = (
            select(cls.model)
            .where(
                cls.model.id
                == normalized_tenant_id
            )
            .where(
                cls.model.is_active.is_(True)
            )
        )

        result = await db.execute(stmt)

        return result.scalar_one_or_none()

    @classmethod
    async def get_by_slug(
        cls,
        db: AsyncSession,
        slug: str,
    ) -> Optional[Tenant]:
        """Retrieve a tenant by its unique slug."""
        normalized_slug = cls.normalize_text(
            slug,
            "slug",
            required=True,
            max_length=100,
        )

        stmt = select(cls.model).where(
            cls.model.slug
            == normalized_slug
        )

        result = await db.execute(stmt)

        return result.scalar_one_or_none()

    @classmethod
    async def list_tenants(
        cls,
        db: AsyncSession,
        skip: int = 0,
        limit: int = 20,
        active_only: bool = False,
    ) -> tuple[
        list[Tenant],
        int,
    ]:
        """List tenants with optional pagination and active filtering."""
        normalized_skip, normalized_limit = (
            cls.normalize_pagination(
                skip,
                limit,
            )
        )

        filters = []

        if active_only:
            filters.append(
                cls.model.is_active.is_(True)
            )

        count_stmt = (
            select(func.count())
            .select_from(cls.model)
            .where(*filters)
        )

        count_result = await db.execute(
            count_stmt
        )
        total_count = (
            count_result.scalar_one()
        )

        list_stmt = (
            select(cls.model)
            .where(*filters)
            .order_by(
                cls.model.created_at.desc()
            )
            .offset(normalized_skip)
            .limit(normalized_limit)
        )

        result = await db.execute(list_stmt)

        return (
            list(result.scalars().all()),
            total_count,
        )

    @classmethod
    async def create_tenant(
        cls,
        db: AsyncSession,
        name: str,
        slug: str,
        is_active: bool = True,
        metadata: Optional[
            Dict[str, Any]
        ] = None,
    ) -> Tenant:
        """Create a new tenant record."""
        normalized_name = cls.normalize_text(
            name,
            "name",
            required=True,
            max_length=255,
        )

        normalized_slug = cls.normalize_text(
            slug,
            "slug",
            required=True,
            max_length=100,
        )

        if metadata is not None and not isinstance(
            metadata,
            dict,
        ):
            raise ValidationError(
                "metadata must be a dictionary."
            )

        db_record = cls.model(
            name=normalized_name,
            slug=normalized_slug,
            is_active=is_active,
            metadata=metadata or {},
        )

        db.add(db_record)
        await db.flush()
        await db.refresh(db_record)

        logger.info(
            "Created tenant.",
            extra={
                "tenant_id": str(
                    db_record.id
                ),
                "slug": normalized_slug,
            },
        )

        return db_record

    @classmethod
    async def update_tenant(
        cls,
        db: AsyncSession,
        tenant_id: str | UUID,
        name: Optional[str] = None,
        slug: Optional[str] = None,
        is_active: Optional[bool] = None,
        metadata: Optional[
            Dict[str, Any]
        ] = None,
    ) -> Optional[Tenant]:
        """Update an existing tenant record."""
        record = await cls.get_by_id(
            db,
            record_id=tenant_id,
        )

        if record is None:
            return None

        if name is not None:
            record.name = cls.normalize_text(
                name,
                "name",
                required=True,
                max_length=255,
            )

        if slug is not None:
            record.slug = cls.normalize_text(
                slug,
                "slug",
                required=True,
                max_length=100,
            )

        if is_active is not None:
            if not isinstance(
                is_active,
                bool,
            ):
                raise ValidationError(
                    "is_active must be a boolean."
                )

            record.is_active = is_active

        if metadata is not None:
            if not isinstance(
                metadata,
                dict,
            ):
                raise ValidationError(
                    "metadata must be a dictionary."
                )

            record.metadata = metadata

        await db.flush()
        await db.refresh(record)

        logger.info(
            "Updated tenant.",
            extra={
                "tenant_id": str(
                    record.id
                ),
            },
        )

        return record

    @classmethod
    async def deactivate_tenant(
        cls,
        db: AsyncSession,
        tenant_id: str | UUID,
    ) -> Optional[Tenant]:
        """Deactivate a tenant record."""
        record = await cls.get_by_id(
            db,
            record_id=tenant_id,
        )

        if record is None:
            return None

        record.is_active = False

        await db.flush()
        await db.refresh(record)

        logger.info(
            "Deactivated tenant.",
            extra={
                "tenant_id": str(
                    record.id
                ),
            },
        )

        return record

    @classmethod
    async def activate_tenant(
        cls,
        db: AsyncSession,
        tenant_id: str | UUID,
    ) -> Optional[Tenant]:
        """Activate a tenant record."""
        record = await cls.get_by_id(
            db,
            record_id=tenant_id,
        )

        if record is None:
            return None

        record.is_active = True

        await db.flush()
        await db.refresh(record)

        logger.info(
            "Activated tenant.",
            extra={
                "tenant_id": str(
                    record.id
                ),
            },
        )

        return record


__all__ = [
    "TenantRepository",
]