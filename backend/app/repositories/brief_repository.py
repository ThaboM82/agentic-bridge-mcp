"""
Brief repository.

This module provides tenant-scoped persistence operations for creative
briefs. It owns database access only; workflow rules, authorization policy,
and provider integrations belong in services or graph nodes.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ValidationError
from app.models.brief import Brief
from app.repositories.base_repository import BaseRepository


logger = logging.getLogger(
    "agentic_bridge.repositories.brief"
)


class BriefRepository(
    BaseRepository[Brief]
):
    """
    Tenant-scoped persistence for product briefs.

    The repository uses the existing `Brief` ORM model. Brief metadata is
    exposed through `brief_metadata`, which SQLAlchemy maps to the underlying
    `metadata` database column.
    """

    model = Brief

    @classmethod
    async def create_brief(
        cls,
        db: AsyncSession,
        tenant_id: str | UUID,
        created_by: str | UUID,
        title: str,
        raw_brief_text: str,
        metadata: Optional[
            Dict[str, Any]
        ] = None,
    ) -> Brief:
        """
        Create a tenant-scoped brief.

        Args:
            db: Active asynchronous database session.
            tenant_id: Tenant that owns the brief.
            created_by: User or service creating the brief.
            title: Human-readable brief title.
            raw_brief_text: Unstructured brief content.
            metadata: Optional non-sensitive operational metadata.

        Returns:
            The persisted `Brief` record.

        Raises:
            ValidationError: If an input value is invalid.
        """
        normalized_tenant_id = (
            cls.normalize_uuid(
                tenant_id,
                "tenant_id",
            )
        )
        normalized_created_by = (
            cls.normalize_uuid(
                created_by,
                "created_by",
            )
        )

        title = cls.normalize_text(
            title,
            "title",
            required=True,
            max_length=300,
        )

        raw_brief_text = cls.normalize_text(
            raw_brief_text,
            "raw_brief_text",
            required=True,
            max_length=100_000,
        )

        if metadata is not None and not isinstance(
            metadata, dict
        ):
            raise ValidationError(
                "metadata must be a dictionary."
            )

        db_record = Brief(
            tenant_id=normalized_tenant_id,
            created_by=normalized_created_by,
            title=title,
            raw_brief_text=raw_brief_text,
            brief_metadata=metadata or {},
        )

        db.add(db_record)
        await db.flush()
        await db.refresh(db_record)

        logger.info(
            "Created brief record.",
            extra={
                "brief_id": str(
                    db_record.id
                ),
                "tenant_id": str(
                    normalized_tenant_id
                ),
            },
        )

        return db_record

    @classmethod
    async def get_brief(
        cls,
        db: AsyncSession,
        brief_id: str | UUID,
        tenant_id: str | UUID,
    ) -> Optional[Brief]:
        """
        Retrieve a tenant-scoped brief by ID.

        Args:
            db: Active asynchronous database session.
            brief_id: Brief identifier.
            tenant_id: Tenant that owns the brief.

        Returns:
            The matching brief, or `None` when it does not exist or belongs
            to another tenant.
        """
        return await cls.get_by_id(
            db,
            record_id=brief_id,
            tenant_id=tenant_id,
        )

    @classmethod
    async def list_briefs(
        cls,
        db: AsyncSession,
        tenant_id: str | UUID,
        skip: int = 0,
        limit: int = 20,
        search_term: Optional[str] = None,
    ) -> tuple[
        list[Brief], int
    ]:
        """
        List tenant-scoped briefs with optional title search.

        Args:
            db: Active asynchronous database session.
            tenant_id: Tenant that owns the briefs.
            skip: Number of records to skip.
            limit: Maximum number of records to return.
            search_term: Optional case-insensitive title search term.

        Returns:
            A tuple containing the matching briefs and total record count.

        Raises:
            ValidationError: If pagination or search input is invalid.
        """
        normalized_tenant_id = (
            cls.normalize_uuid(
                tenant_id,
                "tenant_id",
            )
        )

        normalized_skip, normalized_limit = (
            cls.normalize_pagination(
                skip,
                limit,
            )
        )

        filters = [
            cls.model.tenant_id
            == normalized_tenant_id,
        ]

        if search_term:
            normalized_search_term = (
                cls.normalize_text(
                    search_term,
                    "search_term",
                    required=True,
                    max_length=200,
                )
            )

            filters.append(
                cls.model.title.ilike(
                    f"%{normalized_search_term}%"
                )
            )

        count_statement = (
            select(func.count())
            .select_from(cls.model)
            .where(*filters)
        )

        count_result = await db.execute(
            count_statement
        )

        total_count = (
            count_result.scalar_one()
        )

        list_statement = (
            select(cls.model)
            .where(*filters)
            .order_by(
                cls.model.created_at.desc(),
                cls.model.id.desc(),
            )
            .offset(normalized_skip)
            .limit(normalized_limit)
        )

        list_result = await db.execute(
            list_statement
        )

        briefs = list(
            list_result.scalars().all()
        )

        return briefs, total_count

    @classmethod
    async def update_brief(
        cls,
        db: AsyncSession,
        brief_id: str | UUID,
        tenant_id: str | UUID,
        title: Optional[str] = None,
        raw_brief_text: Optional[
            str
        ] = None,
        metadata: Optional[
            Dict[str, Any]
        ] = None,
    ) -> Optional[Brief]:
        """
        Update a tenant-scoped brief.

        Only supplied fields are changed. Passing `None` for an optional field
        does not clear its existing value.

        Args:
            db: Active asynchronous database session.
            brief_id: Brief identifier.
            tenant_id: Tenant that owns the brief.
            title: Optional replacement title.
            raw_brief_text: Optional replacement brief content.
            metadata: Optional replacement metadata dictionary.

        Returns:
            The updated brief, or `None` when it does not exist or belongs
            to another tenant.

        Raises:
            ValidationError: If an input value is invalid.
        """
        record = await cls.get_by_id(
            db,
            record_id=brief_id,
            tenant_id=tenant_id,
        )

        if not record:
            return None

        if title is not None:
            record.title = (
                cls.normalize_text(
                    title,
                    "title",
                    required=True,
                    max_length=300,
                )
            )

        if raw_brief_text is not None:
            record.raw_brief_text = (
                cls.normalize_text(
                    raw_brief_text,
                    "raw_brief_text",
                    required=True,
                    max_length=100_000,
                )
            )

        if metadata is not None:
            if not isinstance(
                metadata, dict
            ):
                raise ValidationError(
                    "metadata must be a dictionary."
                )

            record.brief_metadata = metadata

        record.updated_at = datetime.now(
            timezone.utc
        )

        await db.flush()
        await db.refresh(record)

        logger.info(
            "Updated brief record.",
            extra={
                "brief_id": str(
                    record.id
                ),
                "tenant_id": str(
                    record.tenant_id
                ),
            },
        )

        return record

    @classmethod
    async def archive_brief(
        cls,
        db: AsyncSession,
        brief_id: str | UUID,
        tenant_id: str | UUID,
    ) -> Optional[Brief]:
        """
        Archive a tenant-scoped brief.

        Args:
            db: Active asynchronous database session.
            brief_id: Brief identifier.
            tenant_id: Tenant that owns the brief.

        Returns:
            The archived brief, or `None` when it does not exist or belongs
            to another tenant.
        """
        record = await cls.get_by_id(
            db,
            record_id=brief_id,
            tenant_id=tenant_id,
        )

        if not record:
            return None

        record.status = "archived"
        record.updated_at = datetime.now(
            timezone.utc
        )

        await db.flush()
        await db.refresh(record)

        logger.info(
            "Archived brief record.",
            extra={
                "brief_id": str(
                    record.id
                ),
                "tenant_id": str(
                    record.tenant_id
                ),
            },
        )

        return record