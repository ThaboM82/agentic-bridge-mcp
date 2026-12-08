"""
Shared async CRUD and repository helpers.

Responsibilities:
- Retrieve records by UUID.
- Normalize individual UUIDs and UUID collections.
- Apply filtering, ordering, pagination, and counting.
- Create, update, and delete records.
- Translate SQLAlchemy failures into application exceptions.
- Support bulk operations and optimistic concurrency.

Transaction policy:
- Read helpers do not commit or roll back.
- Write helpers commit the current session transaction.
- Failed writes attempt rollback before raising a domain exception.
- Refresh occurs after commit. A refresh failure does not undo the write.

Security and concurrency boundaries:
- Callers must enforce authorization, tenant scoping, and field-level
  permissions before using these helpers.
- UUID normalization does not authorize access to a resource.
- Bulk deletion requires at least one filter but does not prove the filter
  is sufficiently restrictive.
- Versioned updates prevent stale writes only when the model has an integer
  version column and callers supply the version read from the same row.
- RETURNING is used when supported; a portable fallback reloads the record.
- Database errors are logged without SQL, bind parameters, or raw messages.
- A post-commit refresh failure does not undo a committed write.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any, TypeVar
from uuid import UUID

from sqlalchemy import (
    Delete,
    Insert,
    Select,
    Update,
    asc,
    delete,
    desc,
    func,
    select,
    update,
)
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import InstrumentedAttribute
from sqlalchemy.orm.exc import StaleDataError
from sqlalchemy.sql.elements import ColumnElement

from app.core.exceptions import (
    DatabaseIntegrityError,
    NotFoundError,
    OptimisticLockError,
    PersistenceError,
    ValidationError,
)


logger = logging.getLogger("agentic_bridge.crud.base")


ModelT = TypeVar("ModelT")


# ---------------------------------------------------------------------------
# Internal error handling
# ---------------------------------------------------------------------------


def _log_database_error(
    event: str,
    exc: SQLAlchemyError,
    **context: Any,
) -> None:
    """
    Log only safe operational metadata.

    Never log SQL text, bind parameters, exception messages, or stack traces.
    """
    logger.error(
        event,
        extra={
            "database_error_type": type(exc).__name__,
            **context,
        },
    )


def _safe_error_context(**context: Any) -> dict[str, Any]:
    """Keep only JSON-safe, non-secret scalar values for error details."""
    safe: dict[str, Any] = {}
    for key, value in context.items():
        if value is None or isinstance(value, str | int | float | bool):
            safe[key] = value
    return safe


@asynccontextmanager
async def _write_operation(
    db: AsyncSession,
    *,
    operation: str,
    failure_message: str,
    integrity_message: str,
) -> AsyncIterator[None]:
    """Translate SQLAlchemy write failures and attempt rollback."""
    try:
        yield
    except IntegrityError as exc:
        await rollback_session(db)
        _log_database_error(
            "crud_integrity_error",
            exc,
            operation=operation,
        )
        raise DatabaseIntegrityError(integrity_message) from exc
    except StaleDataError as exc:
        await rollback_session(db)
        _log_database_error(
            "crud_stale_data_error",
            exc,
            operation=operation,
        )
        raise OptimisticLockError(
            "The resource was modified by another request. "
            "Please refresh and retry."
        ) from exc
    except SQLAlchemyError as exc:
        await rollback_session(db)
        _log_database_error(
            "crud_persistence_error",
            exc,
            operation=operation,
        )
        raise PersistenceError(failure_message) from exc


async def _refresh_committed_records(
    db: AsyncSession,
    records: Sequence[ModelT],
) -> None:
    """
    Refresh records after a successful commit.

    A refresh failure cannot undo the committed write. Do not automatically
    retry the write merely because this refresh failed.
    """
    try:
        for record in records:
            await db.refresh(record)
    except SQLAlchemyError as exc:
        await rollback_session(db)
        _log_database_error(
            "crud_post_commit_refresh_failed",
            exc,
        )
        raise PersistenceError(
            "The change was committed, but the saved data "
            "could not be reloaded.",
            details={
                "operation": "refresh",
                "committed": True,
            },
            retryable=False,
        ) from exc


def _validate_update_values(
    model: type[ModelT],
    values: dict[str, Any],
) -> dict[str, Any]:
    """
    Copy update values and reject unknown fields.

    Does not validate values, relationships, authorization, or tenant scope.
    Callers must validate those concerns before invoking an update helper.
    """
    if not isinstance(values, dict):
        raise ValidationError("Update values must be a dictionary.")

    invalid_fields = sorted(
        field
        for field in values
        if not hasattr(model, field)
    )
    if invalid_fields:
        raise ValidationError(
            "Update contains fields that are not valid model fields.",
            details={"invalid_fields": invalid_fields},
        )

    return dict(values)


def _update_values(
    model: type[ModelT],
    values: dict[str, Any],
) -> dict[str, Any]:
    """Apply validated update values and an updated timestamp when supported."""
    result = _validate_update_values(model, values)

    if hasattr(model, "updated_at") and "updated_at" not in result:
        result["updated_at"] = datetime.now(UTC)

    return result


# ---------------------------------------------------------------------------
# UUID normalization
# ---------------------------------------------------------------------------


def normalize_uuid(
    value: UUID | str,
    field_name: str = "id",
) -> UUID:
    """Validate and normalize a UUID instance or string."""
    if isinstance(value, UUID):
        return value

    if not isinstance(value, str) or not value.strip():
        raise ValidationError(
            f"{field_name} must be a non-empty string."
        )

    try:
        return UUID(value.strip())
    except ValueError as exc:
        raise ValidationError(
            f"{field_name} must be a valid UUID."
        ) from exc


def normalize_uuid_list(
    values: Sequence[UUID | str],
    field_name: str = "ids",
) -> list[UUID]:
    """Normalize UUIDs, deduplicate them, and preserve input order."""
    if (
        isinstance(values, str | bytes | bytearray)
        or not isinstance(values, Sequence)
        or not values
    ):
        raise ValidationError(
            f"{field_name} must be a non-empty sequence of UUIDs."
        )

    normalized: list[UUID] = []
    seen: set[UUID] = set()

    for index, value in enumerate(values):
        record_uuid = normalize_uuid(
            value,
            field_name=f"{field_name}[{index}]",
        )

        if record_uuid not in seen:
            seen.add(record_uuid)
            normalized.append(record_uuid)

    return normalized


# ---------------------------------------------------------------------------
# Query composition
# ---------------------------------------------------------------------------


def apply_filters(
    query: Select,
    *filters: Any,
) -> Select:
    """Apply supplied SQLAlchemy filters without changing their semantics."""
    if not isinstance(query, Select):
        raise ValidationError(
            "query must be a SQLAlchemy Select statement."
        )

    if filters:
        query = query.where(*filters)

    return query


def apply_ordering(
    query: Select,
    *columns: Any,
) -> Select:
    """
    Append ordering expressions to a SELECT statement.

    Accepts SQLAlchemy columns or `(column, asc|desc)` tuples. String column
    names and string directions are intentionally rejected.
    """
    if not isinstance(query, Select):
        raise ValidationError(
            "query must be a SQLAlchemy Select statement."
        )

    if not columns:
        return query

    ordering: list[ColumnElement] = []

    for item in columns:
        column = item
        direction = None

        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValidationError(
                    "Ordering tuples must contain a column "
                    "and an asc or desc function."
                )

            column, direction = item

            if direction is not asc and direction is not desc:
                raise ValidationError(
                    "Ordering direction must be sqlalchemy.asc "
                    "or sqlalchemy.desc."
                )

        if not isinstance(column, ColumnElement):
            clause_element = getattr(
                column,
                "__clause_element__",
                None,
            )

            if not callable(clause_element):
                raise ValidationError(
                    "Ordering columns must be SQLAlchemy "
                    "column expressions."
                )

            column = clause_element()

        if not isinstance(column, ColumnElement):
            raise ValidationError(
                "Ordering columns must be SQLAlchemy "
                "column expressions."
            )

        ordering.append(
            direction(column)
            if direction is not None
            else column
        )

    return query.order_by(*ordering)


def apply_pagination(
    query: Select,
    *,
    skip: int = 0,
    limit: int = 100,
) -> Select:
    """Apply validated pagination without clamping the requested limit."""
    if not isinstance(query, Select):
        raise ValidationError(
            "query must be a SQLAlchemy Select statement."
        )

    if (
        isinstance(skip, bool)
        or not isinstance(skip, int)
        or skip < 0
    ):
        raise ValidationError(
            "skip must be a non-negative integer."
        )

    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit <= 0
    ):
        raise ValidationError(
            "limit must be a positive integer."
        )

    return query.offset(skip).limit(limit)


def build_count_query(
    model: type[ModelT],
    *filters: Any,
) -> Select:
    """Build a count query with optional filters."""
    query = select(func.count()).select_from(model)
    return apply_filters(query, *filters)


# ---------------------------------------------------------------------------
# Read operations
# ---------------------------------------------------------------------------


async def get_by_id(
    db: AsyncSession,
    model: type[ModelT],
    record_id: UUID | str,
) -> ModelT | None:
    """Retrieve a record by UUID, returning None when absent."""
    record_uuid = normalize_uuid(record_id)

    query = select(model).where(
        model.id == record_uuid
    )

    return await get_one(db, query)


async def get_by_id_or_404(
    db: AsyncSession,
    model: type[ModelT],
    record_id: UUID | str,
) -> ModelT:
    """Retrieve a record or raise NotFoundError."""
    record = await get_by_id(db, model, record_id)

    if record is None:
        raise NotFoundError(
            "The requested resource was not found.",
            details={"id": str(record_id)},
        )

    return record


async def get_one(
    db: AsyncSession,
    query: Select,
) -> ModelT | None:
    """Execute a query expecting at most one record."""
    if not isinstance(query, Select):
        raise ValidationError(
            "query must be a SQLAlchemy Select statement."
        )

    try:
        result = await db.execute(query)
        return result.scalar_one_or_none()
    except SQLAlchemyError as exc:
        _log_database_error(
            "crud_get_one_failed",
            exc,
        )
        raise PersistenceError(
            "The database query could not be completed."
        ) from exc


async def get_one_or_404(
    db: AsyncSession,
    query: Select,
    *,
    resource_name: str = "resource",
    resource_id: str | None = None,
) -> ModelT:
    """Execute a query and require a matching record."""
    record = await get_one(db, query)

    if record is None:
        details = {"resource": resource_name}

        if resource_id:
            details["id"] = resource_id

        raise NotFoundError(
            f"The requested {resource_name} was not found.",
            details=details,
        )

    return record


async def list_records(
    db: AsyncSession,
    query: Select,
    *,
    skip: int = 0,
    limit: int = 100,
) -> Sequence[ModelT]:
    """Return records using validated pagination."""
    paginated_query = apply_pagination(
        query,
        skip=skip,
        limit=limit,
    )

    try:
        result = await db.execute(paginated_query)
        return result.scalars().all()
    except SQLAlchemyError as exc:
        _log_database_error(
            "crud_list_failed",
            exc,
        )
        raise PersistenceError(
            "The records could not be retrieved."
        ) from exc


async def count_records(
    db: AsyncSession,
    model: type[ModelT],
    *filters: Any,
) -> int:
    """Count records matching optional filters."""
    query = build_count_query(model, *filters)

    try:
        result = await db.execute(query)
        value = result.scalar_one()
        return int(value)
    except SQLAlchemyError as exc:
        _log_database_error(
            "crud_count_failed",
            exc,
        )
        raise PersistenceError(
            "The records could not be counted."
        ) from exc


async def exists(
    db: AsyncSession,
    model: type[ModelT],
    *filters: Any,
) -> bool:
    """Return whether at least one record matches."""
    count = await count_records(db, model, *filters)
    return count > 0


# ---------------------------------------------------------------------------
# Create operations
# ---------------------------------------------------------------------------


async def create_record(
    db: AsyncSession,
    record: ModelT,
) -> ModelT:
    """Commit a new record and refresh its persisted values."""
    async with _write_operation(
        db,
        operation="create",
        failure_message="The record could not be created.",
        integrity_message=(
            "The record could not be created because "
            "it violates a data constraint."
        ),
    ):
        db.add(record)
        await db.commit()

    await _refresh_committed_records(db, [record])

    logger.debug(
        "crud_record_created",
        extra={"model": type(record).__name__},
    )

    return record


async def create_records_bulk(
    db: AsyncSession,
    records: Sequence[ModelT],
) -> Sequence[ModelT]:
    """Commit multiple records in one transaction and refresh them."""
    if not records:
        raise ValidationError(
            "At least one record must be supplied."
        )

    async with _write_operation(
        db,
        operation="bulk_create",
        failure_message=(
            "One or more records could not be created."
        ),
        integrity_message=(
            "One or more records could not be created "
            "because they violate data constraints."
        ),
    ):
        db.add_all(records)
        await db.commit()

    await _refresh_committed_records(db, records)

    logger.info(
        "crud_records_created",
        extra={"record_count": len(records)},
    )

    return records


# ---------------------------------------------------------------------------
# Update operations
# ---------------------------------------------------------------------------


async def update_record(
    db: AsyncSession,
    record: ModelT,
) -> ModelT:
    """Commit changes to an existing record and refresh it."""
    async with _write_operation(
        db,
        operation="update",
        failure_message="The record could not be updated.",
        integrity_message=(
            "The record could not be updated because "
            "it violates a data constraint."
        ),
    ):
        db.add(record)
        await db.commit()

    await _refresh_committed_records(db, [record])

    logger.debug(
        "crud_record_updated",
        extra={"model": type(record).__name__},
    )

    return record


async def _execute_update(
    db: AsyncSession,
    model: type[ModelT],
    query: Update,
    *,
    record_id: UUID,
) -> ModelT:
    """
    Execute an UPDATE and return the updated ORM record.

    Uses RETURNING when the database supports it. Otherwise, the update is
    committed and the row is reloaded by primary key.
    """
    result = await db.execute(query)
    updated_record = result.scalar_one_or_none()

    if updated_record is None:
        await rollback_session(db)
        raise NotFoundError(
            "The requested resource was not found.",
            details={"id": str(record_id)},
        )

    await db.commit()
    await _refresh_committed_records(db, [updated_record])
    return updated_record


async def update_fields_by_id(
    db: AsyncSession,
    model: type[ModelT],
    record_id: UUID | str,
    values: dict[str, Any],
) -> ModelT:
    """
    Update selected fields by UUID.

    Does not provide optimistic concurrency control. Use
    update_with_version() when a version check is required.
    """
    record_uuid = normalize_uuid(record_id)
    update_values = _update_values(model, values)

    async with _write_operation(
        db,
        operation="update_fields",
        failure_message="The record could not be updated.",
        integrity_message=(
            "The record could not be updated because "
            "it violates a data constraint."
        ),
    ):
        query = (
            update(model)
            .where(model.id == record_uuid)
            .values(**update_values)
        )

        if hasattr(model, "__table__") and model.__table__.supports_returning:
            query = query.returning(model)

        return await _execute_update(
            db,
            model,
            query,
            record_id=record_uuid,
        )


async def update_with_version(
    db: AsyncSession,
    model: type[ModelT],
    record_id: UUID | str,
    *,
    expected_version: int,
    values: dict[str, Any],
) -> ModelT:
    """
    Update a record using an integer version column.

    No matching row is treated as an optimistic-lock conflict. This includes
    records deleted since the caller read them.

    Caller-supplied version values are overridden by the calculated next
    version. This helper does not validate field values or permissions.
    """
    if not values:
        raise ValidationError(
            "At least one field must be supplied."
        )

    if (
        isinstance(expected_version, bool)
        or not isinstance(expected_version, int)
        or expected_version < 0
    ):
        raise ValidationError(
            "expected_version must be a non-negative integer."
        )

    version_attribute = getattr(model, "version", None)
    if not isinstance(version_attribute, InstrumentedAttribute):
        raise ValidationError(
            "The model does not support versioned updates."
        )

    record_uuid = normalize_uuid(record_id)
    next_version = expected_version + 1

    update_values = _update_values(model, values)
    update_values["version"] = next_version

    async with _write_operation(
        db,
        operation="versioned_update",
        failure_message="The record could not be updated.",
        integrity_message=(
            "The record could not be updated because "
            "it violates a data constraint."
        ),
    ):
        query = (
            update(model)
            .where(
                model.id == record_uuid,
                model.version == expected_version,
            )
            .values(**update_values)
        )

        if hasattr(model, "__table__") and model.__table__.supports_returning:
            query = query.returning(model)

        try:
            return await _execute_update(
                db,
                model,
                query,
                record_id=record_uuid,
            )
        except NotFoundError as exc:
            raise OptimisticLockError(
                "The record was modified by another request. "
                "Please refresh and retry."
            ) from exc


# ---------------------------------------------------------------------------
# Delete operations
# ---------------------------------------------------------------------------


async def delete_record(
    db: AsyncSession,
    record: ModelT,
) -> None:
    """Delete an existing record and commit."""
    record_id = str(getattr(record, "id", ""))

    async with _write_operation(
        db,
        operation="delete",
        failure_message="The record could not be deleted.",
        integrity_message=(
            "The record could not be deleted "
            "because related records exist."
        ),
    ):
        await db.delete(record)
        await db.commit()

    logger.info(
        "crud_record_deleted",
        extra={
            "model": type(record).__name__,
            "record_id": record_id,
        },
    )


async def delete_by_id(
    db: AsyncSession,
    model: type[ModelT],
    record_id: UUID | str,
) -> None:
    """Find a record by UUID, then delete it."""
    record = await get_by_id_or_404(db, model, record_id)
    await delete_record(db, record)


async def delete_many(
    db: AsyncSession,
    model: type[ModelT],
    *filters: Any,
) -> int:
    """
    Delete matching records and return the reported row count.

    Requires at least one filter expression. Callers remain responsible
    for checking that filters are appropriately restrictive.
    """
    if not filters:
        raise ValidationError(
            "At least one filter is required for bulk deletion."
        )

    async with _write_operation(
        db,
        operation="bulk_delete",
        failure_message="Records could not be deleted.",
        integrity_message=(
            "Records could not be deleted "
            "because related records exist."
        ),
    ):
        query = delete(model).where(*filters)
        result = await db.execute(query)

        rowcount = result.rowcount

        if rowcount is None or rowcount < 0:
            await rollback_session(db)
            raise PersistenceError(
                "The database did not report a reliable "
                "deleted-record count."
            )

        deleted_count = int(rowcount)
        await db.commit()

    logger.warning(
        "crud_records_bulk_deleted",
        extra={
            "model": model.__name__,
            "deleted_count": deleted_count,
        },
    )

    return deleted_count


# ---------------------------------------------------------------------------
# Transactional helpers
# ---------------------------------------------------------------------------


async def execute_query(
    db: AsyncSession,
    query: Select | Insert | Update | Delete,
) -> Any:
    """
    Execute a specialized statement without committing.

    The caller owns transaction completion and rollback.
    """
    try:
        return await db.execute(query)
    except IntegrityError as exc:
        _log_database_error(
            "crud_query_integrity_error",
            exc,
            query_type=type(query).__name__,
        )
        raise DatabaseIntegrityError(
            "The database operation violates a data constraint."
        ) from exc
    except SQLAlchemyError as exc:
        _log_database_error(
            "crud_query_execution_failed",
            exc,
            query_type=type(query).__name__,
        )
        raise PersistenceError(
            "The database query could not be completed."
        ) from exc


async def commit_session(db: AsyncSession) -> None:
    """Commit the current transaction and translate database failures."""
    async with _write_operation(
        db,
        operation="commit",
        failure_message=(
            "The database transaction could not be committed."
        ),
        integrity_message=(
            "The transaction could not be committed "
            "because it violates a data constraint."
        ),
    ):
        await db.commit()


async def rollback_session(db: AsyncSession) -> None:
    """
    Attempt rollback without masking an original persistence failure.

    A session whose rollback fails should be closed or discarded by its
    owning context rather than reused.
    """
    try:
        await db.rollback()
    except SQLAlchemyError as exc:
        _log_database_error(
            "crud_rollback_failed",
            exc,
        )


__all__ = [
    "apply_filters",
    "apply_ordering",
    "apply_pagination",
    "build_count_query",
    "commit_session",
    "count_records",
    "create_record",
    "create_records_bulk",
    "delete_by_id",
    "delete_many",
    "delete_record",
    "execute_query",
    "exists",
    "get_by_id",
    "get_by_id_or_404",
    "get_one",
    "get_one_or_404",
    "list_records",
    "normalize_uuid",
    "normalize_uuid_list",
    "rollback_session",
    "update_fields_by_id",
    "update_record",
    "update_with_version",
]