"""
Unit tests for the currently implemented shared CRUD query helpers.

Coverage:
- UUID validation and normalization.
- Filter composition and preservation of existing filters.
- Pagination defaults and input validation.
- Count-query construction.
- Deterministic query composition.

These tests use a local SQLAlchemy Core table and do not require a live
database or import application ORM models.

These are query-helper tests, not integration tests or a complete test
suite for asynchronous CRUD operations.
"""

from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from sqlalchemy import (
    Column,
    MetaData,
    String,
    Table,
    Uuid,
    select,
)
from sqlalchemy.dialects import postgresql

from app.core.exceptions import ValidationError
from app.crud.base import (
    apply_filters,
    apply_pagination,
    build_count_query,
    normalize_uuid,
)


metadata = MetaData()

documents = Table(
    "crud_test_documents",
    metadata,
    Column("id", Uuid(as_uuid=True), primary_key=True),
    Column("tenant_id", Uuid(as_uuid=True), nullable=False),
    Column("title", String(255), nullable=False),
)


def compile_query(query):
    """Compile consistently without connecting to a database."""
    return query.compile(
        dialect=postgresql.dialect()
    )


def bound_values(query):
    """Return bound values without assuming generated parameter names."""
    return list(compile_query(query).params.values())


def assert_pagination(query, *, skip, limit):
    """Check pagination syntax and its actual bound values."""
    compiled = compile_query(query)
    sql = str(compiled).upper()

    assert "LIMIT" in sql
    assert "OFFSET" in sql
    assert compiled.params["param_1"] == limit
    assert compiled.params["param_2"] == skip


# ---------------------------------------------------------------------------
# UUID normalization
# ---------------------------------------------------------------------------


def test_normalize_uuid_from_string():
    value = "123e4567-e89b-12d3-a456-426614174000"

    result = normalize_uuid(value)

    assert isinstance(result, UUID)
    assert str(result) == value


def test_normalize_uuid_preserves_uuid_instance():
    value = uuid4()

    assert normalize_uuid(value) is value


def test_normalize_uuid_strips_whitespace():
    value = uuid4()

    assert normalize_uuid(f"  {value}  ") == value


@pytest.mark.parametrize(
    "format_name",
    ["braces", "urn", "hex"],
)
def test_normalize_uuid_accepts_supported_formats(format_name):
    value = uuid4()

    formatted = {
        "braces": f"{{{value}}}",
        "urn": f"urn:uuid:{value}",
        "hex": value.hex,
    }[format_name]

    assert normalize_uuid(formatted) == value


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "\t\n",
        "not-a-uuid",
        "12345",
        None,
        12345,
        10.5,
        True,
        False,
        b"123e4567-e89b-12d3-a456-426614174000",
        [],
        {},
    ],
)
def test_normalize_uuid_rejects_invalid_values(value):
    with pytest.raises(ValidationError):
        normalize_uuid(value)


def test_normalize_uuid_uses_custom_field_name():
    with pytest.raises(ValidationError) as exc_info:
        normalize_uuid(
            "invalid",
            field_name="document_id",
        )

    assert "document_id" in str(exc_info.value)


def test_normalize_uuid_chains_invalid_format_error():
    with pytest.raises(ValidationError) as exc_info:
        normalize_uuid("invalid")

    assert isinstance(
        exc_info.value.__cause__,
        ValueError,
    )


# ---------------------------------------------------------------------------
# Filter composition
# ---------------------------------------------------------------------------


def test_apply_filters_with_no_conditions_returns_original_query():
    original = select(documents)

    result = apply_filters(original)

    assert result is original


def test_apply_filters_single_condition():
    document_id = uuid4()

    query = apply_filters(
        select(documents),
        documents.c.id == document_id,
    )

    compiled = compile_query(query)

    assert "WHERE" in str(compiled).upper()
    assert document_id in compiled.params.values()


def test_apply_filters_multiple_conditions():
    document_id = uuid4()
    tenant_id = uuid4()

    query = apply_filters(
        select(documents),
        documents.c.id == document_id,
        documents.c.tenant_id == tenant_id,
    )

    compiled = compile_query(query)
    sql = str(compiled).upper()

    assert "WHERE" in sql
    assert " AND " in sql
    assert document_id in compiled.params.values()
    assert tenant_id in compiled.params.values()


def test_apply_filters_preserves_existing_tenant_filter():
    tenant_id = uuid4()
    document_id = uuid4()

    original = select(documents).where(
        documents.c.tenant_id == tenant_id
    )

    result = apply_filters(
        original,
        documents.c.id == document_id,
    )

    compiled = compile_query(result)

    assert tenant_id in compiled.params.values()
    assert document_id in compiled.params.values()
    assert " AND " in str(compiled).upper()

    # Composition must not mutate the original statement.
    assert bound_values(original) == [tenant_id]


def test_apply_filters_supports_compound_expression():
    tenant_id = uuid4()
    document_id = uuid4()

    condition = (
        (documents.c.tenant_id == tenant_id)
        & (documents.c.id == document_id)
    )

    query = apply_filters(
        select(documents),
        condition,
    )

    values = bound_values(query)

    assert tenant_id in values
    assert document_id in values


# ---------------------------------------------------------------------------
# Pagination
# ---------------------------------------------------------------------------


def test_apply_pagination_defaults():
    query = apply_pagination(select(documents))

    assert_pagination(
        query,
        skip=0,
        limit=100,
    )


@pytest.mark.parametrize(
    ("skip", "limit"),
    [
        (0, 1),
        (0, 10),
        (10, 25),
        (100, 100),
        (5, 10_000),
    ],
)
def test_apply_pagination_preserves_valid_values(skip, limit):
    query = apply_pagination(
        select(documents),
        skip=skip,
        limit=limit,
    )

    assert_pagination(
        query,
        skip=skip,
        limit=limit,
    )


@pytest.mark.parametrize(
    "skip",
    [-1, -100, "10", 10.5, True, False, None],
)
def test_apply_pagination_rejects_invalid_skip(skip):
    with pytest.raises(ValidationError):
        apply_pagination(
            select(documents),
            skip=skip,
            limit=10,
        )


@pytest.mark.parametrize(
    "limit",
    [0, -1, "10", 10.5, True, False, None],
)
def test_apply_pagination_rejects_invalid_limit(limit):
    with pytest.raises(ValidationError):
        apply_pagination(
            select(documents),
            skip=0,
            limit=limit,
        )


def test_apply_pagination_does_not_mutate_original_query():
    original = select(documents)
    original_compiled = compile_query(original)

    result = apply_pagination(
        original,
        skip=5,
        limit=15,
    )

    assert result is not original
    assert str(compile_query(original)) == str(original_compiled)
    assert compile_query(original).params == original_compiled.params
    assert "LIMIT" not in str(original_compiled).upper()

    assert_pagination(
        result,
        skip=5,
        limit=15,
    )


# ---------------------------------------------------------------------------
# Count-query construction
# ---------------------------------------------------------------------------


def test_build_count_query_without_filters():
    query = build_count_query(documents)
    compiled = compile_query(query)
    sql = str(compiled).upper()

    assert "COUNT(" in sql
    assert "FROM CRUD_TEST_DOCUMENTS" in sql
    assert "WHERE" not in sql
    assert compiled.params == {}


def test_build_count_query_with_filters():
    tenant_id = uuid4()
    document_id = uuid4()

    query = build_count_query(
        documents,
        documents.c.tenant_id == tenant_id,
        documents.c.id == document_id,
    )

    compiled = compile_query(query)
    sql = str(compiled).upper()

    assert "COUNT(" in sql
    assert "WHERE" in sql
    assert " AND " in sql
    assert tenant_id in compiled.params.values()
    assert document_id in compiled.params.values()


# ---------------------------------------------------------------------------
# Combined query helpers
# ---------------------------------------------------------------------------


def test_combined_filters_and_pagination():
    tenant_id = uuid4()
    document_id = uuid4()

    query = apply_pagination(
        apply_filters(
            select(documents),
            documents.c.tenant_id == tenant_id,
            documents.c.id == document_id,
        ),
        skip=5,
        limit=15,
    )

    compiled = compile_query(query)

    assert tenant_id in compiled.params.values()
    assert document_id in compiled.params.values()

    assert_pagination(
        query,
        skip=5,
        limit=15,
    )


def test_combined_query_is_deterministic():
    tenant_id = uuid4()

    def build_query():
        return apply_pagination(
            apply_filters(
                select(documents),
                documents.c.tenant_id == tenant_id,
            ),
            skip=0,
            limit=20,
        )

    first = compile_query(build_query())
    second = compile_query(build_query())

    assert str(first) == str(second)
    assert first.params == second.params


def test_different_tenants_have_different_bound_parameters():
    first_tenant_id = uuid4()
    second_tenant_id = uuid4()

    first_query = apply_filters(
        select(documents),
        documents.c.tenant_id == first_tenant_id,
    )
    second_query = apply_filters(
        select(documents),
        documents.c.tenant_id == second_tenant_id,
    )

    first = compile_query(first_query)
    second = compile_query(second_query)

    # Statement shape stays the same; tenant values differ.
    assert str(first) == str(second)
    assert first.params != second.params
    assert first_tenant_id in first.params.values()
    assert second_tenant_id in second.params.values()