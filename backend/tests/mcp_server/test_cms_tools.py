"""
Comprehensive tests for CMS MCP tool schemas and validation.


These tests cover content listing, summary, search, creation, update,
publication, metadata handling, content-type validation, pagination limits,
query normalization, tag normalization, strict numeric inputs, and
fail-closed validation behavior.
"""


from __future__ import annotations


import sys
from typing import get_args
from uuid import UUID, uuid4


import pytest
from pydantic import ValidationError as PydanticValidationError


from app.core.exceptions import AuthorizationError, ValidationError
from mcp_server.schemas import (
    CMS_CONTENT_STATUS_FILTER,
    CMS_CONTENT_TYPE_FILTER,
    CMS_DEFAULT_SEARCH_LIMIT,
    CMS_MAX_SEARCH_LIMIT,
    DEFAULT_PAGE_SIZE,
    MAX_CMS_CONTENT_CHARS,
    MAX_CMS_QUERY_CHARS,
    MAX_CMS_TAG_CHARS,
    MAX_CMS_TAGS,
    MAX_CMS_TITLE_CHARS,
    MAX_COMMENT_CHARS,
    MAX_METADATA_KEYS,
    MAX_METADATA_VALUE_CHARS,
    MAX_PAGE_SIZE,
    CMSContentCreateRequest,
    CMSContentListRequest,
    CMSContentSearchRequest,
    CMSContentSummaryRequest,
    CMSContentUpdateRequest,
    CMSPublishRequest,
)
from mcp_server.tools.cms_tools import (
    SUPPORTED_CMS_CONTENT_TYPES,
    _validate_content_type,
)


SUPPORTED_TYPES = ("article", "documentation", "guide")
SUPPORTED_STATUSES = (
    "draft",
    "in_review",
    "approved",
    "published",
    "archived",
)


def _create_kwargs(**overrides):
    values = {
        "title": "Accessibility Guide",
        "content": "Use semantic HTML.",
    }
    values.update(overrides)
    return values


# ---------------------------------------------------------------------------
# Shared constants and filters
# ---------------------------------------------------------------------------


def test_cms_limit_constants():
    assert DEFAULT_PAGE_SIZE == 20
    assert MAX_PAGE_SIZE == 100
    assert CMS_DEFAULT_SEARCH_LIMIT == 10
    assert CMS_MAX_SEARCH_LIMIT == 50


def test_cms_content_type_filter_values():
    assert get_args(CMS_CONTENT_TYPE_FILTER) == SUPPORTED_TYPES


def test_cms_content_status_filter_values():
    assert get_args(CMS_CONTENT_STATUS_FILTER) == SUPPORTED_STATUSES


def test_schema_content_types_match_tool_validation():
    assert set(get_args(CMS_CONTENT_TYPE_FILTER)) == set(
        SUPPORTED_CMS_CONTENT_TYPES
    )


# ---------------------------------------------------------------------------
# CMS list request
# ---------------------------------------------------------------------------


def test_cms_list_request_defaults():
    request = CMSContentListRequest()

    assert request.page == 1
    assert request.page_size == 20
    assert request.content_status is None
    assert request.content_type is None


def test_cms_list_request_bounds_page_size():
    request = CMSContentListRequest(page_size=10_000)

    assert request.page_size == 100


@pytest.mark.parametrize(
    "page_size,expected",
    [
        (-100, 1),
        (-1, 1),
        (0, 1),
        (1, 1),
        (10, 10),
        (20, 20),
        (50, 50),
        (100, 100),
        (101, 100),
        (1_000, 100),
        (10_000, 100),
    ],
)
def test_cms_list_request_clamps_page_size(page_size: int, expected: int):
    request = CMSContentListRequest(page_size=page_size)

    assert request.page_size == expected


@pytest.mark.parametrize(
    "page,expected",
    [
        (1, 1),
        (2, 2),
        (100, 100),
        (10_000, 10_000),
        (10_001, 10_000),
        (1_000_000, 10_000),
        (0, 1),
        (-1, 1),
        (-100, 1),
    ],
)
def test_cms_list_request_clamps_page(page: int, expected: int):
    request = CMSContentListRequest(page=page)

    assert request.page == expected


@pytest.mark.parametrize("invalid_page", ["1", 1.0, 1.5, True, False, None, []])
def test_cms_list_request_rejects_non_integer_page(invalid_page):
    with pytest.raises(PydanticValidationError):
        CMSContentListRequest(page=invalid_page)


@pytest.mark.parametrize(
    "invalid_page_size",
    ["10", 10.0, 10.5, True, False, None, {}],
)
def test_cms_list_request_rejects_non_integer_page_size(invalid_page_size):
    with pytest.raises(PydanticValidationError):
        CMSContentListRequest(page_size=invalid_page_size)


@pytest.mark.parametrize("content_type", SUPPORTED_TYPES)
def test_cms_list_request_accepts_supported_content_types(content_type: str):
    request = CMSContentListRequest(content_type=content_type)

    assert request.content_type == content_type


@pytest.mark.parametrize(
    "invalid_content_type",
    ["", "blog", "page", "ARTICLE", " article", 123],
)
def test_cms_list_request_rejects_unsupported_content_types(
    invalid_content_type,
):
    with pytest.raises(PydanticValidationError):
        CMSContentListRequest(content_type=invalid_content_type)


def test_cms_list_request_accepts_content_status():
    request = CMSContentListRequest(content_status="published")

    assert request.content_status == "published"


@pytest.mark.parametrize("content_status", SUPPORTED_STATUSES)
def test_cms_list_request_accepts_all_supported_statuses(content_status: str):
    request = CMSContentListRequest(content_status=content_status)

    assert request.content_status == content_status


@pytest.mark.parametrize("invalid_status", ["", "deleted", "PUBLISHED", 1])
def test_cms_list_request_rejects_unsupported_statuses(invalid_status):
    with pytest.raises(PydanticValidationError):
        CMSContentListRequest(content_status=invalid_status)


def test_cms_list_request_forbids_extra_fields():
    with pytest.raises(PydanticValidationError):
        CMSContentListRequest(tenant_id="other-tenant")


# ---------------------------------------------------------------------------
# CMS summary request
# ---------------------------------------------------------------------------


def test_cms_summary_request_accepts_uuid():
    content_id = uuid4()

    request = CMSContentSummaryRequest(content_id=content_id)

    assert request.content_id == content_id


def test_cms_summary_request_parses_uuid_string():
    content_id = uuid4()

    request = CMSContentSummaryRequest(content_id=str(content_id))

    assert isinstance(request.content_id, UUID)
    assert request.content_id == content_id


@pytest.mark.parametrize("invalid_content_id", ["", "not-a-uuid", "123", None])
def test_cms_summary_request_rejects_invalid_content_id(invalid_content_id):
    with pytest.raises(PydanticValidationError):
        CMSContentSummaryRequest(content_id=invalid_content_id)


def test_cms_summary_request_requires_content_id():
    with pytest.raises(PydanticValidationError):
        CMSContentSummaryRequest()


def test_cms_summary_request_forbids_extra_fields():
    with pytest.raises(PydanticValidationError):
        CMSContentSummaryRequest(content_id=uuid4(), tenant_id="other")


# ---------------------------------------------------------------------------
# CMS search request
# ---------------------------------------------------------------------------


def test_cms_search_request_normalizes_query():
    request = CMSContentSearchRequest(query="  accessible dashboard guide  ")

    assert request.query == "accessible dashboard guide"


def test_cms_search_request_rejects_empty_query():
    with pytest.raises(PydanticValidationError):
        CMSContentSearchRequest(query="   ")


@pytest.mark.parametrize("invalid_query", ["", "   ", "\n\t", None, 123, []])
def test_cms_search_request_rejects_invalid_queries(invalid_query):
    with pytest.raises(PydanticValidationError):
        CMSContentSearchRequest(query=invalid_query)


def test_cms_search_request_requires_query():
    with pytest.raises(PydanticValidationError):
        CMSContentSearchRequest()


def test_cms_search_request_preserves_internal_whitespace():
    request = CMSContentSearchRequest(query="accessible   dashboard   guide")

    assert request.query == "accessible   dashboard   guide"


def test_cms_search_request_accepts_maximum_query_length():
    query = "a" * MAX_CMS_QUERY_CHARS

    request = CMSContentSearchRequest(query=query)

    assert request.query == query


def test_cms_search_request_rejects_oversized_query():
    with pytest.raises(PydanticValidationError):
        CMSContentSearchRequest(query="a" * (MAX_CMS_QUERY_CHARS + 1))


def test_cms_search_request_defaults():
    request = CMSContentSearchRequest(query="accessibility")

    assert request.query == "accessibility"
    assert request.limit == 10
    assert request.content_type is None


@pytest.mark.parametrize(
    "limit,expected",
    [
        (-10, 1),
        (-1, 1),
        (0, 1),
        (1, 1),
        (10, 10),
        (25, 25),
        (50, 50),
        (51, 50),
        (100, 50),
        (1_000, 50),
    ],
)
def test_cms_search_request_clamps_limit(limit: int, expected: int):
    request = CMSContentSearchRequest(query="accessibility", limit=limit)

    assert request.limit == expected


@pytest.mark.parametrize("invalid_limit", ["10", 10.0, 10.5, True, False, None])
def test_cms_search_request_rejects_non_integer_limit(invalid_limit):
    with pytest.raises(PydanticValidationError):
        CMSContentSearchRequest(query="accessibility", limit=invalid_limit)


@pytest.mark.parametrize("content_type", SUPPORTED_TYPES)
def test_cms_search_request_accepts_supported_content_types(content_type: str):
    request = CMSContentSearchRequest(
        query="accessibility",
        content_type=content_type,
    )

    assert request.content_type == content_type


@pytest.mark.parametrize("invalid_content_type", ["", "blog", "page", "GUIDE", 5])
def test_cms_search_request_rejects_unsupported_content_types(
    invalid_content_type,
):
    with pytest.raises(PydanticValidationError):
        CMSContentSearchRequest(
            query="accessibility",
            content_type=invalid_content_type,
        )


def test_cms_search_request_forbids_extra_fields():
    with pytest.raises(PydanticValidationError):
        CMSContentSearchRequest(query="accessibility", tenant_id="other")


# ---------------------------------------------------------------------------
# CMS create request
# ---------------------------------------------------------------------------


def test_cms_create_request_normalizes_tags():
    request = CMSContentCreateRequest(
        title="Accessibility Guide",
        content="Use semantic HTML and keyboard navigation.",
        tags=["Accessibility", "accessibility", "design"],
    )

    assert request.tags == ["Accessibility", "design"]


def test_cms_create_request_rejects_empty_content():
    with pytest.raises(PydanticValidationError):
        CMSContentCreateRequest(title="Guide", content="   ")


@pytest.mark.parametrize("invalid_content", ["", "   ", "\n", None, 123, []])
def test_cms_create_request_rejects_invalid_content(invalid_content):
    with pytest.raises(PydanticValidationError):
        CMSContentCreateRequest(title="Guide", content=invalid_content)


@pytest.mark.parametrize("invalid_title", ["", "   ", "\t", None, 123, []])
def test_cms_create_request_rejects_invalid_title(invalid_title):
    with pytest.raises(PydanticValidationError):
        CMSContentCreateRequest(
            title=invalid_title,
            content="Use semantic HTML.",
        )


def test_cms_create_request_requires_title_and_content():
    with pytest.raises(PydanticValidationError):
        CMSContentCreateRequest()

    with pytest.raises(PydanticValidationError):
        CMSContentCreateRequest(title="Guide")

    with pytest.raises(PydanticValidationError):
        CMSContentCreateRequest(content="Use semantic HTML.")


def test_cms_create_request_preserves_title_and_content():
    title = "Accessibility Guide"
    content = "Use semantic HTML and keyboard navigation."

    request = CMSContentCreateRequest(title=title, content=content)

    assert request.title == title
    assert request.content == content


def test_cms_create_request_strips_title_and_content():
    request = CMSContentCreateRequest(
        title="  Accessibility Guide  ",
        content="  Use semantic HTML.  ",
    )

    assert request.title == "Accessibility Guide"
    assert request.content == "Use semantic HTML."


def test_cms_create_request_defaults():
    request = CMSContentCreateRequest(**_create_kwargs())

    assert request.content_type == "article"
    assert request.tags == []
    assert request.metadata.values == {}


@pytest.mark.parametrize("content_type", SUPPORTED_TYPES)
def test_cms_create_request_accepts_supported_content_types(content_type: str):
    request = CMSContentCreateRequest(
        **_create_kwargs(content_type=content_type)
    )

    assert request.content_type == content_type


@pytest.mark.parametrize("invalid_content_type", ["", "blog", "page", "ARTICLE", None, 1])
def test_cms_create_request_rejects_unsupported_content_types(
    invalid_content_type,
):
    with pytest.raises(PydanticValidationError):
        CMSContentCreateRequest(
            **_create_kwargs(content_type=invalid_content_type)
        )


def test_cms_create_request_accepts_maximum_title_length():
    title = "t" * MAX_CMS_TITLE_CHARS

    request = CMSContentCreateRequest(**_create_kwargs(title=title))

    assert request.title == title


def test_cms_create_request_rejects_oversized_title():
    with pytest.raises(PydanticValidationError):
        CMSContentCreateRequest(
            **_create_kwargs(title="t" * (MAX_CMS_TITLE_CHARS + 1))
        )


def test_cms_create_request_accepts_maximum_content_length():
    content = "c" * MAX_CMS_CONTENT_CHARS

    request = CMSContentCreateRequest(**_create_kwargs(content=content))

    assert request.content == content


def test_cms_create_request_rejects_oversized_content():
    with pytest.raises(PydanticValidationError):
        CMSContentCreateRequest(
            **_create_kwargs(content="c" * (MAX_CMS_CONTENT_CHARS + 1))
        )


def test_cms_create_request_deduplicates_tags_case_insensitively():
    request = CMSContentCreateRequest(
        **_create_kwargs(
            tags=[
                "accessibility",
                "ACCESSIBILITY",
                "Accessibility",
                "design",
                "DESIGN",
            ]
        )
    )

    assert request.tags == ["accessibility", "design"]


def test_cms_create_request_preserves_first_tag_casing():
    request = CMSContentCreateRequest(
        **_create_kwargs(tags=["Design", "design", "DESIGN"])
    )

    assert request.tags == ["Design"]


def test_cms_create_request_strips_tags():
    request = CMSContentCreateRequest(
        **_create_kwargs(tags=["  design  ", "design", "  ux"])
    )

    assert request.tags == ["design", "ux"]


def test_cms_create_request_drops_blank_tags():
    request = CMSContentCreateRequest(
        **_create_kwargs(tags=["", "   ", "design", "\t"])
    )

    assert request.tags == ["design"]


def test_cms_create_request_preserves_tag_order():
    request = CMSContentCreateRequest(
        **_create_kwargs(tags=["zeta", "alpha", "mid", "ALPHA"])
    )

    assert request.tags == ["zeta", "alpha", "mid"]


def test_cms_create_request_handles_empty_tags():
    request = CMSContentCreateRequest(**_create_kwargs(tags=[]))

    assert request.tags == []


def test_cms_create_request_handles_none_tags():
    request = CMSContentCreateRequest(**_create_kwargs(tags=None))

    assert request.tags == []


def test_cms_create_request_accepts_maximum_tag_count():
    tags = [f"tag-{index}" for index in range(MAX_CMS_TAGS)]

    request = CMSContentCreateRequest(**_create_kwargs(tags=tags))

    assert request.tags == tags


def test_cms_create_request_rejects_too_many_tags():
    tags = [f"tag-{index}" for index in range(MAX_CMS_TAGS + 1)]

    with pytest.raises(PydanticValidationError):
        CMSContentCreateRequest(**_create_kwargs(tags=tags))


def test_cms_create_request_accepts_maximum_tag_length():
    tag = "t" * MAX_CMS_TAG_CHARS

    request = CMSContentCreateRequest(**_create_kwargs(tags=[tag]))

    assert request.tags == [tag]


def test_cms_create_request_rejects_oversized_tag():
    with pytest.raises(PydanticValidationError):
        CMSContentCreateRequest(
            **_create_kwargs(tags=["t" * (MAX_CMS_TAG_CHARS + 1)])
        )


@pytest.mark.parametrize("invalid_tags", [[123], [None], "design", {"a": 1}])
def test_cms_create_request_rejects_invalid_tag_values(invalid_tags):
    with pytest.raises(PydanticValidationError):
        CMSContentCreateRequest(**_create_kwargs(tags=invalid_tags))


def test_cms_create_request_accepts_metadata():
    request = CMSContentCreateRequest(
        **_create_kwargs(
            metadata={
                "values": {
                    "source": "design-system",
                    "revision": 3,
                    "ratio": 0.5,
                    "reviewed": True,
                    "note": None,
                }
            }
        )
    )

    assert request.metadata.values == {
        "source": "design-system",
        "revision": 3,
        "ratio": 0.5,
        "reviewed": True,
        "note": None,
    }


def test_cms_create_request_truncates_long_metadata_strings():
    request = CMSContentCreateRequest(
        **_create_kwargs(
            metadata={
                "values": {
                    "note": "x" * (MAX_METADATA_VALUE_CHARS + 500),
                }
            }
        )
    )

    assert len(request.metadata.values["note"]) == MAX_METADATA_VALUE_CHARS


@pytest.mark.parametrize(
    "unsafe_value",
    [[1, 2], {"nested": "value"}, {1, 2}, object()],
)
def test_cms_create_request_rejects_non_scalar_metadata_values(unsafe_value):
    with pytest.raises(PydanticValidationError):
        CMSContentCreateRequest(
            **_create_kwargs(metadata={"values": {"key": unsafe_value}})
        )


def test_cms_create_request_rejects_empty_metadata_keys():
    with pytest.raises(PydanticValidationError):
        CMSContentCreateRequest(
            **_create_kwargs(metadata={"values": {"   ": "value"}})
        )


def test_cms_create_request_rejects_too_many_metadata_keys():
    values = {f"key-{index}": index for index in range(MAX_METADATA_KEYS + 1)}

    with pytest.raises(PydanticValidationError):
        CMSContentCreateRequest(**_create_kwargs(metadata={"values": values}))


def test_cms_create_request_rejects_unknown_metadata_fields():
    with pytest.raises(PydanticValidationError):
        CMSContentCreateRequest(**_create_kwargs(metadata={"unexpected": 1}))


def test_cms_create_request_forbids_extra_fields():
    with pytest.raises(PydanticValidationError):
        CMSContentCreateRequest(**_create_kwargs(tenant_id="other-tenant"))


# ---------------------------------------------------------------------------
# CMS update request
# ---------------------------------------------------------------------------


def test_cms_update_request_requires_content_id():
    with pytest.raises(PydanticValidationError):
        CMSContentUpdateRequest(title="New title")


def test_cms_update_request_defaults_leave_fields_unset():
    request = CMSContentUpdateRequest(content_id=uuid4())

    assert request.title is None
    assert request.content is None
    assert request.tags is None
    assert request.metadata is None


def test_cms_update_request_strips_title_and_content():
    request = CMSContentUpdateRequest(
        content_id=uuid4(),
        title="  New title  ",
        content="  New content.  ",
    )

    assert request.title == "New title"
    assert request.content == "New content."


@pytest.mark.parametrize("invalid_title", ["", "   ", "\n"])
def test_cms_update_request_rejects_blank_title(invalid_title):
    with pytest.raises(PydanticValidationError):
        CMSContentUpdateRequest(content_id=uuid4(), title=invalid_title)


@pytest.mark.parametrize("invalid_content", ["", "   ", "\n"])
def test_cms_update_request_rejects_blank_content(invalid_content):
    with pytest.raises(PydanticValidationError):
        CMSContentUpdateRequest(content_id=uuid4(), content=invalid_content)


def test_cms_update_request_rejects_oversized_title():
    with pytest.raises(PydanticValidationError):
        CMSContentUpdateRequest(
            content_id=uuid4(),
            title="t" * (MAX_CMS_TITLE_CHARS + 1),
        )


def test_cms_update_request_rejects_oversized_content():
    with pytest.raises(PydanticValidationError):
        CMSContentUpdateRequest(
            content_id=uuid4(),
            content="c" * (MAX_CMS_CONTENT_CHARS + 1),
        )


def test_cms_update_request_preserves_none_tags():
    request = CMSContentUpdateRequest(content_id=uuid4(), tags=None)

    assert request.tags is None


def test_cms_update_request_preserves_explicit_empty_tags():
    request = CMSContentUpdateRequest(content_id=uuid4(), tags=[])

    assert request.tags == []


def test_cms_update_request_normalizes_tags():
    request = CMSContentUpdateRequest(
        content_id=uuid4(),
        tags=["  Design ", "design", "", "UX"],
    )

    assert request.tags == ["Design", "UX"]


def test_cms_update_request_rejects_too_many_tags():
    with pytest.raises(PydanticValidationError):
        CMSContentUpdateRequest(
            content_id=uuid4(),
            tags=[f"tag-{index}" for index in range(MAX_CMS_TAGS + 1)],
        )


def test_cms_update_request_rejects_oversized_tag():
    with pytest.raises(PydanticValidationError):
        CMSContentUpdateRequest(
            content_id=uuid4(),
            tags=["t" * (MAX_CMS_TAG_CHARS + 1)],
        )


def test_cms_update_request_accepts_metadata():
    request = CMSContentUpdateRequest(
        content_id=uuid4(),
        metadata={"values": {"revision": 2}},
    )

    assert request.metadata is not None
    assert request.metadata.values == {"revision": 2}


def test_cms_update_request_rejects_unsafe_metadata():
    with pytest.raises(PydanticValidationError):
        CMSContentUpdateRequest(
            content_id=uuid4(),
            metadata={"values": {"key": [1, 2, 3]}},
        )


def test_cms_update_request_forbids_extra_fields():
    with pytest.raises(PydanticValidationError):
        CMSContentUpdateRequest(content_id=uuid4(), tenant_id="other")


def test_cms_update_request_does_not_allow_changing_content_type():
    with pytest.raises(PydanticValidationError):
        CMSContentUpdateRequest(content_id=uuid4(), content_type="guide")


# ---------------------------------------------------------------------------
# CMS publish request
# ---------------------------------------------------------------------------


def test_cms_publish_request():
    content_id = uuid4()

    request = CMSPublishRequest(
        content_id=content_id,
        comment="Ready for publication.",
    )

    assert request.content_id == content_id
    assert request.comment == "Ready for publication."


def test_cms_publish_request_accepts_uuid_string():
    content_id = uuid4()

    request = CMSPublishRequest(content_id=str(content_id))

    assert request.content_id == content_id


def test_cms_publish_request_defaults_comment_to_none():
    request = CMSPublishRequest(content_id=uuid4())

    assert request.comment is None


def test_cms_publish_request_strips_comment():
    request = CMSPublishRequest(
        content_id=uuid4(),
        comment="  Ready for publication.  ",
    )

    assert request.comment == "Ready for publication."


def test_cms_publish_request_allows_empty_comment():
    request = CMSPublishRequest(content_id=uuid4(), comment="")

    assert request.comment == ""


def test_cms_publish_request_normalizes_whitespace_comment_to_empty_string():
    request = CMSPublishRequest(content_id=uuid4(), comment="   ")

    assert request.comment == ""


def test_cms_publish_request_allows_none_comment():
    request = CMSPublishRequest(content_id=uuid4(), comment=None)

    assert request.comment is None


def test_cms_publish_request_accepts_maximum_comment_length():
    comment = "c" * MAX_COMMENT_CHARS

    request = CMSPublishRequest(content_id=uuid4(), comment=comment)

    assert request.comment == comment


def test_cms_publish_request_rejects_oversized_comment():
    with pytest.raises(PydanticValidationError):
        CMSPublishRequest(
            content_id=uuid4(),
            comment="c" * (MAX_COMMENT_CHARS + 1),
        )


def test_cms_publish_request_rejects_non_string_comment():
    with pytest.raises(PydanticValidationError):
        CMSPublishRequest(content_id=uuid4(), comment=123)


def test_cms_publish_request_requires_content_id():
    with pytest.raises(PydanticValidationError):
        CMSPublishRequest(comment="Ready for publication.")


@pytest.mark.parametrize(
    "invalid_content_id",
    ["", "not-a-uuid", "123", None],
)
def test_cms_publish_request_rejects_invalid_content_id(invalid_content_id):
    with pytest.raises(PydanticValidationError):
        CMSPublishRequest(
            content_id=invalid_content_id,
            comment="Ready for publication.",
        )


def test_cms_publish_request_forbids_extra_fields():
    with pytest.raises(PydanticValidationError):
        CMSPublishRequest(
            content_id=uuid4(),
            comment="Ready.",
            publish_immediately=True,
        )


# ---------------------------------------------------------------------------
# Content-type validation
# ---------------------------------------------------------------------------


def test_validate_content_type_default():
    assert _validate_content_type(None) == "article"


def test_validate_content_type_normalizes_value():
    assert _validate_content_type("  DOCUMENTATION  ") == "documentation"


def test_validate_content_type_rejects_invalid():
    with pytest.raises(ValidationError):
        _validate_content_type(123)


@pytest.mark.parametrize(
    "content_type,expected",
    [
        (None, "article"),
        ("article", "article"),
        ("ARTICLE", "article"),
        ("  article  ", "article"),
        ("documentation", "documentation"),
        ("DOCUMENTATION", "documentation"),
        ("  Documentation  ", "documentation"),
        ("guide", "guide"),
        ("GUIDE", "guide"),
        ("  guide  ", "guide"),
    ],
)
def test_validate_content_type_accepts_supported_values(
    content_type,
    expected: str,
):
    assert _validate_content_type(content_type) == expected


@pytest.mark.parametrize(
    "invalid_content_type",
    ["", "   ", "unknown", "blog", "page", "product", "news", "123", [], {}, True],
)
def test_validate_content_type_rejects_unsupported_values(
    invalid_content_type,
):
    with pytest.raises(ValidationError):
        _validate_content_type(invalid_content_type)


@pytest.mark.parametrize(
    "non_string_value",
    [
        123,
        1.5,
        0,
        False,
        True,
        [],
        ["article"],
        {},
        {"type": "article"},
        b"article",
        object(),
    ],
)
def test_validate_content_type_rejects_non_string_values(non_string_value):
    with pytest.raises(
        ValidationError,
        match="content_type must be a string",
    ):
        _validate_content_type(non_string_value)


@pytest.mark.parametrize(
    "unsupported_value",
    [
        "",
        "   ",
        "unknown",
        "blog",
        "page",
        "product",
        "news",
        "123",
        "article; drop table",
        "../article",
    ],
)
def test_validate_content_type_rejects_unsupported_strings_with_safe_message(
    unsupported_value: str,
):
    with pytest.raises(
        ValidationError,
        match="CMS content type is not supported",
    ) as exc_info:
        _validate_content_type(unsupported_value)

    if unsupported_value.strip():
        assert unsupported_value not in str(exc_info.value)


def test_validate_content_type_returns_string():
    assert isinstance(_validate_content_type("guide"), str)


@pytest.mark.parametrize("content_type", SUPPORTED_TYPES)
def test_validate_content_type_is_idempotent(content_type: str):
    first = _validate_content_type(content_type)
    second = _validate_content_type(first)

    assert first == second == content_type


def test_validate_content_type_raises_validation_not_authorization_error():
    with pytest.raises(ValidationError) as exc_info:
        _validate_content_type("unknown")

    assert not isinstance(exc_info.value, AuthorizationError)


# ---------------------------------------------------------------------------
# Convenience runner
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))