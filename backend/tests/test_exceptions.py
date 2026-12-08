"""
Tests for AgenticBridge application exceptions.

The implementation belongs in app/core/exceptions.py.
This file imports and tests that implementation.

Messages and details are caller-controlled. These tests verify that
serialization excludes internal exception state, not that arbitrary
caller-supplied sensitive data is automatically sanitized.
"""

from __future__ import annotations

import json

import pytest

from app.core.exceptions import (
    AppError,
    ApprovalRequiredError,
    AuthenticationError,
    AuthorizationError,
    ConflictError,
    DatabaseError,
    DatabaseIntegrityError,
    ExternalProviderError,
    InvalidTokenError,
    NotFoundError,
    PersistenceError,
    ProviderTimeoutError,
    QuotaExceededError,
    RateLimitError,
    ResourceAlreadyExistsError,
    ValidationError,
    WorkflowError,
    WorkflowNotFoundError,
    WorkflowStateError,
)


# ---------------------------------------------------------------------------
# Default metadata and public serialization
# ---------------------------------------------------------------------------


ERROR_CASES = [
    pytest.param(
        AppError,
        "internal_error",
        500,
        False,
        id="base",
    ),
    pytest.param(
        ValidationError,
        "validation_error",
        422,
        False,
        id="validation",
    ),
    pytest.param(
        AuthenticationError,
        "authentication_error",
        401,
        False,
        id="authentication",
    ),
    pytest.param(
        AuthorizationError,
        "authorization_error",
        403,
        False,
        id="authorization",
    ),
    pytest.param(
        InvalidTokenError,
        "authentication_error",
        401,
        False,
        id="invalid-token",
    ),
    pytest.param(
        NotFoundError,
        "not_found",
        404,
        False,
        id="not-found",
    ),
    pytest.param(
        WorkflowNotFoundError,
        "workflow_not_found",
        404,
        False,
        id="workflow-not-found",
    ),
    pytest.param(
        ConflictError,
        "conflict",
        409,
        False,
        id="conflict",
    ),
    pytest.param(
        ResourceAlreadyExistsError,
        "resource_already_exists",
        409,
        False,
        id="already-exists",
    ),
    pytest.param(
        RateLimitError,
        "rate_limit_exceeded",
        429,
        True,
        id="rate-limit",
    ),
    pytest.param(
        ExternalProviderError,
        "external_provider_error",
        502,
        True,
        id="external-provider",
    ),
    pytest.param(
        ProviderTimeoutError,
        "provider_timeout",
        504,
        True,
        id="provider-timeout",
    ),
    pytest.param(
        WorkflowStateError,
        "workflow_error",
        409,
        False,
        id="workflow-state",
    ),
    pytest.param(
        ApprovalRequiredError,
        "approval_required",
        202,
        False,
        id="approval-required",
    ),
    pytest.param(
        PersistenceError,
        "persistence_error",
        500,
        False,
        id="persistence",
    ),
    pytest.param(
        DatabaseError,
        "database_error",
        503,
        True,
        id="database",
    ),
    pytest.param(
        DatabaseIntegrityError,
        "database_integrity_error",
        409,
        False,
        id="database-integrity",
    ),
    pytest.param(
        QuotaExceededError,
        "quota_exceeded",
        429,
        False,
        id="quota",
    ),
]


@pytest.mark.parametrize(
    "error_type, expected_code, expected_status, expected_retryable",
    ERROR_CASES,
)
def test_error_defaults(
    error_type,
    expected_code,
    expected_status,
    expected_retryable,
):
    error = error_type()

    assert isinstance(error, AppError)
    assert isinstance(error, Exception)
    assert error.code == expected_code
    assert error.http_status == expected_status
    assert error.retryable is expected_retryable
    assert isinstance(error.message, str)
    assert error.message
    assert str(error) == error.message
    assert error.details == {}


@pytest.mark.parametrize(
    "error_type, expected_code, expected_status, expected_retryable",
    ERROR_CASES,
)
def test_error_serialization_contract(
    error_type,
    expected_code,
    expected_status,
    expected_retryable,
):
    error = error_type("Safe public message.")

    payload = error.to_dict()
    public_error = payload["error"]

    assert set(payload) == {"error"}

    assert public_error["code"] == expected_code
    assert public_error["message"] == "Safe public message."
    assert public_error["status"] == expected_status
    assert public_error["status"] == error.http_status
    assert public_error["retryable"] is expected_retryable

    assert "details" not in public_error
    assert "headers" not in public_error

    assert json.loads(json.dumps(payload)) == payload


# ---------------------------------------------------------------------------
# Exception hierarchy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "child, parent",
    [
        (ValidationError, AppError),
        (AuthenticationError, AppError),
        (AuthorizationError, AppError),
        (InvalidTokenError, AuthenticationError),
        (NotFoundError, AppError),
        (WorkflowNotFoundError, NotFoundError),
        (ResourceAlreadyExistsError, ConflictError),
        (RateLimitError, AppError),
        (ProviderTimeoutError, ExternalProviderError),
        (WorkflowStateError, WorkflowError),
        (ApprovalRequiredError, AppError),
        (PersistenceError, AppError),
        (DatabaseIntegrityError, DatabaseError),
    ],
)
def test_exception_hierarchy(child, parent):
    assert issubclass(child, parent)


def test_base_error_can_be_raised_and_caught():
    with pytest.raises(AppError) as exc_info:
        raise AppError("Expected failure")

    assert exc_info.value.message == "Expected failure"


# ---------------------------------------------------------------------------
# Custom metadata
# ---------------------------------------------------------------------------


def test_base_error_accepts_custom_message():
    error = AppError("Custom application failure")

    assert error.message == "Custom application failure"
    assert str(error) == "Custom application failure"
    assert error.args == ("Custom application failure",)


def test_base_error_preserves_explicit_empty_message():
    error = AppError("")

    assert error.message == ""
    assert str(error) == ""


def test_base_error_accepts_custom_code():
    error = AppError(
        "Custom failure",
        code="custom_failure",
    )

    assert error.code == "custom_failure"
    assert error.to_dict()["error"]["code"] == "custom_failure"


def test_base_error_accepts_custom_status():
    error = AppError(
        "Custom failure",
        http_status=418,
    )

    assert error.http_status == 418
    assert error.to_dict()["error"]["status"] == 418


@pytest.mark.parametrize("retryable", [True, False])
def test_base_error_accepts_retryable_override(retryable):
    error = AppError(
        "Custom failure",
        retryable=retryable,
    )

    assert error.retryable is retryable
    assert error.to_dict()["error"]["retryable"] is retryable


def test_retryable_subclass_accepts_false_override():
    error = ExternalProviderError(retryable=False)

    assert error.retryable is False


def test_custom_metadata_does_not_change_class_defaults():
    AppError(
        "Custom failure",
        code="custom_failure",
        http_status=418,
        retryable=True,
    )

    fresh_error = AppError()

    assert fresh_error.code == "internal_error"
    assert fresh_error.http_status == 500
    assert fresh_error.retryable is False


# ---------------------------------------------------------------------------
# Details
# ---------------------------------------------------------------------------


def test_error_details_default_to_empty_dictionary():
    error = AppError("Failure")

    assert error.details == {}


def test_error_supports_details():
    details = {"resource": "workflow"}

    error = AppError(
        "Failure",
        details=details,
    )

    assert error.details == details


def test_constructor_copies_nested_details():
    details = {
        "workflow": {
            "step": "validation",
        },
    }

    error = AppError(
        "Failure",
        details=details,
    )

    details["workflow"]["step"] = "publishing"

    assert error.details["workflow"]["step"] == "validation"


def test_details_are_isolated_between_instances():
    first = AppError()
    second = AppError()

    first.details["resource"] = "workflow"

    assert second.details == {}


def test_serialized_details_do_not_mutate_exception():
    error = AppError(
        "Failure",
        details={
            "workflow": {
                "step": "validation",
            },
        },
    )

    payload = error.to_dict()
    payload["error"]["details"]["workflow"]["step"] = "publishing"

    assert error.details["workflow"]["step"] == "validation"


def test_validation_error_serializes_details():
    error = ValidationError(
        message="Invalid title.",
        details={"field": "title"},
    )

    assert error.to_dict() == {
        "error": {
            "code": "validation_error",
            "message": "Invalid title.",
            "status": 422,
            "retryable": False,
            "details": {"field": "title"},
        },
    }


@pytest.mark.parametrize("details", [None, {}])
def test_serialization_omits_empty_details(details):
    error = ValidationError(
        "Invalid title.",
        details=details,
    )

    assert "details" not in error.to_dict()["error"]


def test_json_compatible_details_round_trip():
    error = ValidationError(
        "Invalid title.",
        details={
            "field": "title",
            "provided_length": 0,
            "valid": False,
            "suggestions": ["Add a title"],
            "context": None,
        },
    )

    payload = error.to_dict()

    assert json.loads(json.dumps(payload)) == payload


# ---------------------------------------------------------------------------
# Headers
# ---------------------------------------------------------------------------


def test_authentication_error_has_bearer_header():
    error = AuthenticationError()

    assert error.headers == {
        "WWW-Authenticate": "Bearer",
    }


def test_invalid_token_inherits_bearer_header():
    error = InvalidTokenError()

    assert error.headers == {
        "WWW-Authenticate": "Bearer",
    }


def test_default_headers_are_isolated_between_instances():
    first = AuthenticationError()
    second = AuthenticationError()

    first.headers["X-Test"] = "first"

    assert "X-Test" not in second.headers
    assert "X-Test" not in AuthenticationError.headers


def test_constructor_copies_supplied_headers():
    headers = {"X-Request-ID": "request-123"}

    error = AppError(headers=headers)
    headers["X-Request-ID"] = "changed"

    assert error.headers == {
        "X-Request-ID": "request-123",
    }


def test_explicit_empty_headers_override_default_headers():
    error = AuthenticationError(headers={})

    assert error.headers == {}


def test_headers_are_not_included_in_public_payload():
    error = AuthenticationError()

    payload = error.to_dict()

    assert "headers" not in payload
    assert "headers" not in payload["error"]


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------


def test_rate_limit_defaults_retry_after():
    error = RateLimitError()

    assert error.retry_after_seconds == 60
    assert error.headers["Retry-After"] == "60"


@pytest.mark.parametrize("seconds", [0, 1, 30, 45, 60, 300])
def test_rate_limit_supports_retry_after(seconds):
    error = RateLimitError(
        "Too many requests.",
        retry_after_seconds=seconds,
    )

    assert error.retry_after_seconds == seconds
    assert error.headers["Retry-After"] == str(seconds)


def test_rate_limit_serialization():
    error = RateLimitError(
        "Too many requests.",
        retry_after_seconds=45,
    )

    assert error.to_dict() == {
        "error": {
            "code": "rate_limit_exceeded",
            "message": "Too many requests.",
            "status": 429,
            "retryable": True,
            "retry_after_seconds": 45,
        },
    }


def test_rate_limit_preserves_additional_headers():
    error = RateLimitError(
        retry_after_seconds=30,
        headers={"X-Request-ID": "request-123"},
    )

    assert error.headers == {
        "X-Request-ID": "request-123",
        "Retry-After": "30",
    }


def test_rate_limit_does_not_mutate_supplied_headers():
    headers = {"X-Request-ID": "request-123"}

    RateLimitError(
        retry_after_seconds=30,
        headers=headers,
    )

    assert headers == {
        "X-Request-ID": "request-123",
    }


def test_rate_limit_retry_header_matches_retry_metadata():
    error = RateLimitError(
        retry_after_seconds=30,
        headers={"Retry-After": "999"},
    )

    assert error.headers["Retry-After"] == "30"
    assert error.to_dict()["error"]["retry_after_seconds"] == 30


@pytest.mark.parametrize(
    "seconds",
    [-1, 1.5, "30", None, True, False],
)
def test_rate_limit_rejects_invalid_retry_after(seconds):
    with pytest.raises(ValueError):
        RateLimitError(retry_after_seconds=seconds)


def test_non_rate_limit_error_omits_retry_after():
    error = ValidationError("Invalid title.")

    public_error = error.to_dict()["error"]

    assert public_error["retryable"] is False
    assert "retry_after_seconds" not in public_error


# ---------------------------------------------------------------------------
# Provider and workflow contracts
# ---------------------------------------------------------------------------


def test_provider_timeout_status_is_consistent():
    error = ProviderTimeoutError()

    assert isinstance(error, ExternalProviderError)
    assert error.retryable is True
    assert error.http_status == 504
    assert error.to_dict()["error"]["status"] == 504


def test_provider_timeout_can_override_status_explicitly():
    error = ProviderTimeoutError(http_status=502)

    assert error.http_status == 502
    assert error.to_dict()["error"]["status"] == 502


def test_workflow_state_error_contract():
    error = WorkflowStateError(
        "Invalid workflow transition."
    )

    assert isinstance(error, WorkflowError)

    assert error.to_dict() == {
        "error": {
            "code": "workflow_error",
            "message": "Invalid workflow transition.",
            "status": 409,
            "retryable": False,
        },
    }


def test_workflow_not_found_contract():
    error = WorkflowNotFoundError(
        "Workflow not found."
    )

    assert isinstance(error, NotFoundError)
    assert error.code == "workflow_not_found"
    assert error.http_status == 404
    assert error.to_dict()["error"]["status"] == 404


def test_approval_required_contract():
    error = ApprovalRequiredError(
        "Human approval is required."
    )

    assert error.code == "approval_required"
    assert error.http_status == 202
    assert error.retryable is False
    assert error.to_dict()["error"]["status"] == 202


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def test_persistence_error_supports_safe_context():
    error = PersistenceError(
        "The workflow could not be saved.",
        details={"operation": "save_workflow"},
    )

    assert error.to_dict() == {
        "error": {
            "code": "persistence_error",
            "message": "The workflow could not be saved.",
            "status": 500,
            "retryable": False,
            "details": {"operation": "save_workflow"},
        },
    }


def test_persistence_error_supports_retryable_override():
    error = PersistenceError(retryable=True)

    assert error.retryable is True
    assert error.to_dict()["error"]["retryable"] is True


# ---------------------------------------------------------------------------
# Internal exception isolation
# ---------------------------------------------------------------------------


def test_chained_internal_exception_is_not_serialized():
    internal_message = (
        "INTERNAL_ONLY: database connection failed; "
        "password=test-secret"
    )

    with pytest.raises(PersistenceError) as exc_info:
        try:
            raise RuntimeError(internal_message)
        except RuntimeError as cause:
            raise PersistenceError(
                "The requested data operation could not be completed.",
                details={"operation": "save"},
            ) from cause

    error = exc_info.value

    assert isinstance(error.__cause__, RuntimeError)
    assert str(error.__cause__) == internal_message

    payload = error.to_dict()
    serialized = json.dumps(payload)

    assert internal_message not in serialized
    assert "test-secret" not in serialized

    assert set(payload) == {"error"}
    assert set(payload["error"]) == {
        "code",
        "message",
        "status",
        "retryable",
        "details",
    }


def test_arbitrary_exception_attributes_are_not_serialized():
    error = AppError("Safe public message.")
    error.internal_debug_context = {
        "credential": "internal-only-value",
    }

    serialized = json.dumps(error.to_dict())

    assert "internal_debug_context" not in serialized
    assert "internal-only-value" not in serialized