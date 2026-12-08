"""
Tests for structured logging configuration.

Coverage:
- Structlog and standard-library logging integration.
- JSON and console renderer selection.
- Sensitive-key and common credential-pattern redaction.
- Nested containers, cycles, depth limits, and JSON-safe values.
- Stable event-name policy.
- Standard-library extra fields.
- Exception-message and traceback suppression.
- Request correlation through context variables.
- Log-level filtering and repeated configuration.

Policy:
- Structured loggers receive fields as keyword arguments.
- Standard-library loggers receive fields through extra.
- Free-form messages become unstructured_log.
- Standalone SensitiveLogFilter sanitizes extra attributes; final
  message and exception protection is tested through configured output.

These tests do not prove that arbitrary secrets or customer content can
always be detected. Callers must avoid passing sensitive data to logs.
"""

from __future__ import annotations

import json
import logging
from copy import deepcopy
from types import SimpleNamespace

import pytest
import structlog

from app.core import logging as logging_module
from app.core.logging import (
    REDACTED_VALUE,
    configure_logging,
    get_logger,
    get_module_logger,
    normalize_event_name,
    redact_sensitive_values,
    sensitive_log_filter,
)


SECRET_MARKER = "customer-secret-must-not-leak"


# ---------------------------------------------------------------------------
# Isolation and output helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def isolated_logging(monkeypatch):
    """Restore logging configuration, named loggers, and context variables."""
    root = logging.getLogger()
    original_root_handlers = list(root.handlers)
    original_root_level = root.level
    original_root_disabled = root.disabled

    original_structlog_config = dict(structlog.get_config())
    structlog_was_configured = structlog.is_configured()
    original_context = structlog.contextvars.get_contextvars()

    named_loggers = {
        name: target
        for name, target in logging.Logger.manager.loggerDict.items()
        if isinstance(target, logging.Logger)
    }
    original_named_state = {
        name: (
            list(target.handlers),
            target.level,
            target.propagate,
            target.disabled,
            list(target.filters),
        )
        for name, target in named_loggers.items()
    }

    test_settings = SimpleNamespace(
        APP_NAME="AgenticBridge Test",
        APP_ENV="test",
        APP_VERSION="test-version",
        LOG_LEVEL="INFO",
        LOG_FORMAT_JSON=True,
        DB_ECHO=False,
    )
    monkeypatch.setattr(
        logging_module,
        "settings",
        test_settings,
    )

    structlog.contextvars.clear_contextvars()

    yield

    current_handlers = set(root.handlers)

    for target in logging.Logger.manager.loggerDict.values():
        if isinstance(target, logging.Logger):
            current_handlers.update(target.handlers)

    root.handlers = original_root_handlers
    root.setLevel(original_root_level)
    root.disabled = original_root_disabled

    for name, target in list(
        logging.Logger.manager.loggerDict.items()
    ):
        if not isinstance(target, logging.Logger):
            continue

        if name in original_named_state:
            (
                handlers,
                level,
                propagate,
                disabled,
                filters,
            ) = original_named_state[name]

            target.handlers = handlers
            target.setLevel(level)
            target.propagate = propagate
            target.disabled = disabled
            target.filters = filters
        else:
            target.handlers.clear()
            target.filters.clear()
            target.setLevel(logging.NOTSET)
            target.propagate = True
            target.disabled = False

    marker = "_agentic_bridge_logging_handler"

    for handler in current_handlers:
        if (
            getattr(handler, marker, False)
            and handler not in original_root_handlers
        ):
            handler.close()

    if structlog_was_configured:
        structlog.configure(**original_structlog_config)
    else:
        structlog.reset_defaults()

    structlog.contextvars.clear_contextvars()
    if original_context:
        structlog.contextvars.bind_contextvars(**original_context)


def configure_and_clear(capsys) -> None:
    configure_logging()
    capsys.readouterr()


def read_json_events(capsys) -> list[dict]:
    captured = capsys.readouterr()

    assert captured.err == ""

    return [
        json.loads(line)
        for line in captured.out.splitlines()
        if line.strip()
    ]


def assert_no_secret(value) -> None:
    serialized = json.dumps(
        value,
        allow_nan=False,
    )
    assert SECRET_MARKER not in serialized


def redact(event):
    return redact_sensitive_values(None, "info", event)


# ---------------------------------------------------------------------------
# Logger factories
# ---------------------------------------------------------------------------


def test_get_logger_emits_with_expected_logger_name(capsys):
    configure_and_clear(capsys)

    logger = get_logger("agentic_bridge.test")
    logger.info("factory_test")

    events = read_json_events(capsys)

    assert len(events) == 1
    assert events[0]["event"] == "factory_test"
    assert events[0]["logger"] == "agentic_bridge.test"


@pytest.mark.parametrize("name", ["", "   ", None, 123])
def test_get_logger_rejects_invalid_name(name):
    with pytest.raises(ValueError):
        get_logger(name)


@pytest.mark.parametrize(
    ("module", "expected"),
    [
        ("app.services.ingestion", "agentic_bridge.services.ingestion"),
        ("services.ingestion", "agentic_bridge.services.ingestion"),
        ("agentic_bridge.services.ingestion", "agentic_bridge.services.ingestion"),
    ],
)
def test_get_module_logger_normalizes_name(capsys, module, expected):
    configure_and_clear(capsys)

    get_module_logger(module).info("module_logger_test")

    event = read_json_events(capsys)[0]

    assert event["logger"] == expected


@pytest.mark.parametrize("module", ["", "   ", None, 123, "app."])
def test_get_module_logger_rejects_invalid_name(module):
    with pytest.raises(ValueError):
        get_module_logger(module)


# ---------------------------------------------------------------------------
# Sensitive-key redaction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sensitive_key",
    [
        "api_key",
        "apikey",
        "API_KEY",
        "password",
        "passwd",
        "secret",
        "token",
        "access_token",
        "refresh_token",
        "authorization",
        "credential",
        "credentials",
        "cookie",
        "set-cookie",
        "private_key",
        "database_url",
        "connection_string",
        "prompt",
        "completion",
        "messages",
        "embedding",
        "vector",
        "generated_code",
        "stack_trace",
        "traceback",
        "storage_url",
        "signed_url",
        "request_body",
        "response_body",
        "document_content",
        "payload",
    ],
)
def test_sensitive_keys_are_redacted(sensitive_key):
    event = {
        "event": "test_event",
        sensitive_key: SECRET_MARKER,
    }

    result = redact(event)

    assert result[sensitive_key] == REDACTED_VALUE
    assert_no_secret(result)


def test_nested_sensitive_values_are_redacted():
    event = {
        "event": "provider_request",
        "request": {
            "headers": {
                "authorization": f"Bearer {SECRET_MARKER}",
                "content_type": "application/json",
            },
            "metadata": {
                "api_key": SECRET_MARKER,
                "model": "example-model",
            },
        },
    }

    result = redact(event)

    assert result["request"]["headers"]["authorization"] == REDACTED_VALUE
    assert result["request"]["headers"]["content_type"] == "application/json"
    assert result["request"]["metadata"]["api_key"] == REDACTED_VALUE
    assert result["request"]["metadata"]["model"] == "example-model"
    assert_no_secret(result)


def test_nested_lists_and_tuples_are_sanitized():
    event = {
        "event": "batch_request",
        "items": [
            [{"api_key": SECRET_MARKER, "name": "first"}],
            ({"password": SECRET_MARKER, "name": "second"},),
        ],
    }

    result = redact(event)

    assert result["items"][0][0]["api_key"] == REDACTED_VALUE
    assert result["items"][0][0]["name"] == "first"
    assert result["items"][1][0]["password"] == REDACTED_VALUE
    assert result["items"][1][0]["name"] == "second"
    assert_no_secret(result)


def test_redaction_preserves_safe_values():
    event = {
        "event": "workflow_started",
        "workflow_id": "wf_123",
        "tenant_id": "tenant_456",
        "user_id": "user_789",
        "model": "example-model",
        "duration_ms": 123.45,
        "success": True,
        "count": 3,
        "optional": None,
    }

    assert redact(event) == event


def test_redaction_does_not_mutate_source():
    event = {
        "event": "test_event",
        "nested": {"api_key": SECRET_MARKER},
        "items": [{"password": SECRET_MARKER}],
    }
    before = deepcopy(event)

    result = redact(event)

    assert event == before
    assert result is not event
    assert result["nested"] is not event["nested"]
    assert_no_secret(result)


# ---------------------------------------------------------------------------
# String patterns, bounds, and JSON safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        f"api_key={SECRET_MARKER}",
        f"password='{SECRET_MARKER}'",
        f"Bearer {SECRET_MARKER}",
        f"https://example.com/private/{SECRET_MARKER}",
        f"postgresql://user:{SECRET_MARKER}@localhost/db",
    ],
)
def test_common_credential_patterns_are_redacted(text):
    result = redact(
        {
            "event": "diagnostic",
            "detail": text,
        }
    )

    assert_no_secret(result)


def test_jwt_like_value_is_redacted():
    token = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyIn0.signature"

    result = redact(
        {
            "event": "diagnostic",
            "detail": token,
        }
    )

    assert token not in json.dumps(result)


def test_long_string_is_bounded():
    result = redact(
        {
            "event": "diagnostic",
            "detail": "x" * 10_000,
        }
    )

    assert len(result["detail"]) <= logging_module.MAX_LOG_STRING_CHARS


def test_mapping_item_count_is_bounded():
    event = {
        f"field_{index}": index
        for index in range(200)
    }

    result = redact(event)

    assert len(result) <= logging_module.MAX_LOG_MAPPING_ITEMS


def test_sequence_item_count_is_bounded():
    result = redact(
        {
            "event": "diagnostic",
            "items": list(range(200)),
        }
    )

    assert len(result["items"]) <= logging_module.MAX_LOG_SEQUENCE_ITEMS


def test_circular_mapping_is_json_safe():
    event = {"event": "diagnostic"}
    event["nested"] = event

    result = redact(event)

    assert result["nested"] == "[CIRCULAR]"
    json.dumps(result, allow_nan=False)


def test_circular_list_is_json_safe():
    items = []
    items.append(items)

    result = redact(
        {
            "event": "diagnostic",
            "items": items,
        }
    )

    assert result["items"] == ["[CIRCULAR]"]
    json.dumps(result, allow_nan=False)


def test_deeply_nested_data_is_bounded():
    nested = {"safe": "value"}

    for _ in range(100):
        nested = {"nested": nested}

    result = redact(
        {
            "event": "diagnostic",
            "data": nested,
        }
    )

    assert "[TRUNCATED]" in json.dumps(result)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_nonfinite_numbers_are_json_safe(value):
    result = redact(
        {
            "event": "diagnostic",
            "duration_ms": value,
        }
    )

    assert result["duration_ms"] == "[NONFINITE]"
    json.dumps(result, allow_nan=False)


def test_arbitrary_objects_are_not_stringified():
    class UnsafeObject:
        def __str__(self):
            raise AssertionError("Must not stringify log objects")

        def __repr__(self):
            raise AssertionError("Must not repr log objects")

    result = redact(
        {
            "event": "diagnostic",
            "detail": UnsafeObject(),
        }
    )

    assert result["detail"] == "[UNSERIALIZABLE]"
    json.dumps(result, allow_nan=False)


# ---------------------------------------------------------------------------
# Event-name policy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("workflow_started", "workflow_started"),
        ("WORKFLOW_STARTED", "workflow_started"),
        ("  workflow_started  ", "workflow_started"),
        ("Workflow Started", "unstructured_log"),
        ("Document  Ingested", "unstructured_log"),
        ("workflow-started", "unstructured_log"),
        ("", "unstructured_log"),
        (123, "unstructured_log"),
        (None, "unstructured_log"),
        ("x" * 500, "unstructured_log"),
    ],
)
def test_event_name_policy(raw, expected):
    result = normalize_event_name(
        None,
        "info",
        {"event": raw},
    )

    assert result["event"] == expected


def test_missing_event_name_gets_safe_fallback():
    result = normalize_event_name(
        None,
        "info",
        {"workflow_id": "wf_123"},
    )

    assert result["event"] == "unstructured_log"
    assert result["workflow_id"] == "wf_123"


def test_sensitive_free_form_event_is_discarded():
    result = normalize_event_name(
        None,
        "info",
        {"event": f"Login with api_key={SECRET_MARKER}"},
    )

    assert result["event"] == "unstructured_log"
    assert_no_secret(result)


# ---------------------------------------------------------------------------
# Standard-library filter
# ---------------------------------------------------------------------------


def make_record(**extra) -> logging.LogRecord:
    return logging.getLogger("agentic_bridge.filter_test").makeRecord(
        name="agentic_bridge.filter_test",
        level=logging.INFO,
        fn=__file__,
        lno=1,
        msg="filter_test",
        args=(),
        exc_info=None,
        extra=extra,
    )


def test_sensitive_filter_returns_boolean_and_mutates_extra():
    record = make_record(
        api_key=SECRET_MARKER,
        workflow_id="wf_123",
    )

    assert sensitive_log_filter.filter(record) is True
    assert record.api_key == REDACTED_VALUE
    assert record.workflow_id == "wf_123"


def test_sensitive_filter_sanitizes_nested_extra():
    record = make_record(
        metadata={
            "password": SECRET_MARKER,
            "safe": "value",
        }
    )

    assert sensitive_log_filter.filter(record) is True
    assert record.metadata["password"] == REDACTED_VALUE
    assert record.metadata["safe"] == "value"


# ---------------------------------------------------------------------------
# Configuration and rendered JSON
# ---------------------------------------------------------------------------


def test_configure_logging_sets_root_level():
    configure_logging()

    assert logging.getLogger().level == logging.INFO


def test_configuration_event_reports_actual_renderer(capsys):
    logging_module.settings.APP_ENV = "production"
    logging_module.settings.LOG_FORMAT_JSON = False

    configure_logging()

    event = read_json_events(capsys)[0]

    assert event["event"] == "logging_configured"
    assert event["json_format"] is True


@pytest.mark.parametrize(
    "environment",
    ["test", "staging", "production"],
)
def test_nonlocal_environments_emit_json(capsys, environment):
    logging_module.settings.APP_ENV = environment
    logging_module.settings.LOG_FORMAT_JSON = False
    configure_and_clear(capsys)

    get_logger("agentic_bridge.test").info("json_test")

    event = read_json_events(capsys)[0]

    assert event["event"] == "json_test"
    assert event["environment"] == environment


@pytest.mark.parametrize("environment", ["local", "development"])
def test_local_console_rendering(capsys, environment):
    logging_module.settings.APP_ENV = environment
    logging_module.settings.LOG_FORMAT_JSON = False
    configure_and_clear(capsys)

    get_logger("agentic_bridge.test").info("console_test")

    output = capsys.readouterr()

    assert output.err == ""
    assert "console_test" in output.out


def test_structured_logger_redacts_sensitive_fields(capsys):
    configure_and_clear(capsys)

    get_logger("agentic_bridge.test").info(
        "provider_request",
        api_key=SECRET_MARKER,
        password=SECRET_MARKER,
        workflow_id="wf_123",
    )

    events = read_json_events(capsys)

    assert len(events) == 1
    assert events[0]["api_key"] == REDACTED_VALUE
    assert events[0]["password"] == REDACTED_VALUE
    assert events[0]["workflow_id"] == "wf_123"
    assert_no_secret(events)


def test_stdlib_extra_fields_are_rendered_and_redacted(capsys):
    configure_and_clear(capsys)

    logging.getLogger("agentic_bridge.stdlib_test").info(
        "workflow_started",
        extra={
            "workflow_id": "wf_123",
            "tenant_id": "tenant_456",
            "api_key": SECRET_MARKER,
        },
    )

    event = read_json_events(capsys)[0]

    assert event["workflow_id"] == "wf_123"
    assert event["tenant_id"] == "tenant_456"
    assert event["api_key"] == REDACTED_VALUE
    assert_no_secret(event)


def test_stdlib_positional_arguments_are_not_rendered(capsys):
    configure_and_clear(capsys)

    logging.getLogger("agentic_bridge.stdlib_test").info(
        "Login with %s",
        SECRET_MARKER,
    )

    event = read_json_events(capsys)[0]

    assert event["event"] == "unstructured_log"
    assert_no_secret(event)


@pytest.mark.parametrize("use_structlog", [True, False])
def test_exception_details_are_not_rendered(capsys, use_structlog):
    configure_and_clear(capsys)

    if use_structlog:
        logger = get_logger("agentic_bridge.exception_test")
    else:
        logger = logging.getLogger("agentic_bridge.exception_test")

    try:
        raise RuntimeError(SECRET_MARKER)
    except RuntimeError:
        logger.exception("workflow_failed")

    event = read_json_events(capsys)[0]

    assert event["event"] == "workflow_failed"
    assert event["exception_type"] == "RuntimeError"
    assert "exception" not in event
    assert "exc_info" not in event
    assert "Traceback" not in json.dumps(event)
    assert_no_secret(event)


def test_stack_info_is_not_rendered(capsys):
    configure_and_clear(capsys)

    logging.getLogger("agentic_bridge.stack_test").warning(
        "stack_test",
        stack_info=True,
    )

    event = read_json_events(capsys)[0]

    assert "stack_info" not in event
    assert "stack" not in event
    assert "Stack (most recent call last)" not in json.dumps(event)


# ---------------------------------------------------------------------------
# Correlation and trusted service metadata
# ---------------------------------------------------------------------------


def test_contextvars_add_request_correlation(capsys):
    configure_and_clear(capsys)

    structlog.contextvars.bind_contextvars(
        request_id="req_123",
        tenant_id="tenant_456",
    )

    get_logger("agentic_bridge.context_test").info("request_started")

    event = read_json_events(capsys)[0]

    assert event["request_id"] == "req_123"
    assert event["tenant_id"] == "tenant_456"


def test_sensitive_contextvars_are_redacted(capsys):
    configure_and_clear(capsys)

    structlog.contextvars.bind_contextvars(
        access_token=SECRET_MARKER,
    )

    get_logger("agentic_bridge.context_test").info("context_test")

    event = read_json_events(capsys)[0]

    assert event["access_token"] == REDACTED_VALUE
    assert_no_secret(event)


def test_service_metadata_cannot_be_overridden_by_event(capsys):
    configure_and_clear(capsys)

    get_logger("agentic_bridge.metadata_test").info(
        "metadata_test",
        service="untrusted-service",
        environment="untrusted-environment",
        version="untrusted-version",
    )

    event = read_json_events(capsys)[0]

    assert event["service"] == "AgenticBridge Test"
    assert event["environment"] == "test"
    assert event["version"] == "test-version"


# ---------------------------------------------------------------------------
# Levels and repeated configuration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ("DEBUG", logging.DEBUG),
        ("INFO", logging.INFO),
        ("WARNING", logging.WARNING),
        ("ERROR", logging.ERROR),
        ("CRITICAL", logging.CRITICAL),
        ("invalid", logging.INFO),
    ],
)
def test_configured_level(configured, expected):
    logging_module.settings.LOG_LEVEL = configured

    configure_logging()

    assert logging.getLogger().level == expected


def test_info_logs_are_filtered_at_warning_level(capsys):
    logging_module.settings.LOG_LEVEL = "WARNING"
    configure_and_clear(capsys)

    logger = get_logger("agentic_bridge.level_test")
    logger.info("hidden_info")
    logger.warning("visible_warning")

    events = read_json_events(capsys)

    assert [event["event"] for event in events] == [
        "visible_warning"
    ]


def test_repeated_configuration_does_not_duplicate_output(capsys):
    configure_logging()
    configure_logging()
    capsys.readouterr()

    get_logger("agentic_bridge.repeat_test").info("single_event")

    events = read_json_events(capsys)

    assert len(events) == 1
    assert events[0]["event"] == "single_event"


def test_uvicorn_logs_are_emitted_once(capsys):
    configure_and_clear(capsys)

    logging.getLogger("uvicorn.error").warning("server_warning")

    events = read_json_events(capsys)

    assert len(events) == 1
    assert events[0]["event"] == "server_warning"
    assert events[0]["logger"] == "uvicorn.error"