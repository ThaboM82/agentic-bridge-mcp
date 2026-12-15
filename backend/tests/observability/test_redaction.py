"""Tests for app.observability.redaction."""
from __future__ import annotations

import copy
import dataclasses
import io
import logging
import re
import threading
import time

import pytest

from app.observability.redaction import (
    REDACTED,
    RedactingFilter,
    Redactor,
    install_log_redaction,
    redact_mapping,
    redact_text,
    redact_value,
    remove_log_redaction,
)

# Synthetic values only. Nothing here is a real credential.
VALID_CARD = "4111 1111 1111 1111"
INVALID_CARD = "4111 1111 1111 1112"
VALID_SA_ID = "8001015009087"
INVALID_SA_ID = "8001015009088"
JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.c2lnbmF0dXJl"
PEM = "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASC\n-----END PRIVATE KEY-----"


# --------------------------------------------------------------------------
# Text redaction: secrets
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, secret",
    [
        ("Authorization: Bearer abc.def-123", "abc.def-123"),
        ("curl -H 'authorization: bearer ABC123xyz'", "ABC123xyz"),
        ("key sk-proj-abcdefghijklmnop1234", "abcdefghijklmnop1234"),
        ("key sk-ant-api03-abcdefghijklmnop1234", "abcdefghijklmnop1234"),
        ("token ghp_abcdefghijklmnopqrstuvwx", "abcdefghijklmnopqrstuvwx"),
        ("token github_pat_abcdefghijklmnopqrstuvwxyz", "abcdefghijklmnopqrstuvwxyz"),
        ("slack xoxb-abcdefghijklmnopqrstuv", "abcdefghijklmnopqrstuv"),
        ("aws AKIAIOSFODNN7EXAMPLE", "AKIAIOSFODNN7EXAMPLE"),
        ("gcp AIza" + "A" * 35, "A" * 35),
        ("postgresql://user:hunter2@localhost:5432/db", "hunter2"),
        ("redis://default:s3cr3tpw@cache:6379/0", "s3cr3tpw"),
        ("password=hunter2 next", "hunter2"),
        ("passwd: hunter2", "hunter2"),
        ("api-key = abc123xyz", "abc123xyz"),
        ('{"api_key": "abc123xyz"}', "abc123xyz"),
        ("{'client_secret': 'abc123xyz'}", "abc123xyz"),
        ("Cookie: session_id=abc123xyz", "abc123xyz"),
        ("Authorization: Basic dXNlcjpwYXNzd29yZA==", "dXNlcjpwYXNzd29yZA"),
        (f"jwt {JWT}", "eyJzdWIiOiIxMjM0NTY3ODkwIn0"),
        (PEM, "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC"),
    ],
)
def test_text_secrets_removed(raw, secret):
    assert secret not in redact_text(raw)


def test_bearer_keeps_scheme_marker():
    assert redact_text("Authorization: Bearer abc.def-123") == "Authorization: [REDACTED]"
    assert redact_text("got Bearer abc.def-123 here") == "got Bearer [REDACTED] here"


def test_url_credentials_keep_scheme_user_and_host():
    out = redact_text("postgresql://svc:hunter2@db.internal:5432/app")
    assert out == "postgresql://svc:[REDACTED]@db.internal:5432/app"


def test_kv_preserves_quote_style():
    assert redact_text('{"password": "hunter2"}') == '{"password": "[REDACTED]"}'
    assert redact_text("{'password': 'hunter2'}") == "{'password': '[REDACTED]'}"


def test_private_key_block_spanning_lines_is_replaced_whole():
    out = redact_text(f"before\n{PEM}\nafter")
    assert out == "before\n[REDACTED_PRIVATE_KEY]\nafter"


def test_unterminated_private_key_block_is_masked_to_the_end():
    out = redact_text("log start\n-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBg")
    assert out == "log start\n[REDACTED_PRIVATE_KEY]"


# --------------------------------------------------------------------------
# Text redaction: PII
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, pii",
    [
        ("mail thabo@example.co.za now", "thabo@example.co.za"),
        ("mail first.last+tag@sub.example.com now", "first.last+tag@sub.example.com"),
        ("call +27 82 123 4567 today", "123 4567"),
        ("call 082 123 4567 today", "123 4567"),
        ("call (011) 555-0100 today", "555-0100"),
        (f"card {VALID_CARD}", "4111"),
        ("card 4111-1111-1111-1111", "4111"),
        ("card 4111111111111111", "4111"),
        (f"id {VALID_SA_ID}", VALID_SA_ID),
    ],
)
def test_text_pii_removed(raw, pii):
    assert pii not in redact_text(raw)


@pytest.mark.parametrize(
    "raw, marker",
    [
        ("thabo@example.com", "[REDACTED_EMAIL]"),
        ("+27 82 123 4567", "[REDACTED_PHONE]"),
        (VALID_CARD, "[REDACTED_CARD]"),
        (VALID_SA_ID, "[REDACTED_ID]"),
        ("sk-abcdefghijklmnop1234", "[REDACTED_KEY]"),
        (JWT, "[REDACTED_JWT]"),
    ],
)
def test_placeholder_labels(raw, marker):
    assert redact_text(raw) == marker


@pytest.mark.parametrize(
    "benign",
    [
        "run at 2026-12-14 10 tests passed",
        "max_tokens=512 total_tokens=900",
        "prompt_tokens: 12, completion_tokens: 34",
        "latency 123456789 ms is odd but not a phone",
        "order 1234567890123 plain number",
        f"luhn-invalid card {INVALID_CARD}",
        f"luhn-invalid id {INVALID_SA_ID}",
        "version 1.2.3 build 4567",
        "score 0.8123 over 14 cases",
        "plain sentence with no secrets at all",
        "",
    ],
)
def test_benign_text_untouched(benign):
    assert redact_text(benign) == benign


def test_default_does_not_redact_ips():
    assert redact_text("host 10.0.0.5") == "host 10.0.0.5"


def test_redact_text_is_idempotent():
    raw = f"Bearer abc123 {VALID_CARD} thabo@example.com password=hunter2 {JWT}"
    once = redact_text(raw)
    assert redact_text(once) == once


def test_multiple_secrets_in_one_string():
    raw = "user thabo@example.com used sk-abcdefghijklmnop1234 with password=hunter2"
    out = redact_text(raw)
    for leaked in ("thabo@example.com", "sk-abcdefghijklmnop1234", "hunter2"):
        assert leaked not in out


def test_unicode_and_multiline_text_survive():
    raw = "Ünïcode ✓ line1\nline2 thabo@example.com\n日本語"
    out = redact_text(raw)
    assert "thabo@example.com" not in out
    assert out.startswith("Ünïcode ✓ line1\nline2")
    assert out.endswith("日本語")


def test_surrounding_text_is_preserved_around_matches():
    assert redact_text("a thabo@example.com b") == "a [REDACTED_EMAIL] b"
    assert redact_text("(+27 82 123 4567)") == "([REDACTED_PHONE])"


def test_none_and_non_string_text_pass_through():
    assert redact_text("") == ""
    assert redact_text(None) is None  # type: ignore[arg-type]
    assert redact_text(123) == 123  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# Mapping / value redaction
# --------------------------------------------------------------------------
def test_mapping_nested_and_types():
    data = {
        "Authorization": "Bearer x",
        "usage": {"total_tokens": 10, "prompt_tokens": 4},
        "items": [{"password": "p"}, ("a@b.com", 1)],
        "n": 3,
    }
    out = redact_mapping(data)
    assert out["Authorization"] == "[REDACTED]"
    assert out["usage"] == {"total_tokens": 10, "prompt_tokens": 4}
    assert out["items"][0]["password"] == "[REDACTED]"
    assert out["items"][1] == ("[REDACTED_EMAIL]", 1)
    assert data["items"][0]["password"] == "p"


def test_input_is_never_mutated():
    data = {"password": "p", "nested": {"api_key": "k", "email": "a@b.com"}, "list": ["a@b.com"]}
    snapshot = copy.deepcopy(data)
    redact_mapping(data)
    redact_value(data)
    assert data == snapshot


@pytest.mark.parametrize(
    "key",
    ["password", "PASSWORD", "Password", "db_password", "api_key", "API-KEY", "apiKey",
     "client_secret", "access_token", "refresh_token", "Authorization", "x-authorization",
     "private_key", "aws_access_key_id", "cookie", "Set-Cookie", "session_id", "credentials"],
)
def test_sensitive_keys_are_masked_whatever_the_case(key):
    assert redact_mapping({key: "value"})[key] == REDACTED


@pytest.mark.parametrize(
    "key",
    ["max_tokens", "total_tokens", "prompt_tokens", "completion_tokens", "input_tokens",
     "output_tokens", "cached_tokens", "reasoning_tokens", "token_count", "model", "score", "case_id"],
)
def test_non_secret_keys_keep_values(key):
    assert redact_mapping({key: 123})[key] == 123


def test_sensitive_key_masks_container_values_wholesale():
    out = redact_mapping({"credentials": {"user": "a", "pass": "b"}, "secrets": ["x", "y"]})
    assert out == {"credentials": REDACTED, "secrets": REDACTED}


def test_sensitive_key_with_none_stays_none():
    assert redact_mapping({"password": None})["password"] is None


def test_non_string_keys_are_supported():
    out = redact_mapping({1: "thabo@example.com", ("a", "b"): "ok"})
    assert out[1] == "[REDACTED_EMAIL]"
    assert out[("a", "b")] == "ok"


def test_scalars_pass_through_unchanged():
    assert redact_value(None) is None
    assert redact_value(True) is True
    assert redact_value(7) == 7
    assert redact_value(0.5) == 0.5


def test_sequences_keep_their_type():
    out = redact_value({"l": ["a@b.com"], "t": ("a@b.com",), "s": {"a@b.com"}})
    assert out["l"] == ["[REDACTED_EMAIL]"]
    assert out["t"] == ("[REDACTED_EMAIL]",)
    assert out["s"] == {"[REDACTED_EMAIL]"}


def test_bytes_are_decoded_and_redacted():
    assert redact_value(b"mail thabo@example.com") == "mail [REDACTED_EMAIL]"
    assert redact_value(b"\xff\xfe bad bytes") is not None


def test_dataclass_is_converted_and_redacted():
    @dataclasses.dataclass
    class Creds:
        user: str
        password: str
        note: str

    out = redact_value(Creds("thabo", "hunter2", "mail thabo@example.com"))
    assert out == {"user": "thabo", "password": REDACTED, "note": "mail [REDACTED_EMAIL]"}


def test_dataclass_class_object_is_not_treated_as_an_instance():
    @dataclasses.dataclass
    class Creds:
        password: str

    assert redact_value(Creds) is Creds


def test_model_dump_objects_are_supported():
    class Fake:
        def model_dump(self):
            return {"api_key": "k", "text": "a@b.com"}

    assert redact_value(Fake()) == {"api_key": REDACTED, "text": "[REDACTED_EMAIL]"}


def test_broken_model_dump_returns_object_unchanged():
    class Broken:
        def model_dump(self):
            raise RuntimeError("boom")

    obj = Broken()
    assert redact_value(obj) is obj


def test_unknown_objects_are_returned_unchanged():
    obj = object()
    assert redact_value(obj) is obj


def test_redact_mapping_returns_empty_dict_for_non_mapping_result():
    assert redact_mapping([]) == {}  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# Cycles, depth, shared references
# --------------------------------------------------------------------------
def test_cycle_and_depth():
    a: dict = {}
    a["self"] = a
    assert redact_value(a) == {"self": "[REDACTED_CYCLE]"}


def test_list_cycle_is_handled():
    items: list = []
    items.append(items)
    assert redact_value(items) == ["[REDACTED_CYCLE]"]


def test_shared_reference_is_not_mistaken_for_a_cycle():
    shared = {"email": "a@b.com"}
    out = redact_value({"x": shared, "y": shared})
    assert out["x"] == out["y"] == {"email": "[REDACTED_EMAIL]"}


def test_depth_limit_truncates_instead_of_recursing_forever():
    r = Redactor(max_depth=3)
    deep: dict = {"a": {"b": {"c": {"d": "a@b.com"}}}}
    assert r.redact_value(deep) == {"a": {"b": {"c": "[REDACTED_DEPTH_LIMIT]"}}}


def test_default_depth_survives_deep_but_finite_structures():
    node: dict = {"leaf": "a@b.com"}
    for _ in range(20):
        node = {"child": node}
    out = redact_value(node)
    for _ in range(20):
        out = out["child"]
    assert out == {"leaf": "[REDACTED_EMAIL]"}


# --------------------------------------------------------------------------
# Redactor configuration
# --------------------------------------------------------------------------
def test_extra_keys_and_ips():
    r = Redactor(extra_sensitive_keys=["ssn"], redact_ips=True)
    assert r.redact_mapping({"user_ssn": "123"})["user_ssn"] == "[REDACTED]"
    assert "10.0.0.5" not in r.redact_text("host 10.0.0.5")


def test_extra_keys_apply_inside_free_text():
    r = Redactor(extra_sensitive_keys=["ssn"])
    assert "123-45" not in r.redact_text("user_ssn=123-45-6789 ok")


def test_ip_redaction_leaves_invalid_addresses_and_versions():
    r = Redactor(redact_ips=True)
    assert r.redact_text("version 1.2.3") == "version 1.2.3"
    assert r.redact_text("addr 999.999.999.999") == "addr 999.999.999.999"
    assert r.redact_text("a 192.168.1.1 b") == "a [REDACTED_IP] b"


def test_extra_patterns_string_and_callable():
    r = Redactor(
        extra_patterns=[
            (re.compile(r"ACME-\d{6}"), "[REDACTED_ACME]"),
            (re.compile(r"CASE-(\d+)"), lambda m: f"CASE-{'*' * len(m.group(1))}"),
        ]
    )
    assert r.redact_text("ref ACME-123456 and CASE-9876") == "ref [REDACTED_ACME] and CASE-****"


def test_empty_extra_key_is_ignored():
    r = Redactor(extra_sensitive_keys=["", None])  # type: ignore[list-item]
    assert r.redact_mapping({"model": "x"}) == {"model": "x"}


def test_redactors_do_not_share_state():
    strict = Redactor(redact_ips=True)
    lenient = Redactor()
    assert strict.redact_text("10.0.0.5") == "[REDACTED_IP]"
    assert lenient.redact_text("10.0.0.5") == "10.0.0.5"


def test_redact_keys_option_controls_mapping_keys():
    data = {"a@b.com": "c@d.com"}
    assert Redactor().redact_mapping(data) == {"[REDACTED_EMAIL]": "[REDACTED_EMAIL]"}
    assert Redactor(redact_keys=False).redact_mapping(data) == {"a@b.com": "[REDACTED_EMAIL]"}


def test_max_depth_must_be_positive():
    with pytest.raises(ValueError):
        Redactor(max_depth=0)


# --------------------------------------------------------------------------
# Logging integration
# --------------------------------------------------------------------------
@pytest.fixture
def captured():
    """Logger with a redacting handler writing to a StringIO."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    handler.addFilter(RedactingFilter())
    logger = logging.getLogger(f"redaction-test-{id(stream)}")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(handler)
    yield logger, stream
    logger.removeHandler(handler)


def test_logging_filter(caplog):
    logger = logging.getLogger("redaction-test")
    flt = RedactingFilter()
    logger.addFilter(flt)
    try:
        with caplog.at_level(logging.INFO, logger="redaction-test"):
            logger.info(
                "login %s password=%s", "thabo@example.com", "hunter2",
                extra={"api_key": "sk-abcdefghijklmnop1234"},
            )
        text = caplog.text + str(caplog.records[0].__dict__)
        assert "hunter2" not in text and "thabo@example.com" not in text
        assert "sk-abcdefghijklmnop1234" not in text
    finally:
        logger.removeFilter(flt)


def test_filter_always_lets_the_record_through(captured):
    logger, stream = captured
    logger.info("hello")
    assert "hello" in stream.getvalue()


def test_percent_args_are_redacted_and_cleared(captured):
    logger, stream = captured
    logger.warning("user=%s card=%s", "thabo@example.com", VALID_CARD)
    out = stream.getvalue()
    assert "thabo@example.com" not in out and "4111" not in out
    assert "[REDACTED_EMAIL]" in out and "[REDACTED_CARD]" in out


def test_dict_args_are_redacted(captured):
    logger, stream = captured
    logger.info("login %(email)s", {"email": "thabo@example.com"})
    assert "thabo@example.com" not in stream.getvalue()


def test_malformed_format_does_not_raise(captured):
    logger, stream = captured
    logger.info("needs two %s %s", "only-one")  # must not propagate an exception


def test_extra_fields_are_redacted_by_key_and_value():
    flt = RedactingFilter()
    record = logging.makeLogRecord({
        "msg": "x", "api_key": "k", "note": "mail a@b.com", "n": 5,
        "payload": {"password": "p", "text": "a@b.com"}, "password": None,
    })
    flt.filter(record)
    assert record.api_key == REDACTED
    assert record.note == "mail [REDACTED_EMAIL]"
    assert record.n == 5
    assert record.payload == {"password": REDACTED, "text": "[REDACTED_EMAIL]"}
    assert record.password is None


def test_standard_record_attributes_are_untouched():
    flt = RedactingFilter()
    record = logging.makeLogRecord({"msg": "x", "name": "svc", "levelno": logging.INFO})
    flt.filter(record)
    assert record.name == "svc" and record.levelno == logging.INFO


def test_exception_traceback_is_redacted(captured):
    logger, stream = captured
    try:
        raise ValueError("bad login for thabo@example.com password=hunter2")
    except ValueError:
        logger.exception("failed")
    out = stream.getvalue()
    assert "Traceback" in out and "ValueError" in out
    assert "thabo@example.com" not in out and "hunter2" not in out


def test_stack_info_is_redacted():
    flt = RedactingFilter()
    record = logging.makeLogRecord({"msg": "x"})
    record.stack_info = "frame password=hunter2"
    flt.filter(record)
    assert "hunter2" not in record.stack_info


def test_filter_uses_a_custom_redactor():
    flt = RedactingFilter(Redactor(redact_ips=True))
    record = logging.makeLogRecord({"msg": "from 10.0.0.5"})
    flt.filter(record)
    assert record.msg == "from [REDACTED_IP]"


def test_install_log_redaction_covers_root_handlers():
    root = logging.getLogger()
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    previous_level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    flt = install_log_redaction()
    try:
        logging.getLogger("some.child").info("mail thabo@example.com")
        assert "thabo@example.com" not in stream.getvalue()
        assert "[REDACTED_EMAIL]" in stream.getvalue()
    finally:
        remove_log_redaction(flt)
        root.removeHandler(handler)
        root.setLevel(previous_level)


# --------------------------------------------------------------------------
# Robustness: performance and concurrency
# --------------------------------------------------------------------------
# Payloads are large, so give each a short name. Pytest uses the parameter value as
# the test ID by default, and on Windows an ID over 32,767 characters overflows the
# PYTEST_CURRENT_TEST environment variable and errors out at setup.
PATHOLOGICAL = {
    "letters": "a" * 200_000,
    "digit_space": "1 " * 100_000,
    "digit_dash": "1-" * 100_000,
    "password_value": "password=" + "x" * 100_000,
    "jwt_prefix": "eyJ" + "a" * 100_000,
    "unterminated_pem": "-----BEGIN PRIVATE KEY-----" + "a" * 100_000,
    "at_signs": "@" * 50_000,
    "dotted_local_part": "a." * 50_000 + "@x",
}


@pytest.mark.parametrize("payload", list(PATHOLOGICAL.values()), ids=list(PATHOLOGICAL.keys()))
def test_pathological_inputs_finish_quickly(payload):
    start = time.perf_counter()
    redact_text(payload)
    assert time.perf_counter() - start < 2.0


def test_pathological_test_ids_stay_short():
    assert all(len(name) < 50 for name in PATHOLOGICAL)


def test_large_mapping_is_processed_quickly():
    data = {f"k{i}": f"user{i}@example.com" for i in range(20_000)}
    start = time.perf_counter()
    out = redact_mapping(data)
    assert time.perf_counter() - start < 5.0
    assert set(out.values()) == {"[REDACTED_EMAIL]"}


def test_concurrent_use_is_safe():
    errors: list[BaseException] = []

    def worker():
        try:
            for _ in range(200):
                assert redact_text("a@b.com password=x") == "[REDACTED_EMAIL] password=[REDACTED]"
                assert redact_mapping({"password": "x", "n": 1}) == {"password": REDACTED, "n": 1}
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors