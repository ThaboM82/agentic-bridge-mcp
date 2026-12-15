"""Extra tests for the guards, key redaction, extra keys and log-filter installation."""
from __future__ import annotations

import copy
import io
import logging
import random
import re
from collections import OrderedDict, defaultdict

import pytest

from app.observability.redaction import (
    REDACTED,
    RedactingFilter,
    Redactor,
    install_log_redaction,
    redact_mapping,
    redact_value,
    remove_log_redaction,
)


# --------------------------------------------------------------------------
# Helpers and fixtures
# --------------------------------------------------------------------------
@pytest.fixture
def clean_root():
    """Snapshot the root logger and restore it afterwards, so tests never leak filters."""
    root = logging.getLogger()
    handlers = list(root.handlers)
    filters = {h: list(h.filters) for h in handlers}
    level = root.level
    yield root
    for handler in list(root.handlers):
        if handler not in handlers:
            root.removeHandler(handler)
    for handler in handlers:
        if handler not in root.handlers:
            root.addHandler(handler)
        for existing in list(handler.filters):
            handler.removeFilter(existing)
        for original in filters[handler]:
            handler.addFilter(original)
    root.setLevel(level)


@pytest.fixture
def root_handler(clean_root):
    """A fresh StringIO handler on the root logger at INFO level."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    clean_root.addHandler(handler)
    clean_root.setLevel(logging.INFO)
    yield handler, stream


@pytest.fixture
def isolated_logger():
    """A non-propagating logger with one handler, independent of pytest's capture handlers."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger = logging.getLogger(f"redaction.isolated.{id(stream)}")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(handler)
    yield logger, handler, stream
    logger.removeHandler(handler)


def redacting_filters(handler: logging.Handler) -> list[RedactingFilter]:
    return [f for f in handler.filters if isinstance(f, RedactingFilter)]


# --------------------------------------------------------------------------
# extra_sensitive_keys apply to free text as well as mappings
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, secret",
    [
        ("user_ssn=abcdef", "abcdef"),
        ("user-ssn: abcdef", "abcdef"),
        ('{"ssn": "abcdef"}', "abcdef"),
        ("{'ssn': 'abcdef'}", "abcdef"),
        ("SSN = abcdef", "abcdef"),
        ("ssn:abcdef", "abcdef"),
        ("internal-id: Z99", "Z99"),
        ("internal_id=Z99", "Z99"),
        ("internalid=Z99", "Z99"),
        ('"internal_id": "Z99"', "Z99"),
    ],
)
def test_extra_keys_mask_values_in_free_text(raw, secret):
    r = Redactor(extra_sensitive_keys=["ssn", "internal id"])
    out = r.redact_text(raw)
    assert secret not in out and REDACTED in out


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("ssn=abc", "ssn=[REDACTED]"),
        ('{"ssn": "abc"}', '{"ssn": "[REDACTED]"}'),
        ("{'ssn': 'abc'}", "{'ssn': '[REDACTED]'}"),
        ("a ssn=abc, b=2", "a ssn=[REDACTED], b=2"),
        ("ssn=abc&other=1", "ssn=[REDACTED]&other=1"),
        ("ssn: abc def", "ssn: [REDACTED] def"),
    ],
)
def test_extra_key_replacement_keeps_the_surrounding_text(raw, expected):
    assert Redactor(extra_sensitive_keys=["ssn"]).redact_text(raw) == expected


def test_extra_keys_do_not_leak_into_other_redactors():
    Redactor(extra_sensitive_keys=["ssn"])
    assert Redactor().redact_text("user_ssn=abcdef") == "user_ssn=abcdef"


def test_extra_keys_do_not_leak_into_the_module_defaults():
    from app.observability.redaction import redact_text

    Redactor(extra_sensitive_keys=["ssn"])
    assert redact_text("user_ssn=abcdef") == "user_ssn=abcdef"


def test_blank_and_duplicate_extra_keys_are_ignored():
    r = Redactor(extra_sensitive_keys=["", "  ", "!!", "ssn", "SSN", "s-s-n"])
    assert r.redact_text("model=gpt") == "model=gpt"
    assert r.redact_text("ssn=abc") == "ssn=[REDACTED]"


def test_extra_keys_still_respect_token_count_exemptions():
    r = Redactor(extra_sensitive_keys=["ssn"])
    assert r.redact_text("max_tokens=512") == "max_tokens=512"


def test_extra_keys_work_alongside_the_default_keys():
    r = Redactor(extra_sensitive_keys=["ssn"])
    out = r.redact_text("password=hunter2 ssn=abc model=gpt")
    assert out == "password=[REDACTED] ssn=[REDACTED] model=gpt"


def test_multiple_extra_keys_are_all_applied():
    r = Redactor(extra_sensitive_keys=["ssn", "tax number", "badge"])
    out = r.redact_text("ssn=1 tax_number=2 badge=3 ok=4")
    assert out == "ssn=[REDACTED] tax_number=[REDACTED] badge=[REDACTED] ok=4"


def test_extra_keys_accept_any_iterable():
    r = Redactor(extra_sensitive_keys=(k for k in ("ssn",)))
    assert r.redact_text("ssn=1") == "ssn=[REDACTED]"
    r = Redactor(extra_sensitive_keys=("ssn",))
    assert r.redact_text("ssn=1") == "ssn=[REDACTED]"


def test_extra_keys_with_regex_metacharacters_are_treated_literally():
    r = Redactor(extra_sensitive_keys=["a.b", "x+y", "(z)"])
    assert r.redact_text("a_b=1 xy=2 z=3") == "a_b=[REDACTED] xy=[REDACTED] z=[REDACTED]"
    assert r.redact_text("plain=1") == "plain=1"


def test_extra_key_redaction_is_idempotent():
    r = Redactor(extra_sensitive_keys=["ssn"])
    once = r.redact_text("user_ssn=abcdef ssn: 'x' {\"ssn\": \"y\"}")
    assert r.redact_text(once) == once


def test_is_sensitive_key_reflects_defaults_and_extras():
    plain, extra = Redactor(), Redactor(extra_sensitive_keys=["ssn"])
    assert plain.is_sensitive_key("password") and extra.is_sensitive_key("password")
    assert not plain.is_sensitive_key("user_ssn") and extra.is_sensitive_key("user_ssn")
    assert not extra.is_sensitive_key("max_tokens")
    assert not extra.is_sensitive_key("")


def test_extra_keys_apply_to_mappings_and_nested_values():
    r = Redactor(extra_sensitive_keys=["ssn"])
    out = r.redact_mapping({"user_ssn": "1", "nested": {"SSN": "2", "model": "m"}, "rows": [{"ssn_hash": "3"}]})
    assert out == {"user_ssn": REDACTED, "nested": {"SSN": REDACTED, "model": "m"}, "rows": [{"ssn_hash": REDACTED}]}


# --------------------------------------------------------------------------
# Mapping keys
# --------------------------------------------------------------------------
def test_string_keys_are_redacted():
    assert redact_mapping({"thabo@example.com": 1}) == {"[REDACTED_EMAIL]": 1}


def test_colliding_redacted_keys_are_kept_apart():
    out = redact_mapping({"a@b.com": 1, "c@d.com": 2, "e@f.com": 3})
    assert out == {"[REDACTED_EMAIL]": 1, "[REDACTED_EMAIL]#2": 2, "[REDACTED_EMAIL]#3": 3}


def test_collision_suffixes_skip_names_that_already_exist():
    out = redact_mapping({"[REDACTED_EMAIL]": 0, "a@b.com": 1, "[REDACTED_EMAIL]#2": 9, "c@d.com": 2})
    assert out["[REDACTED_EMAIL]"] == 0
    assert out["[REDACTED_EMAIL]#2"] == 9
    assert sorted(out.values()) == [0, 1, 2, 9]
    assert len(out) == 4


def test_colliding_keys_keep_insertion_order():
    out = redact_mapping({"a@b.com": "first", "x": "mid", "c@d.com": "last"})
    assert list(out.values()) == ["first", "mid", "last"]


def test_non_string_keys_are_untouched():
    key = ("a@b.com", 1)
    assert redact_mapping({7: "x", key: "y"}) == {7: "x", key: "y"}


def test_bytes_and_none_keys_are_untouched():
    assert redact_mapping({b"a@b.com": 1, None: 2}) == {b"a@b.com": 1, None: 2}


def test_plain_keys_and_nested_keys_are_preserved():
    data = {"model": "m", "nested": {"score": 1, "who@x.com": 2}}
    assert redact_mapping(data) == {"model": "m", "nested": {"score": 1, "[REDACTED_EMAIL]": 2}}


def test_keys_inside_lists_of_mappings_are_redacted():
    data = {"rows": [{"a@b.com": 1}, {"c@d.com": 2}], "pair": ({"e@f.com": 3},)}
    assert redact_value(data) == {
        "rows": [{"[REDACTED_EMAIL]": 1}, {"[REDACTED_EMAIL]": 2}],
        "pair": ({"[REDACTED_EMAIL]": 3},),
    }


def test_a_key_that_looks_like_an_assignment_is_masked():
    out = redact_mapping({"password=hunter2": "x"})
    assert list(out) == ["password=[REDACTED]"]


def test_empty_and_whitespace_keys_survive():
    assert redact_mapping({"": 1, " ": 2}) == {"": 1, " ": 2}


def test_sensitive_value_under_a_pii_key_is_masked_and_the_key_is_redacted():
    out = redact_mapping({"thabo@example.com": {"password": "p", "note": "ok"}})
    assert out == {"[REDACTED_EMAIL]": {"password": REDACTED, "note": "ok"}}


def test_sensitive_keys_win_even_when_the_key_also_contains_pii():
    out = redact_mapping({"password for a@b.com": "x"})
    assert "a@b.com" not in str(out)
    assert out == {"password for [REDACTED_EMAIL]": REDACTED}


def test_key_redaction_does_not_mutate_the_input():
    data = {"a@b.com": {"c@d.com": [1, {"e@f.com": 2}]}}
    snapshot = copy.deepcopy(data)
    redact_mapping(data)
    assert data == snapshot


def test_ordered_and_default_dicts_come_back_as_plain_dicts_in_order():
    ordered = OrderedDict([("b", 1), ("a@b.com", 2), ("a", 3)])
    out = redact_mapping(ordered)
    assert type(out) is dict
    assert list(out) == ["b", "[REDACTED_EMAIL]", "a"]
    default = defaultdict(list, {"k": [1]})
    assert type(redact_mapping(default)) is dict


def test_many_keys_are_redacted_quickly_and_uniquely():
    data = {f"user{i}@example.com": i for i in range(2_000)}
    out = redact_mapping(data)
    assert len(out) == 2_000
    assert sorted(out.values()) == list(range(2_000))
    assert all(k.startswith("[REDACTED_EMAIL]") for k in out)


# --------------------------------------------------------------------------
# Rule ordering and guards
# --------------------------------------------------------------------------
def test_rules_keep_the_plain_pair_shape():
    r = Redactor(priority_patterns=[(re.compile("x"), "y")], extra_patterns=[(re.compile("p"), "q")])
    assert all(len(rule) == 2 for rule in r._rules)
    assert len(r._rules) == len(r._guards)


def test_priority_patterns_have_no_guard_and_builtin_rules_do():
    r = Redactor(priority_patterns=[(re.compile("x"), "y")], extra_patterns=[(re.compile("p"), "q")])
    assert r._guards[0] is None and r._guards[-1] is None
    assert all(g is not None for g in r._guards[1:-1])


def test_priority_patterns_run_first_and_extra_patterns_last():
    r = Redactor(
        priority_patterns=[(re.compile("AAA"), "Bearer abc123")],
        extra_patterns=[(re.compile(r"\[REDACTED\]"), "<gone>")],
    )
    assert r.redact_text("x AAA y") == "x Bearer <gone> y"


def test_callable_replacements_work_in_priority_and_extra_patterns():
    r = Redactor(
        priority_patterns=[(re.compile(r"ID-(\d+)"), lambda m: f"ID-{'*' * len(m.group(1))}")],
        extra_patterns=[(re.compile(r"CASE-(\d+)"), lambda m: "CASE-?")],
    )
    assert r.redact_text("ID-1234 CASE-99") == "ID-**** CASE-?"


def test_guards_see_text_changed_by_earlier_rules():
    """A priority rule can introduce trigger words; later guards must notice."""
    r = Redactor(priority_patterns=[(re.compile("PLACEHOLDER"), "contact thabo@example.com")])
    assert r.redact_text("PLACEHOLDER") == "contact [REDACTED_EMAIL]"


@pytest.mark.parametrize(
    "introduced, expected",
    [
        ("Bearer abc123", "Bearer [REDACTED]"),
        ("password=hunter2", "password=[REDACTED]"),
        ("thabo@example.com", "[REDACTED_EMAIL]"),
        ("postgresql://u:pw@h/db", "postgresql://u:[REDACTED]@h/db"),
        ("AKIAIOSFODNN7EXAMPLE", "[REDACTED_KEY]"),
    ],
)
def test_each_guard_reacts_to_text_introduced_by_a_priority_rule(introduced, expected):
    r = Redactor(priority_patterns=[(re.compile("SWAP"), introduced)])
    assert r.redact_text("SWAP") == expected


@pytest.mark.parametrize("text", ["BEARER abc123", "bEaRer abc123", "BASIC dXNlcjpwYXNzd29yZA==", "PASSWORD=x", "Api_Key: k"])
def test_guards_are_case_insensitive_where_the_rules_are(text):
    out = Redactor().redact_text(text)
    assert "abc123" not in out and "dXNlcjpwYXNzd29yZA" not in out and "=x" not in out and ": k" not in out


def test_guards_never_change_output():
    guarded = Redactor(redact_ips=True, extra_sensitive_keys=["ssn"])
    reference = Redactor(redact_ips=True, extra_sensitive_keys=["ssn"])
    reference._guards = [None] * len(reference._rules)
    atoms = [
        "Bearer abc.def-123", "Basic dXNlcjpwYXNzd29yZA==", "sk-proj-abcdefghijklmnop1234",
        "AKIAIOSFODNN7EXAMPLE", "postgresql://u:hunter2@db:5432/x", "password=hunter2", "api_key: abc",
        "user_ssn=zzz", "thabo@example.com", "+27 82 123 4567", "4111 1111 1111 1111", "8001015009087",
        "10.0.0.5", "max_tokens=512", "plain words", "-----BEGIN PRIVATE KEY-----\nMII\n-----END PRIVATE KEY-----",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.c2lnbmF0dXJl", "BEARER x", "\n", "::", "@", "://",
    ]
    rng = random.Random(11)
    for _ in range(1_500):
        text = " ".join(rng.choice(atoms) for _ in range(rng.randint(1, 10)))
        assert guarded.redact_text(text) == reference.redact_text(text), text


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_guards_never_change_output_without_extras(seed):
    guarded, reference = Redactor(), Redactor()
    reference._guards = [None] * len(reference._rules)
    atoms = ["token=abc", "cookie: a=b", "session_id=1", "x@y.co", "2026-12-14", "1 2 3", "ok", "://", "@", "=", ":"]
    rng = random.Random(seed)
    for _ in range(800):
        text = "".join(rng.choice(atoms) + rng.choice([" ", "", "\n"]) for _ in range(rng.randint(1, 12)))
        assert guarded.redact_text(text) == reference.redact_text(text), text


@pytest.mark.parametrize("text", ["", " ", "no secrets here", "line one\nline two", "12ms", "ünïcode ✓", "a=b", "http://example.com/x"])
def test_clean_text_is_returned_unchanged(text):
    assert Redactor().redact_text(text) == text


def test_redact_text_returns_the_same_object_when_nothing_matches():
    text = "nothing to see here"
    assert Redactor().redact_text(text) is text


def test_redact_text_returns_the_same_object_with_unmatched_custom_patterns():
    r = Redactor(priority_patterns=[(re.compile("zzz"), "y")], extra_patterns=[(re.compile("qqq"), "w")])
    text = "nothing to see here"
    assert r.redact_text(text) is text


def test_redact_text_passes_through_empty_values():
    r = Redactor()
    assert r.redact_text("") == ""
    assert r.redact_text(None) is None  # type: ignore[arg-type]


def test_redact_ips_flag_controls_the_ip_rule_and_its_guard():
    assert Redactor().redact_text("host 10.0.0.5") == "host 10.0.0.5"
    assert Redactor(redact_ips=True).redact_text("host 10.0.0.5") == "host [REDACTED_IP]"
    assert Redactor(redact_ips=True).redact_text("no dots here") == "no dots here"


def test_independent_redactors_do_not_share_guard_or_rule_lists():
    a, b = Redactor(), Redactor()
    assert a._rules is not b._rules and a._guards is not b._guards


# --------------------------------------------------------------------------
# RedactingFilter on its own
# --------------------------------------------------------------------------
def test_filter_redacts_message_and_clears_args():
    record = logging.makeLogRecord({"msg": "user %s", "args": ("thabo@example.com",)})
    assert RedactingFilter().filter(record) is True
    assert record.msg == "user [REDACTED_EMAIL]" and record.args is None


def test_filter_survives_a_broken_format_string():
    record = logging.makeLogRecord({"msg": "needs %s and %s", "args": ("only-one",)})
    assert RedactingFilter().filter(record) is True
    assert record.msg == "needs %s and %s" and record.args is None


def test_filter_handles_non_string_messages():
    record = logging.makeLogRecord({"msg": {"password": "p", "mail": "a@b.com"}})
    assert RedactingFilter().filter(record) is True
    assert "a@b.com" not in str(record.msg)


def test_filter_uses_the_redactor_it_was_given():
    flt = RedactingFilter(Redactor(extra_sensitive_keys=["ssn"], redact_ips=True))
    record = logging.makeLogRecord({"msg": "ssn=abc from 10.0.0.5"})
    flt.filter(record)
    assert record.msg == "ssn=[REDACTED] from [REDACTED_IP]"


def test_filter_is_idempotent_across_several_handlers():
    flt = RedactingFilter()
    record = logging.makeLogRecord({"msg": "mail %s", "args": ("a@b.com",), "api_key": "k"})
    flt.filter(record)
    first = (record.msg, record.api_key)
    flt.filter(record)
    assert (record.msg, record.api_key) == first == ("mail [REDACTED_EMAIL]", REDACTED)


def test_filter_redacts_structured_extras_including_keys():
    record = logging.makeLogRecord({"msg": "x", "payload": {"a@b.com": 1, "password": "p"}})
    RedactingFilter().filter(record)
    assert record.payload == {"[REDACTED_EMAIL]": 1, "password": REDACTED}


# --------------------------------------------------------------------------
# Log filter installation
# --------------------------------------------------------------------------
def test_install_is_idempotent(root_handler):
    handler, _ = root_handler
    install_log_redaction()
    install_log_redaction()
    assert len(redacting_filters(handler)) == 1


def test_install_returns_a_working_filter_even_without_handlers(clean_root):
    for handler in list(clean_root.handlers):
        clean_root.removeHandler(handler)
    flt = install_log_redaction()
    assert isinstance(flt, RedactingFilter)
    assert remove_log_redaction(flt) == 0


def test_installed_filter_redacts_child_logger_output(root_handler):
    _, stream = root_handler
    install_log_redaction()
    logging.getLogger("child").info("mail thabo@example.com")
    assert "thabo@example.com" not in stream.getvalue()
    assert "[REDACTED_EMAIL]" in stream.getvalue()


def test_installed_filter_redacts_formatted_arguments_and_extras(root_handler):
    handler, stream = root_handler
    handler.setFormatter(logging.Formatter("%(message)s"))
    install_log_redaction()
    logging.getLogger("child.deep").info("user=%s", "a@b.com", extra={"password": "hunter2"})
    assert stream.getvalue().strip() == "user=[REDACTED_EMAIL]"


def test_installed_filter_redacts_tracebacks(root_handler):
    _, stream = root_handler
    install_log_redaction()
    try:
        raise ValueError("bad login for thabo@example.com")
    except ValueError:
        logging.getLogger("child").exception("failed")
    out = stream.getvalue()
    assert "Traceback" in out and "thabo@example.com" not in out


def test_install_skips_handlers_that_already_have_a_redacting_filter(root_handler):
    handler, _ = root_handler
    first = install_log_redaction(Redactor(redact_ips=True))
    second = install_log_redaction(Redactor())
    assert redacting_filters(handler) == [first]
    assert second not in handler.filters


def test_install_covers_every_root_handler(clean_root):
    handlers = [logging.StreamHandler(io.StringIO()) for _ in range(3)]
    for h in handlers:
        clean_root.addHandler(h)
    install_log_redaction()
    assert all(len(redacting_filters(h)) == 1 for h in handlers)


def test_remove_log_redaction_by_filter_and_by_type(root_handler):
    handler, _ = root_handler
    flt = install_log_redaction()
    assert flt in handler.filters
    assert remove_log_redaction(flt) >= 1  # other root handlers (e.g. pytest's) may carry it too
    assert flt not in handler.filters
    install_log_redaction()
    assert remove_log_redaction() >= 1
    assert not redacting_filters(handler)
    assert remove_log_redaction() == 0


def test_remove_log_redaction_leaves_other_filters_alone(root_handler):
    handler, _ = root_handler
    other = logging.Filter("keep")
    handler.addFilter(other)
    install_log_redaction()
    remove_log_redaction()
    assert other in handler.filters


def test_remove_log_redaction_with_a_specific_filter_keeps_other_redacting_filters(isolated_logger):
    logger, handler, _ = isolated_logger
    mine, theirs = RedactingFilter(), RedactingFilter()
    handler.addFilter(mine)
    handler.addFilter(theirs)
    assert remove_log_redaction(mine, loggers=[logger]) == 1
    assert redacting_filters(handler) == [theirs]


def test_install_accepts_named_loggers_and_logger_objects():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    named = logging.getLogger("redaction.named")
    named.addHandler(handler)
    try:
        install_log_redaction(loggers=["redaction.named"])
        assert any(isinstance(f, RedactingFilter) for f in handler.filters)
        assert remove_log_redaction(loggers=[named]) == 1
    finally:
        named.removeHandler(handler)


def test_install_on_a_named_logger_does_not_touch_the_root(isolated_logger, root_handler):
    logger, handler, _ = isolated_logger
    root_h, _ = root_handler
    install_log_redaction(loggers=[logger])
    assert len(redacting_filters(handler)) == 1
    assert not redacting_filters(root_h)


def test_install_accepts_several_loggers_at_once():
    pairs = []
    for name in ("redaction.multi.a", "redaction.multi.b"):
        handler = logging.StreamHandler(io.StringIO())
        logger = logging.getLogger(name)
        logger.addHandler(handler)
        pairs.append((logger, handler))
    try:
        install_log_redaction(loggers=[p[0] for p in pairs])
        assert all(len(redacting_filters(h)) == 1 for _, h in pairs)
        assert remove_log_redaction(loggers=[p[0] for p in pairs]) == 2
    finally:
        for logger, handler in pairs:
            logger.removeHandler(handler)


def test_isolated_logger_output_is_redacted_end_to_end(isolated_logger):
    logger, _, stream = isolated_logger
    install_log_redaction(Redactor(extra_sensitive_keys=["ssn"]), loggers=[logger])
    logger.info("login a@b.com ssn=123 %s", "Bearer abc.def")
    out = stream.getvalue()
    assert out.strip() == "login [REDACTED_EMAIL] ssn=[REDACTED] Bearer [REDACTED]"


def test_custom_redactor_with_extra_keys_reaches_log_extras(root_handler):
    handler, _ = root_handler
    install_log_redaction(Redactor(extra_sensitive_keys=["ssn"]))
    record = logging.makeLogRecord({"msg": "x", "user_ssn": "abc"})
    for f in handler.filters:
        f.filter(record)
    assert record.user_ssn == REDACTED


def test_the_clean_root_fixture_restores_filters():
    root = logging.getLogger()
    before = {h: list(h.filters) for h in root.handlers}
    assert all(not redacting_filters(h) or redacting_filters(h) == [f for f in before[h] if isinstance(f, RedactingFilter)]
               for h in root.handlers)