"""Scaling and throughput regression tests for the PII regexes.

Run with:    python -m pytest tests/observability/test_pii_patterns_perf.py -m perf
Skip with:   python -m pytest -m "not perf"

The checks compare run time at N and 10*N characters, not absolute speed, so
they stay stable across machines: linear regexes grow about 10x, quadratic ones
about 100x. A pair only fails when it looks superlinear on every one of several
attempts, because one slow measurement on a busy machine is not a regression.

Tuning for slow or shared CI runners
------------------------------------
    PII_PERF_TOLERANCE=2     multiplies the ratio limit and every time budget by 2
"""
from __future__ import annotations

import gc
import os
import re
import sys
import tracemalloc

import pytest

from app.observability.pii_patterns import DEFAULT_ENABLED, SPECS, app_patterns
from app.observability.redaction import Redactor
from benchmarks.bench_pii_patterns import (
    PAYLOADS,
    best_of,
    build_corpus,
    collect_rules,
)

pytestmark = pytest.mark.perf

TOLERANCE = max(1.0, float(os.environ.get("PII_PERF_TOLERANCE", "1")))

SMALL = 10_000
LARGE = 100_000
MAX_RATIO = 40.0 * TOLERANCE    # linear is about 10, quadratic about 100
SLOW_SECONDS = 0.05 * TOLERANCE  # below this the large run is fast enough whatever the ratio
REPEAT = 3
ATTEMPTS = 3

ALL_RULES = collect_rules(include_builtin=True)
APP_RULES = [rule for rule in ALL_RULES if not rule[0].startswith("builtin:")]
RULE_IDS = [r[0] for r in ALL_RULES]


def check_scaling(
    pattern,
    repl,
    small_text: str,
    large_text: str,
    *,
    max_ratio: float = MAX_RATIO,
    slow_seconds: float = SLOW_SECONDS,
    attempts: int = ATTEMPTS,
    repeat: int = REPEAT,
) -> str | None:
    """Return None when the regex scales acceptably, else a description of the failure.

    The large input is timed first. If it finishes within ``slow_seconds`` the
    regex is fast enough and the small input is never timed. Otherwise the ratio
    of large to small time is compared with ``max_ratio``. Any attempt that looks
    healthy ends the check, so only a consistent slowdown is reported.
    """
    last = ""
    for _ in range(attempts):
        gc.collect()
        t_large = best_of(lambda: pattern.sub(repl, large_text), repeat)
        if t_large <= slow_seconds:
            return None
        t_small = best_of(lambda: pattern.sub(repl, small_text), repeat)
        ratio = t_large / max(t_small, 1e-5)
        if ratio <= max_ratio:
            return None
        last = f"{t_small:.4f}s -> {t_large:.4f}s (x{ratio:.0f})"
    return f"superlinear on all {attempts} attempts: {last}"


# --------------------------------------------------------------------------
# Scaling: every regex against every adversarial payload
# --------------------------------------------------------------------------
@pytest.mark.parametrize("payload_name", sorted(PAYLOADS))
@pytest.mark.parametrize("name, pattern, repl", ALL_RULES, ids=RULE_IDS)
def test_regex_scales_linearly(name, pattern, repl, payload_name):
    build = PAYLOADS[payload_name]
    problem = check_scaling(pattern, repl, build(SMALL), build(LARGE))
    assert problem is None, f"{name} on {payload_name}: {problem}"


@pytest.mark.parametrize("payload_name", ["letters", "digit_space", "kw_account", "mixed_corpus"])
@pytest.mark.parametrize("name, pattern, repl", ALL_RULES, ids=RULE_IDS)
def test_regex_scales_linearly_at_a_larger_step(name, pattern, repl, payload_name):
    """A second step (100k to 400k) catches slowdowns that only show up at scale.

    The input grows 4x, so linear growth is about 4x and quadratic about 16x; the limit sits between.
    """
    build = PAYLOADS[payload_name]
    problem = check_scaling(pattern, repl, build(100_000), build(400_000), max_ratio=10.0 * TOLERANCE)
    assert problem is None, f"{name} on {payload_name}: {problem}"


@pytest.mark.parametrize("name, pattern, repl", ALL_RULES, ids=RULE_IDS)
def test_single_regex_handles_a_megabyte_quickly(name, pattern, repl):
    text = build_corpus(12_000)
    assert len(text) > 800_000
    assert best_of(lambda: pattern.sub(repl, text), 1) < 5.0 * TOLERANCE


@pytest.mark.parametrize("name, pattern, repl", [r for r in APP_RULES if r[0] in DEFAULT_ENABLED],
                         ids=[r[0] for r in APP_RULES if r[0] in DEFAULT_ENABLED])
def test_default_pattern_throughput_floor(name, pattern, repl):
    corpus = build_corpus(3_000)
    size_mb = len(corpus.encode()) / 1_000_000
    mbps = size_mb / best_of(lambda: pattern.sub(repl, corpus), 3)
    assert mbps > 0.5 / TOLERANCE, f"{name} runs at only {mbps:.2f} MB/s"


# --------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def full_redactor() -> Redactor:
    return Redactor(priority_patterns=app_patterns(include_opt_in=True))


@pytest.fixture(scope="module")
def default_redactor() -> Redactor:
    return Redactor(priority_patterns=app_patterns())


def test_end_to_end_redactor_handles_pathological_mix_quickly(full_redactor):
    text = "".join(PAYLOADS[name](20_000) + "\n" for name in PAYLOADS)
    assert best_of(lambda: full_redactor.redact_text(text), 1) < 10.0 * TOLERANCE


def test_end_to_end_redactor_scales_linearly(full_redactor):
    class _Wrap:
        @staticmethod
        def sub(_repl, text):
            return full_redactor.redact_text(text)

    build = PAYLOADS["mixed_corpus"]
    problem = check_scaling(_Wrap, None, build(20_000), build(200_000), max_ratio=MAX_RATIO, slow_seconds=0.1 * TOLERANCE)
    assert problem is None, problem


def test_end_to_end_throughput_floor(default_redactor):
    corpus = build_corpus(5_000)
    size_mb = len(corpus.encode()) / 1_000_000
    mbps = size_mb / best_of(lambda: default_redactor.redact_text(corpus), 2)
    assert mbps > 0.3 / TOLERANCE, f"only {mbps:.2f} MB/s"


def test_app_patterns_overhead_is_bounded(full_redactor):
    corpus = build_corpus(5_000)
    base = best_of(lambda: Redactor().redact_text(corpus), 2)
    with_app = best_of(lambda: full_redactor.redact_text(corpus), 2)
    assert with_app < base * 6 * TOLERANCE, f"app patterns cost {with_app / base:.1f}x the built-in rules"


def test_output_size_stays_proportional_to_input(full_redactor):
    """Placeholders may be longer than the text they replace, but never explosively."""
    for name in ("digit_space", "kw_name", "mixed_corpus", "iban_like"):
        text = PAYLOADS[name](50_000)
        out = full_redactor.redact_text(text)
        assert len(out) <= 4 * len(text) + 1_000, f"{name}: {len(text)} -> {len(out)} chars"


def test_redaction_is_deterministic(full_redactor):
    corpus = build_corpus(2_000)
    assert full_redactor.redact_text(corpus) == full_redactor.redact_text(corpus)


def test_pathological_inputs_are_idempotent_after_one_pass(full_redactor):
    for name in ("mixed_corpus", "kw_name", "kw_account", "iban_like", "digit_groups"):
        once = full_redactor.redact_text(PAYLOADS[name](20_000))
        assert full_redactor.redact_text(once) == once, name


def test_peak_memory_is_bounded(full_redactor):
    corpus = build_corpus(12_000)  # about 1 MB
    tracemalloc.start()
    try:
        full_redactor.redact_text(corpus)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 60 * 1024 * 1024, f"peak {peak / 1_048_576:.1f} MiB for a 1 MB input"


# --------------------------------------------------------------------------
# The checks themselves
# --------------------------------------------------------------------------
def test_spec_count_matches_benchmarked_rules():
    benchmarked = [name for name, *_ in ALL_RULES if not name.startswith("builtin:")]
    assert benchmarked == [s.name for s in SPECS]


def test_builtin_rules_are_benchmarked():
    builtin = [name for name, *_ in ALL_RULES if name.startswith("builtin:")]
    assert len(builtin) >= 11
    assert "builtin:email" in builtin and "builtin:key_value" in builtin


def test_every_payload_builds_at_both_sizes():
    for name, build in PAYLOADS.items():
        small, large = build(SMALL), build(LARGE)
        assert small and large, name
        assert len(large) > len(small), name


def test_scaling_check_catches_a_quadratic_regex():
    """Negative control: the old unanchored email pattern is quadratic on 'aaaa...'."""
    bad = re.compile(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+")
    problem = check_scaling(bad, "x", "a" * 3_000, "a" * 30_000, max_ratio=MAX_RATIO, slow_seconds=SLOW_SECONDS, repeat=1, attempts=2)
    assert problem is not None and "superlinear" in problem


def test_scaling_check_accepts_the_anchored_replacement():
    good = re.compile(r"(?<![\w.+\-])[\w.+\-]+@[\w\-]+\.[\w.\-]+")
    assert check_scaling(good, "x", "a" * 3_000, "a" * 30_000, repeat=1, attempts=2) is None


def test_check_scaling_retries_before_failing(monkeypatch):
    """One noisy measurement must not fail the check; consistent slowness must."""
    module = sys.modules[__name__]

    def scripted(values):
        queue = iter(values)
        return lambda fn, repeat: next(queue)

    # attempt 1: slow large (0.2s) and fast small (0.001s) -> ratio 200, suspicious
    # attempt 2: large is fast (0.01s) -> healthy
    monkeypatch.setattr(module, "best_of", scripted([0.2, 0.001, 0.01]))
    assert check_scaling(re.compile("x"), "", "a", "b", attempts=3) is None

    monkeypatch.setattr(module, "best_of", scripted([0.2, 0.001] * 3))
    problem = check_scaling(re.compile("x"), "", "a", "b", attempts=3)
    assert problem is not None and "all 3 attempts" in problem


def test_check_scaling_skips_the_small_run_when_the_large_run_is_fast(monkeypatch):
    module = sys.modules[__name__]
    calls: list[int] = []

    def fake(fn, repeat):
        calls.append(1)
        return 0.001

    monkeypatch.setattr(module, "best_of", fake)
    assert check_scaling(re.compile("x"), "", "a", "b") is None
    assert len(calls) == 1


def test_tolerance_is_never_below_one():
    assert TOLERANCE >= 1.0
    assert MAX_RATIO >= 40.0 and SLOW_SECONDS >= 0.05