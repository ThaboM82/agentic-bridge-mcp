"""Performance benchmarks for app.observability.pii_patterns (and optionally the built-in rules).

Run from the backend directory:

    python -m benchmarks.bench_pii_patterns                  # full run
    python -m benchmarks.bench_pii_patterns --quick          # smaller sizes, ~seconds
    python -m benchmarks.bench_pii_patterns --builtin        # also benchmark redaction.py rules
    python -m benchmarks.bench_pii_patterns --json out.json  # machine-readable results
    python -m benchmarks.bench_pii_patterns --min-mbps 2     # fail below 2 MB/s on realistic text

What it measures
----------------
1. Throughput: MB/s and microseconds per line for every pattern on a realistic,
   seeded log corpus (mostly clean lines, a few lines with PII).
2. Scaling: time on adversarial payloads at size N and 10*N. A linear regex grows
   about 10x; a quadratic one grows about 100x. Pairs that take longer than
   --slow-seconds at 10*N *and* grow more than --max-ratio are reported as failures.
3. End to end: Redactor.redact_text throughput with and without the app patterns.

Exit code is 1 when a scaling or throughput check fails, so this can run in CI.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

from app.observability.pii_patterns import SPECS
from app.observability.redaction import Redactor

Rule = tuple[re.Pattern[str], object]

# --------------------------------------------------------------------------
# Corpus and adversarial payloads
# --------------------------------------------------------------------------
_CLEAN_TEMPLATES = (
    '{{"level": "INFO", "case": "case-{i}", "score": 0.{i}, "max_tokens": 512, "latency_ms": {i}}}',
    "INFO eval.runner case={i} model=gpt-4o-mini prompt_tokens=120 completion_tokens=48 ok",
    "DEBUG http POST https://api.example.com/v1/chat/completions status=200 elapsed={i}ms",
    "WARNING scorer relevance below threshold for case {i}: 0.41 < 0.60",
    "INFO loaded 14 cases from tests/evals/cases.json in 3.2ms (run 2026-12-14 10:56:01)",
)
_DIRTY_TEMPLATES = (
    "INFO user thabo{i}@example.com requested report, VAT no: 4123456789, DOB: 1990-05-17",
    "ERROR traceback C:\\Users\\Thabo{i}\\Documents\\agentic-bridge-mcp\\backend\\app\\x.py line {i}",
    "INFO payment account number: 1234 5678 90 branch code: 250655 iban GB82 WEST 1234 5698 7654 32",
    "INFO full_name: Thabo Mokoena customer_id: CUST-{i} passport: A1234567 call 27821234567",
)


def build_corpus(lines: int, dirty_ratio: float = 0.05, seed: int = 1234) -> str:
    rng = random.Random(seed)
    out: list[str] = []
    for i in range(lines):
        pool = _DIRTY_TEMPLATES if rng.random() < dirty_ratio else _CLEAN_TEMPLATES
        out.append(rng.choice(pool).format(i=i))
    return "\n".join(out)


def _rep(unit: str) -> Callable[[int], str]:
    return lambda n: unit * max(1, n // len(unit))


PAYLOADS: dict[str, Callable[[int], str]] = {
    "letters": _rep("a"),
    "digits": _rep("1"),
    "digit_space": _rep("1 "),
    "digit_dash": _rep("1-"),
    "digit_groups": _rep("12-34-5678 "),
    "letters_dots": _rep("a."),
    "at_signs": _rep("@"),
    "colons": _rep("00:"),
    "slashes": _rep("2015/123456/"),
    "backslashes": _rep("\\"),
    "quotes": _rep('"'),
    "brackets": _rep("[REDACTED"),
    "caps_digits": _rep("AB12 "),
    "27_prefix": _rep("27"),
    "kw_vat": _rep("vat "),
    "kw_account": _rep("account "),
    "kw_acc_no": _rep("acc no "),
    "kw_tax": _rep("tax ref "),
    "kw_branch": _rep("branch code "),
    "kw_passport": _rep("passport "),
    "kw_dob": _rep("dob: "),
    "kw_member": _rep("member no "),
    "kw_id": _rep("id number: "),
    "kw_name": _rep("full_name="),
    "kw_address": _rep("address="),
    "kw_person_id": _rep("customer_id="),
    "kw_lat": _rep("lat="),
    "kw_unterminated_quote": _rep('full_name="'),
    "users_long_name": lambda n: "C:\\Users\\" + "a" * n,
    "home_long_name": lambda n: "/home/" + "a" * n,
    "label_then_digits": lambda n: "ID number: " + "1" * n,
    "account_then_digits": lambda n: "account number: " + "1 " * (n // 2),
    "iban_like": _rep("GB82 WEST "),
    "mixed_corpus": lambda n: build_corpus(max(1, n // 80), dirty_ratio=0.3),
}


# --------------------------------------------------------------------------
# Measurement helpers
# --------------------------------------------------------------------------
def best_of(fn: Callable[[], object], repeat: int) -> float:
    """Smallest wall time of ``repeat`` runs: least affected by scheduler noise."""
    best = float("inf")
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


@dataclass
class Throughput:
    name: str
    mb_per_s: float
    us_per_line: float
    matches: int


@dataclass
class ScalingResult:
    pattern: str
    payload: str
    small_chars: int
    large_chars: int
    small_s: float
    large_s: float
    ratio: float
    failed: bool


_BUILTIN_NAMES = (
    "pem", "jwt", "url_credentials", "bearer", "basic", "provider_keys",
    "key_value", "email", "sa_id", "card", "phone",
)


def collect_rules(include_builtin: bool) -> list[tuple[str, re.Pattern[str], object]]:
    rules: list[tuple[str, re.Pattern[str], object]] = [(s.name, s.pattern, s.replacement) for s in SPECS]
    if include_builtin:
        for idx, (pattern, repl) in enumerate(Redactor()._rules):  # noqa: SLF001
            label = _BUILTIN_NAMES[idx] if idx < len(_BUILTIN_NAMES) else f"rule{idx}"
            rules.append((f"builtin:{label}", pattern, repl))
    return rules


def measure_throughput(
    rules: list[tuple[str, re.Pattern[str], object]], corpus: str, repeat: int
) -> list[Throughput]:
    n_lines = corpus.count("\n") + 1
    size_mb = len(corpus.encode()) / 1_000_000
    results: list[Throughput] = []
    for name, pattern, repl in rules:
        elapsed = best_of(lambda p=pattern, r=repl: p.sub(r, corpus), repeat)
        matches = len(pattern.findall(corpus))
        results.append(Throughput(name, size_mb / elapsed, elapsed / n_lines * 1e6, matches))
    return results


def measure_scaling(
    rules: list[tuple[str, re.Pattern[str], object]],
    small: int,
    factor: int,
    repeat: int,
    slow_seconds: float,
    max_ratio: float,
) -> list[ScalingResult]:
    large = small * factor
    results: list[ScalingResult] = []
    for name, pattern, repl in rules:
        for payload_name, build in PAYLOADS.items():
            small_text, large_text = build(small), build(large)
            t_small = best_of(lambda: pattern.sub(repl, small_text), repeat)
            t_large = best_of(lambda: pattern.sub(repl, large_text), repeat)
            ratio = t_large / max(t_small, 1e-5)
            failed = t_large > slow_seconds and ratio > max_ratio
            results.append(
                ScalingResult(name, payload_name, len(small_text), len(large_text), t_small, t_large, ratio, failed)
            )
    return results


def measure_end_to_end(corpus: str, repeat: int) -> dict[str, float]:
    from app.observability.pii_patterns import app_patterns

    size_mb = len(corpus.encode()) / 1_000_000
    variants = {
        "builtin only": Redactor(),
        "builtin + app defaults": Redactor(priority_patterns=app_patterns()),
        "builtin + all app patterns": Redactor(priority_patterns=app_patterns(include_opt_in=True)),
    }
    return {label: size_mb / best_of(lambda r=r: r.redact_text(corpus), repeat) for label, r in variants.items()}


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def _print_throughput(rows: list[Throughput]) -> None:
    print(f"\n{'pattern':<44}{'MB/s':>10}{'us/line':>10}{'matches':>10}")
    print("-" * 74)
    for row in sorted(rows, key=lambda r: r.mb_per_s):
        print(f"{row.name:<44}{row.mb_per_s:>10.1f}{row.us_per_line:>10.2f}{row.matches:>10}")


def _print_scaling(rows: list[ScalingResult], top: int) -> None:
    worst = sorted(rows, key=lambda r: r.large_s, reverse=True)[:top]
    print(f"\nSlowest {top} pattern/payload pairs at the large size")
    print(f"{'pattern':<44}{'payload':<24}{'large s':>9}{'ratio':>8}  status")
    print("-" * 94)
    for r in worst:
        print(f"{r.pattern:<44}{r.payload:<24}{r.large_s:>9.4f}{r.ratio:>8.1f}  {'FAIL' if r.failed else 'ok'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="smaller sizes and fewer repeats")
    parser.add_argument("--builtin", action="store_true", help="also benchmark the built-in redaction rules")
    parser.add_argument("--json", metavar="PATH", help="write results to this JSON file")
    parser.add_argument("--min-mbps", type=float, default=0.0, help="fail if any pattern is slower on the corpus")
    parser.add_argument("--max-ratio", type=float, default=40.0, help="allowed growth for a 10x larger input")
    parser.add_argument("--slow-seconds", type=float, default=0.05, help="ignore scaling when large run is faster")
    parser.add_argument("--top", type=int, default=12, help="rows to print in the scaling table")
    args = parser.parse_args(argv)

    lines = 2_000 if args.quick else 20_000
    small = 10_000 if args.quick else 20_000
    repeat = 2 if args.quick else 5
    factor = 10

    rules = collect_rules(args.builtin)
    corpus = build_corpus(lines)
    print(f"corpus: {lines} lines, {len(corpus) / 1_000_000:.2f} MB | rules: {len(rules)} | python {sys.version.split()[0]}")

    throughput = measure_throughput(rules, corpus, repeat)
    _print_throughput(throughput)

    scaling = measure_scaling(rules, small, factor, repeat, args.slow_seconds, args.max_ratio)
    _print_scaling(scaling, args.top)

    e2e = measure_end_to_end(corpus, repeat)
    print("\nEnd to end Redactor.redact_text (MB/s)")
    for label, value in e2e.items():
        print(f"  {label:<30}{value:>8.2f}")

    failures = [r for r in scaling if r.failed]
    slow = [t for t in throughput if t.mb_per_s < args.min_mbps]
    median_ratio = statistics.median(r.ratio for r in scaling)
    print(f"\nscaling pairs: {len(scaling)} | median 10x ratio: {median_ratio:.1f} | failures: {len(failures)}")
    if slow:
        print("below --min-mbps:", ", ".join(t.name for t in slow))

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "python": sys.version,
                    "throughput": [asdict(t) for t in throughput],
                    "scaling": [asdict(s) for s in scaling],
                    "end_to_end_mb_per_s": e2e,
                },
                fh,
                indent=2,
            )
        print(f"wrote {args.json}")

    return 1 if failures or slow else 0


if __name__ == "__main__":
    raise SystemExit(main())