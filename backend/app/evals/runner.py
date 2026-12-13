"""Evaluation runner: loads JSONL golden cases and checks a pass-rate threshold."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import logging
import sys
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

Case = dict[str, Any]
Scorer = Callable[[Case], bool | Awaitable[bool]]

EXIT_OK = 0
EXIT_BELOW_THRESHOLD = 1
EXIT_BAD_INPUT = 2

DEFAULT_THRESHOLD = 0.9


class DatasetError(ValueError):
    """Raised when a dataset file contains malformed content."""


# --------------------------------------------------------------------------- #
# Policies and results
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class RetryPolicy:
    retries: int = 0              # extra attempts after the first
    delay: float = 0.5            # seconds before the first retry
    backoff: float = 2.0          # delay multiplier per retry
    max_delay: float = 30.0       # cap on any single wait
    retry_on_fail: bool = False   # also retry when the scorer returns False

    def wait_for(self, attempt: int) -> float:
        """Delay after failed attempt number `attempt` (1-based)."""
        return min(self.max_delay, self.delay * (self.backoff ** (attempt - 1)))


@dataclass(frozen=True)
class CaseResult:
    index: int
    case_id: str
    passed: bool
    duration_ms: float
    error: str | None = None
    attempts: int = 1


@dataclass(frozen=True)
class RunResult:
    total: int
    passed: int
    threshold: float
    cases: tuple[CaseResult, ...] = field(default_factory=tuple)
    duration_ms: float = 0.0

    @property
    def failed(self) -> int:
        return self.total - self.passed

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0

    @property
    def ok(self) -> bool:
        return self.total > 0 and self.pass_rate >= self.threshold

    def failures(self) -> list[CaseResult]:
        return [c for c in self.cases if not c.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "pass_rate": round(self.pass_rate, 4),
            "threshold": self.threshold,
            "ok": self.ok,
            "duration_ms": round(self.duration_ms, 2),
            "cases": [asdict(c) for c in self.cases],
        }


# --------------------------------------------------------------------------- #
# Loading, validation, filtering
# --------------------------------------------------------------------------- #

def load_cases(path: str | Path) -> list[Case]:
    """Load JSONL cases. Blank lines are skipped.

    Raises:
        FileNotFoundError / OSError: file missing or unreadable.
        DatasetError: a line is not valid JSON or not a JSON object.
    """
    path = Path(path)
    cases: list[Case] = []
    text = path.read_text(encoding="utf-8")
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{path}:{number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(item, dict):
            raise DatasetError(
                f"{path}:{number}: expected a JSON object, got {type(item).__name__}"
            )
        cases.append(item)
    return cases


def validate_cases(
    cases: Sequence[Case],
    required_keys: Iterable[str] = (),
    unique_key: str | None = None,
) -> list[str]:
    """Return a list of human-readable problems (empty list means valid)."""
    problems: list[str] = []
    required = tuple(required_keys)
    for index, case in enumerate(cases, start=1):
        missing = [key for key in required if key not in case]
        if missing:
            problems.append(f"case {index}: missing keys {missing}")
    if unique_key:
        counts = Counter(c.get(unique_key) for c in cases if unique_key in c)
        for value, count in counts.items():
            if count > 1:
                problems.append(f"duplicate {unique_key}={value!r} ({count} times)")
    return problems


def filter_cases(
    cases: Sequence[Case],
    tags: Iterable[str] = (),
    limit: int | None = None,
) -> list[Case]:
    """Keep cases whose 'tags' list intersects `tags`, then apply `limit`."""
    wanted = set(tags)
    selected = [
        c for c in cases
        if not wanted or wanted & set(c.get("tags", []) or [])
    ]
    return selected[:limit] if limit is not None else selected


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #

def score_case(case: Case) -> bool:
    """Dry-run scorer. Replace with the project's real scoring logic."""
    return bool(case)


SCORERS: dict[str, Scorer] = {"dry-run": score_case}


def register_scorer(name: str, scorer: Scorer) -> None:
    """Register a named scorer selectable via --scorer (sync or async)."""
    SCORERS[name] = scorer


def _case_id(case: Case, index: int) -> str:
    return str(case.get("id", f"case-{index}"))


# --------------------------------------------------------------------------- #
# Execution: synchronous
# --------------------------------------------------------------------------- #

def run_eval(
    cases: Sequence[Case],
    threshold: float,
    scorer: Scorer = score_case,
    fail_fast: bool = False,
) -> RunResult:
    """Sequential, synchronous run. Use run_eval_async for concurrency,
    timeouts and retries."""
    results: list[CaseResult] = []
    passed = 0
    started = time.perf_counter()

    for index, case in enumerate(cases, start=1):
        case_started = time.perf_counter()
        error: str | None = None
        try:
            ok = bool(scorer(case))
        except Exception as exc:
            logger.exception("Scorer crashed on case %d", index)
            ok, error = False, f"{type(exc).__name__}: {exc}"
        elapsed = (time.perf_counter() - case_started) * 1000

        passed += ok
        results.append(CaseResult(index, _case_id(case, index), ok, elapsed, error))
        logger.debug("case %s -> %s (%.2f ms)", results[-1].case_id, ok, elapsed)

        if fail_fast and not ok:
            logger.warning("Fail-fast: stopping after first failure (case %d)", index)
            break

    return RunResult(
        total=len(results),
        passed=passed,
        threshold=threshold,
        cases=tuple(results),
        duration_ms=(time.perf_counter() - started) * 1000,
    )


# --------------------------------------------------------------------------- #
# Execution: asynchronous, with timeout and retry
# --------------------------------------------------------------------------- #

async def _attempt(case: Case, scorer: Scorer, timeout: float | None) -> bool:
    if inspect.iscoroutinefunction(scorer):
        awaitable = scorer(case)
    else:
        # Sync scorers run in a worker thread so they don't block the loop.
        awaitable = asyncio.to_thread(scorer, case)
    return bool(await asyncio.wait_for(awaitable, timeout=timeout))


async def _score_one(
    index: int,
    case: Case,
    scorer: Scorer,
    timeout: float | None,
    policy: RetryPolicy = RetryPolicy(),
) -> CaseResult:
    started = time.perf_counter()
    max_attempts = policy.retries + 1
    ok, error, attempt = False, None, 0

    while attempt < max_attempts:
        attempt += 1
        error = None
        try:
            ok = await _attempt(case, scorer, timeout)
        except asyncio.TimeoutError:
            ok, error = False, f"TimeoutError: exceeded {timeout}s"
            logger.warning("Case %d attempt %d/%d timed out", index, attempt, max_attempts)
        except Exception as exc:
            ok, error = False, f"{type(exc).__name__}: {exc}"
            logger.warning(
                "Case %d attempt %d/%d raised %s", index, attempt, max_attempts, error
            )

        if ok:
            break
        retryable = error is not None or policy.retry_on_fail
        if not retryable or attempt >= max_attempts:
            break
        wait = policy.wait_for(attempt)
        logger.info("Case %d retrying in %.2fs", index, wait)
        await asyncio.sleep(wait)

    elapsed = (time.perf_counter() - started) * 1000
    return CaseResult(index, _case_id(case, index), ok, elapsed, error, attempt)


async def run_eval_async(
    cases: Sequence[Case],
    threshold: float,
    scorer: Scorer = score_case,
    fail_fast: bool = False,
    concurrency: int = 1,
    timeout: float | None = None,
    policy: RetryPolicy = RetryPolicy(),
) -> RunResult:
    """Run cases concurrently, at most `concurrency` at a time.

    Results keep dataset order. With fail_fast, cases that have not started
    when a failure (after retries) occurs are skipped; running cases finish.
    """
    semaphore = asyncio.Semaphore(max(1, concurrency))
    stop = asyncio.Event()
    started = time.perf_counter()

    async def worker(index: int, case: Case) -> CaseResult | None:
        async with semaphore:
            if stop.is_set():
                return None
            result = await _score_one(index, case, scorer, timeout, policy)
            if fail_fast and not result.passed:
                logger.warning("Fail-fast: failure on case %d, skipping the rest", index)
                stop.set()
            return result

    gathered = await asyncio.gather(
        *(worker(i, c) for i, c in enumerate(cases, start=1))
    )
    results = tuple(r for r in gathered if r is not None)
    return RunResult(
        total=len(results),
        passed=sum(r.passed for r in results),
        threshold=threshold,
        cases=results,
        duration_ms=(time.perf_counter() - started) * 1000,
    )


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

def write_report(result: RunResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return path


def print_report(result: RunResult) -> None:
    sys.stdout.write(json.dumps(result.to_dict(), indent=2) + "\n")


def log_summary(result: RunResult) -> None:
    logger.info(
        "passed %d/%d (%.1f%%), threshold %.1f%%, %.1f ms",
        result.passed,
        result.total,
        result.pass_rate * 100,
        result.threshold * 100,
        result.duration_ms,
    )
    for failure in result.failures():
        suffix = f" ({failure.error})" if failure.error else ""
        logger.warning(
            "FAILED %s%s (attempts=%d)", failure.case_id, suffix, failure.attempts
        )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _threshold(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a number: {value!r}") from exc
    if not 0.0 <= number <= 1.0:
        raise argparse.ArgumentTypeError("threshold must be between 0 and 1")
    return number


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not an integer: {value!r}") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def _non_negative_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not an integer: {value!r}") from exc
    if number < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evals.runner", description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Path to a JSONL dataset.")
    parser.add_argument(
        "--threshold", type=_threshold, default=DEFAULT_THRESHOLD,
        help="Minimum pass rate, 0 to 1.",
    )
    parser.add_argument(
        "--scorer", choices=sorted(SCORERS), default="dry-run",
        help="Registered scorer to use.",
    )
    parser.add_argument("--tag", action="append", default=[], help="Only run cases with this tag (repeatable).")
    parser.add_argument("--limit", type=_positive_int, help="Run at most N cases.")
    parser.add_argument("--require-key", action="append", default=[], help="Fail if a case lacks this key (repeatable).")
    parser.add_argument("--unique-key", help="Fail if this key is duplicated across cases.")
    parser.add_argument("--fail-fast", action="store_true", help="Stop at the first failing case.")

    parser.add_argument(
        "--concurrency", type=_positive_int, default=1,
        help="Run up to N cases concurrently (async mode when > 1).",
    )
    parser.add_argument(
        "--timeout", type=float, default=None,
        help="Per-attempt timeout in seconds (async mode).",
    )
    parser.add_argument("--retries", type=_non_negative_int, default=0,
                        help="Extra attempts after a crash or timeout.")
    parser.add_argument("--retry-delay", type=float, default=0.5,
                        help="Seconds before the first retry.")
    parser.add_argument("--retry-backoff", type=float, default=2.0,
                        help="Delay multiplier per retry.")
    parser.add_argument("--retry-max-delay", type=float, default=30.0,
                        help="Cap on a single retry wait.")
    parser.add_argument("--retry-on-fail", action="store_true",
                        help="Also retry cases that return False.")

    parser.add_argument("--report", type=Path, help="Write a JSON report to this path.")
    parser.add_argument(
        "--json", action="store_true", dest="json_stdout",
        help="Print the JSON report to stdout (logs go to stderr).",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )

    if args.timeout is not None and args.timeout <= 0:
        logger.error("--timeout must be > 0")
        return EXIT_BAD_INPUT
    if args.retry_delay < 0 or args.retry_backoff < 1 or args.retry_max_delay < 0:
        logger.error("Invalid retry settings")
        return EXIT_BAD_INPUT

    try:
        cases = load_cases(args.dataset)
    except (OSError, DatasetError) as exc:
        logger.error("Cannot load dataset: %s", exc)
        return EXIT_BAD_INPUT

    problems = validate_cases(cases, args.require_key, args.unique_key)
    if problems:
        for problem in problems:
            logger.error("Dataset invalid: %s", problem)
        return EXIT_BAD_INPUT

    cases = filter_cases(cases, args.tag, args.limit)
    if not cases:
        logger.error("No cases to run (dataset empty or filters matched nothing): %s", args.dataset)
        return EXIT_BAD_INPUT

    policy = RetryPolicy(
        retries=args.retries,
        delay=args.retry_delay,
        backoff=args.retry_backoff,
        max_delay=args.retry_max_delay,
        retry_on_fail=args.retry_on_fail,
    )
    scorer = SCORERS[args.scorer]
    use_async = (
        args.concurrency > 1
        or args.timeout is not None
        or policy.retries > 0
        or inspect.iscoroutinefunction(scorer)
    )

    if use_async:
        result = asyncio.run(
            run_eval_async(
                cases, args.threshold, scorer=scorer,
                fail_fast=args.fail_fast, concurrency=args.concurrency,
                timeout=args.timeout, policy=policy,
            )
        )
    else:
        result = run_eval(cases, args.threshold, scorer=scorer, fail_fast=args.fail_fast)

    log_summary(result)

    if args.json_stdout:
        print_report(result)

    if args.report:
        try:
            write_report(result, args.report)
            logger.info("Report written to %s", args.report)
        except OSError as exc:
            logger.error("Cannot write report: %s", exc)
            return EXIT_BAD_INPUT

    return EXIT_OK if result.ok else EXIT_BELOW_THRESHOLD


if __name__ == "__main__":
    sys.exit(main())