"""Evaluation runner: loads JSONL golden cases and checks a pass-rate threshold."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import logging
import random
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

Case = dict[str, Any]
# A scorer takes a case and returns a bool, or a verdict object exposing
# ``passed`` and ``to_dict()``. It may be a plain function or ``async def``.
Scorer = Callable[[Case], Any]

EXIT_OK = 0
EXIT_BELOW_THRESHOLD = 1
EXIT_BAD_INPUT = 2

DEFAULT_THRESHOLD = 0.9
MAX_FAILURES_LOGGED = 50


class DatasetError(ValueError):
    """Raised when a dataset file contains malformed content."""


class ScorerConfigError(ValueError):
    """Raised when a scorer cannot be built from the CLI arguments."""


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
    details: dict[str, Any] | None = None  # per-metric scores etc., if provided


@dataclass(frozen=True)
class RunResult:
    total: int
    passed: int
    threshold: float
    cases: tuple[CaseResult, ...] = field(default_factory=tuple)
    duration_ms: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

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

    def to_dict(self, include_cases: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "pass_rate": round(self.pass_rate, 4),
            "threshold": self.threshold,
            "ok": self.ok,
            "duration_ms": round(self.duration_ms, 2),
            "meta": self.meta,
        }
        if include_cases:
            data["cases"] = [asdict(c) for c in self.cases]
        return data


# --------------------------------------------------------------------------- #
# Loading, validation, filtering, sampling, sharding
# --------------------------------------------------------------------------- #

def iter_cases(path: str | Path) -> Iterator[Case]:
    """Stream cases one at a time. Blank lines are skipped.

    Raises:
        OSError: file missing or unreadable.
        DatasetError: a line is not valid JSON or not a JSON object.
    """
    path = Path(path)
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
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
            yield item


def load_cases(path: str | Path) -> list[Case]:
    """Load all JSONL cases into a list (see ``iter_cases``)."""
    return list(iter_cases(path))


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


def sample_cases(cases: Sequence[Case], n: int, seed: int = 0) -> list[Case]:
    """Deterministic random sample that preserves dataset order."""
    if n >= len(cases):
        return list(cases)
    picked = sorted(random.Random(seed).sample(range(len(cases)), n))
    return [cases[i] for i in picked]


def shard_cases(cases: Sequence[Case], index: int, count: int) -> list[Case]:
    """Shard `index` of `count` (1-based). Shards are disjoint and cover all cases."""
    if count < 1 or not 1 <= index <= count:
        raise ValueError("shard must satisfy 1 <= index <= count")
    return [c for i, c in enumerate(cases) if i % count == index - 1]


# --------------------------------------------------------------------------- #
# Scorers and registries
# --------------------------------------------------------------------------- #

def score_case(case: Case) -> bool:
    """Dry-run scorer. Replace with the project's real scoring logic."""
    return bool(case)


SCORERS: dict[str, Scorer] = {"dry-run": score_case}
SCORER_FACTORIES: dict[str, Callable[[argparse.Namespace], Scorer]] = {}


def register_scorer(name: str, scorer: Scorer) -> None:
    """Register a named scorer selectable via --scorer (sync or async)."""
    SCORERS[name] = scorer


def register_scorer_factory(
    name: str, factory: Callable[[argparse.Namespace], Scorer]
) -> None:
    """Register a scorer built from parsed CLI args (for configurable scorers)."""
    SCORER_FACTORIES[name] = factory


def resolve_scorer(name: str, args: argparse.Namespace) -> Scorer:
    factory = SCORER_FACTORIES.get(name)
    return factory(args) if factory else SCORERS[name]


def _case_id(case: Case, index: int) -> str:
    return str(case.get("id", f"case-{index}"))


def _unwrap(value: Any) -> tuple[bool, dict[str, Any] | None]:
    """Accept a bool or a verdict object exposing ``passed`` / ``to_dict()``."""
    if isinstance(value, bool):
        return value, None
    passed = getattr(value, "passed", None)
    if passed is not None:
        to_dict = getattr(value, "to_dict", None)
        return bool(passed), (to_dict() if callable(to_dict) else None)
    return bool(value), None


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
        details: dict[str, Any] | None = None
        try:
            ok, details = _unwrap(scorer(case))
        except Exception as exc:
            logger.exception("Scorer crashed on case %d", index)
            ok, error = False, f"{type(exc).__name__}: {exc}"
        elapsed = (time.perf_counter() - case_started) * 1000

        passed += ok
        results.append(
            CaseResult(index, _case_id(case, index), ok, elapsed, error, 1, details)
        )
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

async def _attempt(
    case: Case,
    scorer: Scorer,
    timeout: float | None,
    executor: Executor | None = None,
) -> tuple[bool, dict[str, Any] | None]:
    if inspect.iscoroutinefunction(scorer):
        awaitable = scorer(case)
    else:
        # Sync scorers run in a worker thread so they don't block the loop.
        awaitable = asyncio.get_running_loop().run_in_executor(executor, scorer, case)
    return _unwrap(await asyncio.wait_for(awaitable, timeout=timeout))


async def _score_one(
    index: int,
    case: Case,
    scorer: Scorer,
    timeout: float | None,
    policy: RetryPolicy = RetryPolicy(),
    executor: Executor | None = None,
) -> CaseResult:
    started = time.perf_counter()
    max_attempts = policy.retries + 1
    ok, details, error, attempt = False, None, None, 0

    while attempt < max_attempts:
        attempt += 1
        error = None
        try:
            ok, details = await _attempt(case, scorer, timeout, executor)
        except asyncio.TimeoutError:
            ok, details, error = False, None, f"TimeoutError: exceeded {timeout}s"
            logger.warning("Case %d attempt %d/%d timed out", index, attempt, max_attempts)
        except Exception as exc:
            ok, details, error = False, None, f"{type(exc).__name__}: {exc}"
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
    return CaseResult(index, _case_id(case, index), ok, elapsed, error, attempt, details)


async def run_eval_async(
    cases: Sequence[Case],
    threshold: float,
    scorer: Scorer = score_case,
    fail_fast: bool = False,
    concurrency: int = 1,
    timeout: float | None = None,
    policy: RetryPolicy = RetryPolicy(),
    progress_every: int = 0,
    on_result: Callable[[CaseResult], None] | None = None,
) -> RunResult:
    """Run cases with a fixed pool of `concurrency` workers (constant task memory).

    Results keep dataset order. With fail_fast, unstarted cases are skipped
    after a failure (after retries); cases already running finish.
    """
    total = len(cases)
    workers_n = max(1, min(concurrency, total or 1))
    executor: Executor | None = (
        None if inspect.iscoroutinefunction(scorer)
        else ThreadPoolExecutor(max_workers=workers_n, thread_name_prefix="eval")
    )

    results: list[CaseResult | None] = [None] * total
    next_index = iter(range(total))
    stop = asyncio.Event()
    done = 0
    started = time.perf_counter()

    async def worker() -> None:
        nonlocal done
        while not stop.is_set():
            i = next(next_index, None)
            if i is None:
                return
            result = await _score_one(i + 1, cases[i], scorer, timeout, policy, executor)
            results[i] = result
            done += 1
            if on_result:
                on_result(result)
            if progress_every and done % progress_every == 0:
                elapsed = max(time.perf_counter() - started, 1e-9)
                logger.info("progress %d/%d (%.1f cases/s)", done, total, done / elapsed)
            if fail_fast and not result.passed:
                logger.warning("Fail-fast: failure on case %d, skipping the rest", i + 1)
                stop.set()

    try:
        await asyncio.gather(*(worker() for _ in range(workers_n)))
    finally:
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    finished = tuple(r for r in results if r is not None)
    return RunResult(
        total=len(finished),
        passed=sum(r.passed for r in finished),
        threshold=threshold,
        cases=finished,
        duration_ms=(time.perf_counter() - started) * 1000,
    )


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

def write_report(
    result: RunResult, path: str | Path, include_cases: bool = True
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result.to_dict(include_cases=include_cases), indent=2),
        encoding="utf-8",
    )
    return path


def print_report(result: RunResult, include_cases: bool = True) -> None:
    sys.stdout.write(json.dumps(result.to_dict(include_cases=include_cases), indent=2) + "\n")


def log_summary(result: RunResult) -> None:
    logger.info(
        "passed %d/%d (%.1f%%), threshold %.1f%%, %.1f ms",
        result.passed,
        result.total,
        result.pass_rate * 100,
        result.threshold * 100,
        result.duration_ms,
    )
    failures = result.failures()
    for failure in failures[:MAX_FAILURES_LOGGED]:
        suffix = f" ({failure.error})" if failure.error else ""
        logger.warning(
            "FAILED %s%s (attempts=%d)", failure.case_id, suffix, failure.attempts
        )
    if len(failures) > MAX_FAILURES_LOGGED:
        logger.warning(
            "... and %d more failures (see the report)", len(failures) - MAX_FAILURES_LOGGED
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


def _shard(value: str) -> tuple[int, int]:
    try:
        index, count = (int(part) for part in value.split("/", 1))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use I/N, for example 2/4") from exc
    if count < 1 or not 1 <= index <= count:
        raise argparse.ArgumentTypeError("need 1 <= I <= N")
    return index, count


def _load_builtin_scorers() -> Any | None:
    """Import built-in scorers (registers them). Tolerates a broken import so the
    dry-run scorer keeps working."""
    try:
        from app.evals import builtin_scorers
    except ImportError as exc:
        logger.warning("Built-in scorers unavailable: %s", exc)
        return None
    return builtin_scorers


def build_parser() -> argparse.ArgumentParser:
    builtin = _load_builtin_scorers()  # must run before choices are computed

    parser = argparse.ArgumentParser(prog="evals.runner", description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Path to a JSONL dataset.")
    parser.add_argument(
        "--threshold", type=_threshold, default=DEFAULT_THRESHOLD,
        help="Minimum pass rate, 0 to 1.",
    )
    parser.add_argument(
        "--scorer", choices=sorted(set(SCORERS) | set(SCORER_FACTORIES)),
        default="dry-run", help="Registered scorer to use.",
    )

    selection = parser.add_argument_group("case selection")
    selection.add_argument("--tag", action="append", default=[], help="Only run cases with this tag (repeatable).")
    selection.add_argument("--limit", type=_positive_int, help="Run at most N cases.")
    selection.add_argument("--sample", type=_positive_int, help="Run a random sample of N cases.")
    selection.add_argument("--seed", type=int, default=0, help="Seed for --sample (use the same seed on every shard).")
    selection.add_argument("--shard", type=_shard, help="Run shard I of N (for example 2/4) for parallel CI jobs.")
    selection.add_argument("--require-key", action="append", default=[], help="Fail if a case lacks this key (repeatable).")
    selection.add_argument("--unique-key", help="Fail if this key is duplicated across cases.")

    execution = parser.add_argument_group("execution")
    execution.add_argument("--fail-fast", action="store_true", help="Stop at the first failing case.")
    execution.add_argument(
        "--concurrency", type=_positive_int, default=1,
        help="Run up to N cases concurrently (async mode when > 1).",
    )
    execution.add_argument("--timeout", type=float, default=None,
                           help="Per-attempt timeout in seconds (async mode).")
    execution.add_argument("--retries", type=_non_negative_int, default=0,
                           help="Extra attempts after a crash or timeout.")
    execution.add_argument("--retry-delay", type=float, default=0.5,
                           help="Seconds before the first retry.")
    execution.add_argument("--retry-backoff", type=float, default=2.0,
                           help="Delay multiplier per retry.")
    execution.add_argument("--retry-max-delay", type=float, default=30.0,
                           help="Cap on a single retry wait.")
    execution.add_argument("--retry-on-fail", action="store_true",
                           help="Also retry cases that return False.")
    execution.add_argument("--progress-every", type=_non_negative_int, default=0,
                           help="Log progress every N cases (async mode).")

    output = parser.add_argument_group("output")
    output.add_argument("--report", type=Path, help="Write a JSON report to this path.")
    output.add_argument("--summary-only", action="store_true",
                        help="Omit per-case rows from the JSON report.")
    output.add_argument("--results-jsonl", type=Path,
                        help="Stream one result per line as cases finish (async mode).")
    output.add_argument(
        "--json", action="store_true", dest="json_stdout",
        help="Print the JSON report to stdout (logs go to stderr).",
    )
    output.add_argument("-v", "--verbose", action="store_true")

    if builtin is not None:
        builtin.add_arguments(parser)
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
    if args.sample:
        cases = sample_cases(cases, args.sample, args.seed)
    if args.shard:
        cases = shard_cases(cases, *args.shard)
    if not cases:
        logger.error(
            "No cases to run (dataset empty or filters matched nothing): %s", args.dataset
        )
        return EXIT_BAD_INPUT

    policy = RetryPolicy(
        retries=args.retries,
        delay=args.retry_delay,
        backoff=args.retry_backoff,
        max_delay=args.retry_max_delay,
        retry_on_fail=args.retry_on_fail,
    )

    try:
        scorer = resolve_scorer(args.scorer, args)
    except ScorerConfigError as exc:
        logger.error("Cannot build scorer %r: %s", args.scorer, exc)
        return EXIT_BAD_INPUT

    use_async = (
        args.concurrency > 1
        or args.timeout is not None
        or policy.retries > 0
        or args.results_jsonl is not None
        or inspect.iscoroutinefunction(scorer)
    )

    sink = None
    if args.results_jsonl:
        try:
            args.results_jsonl.parent.mkdir(parents=True, exist_ok=True)
            sink = args.results_jsonl.open("w", encoding="utf-8")
        except OSError as exc:
            logger.error("Cannot open results file: %s", exc)
            return EXIT_BAD_INPUT

    try:
        if use_async:
            result = asyncio.run(
                run_eval_async(
                    cases, args.threshold, scorer=scorer,
                    fail_fast=args.fail_fast, concurrency=args.concurrency,
                    timeout=args.timeout, policy=policy,
                    progress_every=args.progress_every,
                    on_result=(
                        (lambda r: sink.write(json.dumps(asdict(r)) + "\n"))
                        if sink else None
                    ),
                )
            )
        else:
            result = run_eval(cases, args.threshold, scorer=scorer, fail_fast=args.fail_fast)
    finally:
        if sink:
            sink.close()

    stats = getattr(scorer, "stats", None)
    if callable(stats):
        result = replace(result, meta=stats())
        logger.info("scorer stats: %s", result.meta)

    log_summary(result)

    include_cases = not args.summary_only
    if args.json_stdout:
        print_report(result, include_cases)

    if args.report:
        try:
            write_report(result, args.report, include_cases)
            logger.info("Report written to %s", args.report)
        except OSError as exc:
            logger.error("Cannot write report: %s", exc)
            return EXIT_BAD_INPUT

    return EXIT_OK if result.ok else EXIT_BELOW_THRESHOLD


if __name__ == "__main__":
    # Re-import so built-in scorers register into the canonical module, not
    # into a second copy created by `python -m app.evals.runner`.
    from app.evals.runner import main as _main

    sys.exit(_main())