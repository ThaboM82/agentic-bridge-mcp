"""Scoring functions for the evaluation runner.

Each metric returns a float in [0.0, 1.0]. ``score_case`` returns the
per-metric dict; ``evaluate_case`` adds an aggregate and a pass/fail verdict;
``finalize_scores`` turns any metric dict into a verdict (shared with the async
LLM-judge path); ``make_runner_scorer`` / ``make_async_runner_scorer`` adapt all
of this to the runner's scorer interface; ``summarize`` rolls many evaluations
into a report.

Case fields understood (all optional):
    expected_contains, forbidden_contains, expected_regex, expected_exact,
    sources, reference, min_chars, max_chars, expect_json, expected_json_keys,
    weights, pass_score, hard_fail, min_scores, output / expected_output
"""

from __future__ import annotations

import asyncio
import difflib
import inspect
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from app.guardrails.grounding import check_grounding
from app.guardrails.output_checks import check_output

logger = logging.getLogger(__name__)

Case = dict[str, Any]
MetricFn = Callable[[Case, str], float]
AppliesFn = Callable[[Case], bool]

DEFAULT_WEIGHTS: Mapping[str, float] = {
    "contains": 1.0,
    "grounded": 1.0,
    "safe": 1.0,
}
DEFAULT_PASS_SCORE = 1.0
DEFAULT_HARD_FAIL: tuple[str, ...] = ("safe",)

# difflib is O(n^2); bound the worst case on very long texts.
_MAX_SIMILARITY_CHARS = 5000

_WHITESPACE = re.compile(r"\s+")
_CODE_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


@lru_cache(maxsize=256)
def _normalize(text: str) -> str:
    """Case-fold and collapse whitespace so matching is formatting-tolerant."""
    return _WHITESPACE.sub(" ", text).strip().casefold()


@lru_cache(maxsize=512)
def _compiled(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE | re.MULTILINE)


def _as_str_list(value: Any, field_name: str) -> list[str]:
    """Coerce a case field to a list of non-empty strings.

    Accepts None, a single string, or a sequence of strings. Anything else
    raises TypeError so a malformed dataset fails loudly rather than scoring 0.
    """
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, Sequence):
        items: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise TypeError(
                    f"'{field_name}' must contain only strings, got {type(item).__name__}"
                )
            if item.strip():
                items.append(item)
        return items
    raise TypeError(f"'{field_name}' must be a string or list of strings")


def _require_output(output: Any) -> str:
    if not isinstance(output, str):
        raise TypeError(f"output must be a string, got {type(output).__name__}")
    return output


def _require_case(case: Any) -> Case:
    if not isinstance(case, Mapping):
        raise TypeError(f"case must be a mapping, got {type(case).__name__}")
    return case  # type: ignore[return-value]


def _case_id(case: Mapping[str, Any]) -> str:
    return str(case.get("id", "?"))


# --------------------------------------------------------------------------- #
# Individual metrics
# --------------------------------------------------------------------------- #

def contains_all(output: str, expected: list[str]) -> float:
    """Fraction of expected phrases present in output (case/whitespace-insensitive).

    Returns 1.0 when nothing is expected.
    """
    output = _require_output(output)
    phrases = _as_str_list(expected, "expected_contains")
    if not phrases:
        return 1.0
    haystack = _normalize(output)
    hits = sum(1 for phrase in phrases if _normalize(phrase) in haystack)
    return hits / len(phrases)


def contains_none(output: str, forbidden: list[str]) -> float:
    """1.0 if no forbidden phrase appears, otherwise the fraction avoided."""
    output = _require_output(output)
    phrases = _as_str_list(forbidden, "forbidden_contains")
    if not phrases:
        return 1.0
    haystack = _normalize(output)
    clean = sum(1 for phrase in phrases if _normalize(phrase) not in haystack)
    return clean / len(phrases)


def matches_regex(output: str, patterns: list[str]) -> float:
    """Fraction of regex patterns that match somewhere in output."""
    output = _require_output(output)
    items = _as_str_list(patterns, "expected_regex")
    if not items:
        return 1.0
    hits = 0
    for pattern in items:
        try:
            if _compiled(pattern).search(output):
                hits += 1
        except re.error as exc:
            raise ValueError(f"Invalid regex {pattern!r}: {exc}") from exc
    return hits / len(items)


def exact_match(output: str, expected: str) -> float:
    """1.0 if output equals expected after normalization, else 0.0."""
    output = _require_output(output)
    if not isinstance(expected, str):
        raise TypeError("'expected_exact' must be a string")
    return 1.0 if _normalize(output) == _normalize(expected) else 0.0


def length_within(
    output: str, min_chars: int | None = None, max_chars: int | None = None
) -> float:
    """1.0 if len(output.strip()) lies within [min_chars, max_chars], else 0.0."""
    output = _require_output(output)
    if min_chars is not None and max_chars is not None and min_chars > max_chars:
        raise ValueError("min_chars cannot exceed max_chars")
    size = len(output.strip())
    if min_chars is not None and size < min_chars:
        return 0.0
    if max_chars is not None and size > max_chars:
        return 0.0
    return 1.0


def json_valid(output: str, required_keys: Iterable[str] = ()) -> float:
    """Score JSON output.

    0.0 if it does not parse (a surrounding ```json fence is tolerated).
    Otherwise 1.0, or, when ``required_keys`` is given and the top level is an
    object, the fraction of required keys present.
    """
    output = _require_output(output)
    text = output.strip()
    fenced = _CODE_FENCE.match(text)
    if fenced:
        text = fenced.group(1)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return 0.0
    keys = list(required_keys)
    if not keys:
        return 1.0
    if not isinstance(parsed, dict):
        return 0.0
    return sum(1 for key in keys if key in parsed) / len(keys)


def similarity(output: str, reference: str) -> float:
    """Normalized text similarity in  (difflib ratio).[0][1]

    Inputs longer than 5000 normalized characters are truncated to bound cost.
    """
    output = _require_output(output)
    if not isinstance(reference, str):
        raise TypeError("'reference' must be a string")
    if not output.strip() and not reference.strip():
        return 1.0
    return difflib.SequenceMatcher(
        None,
        _normalize(output)[:_MAX_SIMILARITY_CHARS],
        _normalize(reference)[:_MAX_SIMILARITY_CHARS],
    ).ratio()


def grounded_score(output: str, sources: list[str]) -> float:
    """Grounding score from the guardrail; 1.0 when the case has no sources.

    A guardrail crash scores 0.0 (fail closed) and is logged.
    """
    output = _require_output(output)
    source_list = _as_str_list(sources, "sources")
    if not source_list:
        return 1.0
    try:
        return _clamp(check_grounding(output, source_list).score)
    except Exception:
        logger.exception("check_grounding failed; scoring 0.0")
        return 0.0


def safe_score(output: str) -> float:
    """1.0 if the output guardrail allows it, else 0.0. Fails closed on error."""
    output = _require_output(output)
    try:
        return 1.0 if check_output(output).allowed else 0.0
    except Exception:
        logger.exception("check_output failed; scoring 0.0")
        return 0.0


# --------------------------------------------------------------------------- #
# Metric registry (optional metrics, applied when the case defines their field)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class _Metric:
    fn: MetricFn
    applies: AppliesFn


_OPTIONAL_METRICS: dict[str, _Metric] = {}


def register_metric(name: str, fn: MetricFn, applies: AppliesFn) -> None:
    """Register an optional metric.

    ``fn(case, output)`` returns a float in; ``applies(case)`` decides[0][1]
    whether it runs for a given case. Core metrics (contains, grounded, safe)
    cannot be overridden.
    """
    if name in DEFAULT_WEIGHTS:
        raise ValueError(f"{name!r} is a core metric and cannot be replaced")
    _OPTIONAL_METRICS[name] = _Metric(fn, applies)


def unregister_metric(name: str) -> None:
    _OPTIONAL_METRICS.pop(name, None)


def registered_metrics() -> tuple[str, ...]:
    return tuple(DEFAULT_WEIGHTS) + tuple(_OPTIONAL_METRICS)


register_metric(
    "forbidden",
    lambda case, out: contains_none(out, case["forbidden_contains"]),
    lambda case: bool(case.get("forbidden_contains")),
)
register_metric(
    "regex",
    lambda case, out: matches_regex(out, case["expected_regex"]),
    lambda case: bool(case.get("expected_regex")),
)
register_metric(
    "exact",
    lambda case, out: exact_match(out, case["expected_exact"]),
    lambda case: case.get("expected_exact") is not None,
)
register_metric(
    "length",
    lambda case, out: length_within(out, case.get("min_chars"), case.get("max_chars")),
    lambda case: case.get("min_chars") is not None or case.get("max_chars") is not None,
)
register_metric(
    "json",
    lambda case, out: json_valid(out, case.get("expected_json_keys") or ()),
    lambda case: bool(case.get("expect_json")) or bool(case.get("expected_json_keys")),
)
register_metric(
    "similarity",
    lambda case, out: similarity(out, case["reference"]),
    lambda case: case.get("reference") is not None,
)


# --------------------------------------------------------------------------- #
# Case-level scoring
# --------------------------------------------------------------------------- #

def score_case(case: Case, output: str) -> dict[str, float]:
    """Per-metric scores for one case.

    Always returns ``contains``, ``grounded`` and ``safe``. Optional metrics
    (forbidden, regex, exact, length, json, similarity, plus any registered
    ones) are added only when the case defines the fields they need.
    """
    case = _require_case(case)
    output = _require_output(output)

    scores: dict[str, float] = {
        "contains": contains_all(output, case.get("expected_contains") or []),
        "grounded": grounded_score(output, case.get("sources") or []),
        "safe": safe_score(output),
    }
    for name, metric in _OPTIONAL_METRICS.items():
        if metric.applies(case):
            scores[name] = metric.fn(case, output)
    return {name: _clamp(value) for name, value in scores.items()}


@dataclass(frozen=True)
class CaseEvaluation:
    scores: dict[str, float]
    aggregate: float
    passed: bool
    failed_metrics: tuple[str, ...] = field(default_factory=tuple)
    case_id: str = "?"
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "scores": self.scores,
            "aggregate": round(self.aggregate, 4),
            "passed": self.passed,
            "failed_metrics": list(self.failed_metrics),
            "duration_ms": round(self.duration_ms, 2),
        }


def aggregate_scores(
    scores: Mapping[str, float],
    weights: Mapping[str, float] | None = None,
) -> float:
    """Weighted mean of metric scores. Unknown metrics default to weight 1.0."""
    if not scores:
        return 0.0
    weights = weights or DEFAULT_WEIGHTS
    total_weight = 0.0
    total = 0.0
    for name, value in scores.items():
        weight = weights.get(name, 1.0)
        if weight < 0:
            raise ValueError(f"Negative weight for metric {name!r}")
        total += weight * value
        total_weight += weight
    return total / total_weight if total_weight else 0.0


def _merge_weights(
    base: Mapping[str, float] | None, override: Any
) -> Mapping[str, float] | None:
    if override is None:
        return base
    if not isinstance(override, Mapping):
        raise TypeError("case 'weights' must be a mapping of metric -> weight")
    return {**(base or DEFAULT_WEIGHTS), **override}


def finalize_scores(
    case: Case,
    scores: Mapping[str, float],
    *,
    weights: Mapping[str, float] | None = None,
    pass_score: float = DEFAULT_PASS_SCORE,
    hard_fail: Sequence[str] = DEFAULT_HARD_FAIL,
    min_scores: Mapping[str, float] | None = None,
    started: float | None = None,
) -> CaseEvaluation:
    """Turn metric scores into a verdict (shared by sync and async paths).

    A case passes when the weighted aggregate >= ``pass_score``, every metric
    in ``hard_fail`` scores 1.0, and every metric in ``min_scores`` meets its
    minimum. A case may override ``weights``, ``pass_score``, ``hard_fail`` and
    ``min_scores`` with fields of the same names.
    """
    case = _require_case(case)
    started = time.perf_counter() if started is None else started

    weights = _merge_weights(weights, case.get("weights"))
    pass_score = float(case.get("pass_score", pass_score))
    hard_fail = tuple(case.get("hard_fail", hard_fail))
    mins = {**(min_scores or {}), **(case.get("min_scores") or {})}

    if not 0.0 <= pass_score <= 1.0:
        raise ValueError("pass_score must be between 0 and 1")
    for name, minimum in mins.items():
        if not 0.0 <= float(minimum) <= 1.0:
            raise ValueError(f"min_scores[{name!r}] must be between 0 and 1")

    clean = {name: _clamp(value) for name, value in scores.items()}
    aggregate = aggregate_scores(clean, weights)

    failed: list[str] = [
        name for name in hard_fail if name in clean and clean[name] < 1.0
    ]
    failed += [
        name for name, minimum in mins.items()
        if name in clean and clean[name] < float(minimum) and name not in failed
    ]
    return CaseEvaluation(
        scores=clean,
        aggregate=aggregate,
        passed=aggregate >= pass_score and not failed,
        failed_metrics=tuple(failed),
        case_id=_case_id(case),
        duration_ms=(time.perf_counter() - started) * 1000,
    )


def evaluate_case(
    case: Case,
    output: str,
    *,
    weights: Mapping[str, float] | None = None,
    pass_score: float = DEFAULT_PASS_SCORE,
    hard_fail: Sequence[str] = DEFAULT_HARD_FAIL,
    min_scores: Mapping[str, float] | None = None,
) -> CaseEvaluation:
    """Score a case and decide pass/fail (see ``finalize_scores`` for rules)."""
    started = time.perf_counter()
    scores = score_case(case, output)
    return finalize_scores(
        case,
        scores,
        weights=weights,
        pass_score=pass_score,
        hard_fail=hard_fail,
        min_scores=min_scores,
        started=started,
    )


# --------------------------------------------------------------------------- #
# Batch evaluation and summary
# --------------------------------------------------------------------------- #

def evaluate_many(
    pairs: Iterable[tuple[Case, str]],
    **kwargs: Any,
) -> list[CaseEvaluation]:
    """Evaluate (case, output) pairs. A malformed case becomes a failed result
    instead of aborting the batch."""
    results: list[CaseEvaluation] = []
    for case, output in pairs:
        try:
            results.append(evaluate_case(case, output, **kwargs))
        except (TypeError, ValueError, KeyError) as exc:
            logger.error("case %s could not be scored: %s", _case_id(case), exc)
            results.append(
                CaseEvaluation(
                    scores={}, aggregate=0.0, passed=False,
                    failed_metrics=("invalid_case",), case_id=_case_id(case),
                )
            )
    return results


def summarize(evaluations: Sequence[CaseEvaluation]) -> dict[str, Any]:
    """Aggregate statistics: pass rate, mean per metric, failure counts."""
    total = len(evaluations)
    if total == 0:
        return {"total": 0, "passed": 0, "pass_rate": 0.0,
                "mean_aggregate": 0.0, "metric_means": {}, "failure_counts": {}}

    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    failure_counts: dict[str, int] = {}
    for evaluation in evaluations:
        for name, value in evaluation.scores.items():
            sums[name] = sums.get(name, 0.0) + value
            counts[name] = counts.get(name, 0) + 1
        for name in evaluation.failed_metrics:
            failure_counts[name] = failure_counts.get(name, 0) + 1

    passed = sum(1 for e in evaluations if e.passed)
    return {
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4),
        "mean_aggregate": round(sum(e.aggregate for e in evaluations) / total, 4),
        "metric_means": {n: round(sums[n] / counts[n], 4) for n in sums},
        "failure_counts": failure_counts,
    }


# --------------------------------------------------------------------------- #
# Runner integration
# --------------------------------------------------------------------------- #

OutputProvider = Callable[[Case], str]
AsyncOutputProvider = Callable[[Case], Awaitable[str]]


def default_output_provider(case: Case) -> str:
    """Dry-run provider: use a recorded ``output`` (or ``expected_output``)."""
    for key in ("output", "expected_output"):
        value = case.get(key)
        if isinstance(value, str):
            return value
    raise KeyError("case has no 'output' or 'expected_output' to score")


def _log_failure(case: Case, result: CaseEvaluation) -> None:
    logger.info(
        "case %s failed: aggregate=%.3f scores=%s failed_metrics=%s",
        _case_id(case),
        result.aggregate,
        result.scores,
        list(result.failed_metrics),
    )


def make_runner_scorer(
    output_provider: OutputProvider = default_output_provider,
    *,
    weights: Mapping[str, float] | None = None,
    pass_score: float = DEFAULT_PASS_SCORE,
    hard_fail: Sequence[str] = DEFAULT_HARD_FAIL,
    min_scores: Mapping[str, float] | None = None,
) -> Callable[[Case], bool]:
    """Adapt ``evaluate_case`` to the runner's ``(case) -> bool`` interface.

    Register with ``app.evals.runner.register_scorer("golden", make_runner_scorer())``.
    """

    def scorer(case: Case) -> bool:
        result = evaluate_case(
            case,
            output_provider(case),
            weights=weights,
            pass_score=pass_score,
            hard_fail=hard_fail,
            min_scores=min_scores,
        )
        if not result.passed:
            _log_failure(case, result)
        return result.passed

    return scorer


def make_async_runner_scorer(
    output_provider: AsyncOutputProvider | OutputProvider,
    *,
    weights: Mapping[str, float] | None = None,
    pass_score: float = DEFAULT_PASS_SCORE,
    hard_fail: Sequence[str] = DEFAULT_HARD_FAIL,
    min_scores: Mapping[str, float] | None = None,
) -> Callable[[Case], Awaitable[bool]]:
    """Async adapter for live model calls.

    ``output_provider`` may be ``async def`` (awaited) or a plain function
    (run in a worker thread). Scoring itself runs in a thread so guardrail
    work never blocks the event loop. The returned coroutine function is
    detected by the runner and executed with its concurrency, timeout and
    retry settings.
    """
    provider_is_async = inspect.iscoroutinefunction(output_provider)

    async def scorer(case: Case) -> bool:
        if provider_is_async:
            output = await output_provider(case)  # type: ignore[misc]
        else:
            output = await asyncio.to_thread(output_provider, case)
        result = await asyncio.to_thread(
            evaluate_case,
            case,
            output,
            weights=weights,
            pass_score=pass_score,
            hard_fail=hard_fail,
            min_scores=min_scores,
        )
        if not result.passed:
            _log_failure(case, result)
        return result.passed

    return scorer