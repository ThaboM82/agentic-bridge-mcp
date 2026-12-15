"""Built-in scorer registrations, including the async LLM-judge scorer.

Imported by ``runner.build_parser`` so the scorers exist before CLI choices are
computed. Provide your own model access with ``set_judge_client_factory`` and
(for live runs) ``set_model_caller``.

Scorers registered here:
    golden  sync, rule-based scoring of each case's recorded output
    judged  async, rule-based scoring plus LLM-judge rubrics
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import logging
import os
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from app.evals.llm_metrics import (
    COMPLETENESS,
    FAITHFULNESS,
    HELPFULNESS,
    RELEVANCE,
    JudgeCache,
    JudgeClient,
    LLMJudge,
    LLMJudgeMetric,
    Rubric,
    evaluate_case_async,
)
from app.evals.runner import ScorerConfigError, register_scorer_factory
from app.evals.scorers import Case, default_output_provider, make_runner_scorer

__all__ = [
    "RUBRICS",
    "DryRunJudgeClient",
    "JudgeSettings",
    "add_arguments",
    "build_golden_scorer",
    "build_judged_scorer",
    "reset_hooks",
    "set_judge_client_factory",
    "set_model_caller",
]

logger = logging.getLogger(__name__)

RUBRICS: dict[str, Rubric] = {
    r.name: r for r in (FAITHFULNESS, RELEVANCE, HELPFULNESS, COMPLETENESS)
}

ModelCaller = Callable[[Case], Awaitable[str]]
ClientFactory = Callable[["JudgeSettings"], JudgeClient]

_model_caller: ModelCaller | None = None
_client_factory: ClientFactory | None = None

# Defaults shared by the CLI and programmatic (Namespace-less) construction.
_DEFAULT_CLIENT = "configured"
_DEFAULT_CONCURRENCY = 8
_DEFAULT_TIMEOUT = 60.0
_DEFAULT_SAMPLES = 1
_DEFAULT_MAX_CHARS = 6000
_DEFAULT_ON_ERROR = "raise"
_DEFAULT_PASS_SCORE = 1.0


# --------------------------------------------------------------------------- #
# Hooks
# --------------------------------------------------------------------------- #

def set_model_caller(fn: ModelCaller) -> None:
    """Async function that returns the model-under-test's output for a case."""
    if not inspect.iscoroutinefunction(fn):
        raise TypeError("model caller must be an 'async def' function")
    global _model_caller
    _model_caller = fn


def set_judge_client_factory(fn: ClientFactory) -> None:
    """Factory building your judge client from the settings."""
    if not callable(fn):
        raise TypeError("judge client factory must be callable")
    global _client_factory
    _client_factory = fn


def reset_hooks() -> None:
    """Clear configured hooks (intended for tests)."""
    global _model_caller, _client_factory
    _model_caller = None
    _client_factory = None


# --------------------------------------------------------------------------- #
# Clients
# --------------------------------------------------------------------------- #

class DryRunJudgeClient:
    """Offline client for CI/plumbing tests: always awards the top score.

    Its scores are meaningless as quality signals.
    """

    async def complete(self, prompt: str) -> str:
        match = re.search(r"number from ([\d.]+) to ([\d.]+)", prompt)
        top = match.group(2) if match else "1"
        return f'{{"score": {top}, "reason": "dry-run"}}'


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class JudgeSettings:
    client: str = _DEFAULT_CLIENT
    model_id: str = "judge"
    rubrics: tuple[str, ...] = ()
    concurrency: int = _DEFAULT_CONCURRENCY
    rps: float | None = None
    timeout: float = _DEFAULT_TIMEOUT
    samples: int = _DEFAULT_SAMPLES
    max_chars: int = _DEFAULT_MAX_CHARS
    cache_path: str | None = None
    on_error: str = _DEFAULT_ON_ERROR
    pass_score: float = _DEFAULT_PASS_SCORE
    live: bool = False

    def validate(self) -> "JudgeSettings":
        unknown = [name for name in self.rubrics if name not in RUBRICS]
        if unknown:
            raise ScorerConfigError(
                f"unknown rubric(s) {unknown}; available: {sorted(RUBRICS)}"
            )
        if self.client not in {"configured", "dry-run"}:
            raise ScorerConfigError(f"unknown judge client {self.client!r}")
        if self.concurrency < 1 or self.samples < 1:
            raise ScorerConfigError("judge concurrency and samples must be >= 1")
        if self.timeout <= 0:
            raise ScorerConfigError("judge timeout must be > 0")
        if self.rps is not None and self.rps <= 0:
            raise ScorerConfigError("judge rps must be > 0")
        if self.max_chars < 100:
            raise ScorerConfigError("judge max chars must be >= 100")
        if self.on_error not in {"raise", "zero"}:
            raise ScorerConfigError("judge on-error must be 'raise' or 'zero'")
        if not 0.0 <= self.pass_score <= 1.0:
            raise ScorerConfigError("--pass-score must be between 0 and 1")
        if not self.model_id.strip():
            raise ScorerConfigError("judge model id must not be empty")
        return self

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "JudgeSettings":
        """Build validated settings; missing attributes fall back to defaults."""

        def get(name: str, default: Any) -> Any:
            value = getattr(args, name, default)
            return default if value is None and default is not None else value

        return cls(
            client=get("judge_client", _DEFAULT_CLIENT),
            model_id=get("judge_model", "judge"),
            rubrics=tuple(dict.fromkeys(getattr(args, "judge", None) or ())),
            concurrency=get("judge_concurrency", _DEFAULT_CONCURRENCY),
            rps=getattr(args, "judge_rps", None),
            timeout=get("judge_timeout", _DEFAULT_TIMEOUT),
            samples=get("judge_samples", _DEFAULT_SAMPLES),
            max_chars=get("judge_max_chars", _DEFAULT_MAX_CHARS),
            cache_path=getattr(args, "judge_cache", None),
            on_error=get("judge_on_error", _DEFAULT_ON_ERROR),
            pass_score=get("pass_score", _DEFAULT_PASS_SCORE),
            live=bool(getattr(args, "live", False)),
        ).validate()


def add_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("LLM judge (used with --scorer judged)")
    group.add_argument(
        "--judge", action="append", default=[], metavar="RUBRIC",
        help=f"Judge every case with this rubric (repeatable): {sorted(RUBRICS)}. "
             "Cases can also opt in with a 'judges' list.",
    )
    group.add_argument("--judge-client", choices=["configured", "dry-run"],
                       default=_DEFAULT_CLIENT)
    group.add_argument(
        "--judge-model", default=os.environ.get("EVAL_JUDGE_MODEL", "judge"),
        help="Identifier mixed into cache keys; change it when the judge changes.",
    )
    group.add_argument("--judge-concurrency", type=int, default=_DEFAULT_CONCURRENCY)
    group.add_argument("--judge-rps", type=float, default=None,
                       help="Max judge calls per second.")
    group.add_argument("--judge-timeout", type=float, default=_DEFAULT_TIMEOUT,
                       help="Seconds per judge call.")
    group.add_argument("--judge-samples", type=int, default=_DEFAULT_SAMPLES,
                       help="Judge calls per rubric; the median is used.")
    group.add_argument("--judge-max-chars", type=int, default=_DEFAULT_MAX_CHARS,
                       help="Truncate each prompt field to this many characters.")
    group.add_argument(
        "--judge-cache", default=os.environ.get("EVAL_JUDGE_CACHE"),
        help="JSONL file persisting judgements across runs.",
    )
    group.add_argument(
        "--judge-on-error", choices=["raise", "zero"], default=_DEFAULT_ON_ERROR,
        help="'raise' lets the runner retry judge failures; 'zero' scores them 0.",
    )
    group.add_argument("--pass-score", type=float, default=_DEFAULT_PASS_SCORE,
                       help="Minimum weighted aggregate for a case to pass.")
    group.add_argument(
        "--live", action="store_true",
        help="Call the model under test (set_model_caller) instead of using recorded outputs.",
    )


# --------------------------------------------------------------------------- #
# Construction helpers
# --------------------------------------------------------------------------- #

def _make_client(settings: JudgeSettings) -> JudgeClient:
    if settings.client == "dry-run":
        logger.warning(
            "Using the dry-run judge: every judgement is the top score and says "
            "nothing about quality."
        )
        return DryRunJudgeClient()
    if _client_factory is None:
        raise ScorerConfigError(
            "no judge client configured: call set_judge_client_factory(...) "
            "or pass --judge-client dry-run"
        )
    try:
        client = _client_factory(settings)
    except ScorerConfigError:
        raise
    except Exception as exc:
        raise ScorerConfigError(
            f"judge client factory failed: {type(exc).__name__}: {exc}"
        ) from exc
    if not inspect.iscoroutinefunction(getattr(client, "complete", None)):
        raise ScorerConfigError("judge client must expose 'async def complete(prompt)'")
    return client


def _make_cache(settings: JudgeSettings) -> JudgeCache:
    try:
        return JudgeCache(path=settings.cache_path) if settings.cache_path else JudgeCache()
    except OSError as exc:
        raise ScorerConfigError(f"cannot use judge cache {settings.cache_path!r}: {exc}") from exc


def _has_context(rubric: Rubric, case: Case) -> bool:
    if "sources" in rubric.uses and not case.get("sources"):
        return False
    if "reference" in rubric.uses and case.get("reference") is None:
        return False
    return True


class _LoopState:
    """Judge objects hold asyncio primitives, so rebuild them per event loop.

    The cache and client survive; only loop-bound pieces are recreated, and
    call counters carry over so run statistics stay cumulative.
    """

    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        self.judge: LLMJudge | None = None
        self.metrics: list[LLMJudgeMetric] = []
        self._prior_calls = 0
        self._prior_hits = 0

    def retire(self) -> None:
        if self.judge is not None:
            self._prior_calls += self.judge.calls
            self._prior_hits += self.judge.cache_hits
            self.judge = None

    @property
    def calls(self) -> int:
        return self._prior_calls + (self.judge.calls if self.judge else 0)

    @property
    def cache_hits(self) -> int:
        return self._prior_hits + (self.judge.cache_hits if self.judge else 0)


# --------------------------------------------------------------------------- #
# Scorers
# --------------------------------------------------------------------------- #

def build_golden_scorer(args: argparse.Namespace) -> Callable[[Case], bool]:
    """Sync rule-based scorer over each case's recorded output."""
    pass_score = getattr(args, "pass_score", _DEFAULT_PASS_SCORE)
    if pass_score is None or not 0.0 <= pass_score <= 1.0:
        raise ScorerConfigError("--pass-score must be between 0 and 1")
    return make_runner_scorer(pass_score=pass_score)


def build_judged_scorer(args: argparse.Namespace) -> Callable[[Case], Awaitable[Any]]:
    """Async scorer: rule-based metrics plus the configured LLM-judge rubrics."""
    settings = JudgeSettings.from_args(args)
    client = _make_client(settings)  # fail fast, before any case runs
    if settings.live and _model_caller is None:
        raise ScorerConfigError("--live needs set_model_caller(...) to be configured")
    if not settings.live and settings.client == "configured":
        logger.info("Scoring recorded outputs (use --live to call the model under test)")

    cache = _make_cache(settings)
    state = _LoopState()
    global_rubrics = frozenset(settings.rubrics)
    warned: set[str] = set()

    def warn_once(key: str, message: str, *values: Any) -> None:
        if key not in warned:
            warned.add(key)
            logger.warning(message, *values)

    def applies_factory(name: str, rubric: Rubric) -> Callable[[Case], bool]:
        is_global = name in global_rubrics

        def applies(case: Case) -> bool:
            requested = is_global or name in (case.get("judges") or ())
            if not requested:
                return False
            if _has_context(rubric, case):
                return True
            if not is_global:
                warn_once(
                    f"ctx:{name}",
                    "Rubric %r requested by a case that lacks %s; skipping such cases",
                    name,
                    "/".join(rubric.uses),
                )
            return False

        return applies

    def metrics_for_this_loop() -> list[LLMJudgeMetric]:
        loop = asyncio.get_running_loop()
        if state.loop is not loop:
            state.retire()
            judge = LLMJudge(
                client,
                model_id=settings.model_id,
                max_concurrency=settings.concurrency,
                requests_per_second=settings.rps,
                timeout=settings.timeout,
                samples=settings.samples,
                max_field_chars=settings.max_chars,
                cache=cache,
            )
            state.judge = judge
            state.metrics = [
                LLMJudgeMetric(rubric, judge, applies=applies_factory(name, rubric))
                for name, rubric in RUBRICS.items()
            ]
            state.loop = loop
        return state.metrics

    async def get_output(case: Case) -> str:
        if settings.live:
            assert _model_caller is not None
            output = await _model_caller(case)
        else:
            output = default_output_provider(case)
        if not isinstance(output, str):
            raise TypeError(
                f"model output must be a string, got {type(output).__name__}"
            )
        return output

    async def scorer(case: Case) -> Any:
        for name in case.get("judges") or ():
            if name not in RUBRICS:
                warn_once(f"unk:{name}", "Case requests unknown rubric %r; ignoring it", name)
        metrics = metrics_for_this_loop()
        output = await get_output(case)
        return await evaluate_case_async(
            case,
            output,
            metrics,
            pass_score=settings.pass_score,
            on_judge_error=settings.on_error,
        )

    def stats() -> dict[str, Any]:
        return {
            "judge_model": settings.model_id,
            "judge_client": settings.client,
            "judge_rubrics": list(settings.rubrics),
            "judge_samples": settings.samples,
            "judge_calls": state.calls,
            "judge_cache_hits": state.cache_hits,
            "judge_cache_size": len(cache),
        }

    scorer.stats = stats  # type: ignore[attr-defined]
    return scorer


register_scorer_factory("golden", build_golden_scorer)
register_scorer_factory("judged", build_judged_scorer)