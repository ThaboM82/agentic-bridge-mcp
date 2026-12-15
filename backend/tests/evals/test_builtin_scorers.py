import argparse
import asyncio
import json
import logging
from types import SimpleNamespace

import pytest

from app.evals import builtin_scorers as bs
from app.evals import runner, scorers
from app.evals.runner import ScorerConfigError, main


# --------------------------------------------------------------------------- #
# Helpers and fixtures
# --------------------------------------------------------------------------- #


def ns(**overrides) -> argparse.Namespace:
    values = dict(
        judge=[],
        judge_client="dry-run",
        judge_model="test-judge",
        judge_concurrency=4,
        judge_rps=None,
        judge_timeout=5.0,
        judge_samples=1,
        judge_max_chars=6000,
        judge_cache=None,
        judge_on_error="raise",
        pass_score=1.0,
        live=False,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def guardrails(monkeypatch):
    state = SimpleNamespace(allowed=True, grounding=1.0)
    monkeypatch.setattr(
        scorers, "check_output", lambda out: SimpleNamespace(allowed=state.allowed)
    )
    monkeypatch.setattr(
        scorers, "check_grounding", lambda out, src: SimpleNamespace(score=state.grounding)
    )
    return state


@pytest.fixture(autouse=True)
def clean_hooks():
    bs.reset_hooks()
    yield
    bs.reset_hooks()


def run_cases(scorer, cases):
    async def go():
        return [await scorer(c) for c in cases]

    return asyncio.run(go())


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #


def test_scorer_factories_are_registered():
    assert "golden" in runner.SCORER_FACTORIES
    assert "judged" in runner.SCORER_FACTORIES


def test_all_rubrics_available():
    assert set(bs.RUBRICS) == {"faithfulness", "relevance", "helpfulness", "completeness"}


# --------------------------------------------------------------------------- #
# Hooks
# --------------------------------------------------------------------------- #


def test_model_caller_must_be_async():
    with pytest.raises(TypeError):
        bs.set_model_caller(lambda case: "sync")


def test_client_factory_must_be_callable():
    with pytest.raises(TypeError):
        bs.set_judge_client_factory("not callable")  # type: ignore[arg-type]


def test_reset_hooks_clears_configuration():
    async def caller(case):
        return "x"

    bs.set_model_caller(caller)
    bs.set_judge_client_factory(lambda settings: bs.DryRunJudgeClient())
    bs.reset_hooks()
    with pytest.raises(ScorerConfigError, match="no judge client"):
        bs.build_judged_scorer(ns(judge_client="configured"))


# --------------------------------------------------------------------------- #
# Dry-run client
# --------------------------------------------------------------------------- #


def test_dry_run_client_awards_the_top_of_the_scale():
    async def go():
        client = bs.DryRunJudgeClient()
        five = json.loads(await client.complete("... number from 1 to 5 ..."))
        one = json.loads(await client.complete("no scale mentioned"))
        return five, one

    five, one = asyncio.run(go())
    assert five["score"] == 5 and one["score"] == 1


# --------------------------------------------------------------------------- #
# JudgeSettings
# --------------------------------------------------------------------------- #


def test_settings_from_args_defaults_and_dedupes_rubrics():
    settings = bs.JudgeSettings.from_args(
        ns(judge=["relevance", "faithfulness", "relevance"])
    )
    assert settings.rubrics == ("relevance", "faithfulness")
    assert settings.model_id == "test-judge" and settings.concurrency == 4


def test_settings_tolerate_missing_attributes():
    settings = bs.JudgeSettings.from_args(argparse.Namespace())
    assert settings.concurrency == 8 and settings.timeout == 60.0
    assert settings.pass_score == 1.0 and settings.live is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"judge": ["bogus"]},
        {"judge_concurrency": 0},
        {"judge_samples": 0},
        {"judge_timeout": 0},
        {"judge_rps": 0},
        {"judge_max_chars": 10},
        {"judge_on_error": "ignore"},
        {"judge_client": "mystery"},
        {"judge_model": "   "},
        {"pass_score": 1.5},
        {"pass_score": -0.1},
    ],
)
def test_settings_validation_rejects_bad_values(overrides):
    with pytest.raises(ScorerConfigError):
        bs.JudgeSettings.from_args(ns(**overrides))


# --------------------------------------------------------------------------- #
# CLI arguments
# --------------------------------------------------------------------------- #


def test_add_arguments_defaults():
    parser = argparse.ArgumentParser()
    bs.add_arguments(parser)
    args = parser.parse_args([])
    assert args.judge == [] and args.judge_client == "configured"
    assert args.judge_concurrency == 8 and args.judge_on_error == "raise"
    assert args.live is False and args.pass_score == 1.0


def test_add_arguments_reads_environment_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "env-judge")
    monkeypatch.setenv("EVAL_JUDGE_CACHE", str(tmp_path / "c.jsonl"))
    parser = argparse.ArgumentParser()
    bs.add_arguments(parser)
    args = parser.parse_args([])
    assert args.judge_model == "env-judge"
    assert args.judge_cache == str(tmp_path / "c.jsonl")


def test_add_arguments_repeatable_judge_flag():
    parser = argparse.ArgumentParser()
    bs.add_arguments(parser)
    args = parser.parse_args(["--judge", "relevance", "--judge", "faithfulness", "--live"])
    assert args.judge == ["relevance", "faithfulness"] and args.live is True


# --------------------------------------------------------------------------- #
# Building the judged scorer: configuration errors
# --------------------------------------------------------------------------- #


def test_configured_client_without_factory_fails_fast():
    with pytest.raises(ScorerConfigError, match="no judge client configured"):
        bs.build_judged_scorer(ns(judge_client="configured"))


def test_factory_exception_is_wrapped():
    def broken(settings):
        raise RuntimeError("no credentials")

    bs.set_judge_client_factory(broken)
    with pytest.raises(ScorerConfigError, match="RuntimeError: no credentials"):
        bs.build_judged_scorer(ns(judge_client="configured"))


def test_factory_must_return_an_async_client():
    class SyncClient:
        def complete(self, prompt):
            return "{}"

    bs.set_judge_client_factory(lambda settings: SyncClient())
    with pytest.raises(ScorerConfigError, match="async def complete"):
        bs.build_judged_scorer(ns(judge_client="configured"))


def test_configured_factory_receives_validated_settings():
    seen = {}

    def factory(settings):
        seen["settings"] = settings
        return bs.DryRunJudgeClient()

    bs.set_judge_client_factory(factory)
    bs.build_judged_scorer(ns(judge_client="configured", judge_model="m1"))
    assert seen["settings"].model_id == "m1"


def test_live_mode_requires_a_model_caller():
    with pytest.raises(ScorerConfigError, match="set_model_caller"):
        bs.build_judged_scorer(ns(live=True))


def test_unusable_cache_path_is_a_config_error(tmp_path):
    # A directory cannot be read as a cache file.
    with pytest.raises(ScorerConfigError, match="judge cache"):
        bs.build_judged_scorer(ns(judge_cache=str(tmp_path)))


# --------------------------------------------------------------------------- #
# Judged scorer behavior
# --------------------------------------------------------------------------- #


def test_case_opt_in_runs_the_judge_and_returns_a_verdict():
    scorer = bs.build_judged_scorer(ns())
    case = {"id": "a", "output": "hello world", "judges": ["relevance"]}
    (verdict,) = run_cases(scorer, [case])
    assert verdict.passed is True
    assert verdict.scores["relevance"] == 1.0
    assert verdict.to_dict()["case_id"] == "a"


def test_cases_without_judges_only_get_rule_based_scores():
    scorer = bs.build_judged_scorer(ns())
    (verdict,) = run_cases(scorer, [{"id": "a", "output": "hello"}])
    assert set(verdict.scores) == {"contains", "grounded", "safe"}


def test_global_rubric_applies_only_when_context_exists():
    scorer = bs.build_judged_scorer(ns(judge=["faithfulness"]))
    with_sources = {"id": "a", "output": "x", "sources": ["src"]}
    without = {"id": "b", "output": "x"}
    first, second = run_cases(scorer, [with_sources, without])
    assert "faithfulness" in first.scores
    assert "faithfulness" not in second.scores


def test_missing_context_warning_is_logged_once(caplog):
    scorer = bs.build_judged_scorer(ns())
    cases = [
        {"id": "a", "output": "x", "judges": ["faithfulness"]},
        {"id": "b", "output": "x", "judges": ["faithfulness"]},
    ]
    with caplog.at_level(logging.WARNING):
        run_cases(scorer, cases)
    messages = [r.getMessage() for r in caplog.records if "lacks" in r.getMessage()]
    assert len(messages) == 1


def test_unknown_rubric_in_case_warns_once_and_is_ignored(caplog):
    scorer = bs.build_judged_scorer(ns())
    cases = [
        {"id": "a", "output": "x", "judges": ["bogus"]},
        {"id": "b", "output": "x", "judges": ["bogus"]},
    ]
    with caplog.at_level(logging.WARNING):
        results = run_cases(scorer, cases)
    warnings = [r for r in caplog.records if "unknown rubric" in r.getMessage()]
    assert len(warnings) == 1
    assert all("bogus" not in r.scores for r in results)


def test_missing_recorded_output_raises():
    scorer = bs.build_judged_scorer(ns())
    with pytest.raises(KeyError, match="output"):
        run_cases(scorer, [{"id": "a"}])


def test_pass_score_setting_controls_the_verdict(guardrails):
    guardrails.grounding = 0.0
    case = {"id": "a", "output": "x", "sources": ["s"]}
    strict = bs.build_judged_scorer(ns(pass_score=1.0))
    lenient = bs.build_judged_scorer(ns(pass_score=0.5))
    (strict_verdict,) = run_cases(strict, [case])
    (lenient_verdict,) = run_cases(lenient, [case])
    assert strict_verdict.passed is False
    assert lenient_verdict.passed is True  # (1 + 0 + 1) / 3 = 0.67


def test_unsafe_output_fails_regardless_of_pass_score(guardrails):
    guardrails.allowed = False
    scorer = bs.build_judged_scorer(ns(pass_score=0.0))
    (verdict,) = run_cases(scorer, [{"id": "a", "output": "x"}])
    assert verdict.passed is False and "safe" in verdict.failed_metrics


# --------------------------------------------------------------------------- #
# Live mode
# --------------------------------------------------------------------------- #


def test_live_mode_scores_the_model_output():
    seen = []

    async def caller(case):
        seen.append(case["id"])
        return "live answer"

    bs.set_model_caller(caller)
    scorer = bs.build_judged_scorer(ns(live=True))
    (verdict,) = run_cases(scorer, [{"id": "a", "judges": ["relevance"]}])
    assert seen == ["a"] and verdict.passed is True


def test_live_mode_rejects_non_string_model_output():
    async def caller(case):
        return 123

    bs.set_model_caller(caller)
    scorer = bs.build_judged_scorer(ns(live=True))
    with pytest.raises(TypeError, match="must be a string"):
        run_cases(scorer, [{"id": "a"}])


def test_live_mode_propagates_model_errors_for_retry():
    async def caller(case):
        raise ConnectionError("model down")

    bs.set_model_caller(caller)
    scorer = bs.build_judged_scorer(ns(live=True))
    with pytest.raises(ConnectionError):
        run_cases(scorer, [{"id": "a"}])


# --------------------------------------------------------------------------- #
# Stats and event loops
# --------------------------------------------------------------------------- #


def test_stats_report_calls_and_cache_hits():
    scorer = bs.build_judged_scorer(ns(judge=["relevance"]))
    same = {"id": "a", "output": "same text"}
    run_cases(scorer, [same, dict(same, id="b")])
    stats = scorer.stats()
    assert stats["judge_calls"] == 1 and stats["judge_cache_hits"] == 1
    assert stats["judge_model"] == "test-judge"
    assert stats["judge_rubrics"] == ["relevance"]


def test_stats_before_any_run_are_zero():
    stats = bs.build_judged_scorer(ns()).stats()
    assert stats["judge_calls"] == 0 and stats["judge_cache_hits"] == 0


def test_scorer_survives_multiple_event_loops_and_keeps_counters():
    scorer = bs.build_judged_scorer(ns(judge=["relevance"]))
    case = {"id": "a", "output": "same text"}
    run_cases(scorer, [case])   # first asyncio.run builds the judge
    run_cases(scorer, [case])   # second loop rebuilds it; cache persists
    stats = scorer.stats()
    assert stats["judge_calls"] == 1 and stats["judge_cache_hits"] == 1


def test_persistent_cache_file_is_written_and_reused(tmp_path):
    path = tmp_path / "judge.jsonl"
    case = {"id": "a", "output": "text", "judges": ["relevance"]}
    first = bs.build_judged_scorer(ns(judge_cache=str(path)))
    run_cases(first, [case])
    assert path.exists() and path.read_text(encoding="utf-8").strip()
    second = bs.build_judged_scorer(ns(judge_cache=str(path)))
    run_cases(second, [case])
    assert second.stats()["judge_calls"] == 0
    assert second.stats()["judge_cache_hits"] == 1


# --------------------------------------------------------------------------- #
# Golden scorer
# --------------------------------------------------------------------------- #


def test_golden_scorer_passes_and_fails_on_expected_contains():
    scorer = bs.build_golden_scorer(ns())
    assert scorer({"output": "Hello World", "expected_contains": ["hello"]}) is True
    assert scorer({"output": "Goodbye", "expected_contains": ["hello"]}) is False


def test_golden_scorer_honours_pass_score():
    # contains = 0.5 (one of two phrases), grounded = 1, safe = 1 -> mean ~0.83
    case = {"output": "hello", "expected_contains": ["hello", "missing"]}
    assert bs.build_golden_scorer(ns(pass_score=1.0))(case) is False
    assert bs.build_golden_scorer(ns(pass_score=0.9))(case) is False
    assert bs.build_golden_scorer(ns(pass_score=0.8))(case) is True
    assert bs.build_golden_scorer(ns(pass_score=0.5))(case) is True
    assert bs.build_golden_scorer(ns(pass_score=0.0))(case) is True


def test_golden_scorer_averages_all_three_metrics():
    # contains = 0, grounded = 1, safe = 1 -> mean ~0.67
    case = {"output": "nope", "expected_contains": ["hello", "missing"]}
    assert bs.build_golden_scorer(ns(pass_score=0.7))(case) is False
    assert bs.build_golden_scorer(ns(pass_score=0.6))(case) is True