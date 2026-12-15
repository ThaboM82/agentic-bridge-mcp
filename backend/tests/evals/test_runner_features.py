import asyncio
import inspect
import json
from pathlib import Path

import pytest

from app.evals import runner
from app.evals.runner import (
    CaseResult,
    DatasetError,
    RetryPolicy,
    RunResult,
    ScorerConfigError,
    _unwrap,
    filter_cases,
    iter_cases,
    load_cases,
    main,
    run_eval,
    run_eval_async,
    sample_cases,
    shard_cases,
    validate_cases,
)

NO_RETRY_WAIT = RetryPolicy(retries=2, delay=0.0, backoff=1.0)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def make_cases(n: int, ok: bool = True) -> list[dict]:
    return [{"id": f"c{i}", "ok": ok} for i in range(1, n + 1)]


class Verdict:
    def __init__(self, passed: bool, **extra):
        self.passed = passed
        self._extra = extra

    def to_dict(self) -> dict:
        return {"passed": self.passed, **self._extra}


@pytest.fixture
def dataset(tmp_path):
    return write_jsonl(tmp_path / "data.jsonl", make_cases(10))


@pytest.fixture
def by_ok(monkeypatch):
    """Register a scorer that passes a case iff case['ok'] is truthy."""
    monkeypatch.setitem(runner.SCORERS, "by-ok", lambda case: bool(case["ok"]))
    return "by-ok"


# --------------------------------------------------------------------------- #
# Loading and validation
# --------------------------------------------------------------------------- #

def test_iter_cases_is_a_lazy_generator(dataset):
    assert inspect.isgenerator(iter_cases(dataset))


def test_load_cases_matches_iter_cases(dataset):
    assert load_cases(dataset) == list(iter_cases(dataset))


def test_invalid_json_reports_line_number(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id": 1}\n{not json}\n', encoding="utf-8")
    with pytest.raises(DatasetError, match=r":2: invalid JSON"):
        load_cases(path)


def test_non_object_line_is_rejected(tmp_path):
    path = tmp_path / "list.jsonl"
    path.write_text('{"id": 1}\n[1, 2]\n', encoding="utf-8")
    with pytest.raises(DatasetError, match="expected a JSON object"):
        load_cases(path)


def test_validate_cases_reports_missing_and_duplicate_keys():
    cases = [{"id": "a", "q": 1}, {"id": "a"}, {"id": "b", "q": 2}]
    problems = validate_cases(cases, required_keys=["q"], unique_key="id")
    assert any("missing keys ['q']" in p for p in problems)
    assert any("duplicate id='a'" in p for p in problems)


def test_validate_cases_clean_dataset_has_no_problems():
    assert validate_cases(make_cases(3), required_keys=["id"], unique_key="id") == []


# --------------------------------------------------------------------------- #
# Selection: filter, sample, shard
# --------------------------------------------------------------------------- #

def test_filter_cases_by_tag_and_limit():
    cases = [
        {"id": 1, "tags": ["a"]},
        {"id": 2, "tags": ["b"]},
        {"id": 3, "tags": ["a", "b"]},
        {"id": 4},
    ]
    assert [c["id"] for c in filter_cases(cases, tags=["a"])] == [1, 3]
    assert [c["id"] for c in filter_cases(cases, tags=["a"], limit=1)] == [1]
    assert len(filter_cases(cases)) == 4


def test_sample_cases_is_deterministic_and_keeps_order():
    cases = make_cases(50)
    first = sample_cases(cases, 5, seed=1)
    assert first == sample_cases(cases, 5, seed=1)
    assert len(first) == 5
    ids = [int(c["id"][1:]) for c in first]
    assert ids == sorted(ids)
    assert first != sample_cases(cases, 5, seed=2)


def test_sample_larger_than_dataset_returns_everything():
    cases = make_cases(3)
    assert sample_cases(cases, 10) == cases


def test_shards_are_disjoint_and_cover_the_dataset():
    cases = make_cases(10)
    shards = [shard_cases(cases, i, 3) for i in (1, 2, 3)]
    ids = [c["id"] for shard in shards for c in shard]
    assert sorted(ids) == sorted(c["id"] for c in cases)
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("index,count", [(0, 3), (4, 3), (1, 0)])
def test_invalid_shard_raises(index, count):
    with pytest.raises(ValueError):
        shard_cases(make_cases(3), index, count)


# --------------------------------------------------------------------------- #
# Policy, results and unwrap
# --------------------------------------------------------------------------- #

def test_retry_policy_backoff_and_cap():
    policy = RetryPolicy(retries=5, delay=1.0, backoff=2.0, max_delay=5.0)
    assert [policy.wait_for(n) for n in (1, 2, 3, 4)] == [1.0, 2.0, 4.0, 5.0]


def test_unwrap_handles_bool_verdict_and_plain_values():
    assert _unwrap(True) == (True, None)
    assert _unwrap(False) == (False, None)
    assert _unwrap(Verdict(True, score=0.9)) == (True, {"passed": True, "score": 0.9})
    assert _unwrap(Verdict(False))[0] is False
    assert _unwrap(0) == (False, None)
    assert _unwrap("x") == (True, None)


def test_run_result_properties():
    result = RunResult(total=4, passed=3, threshold=0.75)
    assert result.failed == 1
    assert result.pass_rate == 0.75
    assert result.ok is True
    assert RunResult(total=0, passed=0, threshold=0.0).ok is False


def test_to_dict_can_omit_cases_and_carries_meta():
    case = CaseResult(1, "c1", True, 1.0)
    result = RunResult(1, 1, 0.5, cases=(case,), meta={"judge_calls": 2})
    full = result.to_dict()
    slim = result.to_dict(include_cases=False)
    assert len(full["cases"]) == 1 and full["meta"] == {"judge_calls": 2}
    assert "cases" not in slim and slim["meta"] == {"judge_calls": 2}


# --------------------------------------------------------------------------- #
# Synchronous execution
# --------------------------------------------------------------------------- #

def test_run_eval_counts_passes_and_failures():
    cases = make_cases(4)
    cases[2]["ok"] = False
    result = run_eval(cases, 0.5, scorer=lambda c: c["ok"])
    assert (result.total, result.passed, result.failed) == (4, 3, 1)
    assert [c.passed for c in result.cases] == [True, True, False, True]


def test_run_eval_records_scorer_crash_without_raising():
    def boom(case):
        raise RuntimeError("kaput")

    result = run_eval(make_cases(2), 0.5, scorer=boom)
    assert result.passed == 0
    assert all("RuntimeError: kaput" in c.error for c in result.cases)


def test_run_eval_fail_fast_stops_at_first_failure():
    cases = make_cases(5)
    cases[2]["ok"] = False
    result = run_eval(cases, 0.5, scorer=lambda c: c["ok"], fail_fast=True)
    assert result.total == 3


def test_run_eval_keeps_verdict_details():
    result = run_eval(make_cases(1), 0.5, scorer=lambda c: Verdict(True, aggregate=1.0))
    assert result.cases[0].details == {"passed": True, "aggregate": 1.0}


# --------------------------------------------------------------------------- #
# Asynchronous execution
# --------------------------------------------------------------------------- #

def test_async_results_keep_dataset_order():
    async def scorer(case):
        await asyncio.sleep(0.03 if case["id"] == "c1" else 0)
        return True

    result = asyncio.run(run_eval_async(make_cases(6), 0.5, scorer, concurrency=6))
    assert [c.case_id for c in result.cases] == [f"c{i}" for i in range(1, 7)]


def test_async_concurrency_is_bounded():
    state = {"now": 0, "max": 0}

    async def scorer(case):
        state["now"] += 1
        state["max"] = max(state["max"], state["now"])
        await asyncio.sleep(0.01)
        state["now"] -= 1
        return True

    result = asyncio.run(run_eval_async(make_cases(12), 0.5, scorer, concurrency=3))
    assert result.total == 12
    assert 1 < state["max"] <= 3


def test_async_runs_sync_scorers_in_threads():
    result = asyncio.run(
        run_eval_async(make_cases(8), 0.5, lambda c: c["ok"], concurrency=4)
    )
    assert (result.total, result.passed) == (8, 8)


def test_async_timeout_marks_case_failed_with_error():
    async def slow(case):
        await asyncio.sleep(5)
        return True

    result = asyncio.run(run_eval_async(make_cases(2), 0.5, slow, timeout=0.05))
    assert result.passed == 0
    assert all(c.error and c.error.startswith("TimeoutError") for c in result.cases)


def test_async_retries_flaky_scorer_until_it_passes():
    calls: dict[str, int] = {}

    async def flaky(case):
        calls[case["id"]] = calls.get(case["id"], 0) + 1
        if calls[case["id"]] < 3:
            raise ConnectionError("transient")
        return True

    result = asyncio.run(
        run_eval_async(make_cases(2), 0.5, flaky, policy=NO_RETRY_WAIT)
    )
    assert result.passed == 2
    assert [c.attempts for c in result.cases] == [3, 3]


def test_async_retries_exhausted_reports_last_error():
    async def always_fails(case):
        raise ConnectionError("down")

    result = asyncio.run(
        run_eval_async(make_cases(1), 0.5, always_fails, policy=NO_RETRY_WAIT)
    )
    case = result.cases[0]
    assert case.passed is False and case.attempts == 3
    assert "ConnectionError: down" in case.error


def test_clean_false_is_not_retried_by_default():
    calls = {"n": 0}

    async def says_no(case):
        calls["n"] += 1
        return False

    result = asyncio.run(
        run_eval_async(make_cases(1), 0.5, says_no, policy=NO_RETRY_WAIT)
    )
    assert calls["n"] == 1 and result.cases[0].attempts == 1


def test_retry_on_fail_retries_clean_false():
    calls = {"n": 0}

    async def passes_on_second(case):
        calls["n"] += 1
        return calls["n"] >= 2

    policy = RetryPolicy(retries=2, delay=0.0, backoff=1.0, retry_on_fail=True)
    result = asyncio.run(run_eval_async(make_cases(1), 0.5, passes_on_second, policy=policy))
    assert result.passed == 1 and result.cases[0].attempts == 2


def test_async_fail_fast_skips_unstarted_cases():
    cases = make_cases(6)
    cases[1]["ok"] = False

    async def scorer(case):
        return case["ok"]

    result = asyncio.run(
        run_eval_async(cases, 0.5, scorer, fail_fast=True, concurrency=1)
    )
    assert result.total == 2 and result.failed == 1


def test_async_on_result_called_for_every_case():
    seen: list[str] = []

    async def scorer(case):
        return True

    result = asyncio.run(
        run_eval_async(
            make_cases(5), 0.5, scorer, concurrency=2,
            on_result=lambda r: seen.append(r.case_id),
        )
    )
    assert sorted(seen) == sorted(c.case_id for c in result.cases)


def test_async_keeps_verdict_details():
    async def scorer(case):
        return Verdict(True, aggregate=0.8)

    result = asyncio.run(run_eval_async(make_cases(1), 0.5, scorer))
    assert result.cases[0].details["aggregate"] == 0.8


# --------------------------------------------------------------------------- #
# CLI: exit codes
# --------------------------------------------------------------------------- #

def test_main_ok_on_dry_run(dataset):
    assert main(["--dataset", str(dataset), "--threshold", "0.9"]) == 0


def test_main_below_threshold_returns_1(tmp_path, by_ok):
    rows = make_cases(4)
    rows[0]["ok"] = rows[1]["ok"] = False
    path = write_jsonl(tmp_path / "d.jsonl", rows)
    assert main(["--dataset", str(path), "--scorer", by_ok, "--threshold", "0.9"]) == 1
    assert main(["--dataset", str(path), "--scorer", by_ok, "--threshold", "0.5"]) == 0


def test_main_missing_dataset_returns_2(tmp_path):
    assert main(["--dataset", str(tmp_path / "nope.jsonl")]) == 2


def test_main_malformed_dataset_returns_2(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("{oops\n", encoding="utf-8")
    assert main(["--dataset", str(path)]) == 2


def test_main_empty_dataset_returns_2(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    assert main(["--dataset", str(path)]) == 2


def test_main_filters_matching_nothing_return_2(dataset):
    assert main(["--dataset", str(dataset), "--tag", "no-such-tag"]) == 2


def test_main_require_key_violation_returns_2(dataset):
    assert main(["--dataset", str(dataset), "--require-key", "missing"]) == 2


@pytest.mark.parametrize(
    "extra",
    [["--timeout", "0"], ["--retry-backoff", "0.5"], ["--retry-delay", "-1"]],
)
def test_main_rejects_invalid_numeric_settings(dataset, extra):
    assert main(["--dataset", str(dataset), *extra]) == 2


@pytest.mark.parametrize(
    "extra",
    [["--threshold", "1.5"], ["--shard", "3/2"], ["--concurrency", "0"], ["--scorer", "nope"]],
)
def test_main_argparse_rejections_exit_with_code_2(dataset, extra):
    with pytest.raises(SystemExit) as exc:
        main(["--dataset", str(dataset), *extra])
    assert exc.value.code == 2


# --------------------------------------------------------------------------- #
# CLI: features
# --------------------------------------------------------------------------- #

def test_main_async_path_with_concurrency(dataset):
    assert main(["--dataset", str(dataset), "--concurrency", "4", "--timeout", "5"]) == 0


def test_main_writes_full_report(dataset, tmp_path):
    report = tmp_path / "out" / "report.json"
    assert main(["--dataset", str(dataset), "--report", str(report)]) == 0
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["total"] == 10 and data["ok"] is True
    assert len(data["cases"]) == 10


def test_main_summary_only_omits_cases(dataset, tmp_path):
    report = tmp_path / "report.json"
    main(["--dataset", str(dataset), "--report", str(report), "--summary-only"])
    data = json.loads(report.read_text(encoding="utf-8"))
    assert "cases" not in data and data["total"] == 10


def test_main_json_flag_prints_only_json_to_stdout(dataset, capsys):
    assert main(["--dataset", str(dataset), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["passed"] == 10


def test_main_streams_results_jsonl(dataset, tmp_path):
    out = tmp_path / "stream" / "results.jsonl"
    assert main(["--dataset", str(dataset), "--results-jsonl", str(out)]) == 0
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 10
    assert all("case_id" in json.loads(line) for line in lines)


def test_main_shard_and_sample(dataset, tmp_path):
    report = tmp_path / "r.json"
    main(["--dataset", str(dataset), "--shard", "1/2", "--report", str(report)])
    assert json.loads(report.read_text())["total"] == 5
    main(["--dataset", str(dataset), "--sample", "4", "--seed", "3", "--report", str(report)])
    assert json.loads(report.read_text())["total"] == 4


def test_main_limit(dataset, tmp_path):
    report = tmp_path / "r.json"
    main(["--dataset", str(dataset), "--limit", "3", "--report", str(report)])
    assert json.loads(report.read_text())["total"] == 3


def test_main_unwritable_report_returns_2(dataset, tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("file, not a directory", encoding="utf-8")
    assert main(["--dataset", str(dataset), "--report", str(blocker / "r.json")]) == 2


def test_main_unwritable_results_file_returns_2(dataset, tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("file", encoding="utf-8")
    assert main(["--dataset", str(dataset), "--results-jsonl", str(blocker / "x.jsonl")]) == 2


# --------------------------------------------------------------------------- #
# CLI: scorer registry and factories
# --------------------------------------------------------------------------- #

def test_scorer_stats_are_copied_into_report_meta(dataset, tmp_path, monkeypatch):
    def scorer(case):
        return True

    scorer.stats = lambda: {"judge_calls": 7}
    monkeypatch.setitem(runner.SCORERS, "with-stats", scorer)
    report = tmp_path / "r.json"
    assert main(["--dataset", str(dataset), "--scorer", "with-stats", "--report", str(report)]) == 0
    assert json.loads(report.read_text())["meta"] == {"judge_calls": 7}


def test_scorer_factory_receives_parsed_args(dataset, monkeypatch):
    seen = {}

    def factory(args):
        seen["threshold"] = args.threshold
        return lambda case: True

    monkeypatch.setitem(runner.SCORER_FACTORIES, "fac", factory)
    assert main(["--dataset", str(dataset), "--scorer", "fac", "--threshold", "0.6"]) == 0
    assert seen["threshold"] == 0.6


def test_scorer_factory_config_error_returns_2(dataset, monkeypatch):
    def factory(args):
        raise ScorerConfigError("not configured")

    monkeypatch.setitem(runner.SCORER_FACTORIES, "broken", factory)
    assert main(["--dataset", str(dataset), "--scorer", "broken"]) == 2


def test_async_scorer_is_detected_and_run(dataset, monkeypatch):
    async def scorer(case):
        return True

    monkeypatch.setitem(runner.SCORERS, "async-ok", scorer)
    assert main(["--dataset", str(dataset), "--scorer", "async-ok"]) == 0


def test_main_retries_flaky_registered_scorer(dataset, monkeypatch):
    calls: dict[str, int] = {}

    async def flaky(case):
        calls[case["id"]] = calls.get(case["id"], 0) + 1
        if calls[case["id"]] == 1:
            raise ConnectionError("blip")
        return True

    monkeypatch.setitem(runner.SCORERS, "flaky", flaky)
    code = main([
        "--dataset", str(dataset), "--scorer", "flaky",
        "--retries", "1", "--retry-delay", "0", "--retry-backoff", "1",
    ])
    assert code == 0 and all(n == 2 for n in calls.values())


def test_main_fail_fast_flag(tmp_path, by_ok):
    rows = make_cases(6)
    rows[1]["ok"] = False
    path = write_jsonl(tmp_path / "d.jsonl", rows)
    report = tmp_path / "r.json"
    code = main([
        "--dataset", str(path), "--scorer", by_ok,
        "--fail-fast", "--threshold", "0.9", "--report", str(report),
    ])
    assert code == 1
    assert json.loads(report.read_text())["total"] == 2