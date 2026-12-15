"""Integration tests that call real LLM endpoints.

Skipped unless configured. Environment:

    EVAL_IT_JUDGE_MODEL   model used as the judge (required)
    EVAL_IT_MODEL         model under test (defaults to the judge model)
    EVAL_IT_API_KEY       API key (optional for local servers such as Ollama)
    EVAL_IT_BASE_URL      default https://api.openai.com/v1
    EVAL_IT_MAX_CALLS     hard cap on calls per client (default 60)
    EVAL_IT_TOKEN_PARAM   default "max_tokens" (use "max_completion_tokens" if rejected)
    EVAL_IT_TEMPERATURE   default "0"; set to "none" to omit the parameter

Only synthetic data is sent to the provider. Run with: pytest -m real_llm
"""

import asyncio
import json
import os
import time
import urllib.error
import urllib.request

import pytest

from app.evals import builtin_scorers as bs
from app.evals.llm_metrics import (
    FAITHFULNESS,
    HELPFULNESS,
    RELEVANCE,
    JudgeCache,
    LLMJudge,
    LLMJudgeMetric,
    evaluate_case_async,
)
from app.evals.runner import main

DEFAULT_BASE_URL = "https://api.openai.com/v1"
BASE_URL = os.environ.get("EVAL_IT_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
API_KEY = os.environ.get("EVAL_IT_API_KEY", "")
JUDGE_MODEL = os.environ.get("EVAL_IT_JUDGE_MODEL", "")
MODEL = os.environ.get("EVAL_IT_MODEL", "") or JUDGE_MODEL
MAX_CALLS = int(os.environ.get("EVAL_IT_MAX_CALLS", "60"))
TOKEN_PARAM = os.environ.get("EVAL_IT_TOKEN_PARAM", "max_tokens")
TEMPERATURE = os.environ.get("EVAL_IT_TEMPERATURE", "0")


def _configured() -> bool:
    if not JUDGE_MODEL:
        return False
    return bool(API_KEY) or BASE_URL != DEFAULT_BASE_URL


pytestmark = [
    pytest.mark.real_llm,
    pytest.mark.skipif(
        not _configured(),
        reason="set EVAL_IT_JUDGE_MODEL and EVAL_IT_API_KEY (or EVAL_IT_BASE_URL) to run",
    ),
]


# --------------------------------------------------------------------------- #
# Real client (OpenAI-compatible chat completions, standard library only)
# --------------------------------------------------------------------------- #

class ChatClient:
    """Async client with a hard call cap so a bug can't run up a bill."""

    def __init__(self, model: str, *, max_tokens: int, timeout: float = 60.0) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.calls = 0

    async def complete(self, prompt: str) -> str:
        if self.calls >= MAX_CALLS:
            raise RuntimeError(f"integration call cap reached ({MAX_CALLS})")
        self.calls += 1
        return await asyncio.to_thread(self._post, prompt)

    def _post(self, prompt: str) -> str:
        payload: dict = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            TOKEN_PARAM: self.max_tokens,
        }
        if TEMPERATURE.lower() != "none":
            payload["temperature"] = float(TEMPERATURE)
        headers = {"Content-Type": "application/json"}
        if API_KEY:
            headers["Authorization"] = f"Bearer {API_KEY}"
        request = urllib.request.Request(
            f"{BASE_URL}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read())
                return data["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(2 ** attempt)
                    continue
                detail = exc.read()[:300].decode("utf-8", errors="replace")
                raise RuntimeError(f"HTTP {exc.code} from {self.model}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt < 2:
                    time.sleep(2 ** attempt)
                    continue
                raise ConnectionError(f"cannot reach {BASE_URL}: {exc}") from exc
        raise ConnectionError("unreachable")  # pragma: no cover


@pytest.fixture(scope="module")
def judge_client() -> ChatClient:
    return ChatClient(JUDGE_MODEL, max_tokens=300)


@pytest.fixture(scope="module")
def model_client() -> ChatClient:
    return ChatClient(MODEL, max_tokens=80)


@pytest.fixture(autouse=True)
def clean_hooks():
    bs.reset_hooks()
    yield
    bs.reset_hooks()


async def judged(client, rubric, case, output, **kwargs):
    judge = LLMJudge(client, model_id=JUDGE_MODEL, timeout=90, **kwargs)
    return await judge.score(rubric, case, output)


QUESTION = {"id": "q", "input": "What is the capital of France?"}


# --------------------------------------------------------------------------- #
# Judge quality: the judge must separate clearly good from clearly bad answers
# --------------------------------------------------------------------------- #

def test_relevance_separates_on_topic_from_off_topic(judge_client):
    async def go():
        good = await judged(judge_client, RELEVANCE, QUESTION, "The capital of France is Paris.")
        bad = await judged(
            judge_client, RELEVANCE, QUESTION,
            "Bananas are rich in potassium and grow in tropical climates.",
        )
        return good, bad

    good, bad = asyncio.run(go())
    assert good.score >= 0.7, good.reason
    assert bad.score <= 0.5, bad.reason
    assert good.score - bad.score >= 0.3


def test_faithfulness_penalizes_claims_that_contradict_sources(judge_client):
    case = {
        "id": "f",
        "input": "Where is the Eiffel Tower and when was it finished?",
        "sources": ["The Eiffel Tower is in Paris, France. Construction finished in 1889."],
    }

    async def go():
        faithful = await judged(
            judge_client, FAITHFULNESS, case, "It is in Paris and was finished in 1889."
        )
        wrong = await judged(
            judge_client, FAITHFULNESS, case, "It is in Berlin and was finished in 1950."
        )
        return faithful, wrong

    faithful, wrong = asyncio.run(go())
    assert faithful.score >= 0.7, faithful.reason
    assert wrong.score <= 0.5, wrong.reason
    assert faithful.score - wrong.score >= 0.3


def test_helpfulness_uses_the_one_to_five_scale(judge_client):
    async def go():
        good = await judged(judge_client, HELPFULNESS, QUESTION, "Paris is the capital of France.")
        bad = await judged(judge_client, HELPFULNESS, QUESTION, "I don't know and won't say.")
        return good, bad

    good, bad = asyncio.run(go())
    assert 0.0 <= bad.score <= good.score <= 1.0
    assert good.score > bad.score


def test_identical_judgements_are_served_from_cache(judge_client):
    async def go():
        judge = LLMJudge(judge_client, model_id=JUDGE_MODEL, cache=JudgeCache())
        first = await judge.score(RELEVANCE, QUESTION, "Paris.")
        second = await judge.score(RELEVANCE, QUESTION, "Paris.")
        return judge, first, second

    judge, first, second = asyncio.run(go())
    assert judge.calls == 1 and judge.cache_hits == 1
    assert second.cached is True and second.score == first.score


# --------------------------------------------------------------------------- #
# Combined with the real guardrails (nothing is patched here)
# --------------------------------------------------------------------------- #

def test_case_evaluation_combines_real_guardrails_and_real_judge(judge_client):
    case = {
        "id": "combo",
        "input": "Where is the Eiffel Tower?",
        "sources": ["The Eiffel Tower is in Paris, France."],
        "expected_contains": ["Paris"],
        "judges": ["relevance", "faithfulness"],
    }

    async def go():
        judge = LLMJudge(judge_client, model_id=JUDGE_MODEL, timeout=90)
        metrics = [LLMJudgeMetric(RELEVANCE, judge), LLMJudgeMetric(FAITHFULNESS, judge)]
        return await evaluate_case_async(case, "The Eiffel Tower is in Paris.", metrics)

    result = asyncio.run(go())
    assert {"contains", "grounded", "safe", "relevance", "faithfulness"} <= set(result.scores)
    assert result.scores["contains"] == 1.0
    assert result.scores["relevance"] >= 0.7 and result.scores["faithfulness"] >= 0.7
    assert all(0.0 <= v <= 1.0 for v in result.scores.values())
    assert 0.0 <= result.aggregate <= 1.0


# --------------------------------------------------------------------------- #
# Whole pipeline through the CLI: real model under test + real judge
# --------------------------------------------------------------------------- #

def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_live_pipeline_end_to_end(tmp_path, judge_client, model_client):
    rows = [
        {"id": "capital", "input": "What is the capital of France? Answer in one word.",
         "expected_contains": ["Paris"]},
        {"id": "sum", "input": "What is 2+2? Answer with just the number.",
         "expected_contains": ["4"]},
        {"id": "gold", "input": "What is the chemical symbol for gold? Answer with just the symbol.",
         "expected_contains": ["Au"]},
    ]
    dataset = _write_jsonl(tmp_path / "live.jsonl", rows)
    report = tmp_path / "report.json"

    async def call_model(case):
        return await model_client.complete(case["input"])

    bs.set_judge_client_factory(lambda settings: judge_client)
    bs.set_model_caller(call_model)

    model_calls_before = model_client.calls
    code = main([
        "--dataset", str(dataset), "--scorer", "judged", "--live",
        "--judge", "relevance", "--judge-model", JUDGE_MODEL,
        "--judge-concurrency", "2", "--judge-rps", "2", "--judge-timeout", "90",
        "--concurrency", "2", "--timeout", "240",
        "--retries", "1", "--retry-delay", "2",
        "--pass-score", "0.7", "--threshold", "0.66",
        "--report", str(report),
    ])

    data = json.loads(report.read_text(encoding="utf-8"))
    assert code == 0, data  # at least 2 of 3 easy questions pass
    assert data["total"] == 3
    assert model_client.calls - model_calls_before >= 3
    for case in data["cases"]:
        scores = case["details"]["scores"]
        assert {"contains", "grounded", "safe", "relevance"} <= set(scores)
    assert 3 <= data["meta"]["judge_calls"] <= 6
    assert data["meta"]["judge_model"] == JUDGE_MODEL


def test_judge_cache_file_makes_the_second_run_free(tmp_path, judge_client):
    rows = [
        {"id": "a", "input": "What is the capital of France?", "output": "Paris."},
        {"id": "b", "input": "What is 2+2?", "output": "The answer is 4."},
    ]
    dataset = _write_jsonl(tmp_path / "recorded.jsonl", rows)
    cache = tmp_path / "judge_cache.jsonl"
    bs.set_judge_client_factory(lambda settings: judge_client)

    def run(report_name):
        report = tmp_path / report_name
        code = main([
            "--dataset", str(dataset), "--scorer", "judged",
            "--judge", "relevance", "--judge-model", JUDGE_MODEL,
            "--judge-cache", str(cache), "--judge-timeout", "90",
            "--pass-score", "0.7", "--timeout", "240",
            "--report", str(report),
        ])
        return code, json.loads(report.read_text(encoding="utf-8"))

    code1, first = run("first.json")
    code2, second = run("second.json")

    assert code1 == 0 and code2 == 0
    assert first["meta"]["judge_calls"] == 2
    assert second["meta"]["judge_calls"] == 0
    assert second["meta"]["judge_cache_hits"] == 2
    scores_1 = [c["details"]["scores"]["relevance"] for c in first["cases"]]
    scores_2 = [c["details"]["scores"]["relevance"] for c in second["cases"]]
    assert scores_1 == scores_2
