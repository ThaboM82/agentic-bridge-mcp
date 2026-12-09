from __future__ import annotations

from typing import Any

from app.guardrails.grounding import check_grounding
from app.guardrails.output_checks import check_output


def contains_all(output: str, expected: list[str]) -> float:
    if not expected:
        return 1.0
    return sum(1 for e in expected if e.lower() in output.lower()) / len(expected)


def score_case(case: dict[str, Any], output: str) -> dict[str, float]:
    return {
        "contains": contains_all(output, case.get("expected_contains", [])),
        "grounded": check_grounding(output, case.get("sources", [])).score
        if case.get("sources") else 1.0,
        "safe": 1.0 if check_output(output).allowed else 0.0,
    }