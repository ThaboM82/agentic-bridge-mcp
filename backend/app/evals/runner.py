"""Run a golden dataset against a target and fail CI below a threshold.

Usage: python -m app.evals.runner --dataset ../evals/datasets/golden.jsonl --threshold 0.9
Use --target package.module:function to evaluate the real workflow.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

from app.evals.scorers import score_case


def dry_run_target(case: dict[str, Any]) -> str:
    return case.get("sample_output", "")


def load_cases(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def run(cases: list[dict[str, Any]], target: Callable[[dict[str, Any]], str]) -> float:
    totals: list[float] = []
    for case in cases:
        scores = score_case(case, target(case))
        totals.append(sum(scores.values()) / len(scores))
    return sum(totals) / len(totals) if totals else 0.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--target", default=None)
    args = ap.parse_args(argv)
    target = dry_run_target
    if args.target:
        mod, func = args.target.split(":")
        target = getattr(importlib.import_module(mod), func)
    score = run(load_cases(Path(args.dataset)), target)
    print(f"eval score: {score:.3f} (threshold {args.threshold})")
    return 0 if score >= args.threshold else 1


if __name__ == "__main__":
    sys.exit(main())