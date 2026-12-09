from pathlib import Path

from app.evals.runner import load_cases, main

DATASET = Path(__file__).resolve().parents[3] / "evals" / "datasets" / "golden.jsonl"


def test_golden_dataset_loads():
    assert len(load_cases(DATASET)) >= 3


def test_dry_run_passes_threshold():
    assert main(["--dataset", str(DATASET), "--threshold", "0.9"]) == 0