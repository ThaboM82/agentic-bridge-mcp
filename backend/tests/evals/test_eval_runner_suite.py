import json
from pathlib import Path

import pytest

from app.evals.runner import load_cases, main

DATASET = (
    Path(__file__).resolve().parents[3] / "evals" / "datasets" / "golden.jsonl"
)


@pytest.fixture(scope="module")
def dataset_lines() -> list[str]:
    return [
        line
        for line in DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# --- dataset sanity ---------------------------------------------------------

def test_golden_dataset_file_exists():
    assert DATASET.is_file(), f"Missing golden dataset: {DATASET}"


def test_golden_dataset_lines_are_valid_json(dataset_lines):
    assert dataset_lines, "golden.jsonl is empty"
    for number, line in enumerate(dataset_lines, start=1):
        try:
            json.loads(line)
        except json.JSONDecodeError as exc:
            pytest.fail(f"Line {number} is not valid JSON: {exc}")


# --- load_cases -------------------------------------------------------------

def test_golden_dataset_loads():
    assert len(load_cases(DATASET)) >= 3


def test_load_cases_count_matches_non_blank_lines(dataset_lines):
    assert len(load_cases(DATASET)) == len(dataset_lines)


def test_load_cases_accepts_str_path():
    assert len(load_cases(str(DATASET))) == len(load_cases(DATASET))


def test_load_cases_is_repeatable():
    first = load_cases(DATASET)
    second = load_cases(DATASET)
    assert len(first) == len(second)


def test_load_cases_ignores_blank_lines(tmp_path, dataset_lines):
    padded = tmp_path / "padded.jsonl"
    padded.write_text(
        "\n\n".join(dataset_lines) + "\n\n", encoding="utf-8"
    )
    assert len(load_cases(padded)) == len(dataset_lines)


def test_load_cases_missing_file_raises(tmp_path):
    with pytest.raises(OSError):
        load_cases(tmp_path / "does_not_exist.jsonl")


# --- main / dry run ---------------------------------------------------------

def test_dry_run_passes_threshold():
    assert main(["--dataset", str(DATASET), "--threshold", "0.9"]) == 0


def test_main_returns_int():
    result = main(["--dataset", str(DATASET), "--threshold", "0.9"])
    assert isinstance(result, int)


@pytest.mark.parametrize("threshold", ["0.0", "0.5", "0.9"])
def test_dry_run_passes_at_various_thresholds(threshold):
    assert main(["--dataset", str(DATASET), "--threshold", threshold]) == 0


def test_main_with_missing_dataset_does_not_succeed(tmp_path):
    missing = tmp_path / "nope.jsonl"
    try:
        code = main(["--dataset", str(missing), "--threshold", "0.9"])
    except (OSError, SystemExit) as exc:
        code = getattr(exc, "code", 1) or 1
    assert code != 0