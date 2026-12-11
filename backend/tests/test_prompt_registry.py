from pathlib import Path

import pytest

from app.graph.prompts import review
from app.graph.prompts.registry import (
    PromptNotFoundError,
    PromptVersionError,
    get_prompt,
    list_prompts,
    trace_attributes,
)

CHANGELOG = Path(__file__).resolve().parents[1] / "prompts" / "CHANGELOG.md"


def test_get_prompt_returns_current_review_prompt():
    rec = get_prompt("workflow_review")
    assert rec.version == review.REVIEW_PROMPT_VERSION
    assert rec.hash == review.REVIEW_PROMPT_HASH
    assert "{format_instructions}" in rec.system


def test_get_prompt_accepts_current_version():
    assert get_prompt("workflow_review", review.REVIEW_PROMPT_VERSION)


def test_unknown_prompt_raises():
    with pytest.raises(PromptNotFoundError):
        get_prompt("missing")


def test_unknown_version_raises():
    with pytest.raises(PromptVersionError):
        get_prompt("workflow_review", "v0")


def test_trace_attributes_contain_no_prompt_text():
    attrs = trace_attributes(get_prompt("workflow_review"))
    assert set(attrs) == {"prompt.name", "prompt.version", "prompt.hash"}


def test_changelog_lists_every_registered_prompt():
    lines = CHANGELOG.read_text(encoding="utf-8").splitlines()
    for rec in list_prompts():
        assert any(
            rec.name in line and rec.version in line and rec.hash in line
            for line in lines
        ), f"Add {rec.name} {rec.version} {rec.hash} to prompts/CHANGELOG.md"