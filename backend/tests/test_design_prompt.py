"""
Comprehensive tests for design-analysis prompt construction.


These tests cover prompt versioning, message structure, requirement and design
context inclusion, format instructions, whitespace validation, content
normalization, prompt determinism, and credential-leak prevention.

The prompt builder returns a LangChain prompt template, so tests render it
before checking its text. A plain string result is also supported.
"""


from __future__ import annotations


import re
import sys


import pytest


from app.graph.prompts.design import (
    DESIGN_ANALYSIS_PROMPT_VERSION,
    build_design_analysis_messages,
    build_design_analysis_prompt,
)


CREDENTIAL_PATTERNS = (
    r"postgresql(\+\w+)?://",
    r"redis://",
    r"api[_-]?key\s*[=:]",
    r"bearer\s+[a-z0-9\-_\.]{10,}",
    r"sk-[a-z0-9]{10,}",
    r"password\s*[=:]",
    r"authorization\s*:",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _message_text(messages) -> str:
    """Join the text content of all messages."""
    return "\n".join(str(message.content) for message in messages)


def _render(prompt, **variables) -> str:
    """Render a template or string prompt into plain text."""
    if isinstance(prompt, str):
        return prompt

    names = set(getattr(prompt, "input_variables", None) or [])
    missing = names - set(variables)

    if missing:
        pytest.fail(
            f"Prompt template has unexpected input variables: {sorted(missing)}"
        )

    values = {
        key: ("" if value is None else value)
        for key, value in variables.items()
        if key in names
    }

    if hasattr(prompt, "format_messages"):
        return _message_text(prompt.format_messages(**values))

    return str(prompt)


def _build_and_render(
    requirements,
    design_context,
    format_instructions,
) -> str:
    prompt = build_design_analysis_prompt(
        requirements=requirements,
        design_context=design_context,
        format_instructions=format_instructions,
    )

    return _render(
        prompt,
        requirements=requirements,
        design_context=design_context,
        format_instructions=format_instructions,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def requirements() -> str:
    return "Build a dashboard."


@pytest.fixture
def design_context() -> str:
    return "Use the design system card component."


@pytest.fixture
def format_instructions() -> str:
    return "Return JSON."


# ---------------------------------------------------------------------------
# Prompt version
# ---------------------------------------------------------------------------


def test_prompt_version_is_set():
    assert isinstance(DESIGN_ANALYSIS_PROMPT_VERSION, str)
    assert re.fullmatch(r"v\d+", DESIGN_ANALYSIS_PROMPT_VERSION)


def test_prompt_version_is_stable():
    assert isinstance(DESIGN_ANALYSIS_PROMPT_VERSION, str)
    assert DESIGN_ANALYSIS_PROMPT_VERSION != ""


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def test_build_design_analysis_prompt():
    prompt = build_design_analysis_prompt(
        requirements="Build a dashboard.",
        design_context="Use the design system card component.",
        format_instructions="Return JSON.",
    )

    assert prompt is not None


def test_build_design_analysis_prompt_returns_renderable_prompt(
    requirements: str,
    design_context: str,
    format_instructions: str,
):
    prompt = build_design_analysis_prompt(
        requirements=requirements,
        design_context=design_context,
        format_instructions=format_instructions,
    )

    assert isinstance(prompt, str) or hasattr(prompt, "format_messages")

    rendered = _render(
        prompt,
        requirements=requirements,
        design_context=design_context,
        format_instructions=format_instructions,
    )

    assert isinstance(rendered, str)
    assert rendered.strip()


def test_prompt_includes_requirements(
    requirements: str,
    design_context: str,
    format_instructions: str,
):
    rendered = _build_and_render(
        requirements,
        design_context,
        format_instructions,
    )

    assert requirements in rendered


def test_prompt_includes_design_context(
    requirements: str,
    design_context: str,
    format_instructions: str,
):
    rendered = _build_and_render(
        requirements,
        design_context,
        format_instructions,
    )

    assert design_context in rendered


def test_prompt_includes_format_instructions(
    requirements: str,
    design_context: str,
    format_instructions: str,
):
    rendered = _build_and_render(
        requirements,
        design_context,
        format_instructions,
    )

    assert format_instructions in rendered


def test_prompt_is_deterministic(
    requirements: str,
    design_context: str,
    format_instructions: str,
):
    first = _build_and_render(
        requirements,
        design_context,
        format_instructions,
    )
    second = _build_and_render(
        requirements,
        design_context,
        format_instructions,
    )

    assert first == second


def test_prompt_accepts_padded_inputs(
    requirements: str,
    design_context: str,
    format_instructions: str,
):
    prompt = build_design_analysis_prompt(
        requirements=f"  {requirements}  ",
        design_context=f"  {design_context}  ",
        format_instructions=f"  {format_instructions}  ",
    )

    rendered = _render(
        prompt,
        requirements=requirements,
        design_context=design_context,
        format_instructions=format_instructions,
    )

    assert requirements in rendered
    assert design_context in rendered
    assert format_instructions in rendered


# ---------------------------------------------------------------------------
# Message construction
# ---------------------------------------------------------------------------


def test_build_design_analysis_messages():
    messages = build_design_analysis_messages(
        requirements="Build a dashboard.",
        design_context="Use accessible components.",
        format_instructions="Return JSON.",
    )

    assert len(messages) == 2
    assert "Build a dashboard." in messages[1].content
    assert "Use accessible components." in messages[1].content


def test_messages_have_system_and_user_roles(
    requirements: str,
    design_context: str,
    format_instructions: str,
):
    messages = build_design_analysis_messages(
        requirements=requirements,
        design_context=design_context,
        format_instructions=format_instructions,
    )

    assert messages[0].type == "system"
    assert messages[1].type == "human"


def test_system_message_contains_design_instructions(
    requirements: str,
    design_context: str,
    format_instructions: str,
):
    messages = build_design_analysis_messages(
        requirements=requirements,
        design_context=design_context,
        format_instructions=format_instructions,
    )

    assert messages[0].content
    assert "design" in messages[0].content.lower()


def test_user_message_contains_requirements_and_design_context(
    requirements: str,
    design_context: str,
    format_instructions: str,
):
    messages = build_design_analysis_messages(
        requirements=requirements,
        design_context=design_context,
        format_instructions=format_instructions,
    )

    user_content = messages[1].content

    assert requirements in user_content
    assert design_context in user_content


def test_messages_include_format_instructions(
    requirements: str,
    design_context: str,
    format_instructions: str,
):
    messages = build_design_analysis_messages(
        requirements=requirements,
        design_context=design_context,
        format_instructions=format_instructions,
    )

    assert format_instructions in _message_text(messages)


def test_messages_are_deterministic(
    requirements: str,
    design_context: str,
    format_instructions: str,
):
    first_messages = build_design_analysis_messages(
        requirements=requirements,
        design_context=design_context,
        format_instructions=format_instructions,
    )
    second_messages = build_design_analysis_messages(
        requirements=requirements,
        design_context=design_context,
        format_instructions=format_instructions,
    )

    assert [m.content for m in first_messages] == [
        m.content for m in second_messages
    ]


def test_messages_normalize_whitespace(
    requirements: str,
    design_context: str,
    format_instructions: str,
):
    padded = build_design_analysis_messages(
        requirements=f"  {requirements}  ",
        design_context=f"  {design_context}  ",
        format_instructions=f"  {format_instructions}  ",
    )
    clean = build_design_analysis_messages(
        requirements=requirements,
        design_context=design_context,
        format_instructions=format_instructions,
    )

    text = _message_text(padded)

    assert requirements in text
    assert design_context in text
    assert format_instructions in text
    assert [m.content for m in padded] == [m.content for m in clean]


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_missing_requirements_are_rejected():
    with pytest.raises(ValueError):
        build_design_analysis_prompt(
            requirements="   ",
            design_context="Context",
            format_instructions="Return JSON.",
        )


def test_missing_format_instructions_are_rejected():
    with pytest.raises(ValueError):
        build_design_analysis_prompt(
            requirements="Build a dashboard.",
            design_context="Context",
            format_instructions="   ",
        )


@pytest.mark.parametrize(
    "invalid_requirements",
    ["", "   ", "\n", "\t", None],
)
def test_prompt_rejects_invalid_requirements(invalid_requirements):
    with pytest.raises(ValueError):
        build_design_analysis_prompt(
            requirements=invalid_requirements,
            design_context="Context",
            format_instructions="Return JSON.",
        )


@pytest.mark.parametrize(
    "invalid_format_instructions",
    ["", "   ", "\n", "\t", None],
)
def test_prompt_rejects_invalid_format_instructions(
    invalid_format_instructions,
):
    with pytest.raises(ValueError):
        build_design_analysis_prompt(
            requirements="Build a dashboard.",
            design_context="Context",
            format_instructions=invalid_format_instructions,
        )


@pytest.mark.parametrize(
    "invalid_requirements",
    ["", "   ", None],
)
def test_messages_reject_invalid_requirements(invalid_requirements):
    with pytest.raises(ValueError):
        build_design_analysis_messages(
            requirements=invalid_requirements,
            design_context="Context",
            format_instructions="Return JSON.",
        )


@pytest.mark.parametrize(
    "invalid_format_instructions",
    ["", "   ", None],
)
def test_messages_reject_invalid_format_instructions(
    invalid_format_instructions,
):
    with pytest.raises(ValueError):
        build_design_analysis_messages(
            requirements="Build a dashboard.",
            design_context="Context",
            format_instructions=invalid_format_instructions,
        )


# ---------------------------------------------------------------------------
# Optional design context
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("empty_context", ["", None])
def test_prompt_allows_empty_design_context(
    requirements: str,
    format_instructions: str,
    empty_context,
):
    rendered = _build_and_render(
        requirements,
        empty_context,
        format_instructions,
    )

    assert requirements in rendered
    assert format_instructions in rendered


@pytest.mark.parametrize("empty_context", ["", None])
def test_messages_allow_empty_design_context(
    requirements: str,
    format_instructions: str,
    empty_context,
):
    messages = build_design_analysis_messages(
        requirements=requirements,
        design_context=empty_context,
        format_instructions=format_instructions,
    )

    assert len(messages) == 2
    assert requirements in messages[1].content


# ---------------------------------------------------------------------------
# Security and prompt hygiene
# ---------------------------------------------------------------------------


def test_prompt_does_not_contain_credentials(
    requirements: str,
    design_context: str,
    format_instructions: str,
):
    rendered = _build_and_render(
        requirements,
        design_context,
        format_instructions,
    ).lower()

    for pattern in CREDENTIAL_PATTERNS:
        assert re.search(pattern, rendered) is None, pattern


def test_messages_do_not_contain_credentials(
    requirements: str,
    design_context: str,
    format_instructions: str,
):
    messages = build_design_analysis_messages(
        requirements=requirements,
        design_context=design_context,
        format_instructions=format_instructions,
    )

    text = _message_text(messages).lower()

    for pattern in CREDENTIAL_PATTERNS:
        assert re.search(pattern, text) is None, pattern


# ---------------------------------------------------------------------------
# Convenience runner
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))