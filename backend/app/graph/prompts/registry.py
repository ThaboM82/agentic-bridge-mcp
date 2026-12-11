"""Central lookup for versioned prompts.

Each prompt module registers a loader that returns a PromptRecord. Loaders
import lazily, so importing the registry never pulls in every prompt module.
Only the current version of each prompt exists in code; older versions are
recovered from git history and recorded in prompts/CHANGELOG.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


class PromptNotFoundError(KeyError):
    """Raised when no prompt is registered under the requested name."""


class PromptVersionError(ValueError):
    """Raised when the requested version is not the current version."""


@dataclass(frozen=True)
class PromptRecord:
    name: str
    version: str
    hash: str
    system: str
    human: str
    metadata: dict[str, Any] = field(default_factory=dict)


_LOADERS: dict[str, Callable[[], PromptRecord]] = {}


def register(name: str, loader: Callable[[], PromptRecord]) -> None:
    _LOADERS[name] = loader


def _load_review() -> PromptRecord:
    from app.graph.prompts import review as module

    return PromptRecord(
        name="workflow_review",
        version=module.REVIEW_PROMPT_VERSION,
        hash=module.REVIEW_PROMPT_HASH,
        system=module.REVIEW_SYSTEM_PROMPT,
        human=module.REVIEW_HUMAN_PROMPT,
        metadata=module.get_review_prompt_metadata(),
    )


register("workflow_review", _load_review)


def get_prompt(name: str, version: str | None = None) -> PromptRecord:
    try:
        record = _LOADERS[name]()
    except KeyError:
        raise PromptNotFoundError(f"Unknown prompt: {name}") from None
    if version is not None and version != record.version:
        raise PromptVersionError(
            f"{name} is at {record.version}; version {version} is not loaded. "
            "Check prompts/CHANGELOG.md and git history."
        )
    return record


def list_prompts() -> list[PromptRecord]:
    return [loader() for _, loader in sorted(_LOADERS.items())]


def trace_attributes(record: PromptRecord) -> dict[str, str]:
    """Non-sensitive attributes for spans and audit logs."""
    return {
        "prompt.name": record.name,
        "prompt.version": record.version,
        "prompt.hash": record.hash,
    }


if __name__ == "__main__":
    for rec in list_prompts():
        print(f"{rec.name}  {rec.version}  {rec.hash}")