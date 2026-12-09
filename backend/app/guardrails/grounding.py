"""Lexical groundedness check: flag output sentences unsupported by sources."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_WORD = re.compile(r"[a-z0-9]{4,}")


@dataclass
class GroundingResult:
    score: float
    unsupported: list[str] = field(default_factory=list)


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def check_grounding(output: str, sources: list[str], min_overlap: float = 0.5) -> GroundingResult:
    source_tokens = set().union(*(_tokens(s) for s in sources)) if sources else set()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", output) if s.strip()]
    unsupported: list[str] = []
    for sentence in sentences:
        toks = _tokens(sentence)
        if toks and len(toks & source_tokens) / len(toks) < min_overlap:
            unsupported.append(sentence)
    score = 1.0 if not sentences else 1 - len(unsupported) / len(sentences)
    return GroundingResult(score=score, unsupported=unsupported)