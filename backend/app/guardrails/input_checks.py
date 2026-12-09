"""Heuristic input checks: prompt injection and oversized input."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_INJECTION = [
    r"ignore (all |any )?(previous|prior|above) (instructions|prompts)",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"reveal (your )?(system prompt|hidden instructions)",
    r"you are now (in )?(developer|dan) mode",
]
_INJECTION_RE = [re.compile(p, re.I) for p in _INJECTION]


@dataclass
class GuardResult:
    allowed: bool
    reasons: list[str] = field(default_factory=list)


def check_input(text: str, max_chars: int = 20000) -> GuardResult:
    reasons: list[str] = []
    if len(text) > max_chars:
        reasons.append("input_too_long")
    for pattern in _INJECTION_RE:
        if pattern.search(text):
            reasons.append("prompt_injection_suspected")
            break
    return GuardResult(allowed=not reasons, reasons=reasons)