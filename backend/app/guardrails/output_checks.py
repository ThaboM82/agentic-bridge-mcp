"""Block model output that leaks secrets or PII before it is published."""
from __future__ import annotations

from app.guardrails.input_checks import GuardResult
from app.observability.redaction import redact_text


def check_output(text: str, max_chars: int = 50000) -> GuardResult:
    reasons: list[str] = []
    if len(text) > max_chars:
        reasons.append("output_too_long")
    if redact_text(text) != text:
        reasons.append("sensitive_data_in_output")
    return GuardResult(allowed=not reasons, reasons=reasons)