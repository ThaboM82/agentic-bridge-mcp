"""LangGraph requirements-extraction node.


Extracts structured, actionable requirements from the normalized source
brief using the configured language-model provider. Output is strictly
validated before it enters workflow state.
"""


from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any, Final

from pydantic import ValidationError as PydanticValidationError

from app.core.enums import JobStatus, WorkflowStep
from app.core.exceptions import (
    ExternalProviderError,
    ProviderTimeoutError,
    WorkflowStateError,
)
from app.graph.prompts.requirements import (
    REQUIREMENTS_EXTRACTION_PROMPT_VERSION,
    RequirementsExtractionOutputSchema,
    build_requirements_extraction_messages,
)
from app.services import llm_service as llm_service_module


logger = logging.getLogger(
    "agentic_bridge.graph.nodes.requirements",
)


MAX_BRIEF_LENGTH: Final[int] = 20_000
MAX_REQUIREMENTS: Final[int] = 100
MAX_REQUIREMENT_CHARS: Final[int] = 500
MAX_ASSUMPTIONS: Final[int] = 50
MAX_MISSING_INFORMATION_ITEMS: Final[int] = 50
MAX_METADATA_TEXT_CHARS: Final[int] = 1_000
MIN_CONFIDENCE: Final[float] = 0.5


REQUIREMENTS_FORMAT_INSTRUCTIONS: Final[str] = (
    "Return valid JSON only that matches the "
    "RequirementsExtractionOutputSchema."
)


def _utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def _build_brief_text(
    raw_brief_text: Any,
) -> str:
    """Validate and bound the source brief text."""
    if raw_brief_text is None:
        raise WorkflowStateError(
            "Requirements extraction cannot continue without a source brief."
        )

    if not isinstance(raw_brief_text, str):
        raise WorkflowStateError(
            "Requirements extraction requires string brief text."
        )

    normalized_brief = raw_brief_text.strip()

    if not normalized_brief:
        raise WorkflowStateError(
            "Requirements extraction cannot continue without a source brief."
        )

    if len(normalized_brief) > MAX_BRIEF_LENGTH:
        raise WorkflowStateError(
            "Requirements extraction brief text exceeds the maximum "
            f"supported size of {MAX_BRIEF_LENGTH} characters."
        )

    return normalized_brief


def _extract_text(value: Any) -> str | None:
    """Extract JSON text from a provider response-like object."""
    if isinstance(value, str):
        return value

    for attribute in ("content", "text", "output_text"):
        candidate = getattr(value, attribute, None)

        if isinstance(candidate, str):
            return candidate

    return None


def _coerce_structured_output(
    output: Any,
) -> RequirementsExtractionOutputSchema:
    """Normalize common structured-output shapes before strict validation."""
    if isinstance(output, RequirementsExtractionOutputSchema):
        return output

    if isinstance(output, dict):
        return RequirementsExtractionOutputSchema.model_validate(output)

    text = _extract_text(output)

    if text is None:
        raise TypeError(
            "Structured output is not a supported response type."
        )

    normalized_text = text.strip()

    if not normalized_text:
        raise ValueError(
            "Structured output is empty."
        )

    try:
        parsed = json.loads(normalized_text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "Structured output is not valid JSON."
        ) from exc

    if not isinstance(parsed, dict):
        raise TypeError(
            "Structured output must be a JSON object."
        )

    return RequirementsExtractionOutputSchema.model_validate(parsed)


def _normalize_requirement(
    requirement: Any,
) -> str | None:
    """Normalize and bound a single extracted requirement."""
    if not isinstance(requirement, str):
        return None

    normalized_requirement = requirement.strip()

    if not normalized_requirement:
        return None

    return normalized_requirement[:MAX_REQUIREMENT_CHARS]


def _normalize_text_collection(
    values: Any,
    maximum_items: int,
    maximum_characters: int,
) -> list[str]:
    """Normalize and bound a collection of text values."""
    if not isinstance(values, list):
        return []

    normalized_values: list[str] = []
    seen_values: set[str] = set()

    for value in values:
        if not isinstance(value, str):
            continue

        normalized_value = " ".join(value.split())

        if not normalized_value:
            continue

        bounded_value = normalized_value[:maximum_characters]
        value_key = bounded_value.lower()

        if value_key in seen_values:
            continue

        seen_values.add(value_key)
        normalized_values.append(bounded_value)

        if len(normalized_values) >= maximum_items:
            break

    return normalized_values


def _base_result(
    state: dict[str, Any],
) -> dict[str, Any]:
    """Build the shared result envelope for requirements extraction."""
    return {
        "current_step": WorkflowStep.REQUIREMENTS,
        "previous_step": state.get("current_step"),
        "execution_id": state.get("execution_id"),
        "brief_id": state.get("brief_id"),
        "tenant_id": state.get("tenant_id"),
        "user_id": state.get("user_id"),
        "requirements": [],
        "extracted_requirements": [],
        "assumptions": [],
        "missing_information": [],
        "confidence": None,
        "requirements_status": JobStatus.FAILED,
        "requirements_prompt_version": (
            REQUIREMENTS_EXTRACTION_PROMPT_VERSION
        ),
        "requirements_finalized": False,
        "current_error": None,
        "error_code": None,
        "error_step": None,
        "error_occurred_at": None,
        "recoverable_error": False,
        "recovery_history": list(
            state.get("recovery_history", []),
        ),
        "execution_logs": list(
            state.get("execution_logs", []),
        ),
    }


def _failure_result(
    state: dict[str, Any],
    *,
    message: str,
    error_code: str,
    recoverable: bool,
) -> dict[str, Any]:
    """Build a safe failure result for requirements extraction."""
    result = _base_result(state)

    result["requirements_status"] = JobStatus.FAILED
    result["current_error"] = message
    result["error_code"] = error_code
    result["error_step"] = WorkflowStep.REQUIREMENTS
    result["error_occurred_at"] = _utc_now_iso()
    result["recoverable_error"] = recoverable

    result["recovery_history"].append(
        {
            "step": WorkflowStep.REQUIREMENTS.value,
            "error_code": error_code,
            "recoverable": recoverable,
        },
    )

    result["execution_logs"].append(
        f"ERROR {message}",
    )

    return result


def _success_result(
    state: dict[str, Any],
    output: RequirementsExtractionOutputSchema,
) -> dict[str, Any]:
    """Build a successful requirements-extraction result."""
    result = _base_result(state)

    normalized_requirements: list[str] = []
    seen_requirements: set[str] = set()

    for requirement in output.requirements:
        normalized_requirement = _normalize_requirement(requirement)

        if normalized_requirement is None:
            continue

        requirement_key = normalized_requirement.lower()

        if requirement_key in seen_requirements:
            continue

        seen_requirements.add(requirement_key)
        normalized_requirements.append(normalized_requirement)

        if len(normalized_requirements) >= MAX_REQUIREMENTS:
            break

    assumptions = _normalize_text_collection(
        output.assumptions,
        MAX_ASSUMPTIONS,
        MAX_METADATA_TEXT_CHARS,
    )

    missing_information = _normalize_text_collection(
        output.missing_information,
        MAX_MISSING_INFORMATION_ITEMS,
        MAX_METADATA_TEXT_CHARS,
    )

    result["requirements_status"] = JobStatus.COMPLETED
    result["requirements"] = normalized_requirements
    result["extracted_requirements"] = normalized_requirements
    result["assumptions"] = assumptions
    result["missing_information"] = missing_information
    result["confidence"] = output.confidence
    result["requirements_finalized"] = True
    result["current_error"] = None
    result["error_code"] = None
    result["error_step"] = None
    result["error_occurred_at"] = None
    result["recoverable_error"] = False

    result["execution_logs"].append(
        (
            "INFO Requirements extraction completed with "
            f"{len(normalized_requirements)} requirements."
        ),
    )

    return result


async def requirements_node(
    state: dict[str, Any],
) -> dict[str, Any]:
    """Extract validated requirements from the source brief."""
    try:
        brief_text = _build_brief_text(
            state.get("raw_brief_text"),
        )
    except WorkflowStateError:
        return _failure_result(
            state,
            message=(
                "Requirements extraction cannot continue "
                "without a source brief."
            ),
            error_code="requirements_missing_brief",
            recoverable=False,
        )

    try:
        messages = build_requirements_extraction_messages(
            brief_text=brief_text,
            format_instructions=(
                REQUIREMENTS_FORMAT_INSTRUCTIONS
            ),
        )
    except WorkflowStateError:
        return _failure_result(
            state,
            message=(
                "Requirements extraction could not build "
                "a valid prompt."
            ),
            error_code="requirements_prompt_invalid",
            recoverable=False,
        )

    try:
        llm_service = llm_service_module.LLMService()
        raw_output = await llm_service.generate_structured(
            messages,
            schema=RequirementsExtractionOutputSchema,
        )
        output = _coerce_structured_output(raw_output)

    except ProviderTimeoutError:
        return _failure_result(
            state,
            message=(
                "Requirements extraction timed out while "
                "contacting the language-model provider."
            ),
            error_code="requirements_provider_timeout",
            recoverable=True,
        )

    except ExternalProviderError:
        return _failure_result(
            state,
            message=(
                "Requirements extraction failed while "
                "contacting the language-model provider."
            ),
            error_code="requirements_provider_failure",
            recoverable=True,
        )

    except (PydanticValidationError, ValueError, TypeError, json.JSONDecodeError):
        logger.exception(
            "requirements_invalid_model_output",
        )

        return _failure_result(
            state,
            message=(
                "Requirements extraction received invalid "
                "structured model output."
            ),
            error_code="requirements_invalid_model_output",
            recoverable=False,
        )

    except Exception:
        logger.exception(
            "requirements_extraction_failed",
        )

        return _failure_result(
            state,
            message=(
                "Requirements extraction failed unexpectedly."
            ),
            error_code="requirements_unexpected_error",
            recoverable=False,
        )

    if not output.requirements:
        return _failure_result(
            state,
            message=(
                "Requirements extraction did not produce "
                "any actionable requirements."
            ),
            error_code="requirements_empty",
            recoverable=False,
        )

    if output.confidence < MIN_CONFIDENCE:
        return _failure_result(
            state,
            message=(
                "Requirements extraction confidence is too low "
                "to continue."
            ),
            error_code="requirements_low_confidence",
            recoverable=False,
        )

    return _success_result(
        state,
        output,
    )


__all__ = [
    "requirements_node",
    "_build_brief_text",
    "_normalize_requirement",
]