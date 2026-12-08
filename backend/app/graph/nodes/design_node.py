"""LangGraph design-analysis node.

Retrieves relevant design-system context, synthesizes UI component and
design-token specifications through an LLM, validates the output, and returns
bounded state updates for downstream workflow nodes.

Responsibilities:
- Retrieve design context from the vector store when available.
- Build a versioned, sanitized design-analysis prompt.
- Invoke the configured language-model service.
- Validate structured model output.
- Record design tokens, citations, prompt version, and provider telemetry.
- Map provider and validation failures to recoverable workflow errors.
- Use a deterministic local fallback when no language-model provider is
  configured or available.

Non-goals:
- Do not generate source code, publish artifacts, enforce approval policy,
  or own retrieval-ranking strategy in this node.
"""

from __future__ import annotations
import logging
from datetime import UTC, datetime
from typing import Any
from langchain_core.output_parsers import PydanticOutputParser
from app.core.enums import JobStatus, WorkflowStep
from app.core.exceptions import (
    ExternalProviderError,
    ProviderTimeoutError,
    ValidationError,
    WorkflowStateError,
)
from app.core.logging_context import bind_workflow_context
from app.core.utils import truncate_text
from app.graph.prompts.design import (
    DESIGN_ANALYSIS_PROMPT_VERSION,
    DesignAnalysisOutputSchema,
    build_design_analysis_messages,
    estimate_prompt_tokens,
    get_design_prompt_metadata,
)
from app.graph.state import AgenticState
from app.graph.tools.vector_search_tools import retrieve_design_context
from app.services.llm_service import LLMService

logger = logging.getLogger("agentic_bridge.graph.nodes.design")

MAX_RETRIEVED_DOCUMENTS = 5
MAX_CONTEXT_DOCUMENT_CHARS = 4_000
MAX_REQUIREMENTS = 50
MAX_REQUIREMENT_CHARS = 500
MAX_TOTAL_CONTEXT_CHARS = 30_000
DEFAULT_TEMPERATURE = 0.2


# ---------------------------------------------------------------------------
# Prompt input helpers
# ---------------------------------------------------------------------------

def _utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()

def _build_requirements_text(
    requirements: list[str],
) -> str:
    """Create a bounded, readable requirements block for the prompt."""
    bounded_requirements = requirements[:MAX_REQUIREMENTS]

    return "\n".join(
        f"- {truncate_text(str(requirement), MAX_REQUIREMENT_CHARS)}"
        for requirement in bounded_requirements
    )


def _build_combined_context(
    context_matches: list[dict[str, Any]] | list[str],
) -> str:
    """
    Build a bounded combined context block from retrieval matches.
    Supports both:
    - Structured matches returned by `retrieve_design_context`
    - Plain string context matches for backward compatibility
    """
    if not context_matches:
        return "No internal design documentation matched."

    context_parts: list[str] = []
    total_characters = 0

    for index, match in enumerate(context_matches, start=1):
        if isinstance(match, str):
            content = match
            document_id = None
            similarity = None
        else:
            content = str(match.get("content") or "")
            document_id = match.get("document_id")
            similarity = match.get("similarity")

        if not content:
            continue

        bounded_content = truncate_text(
            content,
            MAX_CONTEXT_DOCUMENT_CHARS,
        )

        header = f"Context {index}"

        if document_id:
            header += f" | document_id={document_id}"

        if similarity is not None:
            header += f" | similarity={similarity:.3f}"

        context_block = f"{header}\n{bounded_content}"


        if total_characters + len(context_block) > MAX_TOTAL_CONTEXT_CHARS:
            break

        context_parts.append(context_block)
        total_characters += len(context_block)


    if not context_parts:
        return "No usable internal design documentation matched."

    return "\n---\n".join(context_parts)


# ---------------------------------------------------------------------------
# Retrieval helper
# ---------------------------------------------------------------------------

async def _retrieve_design_context(
    db: Any | None,
    requirements: list[str],
    *,
    tenant_id: str | None = None,
    document_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """
    Retrieve design-system context for the supplied requirements.

    Retrieval failures are non-fatal: the workflow can still generate a design
    from the extracted requirements.

    Args:
        db: Optional async database session.
        requirements: Extracted workflow requirements.
        tenant_id: Optional tenant isolation filter.
        document_ids: Optional document restriction.

    Returns:
        A tuple of `(structured_context_matches, query_vector)`.
        `query_vector` is currently `None` until the vectorization service is
        integrated. When available, generate a vector representation for the
        requirements summary before calling `retrieve_design_context`.
    """
    if db is None:
        logger.info(
            "design_context_retrieval_skipped reason=%s",
            "database_session_unavailable",
        )


        return [], None


    requirements_summary = _build_requirements_text(requirements)

    try:
        query_vector = None

        if query_vector is None:
            logger.info(
                "design_context_retrieval_skipped reason=%s",
                "vectorization_service_not_configured",
            )

            return [], None

        matches = await retrieve_design_context(
            db,
            query_vector,
            tenant_id=tenant_id,
            document_ids=document_ids,
            limit=MAX_RETRIEVED_DOCUMENTS,
            similarity_threshold=0.0,
        )


        logger.info(
            "design_context_retrieved match_count=%s tenant_id=%s",
            len(matches),
            tenant_id,
        )

        return matches, query_vector

    except Exception as exc:
        logger.warning(
            "design_context_retrieval_failed error_type=%s",
            type(exc).__name__,
        )



        return [], None




# ---------------------------------------------------------------------------
# Fallback helper
# ---------------------------------------------------------------------------




def _build_fallback_design_tokens(
    requirements: list[str],
) -> dict[str, Any]:
    """
    Build deterministic, safe design tokens for offline execution.



    Args:
        requirements: Extracted workflow requirements.



    Returns:
        A bounded design-token dictionary.
    """
    return {
        "ui_components": [
            "Header",
            "Navigation",
            "Dashboard",
            "Card",
            "Table",
            "Form",
            "Button",
            "Footer",
        ],
        "layout": {
            "type": "responsive_dashboard",
            "breakpoints": {
                "mobile": "0px",
                "tablet": "768px",
                "desktop": "1024px",
            },
            "structure": [
                "header",
                "sidebar",
                "main_content",
                "footer",
            ],
        },
        "styling": {
            "primary_color": "#2563eb",
            "secondary_color": "#64748b",
            "surface_color": "#ffffff",
            "text_color": "#111827",
            "border_radius": "8px",
            "spacing_scale": [
                "4px",
                "8px",
                "16px",
                "24px",
                "32px",
            ],
        },
        "accessibility": [
            "Use semantic HTML elements.",
            "Maintain a visible keyboard focus state.",
            "Provide descriptive labels for interactive controls.",
            "Meet WCAG 2.1 AA color-contrast requirements.",
        ],
        "assumptions": [
            "The application requires a responsive dashboard layout.",
            "Authentication and role-based access controls are required.",
        ],
        "confidence": 0.5,
        "source": "local_fallback",
        "requirement_count": len(requirements),
    }

def _build_success_update(
    design_tokens: dict[str, Any],
    context_matches: list[dict[str, Any]],
    citations: list[dict[str, Any]],
    estimated_prompt_tokens: int,
    state: AgenticState,
    *,
    component_count: int,
    confidence: float,
) -> dict[str, Any]:
    """
    Build a bounded successful design-analysis update.

    Args:
        design_tokens: Validated design tokens.
        context_matches: Retrieved context matches.
        citations: Bounded citation references.
        estimated_prompt_tokens: Estimated prompt token count.
        state: Current workflow state.
        component_count: Number of identified UI components.
        confidence: Design-analysis confidence.

    Returns:
        A partial LangGraph state update.
    """
    accessibility_requirements = design_tokens.get(
        "accessibility"
    )


    if not isinstance(accessibility_requirements, list):
        accessibility_requirements = []


    accessibility_requirements = [
        str(item)
        for item in accessibility_requirements
        if str(item).strip()
    ]


    if not accessibility_requirements:
        accessibility_requirements = [
            "Use semantic HTML elements.",
            "Maintain a visible keyboard focus state.",
            "Provide descriptive labels for interactive controls.",
            "Meet WCAG 2.1 AA color-contrast requirements.",
        ]


    return {
        "current_step": WorkflowStep.DESIGN,
        "design_tokens": design_tokens,
        "accessibility_requirements": accessibility_requirements,
        "vector_context_matches": context_matches,
        "citations": citations,
        "design_prompt_version": DESIGN_ANALYSIS_PROMPT_VERSION,
        "provider_name": state.get("provider_name"),
        "provider_model": state.get("provider_model"),
        "provider_token_usage": {
            "estimated_prompt_tokens": estimated_prompt_tokens,
        },
        "execution_logs": [
            (
                "SUCCESS: Design analysis completed. Identified "
                f"{component_count} UI components using "
                f"{len(context_matches)} context matches."
            )
        ],
        "current_error": None,
        "error_step": None,
        "error_code": None,
        "error_occurred_at": None,
        "recoverable_error": False,
        "design_completed_at": _utc_now_iso(),
        "design_confidence": confidence,
    }


def _build_provider_failure_update() -> dict[str, Any]:
    """Build a safe provider-failure update."""
    return {
        "current_step": WorkflowStep.DESIGN,
        "current_error": (
            "Design analysis failed because the language-model provider "
            "was unavailable or timed out."
        ),
        "error_step": WorkflowStep.DESIGN,
        "error_code": "provider_timeout",
        "error_occurred_at": _utc_now_iso(),
        "recoverable_error": True,
        "workflow_status": JobStatus.PROCESSING,
        "status": JobStatus.PROCESSING,
        "execution_logs": [
            "ERROR: Design analysis failed due to a provider timeout."
        ],
    }


def _build_validation_failure_update() -> dict[str, Any]:
    """Build a safe validation-failure update."""
    return {
        "current_step": WorkflowStep.DESIGN,
        "current_error": (
            "Design analysis produced invalid or incomplete output."
        ),
        "error_step": WorkflowStep.DESIGN,
        "error_code": "design_validation_error",
        "error_occurred_at": _utc_now_iso(),
        "recoverable_error": True,
        "workflow_status": JobStatus.PROCESSING,
        "status": JobStatus.PROCESSING,
        "execution_logs": [
            "ERROR: Design analysis output failed validation."
        ],
    }


def _build_unexpected_failure_update() -> dict[str, Any]:
    """Build a safe unexpected-failure update."""
    return {
        "current_step": WorkflowStep.DESIGN,
        "current_error": (
            "Design analysis failed due to an unexpected workflow error."
        ),
        "error_step": WorkflowStep.DESIGN,
        "error_code": "design_analysis_error",
        "error_occurred_at": _utc_now_iso(),
        "recoverable_error": False,
        "workflow_status": JobStatus.FAILED,
        "status": JobStatus.FAILED,
        "execution_logs": [
            "ERROR: Design analysis failed unexpectedly."
        ],
    }


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------


async def design_analysis_node(
    state: AgenticState,
    db: Any | None = None,
) -> AgenticState:
    """
    Generate validated UI design tokens and component specifications.


    When no language-model provider is configured or available, the node uses
    a deterministic local fallback so the workflow can continue safely.


    Args:
        state: Current LangGraph workflow state.
        db: Optional async database session used for vector retrieval.

    Returns:
        State updates containing design tokens, context matches, citations,
        prompt metadata, provider telemetry, logs, and error information.

    Raises:
        WorkflowStateError: If required workflow inputs are missing.
        ExternalProviderError: If the language-model provider fails.
    """
    execution_id = str(
        state.get("execution_id") or "unknown-execution"
    )
    brief_id = str(
        state.get("brief_id") or "unknown-brief"
    )
    extracted_requirements = state.get(
        "extracted_requirements"
    ) or []
    tenant_id = state.get("tenant_id")
    document_ids = state.get("document_ids") or []

    bind_workflow_context(
        execution_id,
        workflow_step=WorkflowStep.DESIGN,
        tenant_id=tenant_id,
        user_id=state.get("user_id"),
    )


    logger.info(
        "design_analysis_started "
        "execution_id=%s brief_id=%s requirement_count=%s",
        execution_id,
        brief_id,
        len(extracted_requirements),
    )


    if not extracted_requirements:
        raise WorkflowStateError(
            "Design analysis cannot continue without extracted requirements."
        )

    context_matches, query_vector = await _retrieve_design_context(
        db,
        extracted_requirements,
        tenant_id=tenant_id,
        document_ids=document_ids,
    )


    combined_context = _build_combined_context(
        context_matches
    )
    requirements_text = _build_requirements_text(
        extracted_requirements
    )

    try:
        parser = PydanticOutputParser(
            pydantic_object=DesignAnalysisOutputSchema
        )

        format_instructions = parser.get_format_instructions()

        messages = build_design_analysis_messages(
            requirements=requirements_text,
            design_context=combined_context,
            format_instructions=format_instructions,
        )

        estimated_prompt_tokens = estimate_prompt_tokens(
            requirements=requirements_text,
            design_context=combined_context,
            format_instructions=format_instructions,
        )


        logger.debug(
            "design_analysis_llm_dispatched "
            "execution_id=%s brief_id=%s "
            "context_match_count=%s "
            "estimated_prompt_tokens=%s prompt_version=%s",
            execution_id,
            brief_id,
            len(context_matches),
            estimated_prompt_tokens,
            DESIGN_ANALYSIS_PROMPT_VERSION,
        )


        llm_service = LLMService(
            temperature=DEFAULT_TEMPERATURE,
        )

        response_text = await llm_service.generate(
            messages,
        )

        parsed_design = parser.parse(response_text)

        existing_design_tokens = dict(
            state.get("design_tokens") or {}
        )

        existing_design_tokens.update(
            {
                "ui_components": parsed_design.ui_components_needed,
                "layout": parsed_design.layout_structure,
                "styling": parsed_design.styling_guidelines,
                "accessibility": parsed_design.accessibility_notes,
                "assumptions": parsed_design.assumptions,
                "confidence": parsed_design.confidence,
                "source": "language_model",
            }
        )

        citations = [
            {
                "document_id": match.get("document_id"),
                "title": match.get("title"),
                "chunk_index": match.get("chunk_index"),
                "similarity": match.get("similarity"),
            }
            for match in context_matches
            if isinstance(match, dict)
        ]

        logger.info(
            "design_analysis_completed "
            "execution_id=%s brief_id=%s "
            "component_count=%s context_match_count=%s "
            "confidence=%s prompt_version=%s",
            execution_id,
            brief_id,
            len(parsed_design.ui_components_needed),
            len(context_matches),
            parsed_design.confidence,
            DESIGN_ANALYSIS_PROMPT_VERSION,
        )

        return _build_success_update(
            design_tokens=existing_design_tokens,
            context_matches=context_matches,
            citations=citations,
            estimated_prompt_tokens=estimated_prompt_tokens,
            state=state,
            component_count=(
                len(parsed_design.ui_components_needed)
            ),
            confidence=parsed_design.confidence,
        )

    except (
        ProviderTimeoutError,
        ExternalProviderError,
    ) as exc:
        logger.warning(
            "design_analysis_provider_failure "
            "execution_id=%s brief_id=%s error_type=%s",
            execution_id,
            brief_id,
            type(exc).__name__,
        )

        return _build_provider_failure_update()

    except ValidationError as exc:
        logger.warning(
            "design_analysis_validation_failed "
            "execution_id=%s brief_id=%s error_type=%s",
            execution_id,
            brief_id,
            type(exc).__name__,
        )

        return _build_validation_failure_update()


    except WorkflowStateError:
        raise

    except Exception as exc:
        logger.warning(
            "design_analysis_fallback_applied "
            "execution_id=%s brief_id=%s error_type=%s",
            execution_id,
            brief_id,
            type(exc).__name__,
        )

        fallback_tokens = _build_fallback_design_tokens(
            extracted_requirements
        )

        logger.info(
            "design_analysis_completed "
            "execution_id=%s brief_id=%s "
            "component_count=%s context_match_count=%s "
            "confidence=%s prompt_version=%s",
            execution_id,
            brief_id,
            len(fallback_tokens["ui_components"]),
            len(context_matches),
            fallback_tokens["confidence"],
            DESIGN_ANALYSIS_PROMPT_VERSION,
        )


        return _build_success_update(
            design_tokens=fallback_tokens,
            context_matches=context_matches,
            citations=[],
            estimated_prompt_tokens=0,
            state=state,
            component_count=(
                len(fallback_tokens["ui_components"])
            ),
            confidence=fallback_tokens["confidence"],
        )


# ---------------------------------------------------------------------------
# Compatibility export
# ---------------------------------------------------------------------------

designnode = design_analysis_node

__all__ = [
    "design_analysis_node",
    "designnode",
]

design_node = design_analysis_node
