"""
LangGraph context-retrieval node.


Retrieves bounded, tenant-scoped design and domain context for downstream
workflow nodes. This node does not generate content or make workflow decisions.


Security and reliability rules:
- Never expose raw vector representations, provider responses, credentials, or
  database connection details in workflow state.
- Bound retrieval limits and similarity thresholds.
- Treat missing retrieval inputs as a safe skip, not a workflow failure.
- Return only the state fields changed by this node.
"""


from __future__ import annotations


import logging
from datetime import UTC, datetime
from typing import Any, Final


from app.core.enums import WorkflowStep
from app.graph.state import AgenticState
from app.graph.tools.vector_search_tools import (
    retrieve_design_context,
)



logger = logging.getLogger(
    "agentic_bridge.graph.nodes.retrieval",
)



DEFAULT_VECTOR_SEARCH_LIMIT: Final[int] = 5
DEFAULT_SIMILARITY_THRESHOLD: Final[float] = 0.2
MAX_VECTOR_SEARCH_LIMIT: Final[int] = 50
MIN_SIMILARITY_THRESHOLD: Final[float] = 0.0
MAX_SIMILARITY_THRESHOLD: Final[float] = 1.0



def _utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()



def _normalize_positive_integer(
    value: Any,
    default_value: int,
    maximum_value: int,
) -> int:
    """
    Normalize an integer-like retrieval setting.


    Args:
        value: Raw value supplied by workflow state.
        default_value: Value to use when the input is invalid.
        maximum_value: Maximum permitted value.


    Returns:
        A bounded positive integer.
    """
    if isinstance(value, bool):
        return default_value


    try:
        normalized = int(value)


    except (TypeError, ValueError):
        return default_value


    if normalized < 1:
        return default_value


    return min(normalized, maximum_value)



def _normalize_similarity_threshold(
    value: Any,
    default_value: float,
) -> float:
    """
    Normalize a similarity-threshold retrieval setting.


    Args:
        value: Raw value supplied by workflow state.
        default_value: Value to use when the input is invalid.


    Returns:
        A bounded similarity threshold.
    """
    if isinstance(value, bool):
        return default_value


    try:
        normalized = float(value)


    except (TypeError, ValueError):
        return default_value


    if normalized < MIN_SIMILARITY_THRESHOLD:
        return default_value


    return min(
        normalized,
        MAX_SIMILARITY_THRESHOLD,
    )



def _normalize_document_ids(
    document_ids: Any,
) -> list[str] | None:
    """
    Normalize optional document identifiers for tenant-scoped retrieval.


    Args:
        document_ids: Raw document identifier collection.


    Returns:
        A de-duplicated list of document identifiers, or None when no usable
        identifiers are supplied.
    """
    if not isinstance(document_ids, (list, tuple, set)):
        return None


    normalized_ids: list[str] = []


    for document_id in document_ids:
        if isinstance(document_id, str) and document_id.strip():
            normalized_ids.append(document_id.strip())


    if not normalized_ids:
        return None


    return list(dict.fromkeys(normalized_ids))



def _build_skipped_retrieval_update(
    *,
    reason: str,
) -> dict[str, Any]:
    """
    Build a partial state update when retrieval is safely skipped.


    Missing retrieval inputs are not treated as workflow failures because the
    workflow must still be able to generate, validate, review, and publish
    output.


    Args:
        reason: Non-sensitive reason retrieval was skipped.


    Returns:
        A partial LangGraph state update.
    """
    return {
        "current_step": WorkflowStep.RETRIEVAL,
        "retrieval_status": "skipped",
        "vector_context_matches": [],
        "vector_context_document_ids": [],
        "citations": [],
        "retrieval_completed_at": _utc_now_iso(),
        "current_error": None,
        "error_step": None,
        "error_code": None,
        "error_occurred_at": None,
        "recoverable_error": False,
        "execution_logs": [
            f"INFO: Context retrieval skipped: {reason}."
        ],
    }



def _build_retrieval_success_update(
    matches: list[dict[str, Any]],
    document_ids: list[str],
) -> dict[str, Any]:
    """
    Build a partial state update for successful context retrieval.


    Args:
        matches: Retrieval matches returned by the vector-search tool.
        document_ids: Unique document identifiers represented by the matches.


    Returns:
        A partial LangGraph state update.
    """
    return {
        "current_step": WorkflowStep.RETRIEVAL,
        "retrieval_status": "completed",
        "vector_context_matches": matches,
        "vector_context_document_ids": document_ids,
        "retrieval_completed_at": _utc_now_iso(),
        "current_error": None,
        "error_step": None,
        "error_code": None,
        "error_occurred_at": None,
        "recoverable_error": False,
        "execution_logs": [
            f"INFO: Retrieved {len(matches)} context matches."
        ],
    }



def _build_retrieval_failure_update(
    message: str,
    error_code: str,
) -> dict[str, Any]:
    """
    Build a partial state update for failed context retrieval.


    Args:
        message: Non-sensitive failure description.
        error_code: Stable machine-readable error code.


    Returns:
        A partial LangGraph state update.
    """
    return {
        "current_step": WorkflowStep.RETRIEVAL,
        "retrieval_status": "failed",
        "vector_context_matches": [],
        "vector_context_document_ids": [],
        "citations": [],
        "retrieval_completed_at": _utc_now_iso(),
        "current_error": message,
        "error_step": WorkflowStep.RETRIEVAL,
        "error_code": error_code,
        "error_occurred_at": _utc_now_iso(),
        "recoverable_error": True,
        "execution_logs": [
            f"ERROR: Context retrieval failed: {message}"
        ],
    }



async def retrieval_node(
    state: AgenticState,
) -> AgenticState:
    """
    Retrieve relevant context for the workflow.


    When no vector query representation or database session is available, the
    node safely skips retrieval and allows the workflow to continue.


    Args:
        state: Current LangGraph workflow state.


    Returns:
        A partial state update containing retrieved context, document
        identifiers, retrieval status, and error information.
    """
    execution_id = state.get("execution_id")
    tenant_id = state.get("tenant_id")


    logger.info(
        "retrieval_started execution_id=%s tenant_id=%s",
        execution_id,
        tenant_id,
    )


    query_vector = state.get("query_embedding")
    database_session = state.get("db")


    if not query_vector:
        logger.warning(
            "retrieval_skipped_missing_query_representation "
            "execution_id=%s tenant_id=%s",
            execution_id,
            tenant_id,
        )


        return _build_skipped_retrieval_update(
            reason=(
                "no vector query representation was available"
            )
        )


    if database_session is None:
        logger.warning(
            "retrieval_skipped_missing_database_session "
            "execution_id=%s tenant_id=%s",
            execution_id,
            tenant_id,
        )


        return _build_skipped_retrieval_update(
            reason=(
                "no active database session was available"
            )
        )


    document_ids = _normalize_document_ids(
        state.get("document_ids")
    )


    retrieval_limit = _normalize_positive_integer(
        state.get("vector_search_limit"),
        DEFAULT_VECTOR_SEARCH_LIMIT,
        MAX_VECTOR_SEARCH_LIMIT,
    )


    similarity_threshold = _normalize_similarity_threshold(
        state.get("vector_search_similarity_threshold"),
        DEFAULT_SIMILARITY_THRESHOLD,
    )


    retrieval_model = state.get("retrieval_model")


    try:
        matches = await retrieve_design_context(
            db=database_session,
            query_embedding=query_vector,
            tenant_id=tenant_id,
            document_ids=document_ids,
            model_name=retrieval_model,
            limit=retrieval_limit,
            similarity_threshold=similarity_threshold,
            execution_id=execution_id,
            retrieval_purpose="design_context",
        )


    except Exception as exc:
        logger.warning(
            "retrieval_failed execution_id=%s tenant_id=%s "
            "error_type=%s",
            execution_id,
            tenant_id,
            type(exc).__name__,
        )


        return _build_retrieval_failure_update(
            message=(
                "Context retrieval could not be completed."
            ),
            error_code="context_retrieval_failed",
        )


    if not isinstance(matches, list):
        matches = []


    normalized_matches: list[dict[str, Any]] = []


    for match in matches:
        if isinstance(match, dict):
            normalized_matches.append(match)


    retrieved_document_ids = list(
        {
            match.get("document_id")
            for match in normalized_matches
            if isinstance(match.get("document_id"), str)
            and match.get("document_id").strip()
        }
    )


    logger.info(
        "retrieval_completed execution_id=%s tenant_id=%s "
        "match_count=%s document_count=%s",
        execution_id,
        tenant_id,
        len(normalized_matches),
        len(retrieved_document_ids),
    )


    return _build_retrieval_success_update(
        matches=normalized_matches,
        document_ids=retrieved_document_ids,
    )



__all__ = [
    "retrieval_node",
]