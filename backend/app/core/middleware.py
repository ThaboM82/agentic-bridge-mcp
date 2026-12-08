"""HTTP middleware for request correlation, timing, security headers, and
safe error handling.


This module provides a reusable Starlette/FastAPI middleware that adds an
opaque request identifier, bounded process timing, conservative baseline
security response headers, and a stable JSON error envelope.


The middleware is intentionally limited to cross-cutting HTTP concerns. It
does not perform authentication, authorization, rate limiting, database
access, artifact publication, or business-policy enforcement.


Security and reliability rules:
- Preserve a valid upstream request identifier when supplied.
- Replace missing, malformed, oversized, or unsafe identifiers.
- Add response headers to successful and failed responses.
- Measure request-processing time without exposing request or response bodies.
- Apply conservative baseline security headers.
- Return a stable, non-revealing JSON error envelope for unhandled failures.
- Never log request bodies, response bodies, credentials, prompts, model
  completions, embeddings, generated code, or customer content.
"""


from __future__ import annotations


import logging
import re
import time
import uuid
from typing import Any, Final


from starlette.middleware.base import (
    BaseHTTPMiddleware,
    RequestResponseEndpoint,
)
from starlette.requests import Request
from starlette.responses import JSONResponse, Response


logger: Final[logging.Logger] = logging.getLogger(
    "agentic_bridge.core.middleware",
)



# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------



REQUEST_ID_HEADER: Final[str] = "X-Request-ID"
PROCESS_TIME_HEADER: Final[str] = "X-Process-Time"


REQUEST_ID_STATE_KEY: Final[str] = "request_id"
PROCESS_TIME_STATE_KEY: Final[str] = "process_time_ms"


REQUEST_ID_PREFIX: Final[str] = "req_"
MAX_REQUEST_ID_LENGTH: Final[int] = 128
MAX_PROCESS_TIME_DIGITS: Final[int] = 6


SAFE_REQUEST_ID_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9._:-]+$",
)


SECURITY_HEADERS: Final[dict[str, str]] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
}


UNEXPECTED_ERROR_MESSAGE: Final[str] = (
    "An unexpected error occurred."
)


UNEXPECTED_ERROR_STATUS_CODE: Final[int] = 500



# ---------------------------------------------------------------------------
# Request identifier helpers
# ---------------------------------------------------------------------------



def generate_request_id() -> str:
    """
    Generate a bounded, non-sensitive request correlation identifier.


    The identifier is suitable for logs, distributed tracing correlation, and
    client-facing error responses. It does not encode tenant, user, resource,
    or application-secret information.


    Returns:
        A request identifier in the following format:

            req_<32 lowercase hexadecimal characters>


    Example:
        >>> generate_request_id().startswith("req_")
        True
    """
    return f"{REQUEST_ID_PREFIX}{uuid.uuid4().hex}"



def is_valid_request_id(
    request_id: Any,
) -> bool:
    """
    Determine whether an upstream request identifier is safe to preserve.


    A valid identifier must be a non-empty string after whitespace trimming,
    must not exceed the configured maximum length, and may contain only a
    conservative set of URL-safe identifier characters.


    Args:
        request_id: Candidate upstream request identifier.


    Returns:
        True when the identifier can safely be preserved.


    Examples:
        >>> is_valid_request_id("external-request-123")
        True


        >>> is_valid_request_id("123e4567-e89b-12d3-a456-426614174000")
        True


        >>> is_valid_request_id("")
        False


        >>> is_valid_request_id("bad id")
        False


        >>> is_valid_request_id(None)
        False
    """
    if not isinstance(request_id, str):
        return False


    normalized_request_id = request_id.strip()


    if not normalized_request_id:
        return False


    if len(normalized_request_id) > MAX_REQUEST_ID_LENGTH:
        return False


    return bool(
        SAFE_REQUEST_ID_PATTERN.fullmatch(
            normalized_request_id,
        )
    )



def normalize_request_id(
    request_id: Any,
) -> str:
    """
    Normalize an upstream request identifier.


    Valid identifiers are preserved after whitespace trimming. Invalid,
    empty, oversized, or unsafe identifiers are replaced with a newly
    generated request identifier.


    Args:
        request_id: Upstream request identifier supplied by a client, proxy,
            load balancer, or another upstream service.


    Returns:
        A safe request identifier.


    Examples:
        >>> normalize_request_id("  external-request-123  ")
        'external-request-123'


        >>> normalize_request_id(None).startswith("req_")
        True


        >>> normalize_request_id("bad\nid").startswith("req_")
        True
    """
    if is_valid_request_id(request_id):
        return str(request_id).strip()


    return generate_request_id()



# ---------------------------------------------------------------------------
# Security and timing helpers
# ---------------------------------------------------------------------------



def build_security_headers() -> dict[str, str]:
    """
    Return a copy of the baseline security response headers.


    Returning a copy prevents callers from accidentally mutating the module
    level security-header configuration.


    Returns:
        A dictionary of security header names and values.
    """
    return SECURITY_HEADERS.copy()



def format_process_time(
    duration_ms: float,
) -> str:
    """
    Format a non-negative process duration for the timing response header.


    Args:
        duration_ms: Elapsed duration in milliseconds.


    Returns:
        A fixed-precision numeric string.


    Raises:
        ValueError: If the supplied duration is non-numeric, boolean, or
            negative.


    Examples:
        >>> format_process_time(12.3456789)
        '12.345679'


        >>> format_process_time(0)
        '0.000000'
    """
    if isinstance(duration_ms, bool) or not isinstance(
        duration_ms,
        (int, float),
    ):
        raise ValueError(
            "Process duration must be numeric."
        )


    numeric_duration_ms = float(duration_ms)


    if numeric_duration_ms < 0:
        raise ValueError(
            "Process duration cannot be negative."
        )


    return f"{numeric_duration_ms:.{MAX_PROCESS_TIME_DIGITS}f}"



def _calculate_elapsed_milliseconds(
    started_at: float,
) -> float:
    """
    Calculate elapsed processing time in milliseconds.


    Args:
        started_at: High-resolution start timestamp produced by
            `time.perf_counter()`.


    Returns:
        Non-negative elapsed duration in milliseconds.
    """
    elapsed_seconds = time.perf_counter() - started_at


    if elapsed_seconds < 0:
        return 0.0


    return elapsed_seconds * 1_000



def _apply_response_headers(
    response: Response,
    *,
    request_id: str,
    duration_ms: float,
) -> None:
    """
    Apply request correlation, timing, and security headers to a response.


    Existing application-controlled security headers are preserved. The
    request identifier and process-time headers are always set by this
    middleware so that every response has consistent observability metadata.


    Args:
        response: Outbound HTTP response.
        request_id: Safe request correlation identifier.
        duration_ms: Elapsed request-processing duration in milliseconds.
    """
    response.headers[REQUEST_ID_HEADER] = request_id
    response.headers[PROCESS_TIME_HEADER] = format_process_time(
        duration_ms,
    )


    for header_name, header_value in SECURITY_HEADERS.items():
        response.headers.setdefault(
            header_name,
            header_value,
        )



def _build_unexpected_error_response() -> JSONResponse:
    """
    Build a stable JSON response for an unhandled server error.


    The response intentionally excludes exception class names, stack traces,
    database messages, provider messages, file paths, and other internal
    implementation details.


    Returns:
        A JSON response with a stable, non-revealing error payload.
    """
    return JSONResponse(
        status_code=UNEXPECTED_ERROR_STATUS_CODE,
        content={
            "detail": UNEXPECTED_ERROR_MESSAGE,
        },
    )



def _build_request_log_context(
    request: Request,
    *,
    request_id: str,
    duration_ms: float | None = None,
    status_code: int | None = None,
) -> dict[str, Any]:
    """
    Build bounded, non-sensitive structured-log context for a request.


    Args:
        request: Inbound HTTP request.
        request_id: Safe request correlation identifier.
        duration_ms: Optional elapsed processing duration in milliseconds.
        status_code: Optional outbound response status code.


    Returns:
        A dictionary containing only safe request metadata.
    """
    log_context: dict[str, Any] = {
        "request_id": request_id,
        "method": request.method,
        "path": request.url.path,
    }


    if duration_ms is not None:
        log_context["duration_ms"] = round(
            duration_ms,
            MAX_PROCESS_TIME_DIGITS,
        )


    if status_code is not None:
        log_context["status_code"] = status_code


    return log_context



# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------



class RequestContextMiddleware(BaseHTTPMiddleware):
    """
    Add request correlation, timing, security headers, and safe errors.


    The middleware preserves the request body and adds response headers to
    successful and failed responses.


    Request identifiers are exposed through:

    - The `X-Request-ID` response header.
    - `request.state.request_id` for downstream handlers and dependencies.


    Process timing is exposed through:

    - The `X-Process-Time` response header.
    - `request.state.process_time_ms` for downstream handlers and dependencies.
    """


    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        """
        Process an inbound HTTP request and enrich its outbound response.


        Args:
            request: Inbound Starlette request.
            call_next: Callable that invokes the next middleware or route
                handler.


        Returns:
            The outbound HTTP response.
        """
        upstream_request_id = request.headers.get(
            REQUEST_ID_HEADER,
        )


        request_id = normalize_request_id(
            upstream_request_id,
        )


        request.state.request_id = request_id


        started_at = time.perf_counter()


        try:
            response = await call_next(request)


        except Exception:
            duration_ms = _calculate_elapsed_milliseconds(
                started_at,
            )


            logger.exception(
                "http_request_unhandled_error",
                extra=_build_request_log_context(
                    request,
                    request_id=request_id,
                    duration_ms=duration_ms,
                ),
            )


            response = _build_unexpected_error_response()


        duration_ms = _calculate_elapsed_milliseconds(
            started_at,
        )


        request.state.process_time_ms = round(
            duration_ms,
            MAX_PROCESS_TIME_DIGITS,
        )


        _apply_response_headers(
            response,
            request_id=request_id,
            duration_ms=duration_ms,
        )


        logger.debug(
            "http_request_completed",
            extra=_build_request_log_context(
                request,
                request_id=request_id,
                duration_ms=duration_ms,
                status_code=response.status_code,
            ),
        )


        return response



# ---------------------------------------------------------------------------
# Application registration
# ---------------------------------------------------------------------------



def add_request_context_middleware(
    app: Any,
) -> None:
    """
    Register request-context middleware on a FastAPI application.


    Args:
        app: FastAPI or Starlette application instance.


    Example:
        app = FastAPI()
        add_request_context_middleware(app)
    """
    app.add_middleware(
        RequestContextMiddleware,
    )



# ---------------------------------------------------------------------------
# Public exports
# ---------------------------------------------------------------------------

__all__ = [
    "PROCESS_TIME_HEADER",
    "REQUEST_ID_HEADER",
    "RequestContextMiddleware",
    "add_request_context_middleware",
    "build_security_headers",
    "format_process_time",
    "generate_request_id",
    "is_valid_request_id",
    "normalize_request_id",
]