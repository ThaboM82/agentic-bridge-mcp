"""OpenTelemetry tracing with a no-op fallback when the SDK is not installed."""
from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, TypeVar

try:  # optional dependency
    from opentelemetry import trace

    _tracer = trace.get_tracer("agentic-bridge")
except ImportError:  # pragma: no cover
    _tracer = None

F = TypeVar("F", bound=Callable[..., Any])


def traced(name: str | None = None, **static_attrs: Any) -> Callable[[F], F]:
    """Wrap a sync or async function in a span named after the function."""

    def decorator(func: F) -> F:
        span_name = name or f"{func.__module__}.{func.__qualname__}"

        def _start():
            if _tracer is None:
                return None
            return _tracer.start_as_current_span(span_name, attributes=static_attrs)

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def awrapper(*args: Any, **kwargs: Any):
                cm = _start()
                if cm is None:
                    return await func(*args, **kwargs)
                with cm:
                    return await func(*args, **kwargs)

            return awrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any):
            cm = _start()
            if cm is None:
                return func(*args, **kwargs)
            with cm:
                return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator