"""
Embedding generation service for AgenticBridge.


This module provides a provider-oriented embedding client with input
validation, batching, bounded concurrency, retries, backoff, rate-limit
handling, structured logging, and optional metrics integration.


The OpenAI client is created lazily so that importing this module does not
require provider credentials.
"""


from __future__ import annotations


import asyncio
import logging
import math
import random
import time
from collections.abc import Sequence
from typing import Any


from openai import AsyncOpenAI


from app.core.config import settings


logger = logging.getLogger(__name__)


MAX_EMBEDDING_INPUT_TEXTS = 100


class EmbeddingError(Exception):
    """Base error for embedding generation failures."""


class EmbeddingValidationError(EmbeddingError):
    """Raised when embedding input, configuration, or provider output is invalid."""


class EmbeddingProviderError(EmbeddingError):
    """Raised when the embedding provider fails after retries."""


class EmbeddingRateLimitError(EmbeddingProviderError):
    """Raised when the provider continues to rate-limit requests."""


class EmbeddingService:
    """
    Generates embeddings through a provider abstraction.


    Current provider: OpenAI.


    Production features:
    - Single and batch embedding generation.
    - Configurable provider batch size and bounded concurrency.
    - Exponential backoff with jitter.
    - Retry-After support for rate limits.
    - Request timeout and retry budget.
    - Structured logging and optional metrics hooks.
    """


    def __init__(
        self,
        client: AsyncOpenAI | None = None,
        model: str | None = None,
        max_retries: int = 4,
        initial_backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 30.0,
        request_timeout_seconds: float = 30.0,
        max_batch_size: int = 100,
        max_concurrent_requests: int = 4,
        metrics_hook: Any = None,
    ) -> None:
        """
        Initialize the embedding service.


        Args:
            client: Optional preconfigured OpenAI client. Primarily useful
                for tests and dependency injection.
            model: Embedding-model identifier.
            max_retries: Number of retries after the initial provider attempt.
            initial_backoff_seconds: Initial retry delay.
            max_backoff_seconds: Maximum retry delay.
            request_timeout_seconds: OpenAI client request timeout.
            max_batch_size: Maximum number of texts sent per provider request.
            max_concurrent_requests: Maximum concurrent provider requests.
            metrics_hook: Optional callable receiving metric events.


        Raises:
            EmbeddingValidationError: If a configuration argument is invalid.
        """
        if model is None or not isinstance(model, str) or not model.strip():
            raise EmbeddingValidationError(
                "model must be a non-empty string."
            )


        if isinstance(max_retries, bool) or not isinstance(max_retries, int):
            raise EmbeddingValidationError(
                "max_retries must be a non-negative integer."
            )


        if max_retries < 0:
            raise EmbeddingValidationError(
                "max_retries must be a non-negative integer."
            )


        if (
            isinstance(initial_backoff_seconds, bool)
            or not isinstance(initial_backoff_seconds, (int, float))
            or initial_backoff_seconds <= 0
        ):
            raise EmbeddingValidationError(
                "initial_backoff_seconds must be greater than zero."
            )


        if (
            isinstance(max_backoff_seconds, bool)
            or not isinstance(max_backoff_seconds, (int, float))
            or max_backoff_seconds < initial_backoff_seconds
        ):
            raise EmbeddingValidationError(
                "max_backoff_seconds must be greater than or equal to "
                "initial_backoff_seconds."
            )


        if (
            isinstance(request_timeout_seconds, bool)
            or not isinstance(request_timeout_seconds, (int, float))
            or request_timeout_seconds <= 0
        ):
            raise EmbeddingValidationError(
                "request_timeout_seconds must be greater than zero."
            )


        if (
            isinstance(max_batch_size, bool)
            or not isinstance(max_batch_size, int)
            or max_batch_size <= 0
        ):
            raise EmbeddingValidationError(
                "max_batch_size must be greater than zero."
            )


        if (
            isinstance(max_concurrent_requests, bool)
            or not isinstance(max_concurrent_requests, int)
            or max_concurrent_requests <= 0
        ):
            raise EmbeddingValidationError(
                "max_concurrent_requests must be greater than zero."
            )


        self.model = model.strip()
        self.max_retries = max_retries
        self.initial_backoff_seconds = float(initial_backoff_seconds)
        self.max_backoff_seconds = float(max_backoff_seconds)
        self.max_batch_size = max_batch_size
        self.metrics_hook = metrics_hook


        self._semaphore = asyncio.Semaphore(max_concurrent_requests)
        self._client = client
        self._request_timeout_seconds = float(request_timeout_seconds)


    @property
    def client(self) -> AsyncOpenAI:
        """
        Return the OpenAI client, creating it only when first needed.


        Returns:
            The configured OpenAI client.


        Raises:
            EmbeddingProviderError: If no OpenAI API key is configured.
        """
        if self._client is None:
            if not settings.OPENAI_API_KEY:
                raise EmbeddingProviderError(
                    "OPENAI_API_KEY is required to generate embeddings."
                )


            self._client = AsyncOpenAI(
                api_key=settings.OPENAI_API_KEY,
                timeout=self._request_timeout_seconds,
                max_retries=0,
            )


        return self._client


    @client.setter
    def client(
        self,
        value: AsyncOpenAI | None,
    ) -> None:
        """
        Set a provider client for dependency injection or testing.


        Args:
            value: An OpenAI-compatible client, or ``None`` to restore lazy
                initialization.
        """
        self._client = value


    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------


    async def generate_embedding(
        self,
        text: str,
    ) -> list[float]:
        """
        Generate one embedding vector.


        Args:
            text: Non-empty text to embed.


        Returns:
            The embedding vector.


        Raises:
            EmbeddingValidationError: If the input is invalid.
            EmbeddingProviderError: If embedding generation fails.
            EmbeddingRateLimitError: If the provider remains rate-limited.
        """
        embeddings = await self.generate_embeddings([text])


        if not embeddings:
            raise EmbeddingProviderError(
                "Embedding provider returned no embeddings."
            )


        return embeddings[0]


    async def generate_embeddings(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        """
        Generate embeddings for many texts.


        Inputs are normalized, validated, split into provider-safe batches,
        and processed with bounded concurrency. The returned embeddings remain
        in the same order as the input texts.


        Args:
            texts: One or more non-empty text values.


        Returns:
            Embedding vectors in the same order as the input texts.


        Raises:
            EmbeddingValidationError: If any input is invalid or the total
                input batch exceeds the supported limit.
            EmbeddingProviderError: If embedding generation fails.
            EmbeddingRateLimitError: If the provider remains rate-limited.
        """
        started_at = time.perf_counter()


        normalized_texts = self._normalize_inputs(texts)
        batches = self._create_batches(normalized_texts)


        results: list[list[float] | None] = [None] * len(normalized_texts)


        async def process_batch(
            batch_index: int,
            batch: list[str],
        ) -> None:
            embeddings = await self._generate_batch_with_retry(batch)


            start_index = batch_index * self.max_batch_size


            for offset, embedding in enumerate(embeddings):
                results[start_index + offset] = embedding


        await asyncio.gather(
            *(
                process_batch(batch_index, batch)
                for batch_index, batch in enumerate(batches)
            )
        )


        if any(embedding is None for embedding in results):
            raise EmbeddingProviderError(
                "Embedding provider returned an incomplete result set."
            )


        duration = time.perf_counter() - started_at


        logger.info(
            "Embedding generation completed texts=%s batches=%s "
            "model=%s duration_seconds=%.3f",
            len(normalized_texts),
            len(batches),
            self.model,
            duration,
        )


        self._record_metric(
            "embedding_generation_completed",
            {
                "text_count": len(normalized_texts),
                "batch_count": len(batches),
                "model": self.model,
                "duration_seconds": duration,
            },
        )


        return [embedding for embedding in results if embedding is not None]


    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------


    @staticmethod
    def _normalize_inputs(
        texts: Sequence[str],
    ) -> list[str]:
        """
        Validate and normalize embedding inputs.


        Args:
            texts: Text values supplied by the caller.


        Returns:
            Whitespace-normalized text values.


        Raises:
            EmbeddingValidationError: If no texts are supplied or an item is
                invalid.
        """
        if texts is None:
            raise EmbeddingValidationError(
                "At least one text is required."
            )


        if not isinstance(texts, (list, tuple)):
            raise EmbeddingValidationError(
                "texts must be a list or tuple."
            )


        if not texts:
            raise EmbeddingValidationError(
                "At least one text is required."
            )


        normalized: list[str] = []


        for index, text in enumerate(texts):
            if text is None:
                raise EmbeddingValidationError(
                    f"Text at index {index} cannot be None."
                )


            if not isinstance(text, str):
                raise EmbeddingValidationError(
                    f"Text at index {index} must be a string."
                )


            cleaned = " ".join(text.split())


            if not cleaned:
                raise EmbeddingValidationError(
                    f"Text at index {index} cannot be empty."
                )


            normalized.append(cleaned)


        return normalized


    def _create_batches(
        self,
        texts: list[str],
    ) -> list[list[str]]:
        """
        Split normalized inputs into provider-sized batches.


        Args:
            texts: Normalized input texts.


        Returns:
            Batches of input texts.


        Raises:
            EmbeddingValidationError: If the total input exceeds the supported
                embedding batch limit.
        """
        if self.max_batch_size <= 0:
            raise EmbeddingValidationError(
                "max_batch_size must be greater than zero."
            )


        if len(texts) > MAX_EMBEDDING_INPUT_TEXTS:
            raise EmbeddingValidationError(
                (
                    "Embedding request exceeds the maximum supported "
                    f"input size of {MAX_EMBEDDING_INPUT_TEXTS} texts."
                ),
            )


        return [
            texts[start : start + self.max_batch_size]
            for start in range(0, len(texts), self.max_batch_size)
        ]


    def _extract_embeddings(
        self,
        response_data: Any,
        *,
        expected_count: int,
    ) -> list[list[float]]:
        """
        Extract and validate embeddings from a provider response.


        Args:
            response_data: Provider response data.
            expected_count: Number of embeddings required for the batch.


        Returns:
            Validated embedding vectors.


        Raises:
            EmbeddingValidationError: If the response is empty, malformed,
                non-numeric, non-finite, or dimensionally inconsistent.
        """
        if response_data is None:
            raise EmbeddingValidationError(
                "Embedding provider returned no embeddings."
            )


        if not isinstance(response_data, list):
            raise EmbeddingValidationError(
                "Embedding provider response must be a list."
            )


        if not response_data:
            raise EmbeddingValidationError(
                "Embedding provider returned an empty response."
            )


        if len(response_data) != expected_count:
            raise EmbeddingValidationError(
                "Provider returned a mismatched number of embeddings."
            )


        embeddings: list[list[float]] = []


        for index, item in enumerate(response_data):
            embedding = getattr(item, "embedding", None)


            if embedding is None:
                raise EmbeddingValidationError(
                    f"Embedding at index {index} is missing."
                )


            if not isinstance(embedding, list):
                raise EmbeddingValidationError(
                    f"Embedding at index {index} must be a list."
                )


            if not embedding:
                raise EmbeddingValidationError(
                    f"Embedding at index {index} cannot be empty."
                )


            for position, value in enumerate(embedding):
                if isinstance(value, bool) or not isinstance(
                    value,
                    (int, float),
                ):
                    raise EmbeddingValidationError(
                        (
                            "Embedding value at index "
                            f"{index}, position {position} "
                            "must be numeric."
                        ),
                    )


                numeric_value = float(value)


                if not math.isfinite(numeric_value):
                    raise EmbeddingValidationError(
                        (
                            "Embedding value at index "
                            f"{index}, position {position} "
                            "must be finite."
                        ),
                    )


            embeddings.append(embedding)


        expected_dimension = len(embeddings[0])


        if any(
            len(embedding) != expected_dimension
            for embedding in embeddings
        ):
            raise EmbeddingValidationError(
                "Provider returned embeddings with inconsistent dimensions."
            )


        return embeddings


    async def _generate_batch_with_retry(
        self,
        batch: list[str],
    ) -> list[list[float]]:
        """
        Generate embeddings for one batch with retry and backoff.


        SDK-level retries are disabled to prevent nested retry loops; this
        service owns the retry policy.


        Args:
            batch: One batch of normalized input texts.


        Returns:
            Embedding vectors for the batch.


        Raises:
            EmbeddingValidationError: If the provider returns invalid data.
            EmbeddingProviderError: If the provider fails after retries.
            EmbeddingRateLimitError: If the provider remains rate-limited.
        """
        last_error: Exception | None = None
        retry_after: float | None = None


        for attempt in range(1, self.max_retries + 2):
            async with self._semaphore:
                try:
                    started_at = time.perf_counter()


                    response = await self.client.embeddings.create(
                        input=batch,
                        model=self.model,
                    )


                    duration = time.perf_counter() - started_at


                    embeddings = self._extract_embeddings(
                        getattr(response, "data", None),
                        expected_count=len(batch),
                    )


                    self._record_metric(
                        "embedding_request_succeeded",
                        {
                            "model": self.model,
                            "batch_size": len(batch),
                            "attempt": attempt,
                            "duration_seconds": duration,
                        },
                    )


                    return embeddings


                except EmbeddingValidationError:
                    raise


                except Exception as exc:
                    last_error = exc
                    retry_after = self._extract_retry_after(exc)


                    is_rate_limit = self._is_rate_limit_error(exc)
                    is_retryable = self._is_retryable_error(exc)


                    self._record_metric(
                        "embedding_request_failed",
                        {
                            "model": self.model,
                            "batch_size": len(batch),
                            "attempt": attempt,
                            "rate_limited": is_rate_limit,
                        },
                    )


                    if attempt > self.max_retries:
                        break


                    if not is_retryable:
                        break


                    delay = self._calculate_backoff(
                        attempt=attempt,
                        retry_after=retry_after,
                    )


                    logger.warning(
                        "Embedding request failed; retrying "
                        "attempt=%s/%s delay_seconds=%.2f model=%s "
                        "batch_size=%s error=%s",
                        attempt,
                        self.max_retries,
                        delay,
                        self.model,
                        len(batch),
                        exc,
                    )


                    await asyncio.sleep(delay)


        logger.exception(
            "Embedding generation failed after retries model=%s "
            "batch_size=%s",
            self.model,
            len(batch),
        )


        if isinstance(last_error, EmbeddingError):
            raise last_error


        if self._is_rate_limit_error(last_error):
            raise EmbeddingRateLimitError(
                "Embedding provider rate limit exceeded."
            ) from last_error


        if last_error is not None:
            raise last_error


        raise EmbeddingProviderError(
            "Unable to generate embeddings after retries."
        )


    @staticmethod
    def _is_rate_limit_error(
        error: Exception | None,
    ) -> bool:
        """
        Determine whether an error represents provider rate limiting.


        Args:
            error: The provider error, if any.


        Returns:
            True when the provider returned HTTP 429.
        """
        if error is None:
            return False


        status = getattr(error, "status_code", None)


        return status == 429


    @staticmethod
    def _is_retryable_error(
        error: Exception | None,
    ) -> bool:
        """
        Determine whether an error is transient and retryable.


        Authentication, permission, validation, and billing failures are not
        retried.


        Args:
            error: The provider error, if any.


        Returns:
            True when the request may be retried.
        """
        if error is None:
            return False


        status = getattr(error, "status_code", None)


        return (
            status is None
            or status in {408, 409, 425, 429}
            or status >= 500
        )


    @staticmethod
    def _extract_retry_after(
        error: Exception | None,
    ) -> float | None:
        """
        Extract a provider-provided retry delay.


        Args:
            error: The provider error, if any.


        Returns:
            A non-negative retry delay in seconds, or None.
        """
        if error is None:
            return None


        response = getattr(error, "response", None)
        headers = getattr(response, "headers", None)


        if not headers:
            return None


        raw_value = (
            headers.get("Retry-After")
            or headers.get("retry-after")
        )


        if raw_value is None:
            return None


        try:
            return max(0.0, float(raw_value))
        except (TypeError, ValueError):
            return None


    def _calculate_backoff(
        self,
        attempt: int,
        retry_after: float | None,
    ) -> float:
        """
        Calculate the next retry delay.


        Honors Retry-After when present, then applies exponential backoff
        with jitter to avoid synchronized retries.


        Args:
            attempt: The failed attempt number, starting at 1.
            retry_after: Provider-provided delay in seconds, if available.


        Returns:
            The delay before the next attempt, in seconds.
        """
        if retry_after is not None:
            base_delay = retry_after
        else:
            base_delay = min(
                self.max_backoff_seconds,
                self.initial_backoff_seconds * (2 ** (attempt - 1)),
            )


        jitter = random.uniform(0.5, 1.5)


        return min(
            self.max_backoff_seconds,
            base_delay * jitter,
        )


    def _record_metric(
        self,
        event_name: str,
        attributes: dict[str, Any],
    ) -> None:
        """
        Record an optional observability event.


        Connect this to Prometheus, OpenTelemetry, Datadog, or an internal
        metrics pipeline.


        Args:
            event_name: Stable metric or event name.
            attributes: Non-sensitive event attributes.
        """
        if self.metrics_hook is None:
            return


        try:
            self.metrics_hook(event_name, attributes)
        except Exception:
            logger.exception(
                "Metrics hook failed for event=%s",
                event_name,
            )


embedding_service = EmbeddingService(
    model=settings.EMBEDDING_MODEL,
)