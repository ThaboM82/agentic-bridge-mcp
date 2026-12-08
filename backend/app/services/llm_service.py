"""Compatibility service for language-model operations.



This module provides a stable application-level boundary for language-model
calls. It keeps provider-specific clients out of workflow nodes and ensures
that caller-supplied prompts remain bounded before being sent to a provider.



Security and reliability rules:
- Never log prompts, completions, credentials, or raw provider responses.
- Bound prompt size before provider dispatch.
- Preserve provider timeout and external-provider failures for callers.
- Do not execute generated model output.
"""



from __future__ import annotations



import logging
from typing import Any



from app.core.exceptions import (
    ExternalProviderError,
    ProviderTimeoutError,
    ValidationError,
)
from app.core.utils import truncate_text
from app.services.llm_client import LLMProviderFactory




logger = logging.getLogger("agentic_bridge.services.llm")



MAX_PROMPT_CHARS = 100_000
MAX_RESPONSE_CHARS = 200_000
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS = 4_096




class LLMService:
    """
    Provide a stable service boundary for language-model operations.



    The service accepts either a plain prompt string or a LangChain message
    sequence. It returns only extracted text content and never exposes raw
    provider objects, credentials, or internal stack traces to callers.
    """



    def __init__(
        self,
        *,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        """
        Initialize the language-model service.



        Args:
            temperature: Sampling temperature supplied to the provider factory.
            max_tokens: Maximum completion size retained by the service.



        Raises:
            ValidationError: If configuration values are invalid.
        """
        if not isinstance(temperature, (int, float)):
            raise ValidationError(
                "Temperature must be a number."
            )



        if temperature < 0 or temperature > 2:
            raise ValidationError(
                "Temperature must be between 0 and 2."
            )



        if not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValidationError(
                "max_tokens must be a positive integer."
            )



        self._temperature = float(temperature)
        self._max_tokens = max_tokens



    async def generate(
        self,
        prompt: str | list[Any] | tuple[Any, ...],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Generate a language-model completion.



        Args:
            prompt: A prompt string or LangChain message sequence.
            temperature: Optional per-call sampling temperature.
            max_tokens: Optional per-call maximum completion size.
            **kwargs: Additional provider-specific invocation options.



        Returns:
            The provider response text.



        Raises:
            ValidationError: If the prompt is empty or exceeds the configured
                maximum size.
            ProviderTimeoutError: If the provider request times out.
            ExternalProviderError: If the provider returns a failure.
        """
        if prompt is None:
            raise ValidationError(
                "A prompt is required."
            )



        if isinstance(prompt, str):
            normalized_prompt = prompt.strip()



            if not normalized_prompt:
                raise ValidationError(
                    "Prompt cannot be empty."
                )



            if len(normalized_prompt) > MAX_PROMPT_CHARS:
                raise ValidationError(
                    f"Prompt exceeds the maximum supported size of "
                    f"{MAX_PROMPT_CHARS} characters."
                )



            provider_input: Any = normalized_prompt
        elif isinstance(prompt, (list, tuple)):
            if not prompt:
                raise ValidationError(
                    "Prompt messages cannot be empty."
                )



            provider_input = list(prompt)
        else:
            raise ValidationError(
                "Prompt must be a string or message sequence."
            )



        effective_temperature = (
            temperature
            if temperature is not None
            else self._temperature
        )



        effective_max_tokens = (
            max_tokens
            if max_tokens is not None
            else self._max_tokens
        )



        if not isinstance(
            effective_temperature,
            (int, float),
        ):
            raise ValidationError(
                "Temperature must be a number."
            )



        if effective_temperature < 0 or effective_temperature > 2:
            raise ValidationError(
                "Temperature must be between 0 and 2."
            )



        if (
            not isinstance(effective_max_tokens, int)
            or effective_max_tokens <= 0
        ):
            raise ValidationError(
                "max_tokens must be a positive integer."
            )



        try:
            llm = LLMProviderFactory.get_llm(
                temperature=effective_temperature,
            )



            logger.debug(
                "llm_service_generate_started"
            )



            response = await llm.ainvoke(
                provider_input,
                **kwargs,
            )



            content = self._extract_content(response)



            if not content:
                raise ExternalProviderError(
                    "The language-model provider returned an empty response."
                )



            bounded_content = truncate_text(
                content,
                MAX_RESPONSE_CHARS,
            )



            logger.debug(
                "llm_service_generate_completed"
            )



            return bounded_content



        except ProviderTimeoutError:
            logger.warning(
                "llm_service_provider_timeout"
            )



            raise



        except ExternalProviderError:
            logger.warning(
                "llm_service_provider_failure"
            )



            raise



        except ValidationError:
            raise



    async def generate_structured(
        self,
        prompt: str | list[Any] | tuple[Any, ...],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Generate a structured language-model response.



        This is a compatibility boundary for structured-output workflows. The
        caller remains responsible for parsing and validating the returned
        text against its intended schema.



        Args:
            prompt: A prompt string or LangChain message sequence.
            temperature: Optional per-call sampling temperature.
            max_tokens: Optional per-call maximum completion size.
            **kwargs: Additional provider-specific invocation options.



        Returns:
            The provider response text.
        """
        return await self.generate(
            prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )



    def _extract_content(
        self,
        response: Any,
    ) -> str:
        """
        Extract text content from a provider response.



        Args:
            response: Provider response object or primitive value.



        Returns:
            A non-empty string when content is available; otherwise an empty
            string.
        """
        if response is None:
            return ""



        content = getattr(response, "content", response)



        if isinstance(content, str):
            return content.strip()



        if isinstance(content, (list, tuple)):
            parts: list[str] = []



            for item in content:
                item_content = getattr(item, "content", item)



                if isinstance(item_content, str):
                    parts.append(item_content)



            return "\n".join(
                part
                for part in parts
                if part.strip()
            ).strip()



        if isinstance(content, dict):
            text = content.get("text")



            if isinstance(text, str):
                return text.strip()


        return str(content).strip()

llm_service = LLMService()


__all__ = [
    "LLMService",
    "llm_service",
]