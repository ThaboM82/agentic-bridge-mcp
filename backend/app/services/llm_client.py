"""LLM provider factory for AgenticBridge.

Builds LangChain chat models for the supported providers (OpenAI,
Anthropic, and a local Ollama server) with validated configuration,
bounded timeouts, and structured, credential-free logging.

Design notes:
- Provider SDKs are imported lazily on first use. Importing this module
  must stay cheap because it sits on the application's import path.
- Configuration is read from the process environment at call time, so
  changes made during startup or tests are reflected on the next call.
- API keys are never logged, returned in metadata, or included in
  exception messages.
- Hosted providers fail closed when credentials are missing. Ollama needs
  no API key; its endpoint is validated instead.
- Optional Ollama arguments are dropped, with a warning, when the
  installed ``langchain-ollama`` release does not support them.
"""

from __future__ import annotations

import ipaddress
import logging
import os
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urlsplit, urlunsplit
from urllib.request import urlopen

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

logger = logging.getLogger("agentic_bridge.services.llm_client")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_PROVIDER: Final = "openai"
DEFAULT_TEMPERATURE: Final = 0.1
DEFAULT_MAX_RETRIES: Final = 3
DEFAULT_TIMEOUT_SECONDS: Final = 90
DEFAULT_MAX_OUTPUT_TOKENS: Final = 4_096
DEFAULT_OLLAMA_BASE_URL: Final = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL: Final = "llama3.2"

_MAX_RETRIES_LIMIT: Final = 10
_MAX_TIMEOUT_SECONDS_LIMIT: Final = 600
_MAX_OUTPUT_TOKENS_LIMIT: Final = 200_000
_CONNECTIVITY_TIMEOUT_SECONDS: Final = 2.0

# Ollama constructor arguments that older langchain-ollama releases may lack.
_OLLAMA_OPTIONAL_ARGUMENTS: Final = (
    "client_kwargs",
    "validate_model_on_init",
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class LLMConfigurationError(ValueError):
    """Raised when LLM configuration is missing, invalid, or unsupported.

    Subclasses ``ValueError`` so existing callers that catch ``ValueError``
    for unsupported providers keep working.
    """


class LLMProviderUnavailableError(RuntimeError):
    """Raised when a provider SDK cannot be imported."""


# ---------------------------------------------------------------------------
# Provider registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ProviderSpec:
    """Static description of a supported LLM provider."""

    name: str
    module_name: str
    class_name: str
    model_envs: tuple[str, ...]
    default_model: str
    max_temperature: float
    api_key_env: str | None = None

    @property
    def requires_api_key(self) -> bool:
        """Return whether the provider authenticates with an API key."""
        return self.api_key_env is not None


_PROVIDERS: Final[dict[str, _ProviderSpec]] = {
    "openai": _ProviderSpec(
        name="openai",
        module_name="langchain_openai",
        class_name="ChatOpenAI",
        model_envs=("OPENAI_MODEL_NAME", "OPENAI_MODEL"),
        default_model="gpt-4o",
        max_temperature=2.0,
        api_key_env="OPENAI_API_KEY",
    ),
    "anthropic": _ProviderSpec(
        name="anthropic",
        module_name="langchain_anthropic",
        class_name="ChatAnthropic",
        model_envs=("ANTHROPIC_MODEL_NAME", "ANTHROPIC_MODEL"),
        default_model="claude-3-5-sonnet-20241022",
        max_temperature=1.0,
        api_key_env="ANTHROPIC_API_KEY",
    ),
    "ollama": _ProviderSpec(
        name="ollama",
        module_name="langchain_ollama",
        class_name="ChatOllama",
        model_envs=("OLLAMA_MODEL_NAME", "OLLAMA_MODEL"),
        default_model=DEFAULT_OLLAMA_MODEL,
        max_temperature=1.0,
        api_key_env=None,
    ),
}

SUPPORTED_PROVIDERS: Final = tuple(_PROVIDERS)

_LAZY_CLASSES: Final[dict[str, str]] = {
    spec.class_name: spec.module_name for spec in _PROVIDERS.values()
}


# ---------------------------------------------------------------------------
# Lazy provider class loading
# ---------------------------------------------------------------------------


def _load_class(class_name: str) -> Any:
    """Return a provider chat class, importing its SDK on first use.

    The class is cached in module globals. Tests may replace the cached
    value, for example ``monkeypatch.setitem(module.__dict__, name, fake)``.
    """
    cached = globals().get(class_name)
    if cached is not None:
        return cached

    module_name = _LAZY_CLASSES[class_name]
    package_name = module_name.replace("_", "-")

    try:
        module = import_module(module_name)
        loaded = getattr(module, class_name)
    except (ImportError, AttributeError) as exc:
        logger.error(
            "llm_provider_import_failed",
            extra={"provider_module": module_name},
        )
        raise LLMProviderUnavailableError(
            f"The '{module_name}' package is required but could not be "
            f"imported. Install it with: pip install {package_name}"
        ) from exc

    globals()[class_name] = loaded
    return loaded


def __getattr__(name: str) -> Any:
    """Expose provider chat classes lazily for legacy imports and tests."""
    if name in _LAZY_CLASSES:
        return _load_class(name)

    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}"
    )


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------


def _env_str(*names: str, default: str = "") -> str:
    """Return the first non-blank environment value among ``names``."""
    for name in names:
        value = os.getenv(name)
        if value is not None and value.strip():
            return value.strip()

    return default


def _env_int(
    name: str,
    default: int,
    *,
    minimum: int,
    maximum: int,
) -> int:
    """Read a bounded integer from the environment, else use ``default``."""
    raw = os.getenv(name)

    if raw is None or not raw.strip():
        return default

    try:
        value = int(raw.strip())
    except ValueError:
        logger.warning(
            "llm_config_invalid_integer",
            extra={"env_var": name, "fallback": default},
        )
        return default

    if not minimum <= value <= maximum:
        logger.warning(
            "llm_config_integer_out_of_range",
            extra={
                "env_var": name,
                "minimum": minimum,
                "maximum": maximum,
                "fallback": default,
            },
        )
        return default

    return value


def _validate_int_option(
    value: Any,
    *,
    field: str,
    minimum: int,
    maximum: int,
) -> int:
    """Validate an explicit integer option supplied by the caller."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise LLMConfigurationError(
            f"{field} must be an integer between {minimum} and {maximum}."
        )

    return value


def _validate_temperature(value: Any, *, maximum: float) -> float:
    """Validate a sampling temperature for the selected provider."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LLMConfigurationError("temperature must be a number.")

    temperature = float(value)

    if not 0.0 <= temperature <= maximum:
        raise LLMConfigurationError(
            f"temperature must be between 0.0 and {maximum} "
            "for this provider."
        )

    return temperature


def _resolve_provider(provider: str | None) -> _ProviderSpec:
    """Resolve and validate the requested provider name."""
    if provider is None:
        raw = _env_str("DEFAULT_LLM_PROVIDER", default=DEFAULT_PROVIDER)
    elif isinstance(provider, str):
        raw = provider
    else:
        raise LLMConfigurationError("provider must be a string.")

    name = raw.strip().lower()
    spec = _PROVIDERS.get(name)

    if spec is None:
        message = (
            f"Unsupported LLM provider requested: '{name}'. "
            f"Supported providers: {', '.join(SUPPORTED_PROVIDERS)}."
        )
        logger.error(
            "llm_provider_unsupported",
            extra={"requested_provider": name},
        )
        raise LLMConfigurationError(message)

    return spec


# ---------------------------------------------------------------------------
# Ollama endpoint handling
# ---------------------------------------------------------------------------


def _is_loopback_host(host: str) -> bool:
    """Return whether ``host`` refers to the local machine."""
    if host.lower() == "localhost":
        return True

    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _resolve_ollama_base_url(explicit: str | None = None) -> str:
    """Resolve and validate the Ollama server URL.

    Resolution order: explicit argument, ``OLLAMA_BASE_URL``,
    ``OLLAMA_HOST``, then ``http://localhost:11434``.

    ``OLLAMA_HOST`` is also used by the Ollama server as its bind address,
    so bare ``host:port`` values and unspecified addresses such as
    ``0.0.0.0`` are normalized to usable client URLs. Credentials embedded
    in the URL are rejected so they cannot leak into logs.

    Raises:
        LLMConfigurationError: If the URL is malformed or unsafe.
    """
    if explicit is not None and not isinstance(explicit, str):
        raise LLMConfigurationError("base_url must be a string.")

    raw = (
        explicit.strip()
        if explicit is not None
        else _env_str(
            "OLLAMA_BASE_URL",
            "OLLAMA_HOST",
            default=DEFAULT_OLLAMA_BASE_URL,
        )
    )

    if not raw:
        raise LLMConfigurationError("The Ollama base URL cannot be empty.")

    if raw.startswith(":"):
        raw = f"127.0.0.1{raw}"

    if "://" not in raw:
        raw = f"http://{raw}"

    try:
        parsed = urlsplit(raw)
        port = parsed.port
    except ValueError as exc:
        raise LLMConfigurationError(
            "The Ollama base URL is not a valid URL."
        ) from exc

    host = parsed.hostname

    if parsed.scheme not in {"http", "https"} or not host:
        raise LLMConfigurationError(
            "The Ollama base URL must be an http:// or https:// URL."
        )

    if parsed.username or parsed.password:
        raise LLMConfigurationError(
            "Do not embed credentials in the Ollama base URL."
        )

    if host in {"0.0.0.0", "::"}:
        host = "127.0.0.1"

    netloc = f"[{host}]" if ":" in host else host

    if port is not None:
        netloc = f"{netloc}:{port}"

    return urlunsplit(
        (parsed.scheme, netloc, parsed.path.rstrip("/"), "", "")
    )


def _warn_if_remote_plaintext(base_url: str) -> None:
    """Warn when Ollama traffic would cross the network without TLS."""
    parsed = urlsplit(base_url)

    if parsed.scheme == "http" and not _is_loopback_host(
        parsed.hostname or ""
    ):
        logger.warning(
            "llm_ollama_remote_endpoint_without_tls",
            extra={"host": parsed.hostname},
        )


def _check_ollama_reachable(base_url: str) -> bool:
    """Return whether an Ollama server answers at ``base_url``."""
    try:
        with urlopen(  # noqa: S310 - scheme validated as http/https
            base_url,
            timeout=_CONNECTIVITY_TIMEOUT_SECONDS,
        ) as response:
            return 200 <= response.status < 300
    except (OSError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Constructor argument assembly
# ---------------------------------------------------------------------------


def _declared_fields(chat_class: Any) -> Any:
    """Return a chat class's declared pydantic fields, if it exposes any."""
    for attribute in ("model_fields", "__fields__"):
        fields = getattr(chat_class, attribute, None)

        if fields:
            return fields

    return None


def _drop_unsupported_optional_arguments(
    chat_class: Any,
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Remove optional Ollama arguments the installed class does not accept.

    Older ``langchain-ollama`` releases lack some options and reject
    unknown arguments. Each dropped argument is logged as a warning. When
    ``client_kwargs`` is dropped, the configured timeout is not applied to
    Ollama requests.

    Classes that expose no declared fields, such as test doubles, receive
    every argument unchanged.
    """
    fields = _declared_fields(chat_class)

    if fields is None:
        return kwargs

    filtered = dict(kwargs)

    for name in _OLLAMA_OPTIONAL_ARGUMENTS:
        if name in filtered and name not in fields:
            del filtered[name]
            logger.warning(
                "llm_ollama_argument_unsupported",
                extra={"argument": name},
            )

    return filtered


def _constructor_kwargs(
    spec: _ProviderSpec,
    *,
    model: str,
    temperature: float,
    api_key: str,
    timeout: int,
    retries: int,
    max_tokens: int,
    base_url: str | None,
    validate_model_on_init: bool,
) -> dict[str, Any]:
    """Build provider-specific chat model constructor arguments."""
    if spec.name == "ollama":
        kwargs: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "num_predict": max_tokens,
            "base_url": base_url,
            "client_kwargs": {"timeout": timeout},
        }

        if validate_model_on_init:
            kwargs["validate_model_on_init"] = True

        return kwargs

    return {
        "model": model,
        "temperature": temperature,
        "api_key": api_key or None,
        "max_retries": retries,
        "timeout": timeout,
        "max_tokens": max_tokens,
    }


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class LLMProviderFactory:
    """Factory for configured LangChain chat models.

    Supports OpenAI, Anthropic, and a local Ollama server with credential
    or endpoint validation, bounded timeouts, and credential-free
    structured logging.
    """

    @staticmethod
    def get_llm(
        provider: str | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        model_name: str | None = None,
        api_key: str | None = None,
        *,
        require_api_key: bool = True,
        timeout_seconds: int | None = None,
        max_retries: int | None = None,
        max_tokens: int | None = None,
        base_url: str | None = None,
        validate_model_on_init: bool = False,
    ) -> BaseChatModel:
        """Create a configured LangChain chat model.

        Args:
            provider: ``"openai"``, ``"anthropic"``, or ``"ollama"``.
                Defaults to ``DEFAULT_LLM_PROVIDER``, then OpenAI.
            temperature: Sampling temperature. The valid range depends on
                the provider (0-2 for OpenAI, 0-1 for Anthropic and
                Ollama).
            model_name: Model override. Defaults to the provider's model
                environment variable, then the built-in default.
            api_key: Explicit API key for hosted providers. Ignored, with
                a warning, for Ollama.
            require_api_key: For hosted providers, raise when no key is
                configured. When false, log a warning and continue.
            timeout_seconds: Request timeout. Defaults to
                ``LLM_REQUEST_TIMEOUT_SECONDS``, then 90.
            max_retries: Retry count for hosted providers. Defaults to
                ``LLM_MAX_RETRIES``, then 3. Ollama's client has no retry
                setting, so this is not applied there.
            max_tokens: Maximum output tokens. Defaults to
                ``LLM_MAX_OUTPUT_TOKENS``, then 4096. Sent to Ollama as
                ``num_predict``.
            base_url: Ollama server URL. Only valid for ``"ollama"``.
                Defaults to ``OLLAMA_BASE_URL``, ``OLLAMA_HOST``, then
                ``http://localhost:11434``.
            validate_model_on_init: For Ollama, verify at construction
                that the model is available on the server. This contacts
                the server, so it is off by default. Ignored, with a
                warning, if the installed ``langchain-ollama`` release
                does not support it.

        Returns:
            A configured LangChain chat model instance.

        Raises:
            LLMConfigurationError: If configuration is invalid, the
                provider is unsupported, or a required key is missing.
            LLMProviderUnavailableError: If the provider SDK is not
                installed.
        """
        spec = _resolve_provider(provider)

        resolved_temperature = _validate_temperature(
            temperature,
            maximum=spec.max_temperature,
        )

        if model_name is not None and (
            not isinstance(model_name, str) or not model_name.strip()
        ):
            raise LLMConfigurationError(
                "model_name must be a non-empty string."
            )

        if api_key is not None and not isinstance(api_key, str):
            raise LLMConfigurationError("api_key must be a string.")

        if base_url is not None and spec.name != "ollama":
            raise LLMConfigurationError(
                "base_url is only supported for the 'ollama' provider."
            )

        resolved_model = (
            model_name.strip()
            if model_name is not None
            else _env_str(*spec.model_envs, default=spec.default_model)
        )

        resolved_key = ""
        resolved_base_url: str | None = None

        if spec.requires_api_key:
            assert spec.api_key_env is not None

            resolved_key = (
                api_key.strip()
                if api_key is not None
                else _env_str(spec.api_key_env)
            )

            if not resolved_key:
                if require_api_key:
                    logger.error(
                        "llm_api_key_missing",
                        extra={"provider": spec.name},
                    )
                    raise LLMConfigurationError(
                        f"{spec.api_key_env} is not configured for the "
                        f"'{spec.name}' provider."
                    )

                logger.warning(
                    "llm_api_key_missing_continuing",
                    extra={"provider": spec.name},
                )
        else:
            if api_key:
                logger.warning(
                    "llm_api_key_ignored",
                    extra={"provider": spec.name},
                )

            resolved_base_url = _resolve_ollama_base_url(base_url)
            _warn_if_remote_plaintext(resolved_base_url)

        resolved_timeout = (
            _validate_int_option(
                timeout_seconds,
                field="timeout_seconds",
                minimum=1,
                maximum=_MAX_TIMEOUT_SECONDS_LIMIT,
            )
            if timeout_seconds is not None
            else _env_int(
                "LLM_REQUEST_TIMEOUT_SECONDS",
                DEFAULT_TIMEOUT_SECONDS,
                minimum=1,
                maximum=_MAX_TIMEOUT_SECONDS_LIMIT,
            )
        )

        resolved_retries = (
            _validate_int_option(
                max_retries,
                field="max_retries",
                minimum=0,
                maximum=_MAX_RETRIES_LIMIT,
            )
            if max_retries is not None
            else _env_int(
                "LLM_MAX_RETRIES",
                DEFAULT_MAX_RETRIES,
                minimum=0,
                maximum=_MAX_RETRIES_LIMIT,
            )
        )

        resolved_max_tokens = (
            _validate_int_option(
                max_tokens,
                field="max_tokens",
                minimum=1,
                maximum=_MAX_OUTPUT_TOKENS_LIMIT,
            )
            if max_tokens is not None
            else _env_int(
                "LLM_MAX_OUTPUT_TOKENS",
                DEFAULT_MAX_OUTPUT_TOKENS,
                minimum=1,
                maximum=_MAX_OUTPUT_TOKENS_LIMIT,
            )
        )

        chat_class = _load_class(spec.class_name)

        constructor_kwargs = _constructor_kwargs(
            spec,
            model=resolved_model,
            temperature=resolved_temperature,
            api_key=resolved_key,
            timeout=resolved_timeout,
            retries=resolved_retries,
            max_tokens=resolved_max_tokens,
            base_url=resolved_base_url,
            validate_model_on_init=validate_model_on_init,
        )

        if spec.name == "ollama":
            constructor_kwargs = _drop_unsupported_optional_arguments(
                chat_class,
                constructor_kwargs,
            )

        try:
            llm = chat_class(**constructor_kwargs)
        except (TypeError, ValueError) as exc:
            logger.error(
                "llm_client_initialization_failed",
                extra={
                    "provider": spec.name,
                    "model": resolved_model,
                    "error_type": type(exc).__name__,
                },
            )
            raise LLMConfigurationError(
                f"Failed to initialize the '{spec.name}' chat model. "
                "Check the model name and provider configuration."
            ) from exc

        logger.info(
            "llm_client_initialized",
            extra={
                "provider": spec.name,
                "model": resolved_model,
                "temperature": resolved_temperature,
                "timeout_seconds": resolved_timeout,
                "max_retries": resolved_retries,
                "max_output_tokens": resolved_max_tokens,
                "endpoint_host": (
                    urlsplit(resolved_base_url).hostname
                    if resolved_base_url
                    else None
                ),
            },
        )

        return llm

    @staticmethod
    def list_providers() -> tuple[str, ...]:
        """Return the supported provider names."""
        return SUPPORTED_PROVIDERS

    @staticmethod
    def validate_configuration(
        provider: str | None = None,
        *,
        check_connectivity: bool = False,
    ) -> dict[str, Any]:
        """Check provider readiness without importing provider SDKs.

        Intended for startup and health checks. Never includes credentials.

        Args:
            provider: Provider to check. Defaults like ``get_llm``.
            check_connectivity: For Ollama, also test that the server
                answers. Makes a short network request, so it is off by
                default.

        Returns:
            A dictionary with ``provider``, ``model``, ``sdk_installed``,
            ``configured``, and an overall ``ready`` flag. Ollama adds
            ``reachable`` when connectivity was checked.

        Raises:
            LLMConfigurationError: If the provider is unsupported or the
                Ollama URL is invalid.
        """
        spec = _resolve_provider(provider)

        try:
            sdk_installed = find_spec(spec.module_name) is not None
        except (ImportError, ValueError):
            sdk_installed = False

        result: dict[str, Any] = {
            "provider": spec.name,
            "model": _env_str(*spec.model_envs, default=spec.default_model),
            "sdk_installed": sdk_installed,
        }

        if spec.requires_api_key:
            assert spec.api_key_env is not None
            configured = bool(_env_str(spec.api_key_env))
            result["api_key_configured"] = configured
            result["configured"] = configured
            result["ready"] = configured and sdk_installed
            return result

        base_url = _resolve_ollama_base_url()
        result["configured"] = True
        result["endpoint_is_local"] = _is_loopback_host(
            urlsplit(base_url).hostname or ""
        )

        ready = sdk_installed

        if check_connectivity:
            reachable = _check_ollama_reachable(base_url)
            result["reachable"] = reachable
            ready = ready and reachable

        result["ready"] = ready
        return result

    @staticmethod
    def get_client_metadata() -> dict[str, Any]:
        """Return non-sensitive LLM configuration and readiness status."""
        default_provider = _env_str(
            "DEFAULT_LLM_PROVIDER",
            default=DEFAULT_PROVIDER,
        ).lower()

        return {
            "openai_configured": bool(_env_str("OPENAI_API_KEY")),
            "anthropic_configured": bool(_env_str("ANTHROPIC_API_KEY")),
            "ollama_configured": bool(
                _env_str("OLLAMA_BASE_URL", "OLLAMA_HOST")
            ),
            "default_provider": default_provider,
            "default_provider_supported": default_provider in _PROVIDERS,
            "supported_providers": list(SUPPORTED_PROVIDERS),
            "timeout_seconds": _env_int(
                "LLM_REQUEST_TIMEOUT_SECONDS",
                DEFAULT_TIMEOUT_SECONDS,
                minimum=1,
                maximum=_MAX_TIMEOUT_SECONDS_LIMIT,
            ),
            "max_retries": _env_int(
                "LLM_MAX_RETRIES",
                DEFAULT_MAX_RETRIES,
                minimum=0,
                maximum=_MAX_RETRIES_LIMIT,
            ),
        }


__all__ = [
    "DEFAULT_PROVIDER",
    "LLMConfigurationError",
    "LLMProviderFactory",
    "LLMProviderUnavailableError",
    "SUPPORTED_PROVIDERS",
]