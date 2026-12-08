#!/usr/bin/env python
"""Live smoke test for the Ollama provider. Requires a running server.

Runs an ordered series of checks against a real Ollama server and reports
each as PASS, FAIL, WARN, or SKIP:

1. The ``langchain-ollama`` package is installed.
2. The factory configuration resolves and the endpoint URL is valid.
3. The server answers and reports its version.
4. The requested model is available on the server.
5. The factory builds a chat client (capturing factory warnings).
6. Repeated invocations succeed (cold versus warm latency).
7. Optional: streaming yields tokens.
8. Optional: a missing model fails cleanly instead of hanging.

No credentials are used or printed. A throwaway signing key is set for
this process only when none is configured, because importing the
application package validates one.

Exit codes:
    0  all required checks passed
    1  package or configuration problem
    2  server unreachable
    3  requested model not available
    4  invocation or streaming failed

Examples:
    python scripts/smoke_ollama.py
    python scripts/smoke_ollama.py llama3.2 --runs 3
    python scripts/smoke_ollama.py llama3.2 --stream --check-errors --json
    python scripts/smoke_ollama.py --base-url http://127.0.0.1:11500
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from importlib import metadata
from importlib.util import find_spec
from typing import Any
from urllib.request import urlopen

EXIT_OK = 0
EXIT_CONFIG = 1
EXIT_UNREACHABLE = 2
EXIT_MODEL_MISSING = 3
EXIT_INVOKE = 4

DEFAULT_PROMPT = "Reply with the single word: ready"
DEFAULT_EXPECTED = "ready"
FACTORY_LOGGER = "agentic_bridge.services.llm_client"
HTTP_TIMEOUT_SECONDS = 5.0
MISSING_MODEL_NAME = "smoke-test-model-that-does-not-exist"


# ---------------------------------------------------------------------------
# Result reporting
# ---------------------------------------------------------------------------


@dataclass
class StepResult:
    """Outcome of one smoke-test step."""

    name: str
    status: str
    detail: str = ""
    seconds: float | None = None


class Reporter:
    """Collects and prints step results."""

    def __init__(self, *, quiet: bool) -> None:
        self.results: list[StepResult] = []
        self._quiet = quiet

    def add(
        self,
        name: str,
        status: str,
        detail: str = "",
        seconds: float | None = None,
    ) -> StepResult:
        result = StepResult(name, status, detail, seconds)
        self.results.append(result)

        if not self._quiet:
            timing = f" ({seconds:.2f}s)" if seconds is not None else ""
            suffix = f" - {detail}" if detail else ""
            print(f"[{status:<4}] {name}{timing}{suffix}")

        return result

    @property
    def failed(self) -> bool:
        return any(result.status == "FAIL" for result in self.results)


class WarningCollector(logging.Handler):
    """Captures factory warning events so they can be shown in the report."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.events: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.events.append(record.getMessage())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def http_get_json(url: str) -> dict[str, Any]:
    """GET a JSON document from a validated http(s) URL."""
    with urlopen(  # noqa: S310 - URL validated by the factory resolver
        url,
        timeout=HTTP_TIMEOUT_SECONDS,
    ) as response:
        return json.loads(response.read().decode("utf-8"))


def model_is_available(target: str, available: list[str]) -> bool:
    """Match a model name, treating a missing tag as ``:latest``."""
    candidates = {target}

    if ":" not in target:
        candidates.add(f"{target}:latest")

    return any(name in candidates for name in available)


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live smoke test for the Ollama LLM provider.",
    )
    parser.add_argument(
        "model",
        nargs="?",
        default=None,
        help="Model name, for example llama3.2. Defaults to the "
        "factory's configured model.",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Ollama server URL. Defaults to OLLAMA_BASE_URL, "
        "OLLAMA_HOST, then http://localhost:11434.",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument(
        "--expect",
        default=DEFAULT_EXPECTED,
        help="Text the reply should contain (case-insensitive). "
        "A mismatch is a warning, not a failure. Use '' to disable.",
    )
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Also test token streaming.",
    )
    parser.add_argument(
        "--check-errors",
        action="store_true",
        help="Also confirm a missing model fails cleanly.",
    )
    parser.add_argument(
        "--validate-model",
        action="store_true",
        help="Ask the client to verify the model on construction.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print a machine-readable report instead of text lines.",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--no-secret-shim",
        action="store_true",
        help="Do not set a throwaway SECRET_KEY when none is configured.",
    )

    arguments = parser.parse_args(argv)

    if not 1 <= arguments.runs <= 20:
        parser.error("--runs must be between 1 and 20.")

    return arguments


def finish(
    reporter: Reporter,
    arguments: argparse.Namespace,
    exit_code: int,
) -> int:
    """Print the summary or JSON report and return the exit code."""
    if arguments.json:
        print(
            json.dumps(
                {
                    "exit_code": exit_code,
                    "ok": exit_code == EXIT_OK,
                    "steps": [asdict(item) for item in reporter.results],
                },
                indent=2,
            )
        )
        return exit_code

    counts: dict[str, int] = {}

    for item in reporter.results:
        counts[item.status] = counts.get(item.status, 0) + 1

    summary = ", ".join(
        f"{count} {status}" for status, count in sorted(counts.items())
    )
    verdict = "OK" if exit_code == EXIT_OK else f"FAILED (exit {exit_code})"
    print(f"\nResult: {verdict} - {summary}")

    return exit_code


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    reporter = Reporter(quiet=arguments.json)

    logging.basicConfig(
        level=logging.DEBUG if arguments.verbose else logging.ERROR,
        format="%(levelname)s %(name)s: %(message)s",
    )

    collector = WarningCollector()
    logging.getLogger(FACTORY_LOGGER).addHandler(collector)

    if (
        not arguments.no_secret_shim
        and not os.getenv("SECRET_KEY")
        and not os.getenv("JWT_SECRET_KEY")
    ):
        os.environ["SECRET_KEY"] = (
            "smoke-test-only-key-0123456789-abcdefghijklmnop"
        )

    # Step 1: package installed.
    if find_spec("langchain_ollama") is None:
        reporter.add(
            "langchain-ollama installed",
            "FAIL",
            "package not found; install a version compatible with your "
            "langchain-core release",
        )
        return finish(reporter, arguments, EXIT_CONFIG)

    try:
        package_version = metadata.version("langchain-ollama")
    except metadata.PackageNotFoundError:
        package_version = "unknown"

    reporter.add(
        "langchain-ollama installed",
        "PASS",
        f"version {package_version}",
    )

    try:
        from app.services.llm_client import (
            LLMConfigurationError,
            LLMProviderFactory,
            LLMProviderUnavailableError,
            _resolve_ollama_base_url,
        )
    except Exception as exc:  # noqa: BLE001 - report any import failure
        reporter.add(
            "import application client",
            "FAIL",
            f"{type(exc).__name__}: {exc}",
        )
        return finish(reporter, arguments, EXIT_CONFIG)

    # Step 2: configuration.
    try:
        status = LLMProviderFactory.validate_configuration("ollama")
        base_url = _resolve_ollama_base_url(arguments.base_url)
    except LLMConfigurationError as exc:
        reporter.add("configuration", "FAIL", str(exc))
        return finish(reporter, arguments, EXIT_CONFIG)

    target_model = arguments.model or status["model"]
    reporter.add(
        "configuration",
        "PASS",
        f"endpoint {base_url}, model {target_model}, "
        f"local={status.get('endpoint_is_local')}",
    )

    # Step 3: server reachable.
    started = time.perf_counter()

    try:
        version_info = http_get_json(f"{base_url}/api/version")
    except Exception as exc:  # noqa: BLE001 - network errors vary widely
        reporter.add(
            "server reachable",
            "FAIL",
            f"{type(exc).__name__}; is Ollama running at {base_url}?",
        )
        return finish(reporter, arguments, EXIT_UNREACHABLE)

    reporter.add(
        "server reachable",
        "PASS",
        f"Ollama {version_info.get('version', 'unknown')}",
        time.perf_counter() - started,
    )

    # Step 4: model available.
    try:
        tags = http_get_json(f"{base_url}/api/tags")
        available = [
            str(item.get("name", "")) for item in tags.get("models", [])
        ]
    except Exception as exc:  # noqa: BLE001
        reporter.add(
            "model available",
            "FAIL",
            f"could not list models: {type(exc).__name__}",
        )
        return finish(reporter, arguments, EXIT_UNREACHABLE)

    if not model_is_available(target_model, available):
        shown = ", ".join(available) if available else "none installed"
        reporter.add(
            "model available",
            "FAIL",
            f"'{target_model}' not found (available: {shown}); "
            f"run: ollama pull {target_model}",
        )
        return finish(reporter, arguments, EXIT_MODEL_MISSING)

    reporter.add("model available", "PASS", target_model)

    # Step 5: build the client.
    started = time.perf_counter()

    try:
        llm = LLMProviderFactory.get_llm(
            "ollama",
            model_name=target_model,
            base_url=arguments.base_url,
            temperature=arguments.temperature,
            max_tokens=arguments.max_tokens,
            timeout_seconds=arguments.timeout,
            validate_model_on_init=arguments.validate_model,
        )
    except (LLMConfigurationError, LLMProviderUnavailableError) as exc:
        reporter.add("build client", "FAIL", str(exc))
        return finish(reporter, arguments, EXIT_CONFIG)

    warnings = sorted(set(collector.events))
    reporter.add(
        "build client",
        "WARN" if warnings else "PASS",
        "factory warnings: " + ", ".join(warnings)
        if warnings
        else type(llm).__name__,
        time.perf_counter() - started,
    )

    # Step 6: repeated invocations.
    durations: list[float] = []

    for run in range(1, arguments.runs + 1):
        started = time.perf_counter()

        try:
            reply = llm.invoke(arguments.prompt)
        except Exception as exc:  # noqa: BLE001
            reporter.add(
                f"invoke run {run}/{arguments.runs}",
                "FAIL",
                f"{type(exc).__name__}: {exc}",
                time.perf_counter() - started,
            )
            return finish(reporter, arguments, EXIT_INVOKE)

        elapsed = time.perf_counter() - started
        durations.append(elapsed)
        text = str(reply.content).strip()

        if not text:
            reporter.add(
                f"invoke run {run}/{arguments.runs}",
                "FAIL",
                "empty reply",
                elapsed,
            )
            return finish(reporter, arguments, EXIT_INVOKE)

        matches = (
            not arguments.expect
            or arguments.expect.lower() in text.lower()
        )
        preview = text.replace("\n", " ")[:80]
        label = "cold" if run == 1 else "warm"

        reporter.add(
            f"invoke run {run}/{arguments.runs} ({label})",
            "PASS" if matches else "WARN",
            f"reply: {preview!r}"
            + ("" if matches else f" (expected to contain {arguments.expect!r})"),
            elapsed,
        )

    if len(durations) > 1:
        warm = durations[1:]
        reporter.add(
            "latency",
            "PASS",
            f"cold {durations[0]:.2f}s, warm avg "
            f"{statistics.mean(warm):.2f}s "
            f"(min {min(warm):.2f}s, max {max(warm):.2f}s)",
        )

    # Step 7: streaming.
    if arguments.stream:
        started = time.perf_counter()
        first_token_at: float | None = None
        chunks = 0

        try:
            for chunk in llm.stream(arguments.prompt):
                if str(chunk.content):
                    chunks += 1

                    if first_token_at is None:
                        first_token_at = time.perf_counter() - started
        except Exception as exc:  # noqa: BLE001
            reporter.add(
                "streaming",
                "FAIL",
                f"{type(exc).__name__}: {exc}",
                time.perf_counter() - started,
            )
            return finish(reporter, arguments, EXIT_INVOKE)

        total = time.perf_counter() - started

        if chunks == 0:
            reporter.add("streaming", "FAIL", "no content chunks", total)
            return finish(reporter, arguments, EXIT_INVOKE)

        reporter.add(
            "streaming",
            "PASS",
            f"{chunks} chunks, first token after {first_token_at:.2f}s",
            total,
        )
    else:
        reporter.add("streaming", "SKIP", "use --stream to enable")

    # Step 8: error path.
    if arguments.check_errors:
        started = time.perf_counter()

        try:
            broken = LLMProviderFactory.get_llm(
                "ollama",
                model_name=MISSING_MODEL_NAME,
                base_url=arguments.base_url,
                max_tokens=8,
                timeout_seconds=min(arguments.timeout, 30),
            )
            broken.invoke(arguments.prompt)
        except Exception as exc:  # noqa: BLE001 - any clean error is a pass
            reporter.add(
                "missing model fails cleanly",
                "PASS",
                type(exc).__name__,
                time.perf_counter() - started,
            )
        else:
            reporter.add(
                "missing model fails cleanly",
                "FAIL",
                "invocation unexpectedly succeeded",
                time.perf_counter() - started,
            )
            return finish(reporter, arguments, EXIT_INVOKE)
    else:
        reporter.add("missing model fails cleanly", "SKIP", "use --check-errors")

    return finish(reporter, arguments, EXIT_OK)


if __name__ == "__main__":
    raise SystemExit(main())