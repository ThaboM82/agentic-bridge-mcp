#!/usr/bin/env python
"""PostgreSQL connectivity check for deploy pipelines, containers and local dev.

Connects with asyncpg, runs ``select 1``, reports latency, server version and
database name, and optionally verifies that named tables exist.

Usage::

    python scripts/db_check.py
    python scripts/db_check.py --timeout 3 --retries 5 --json
    python scripts/db_check.py --expect-table public.users --expect-table public.jobs

Configuration:
    DATABASE_URL  Connection string. SQLAlchemy-style ``postgresql+asyncpg://``
                  URLs are accepted; the ``+asyncpg`` suffix is stripped.
                  Prefer the environment variable to ``--dsn``: command-line
                  arguments are visible in process listings.

Exit codes:
    0    Database reachable and all checks passed.
    1    Connection or check failed (after any retries).
    2    Configuration error (missing or invalid DSN, bad arguments, asyncpg
         not installed).
    130  Interrupted.

Credentials are never printed. Error text is scrubbed of the password and DSN
on a best-effort basis before it reaches stdout, stderr or JSON output.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import re
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

logger = logging.getLogger("agentic_bridge.db_check")

APP_NAME = "agentic_bridge_db_check"
ENV_DSN = "DATABASE_URL"

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_CONFIG = 2
EXIT_INTERRUPTED = 130

DEFAULT_TIMEOUT_SECONDS = 5.0
MAX_TIMEOUT_SECONDS = 300.0
DEFAULT_RETRIES = 0
MAX_RETRIES = 10
DEFAULT_BACKOFF_SECONDS = 1.0
MAX_BACKOFF_SECONDS = 30.0
MAX_ERROR_CHARS = 500

_SCHEME_RE = re.compile(r"^(postgres(?:ql)?)(\+asyncpg)?://", re.IGNORECASE)
_SECRET_QUERY_KEYS = {"password", "sslpassword"}


class ConfigError(Exception):
    """Invalid or missing configuration."""


class CheckFailed(Exception):
    """A check ran but did not pass. Never retried."""


@dataclass(frozen=True)
class Options:
    dsn: str
    timeout: float
    retries: int
    backoff: float
    expect_tables: tuple[str, ...]
    no_statement_cache: bool
    as_json: bool
    verbose: bool


@dataclass
class CheckResult:
    ok: bool = False
    target: str = ""
    attempts: int = 0
    latency_ms: float | None = None
    server_version: str | None = None
    database: str | None = None
    missing_tables: list[str] = field(default_factory=list)
    error: str | None = None


# ---------------------------------------------------------------------------
# DSN handling and redaction
# ---------------------------------------------------------------------------


def normalize_dsn(raw: str) -> str:
    """Return a DSN asyncpg accepts, stripping a SQLAlchemy ``+asyncpg`` suffix."""

    dsn = (raw or "").strip()
    if not dsn:
        raise ConfigError(f"{ENV_DSN} is empty.")
    match = _SCHEME_RE.match(dsn)
    if match is None:
        raise ConfigError(
            "DSN must start with postgresql://, postgres:// or "
            "postgresql+asyncpg://."
        )
    return match.group(1).lower() + "://" + dsn[match.end():]


def describe_target(dsn: str) -> str:
    """Return ``host:port/database`` without credentials."""

    try:
        parts = urlsplit(dsn)
        host = parts.hostname or "(local socket)"
        port = parts.port or 5432
    except ValueError:
        return "(unparseable DSN)"
    database = parts.path.lstrip("/") or "(default)"
    return f"{host}:{port}/{database}"


def _collect_secrets(dsn: str) -> list[str]:
    secrets: set[str] = set()
    try:
        parts = urlsplit(dsn)
        if parts.password:
            secrets.add(parts.password)
            secrets.add(unquote(parts.password))
        userinfo = parts.netloc.rpartition("@")[0]
        if ":" in userinfo:
            password = userinfo.partition(":")[2]
            secrets.add(password)
            secrets.add(unquote(password))
        for key, values in parse_qs(parts.query).items():
            if key.lower() in _SECRET_QUERY_KEYS:
                secrets.update(values)
    except ValueError:
        pass
    secrets.discard("")
    return sorted(secrets, key=len, reverse=True)


def safe_error(exc: BaseException, dsn: str) -> str:
    """Format an exception with the DSN and any password removed."""

    text = str(exc) or "no details"
    for secret in [dsn, *_collect_secrets(dsn)]:
        text = text.replace(secret, "***")
    text = " ".join(text.split())
    if len(text) > MAX_ERROR_CHARS:
        text = text[: MAX_ERROR_CHARS - 3] + "..."
    return f"{type(exc).__name__}: {text}"


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------


async def _close(conn: Any, timeout: float) -> None:
    try:
        await conn.close(timeout=timeout)
    except Exception:  # noqa: BLE001 - fall back to a hard close
        conn.terminate()


async def _check_once(asyncpg_module: Any, opts: Options, result: CheckResult) -> None:
    conn = await asyncpg_module.connect(
        opts.dsn,
        timeout=opts.timeout,
        command_timeout=opts.timeout,
        statement_cache_size=0 if opts.no_statement_cache else 100,
        server_settings={"application_name": APP_NAME},
    )
    try:
        started = time.perf_counter()
        probe = await conn.fetchval("select 1")
        latency_ms = (time.perf_counter() - started) * 1000
        if probe != 1:
            raise CheckFailed(f"'select 1' returned {probe!r}.")

        row = await conn.fetchrow(
            "select current_database() as db, "
            "current_setting('server_version') as version"
        )
        missing = [
            table
            for table in opts.expect_tables
            if not await conn.fetchval("select to_regclass($1) is not null", table)
        ]
    finally:
        await _close(conn, opts.timeout)

    result.latency_ms = round(latency_ms, 2)
    result.database = row["db"]
    result.server_version = row["version"]
    result.missing_tables = missing
    if missing:
        raise CheckFailed("Missing tables: " + ", ".join(missing))


def _backoff_delay(base: float, attempt: int) -> float:
    delay = min(base * (2 ** (attempt - 1)), MAX_BACKOFF_SECONDS)
    return delay + random.uniform(0, delay * 0.25)


async def run_check(
    opts: Options,
    *,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> CheckResult:
    """Run the check, retrying only transient connection failures."""

    import asyncpg
    from asyncpg import exceptions as pg_exc

    retryable = (
        OSError,
        asyncio.TimeoutError,
        pg_exc.PostgresConnectionError,
        pg_exc.CannotConnectNowError,
        pg_exc.TooManyConnectionsError,
    )

    result = CheckResult(target=describe_target(opts.dsn))
    max_attempts = opts.retries + 1

    for attempt in range(1, max_attempts + 1):
        result.attempts = attempt
        logger.debug("attempt %d/%d against %s", attempt, max_attempts, result.target)
        try:
            await asyncio.wait_for(
                _check_once(asyncpg, opts, result), timeout=opts.timeout * 3
            )
        except CheckFailed as exc:
            result.error = str(exc)
            return result
        except retryable as exc:
            result.error = safe_error(exc, opts.dsn)
            if attempt < max_attempts:
                delay = _backoff_delay(opts.backoff, attempt)
                logger.warning(
                    "attempt %d failed (%s); retrying in %.1fs",
                    attempt,
                    result.error,
                    delay,
                )
                await sleep(delay)
                continue
            return result
        except Exception as exc:  # noqa: BLE001 - report, never traceback with DSN
            result.error = safe_error(exc, opts.dsn)
            return result
        else:
            result.ok = True
            result.error = None
            return result

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _timeout_arg(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a number") from None
    if not 0 < number <= MAX_TIMEOUT_SECONDS:
        raise argparse.ArgumentTypeError(
            f"must be greater than 0 and at most {MAX_TIMEOUT_SECONDS:g}"
        )
    return number


def _retries_arg(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be an integer") from None
    if not 0 <= number <= MAX_RETRIES:
        raise argparse.ArgumentTypeError(f"must be between 0 and {MAX_RETRIES}")
    return number


def _backoff_arg(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a number") from None
    if not 0 <= number <= MAX_BACKOFF_SECONDS:
        raise argparse.ArgumentTypeError(f"must be between 0 and {MAX_BACKOFF_SECONDS:g}")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="db_check",
        description="Check PostgreSQL connectivity with asyncpg.",
        epilog=f"Reads the connection string from ${ENV_DSN} unless --dsn is given.",
    )
    parser.add_argument("--dsn", help="Connection string (prefer the environment variable).")
    parser.add_argument(
        "--timeout",
        type=_timeout_arg,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="Seconds allowed per connect and per query; each attempt is capped "
        f"at 3x this value (default {DEFAULT_TIMEOUT_SECONDS:g}).",
    )
    parser.add_argument(
        "--retries",
        type=_retries_arg,
        default=DEFAULT_RETRIES,
        help=f"Extra attempts on transient connection errors, 0-{MAX_RETRIES} "
        f"(default {DEFAULT_RETRIES}). Authentication errors are never retried.",
    )
    parser.add_argument(
        "--backoff",
        type=_backoff_arg,
        default=DEFAULT_BACKOFF_SECONDS,
        help="Base seconds for exponential backoff between retries "
        f"(default {DEFAULT_BACKOFF_SECONDS:g}).",
    )
    parser.add_argument(
        "--expect-table",
        action="append",
        default=[],
        metavar="NAME",
        help="Fail unless this table exists; may be repeated (e.g. public.users).",
    )
    parser.add_argument(
        "--no-statement-cache",
        action="store_true",
        help="Disable asyncpg's prepared-statement cache (needed behind PgBouncer "
        "in transaction pooling mode).",
    )
    parser.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON on stdout.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Log each attempt to stderr.")
    return parser


def build_options(argv: Sequence[str] | None = None) -> Options:
    args = build_parser().parse_args(argv)
    raw = args.dsn if args.dsn is not None else os.environ.get(ENV_DSN)
    if raw is None:
        raise ConfigError(f"{ENV_DSN} is not set (or pass --dsn).")
    tables = tuple(dict.fromkeys(t.strip() for t in args.expect_table if t.strip()))
    return Options(
        dsn=normalize_dsn(raw),
        timeout=args.timeout,
        retries=args.retries,
        backoff=args.backoff,
        expect_tables=tables,
        no_statement_cache=args.no_statement_cache,
        as_json=args.as_json,
        verbose=args.verbose,
    )


def render_text(result: CheckResult) -> str:
    if result.ok:
        return (
            f"OK   {result.target}  select 1 -> 1  "
            f"latency={result.latency_ms}ms  server={result.server_version}  "
            f"attempts={result.attempts}"
        )
    return f"FAIL {result.target}  attempts={result.attempts}  {result.error}"


def main(argv: Sequence[str] | None = None) -> int:
    try:
        opts = build_options(argv)
    except ConfigError as exc:
        print(f"db_check: configuration error: {exc}", file=sys.stderr)
        return EXIT_CONFIG

    logging.basicConfig(
        level=logging.DEBUG if opts.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
        stream=sys.stderr,
    )

    try:
        result = asyncio.run(run_check(opts))
    except KeyboardInterrupt:
        print("db_check: interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED
    except ImportError:
        print(
            "db_check: configuration error: asyncpg is not installed "
            "(pip install asyncpg).",
            file=sys.stderr,
        )
        return EXIT_CONFIG

    if opts.as_json:
        print(json.dumps(asdict(result), sort_keys=True))
    else:
        print(render_text(result), file=sys.stdout if result.ok else sys.stderr)
    return EXIT_OK if result.ok else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())