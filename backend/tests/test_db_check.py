"""Tests for scripts/db_check.py.

No database and no asyncpg install are needed: a fake ``asyncpg`` module is
injected into ``sys.modules`` for every test that runs a check.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "db_check.py"
DSN = "postgresql://app:s3cr3t%40pw@db.internal:5433/appdb?sslmode=require"
ENV_DSN = "postgresql+asyncpg://app:s3cr3t%40pw@db.internal:5433/appdb?sslmode=require"
JSON_KEYS = {
    "ok",
    "target",
    "attempts",
    "latency_ms",
    "server_version",
    "database",
    "missing_tables",
    "error",
}


# ---------------------------------------------------------------------------
# Fake asyncpg
# ---------------------------------------------------------------------------


class PostgresConnectionError(Exception):
    pass


class CannotConnectNowError(Exception):
    pass


class TooManyConnectionsError(Exception):
    pass


class InvalidPasswordError(Exception):
    pass


class FakePg:
    """Scriptable stand-in for asyncpg. Each ``script`` step is consumed per connect."""

    def __init__(self) -> None:
        self.script: list[object] = []
        self.connect_calls: list[tuple[str, dict]] = []
        self.tables: set[str] = {"public.users"}
        self.probe: object = 1
        self.closed = 0
        self.terminated = 0
        self.close_error: BaseException | None = None
        self.queries: list[tuple[str, tuple]] = []


class _Conn:
    def __init__(self, pg: FakePg) -> None:
        self.pg = pg

    async def fetchval(self, query: str, *args):
        self.pg.queries.append((query, args))
        if query == "select 1":
            return self.pg.probe
        return args[0] in self.pg.tables

    async def fetchrow(self, query: str, *args):
        return {"db": "appdb", "version": "16.2"}

    async def close(self, timeout=None):
        self.pg.closed += 1
        if self.pg.close_error is not None:
            raise self.pg.close_error

    def terminate(self) -> None:
        self.pg.terminated += 1


@pytest.fixture
def pg(monkeypatch) -> FakePg:
    state = FakePg()

    async def connect(dsn, **kwargs):
        state.connect_calls.append((dsn, kwargs))
        if state.script:
            step = state.script.pop(0)
            if isinstance(step, BaseException):
                raise step
            if step == "hang":
                await asyncio.sleep(60)
        return _Conn(state)

    exceptions = types.ModuleType("asyncpg.exceptions")
    exceptions.PostgresConnectionError = PostgresConnectionError
    exceptions.CannotConnectNowError = CannotConnectNowError
    exceptions.TooManyConnectionsError = TooManyConnectionsError
    exceptions.InvalidPasswordError = InvalidPasswordError
    fake = types.ModuleType("asyncpg")
    fake.exceptions = exceptions
    fake.connect = connect
    monkeypatch.setitem(sys.modules, "asyncpg", fake)
    monkeypatch.setitem(sys.modules, "asyncpg.exceptions", exceptions)
    return state


@pytest.fixture(scope="module")
def db_check():
    spec = importlib.util.spec_from_file_location("db_check_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)


@pytest.fixture
def with_dsn(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", ENV_DSN)


def make_opts(db_check, **overrides):
    base = dict(
        dsn=DSN,
        timeout=1.0,
        retries=0,
        backoff=0.0,
        expect_tables=(),
        no_statement_cache=False,
        as_json=False,
        verbose=False,
    )
    base.update(overrides)
    return db_check.Options(**base)


def run_main(db_check, capsys, argv):
    code = db_check.main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# ---------------------------------------------------------------------------
# DSN handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("postgresql://u@h/d", "postgresql://u@h/d"),
        ("postgresql+asyncpg://u@h/d", "postgresql://u@h/d"),
        ("POSTGRESQL+ASYNCPG://u@h/d", "postgresql://u@h/d"),
        ("postgres://u@h/d", "postgres://u@h/d"),
        ("  postgresql://u@h/d  \n", "postgresql://u@h/d"),
        ("postgresql+asyncpg://u:p+asyncpg@h/d", "postgresql://u:p+asyncpg@h/d"),
    ],
)
def test_normalize_dsn_accepts_and_strips_only_the_scheme_suffix(db_check, raw, expected):
    assert db_check.normalize_dsn(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["", "   ", None, "mysql://u@h/d", "postgresql+psycopg://u@h/d", "db.internal", "http://x"],
)
def test_normalize_dsn_rejects_non_postgres_urls(db_check, raw):
    with pytest.raises(db_check.ConfigError):
        db_check.normalize_dsn(raw)


@pytest.mark.parametrize(
    ("dsn", "expected"),
    [
        (DSN, "db.internal:5433/appdb"),
        ("postgresql://u@h/d", "h:5432/d"),
        ("postgresql://h", "h:5432/(default)"),
        ("postgresql:///appdb", "(local socket):5432/appdb"),
        ("postgresql://u@h:notaport/d", "(unparseable DSN)"),
    ],
)
def test_describe_target_never_includes_credentials(db_check, dsn, expected):
    target = db_check.describe_target(dsn)
    assert target == expected
    assert "s3cr3t" not in target and "app:" not in target


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        f"could not connect to {DSN}",
        "password authentication failed for s3cr3t%40pw",
        "bad password s3cr3t@pw rejected",
        "multi\nline s3cr3t@pw\tvalue",
    ],
)
def test_safe_error_removes_dsn_and_password_variants(db_check, message):
    text = db_check.safe_error(RuntimeError(message), DSN)
    assert "s3cr3t" not in text
    assert text.startswith("RuntimeError: ")
    assert "\n" not in text and "\t" not in text


def test_safe_error_removes_password_from_query_string(db_check):
    dsn = "postgresql://u@h/d?password=hunter22&sslpassword=keypass9"
    text = db_check.safe_error(RuntimeError("bad hunter22 and keypass9"), dsn)
    assert "hunter22" not in text and "keypass9" not in text


def test_safe_error_handles_empty_messages_and_long_messages(db_check):
    assert db_check.safe_error(TimeoutError(), DSN) == "TimeoutError: no details"
    long_text = db_check.safe_error(RuntimeError("x" * 5000), DSN)
    assert len(long_text) <= len("RuntimeError: ") + db_check.MAX_ERROR_CHARS
    assert long_text.endswith("...")


def test_safe_error_survives_an_unparseable_dsn(db_check):
    assert "boom" in db_check.safe_error(RuntimeError("boom"), "postgresql://u:p@[bad/d")


# ---------------------------------------------------------------------------
# run_check: success path
# ---------------------------------------------------------------------------


def test_successful_check_reports_details_and_closes_the_connection(db_check, pg):
    result = asyncio.run(db_check.run_check(make_opts(db_check)))
    assert result.ok is True
    assert result.error is None
    assert (result.database, result.server_version, result.attempts) == ("appdb", "16.2", 1)
    assert result.target == "db.internal:5433/appdb"
    assert result.latency_ms is not None and result.latency_ms >= 0
    assert pg.closed == 1


def test_connect_receives_timeouts_cache_setting_and_app_name(db_check, pg):
    asyncio.run(db_check.run_check(make_opts(db_check, timeout=2.5)))
    dsn, kwargs = pg.connect_calls[0]
    assert dsn == DSN
    assert kwargs["timeout"] == 2.5 and kwargs["command_timeout"] == 2.5
    assert kwargs["statement_cache_size"] == 100
    assert kwargs["server_settings"] == {"application_name": db_check.APP_NAME}


def test_no_statement_cache_flag_disables_the_cache(db_check, pg):
    asyncio.run(db_check.run_check(make_opts(db_check, no_statement_cache=True)))
    assert pg.connect_calls[0][1]["statement_cache_size"] == 0


def test_close_failure_falls_back_to_terminate_and_still_succeeds(db_check, pg):
    pg.close_error = RuntimeError("close blew up")
    result = asyncio.run(db_check.run_check(make_opts(db_check)))
    assert result.ok is True
    assert pg.terminated == 1


# ---------------------------------------------------------------------------
# run_check: logical failures
# ---------------------------------------------------------------------------


def test_unexpected_probe_result_fails_without_retrying(db_check, pg):
    pg.probe = 2
    result = asyncio.run(db_check.run_check(make_opts(db_check, retries=3)))
    assert result.ok is False
    assert "returned 2" in result.error
    assert len(pg.connect_calls) == 1
    assert pg.closed == 1


def test_missing_tables_are_reported_once_and_not_retried(db_check, pg):
    opts = make_opts(
        db_check, retries=2, expect_tables=("public.users", "public.jobs", "public.audit")
    )
    result = asyncio.run(db_check.run_check(opts))
    assert result.ok is False
    assert result.missing_tables == ["public.jobs", "public.audit"]
    assert "public.jobs" in result.error and "public.audit" in result.error
    assert len(pg.connect_calls) == 1
    assert pg.closed == 1


def test_expected_tables_are_checked_with_bound_parameters(db_check, pg):
    hostile = "public.users'; drop table x; --"
    asyncio.run(db_check.run_check(make_opts(db_check, expect_tables=(hostile,))))
    queries = [q for q in pg.queries if q[0] != "select 1"]
    assert queries == [("select to_regclass($1) is not null", (hostile,))]


# ---------------------------------------------------------------------------
# run_check: retries and backoff
# ---------------------------------------------------------------------------

RETRYABLE = [
    PostgresConnectionError("lost"),
    CannotConnectNowError("starting up"),
    TooManyConnectionsError("slots full"),
    OSError("network down"),
    ConnectionRefusedError("refused"),
    asyncio.TimeoutError(),
]


@pytest.mark.parametrize("error", RETRYABLE, ids=lambda e: type(e).__name__)
def test_transient_errors_are_retried_then_succeed(db_check, pg, error):
    pg.script = [error]
    result = asyncio.run(db_check.run_check(make_opts(db_check, retries=1)))
    assert result.ok is True and result.attempts == 2
    assert result.error is None


def test_retries_are_exhausted_and_the_last_error_is_reported(db_check, pg):
    pg.script = [OSError("one"), OSError("two"), OSError("three")]
    result = asyncio.run(db_check.run_check(make_opts(db_check, retries=2)))
    assert result.ok is False and result.attempts == 3
    assert result.error == "OSError: three"
    assert len(pg.connect_calls) == 3


def test_authentication_errors_are_never_retried(db_check, pg):
    pg.script = [InvalidPasswordError('password authentication failed for user "app"')]
    sleeps: list[float] = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    result = asyncio.run(
        db_check.run_check(make_opts(db_check, retries=5), sleep=fake_sleep)
    )
    assert result.ok is False and result.attempts == 1
    assert "InvalidPasswordError" in result.error
    assert sleeps == [] and len(pg.connect_calls) == 1


def test_unknown_errors_are_not_retried(db_check, pg):
    pg.script = [RuntimeError("weird")]
    result = asyncio.run(db_check.run_check(make_opts(db_check, retries=3)))
    assert result.attempts == 1 and result.error == "RuntimeError: weird"


def test_backoff_doubles_between_attempts_and_skips_the_final_sleep(db_check, pg, monkeypatch):
    monkeypatch.setattr(db_check.random, "uniform", lambda low, high: 0.0)
    pg.script = [OSError("a"), OSError("b"), OSError("c"), OSError("d")]
    sleeps: list[float] = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    opts = make_opts(db_check, retries=3, backoff=1.0)
    result = asyncio.run(db_check.run_check(opts, sleep=fake_sleep))
    assert result.ok is False and result.attempts == 4
    assert sleeps == [1.0, 2.0, 4.0]


def test_backoff_delay_is_capped_and_jittered_within_bounds(db_check, monkeypatch):
    assert 1.0 <= db_check._backoff_delay(1.0, 1) <= 1.25
    assert 4.0 <= db_check._backoff_delay(1.0, 3) <= 5.0
    cap = db_check.MAX_BACKOFF_SECONDS
    assert cap <= db_check._backoff_delay(10.0, 8) <= cap * 1.25
    monkeypatch.setattr(db_check.random, "uniform", lambda low, high: high)
    assert db_check._backoff_delay(2.0, 1) == pytest.approx(2.5)


def test_zero_backoff_never_sleeps_for_long(db_check, pg):
    pg.script = [OSError("a")]
    started = time.monotonic()
    result = asyncio.run(db_check.run_check(make_opts(db_check, retries=1, backoff=0.0)))
    assert result.ok is True
    assert time.monotonic() - started < 1


# ---------------------------------------------------------------------------
# run_check: timeouts
# ---------------------------------------------------------------------------


def test_hung_connect_is_cut_off_and_reported(db_check, pg):
    pg.script = ["hang"]
    started = time.monotonic()
    result = asyncio.run(db_check.run_check(make_opts(db_check, timeout=0.05)))
    assert time.monotonic() - started < 2
    assert result.ok is False
    assert result.error.startswith("TimeoutError")


def test_timeouts_count_as_transient_and_are_retried(db_check, pg):
    pg.script = ["hang", "hang"]
    result = asyncio.run(
        db_check.run_check(make_opts(db_check, timeout=0.05, retries=1, backoff=0.0))
    )
    assert result.ok is False and result.attempts == 2
    assert len(pg.connect_calls) == 2


# ---------------------------------------------------------------------------
# main(): configuration
# ---------------------------------------------------------------------------


def test_missing_database_url_is_a_configuration_error(db_check, capsys):
    code, out, err = run_main(db_check, capsys, [])
    assert code == db_check.EXIT_CONFIG == 2
    assert out == "" and "DATABASE_URL is not set" in err


def test_empty_database_url_is_a_configuration_error(db_check, capsys, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "   ")
    code, _, err = run_main(db_check, capsys, [])
    assert code == 2 and "empty" in err


def test_non_postgres_url_is_a_configuration_error(db_check, capsys, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "mysql://u:p@h/d")
    code, _, err = run_main(db_check, capsys, [])
    assert code == 2 and "postgres" in err.lower()
    assert "p@h" not in err


def test_dsn_flag_overrides_the_environment(db_check, pg, capsys, with_dsn):
    code, out, _ = run_main(db_check, capsys, ["--dsn", "postgresql://other@elsewhere:6000/otherdb"])
    assert code == 0 and "elsewhere:6000/otherdb" in out
    assert pg.connect_calls[0][0] == "postgresql://other@elsewhere:6000/otherdb"


@pytest.mark.parametrize(
    "argv",
    [
        ["--timeout", "0"],
        ["--timeout", "-1"],
        ["--timeout", "abc"],
        ["--timeout", "301"],
        ["--retries", "-1"],
        ["--retries", "11"],
        ["--retries", "1.5"],
        ["--backoff", "-0.1"],
        ["--backoff", "31"],
        ["--unknown-flag"],
    ],
)
def test_invalid_arguments_exit_with_code_2(db_check, capsys, with_dsn, argv):
    with pytest.raises(SystemExit) as exc:
        db_check.main(argv)
    assert exc.value.code == 2


def test_help_exits_zero_and_documents_the_environment_variable(db_check, capsys):
    with pytest.raises(SystemExit) as exc:
        db_check.main(["--help"])
    assert exc.value.code == 0
    assert "DATABASE_URL" in capsys.readouterr().out


def test_missing_asyncpg_is_a_configuration_error(db_check, capsys, with_dsn, monkeypatch):
    async def no_asyncpg(opts, **kwargs):
        raise ImportError("No module named 'asyncpg'")

    monkeypatch.setattr(db_check, "run_check", no_asyncpg)
    code, _, err = run_main(db_check, capsys, [])
    assert code == 2 and "asyncpg is not installed" in err


def test_keyboard_interrupt_exits_130(db_check, capsys, with_dsn, monkeypatch):
    async def interrupted(opts, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(db_check, "run_check", interrupted)
    code, _, err = run_main(db_check, capsys, [])
    assert code == db_check.EXIT_INTERRUPTED == 130
    assert "interrupted" in err


def test_expect_table_values_are_trimmed_deduplicated_and_blanks_dropped(db_check, with_dsn):
    opts = db_check.build_options(
        ["--expect-table", " public.a ", "--expect-table", "public.a", "--expect-table", "  "]
    )
    assert opts.expect_tables == ("public.a",)


def test_build_options_strips_the_driver_suffix_from_the_environment(db_check, with_dsn):
    assert db_check.build_options([]).dsn == DSN


# ---------------------------------------------------------------------------
# main(): output and exit codes
# ---------------------------------------------------------------------------


def test_success_prints_one_line_to_stdout_and_exits_zero(db_check, pg, capsys, with_dsn):
    code, out, err = run_main(db_check, capsys, [])
    assert code == 0 and err == ""
    assert out.startswith("OK   db.internal:5433/appdb")
    assert "server=16.2" in out and "attempts=1" in out
    assert out.count("\n") == 1


def test_json_success_has_a_stable_schema(db_check, pg, capsys, with_dsn):
    code, out, err = run_main(db_check, capsys, ["--json"])
    payload = json.loads(out)
    assert code == 0 and err == ""
    assert set(payload) == JSON_KEYS
    assert payload["ok"] is True and payload["error"] is None
    assert payload["missing_tables"] == []


def test_failure_prints_to_stderr_only_and_exits_one(db_check, pg, capsys, with_dsn):
    pg.script = [ConnectionRefusedError("refused")]
    code, out, err = run_main(db_check, capsys, [])
    assert code == db_check.EXIT_FAILED == 1
    assert out == ""
    assert err.startswith("FAIL db.internal:5433/appdb") and "ConnectionRefusedError" in err


def test_json_failure_goes_to_stdout_with_a_non_zero_exit(db_check, pg, capsys, with_dsn):
    pg.script = [ConnectionRefusedError("refused")]
    code, out, _ = run_main(db_check, capsys, ["--json"])
    payload = json.loads(out)
    assert code == 1 and payload["ok"] is False
    assert payload["error"] == "ConnectionRefusedError: refused"


def test_main_retries_with_zero_backoff_and_reports_attempts(db_check, pg, capsys, with_dsn):
    pg.script = [OSError("a"), OSError("b")]
    code, out, _ = run_main(db_check, capsys, ["--retries", "3", "--backoff", "0"])
    assert code == 0 and "attempts=3" in out


def test_main_reports_missing_tables_in_json(db_check, pg, capsys, with_dsn):
    code, out, _ = run_main(
        db_check,
        capsys,
        ["--json", "--expect-table", "public.users", "--expect-table", "public.jobs"],
    )
    payload = json.loads(out)
    assert code == 1
    assert payload["missing_tables"] == ["public.jobs"]
    assert "public.jobs" in payload["error"]


def test_verbose_logs_each_attempt(db_check, pg, capsys, with_dsn, caplog):
    import logging

    pg.script = [OSError("a")]
    with caplog.at_level(logging.DEBUG, logger="agentic_bridge.db_check"):
        code = db_check.main(["-v", "--retries", "1", "--backoff", "0"])
    assert code == 0
    assert "attempt 1/2" in caplog.text and "attempt 2/2" in caplog.text
    assert "s3cr3t" not in caplog.text


# ---------------------------------------------------------------------------
# Credentials never leak
# ---------------------------------------------------------------------------

LEAKY_ERRORS = [
    lambda: ConnectionRefusedError(f"could not connect to {DSN}"),
    lambda: RuntimeError("password s3cr3t@pw rejected"),
    lambda: InvalidPasswordError("password authentication failed: s3cr3t%40pw"),
    lambda: OSError(f"[Errno 111] {ENV_DSN}"),
]


@pytest.mark.parametrize("make_error", LEAKY_ERRORS)
@pytest.mark.parametrize("flags", [[], ["--json"], ["-v"]])
def test_no_credentials_appear_in_any_output(
    db_check, pg, capsys, with_dsn, caplog, make_error, flags
):
    import logging

    pg.script = [make_error()]
    with caplog.at_level(logging.DEBUG, logger="agentic_bridge.db_check"):
        code = db_check.main([*flags, "--backoff", "0"])
    captured = capsys.readouterr()
    assert code == 1
    for stream in (captured.out, captured.err, caplog.text):
        assert "s3cr3t" not in stream


def test_successful_output_never_contains_the_password(db_check, pg, capsys, with_dsn):
    _, out, err = run_main(db_check, capsys, ["--json"])
    assert "s3cr3t" not in out + err


# ---------------------------------------------------------------------------
# The script as a real process
# ---------------------------------------------------------------------------


def _subprocess_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "DATABASE_URL"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def test_script_without_database_url_exits_2_as_a_process():
    proc = subprocess.run(
        [sys.executable, str(SCRIPT)],
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 2
    assert "DATABASE_URL is not set" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_script_help_exits_0_as_a_process():
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0
    assert "--expect-table" in proc.stdout