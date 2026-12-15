"""Mask secrets and PII before they reach logs, traces or eval reports.

Design notes
------------
* Pure functions, no I/O, no mutation of inputs. Safe to call from any thread.
* Every regex is anchored to token starts or has bounded quantifiers, so
  matching time stays linear in input size (no quadratic backtracking).
* Cheap substring guards skip a rule when its trigger text is absent. A guard is
  always a superset of what the rule can match, so guards never change output.
* Key-based redaction wins over value-based redaction: if a mapping key looks
  sensitive, the whole value is masked whatever its type.
* String mapping keys are redacted too, so an email used as a key cannot leak.
* Token *counts* (max_tokens, total_tokens, ...) are deliberately not treated as
  secrets, because LLM eval reports are full of them.
* ``extra_sensitive_keys`` apply to mappings, log extras and ``key=value`` text.
* Unknown object types are returned unchanged. Convert them to dicts first if
  they may carry secrets.
* Mapping subclasses (OrderedDict, defaultdict, ...) come back as plain dicts.
* ``bytes`` values are decoded (errors replaced) and come back as ``str``.
* ``redact_keys=False`` leaves mapping keys untouched, for data whose keys are
  identifiers (cache keys, hashes) that must stay stable.
* Keys containing spaces are not ``key=value`` tokens, so ``extra_sensitive_keys``
  such as "internal id" match ``internal_id=...`` but not ``internal id=...``.
"""
from __future__ import annotations

import dataclasses
import logging
import re
from collections.abc import Callable, Iterable, Mapping
from typing import Any

__all__ = [
    "Redactor",
    "RedactingFilter",
    "REDACTED",
    "default_redactor",
    "install_log_redaction",
    "redact_mapping",
    "redact_text",
    "redact_value",
    "remove_log_redaction",
]

REDACTED = "[REDACTED]"
_TRUNCATED = "[REDACTED_DEPTH_LIMIT]"
_CYCLE = "[REDACTED_CYCLE]"

Replacement = str | Callable[[re.Match[str]], str]
Rule = tuple[re.Pattern[str], Replacement]
Guard = Callable[[str, str], bool]  # (text, text.lower()) -> may the rule match?

_SENSITIVE_FRAGMENTS = (
    "password", "passwd", "passphrase", "pwd", "secret", "token", "apikey",
    "authorization", "credential", "privatekey", "accesskey", "cookie",
    "sessionid", "bearer",
)
_SAFE_EXACT = frozenset({
    "tokens", "maxtokens", "prompttokens", "completiontokens", "totaltokens",
    "inputtokens", "outputtokens", "cachedtokens", "reasoningtokens",
    "tokencount", "tokenusage", "tokenlimit", "maxoutputtokens",
})
_SAFE_SUFFIXES = ("tokens", "tokencount", "tokenlimit", "tokenusage")


def _normalize_key(key: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


def _is_sensitive_key(key: Any, extra: tuple[str, ...] = ()) -> bool:
    norm = _normalize_key(key)
    if not norm:
        return False
    if any(fragment in norm for fragment in extra):
        return True
    if norm in _SAFE_EXACT or norm.endswith(_SAFE_SUFFIXES):
        return False
    return any(fragment in norm for fragment in _SENSITIVE_FRAGMENTS)


def _luhn_ok(digits: str) -> bool:
    total, flip = 0, False
    for ch in reversed(digits):
        n = ord(ch) - 48
        if flip:
            n *= 2
            if n > 9:
                n -= 9
        total += n
        flip = not flip
    return total % 10 == 0


def _valid_sa_id(digits: str) -> bool:
    """13 digits: YYMMDD SSSS C A Z, with a Luhn check digit."""
    if len(digits) != 13 or not digits.isdigit():
        return False
    month, day = int(digits[2:4]), int(digits[4:6])
    return 1 <= month <= 12 and 1 <= day <= 31 and _luhn_ok(digits)


def _mask_if(predicate: Callable[[str], bool], repl: str) -> Callable[[re.Match[str]], str]:
    def _sub(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        return repl if predicate(digits) else match.group(0)
    return _sub


def _mask_phone(match: re.Match[str]) -> str:
    raw = match.group(0)
    digits = re.sub(r"\D", "", raw)
    if not 9 <= len(digits) <= 15:
        return raw
    if re.match(r"\d{4}-\d{2}-\d{2}", raw):  # ISO date followed by more digits
        return raw
    if re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", raw):  # dotted quad, not a phone
        return raw
    if re.fullmatch(r"\+?\d+", raw) and not raw.startswith(("+", "0")):
        return raw  # bare digit run such as an order number
    if sum(1 for group in re.findall(r"\d+", raw) if len(group) == 1) > 2:
        return raw  # "1 2 3 4 5 6 7 8 9" is a list of numbers, not a phone
    return "[REDACTED_PHONE]"


def _make_kv_sub(extra: tuple[str, ...]) -> Callable[[re.Match[str]], str]:
    def _sub(match: re.Match[str]) -> str:
        key = match.group("key").strip("\"'")
        if not _is_sensitive_key(key, extra):
            return match.group(0)
        val = match.group("val")
        quote = val[0] if val[:1] in ("'", '"') else ""
        return f"{match.group('key')}{match.group('sep')}{quote}{REDACTED}{quote}"
    return _sub


def _url_creds_sub(match: re.Match[str]) -> str:
    return f"{match.group('scheme')}{match.group('user')}:{REDACTED}@"


_KV_FRAGMENTS = (
    r"password|passwd|passphrase|pwd|secret|token|api[_-]?key|authorization|"
    r"credential|private[_-]?key|access[_-]?key|cookie|session[_-]?id"
)


def _build_kv_pattern(extra_keys: tuple[str, ...] = ()) -> re.Pattern[str]:
    """``key=value`` / ``"key": "value"`` matcher; extra keys become extra trigger words."""
    fragments = _KV_FRAGMENTS
    if extra_keys:
        fragments += "|" + "|".join(r"[_\-]?".join(re.escape(ch) for ch in key) for key in extra_keys)
    return re.compile(
        r"(?<![\w.\-])"
        r"(?P<key>[\"']?[\w.\-]{0,64}(?:" + fragments + r")[\w.\-]{0,64}[\"']?)"
        r"(?P<sep>\s{0,16}[:=]\s{0,16})"
        r"(?P<val>\"[^\"]{0,4096}\"|'[^']{0,4096}'"
        r"|(?:(?:Bearer|Basic)\s+)?(?:\[REDACTED[A-Z_]*\]|[^\s,;&\"'}\]]+))",
        re.IGNORECASE,
    )


# An unterminated block (e.g. a truncated log line) is masked to the end of input.
_PEM = re.compile(
    r"-----BEGIN [A-Z ]{0,20}PRIVATE KEY-----.*?(?:-----END [A-Z ]{0,20}PRIVATE KEY-----|\Z)",
    re.DOTALL,
)
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]*")
_BEARER = re.compile(r"(?i)\bbearer\s+[a-z0-9._~+/=\-]+")
_BASIC = re.compile(r"(?i)\bbasic\s+[a-z0-9+/]{8,}={0,2}")
_URL_CREDS = re.compile(
    r"(?<![\w+.\-])(?P<scheme>[a-zA-Z][a-zA-Z0-9+.\-]{0,31}://)(?P<user>[^\s/:@]+):(?P<pw>[^\s/@]+)@"
)
_PROVIDER_KEYS = re.compile(
    r"\b(?:sk|pk|rk|ghp|gho|ghu|ghs|ghr|xox[abprs])[-_][A-Za-z0-9_\-]{16,}"
    r"|\bgithub_pat_[A-Za-z0-9_]{20,}"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|\bAIza[0-9A-Za-z_\-]{35}"
)
_KV = _build_kv_pattern()
_EMAIL = re.compile(r"(?<![\w.+\-])[\w.+\-]+@[\w\-]+\.[\w.\-]+")
_SA_ID = re.compile(r"(?<!\d)\d{13}(?!\d)")
_CARD = re.compile(r"(?<![\d\-])(?:\d[ \-]?){12,18}\d(?![\d\-])")
_PHONE = re.compile(r"(?<![\w.])\+?\d[\d\s().\-]{8,24}\d(?![\w])")
_IPV4 = re.compile(
    r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])"
)
_DIGIT = re.compile(r"\d")


# --------------------------------------------------------------------------
# Guards: cheap "could this rule match?" checks. Each is a superset test.
# --------------------------------------------------------------------------
def _has_any(*needles: str) -> Guard:
    """True when any needle occurs in the lower-cased text (needles must be lower case)."""
    return lambda text, lowered: any(n in lowered for n in needles)


_KV_TRIGGERS = ("pass", "pwd", "secret", "token", "api", "authorization", "credential",
                "private", "access", "cookie", "session")


def _kv_guard(has_extra_keys: bool) -> Guard:
    if has_extra_keys:  # extra trigger words are arbitrary, so only check for a separator
        return lambda text, lowered: ":" in text or "=" in text
    return lambda text, lowered: (":" in text or "=" in text) and any(w in lowered for w in _KV_TRIGGERS)


_GUARD_PEM = _has_any("-----begin")
_GUARD_JWT = _has_any("eyj")
_GUARD_URL: Guard = lambda text, lowered: "://" in text and "@" in text
_GUARD_BEARER = _has_any("bearer")
_GUARD_BASIC = _has_any("basic")
_GUARD_PROVIDER = _has_any(
    "sk-", "sk_", "pk-", "pk_", "rk-", "rk_", "ghp_", "gho_", "ghu_", "ghs_", "ghr_",
    "xox", "github_pat_", "akia", "aiza",
)
_GUARD_EMAIL: Guard = lambda text, lowered: "@" in text
_GUARD_DIGIT: Guard = lambda text, lowered: _DIGIT.search(text) is not None
_GUARD_IP: Guard = lambda text, lowered: "." in text


class Redactor:
    """Configurable redactor. Use the module-level helpers for the defaults.

    ``priority_patterns`` run before the built-in rules, ``extra_patterns`` after
    them. Both are ``(compiled_pattern, replacement)`` pairs, where the
    replacement is a string or a callable taking the match. ``redact_keys``
    controls whether string mapping keys are redacted (default: yes).
    """

    def __init__(
        self,
        *,
        priority_patterns: Iterable[Rule] = (),
        extra_patterns: Iterable[Rule] = (),
        extra_sensitive_keys: Iterable[str] = (),
        redact_ips: bool = False,
        redact_keys: bool = True,
        max_depth: int = 32,
    ) -> None:
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1")
        self._redact_mapping_keys = redact_keys
        self._extra_keys = tuple(dict.fromkeys(_normalize_key(k) for k in extra_sensitive_keys if k and _normalize_key(k)))
        self._max_depth = max_depth
        kv_pattern = _KV if not self._extra_keys else _build_kv_pattern(self._extra_keys)

        guarded: list[tuple[re.Pattern[str], Replacement, Guard | None]] = [
            *((p, r, None) for p, r in priority_patterns),
            (_PEM, "[REDACTED_PRIVATE_KEY]", _GUARD_PEM),
            (_JWT, "[REDACTED_JWT]", _GUARD_JWT),
            (_URL_CREDS, _url_creds_sub, _GUARD_URL),
            (_BEARER, "Bearer [REDACTED]", _GUARD_BEARER),
            (_BASIC, "Basic [REDACTED]", _GUARD_BASIC),
            (_PROVIDER_KEYS, "[REDACTED_KEY]", _GUARD_PROVIDER),
            (kv_pattern, _make_kv_sub(self._extra_keys), _kv_guard(bool(self._extra_keys))),
            (_EMAIL, "[REDACTED_EMAIL]", _GUARD_EMAIL),
            (_SA_ID, _mask_if(_valid_sa_id, "[REDACTED_ID]"), _GUARD_DIGIT),
            (_CARD, _mask_if(lambda d: 13 <= len(d) <= 19 and _luhn_ok(d), "[REDACTED_CARD]"), _GUARD_DIGIT),
            (_PHONE, _mask_phone, _GUARD_DIGIT),
        ]
        if redact_ips:
            guarded.append((_IPV4, "[REDACTED_IP]", _GUARD_IP))
        guarded.extend((p, r, None) for p, r in extra_patterns)

        # _rules keeps the plain (pattern, replacement) shape that tooling relies on.
        self._rules: list[Rule] = [(p, r) for p, r, _ in guarded]
        self._guards: list[Guard | None] = [g for _, _, g in guarded]

    def is_sensitive_key(self, key: Any) -> bool:
        return _is_sensitive_key(key, self._extra_keys)

    def redact_text(self, text: str) -> str:
        if not isinstance(text, str) or not text:
            return text
        lowered = text.lower()
        for (pattern, repl), guard in zip(self._rules, self._guards):
            if guard is None or guard(text, lowered):
                replaced = pattern.sub(repl, text)
                if replaced is not text:  # re returns the same object when nothing matched
                    text, lowered = replaced, replaced.lower()
        return text

    def redact_value(self, value: Any) -> Any:
        return self._walk(value, 0, set())

    def redact_mapping(self, data: Mapping[Any, Any]) -> dict[Any, Any]:
        result = self._walk(data, 0, set())
        return result if isinstance(result, dict) else {}

    def _redact_keys(self, keys: list[Any]) -> list[Any]:
        """Redact string keys while keeping every key unique.

        A key that needs no change always keeps its name. A redacted key that
        collides with another gets a ``#2``, ``#3``... suffix. With
        ``redact_keys=False`` the keys are returned unchanged.
        """
        if not self._redact_mapping_keys:
            return list(keys)
        redacted = [self.redact_text(k) if isinstance(k, str) else k for k in keys]
        used = {new for old, new in zip(keys, redacted) if new == old}
        result: list[Any] = []
        for old, new in zip(keys, redacted):
            if new != old:
                candidate, n = new, 1
                while candidate in used:
                    n += 1
                    candidate = f"{new}#{n}"
                used.add(candidate)
                new = candidate
            result.append(new)
        return result

    def _walk(self, value: Any, depth: int, path: set[int]) -> Any:
        if value is None or isinstance(value, (bool, int, float)):
            return value
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, (bytes, bytearray)):
            return self.redact_text(bytes(value).decode("utf-8", errors="replace"))
        if depth >= self._max_depth:
            return _TRUNCATED

        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            value = {f.name: getattr(value, f.name, None) for f in dataclasses.fields(value)}
        elif callable(getattr(value, "model_dump", None)):
            try:
                value = value.model_dump()
            except Exception:
                return value

        if isinstance(value, (Mapping, list, tuple, set, frozenset)):
            marker = id(value)
            if marker in path:
                return _CYCLE
            path.add(marker)
            try:
                if isinstance(value, Mapping):
                    pairs = list(value.items())
                    new_keys = self._redact_keys([k for k, _ in pairs])
                    out: dict[Any, Any] = {}
                    for (key, val), new_key in zip(pairs, new_keys):
                        out[new_key] = (
                            REDACTED
                            if val is not None and self.is_sensitive_key(key)
                            else self._walk(val, depth + 1, path)
                        )
                    return out
                items = [self._walk(v, depth + 1, path) for v in value]
                if isinstance(value, tuple):
                    if hasattr(value, "_fields"):  # namedtuple
                        try:
                            return type(value)(*items)
                        except TypeError:
                            return tuple(items)
                    return tuple(items)
                if isinstance(value, (set, frozenset)):
                    return type(value)(items) if all(_hashable(i) for i in items) else items
                return items
            finally:
                path.discard(marker)
        return value


def _hashable(obj: Any) -> bool:
    try:
        hash(obj)
    except TypeError:
        return False
    return True


default_redactor = Redactor()


def redact_text(text: str) -> str:
    return default_redactor.redact_text(text)


def redact_value(value: Any) -> Any:
    return default_redactor.redact_value(value)


def redact_mapping(data: Mapping[Any, Any]) -> dict[Any, Any]:
    return default_redactor.redact_mapping(data)


_STD_RECORD_ATTRS = frozenset(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


class RedactingFilter(logging.Filter):
    """Redact message, arguments, tracebacks and extra fields of each record.

    Attach it to handlers, not loggers. Logger-level filters do not run for
    records propagated from child loggers.
    """

    def __init__(self, redactor: Redactor | None = None) -> None:
        super().__init__()
        self._redactor = redactor or default_redactor

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            message = str(record.msg)
        record.msg = self._redactor.redact_text(message)
        record.args = None

        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = self._redactor.redact_text(record.exc_text)
        if record.stack_info:
            record.stack_info = self._redactor.redact_text(record.stack_info)

        for name, val in list(record.__dict__.items()):
            if name in _STD_RECORD_ATTRS:
                continue
            record.__dict__[name] = (
                REDACTED
                if val is not None and self._redactor.is_sensitive_key(name)
                else self._redactor.redact_value(val)
            )
        return True


def _resolve_loggers(loggers: Iterable[str | logging.Logger | None]) -> list[logging.Logger]:
    return [t if isinstance(t, logging.Logger) else logging.getLogger(t) for t in loggers]


def install_log_redaction(
    redactor: Redactor | None = None,
    *,
    loggers: Iterable[str | logging.Logger | None] = (None,),
) -> RedactingFilter:
    """Attach a RedactingFilter to every handler of the given loggers (default: root).

    Handlers that already carry a RedactingFilter are skipped, so calling this
    twice does not stack filters. ``None`` means the root logger.
    """
    flt = RedactingFilter(redactor)
    for logger in _resolve_loggers(loggers):
        for handler in logger.handlers:
            if not any(isinstance(f, RedactingFilter) for f in handler.filters):
                handler.addFilter(flt)
    return flt


def remove_log_redaction(
    flt: RedactingFilter | None = None,
    *,
    loggers: Iterable[str | logging.Logger | None] = (None,),
) -> int:
    """Remove ``flt`` (or, when omitted, every RedactingFilter) from the loggers' handlers.

    Returns how many filters were removed.
    """
    removed = 0
    for logger in _resolve_loggers(loggers):
        for handler in logger.handlers:
            for existing in list(handler.filters):
                if (flt is None and isinstance(existing, RedactingFilter)) or existing is flt:
                    handler.removeFilter(existing)
                    removed += 1
    return removed