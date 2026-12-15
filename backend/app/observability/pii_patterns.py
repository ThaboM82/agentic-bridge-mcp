r"""App-specific PII patterns for app.observability.redaction.Redactor.

Usage
-----
    from app.observability.redaction import Redactor
    from app.observability.pii_patterns import app_patterns

    redactor = Redactor(priority_patterns=app_patterns())
    redactor.redact_text("VAT no: 4123456789, DOB: 1990-05-17")

Choosing patterns
-----------------
    app_patterns()                                   # the default set
    app_patterns(include_opt_in=True)                # default set + risky opt-ins
    app_patterns(["iban", "dob"])                    # exactly these two
    app_patterns(disabled=["mac_address"])           # default set minus one
    app_patterns(extra=[(re.compile(r"X-\d{6}"), "[REDACTED_X]")])

    app_patterns(parse_selection("default,labeled_name,-mac_address"))  # env style
    app_patterns(selection_from_env())               # reads REDACTION_PII_PATTERNS

Design notes
------------
* Patterns that need context (a label such as "account" or "passport") only fire
  next to that label. That keeps false positives low on eval data, which is full
  of numbers.
* Patterns that are risky on free text (names, addresses, customer IDs,
  coordinates, UK NINO) are opt-in.
* Every regex uses bounded quantifiers and token-boundary anchors, so matching
  time stays linear in input size.
* Rules are meant for ``Redactor(priority_patterns=...)`` so they run before the
  built-in phone and card rules and can label values more precisely.
* Replacements are idempotent: running a redacted string through again is a no-op.
"""
from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

Replacement = str | Callable[[re.Match[str]], str]
Rule = tuple[re.Pattern[str], Replacement]

__all__ = [
    "DEFAULT_ENABLED",
    "ENV_VAR",
    "OPT_IN",
    "PATTERNS",
    "PatternSpec",
    "SPECS",
    "app_patterns",
    "describe_patterns",
    "parse_selection",
    "selection_from_env",
]

ENV_VAR = "REDACTION_PII_PATTERNS"


@dataclass(frozen=True)
class PatternSpec:
    name: str
    pattern: re.Pattern[str]
    replacement: Replacement
    description: str
    default: bool = True

    @property
    def rule(self) -> Rule:
        return (self.pattern, self.replacement)


# --------------------------------------------------------------------------
# Replacement helpers
# --------------------------------------------------------------------------
def _keep_label(placeholder: str) -> Callable[[re.Match[str]], str]:
    """Keep group 1 (the label) and replace the value after it."""
    def _sub(match: re.Match[str]) -> str:
        return f"{match.group(1)}{placeholder}"
    return _sub


def _iban_sub(match: re.Match[str]) -> str:
    raw = re.sub(r"\s", "", match.group(0)).upper()
    if not 15 <= len(raw) <= 34:
        return match.group(0)
    rearranged = raw[4:] + raw[:4]
    numeric = "".join(str(int(ch, 36)) for ch in rearranged)
    return "[REDACTED_IBAN]" if int(numeric) % 97 == 1 else match.group(0)


def _home_dir_sub(match: re.Match[str]) -> str:
    if match.group(2).lower() in {"public", "default", "shared", "all users", "default user"}:
        return match.group(0)
    return f"{match.group(1)}[REDACTED_USER]"


def _ssn_sub(match: re.Match[str]) -> str:
    area, group, serial = match.group(0).split("-")
    invalid = area in {"000", "666"} or area.startswith("9") or group == "00" or serial == "0000"
    return match.group(0) if invalid else "[REDACTED_SSN]"


# --------------------------------------------------------------------------
# Regex fragments
# --------------------------------------------------------------------------
_SP0 = r"[\s_]{0,3}"                      # optional gap between label words ("tax ref", "tax_ref")
_SP1 = r"[\s_]{1,3}"                      # required gap between label words
_SEP = r"[\"']?\s{0,3}[:#=]\s{0,3}[\"']?"  # separator that must be present; tolerates JSON quotes
_SEP_STRICT = r"[\"']?\s{0,3}[:=]\s{0,3}[\"']?"  # same, but without '#'
_NO = r"(?:no|num|number|nr)"            # "no", "num", "number", "nr"
_VALUE_END = r"(?![\s]|\[REDACTED)[^\n,;\"'}\]]{1,80}"  # free-text value up to a delimiter

SPECS: tuple[PatternSpec, ...] = (
    PatternSpec(
        "za_phone_bare",
        re.compile(r"(?<![\w.])27[1-8]\d{8}(?![\w])"),
        "[REDACTED_PHONE]",
        "South African number written as 27821234567 (no + or spaces).",
    ),
    PatternSpec(
        "za_id_labeled",
        re.compile(rf"(?i)\b((?:sa{_SP1})?id{_SP0}{_NO}?\.?{_SEP})\d{{13}}\b"),
        _keep_label("[REDACTED_ID]"),
        "13-digit ID after an 'ID number' label, even if the checksum is wrong.",
    ),
    PatternSpec(
        "za_company_reg",
        re.compile(r"(?<![\d/])\d{4}/\d{6}/\d{2}(?![\d/])"),
        "[REDACTED_COMPANY_REG]",
        "Company registration such as 2015/123456/07.",
    ),
    PatternSpec(
        "za_vat",
        re.compile(
            rf"(?i)\b(vat(?:{_SP0}(?:reg(?:istration)?|{_NO})\.?){{0,3}}"
            r"[\"']?\s{0,3}[:#=]?\s{0,3}[\"']?)4\d{9}\b"
        ),
        _keep_label("[REDACTED_VAT]"),
        "10-digit VAT number starting with 4, after a VAT label.",
    ),
    PatternSpec(
        "za_tax_ref",
        re.compile(
            rf"(?i)\b((?:income{_SP1})?tax{_SP1}(?:ref(?:erence)?|{_NO})"
            rf"(?:{_SP1}{_NO})?\.?{_SEP})\d{{10}}\b"
        ),
        _keep_label("[REDACTED_TAX_REF]"),
        "10-digit SARS tax reference after a tax label.",
    ),
    PatternSpec(
        "bank_account",
        re.compile(
            rf"(?i)\b(acc(?:ount|t)?(?:{_SP0}{_NO})?\.?{_SEP})\d[\d ]{{5,20}}\d"
        ),
        _keep_label("[REDACTED_ACCOUNT]"),
        "Bank account number after an 'account' label.",
    ),
    PatternSpec(
        "bank_branch_code",
        re.compile(rf"(?i)\b(branch(?:{_SP0}code|{_SP0}{_NO})\.?{_SEP})\d{{5,6}}\b"),
        _keep_label("[REDACTED_BRANCH]"),
        "5-6 digit branch code after a 'branch code' label.",
    ),
    PatternSpec(
        "iban",
        re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b"),
        _iban_sub,
        "IBAN validated with mod-97, so ordinary codes are left alone.",
    ),
    PatternSpec(
        "dob",
        re.compile(
            rf"(?i)\b((?:dob|date{_SP1}of{_SP1}birth|birth{_SP0}date){_SEP_STRICT})"
            r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"
        ),
        _keep_label("[REDACTED_DOB]"),
        "Numeric date after a DOB / date-of-birth label.",
    ),
    PatternSpec(
        "passport",
        re.compile(
            rf"(?i)\b(passport(?:{_SP0}{_NO}|{_SP0}#)?\.?{_SEP})[A-Z0-9]{{6,9}}\b"
        ),
        _keep_label("[REDACTED_PASSPORT]"),
        "Passport number after a passport label.",
    ),
    PatternSpec(
        "medical_aid",
        re.compile(
            rf"(?i)\b((?:medical{_SP1}aid|member(?:ship)?|policy){_SP1}{_NO}\.?{_SEP})"
            r"[A-Z0-9][A-Z0-9\-]{4,19}\b"
        ),
        _keep_label("[REDACTED_MEMBER_NO]"),
        "Medical-aid, membership or policy number after its label.",
    ),
    PatternSpec(
        "us_ssn",
        re.compile(r"(?<![\w-])\d{3}-\d{2}-\d{4}(?![\w-])"),
        _ssn_sub,
        "US SSN in 123-45-6789 form (invalid area/group/serial values are skipped).",
    ),
    PatternSpec(
        "home_dir_user",
        re.compile(r"(?i)((?:[A-Z]:)?[\\/](?:Users|home)[\\/])([^\\/\s\"']{1,64})"),
        _home_dir_sub,
        "OS username inside C:\\Users\\<name>\\ and /home/<name>/ paths.",
    ),
    PatternSpec(
        "mac_address",
        re.compile(r"(?i)(?<![\w:\-])(?:[0-9a-f]{2}[:\-]){5}[0-9a-f]{2}(?![\w:\-])"),
        "[REDACTED_MAC]",
        "Hardware (MAC) addresses.",
    ),
    # ----- opt-in: useful but noisy on free text ----------------------------
    PatternSpec(
        "labeled_name",
        re.compile(
            rf"(?i)\b((?:full{_SP0}name|first{_SP0}name|last{_SP0}name|surname){_SEP_STRICT})"
            rf"{_VALUE_END}"
        ),
        _keep_label("[REDACTED_NAME]"),
        "Value after full_name / first_name / last_name / surname.",
        default=False,
    ),
    PatternSpec(
        "labeled_address",
        re.compile(
            rf"(?i)\b((?:(?:street|postal|home|physical|billing|delivery){_SP1})?address(?:_line\d?)?"
            rf"{_SEP_STRICT}){_VALUE_END}"
        ),
        _keep_label("[REDACTED_ADDRESS]"),
        "Value after an address label.",
        default=False,
    ),
    PatternSpec(
        "labeled_person_id",
        re.compile(
            rf"(?i)\b((?:employee|staff|customer|client|patient)[_ ]?(?:id|{_NO}){_SEP})"
            r"[A-Z0-9][A-Z0-9\-_]{2,39}"
        ),
        _keep_label("[REDACTED_PERSON_ID]"),
        "Employee / customer / client / patient IDs after their label.",
        default=False,
    ),
    PatternSpec(
        "geo_coordinates",
        re.compile(
            rf"(?i)\b((?:lat(?:itude)?|lon(?:g|gitude)?|lng){_SEP_STRICT})-?\d{{1,3}}\.\d{{3,}}"
        ),
        _keep_label("[REDACTED_COORD]"),
        "Precise latitude / longitude values after their label.",
        default=False,
    ),
    PatternSpec(
        "uk_nino",
        re.compile(
            r"(?i)(?<![\w])[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z]\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D](?![\w])"
        ),
        "[REDACTED_NINO]",
        "UK National Insurance number.",
        default=False,
    ),
)

_BY_NAME: dict[str, PatternSpec] = {spec.name: spec for spec in SPECS}
assert len(_BY_NAME) == len(SPECS), "duplicate pattern name"

PATTERNS: dict[str, Rule] = {spec.name: spec.rule for spec in SPECS}
DEFAULT_ENABLED: tuple[str, ...] = tuple(s.name for s in SPECS if s.default)
OPT_IN: tuple[str, ...] = tuple(s.name for s in SPECS if not s.default)


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def describe_patterns() -> list[tuple[str, bool, str]]:
    """(name, enabled_by_default, description) for every pattern."""
    return [(s.name, s.default, s.description) for s in SPECS]


def _check_names(names: Iterable[str]) -> tuple[str, ...]:
    resolved = tuple(names)
    unknown = [n for n in resolved if n not in _BY_NAME]
    if unknown:
        raise KeyError(f"Unknown PII pattern(s) {unknown}. Available: {sorted(_BY_NAME)}")
    return resolved


def app_patterns(
    enabled: Iterable[str] | None = None,
    *,
    disabled: Iterable[str] = (),
    include_opt_in: bool = False,
    extra: Iterable[Rule] = (),
) -> list[Rule]:
    """Return rules for ``Redactor(priority_patterns=...)``.

    ``enabled=None`` selects the default set (plus the opt-in set when
    ``include_opt_in`` is true). An explicit ``enabled`` list selects exactly
    those names. ``disabled`` is subtracted last. Unknown names raise KeyError.
    """
    if enabled is None:
        names = DEFAULT_ENABLED + (OPT_IN if include_opt_in else ())
    else:
        names = _check_names(enabled)
    removed = set(_check_names(disabled))
    seen: set[str] = set()
    rules: list[Rule] = []
    for name in names:
        if name in removed or name in seen:
            continue
        seen.add(name)
        rules.append(_BY_NAME[name].rule)
    rules.extend(extra)
    return rules


def parse_selection(spec: str) -> list[str]:
    """Parse "default,labeled_name,-mac_address" into a list of pattern names.

    Tokens: ``default`` (default set), ``all`` (every pattern), ``name`` (add),
    ``-name`` (remove). A selection made only of removals starts from the default set.
    """
    tokens = [t.strip() for t in spec.split(",") if t.strip()]
    adds = [t for t in tokens if not t.startswith("-")]
    removes = [t[1:].strip() for t in tokens if t.startswith("-")]
    names: list[str] = [] if adds else list(DEFAULT_ENABLED)
    for token in adds:
        if token == "default":
            names.extend(DEFAULT_ENABLED)
        elif token == "all":
            names.extend(_BY_NAME)
        else:
            names.append(token)
    _check_names(names)
    _check_names(removes)
    deduped = list(dict.fromkeys(names))
    return [n for n in deduped if n not in set(removes)]


def selection_from_env(var: str = ENV_VAR) -> list[str] | None:
    """Read a selection from the environment; None means "use the defaults"."""
    raw = os.environ.get(var, "").strip()
    return parse_selection(raw) if raw else None