"""Isolated unit tests: each regex and replacement helper is exercised on its own.

The pattern tests call ``pattern.sub(replacement, text)`` directly, so they do
not depend on the built-in rules in redaction.py or on rule ordering.
"""
from __future__ import annotations

import dataclasses
import re

import pytest

import app.observability.pii_patterns as pii
from app.observability.pii_patterns import PATTERNS, SPECS


def apply(name: str, text: str) -> str:
    pattern, repl = PATTERNS[name]
    return pattern.sub(repl, text)


# --------------------------------------------------------------------------
# Every pattern: shared properties
# --------------------------------------------------------------------------
@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.name)
def test_spec_is_well_formed(spec):
    assert re.fullmatch(r"[a-z][a-z0-9_]*", spec.name)
    assert isinstance(spec.pattern, re.Pattern)
    assert spec.description.endswith(".")
    assert spec.rule == (spec.pattern, spec.replacement)
    assert callable(spec.replacement) or spec.replacement.startswith("[REDACTED_")


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.name)
def test_pattern_never_matches_empty_or_whitespace(spec):
    for text in ("", " ", "\n", "\t  \n"):
        assert spec.pattern.sub(spec.replacement, text) == text


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.name)
def test_pattern_never_matches_an_empty_string(spec):
    assert spec.pattern.search("") is None


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.name)
def test_specs_are_immutable(spec):
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.name = "other"  # type: ignore[misc]


# --------------------------------------------------------------------------
# Per-pattern: positives, negatives, boundaries
# --------------------------------------------------------------------------
CASES: dict[str, dict[str, list]] = {
    "za_phone_bare": {
        "hit": [
            ("27821234567", "[REDACTED_PHONE]"),
            ("call 27821234567.", "call [REDACTED_PHONE]."),
            ("(27721234567)", "([REDACTED_PHONE])"),
            ("27111234567", "[REDACTED_PHONE]"),
            ("a 27821234567 b 27831234567", "a [REDACTED_PHONE] b [REDACTED_PHONE]"),
        ],
        "miss": ["227821234567", "278212345678", "27921234567", "v27821234567", "2782123456", "27.821234567"],
    },
    "za_id_labeled": {
        "hit": [
            ("ID number: 8001015009088", "ID number: [REDACTED_ID]"),
            ("id no=8001015009088", "id no=[REDACTED_ID]"),
            ("SA ID: 8001015009088", "SA ID: [REDACTED_ID]"),
            ("ID # 8001015009088", "ID # [REDACTED_ID]"),
        ],
        "miss": ["ID number: 800101500908", "ID number: 80010150090881", "valid 8001015009088", "id: abc"],
    },
    "za_company_reg": {
        "hit": [
            ("2015/123456/07", "[REDACTED_COMPANY_REG]"),
            ("(2015/123456/07)", "([REDACTED_COMPANY_REG])"),
            ("a 1999/000001/23, b 2020/999999/06", "a [REDACTED_COMPANY_REG], b [REDACTED_COMPANY_REG]"),
        ],
        "miss": ["12015/123456/07", "2015/123456/071", "2015/12345/07", "2015/123456", "2015-123456-07"],
    },
    "za_vat": {
        "hit": [
            ("VAT no: 4123456789", "VAT no: [REDACTED_VAT]"),
            ("vat number 4123456789", "vat number [REDACTED_VAT]"),
            ("VAT reg. no = 4123456789", "VAT reg. no = [REDACTED_VAT]"),
            ("VAT 4123456789", "VAT [REDACTED_VAT]"),
            ("VAT: 4123456789,", "VAT: [REDACTED_VAT],"),
        ],
        "miss": ["VAT 3123456789", "VAT 41234567890", "VAT 412345678", "ref 4123456789", "VAT included"],
    },
    "za_tax_ref": {
        "hit": [
            ("Tax reference number: 0123456789", "Tax reference number: [REDACTED_TAX_REF]"),
            ("income tax ref = 9876543210", "income tax ref = [REDACTED_TAX_REF]"),
            ("tax no: 0123456789", "tax no: [REDACTED_TAX_REF]"),
        ],
        "miss": ["tax ref: 012345678", "tax ref: 01234567890", "tax ref 0123456789", "tax is 0123456789"],
    },
    "bank_account": {
        "hit": [
            ("Account number: 1234 5678 90", "Account number: [REDACTED_ACCOUNT]"),
            ("acc no=62012345678", "acc no=[REDACTED_ACCOUNT]"),
            ("acct: 123456789", "acct: [REDACTED_ACCOUNT]"),
            ("ACCOUNT: 1234567", "ACCOUNT: [REDACTED_ACCOUNT]"),
        ],
        "miss": ["account: abc", "account: 12345", "account 1234567", "accounting: 1234567", "account: "],
    },
    "bank_branch_code": {
        "hit": [
            ("Branch code: 250655", "Branch code: [REDACTED_BRANCH]"),
            ("branch no = 12345", "branch no = [REDACTED_BRANCH]"),
            ("BRANCHCODE: 632005", "BRANCHCODE: [REDACTED_BRANCH]"),
        ],
        "miss": ["branch code: 1234", "branch code: 1234567", "branch 250655", "branch of 250655"],
    },
    "iban": {
        "hit": [
            ("GB82 WEST 1234 5698 7654 32", "[REDACTED_IBAN]"),
            ("GB82WEST12345698765432", "[REDACTED_IBAN]"),
            ("DE89370400440532013000", "[REDACTED_IBAN]"),
            ("NL91 ABNA 0417 1643 00", "[REDACTED_IBAN]"),
            ("FR14 2004 1010 0505 0001 3M02 606", "[REDACTED_IBAN]"),
            ("pay to GB82 WEST 1234 5698 7654 32.", "pay to [REDACTED_IBAN]."),
        ],
        "miss": ["GB82 WEST 1234 5698 7654 33", "DE89370400440532013001", "AB12 CDEF GHIJ", "gb82west12345698765432"],
    },
    "dob": {
        "hit": [
            ("DOB: 1990-05-17", "DOB: [REDACTED_DOB]"),
            ("date of birth: 17/05/1990", "date of birth: [REDACTED_DOB]"),
            ("Birthdate=17.05.1990", "Birthdate=[REDACTED_DOB]"),
            ("birth date: 5-1-90", "birth date: [REDACTED_DOB]"),
        ],
        "miss": ["DOB 1990-05-17", "dob: unknown", "date: 1990-05-17", "birthday: 1990-05-17"],
    },
    "passport": {
        "hit": [
            ("Passport No: A1234567", "Passport No: [REDACTED_PASSPORT]"),
            ("passport: M12345678", "passport: [REDACTED_PASSPORT]"),
            ("passport # 123456789", "passport # [REDACTED_PASSPORT]"),
            ("PASSPORT=ab123456", "PASSPORT=[REDACTED_PASSPORT]"),
        ],
        "miss": ["passport: AB1", "passport A1234567", "passport: A1234567890", "passport control: yes"],
    },
    "medical_aid": {
        "hit": [
            ("Medical aid number: ABC123456", "Medical aid number: [REDACTED_MEMBER_NO]"),
            ("policy no: PL-99887766", "policy no: [REDACTED_MEMBER_NO]"),
            ("member number=A1B2C3D4", "member number=[REDACTED_MEMBER_NO]"),
            ("Membership no # 12345678", "Membership no # [REDACTED_MEMBER_NO]"),
        ],
        "miss": ["member no 12345678", "members: 12345678", "policy: 12345678", "policy no: 1234"],
    },
    "us_ssn": {
        "hit": [
            ("123-45-6789", "[REDACTED_SSN]"),
            ("ssn 123-45-6789 end", "ssn [REDACTED_SSN] end"),
            ("(123-45-6789)", "([REDACTED_SSN])"),
            ("078-05-1120", "[REDACTED_SSN]"),
        ],
        "miss": [
            "000-12-3456", "666-12-3456", "900-12-3456", "999-12-3456", "123-00-6789",
            "123-45-0000", "1123-45-6789", "123-45-67890", "123456789", "12-345-6789",
        ],
    },
    "home_dir_user": {
        "hit": [
            (r"C:\Users\Thabo\Documents", r"C:\Users\[REDACTED_USER]\Documents"),
            (r"c:\users\thabo\x", r"c:\users\[REDACTED_USER]\x"),
            ("/home/thabo/app", "/home/[REDACTED_USER]/app"),
            ("/Users/thabo/app", "/Users/[REDACTED_USER]/app"),
            (r"D:\Users\a.b-c_d\f", r"D:\Users\[REDACTED_USER]\f"),
        ],
        "miss": [
            r"C:\Users\Public\Docs", r"C:\Users\Default\AppData", r"C:\Users\Default User\x",
            "/home/Shared/files", "/home/SHARED/files", r"C:\Program Files\app", "users home",
        ],
    },
    "mac_address": {
        "hit": [
            ("00:1A:2B:3C:4D:5E", "[REDACTED_MAC]"),
            ("00-1a-2b-3c-4d-5e", "[REDACTED_MAC]"),
            ("mac=00:1a:2b:3c:4d:5e;", "mac=[REDACTED_MAC];"),
        ],
        "miss": ["00:1A:2B:3C:4D", "00:1A:2B:3C:4D:5E:6F", "GG:1A:2B:3C:4D:5E", "001A2B3C4D5E", "x00:1A:2B:3C:4D:5E"],
    },
    "labeled_name": {
        "hit": [
            ('full_name: "Thabo Mokoena", x', 'full_name: "[REDACTED_NAME]", x'),
            ("Surname=Mokoena\nnext", "Surname=[REDACTED_NAME]\nnext"),
            ("first name: Thabo", "first name: [REDACTED_NAME]"),
            ("last_name = Mokoena;", "last_name = [REDACTED_NAME];"),
            ("{'surname': 'Dlamini'}", "{'surname': '[REDACTED_NAME]'}"),
        ],
        "miss": ["full name field is required", "surname: [REDACTED_NAME]", "surname:   ", "name: Thabo"],
    },
    "labeled_address": {
        "hit": [
            ("home address: 12 Long St, Cape Town", "home address: [REDACTED_ADDRESS], Cape Town"),
            ("address=12 Long St", "address=[REDACTED_ADDRESS]"),
            ("billing_address: 5 Main Rd", None),
            ("Postal Address: PO Box 1", "Postal Address: [REDACTED_ADDRESS]"),
            ("address_line1=5 Main Rd", "address_line1=[REDACTED_ADDRESS]"),
        ],
        "miss": ["the address was updated", "address: [REDACTED_ADDRESS]", "address:  "],
    },
    "labeled_person_id": {
        "hit": [
            ('customer_id: "CUST-00123"', 'customer_id: "[REDACTED_PERSON_ID]"'),
            ("employee no #E12345", "employee no #[REDACTED_PERSON_ID]"),
            ("patient id=P-9981", "patient id=[REDACTED_PERSON_ID]"),
            ("client_number: 000123", "client_number: [REDACTED_PERSON_ID]"),
            ("staff nr = S77", None),
        ],
        "miss": ["customer_id: ab", "customer id", "user_id: 12345", "customer_id: [REDACTED_PERSON_ID]"],
    },
    "geo_coordinates": {
        "hit": [
            ("lat=-33.924870 lon: 18.424055", "lat=[REDACTED_COORD] lon: [REDACTED_COORD]"),
            ("latitude: 51.5074", "latitude: [REDACTED_COORD]"),
            ("lng = -0.1278", "lng = [REDACTED_COORD]"),
            ("Longitude=151.2093", "Longitude=[REDACTED_COORD]"),
        ],
        "miss": ["lat=12", "lat=12.5", "latitude of the building", "lat: n/a", "flat=1.2345"],
    },
    "uk_nino": {
        "hit": [
            ("AB 12 34 56 C", "[REDACTED_NINO]"),
            ("ab123456c", "[REDACTED_NINO]"),
            ("nino JG103759A.", "nino [REDACTED_NINO]."),
        ],
        "miss": ["QQ 12 34 56 C", "AB 12 34 56 E", "DA 12 34 56 C", "AB 12 34 56", "xAB 12 34 56 C"],
    },
}

FREE_TEXT = {"labeled_name", "labeled_address"}


def test_every_pattern_has_cases():
    assert set(CASES) == {s.name for s in SPECS}


HITS = [(n, raw, exp) for n, c in CASES.items() for raw, exp in c["hit"] if exp is not None]
HITS_NO_EXACT = [(n, raw) for n, c in CASES.items() for raw, exp in c["hit"] if exp is None]
MISSES = [(n, raw) for n, c in CASES.items() for raw in c["miss"]]


@pytest.mark.parametrize("name, raw, expected", HITS, ids=[f"{n}:{r[:28]}" for n, r, _ in HITS])
def test_pattern_hits(name, raw, expected):
    assert apply(name, raw) == expected


@pytest.mark.parametrize("name, raw", HITS_NO_EXACT, ids=[f"{n}:{r[:28]}" for n, r in HITS_NO_EXACT])
def test_pattern_hits_without_exact_output(name, raw):
    assert apply(name, raw) != raw
    assert "[REDACTED_" in apply(name, raw)


@pytest.mark.parametrize("name, raw", MISSES, ids=[f"{n}:{r[:28]}" for n, r in MISSES])
def test_pattern_misses(name, raw):
    assert apply(name, raw) == raw


@pytest.mark.parametrize("name, raw, expected", HITS, ids=[f"{n}:{r[:28]}" for n, r, _ in HITS])
def test_pattern_is_idempotent(name, raw, expected):
    assert apply(name, expected) == expected


@pytest.mark.parametrize("name, raw, expected", HITS, ids=[f"{n}:{r[:28]}" for n, r, _ in HITS])
def test_pattern_survives_surrounding_text(name, raw, expected):
    if name in FREE_TEXT:  # their values run to the end of the line by design
        assert apply(name, f"prefix\n{raw}\nsuffix") == f"prefix\n{expected}\nsuffix"
    else:
        assert apply(name, f"prefix | {raw} | suffix") == f"prefix | {expected} | suffix"


@pytest.mark.parametrize("name, raw, expected", HITS, ids=[f"{n}:{r[:28]}" for n, r, _ in HITS])
def test_pattern_handles_repeated_occurrences(name, raw, expected):
    joined = f"{raw}\n{raw}"
    assert apply(name, joined) == f"{expected}\n{expected}"


# --------------------------------------------------------------------------
# Replacement helpers
# --------------------------------------------------------------------------
def test_keep_label_keeps_group_one_only():
    sub = pii._keep_label("[X]")
    found = re.search(r"(label: )(value)", "label: value")
    assert sub(found) == "label: [X]"


def test_iban_sub_accepts_valid_and_lowercase_spacing():
    found = re.search(r".+", "GB82 WEST 1234 5698 7654 32")
    assert pii._iban_sub(found) == "[REDACTED_IBAN]"


def test_iban_sub_rejects_bad_checksum_length_and_returns_input():
    for text in ("GB82 WEST 1234 5698 7654 33", "GB82 WEST 1234", "X" * 40):
        found = re.search(r".+", text)
        assert pii._iban_sub(found) == text


@pytest.mark.parametrize(
    "ssn, masked",
    [
        ("123-45-6789", True),
        ("078-05-1120", True),
        ("000-45-6789", False),
        ("666-45-6789", False),
        ("900-45-6789", False),
        ("999-45-6789", False),
        ("123-00-6789", False),
        ("123-45-0000", False),
    ],
)
def test_ssn_sub_rules(ssn, masked):
    found = re.search(r".+", ssn)
    assert (pii._ssn_sub(found) == "[REDACTED_SSN]") is masked
    if not masked:
        assert pii._ssn_sub(found) == ssn


@pytest.mark.parametrize(
    "user, kept",
    [("Public", True), ("PUBLIC", True), ("default", True), ("Shared", True), ("All Users", True),
     ("Default User", True), ("thabo", False), ("Admin", False)],
)
def test_home_dir_sub_keeps_system_directories(user, kept):
    found = re.search(r"(C:\\Users\\)(.+)", rf"C:\Users\{user}")
    out = pii._home_dir_sub(found)
    assert (out == found.group(0)) is kept
    if not kept:
        assert out == r"C:\Users\[REDACTED_USER]"


# --------------------------------------------------------------------------
# Selection API edge cases
# --------------------------------------------------------------------------
def test_module_exports_are_importable():
    for name in pii.__all__:
        assert hasattr(pii, name), name


def test_default_and_opt_in_partition_all_patterns():
    assert pii.DEFAULT_ENABLED + pii.OPT_IN == tuple(s.name for s in SPECS if s.default) + tuple(
        s.name for s in SPECS if not s.default
    )
    assert set(pii.OPT_IN) == {"labeled_name", "labeled_address", "labeled_person_id", "geo_coordinates", "uk_nino"}


def test_app_patterns_preserves_registry_order():
    assert pii.app_patterns() == [PATTERNS[n] for n in pii.DEFAULT_ENABLED]
    assert pii.app_patterns(["dob", "iban"]) == [PATTERNS["dob"], PATTERNS["iban"]]


def test_app_patterns_accepts_generators_and_tuples():
    assert pii.app_patterns(n for n in ("iban",)) == [PATTERNS["iban"]]
    assert pii.app_patterns(("iban",), disabled=("iban",)) == []


def test_enabled_overrides_include_opt_in():
    assert pii.app_patterns(["iban"], include_opt_in=True) == [PATTERNS["iban"]]


def test_extra_rules_survive_empty_selection():
    extra = (re.compile("x"), "y")
    assert pii.app_patterns([], extra=[extra]) == [extra]


def test_describe_patterns_shape():
    for name, default, description in pii.describe_patterns():
        assert isinstance(name, str) and isinstance(default, bool) and description


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("", list(pii.DEFAULT_ENABLED)),
        (" , ,", list(pii.DEFAULT_ENABLED)),
        ("iban,iban,dob", ["iban", "dob"]),
        (" iban , dob ", ["iban", "dob"]),
        ("all,-all_not_a_name", None),
    ],
)
def test_parse_selection_edge_cases(spec, expected):
    if expected is None:
        with pytest.raises(KeyError):
            pii.parse_selection(spec)
    else:
        assert pii.parse_selection(spec) == expected


def test_parse_selection_removal_order_does_not_matter():
    a = pii.parse_selection("default,-iban,labeled_name")
    b = pii.parse_selection("-iban,default,labeled_name")
    assert a == b and "iban" not in a and "labeled_name" in a


def test_parse_selection_result_round_trips_through_app_patterns():
    names = pii.parse_selection("default,uk_nino,-mac_address")
    assert pii.app_patterns(names) == [PATTERNS[n] for n in names]


def test_selection_from_env_propagates_errors(monkeypatch):
    monkeypatch.setenv("REDACTION_PII_PATTERNS", "does_not_exist")
    with pytest.raises(KeyError):
        pii.selection_from_env()


# --------------------------------------------------------------------------
# JSON-style keys: quoted labels, snake_case words, quoted values
# --------------------------------------------------------------------------
JSON_CASES = [
    ("za_id_labeled", '{"id_number": "8001015009088"}', '{"id_number": "[REDACTED_ID]"}'),
    ("za_vat", '{"vat_number": "4123456789"}', '{"vat_number": "[REDACTED_VAT]"}'),
    ("za_vat", "VAT reg. no = 4123456789", "VAT reg. no = [REDACTED_VAT]"),
    ("za_tax_ref", '{"tax_reference_number": "0123456789"}', '{"tax_reference_number": "[REDACTED_TAX_REF]"}'),
    ("bank_account", '{"account_number": "1234567890"}', '{"account_number": "[REDACTED_ACCOUNT]"}'),
    ("bank_branch_code", '{"branch_code": "250655"}', '{"branch_code": "[REDACTED_BRANCH]"}'),
    ("dob", '{"dob": "1990-05-17"}', '{"dob": "[REDACTED_DOB]"}'),
    ("dob", '{"date_of_birth": "1990-05-17"}', '{"date_of_birth": "[REDACTED_DOB]"}'),
    ("passport", '{"passport_number": "A1234567"}', '{"passport_number": "[REDACTED_PASSPORT]"}'),
    ("medical_aid", '{"medical_aid_number": "ABC123456"}', '{"medical_aid_number": "[REDACTED_MEMBER_NO]"}'),
    ("labeled_name", '{"full_name": "Thabo Mokoena"}', '{"full_name": "[REDACTED_NAME]"}'),
    ("labeled_name", "{'surname': 'Dlamini'}", "{'surname': '[REDACTED_NAME]'}"),
    ("labeled_address", '{"billing_address": "5 Main Rd"}', '{"billing_address": "[REDACTED_ADDRESS]"}'),
    ("labeled_person_id", '{"customer_id": "CUST-00123"}', '{"customer_id": "[REDACTED_PERSON_ID]"}'),
    ("geo_coordinates", '{"latitude": -33.92487, "x": 1}', '{"latitude": [REDACTED_COORD], "x": 1}'),
]


@pytest.mark.parametrize("name, raw, expected", JSON_CASES, ids=[f"{n}:{r[:30]}" for n, r, _ in JSON_CASES])
def test_json_style_inputs(name, raw, expected):
    assert apply(name, raw) == expected
    assert apply(name, expected) == expected


@pytest.mark.parametrize(
    "name, raw",
    [
        ("za_id_labeled", "valid_id: 8001015009088"),
        ("dob", '{"dobby": "1990-05-17"}'),
        ("passport", '{"passport_control": "A1234567"}'),
        ("labeled_name", '{"fullname_hint": "x"}'),
    ],
)
def test_json_style_near_misses_are_untouched(name, raw):
    assert apply(name, raw) == raw