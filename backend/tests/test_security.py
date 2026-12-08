"""
Tests for security primitives.

Contracts:
- Password and API-key verification return False for invalid credentials.
- Password hashing and API-key hashing reject invalid creation input.
- JWT creation rejects invalid claims and lifetimes.
- JWT decoding validates signatures, claims, token types, and revocation.
- Explicit secret_key=None loads the secret from application settings.
- JWT_SECRET_KEY takes precedence and falls back to SECRET_KEY.
- Missing or unsafe configured secrets are rejected.
- All JWT keys in this file are test-only fixtures.

These tests do not measure timing resistance, prove random-source quality,
or validate deployment configuration.
"""

from __future__ import annotations

import base64
import json
import time
from datetime import timedelta
from uuid import UUID, uuid4

import jwt
import pytest
from pydantic import SecretStr

from app.core import security as security_module
from app.core.exceptions import AuthenticationError
from app.core.security import (
    APIKeyService,
    InvalidCredentialsError,
    InvalidTokenError,
    JWTService,
    PasswordService,
    SecurityError,
    TokenRevokedError,
    WeakSecretError,
    constant_time_equals,
    generate_numeric_confirmation_code,
    generate_secure_token,
)


# ---------------------------------------------------------------------------
# Test-only configuration
# ---------------------------------------------------------------------------


TEST_SECRET = (
    "test-only-primary-key-"
    "0123456789abcdefghijklmnopqrstuvwxyz-"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
)


OTHER_TEST_SECRET = (
    "test-only-secondary-key-"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ-"
    "9876543210zyxwvutsrqponmlkjihgfedcba"
)


TEST_ISSUER = "https://auth.example.com"
TEST_AUDIENCE = "agentic-bridge-mcp"


def make_jwt_service(**overrides) -> JWTService:
    """Build an isolated JWT service with explicit test configuration."""
    configuration = {
        "secret_key": TEST_SECRET,
        "algorithm": "HS256",
        "issuer": TEST_ISSUER,
        "audience": TEST_AUDIENCE,
        "access_token_expire_minutes": 30,
        "refresh_token_expire_days": 14,
        "leeway_seconds": 0,
    }
    configuration.update(overrides)

    return JWTService(**configuration)


def make_claims(**overrides) -> dict:
    """Build valid claims for tests that sign payloads directly."""
    now = int(time.time())

    claims = {
        "sub": "user_123",
        "token_type": "access",
        "roles": ["editor"],
        "scopes": ["workflow:execute"],
        "iat": now - 10,
        "exp": now + 300,
        "iss": TEST_ISSUER,
        "aud": TEST_AUDIENCE,
        "jti": str(uuid4()),
    }
    claims.update(overrides)

    return claims


def sign_claims(
    claims: dict,
    *,
    secret: str = TEST_SECRET,
    algorithm: str = "HS256",
) -> str:
    """Sign a test payload without applying JWTService creation policy."""
    return jwt.encode(
        claims,
        key=secret,
        algorithm=algorithm,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def jwt_service() -> JWTService:
    return make_jwt_service()


@pytest.fixture(scope="module")
def password_service() -> PasswordService:
    return PasswordService()


@pytest.fixture(scope="module")
def api_key_service() -> APIKeyService:
    return APIKeyService()


@pytest.fixture(scope="module")
def valid_password() -> str:
    return "Correct-Horse-Battery-Staple"


@pytest.fixture(scope="module")
def password_hash(
    password_service: PasswordService,
    valid_password: str,
) -> str:
    return password_service.hash_password(valid_password)


# ---------------------------------------------------------------------------
# Password hashing and verification
# ---------------------------------------------------------------------------


def test_password_hashing_round_trip(
    password_service,
    valid_password,
    password_hash,
):
    assert password_hash != valid_password
    assert password_hash.startswith("$argon2id$")
    assert password_service.verify_password(
        valid_password,
        password_hash,
    ) is True
    assert password_service.verify_password(
        "wrong-password",
        password_hash,
    ) is False


def test_password_hash_is_unique(
    password_service,
    valid_password,
    password_hash,
):
    second_hash = password_service.hash_password(valid_password)

    assert password_hash != second_hash


def test_password_hash_does_not_contain_plaintext(
    valid_password,
    password_hash,
):
    assert valid_password not in password_hash


@pytest.mark.parametrize(
    "password",
    ["", None, 123, True, b"password"],
)
def test_password_verification_returns_false_for_invalid_password(
    password_service,
    password_hash,
    password,
):
    assert password_service.verify_password(
        password,
        password_hash,
    ) is False


@pytest.mark.parametrize(
    "stored_hash",
    ["", None, 123, True, "not-a-password-hash"],
)
def test_password_verification_returns_false_for_invalid_hash(
    password_service,
    valid_password,
    stored_hash,
):
    assert password_service.verify_password(
        valid_password,
        stored_hash,
    ) is False


def test_password_verification_rejects_overlong_password(
    password_service,
    password_hash,
):
    password = "x" * (password_service.MAX_PASSWORD_LENGTH + 1)

    assert password_service.verify_password(
        password,
        password_hash,
    ) is False


@pytest.mark.parametrize(
    "password",
    [
        "",
        "short",
        "   ",
        None,
        123,
        True,
        b"not-a-string",
        "password",
        "12345678",
        "abcdefgh",
        "PASSWORD",
    ],
)
def test_password_hashing_rejects_invalid_type_or_length(
    password_service,
    password,
):
    with pytest.raises(InvalidCredentialsError):
        password_service.hash_password(password)


def test_password_hashing_rejects_overlong_password(password_service):
    password = "x" * (password_service.MAX_PASSWORD_LENGTH + 1)

    with pytest.raises(InvalidCredentialsError):
        password_service.hash_password(password)


def test_current_password_hash_does_not_need_rehash(
    password_service,
    password_hash,
):
    assert password_service.needs_rehash(password_hash) is False


@pytest.mark.parametrize(
    "stored_hash",
    [None, "", 123, "not-a-password-hash"],
)
def test_needs_rehash_returns_false_for_invalid_hash(
    password_service,
    stored_hash,
):
    assert password_service.needs_rehash(stored_hash) is False


def test_verify_and_update_current_hash(
    password_service,
    valid_password,
    password_hash,
):
    verified, replacement = password_service.verify_and_update(
        valid_password,
        password_hash,
    )

    assert verified is True
    assert replacement is None


def test_verify_and_update_rejects_wrong_password(
    password_service,
    password_hash,
):
    assert password_service.verify_and_update(
        "wrong-password",
        password_hash,
    ) == (False, None)


def test_verify_and_update_rejects_invalid_hash(
    password_service,
    valid_password,
):
    assert password_service.verify_and_update(
        valid_password,
        "invalid-hash",
    ) == (False, None)


# ---------------------------------------------------------------------------
# JWT creation and round trips
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method_name", "token_type"),
    [
        ("create_access_token", "access"),
        ("create_refresh_token", "refresh"),
        ("create_service_token", "service"),
    ],
)
def test_jwt_token_round_trip(
    jwt_service,
    method_name,
    token_type,
):
    create_token = getattr(jwt_service, method_name)

    token, jti = create_token(
        subject="user_123",
        scopes=["workflow:execute"],
    )
    claims = jwt_service.decode_token(
        token,
        expected_type=token_type,
    )

    assert claims["sub"] == "user_123"
    assert claims["token_type"] == token_type
    assert claims["scopes"] == ["workflow:execute"]
    assert claims["iss"] == TEST_ISSUER
    assert claims["aud"] == TEST_AUDIENCE
    assert claims["jti"] == jti
    assert str(UUID(jti)) == jti
    assert claims["iat"] <= time.time()
    assert claims["exp"] > time.time()
    assert claims["exp"] > claims["iat"]

    if token_type == "service":
        assert claims["roles"] == ["service"]


def test_jwt_access_token_preserves_roles(jwt_service):
    token, _ = jwt_service.create_access_token(
        subject="user_123",
        roles=["editor"],
    )

    claims = jwt_service.decode_token(
        token,
        expected_type="access",
    )

    assert claims["roles"] == ["editor"]


@pytest.mark.parametrize(
    "method_name",
    [
        "create_access_token",
        "create_refresh_token",
        "create_service_token",
    ],
)
def test_jwt_tokens_have_unique_identifiers(jwt_service, method_name):
    create_token = getattr(jwt_service, method_name)

    first_token, first_jti = create_token(subject="user_123")
    second_token, second_jti = create_token(subject="user_123")

    assert first_jti != second_jti
    assert first_token != second_token


@pytest.mark.parametrize(
    "method_name",
    [
        "create_access_token",
        "create_refresh_token",
        "create_service_token",
    ],
)
@pytest.mark.parametrize(
    "subject",
    ["", "   ", None, 123, True],
)
def test_jwt_creation_rejects_invalid_subject(
    jwt_service,
    method_name,
    subject,
):
    with pytest.raises(InvalidTokenError):
        getattr(jwt_service, method_name)(subject=subject)


@pytest.mark.parametrize(
    "method_name",
    [
        "create_access_token",
        "create_refresh_token",
        "create_service_token",
    ],
)
def test_jwt_creation_accepts_timedelta_override(
    jwt_service,
    method_name,
):
    token, _ = getattr(jwt_service, method_name)(
        subject="user_123",
        expires_in=timedelta(seconds=90),
    )

    claims = jwt_service.decode_token(token)

    assert claims["exp"] - claims["iat"] == 90


@pytest.mark.parametrize(
    ("method_name", "keyword"),
    [
        ("create_access_token", "expires_in_minutes"),
        ("create_refresh_token", "expires_in_days"),
        ("create_service_token", "expires_in_minutes"),
    ],
)
@pytest.mark.parametrize("value", [0, -1, True, "10", 1.5])
def test_jwt_creation_rejects_invalid_numeric_lifetime(
    jwt_service,
    method_name,
    keyword,
    value,
):
    with pytest.raises(InvalidTokenError):
        getattr(jwt_service, method_name)(
            subject="user_123",
            **{keyword: value},
        )


@pytest.mark.parametrize(
    "lifetime",
    [
        timedelta(0),
        timedelta(seconds=-1),
        timedelta(milliseconds=500),
        "one-minute",
        True,
    ],
)
def test_jwt_creation_rejects_invalid_timedelta(
    jwt_service,
    lifetime,
):
    with pytest.raises(InvalidTokenError):
        jwt_service.create_access_token(
            subject="user_123",
            expires_in=lifetime,
        )


def test_jwt_accepts_additional_nonreserved_claims(jwt_service):
    token, _ = jwt_service.create_access_token(
        subject="user_123",
        additional_claims={"tenant_id": "tenant_123"},
    )

    claims = jwt_service.decode_token(
        token,
        expected_type="access",
    )

    assert claims["tenant_id"] == "tenant_123"


@pytest.mark.parametrize(
    "claim_name",
    [
        "sub",
        "exp",
        "iat",
        "nbf",
        "iss",
        "aud",
        "jti",
        "token_type",
        "roles",
        "scopes",
    ],
)
def test_jwt_rejects_reserved_claim_overrides(
    jwt_service,
    claim_name,
):
    with pytest.raises(InvalidTokenError):
        jwt_service.create_access_token(
            subject="user_123",
            additional_claims={claim_name: "override"},
        )


@pytest.mark.parametrize(
    "claims",
    [[], "invalid", {123: "invalid-name"}],
)
def test_jwt_rejects_malformed_additional_claims(jwt_service, claims):
    with pytest.raises(InvalidTokenError):
        jwt_service.create_access_token(
            subject="user_123",
            additional_claims=claims,
        )


@pytest.mark.parametrize("field", ["roles", "scopes"])
@pytest.mark.parametrize(
    "value",
    ["admin", [123], [""], ["   "], ("admin",)],
)
def test_jwt_creation_rejects_invalid_roles_or_scopes(
    jwt_service,
    field,
    value,
):
    with pytest.raises(InvalidTokenError):
        jwt_service.create_access_token(
            subject="user_123",
            **{field: value},
        )


# ---------------------------------------------------------------------------
# JWT decoding failures
# ---------------------------------------------------------------------------


def test_jwt_rejects_wrong_token_type(jwt_service):
    token, _ = jwt_service.create_access_token(subject="user_123")

    with pytest.raises(InvalidTokenError):
        jwt_service.decode_token(
            token,
            expected_type="refresh",
        )


def test_jwt_rejects_tampered_token(jwt_service):
    token, _ = jwt_service.create_access_token(subject="user_123")
    header, payload, signature = token.split(".")

    padding = "=" * (-len(payload) % 4)
    decoded_payload = json.loads(
        base64.urlsafe_b64decode(payload + padding)
    )
    decoded_payload["sub"] = "attacker"

    tampered_payload = (
        base64.urlsafe_b64encode(
            json.dumps(decoded_payload).encode("utf-8")
        )
        .decode("ascii")
        .rstrip("=")
    )
    tampered_token = f"{header}.{tampered_payload}.{signature}"

    with pytest.raises(InvalidTokenError):
        jwt_service.decode_token(
            tampered_token,
            expected_type="access",
        )


def test_jwt_rejects_expired_token(jwt_service):
    now = int(time.time())
    token = sign_claims(
        make_claims(
            iat=now - 120,
            exp=now - 60,
        )
    )

    with pytest.raises(InvalidTokenError):
        jwt_service.decode_token(
            token,
            expected_type="access",
        )


@pytest.mark.parametrize(
    "token",
    ["not-a-jwt", "", "   ", None, 123, True],
)
def test_jwt_rejects_invalid_token_input(jwt_service, token):
    with pytest.raises(InvalidTokenError):
        jwt_service.decode_token(
            token,
            expected_type="access",
        )


@pytest.mark.parametrize(
    "expected_type",
    ["invalid", "", 123, True],
)
def test_jwt_rejects_invalid_expected_type(jwt_service, expected_type):
    token, _ = jwt_service.create_access_token(subject="user_123")

    with pytest.raises(InvalidTokenError):
        jwt_service.decode_token(
            token,
            expected_type=expected_type,
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"secret_key": OTHER_TEST_SECRET},
        {"issuer": "https://other.example.com"},
        {"audience": "other-service"},
    ],
)
def test_jwt_rejects_wrong_verification_configuration(
    jwt_service,
    overrides,
):
    token, _ = jwt_service.create_access_token(subject="user_123")
    other_service = make_jwt_service(**overrides)

    with pytest.raises(InvalidTokenError):
        other_service.decode_token(
            token,
            expected_type="access",
        )


def test_jwt_rejects_algorithm_mismatch(jwt_service):
    token = sign_claims(
        make_claims(),
        algorithm="HS512",
    )

    with pytest.raises(InvalidTokenError):
        jwt_service.decode_token(token)


@pytest.mark.parametrize(
    "claim_name",
    ["sub", "exp", "iat", "iss", "aud", "jti", "token_type"],
)
def test_jwt_rejects_missing_required_claim(jwt_service, claim_name):
    claims = make_claims()
    del claims[claim_name]

    with pytest.raises(InvalidTokenError):
        jwt_service.decode_token(sign_claims(claims))


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("sub", ""),
        ("sub", "   "),
        ("jti", ""),
        ("jti", "   "),
        ("token_type", "unknown"),
        ("roles", None),
        ("roles", "admin"),
        ("roles", [123]),
        ("scopes", None),
        ("scopes", "workflow:execute"),
        ("scopes", [""]),
        ("iat", True),
        ("exp", True),
        ("nbf", True),
    ],
)
def test_jwt_rejects_malformed_signed_claim(
    jwt_service,
    name,
    value,
):
    token = sign_claims(make_claims(**{name: value}))

    with pytest.raises(InvalidTokenError):
        jwt_service.decode_token(token)


def test_jwt_rejects_expiry_before_issuance(jwt_service):
    now = int(time.time())
    token = sign_claims(
        make_claims(
            iat=now - 10,
            exp=now - 20,
        )
    )

    with pytest.raises(InvalidTokenError):
        jwt_service.decode_token(token)


def test_jwt_rejects_future_issued_at(jwt_service):
    now = int(time.time())
    token = sign_claims(
        make_claims(
            iat=now + 300,
            exp=now + 600,
        )
    )

    with pytest.raises(InvalidTokenError):
        jwt_service.decode_token(token)


def test_jwt_rejects_future_not_before(jwt_service):
    now = int(time.time())
    token = sign_claims(
        make_claims(
            nbf=now + 120,
            exp=now + 300,
        )
    )

    with pytest.raises(InvalidTokenError):
        jwt_service.decode_token(token)


# ---------------------------------------------------------------------------
# JWT revocation
# ---------------------------------------------------------------------------


def test_jwt_accepts_nonrevoked_token(jwt_service):
    token, jti = jwt_service.create_access_token(subject="user_123")
    checked = []

    def checker(candidate):
        checked.append(candidate)
        return False

    claims = jwt_service.decode_token(
        token,
        expected_type="access",
        revoked_jti_checker=checker,
    )

    assert claims["jti"] == jti
    assert checked == [jti]


def test_jwt_rejects_revoked_token(jwt_service):
    token, _ = jwt_service.create_access_token(subject="user_123")

    with pytest.raises(TokenRevokedError):
        jwt_service.decode_token(
            token,
            revoked_jti_checker=lambda _: True,
        )


def test_jwt_rejects_when_revocation_checker_fails(jwt_service):
    token, _ = jwt_service.create_access_token(subject="user_123")

    def checker(_):
        raise RuntimeError("Test revocation backend failure")

    with pytest.raises(InvalidTokenError):
        jwt_service.decode_token(
            token,
            revoked_jti_checker=checker,
        )


@pytest.mark.parametrize("result", [None, 0, 1, "false"])
def test_jwt_rejects_nonboolean_revocation_result(jwt_service, result):
    token, _ = jwt_service.create_access_token(subject="user_123")

    with pytest.raises(InvalidTokenError):
        jwt_service.decode_token(
            token,
            revoked_jti_checker=lambda _: result,
        )


def test_jwt_rejects_async_revocation_checker(jwt_service):
    token, _ = jwt_service.create_access_token(subject="user_123")

    async def checker(_):
        return False

    with pytest.raises(InvalidTokenError):
        jwt_service.decode_token(
            token,
            revoked_jti_checker=checker,
        )


def test_invalid_signature_does_not_invoke_revocation_checker(
    jwt_service,
):
    token = sign_claims(
        make_claims(),
        secret=OTHER_TEST_SECRET,
    )
    checked = []

    def checker(jti):
        checked.append(jti)
        return False

    with pytest.raises(InvalidTokenError):
        jwt_service.decode_token(
            token,
            revoked_jti_checker=checker,
        )

    assert checked == []


# ---------------------------------------------------------------------------
# JWT configuration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("algorithm", ["HS256", "HS384", "HS512"])
def test_jwt_accepts_supported_hmac_algorithm(algorithm):
    service = make_jwt_service(algorithm=algorithm)
    token, _ = service.create_access_token(subject="user_123")

    assert service.decode_token(
        token,
        expected_type="access",
    )["sub"] == "user_123"


@pytest.mark.parametrize(
    "secret",
    ["", "   ", "too-short", "a" * 64, 123],
)
def test_jwt_rejects_invalid_secret(secret):
    with pytest.raises(WeakSecretError):
        make_jwt_service(secret_key=secret)


@pytest.mark.parametrize(
    ("algorithm", "minimum"),
    [("HS256", 32), ("HS384", 48), ("HS512", 64)],
)
def test_jwt_enforces_algorithm_specific_minimum_length(
    algorithm,
    minimum,
):
    with pytest.raises(WeakSecretError):
        make_jwt_service(
            algorithm=algorithm,
            secret_key=TEST_SECRET[: minimum - 1],
        )

    service = make_jwt_service(
        algorithm=algorithm,
        secret_key=TEST_SECRET[:minimum],
    )

    assert service.algorithm == algorithm


@pytest.mark.parametrize(
    "algorithm",
    ["none", "RS256", "invalid", "", 123],
)
def test_jwt_rejects_unsupported_algorithm(algorithm):
    with pytest.raises(WeakSecretError):
        make_jwt_service(algorithm=algorithm)


@pytest.mark.parametrize("field", ["issuer", "audience"])
@pytest.mark.parametrize("value", ["", "   ", 123])
def test_jwt_rejects_invalid_issuer_or_audience(field, value):
    with pytest.raises(WeakSecretError):
        make_jwt_service(**{field: value})


@pytest.mark.parametrize(
    "field",
    ["access_token_expire_minutes", "refresh_token_expire_days"],
)
@pytest.mark.parametrize("value", [0, -1, True, "30"])
def test_jwt_rejects_invalid_default_expiry(field, value):
    with pytest.raises(WeakSecretError):
        make_jwt_service(**{field: value})


@pytest.mark.parametrize("value", [-1, True, "0", 0.5])
def test_jwt_rejects_invalid_leeway(value):
    with pytest.raises(WeakSecretError):
        make_jwt_service(leeway_seconds=value)


def test_jwt_none_secret_loads_settings(monkeypatch):
    class TestSettings:
        JWT_SECRET_KEY = TEST_SECRET

    monkeypatch.setattr(
        security_module,
        "settings",
        TestSettings(),
    )

    service = make_jwt_service(secret_key=None)
    token, _ = service.create_access_token(subject="user_123")

    assert service.decode_token(token)["sub"] == "user_123"


def test_jwt_none_secret_rejects_missing_configured_secret(monkeypatch):
    class TestSettings:
        JWT_SECRET_KEY = None

    monkeypatch.setattr(
        security_module,
        "settings",
        TestSettings(),
    )

    with pytest.raises(WeakSecretError):
        make_jwt_service(secret_key=None)


def test_jwt_none_secret_falls_back_to_secret_key(monkeypatch):
    class TestSettings:
        JWT_SECRET_KEY = ""
        SECRET_KEY = TEST_SECRET

    monkeypatch.setattr(
        security_module,
        "settings",
        TestSettings(),
    )

    service = make_jwt_service(secret_key=None)

    assert service.secret_key == TEST_SECRET


def test_jwt_none_secret_prefers_jwt_secret_key(monkeypatch):
    class TestSettings:
        JWT_SECRET_KEY = TEST_SECRET
        SECRET_KEY = OTHER_TEST_SECRET

    monkeypatch.setattr(
        security_module,
        "settings",
        TestSettings(),
    )

    service = make_jwt_service(secret_key=None)

    assert service.secret_key == TEST_SECRET


def test_jwt_none_secret_unwraps_secret_str(monkeypatch):
    class TestSettings:
        JWT_SECRET_KEY = SecretStr(TEST_SECRET)

    monkeypatch.setattr(
        security_module,
        "settings",
        TestSettings(),
    )

    service = make_jwt_service(secret_key=None)

    assert service.secret_key == TEST_SECRET


# ---------------------------------------------------------------------------
# API keys
# ---------------------------------------------------------------------------


def test_api_key_round_trip(api_key_service):
    plaintext, key_id, key_hash = api_key_service.generate_api_key()

    assert plaintext.startswith("abmcp_")
    assert str(UUID(key_id)) == key_id
    assert len(key_hash) == 64
    assert api_key_service.verify_api_key(plaintext, key_hash) is True
    assert api_key_service.verify_api_key(
        "invalid-key",
        key_hash,
    ) is False


def test_api_key_hash_does_not_contain_plaintext(api_key_service):
    plaintext, _, key_hash = api_key_service.generate_api_key()

    assert plaintext not in key_hash


def test_api_key_generation_is_unique(api_key_service):
    first_key, first_id, first_hash = api_key_service.generate_api_key()
    second_key, second_id, second_hash = api_key_service.generate_api_key()

    assert first_key != second_key
    assert first_id != second_id
    assert first_hash != second_hash


@pytest.mark.parametrize("provided", ["", "   ", None, 123, True])
def test_api_key_verification_returns_false_for_invalid_plaintext(
    api_key_service,
    provided,
):
    _, _, key_hash = api_key_service.generate_api_key()

    assert api_key_service.verify_api_key(provided, key_hash) is False


@pytest.mark.parametrize(
    "stored_hash",
    [
        "",
        None,
        123,
        "not-a-key-hash",
        "g" * 64,
        "é" * 64,
        "0" * 63,
        "0" * 65,
    ],
)
def test_api_key_verification_returns_false_for_invalid_hash(
    api_key_service,
    stored_hash,
):
    plaintext, _, _ = api_key_service.generate_api_key()

    assert api_key_service.verify_api_key(
        plaintext,
        stored_hash,
    ) is False


@pytest.mark.parametrize("plaintext", ["", "   ", None, 123, True])
def test_api_key_hashing_rejects_invalid_plaintext(
    api_key_service,
    plaintext,
):
    with pytest.raises(InvalidCredentialsError):
        api_key_service.hash_api_key(plaintext)


def test_api_key_hashing_is_deterministic(api_key_service):
    plaintext, _, expected_hash = api_key_service.generate_api_key()

    assert api_key_service.hash_api_key(plaintext) == expected_hash


def test_api_key_verification_accepts_uppercase_hex(api_key_service):
    plaintext, _, key_hash = api_key_service.generate_api_key()

    assert api_key_service.verify_api_key(
        plaintext,
        key_hash.upper(),
    ) is True


# ---------------------------------------------------------------------------
# Secure token generation
# ---------------------------------------------------------------------------


def test_secure_token_is_url_safe():
    token = generate_secure_token(32)

    allowed = (
        "abcdefghijklmnopqrstuvwxyz"
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "0123456789-_"
    )

    assert token
    assert all(character in allowed for character in token)


def test_secure_token_is_unique():
    assert generate_secure_token(32) != generate_secure_token(32)


@pytest.mark.parametrize("byte_length", [16, 32, 64])
def test_secure_token_contains_requested_random_byte_count(byte_length):
    token = generate_secure_token(byte_length)
    padding = "=" * (-len(token) % 4)

    assert len(
        base64.urlsafe_b64decode(token + padding)
    ) == byte_length


@pytest.mark.parametrize(
    "byte_length",
    [0, -1, 15, None, True, False, "32", 32.5],
)
def test_secure_token_rejects_invalid_length(byte_length):
    with pytest.raises(ValueError):
        generate_secure_token(byte_length)


# ---------------------------------------------------------------------------
# Numeric confirmation codes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("length", [4, 6, 10])
def test_numeric_confirmation_code_format(length):
    code = generate_numeric_confirmation_code(length)

    assert len(code) == length
    assert all(character in "0123456789" for character in code)


@pytest.mark.parametrize(
    "length",
    [0, 3, 11, None, True, False, "6", 6.5],
)
def test_numeric_confirmation_code_rejects_invalid_length(length):
    with pytest.raises(ValueError):
        generate_numeric_confirmation_code(length)


# ---------------------------------------------------------------------------
# Constant-time comparison helper: functional behavior only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("same-value", "same-value", True),
        ("café", "café", True),
        ("value-one", "value-two", False),
        ("short", "a-much-longer-value", False),
        ("", "", False),
        ("", "value", False),
        (None, None, False),
        (None, "value", False),
        (123, 123, False),
        (b"value", b"value", False),
    ],
)
def test_constant_time_equals(left, right, expected):
    assert constant_time_equals(left, right) is expected


# ---------------------------------------------------------------------------
# Exception integration
# ---------------------------------------------------------------------------


def test_invalid_token_error_is_authentication_error():
    assert issubclass(InvalidTokenError, AuthenticationError)


def test_invalid_token_error_is_security_error():
    assert issubclass(InvalidTokenError, SecurityError)


def test_token_revoked_error_is_invalid_token_error():
    assert issubclass(TokenRevokedError, InvalidTokenError)


def test_weak_secret_error_is_not_authentication_error():
    assert not issubclass(WeakSecretError, AuthenticationError)


# ---------------------------------------------------------------------------
# Convenience runner
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    raise SystemExit(
        pytest.main([__file__, "-v"])
    )