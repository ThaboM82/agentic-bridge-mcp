import asyncio
import json

import pytest
from google.auth.exceptions import RefreshError, TransportError

from app.integrations.google_workspace.auth import (
    DEFAULT_SCOPES,
    AuthMode,
    GoogleAuthConfig,
    GoogleCredentialProvider,
    GoogleScopes,
    GoogleWorkspaceConfigError,
    GoogleWorkspaceDelegationError,
    GoogleWorkspaceScopeError,
    GoogleWorkspaceTokenError,
    validate_scopes,
)

SA_INFO = {
    "type": "service_account",
    "client_email": "svc@proj.iam.gserviceaccount.com",
    "private_key": "-----BEGIN PRIVATE KEY-----\nx\n-----END PRIVATE KEY-----\n",
    "token_uri": "https://oauth2.googleapis.com/token",
}

USER_INFO = {
    "client_id": "client-id",
    "client_secret": "client-secret",
    "refresh_token": "refresh-token",
}


class FakeCredentials:
    """Stands in for google-auth credentials; no network, no real key."""

    def __init__(self, failures=None):
        self.failures = list(failures or [])
        self.calls = 0
        self.valid = False
        self.token = None
        self.subject = None

    def refresh(self, request):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        self.valid = True
        self.token = "fake-token"

    def with_subject(self, subject):
        clone = FakeCredentials()
        clone.subject = subject
        return clone


def make_config(**overrides):
    base = {"mode": AuthMode.SERVICE_ACCOUNT, "service_account_info": SA_INFO}
    base.update(overrides)
    return GoogleAuthConfig(**base)


def make_provider(config=None, creds=None):
    return GoogleCredentialProvider(
        config or make_config(),
        base_credentials=creds or FakeCredentials(),
        sleeper=lambda seconds: None,
    )


class TestScopes:
    def test_defaults_are_read_only(self):
        assert validate_scopes(DEFAULT_SCOPES) == DEFAULT_SCOPES

    def test_write_scope_requires_opt_in(self):
        with pytest.raises(GoogleWorkspaceScopeError):
            validate_scopes([GoogleScopes.DRIVE])

        assert validate_scopes([GoogleScopes.DRIVE], allow_write_scopes=True)

    def test_unknown_scope_rejected(self):
        with pytest.raises(GoogleWorkspaceScopeError):
            validate_scopes(["https://example.com/evil"])

    def test_empty_scopes_rejected(self):
        with pytest.raises(GoogleWorkspaceScopeError):
            validate_scopes([" "])

    def test_non_string_scope_rejected(self):
        with pytest.raises(GoogleWorkspaceScopeError):
            validate_scopes([123])

    def test_too_many_scopes_rejected(self):
        scopes = [f"https://example.com/{index}" for index in range(21)]

        with pytest.raises(GoogleWorkspaceScopeError):
            validate_scopes(scopes, extra_allowed_scopes=frozenset(scopes))

    def test_scopes_are_deduplicated(self):
        scope = GoogleScopes.DRIVE_READONLY

        assert validate_scopes(f"{scope}, {scope}") == (scope,)

    def test_extra_allowed_scope_is_accepted(self):
        extra = "https://www.googleapis.com/auth/custom.readonly"

        assert validate_scopes([extra], extra_allowed_scopes=frozenset({extra})) == (extra,)


class TestConfig:
    def test_secrets_are_not_in_repr(self):
        assert "PRIVATE KEY" not in repr(make_config())

    def test_missing_fields_are_named_not_echoed(self):
        with pytest.raises(GoogleWorkspaceConfigError, match="private_key"):
            make_config(service_account_info={"type": "service_account"})

    def test_wrong_service_account_type_rejected(self):
        with pytest.raises(GoogleWorkspaceConfigError):
            make_config(service_account_info={**SA_INFO, "type": "authorized_user"})

    def test_token_uri_must_be_google_https(self):
        bad = {**SA_INFO, "token_uri": "https://evil.example.com/token"}

        with pytest.raises(GoogleWorkspaceConfigError):
            make_config(service_account_info=bad)

    def test_token_uri_must_not_be_plain_http(self):
        bad = {**SA_INFO, "token_uri": "http://oauth2.googleapis.com/token"}

        with pytest.raises(GoogleWorkspaceConfigError):
            make_config(service_account_info=bad)

    def test_write_scope_needs_opt_in_in_config(self):
        with pytest.raises(GoogleWorkspaceScopeError):
            make_config(scopes=(GoogleScopes.DRIVE,))

        assert make_config(scopes=(GoogleScopes.DRIVE,), allow_write_scopes=True)

    def test_invalid_retry_settings_rejected(self):
        with pytest.raises(GoogleWorkspaceConfigError):
            make_config(max_refresh_attempts=0)

        with pytest.raises(GoogleWorkspaceConfigError):
            make_config(max_cached_subjects=0)

    def test_delegation_requires_allowed_domains(self):
        with pytest.raises(GoogleWorkspaceDelegationError):
            make_config(delegated_subject="a@corp.com")

    def test_delegation_domain_is_enforced(self):
        with pytest.raises(GoogleWorkspaceDelegationError):
            make_config(
                delegated_subject="a@other.com",
                allowed_subject_domains=frozenset({"corp.com"}),
            )

    def test_delegated_subject_is_normalized(self):
        config = make_config(
            delegated_subject=" Admin@Corp.com ",
            allowed_subject_domains=frozenset({"@Corp.com"}),
        )

        assert config.delegated_subject == "admin@corp.com"

    def test_malformed_subject_rejected(self):
        with pytest.raises(GoogleWorkspaceDelegationError):
            make_config(
                delegated_subject="not-an-email",
                allowed_subject_domains=frozenset({"corp.com"}),
            )

    def test_user_oauth_cannot_delegate(self):
        with pytest.raises(GoogleWorkspaceDelegationError):
            GoogleAuthConfig(
                mode=AuthMode.USER_OAUTH,
                authorized_user_info=USER_INFO,
                delegated_subject="a@corp.com",
                allowed_subject_domains=frozenset({"corp.com"}),
            )

    def test_user_oauth_requires_refresh_token(self):
        info = {key: value for key, value in USER_INFO.items() if key != "refresh_token"}

        with pytest.raises(GoogleWorkspaceConfigError, match="refresh_token"):
            GoogleAuthConfig(mode=AuthMode.USER_OAUTH, authorized_user_info=info)


class TestFromEnv:
    def test_infers_service_account(self):
        config = GoogleAuthConfig.from_env(
            {"GOOGLE_SERVICE_ACCOUNT_JSON": json.dumps(SA_INFO)}
        )

        assert config.mode is AuthMode.SERVICE_ACCOUNT
        assert config.scopes == DEFAULT_SCOPES

    def test_infers_user_oauth(self):
        config = GoogleAuthConfig.from_env(
            {"GOOGLE_AUTHORIZED_USER_JSON": json.dumps(USER_INFO)}
        )

        assert config.mode is AuthMode.USER_OAUTH

    def test_both_sources_without_mode_is_ambiguous(self):
        with pytest.raises(GoogleWorkspaceConfigError):
            GoogleAuthConfig.from_env(
                {
                    "GOOGLE_SERVICE_ACCOUNT_JSON": json.dumps(SA_INFO),
                    "GOOGLE_AUTHORIZED_USER_JSON": json.dumps(USER_INFO),
                }
            )

    def test_explicit_mode_resolves_ambiguity(self):
        config = GoogleAuthConfig.from_env(
            {
                "GOOGLE_WORKSPACE_AUTH_MODE": "user_oauth",
                "GOOGLE_SERVICE_ACCOUNT_JSON": json.dumps(SA_INFO),
                "GOOGLE_AUTHORIZED_USER_JSON": json.dumps(USER_INFO),
            }
        )

        assert config.mode is AuthMode.USER_OAUTH

    def test_invalid_mode_rejected(self):
        with pytest.raises(GoogleWorkspaceConfigError):
            GoogleAuthConfig.from_env(
                {
                    "GOOGLE_WORKSPACE_AUTH_MODE": "banana",
                    "GOOGLE_SERVICE_ACCOUNT_JSON": json.dumps(SA_INFO),
                }
            )

    def test_rejects_both_file_and_json(self):
        with pytest.raises(GoogleWorkspaceConfigError):
            GoogleAuthConfig.from_env(
                {
                    "GOOGLE_SERVICE_ACCOUNT_JSON": json.dumps(SA_INFO),
                    "GOOGLE_SERVICE_ACCOUNT_FILE": "key.json",
                }
            )

    def test_requires_credentials(self):
        with pytest.raises(GoogleWorkspaceConfigError):
            GoogleAuthConfig.from_env({})

    def test_missing_file_rejected(self, tmp_path):
        with pytest.raises(GoogleWorkspaceConfigError):
            GoogleAuthConfig.from_env(
                {"GOOGLE_SERVICE_ACCOUNT_FILE": str(tmp_path / "missing.json")}
            )

    def test_reads_credentials_from_file(self, tmp_path):
        key_file = tmp_path / "key.json"
        key_file.write_text(json.dumps(SA_INFO), encoding="utf-8")

        config = GoogleAuthConfig.from_env(
            {"GOOGLE_SERVICE_ACCOUNT_FILE": str(key_file)}
        )

        assert config.mode is AuthMode.SERVICE_ACCOUNT

    def test_invalid_json_does_not_echo_content(self):
        with pytest.raises(GoogleWorkspaceConfigError) as error:
            GoogleAuthConfig.from_env({"GOOGLE_SERVICE_ACCOUNT_JSON": "{topsecret"})

        assert "topsecret" not in str(error.value)

    def test_non_object_json_rejected(self):
        with pytest.raises(GoogleWorkspaceConfigError):
            GoogleAuthConfig.from_env({"GOOGLE_SERVICE_ACCOUNT_JSON": "[1, 2]"})

    def test_oversized_json_rejected(self):
        with pytest.raises(GoogleWorkspaceConfigError):
            GoogleAuthConfig.from_env(
                {"GOOGLE_SERVICE_ACCOUNT_JSON": "{" + " " * 70_000 + "}"}
            )

    def test_reads_scopes_domains_and_write_opt_in(self):
        config = GoogleAuthConfig.from_env(
            {
                "GOOGLE_SERVICE_ACCOUNT_JSON": json.dumps(SA_INFO),
                "GOOGLE_WORKSPACE_SCOPES": f"{GoogleScopes.DRIVE}, {GoogleScopes.DOCS_READONLY}",
                "GOOGLE_WORKSPACE_ALLOW_WRITE_SCOPES": "true",
                "GOOGLE_WORKSPACE_ALLOWED_SUBJECT_DOMAINS": "corp.com, example.org",
                "GOOGLE_WORKSPACE_DELEGATED_SUBJECT": "bot@corp.com",
            }
        )

        assert config.scopes == (GoogleScopes.DRIVE, GoogleScopes.DOCS_READONLY)
        assert config.allowed_subject_domains == frozenset({"corp.com", "example.org"})
        assert config.delegated_subject == "bot@corp.com"


class TestProvider:
    def test_refreshes_when_invalid_and_reuses_when_valid(self):
        creds = FakeCredentials()
        provider = make_provider(creds=creds)

        assert provider.get_access_token() == "fake-token"
        provider.get_credentials()

        assert creds.calls == 1

    def test_transient_failures_are_retried(self):
        creds = FakeCredentials([TransportError("x"), TransportError("x")])
        provider = make_provider(creds=creds)

        provider.get_credentials()

        assert creds.calls == 3

    def test_transient_failures_exhaust_budget(self):
        creds = FakeCredentials([TransportError("x")] * 3)
        provider = make_provider(creds=creds)

        with pytest.raises(GoogleWorkspaceTokenError) as error:
            provider.get_credentials()

        assert creds.calls == 3
        assert error.value.retryable is True

    def test_rejected_credentials_are_not_retried(self):
        creds = FakeCredentials([RefreshError("invalid_grant")])
        provider = make_provider(creds=creds)

        with pytest.raises(GoogleWorkspaceTokenError) as error:
            provider.get_credentials()

        assert creds.calls == 1
        assert error.value.retryable is False
        assert "invalid_grant" not in str(error.value)

    def test_retryable_refresh_error_is_retried(self):
        creds = FakeCredentials([RefreshError("temporary", retryable=True)])
        provider = make_provider(creds=creds)

        provider.get_credentials()

        assert creds.calls == 2

    def test_invalidate_forces_a_new_entry(self):
        provider = make_provider()
        provider.get_credentials()

        provider.invalidate()

        assert provider.describe()["cached_credentials"] == 0

    def test_clear_drops_all_entries(self):
        config = make_config(allowed_subject_domains=frozenset({"corp.com"}))
        provider = make_provider(config)
        provider.get_credentials("a@corp.com")
        provider.get_credentials("b@corp.com")

        provider.clear()

        assert provider.describe()["cached_credentials"] == 0

    def test_impersonation_uses_with_subject(self):
        config = make_config(allowed_subject_domains=frozenset({"corp.com"}))
        provider = make_provider(config)

        credentials = provider.get_credentials("User@Corp.com")

        assert credentials.subject == "user@corp.com"

    def test_default_delegated_subject_is_used(self):
        config = make_config(
            delegated_subject="bot@corp.com",
            allowed_subject_domains=frozenset({"corp.com"}),
        )
        provider = make_provider(config)

        assert provider.get_credentials().subject == "bot@corp.com"

    def test_impersonation_outside_allowed_domain_is_rejected(self):
        config = make_config(allowed_subject_domains=frozenset({"corp.com"}))
        provider = make_provider(config)

        with pytest.raises(GoogleWorkspaceDelegationError):
            provider.get_credentials("user@other.com")

    def test_impersonation_without_allowed_domains_is_rejected(self):
        provider = make_provider()

        with pytest.raises(GoogleWorkspaceDelegationError):
            provider.get_credentials("user@corp.com")

    def test_user_oauth_rejects_impersonation(self):
        config = GoogleAuthConfig(
            mode=AuthMode.USER_OAUTH,
            authorized_user_info=USER_INFO,
        )
        provider = make_provider(config)

        with pytest.raises(GoogleWorkspaceDelegationError):
            provider.get_credentials("user@corp.com")

    def test_subject_cache_is_bounded(self):
        config = make_config(
            allowed_subject_domains=frozenset({"corp.com"}),
            max_cached_subjects=2,
        )
        provider = make_provider(config)

        for name in ("a", "b", "c"):
            provider.get_credentials(f"{name}@corp.com")

        assert provider.describe()["cached_credentials"] == 2

    def test_describe_has_no_secrets(self):
        description = json.dumps(make_provider().describe())

        assert "PRIVATE KEY" not in description
        assert "fake-token" not in description

    def test_describe_reports_only_the_subject_domain(self):
        config = make_config(
            delegated_subject="bot@corp.com",
            allowed_subject_domains=frozenset({"corp.com"}),
        )

        description = make_provider(config).describe()

        assert description["delegated_subject_domain"] == "corp.com"
        assert "bot@corp.com" not in json.dumps(description)

    def test_repr_has_no_secrets(self):
        assert "PRIVATE KEY" not in repr(make_provider())

    def test_async_wrapper_returns_credentials(self):
        provider = make_provider()

        credentials = asyncio.run(provider.aget_credentials())

        assert credentials.token == "fake-token"
