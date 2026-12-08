import json
import re
import unicodedata
from typing import Any
from uuid import UUID

from app.core.enums import UserRole
from app.core.exceptions import ValidationError


# ---------------------------------------------------------------------------
# Validation limits
# ---------------------------------------------------------------------------

MAX_EMAIL_LENGTH = 254
MAX_USERNAME_LENGTH = 64
MIN_USERNAME_LENGTH = 3
MAX_FULL_NAME_LENGTH = 100
MAX_METADATA_JSON_CHARS = 1_024


# ---------------------------------------------------------------------------
# Validation patterns
# ---------------------------------------------------------------------------

EMAIL_PATTERN = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+"
    r"@(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+"
    r"[A-Za-z]{2,}$"
)

MARKDOWN_MAILTO_PATTERN = re.compile(
    r"^\s*\[[^\]]+\]\(mailto:([^)\s]+)\)\s*$"
)

USERNAME_PATTERN = re.compile(
    r"^[a-z0-9._-]+$"
)

ARGON2_HASH_PATTERN = re.compile(
    r"^\$argon2(?:id|i|d)\$v=\d+"
    r"\$m=\d+,t=\d+,p=\d+\$[A-Za-z0-9+/=_-]+$"
)

BCRYPT_HASH_PATTERN = re.compile(
    r"^\$2[aby]\$\d{2}\$[A-Za-z0-9./]+$"
)


# ---------------------------------------------------------------------------
# Security rules
# ---------------------------------------------------------------------------

SENSITIVE_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "password",
        "secret",
        "secret_key",
        "api_key",
        "apikey",
        "token",
        "access_token",
        "refresh_token",
        "authorization",
        "credential",
        "cookie",
        "private_key",
        "database_url",
        "connection_string",
        "prompt",
        "completion",
        "messages",
        "embedding",
        "vector",
        "generated_code",
        "signed_url",
        "storage_url",
        "file_url",
        "download_url",
    }
)

SUPPORTED_USER_ROLES = {
    UserRole.ADMIN.value,
    UserRole.EDITOR.value,
    UserRole.VIEWER.value,
}


# ---------------------------------------------------------------------------
# Email normalization
# ---------------------------------------------------------------------------


def _normalize_email(email: Any) -> str:
    """
    Normalize and validate an email address.

    A Markdown mailto link such as `[User](mailto:User@Example.COM)` is
    accepted by extracting the address from the link. Plain email addresses
    are trimmed and lowercased, but trailing whitespace is rejected.
    """
    if not isinstance(email, str):
        raise ValidationError(
            "Email address must be a string."
        )

    markdown_match = MARKDOWN_MAILTO_PATTERN.fullmatch(email)

    if markdown_match:
        candidate_email = markdown_match.group(1)
    else:
        if email != email.rstrip():
            raise ValidationError(
                "Email address may not contain trailing whitespace."
            )

        candidate_email = email.lstrip()

    normalized_email = candidate_email.strip().lower()

    if not normalized_email:
        raise ValidationError(
            "Email address is required."
        )

    if len(normalized_email) > MAX_EMAIL_LENGTH:
        raise ValidationError(
            f"Email address may not exceed {MAX_EMAIL_LENGTH} characters."
        )

    if not EMAIL_PATTERN.fullmatch(normalized_email):
        raise ValidationError(
            "Email address is invalid."
        )

    return normalized_email


# ---------------------------------------------------------------------------
# Username normalization
# ---------------------------------------------------------------------------


def _normalize_username(username: Any) -> str:
    """
    Normalize and validate a username.

    Usernames are trimmed and lowercased. They may contain lowercase letters,
    numbers, periods, hyphens, and underscores. The minimum length is three
    characters and the maximum length is 64 characters.
    """
    if not isinstance(username, str):
        raise ValidationError(
            "Username must be a string."
        )

    normalized_username = username.strip().lower()

    if not normalized_username:
        raise ValidationError(
            "Username is required."
        )

    if len(normalized_username) < MIN_USERNAME_LENGTH:
        raise ValidationError(
            f"Username must be at least {MIN_USERNAME_LENGTH} characters."
        )

    if len(normalized_username) > MAX_USERNAME_LENGTH:
        raise ValidationError(
            f"Username may not exceed {MAX_USERNAME_LENGTH} characters."
        )

    if not USERNAME_PATTERN.fullmatch(normalized_username):
        raise ValidationError(
            "Username may contain only letters, numbers, hyphens, "
            "underscores, and periods."
        )

    return normalized_username


# ---------------------------------------------------------------------------
# Full-name normalization
# ---------------------------------------------------------------------------


def _normalize_full_name(full_name: Any) -> str | None:
    """
    Normalize and validate an optional full name.

    Whitespace is collapsed to single spaces. Names may contain Unicode
    letters, combining marks, spaces, hyphens, apostrophes, copyright
    symbols, and soft hyphens. Digits, symbols, underscores, and empty values
    are rejected.
    """
    if full_name is None:
        return None

    if not isinstance(full_name, str):
        raise ValidationError(
            "Full name must be a string."
        )

    normalized_name = " ".join(full_name.split()).strip()

    if not normalized_name:
        raise ValidationError(
            "Full name cannot be empty."
        )

    if len(normalized_name) > MAX_FULL_NAME_LENGTH:
        raise ValidationError(
            f"Full name may not exceed {MAX_FULL_NAME_LENGTH} characters."
        )

    allowed_symbols = {"-", "'", "©", "\xad"}

    def is_allowed_character(character: str) -> bool:
        if character.isspace() or character in allowed_symbols:
            return True

        category = unicodedata.category(character)
        return category.startswith("L") or category.startswith("M")

    if not all(
        is_allowed_character(character)
        for character in normalized_name
    ):
        raise ValidationError(
            "Full name may contain only letters, spaces, hyphens, "
            "and apostrophes."
        )

    return normalized_name


# ---------------------------------------------------------------------------
# Role normalization
# ---------------------------------------------------------------------------


def _normalize_role(role: Any) -> UserRole:
    """
    Normalize an optional user role.

    Missing roles default to viewer. Supported roles are admin, editor, and
    viewer. Input is trimmed and lowercased before validation.
    """
    if role is None:
        return UserRole.VIEWER

    if not isinstance(role, str):
        raise ValidationError(
            "User role must be a string."
        )

    normalized_role = role.strip().lower()

    if normalized_role not in SUPPORTED_USER_ROLES:
        raise ValidationError(
            f"Unsupported user role: {role}."
        )

    return UserRole(normalized_role)


# ---------------------------------------------------------------------------
# User-ID normalization
# ---------------------------------------------------------------------------


def _normalize_user_id(user_id: Any) -> str:
    """
    Validate a user ID and return its canonical UUID string.

    UUID objects are converted directly to their canonical string form.
    String UUIDs are trimmed and parsed before being returned as lowercase,
    hyphenated UUID strings.
    """
    if isinstance(user_id, UUID):
        return str(user_id)

    if not isinstance(user_id, str) or not user_id.strip():
        raise ValidationError(
            "user_id must be a non-empty string."
        )

    try:
        return str(UUID(user_id.strip()))
    except ValueError as exc:
        raise ValidationError(
            "user_id must be a valid UUID."
        ) from exc


# ---------------------------------------------------------------------------
# Password-hash validation
# ---------------------------------------------------------------------------


def _validate_password_hash(password_hash: Any) -> bool:
    """
    Validate that a value is a supported password-hash format.

    Supported formats are Argon2id, Argon2i, Argon2d, and bcrypt hashes using
    the `$2a$`, `$2b$`, or `$2y$` prefix. Plaintext passwords and unsupported
    hash formats are rejected.
    """
    if not isinstance(password_hash, str):
        raise ValidationError(
            "Password hash must be a string."
        )

    normalized_hash = password_hash.strip()

    if not normalized_hash:
        raise ValidationError(
            "Password hash is required."
        )

    is_argon2 = bool(
        ARGON2_HASH_PATTERN.fullmatch(normalized_hash)
    )

    is_bcrypt = bool(
        BCRYPT_HASH_PATTERN.fullmatch(normalized_hash)
    )

    if not (is_argon2 or is_bcrypt):
        raise ValidationError(
            "Password hash must use a supported Argon2 or bcrypt format."
        )

    return True


# ---------------------------------------------------------------------------
# Metadata validation
# ---------------------------------------------------------------------------


def _contains_sensitive_key(value: Any) -> bool:
    """
    Recursively detect sensitive metadata keys.

    This checks dictionaries and iterable values so that sensitive fields
    cannot be hidden inside nested objects or arrays.
    """
    if isinstance(value, dict):
        for key, nested_value in value.items():
            normalized_key = str(key).casefold().strip()

            if normalized_key in SENSITIVE_METADATA_KEYS:
                return True

            if _contains_sensitive_key(nested_value):
                return True

        return False

    if isinstance(value, (list, tuple, set, frozenset)):
        return any(
            _contains_sensitive_key(item)
            for item in value
        )

    return False


def _validate_metadata(metadata: Any) -> dict[str, str]:
    """
    Validate user metadata and reject unsafe or oversized values.

    Metadata must be a dictionary. Top-level and nested values may be strings
    or dictionaries, but every leaf value must be a string. Sensitive keys
    are rejected at every nesting level. Serialized metadata is limited to
    1,024 characters.
    """
    if not isinstance(metadata, dict):
        raise ValidationError(
            "User metadata must be an object."
        )

    def validate_value(value: Any, key_path: str) -> None:
        if isinstance(value, dict):
            for nested_key, nested_value in value.items():
                if not isinstance(nested_key, str) or not nested_key.strip():
                    raise ValidationError(
                        "User metadata keys must be non-empty strings."
                    )

                if nested_key.casefold().strip() in SENSITIVE_METADATA_KEYS:
                    raise ValidationError(
                        "Sensitive field "
                        f"'{nested_key}' cannot be stored in user metadata."
                    )

                validate_value(
                    nested_value,
                    f"{key_path}.{nested_key}",
                )

            return

        if not isinstance(value, str):
            raise ValidationError(
                f"User metadata value for '{key_path}' must be a string."
            )

    for key, value in metadata.items():
        if not isinstance(key, str) or not key.strip():
            raise ValidationError(
                "User metadata keys must be non-empty strings."
            )

        if key.casefold().strip() in SENSITIVE_METADATA_KEYS:
            raise ValidationError(
                f"Sensitive field '{key}' cannot be stored in user metadata."
            )

        validate_value(value, key)

    if _contains_sensitive_key(metadata):
        raise ValidationError(
            "User metadata contains a sensitive nested field."
        )

    try:
        serialized_metadata = json.dumps(
            metadata,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            "User metadata must be JSON-serializable."
        ) from exc

    if len(serialized_metadata) > MAX_METADATA_JSON_CHARS:
        raise ValidationError(
            "User metadata exceeds the maximum allowed size."
        )

    return dict(metadata)