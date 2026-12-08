"""
Validation helpers for MCP tool arguments.


These helpers provide consistent, bounded validation for values supplied by
MCP clients. They never log argument values because tool arguments may contain
sensitive customer or business information.


Security rules:
- Treat every MCP argument as untrusted input.
- Validate type, presence, length, and range before use.
- Normalize identifiers and text values conservatively.
- Never log raw argument values, customer content, credentials, tokens, or
  provider payloads.
- Keep validation deterministic and independent of provider-specific behavior.
"""


from __future__ import annotations


import re
import uuid
from typing import Any


from app.core.exceptions import ValidationError



MAX_SAFE_STRING_CHARS = 10_000
MAX_SAFE_LIST_ITEMS = 100
MAX_SAFE_METADATA_KEYS = 100
MAX_SAFE_METADATA_VALUE_CHARS = 1_000

_UUID_PATTERN = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$",
)



def validate_required_string(
    value: str,
    *,
    field_name: str,
    max_length: int,
) -> str:
    """
    Validate a required, bounded string.


    Args:
        value: Caller-supplied string value.
        field_name: Name of the field being validated.
        max_length: Maximum permitted character count.


    Returns:
        A trimmed, non-empty string.


    Raises:
        ValidationError: If the value is missing, invalid, or too long.
    """
    if not isinstance(value, str):
        raise ValidationError(
            f"{field_name} must be a string."
        )


    normalized_value = value.strip()


    if not normalized_value:
        raise ValidationError(
            f"{field_name} is required."
        )


    if len(normalized_value) > max_length:
        raise ValidationError(
            f"{field_name} must be at most {max_length} characters."
        )


    return normalized_value



def validate_optional_string(
    value: str | None,
    *,
    field_name: str,
    max_length: int,
) -> str | None:
    """
    Validate an optional, bounded string.


    Args:
        value: Caller-supplied string value.
        field_name: Name of the field being validated.
        max_length: Maximum permitted character count.


    Returns:
        A trimmed string, or `None` when no value is supplied.


    Raises:
        ValidationError: If the value is invalid or too long.
    """
    if value is None:
        return None


    if not isinstance(value, str):
        raise ValidationError(
            f"{field_name} must be a string."
        )


    normalized_value = value.strip()


    if not normalized_value:
        return None


    if len(normalized_value) > max_length:
        raise ValidationError(
            f"{field_name} must be at most {max_length} characters."
        )


    return normalized_value



def validate_required_enum(
    value: str,
    *,
    field_name: str,
    allowed_values: tuple[str, ...],
) -> str:
    """
    Validate a required value against an allowed set.


    Args:
        value: Caller-supplied value.
        field_name: Name of the field being validated.
        allowed_values: Allowed lowercase values.


    Returns:
        A normalized, allowed value.


    Raises:
        ValidationError: If the value is missing or not allowed.
    """
    normalized_value = validate_required_string(
        value,
        field_name=field_name,
        max_length=100,
    ).lower()


    if normalized_value not in allowed_values:
        raise ValidationError(
            f"{field_name} must be one of: "
            f"{', '.join(allowed_values)}."
        )


    return normalized_value



def validate_optional_enum(
    value: str | None,
    *,
    field_name: str,
    allowed_values: tuple[str, ...],
) -> str | None:
    """
    Validate an optional value against an allowed set.


    Args:
        value: Caller-supplied value.
        field_name: Name of the field being validated.
        allowed_values: Allowed lowercase values.


    Returns:
        A normalized, allowed value, or `None` when no value is supplied.


    Raises:
        ValidationError: If the value is invalid or not allowed.
    """
    if value is None:
        return None


    normalized_value = validate_required_string(
        value,
        field_name=field_name,
        max_length=100,
    ).lower()


    if normalized_value not in allowed_values:
        raise ValidationError(
            f"{field_name} must be one of: "
            f"{', '.join(allowed_values)}."
        )


    return normalized_value



def validate_positive_int(
    value: int,
    *,
    field_name: str,
    max_value: int,
) -> int:
    """
    Validate a required positive integer.


    Args:
        value: Caller-supplied integer value.
        field_name: Name of the field being validated.
        max_value: Maximum permitted value.


    Returns:
        A validated integer.


    Raises:
        ValidationError: If the value is invalid or out of range.
    """
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValidationError(
            f"{field_name} must be an integer."
        )


    if value < 1:
        raise ValidationError(
            f"{field_name} must be at least 1."
        )


    if value > max_value:
        raise ValidationError(
            f"{field_name} must be at most {max_value}."
        )


    return value



def validate_optional_positive_int(
    value: int | None,
    *,
    field_name: str,
    default_value: int,
    max_value: int,
) -> int:
    """
    Validate an optional positive integer with a default value.


    Args:
        value: Caller-supplied integer value.
        field_name: Name of the field being validated.
        default_value: Value used when the caller supplies none.
        max_value: Maximum permitted value.


    Returns:
        A validated integer.


    Raises:
        ValidationError: If the value is invalid or out of range.
    """
    if value is None:
        return default_value


    return validate_positive_int(
        value,
        field_name=field_name,
        max_value=max_value,
    )



def validate_uuid(
    value: str | None,
    *,
    field_name: str,
) -> str:
    """
    Validate a required UUID-formatted identifier.


    Args:
        value: Caller-supplied UUID value.
        field_name: Name of the field being validated.


    Returns:
        A normalized UUID string.


    Raises:
        ValidationError: If the value is missing or invalid.
    """
    normalized_value = validate_required_string(
        value,
        field_name=field_name,
        max_length=64,
    )


    try:
        return str(uuid.UUID(normalized_value))
    except ValueError as exc:
        raise ValidationError(
            f"{field_name} must be a valid UUID."
        ) from exc



def validate_optional_uuid(
    value: str | None,
    *,
    field_name: str,
) -> str | None:
    """
    Validate an optional UUID-formatted identifier.


    Args:
        value: Caller-supplied UUID value.
        field_name: Name of the field being validated.


    Returns:
        A normalized UUID string, or `None` when no value is supplied.


    Raises:
        ValidationError: If the value is invalid.
    """
    if value is None:
        return None


    normalized_value = validate_optional_string(
        value,
        field_name=field_name,
        max_length=64,
    )


    if normalized_value is None:
        return None


    try:
        return str(uuid.UUID(normalized_value))
    except ValueError as exc:
        raise ValidationError(
            f"{field_name} must be a valid UUID."
        ) from exc



def validate_identifier(
    value: str,
    *,
    field_name: str,
    max_length: int = 255,
) -> str:
    """
    Validate a required external resource identifier.


    This validator is intentionally permissive about identifier format because
    providers use different identifier conventions. It still enforces presence,
    type, whitespace normalization, and a bounded length.


    Args:
        value: Caller-supplied identifier.
        field_name: Name of the field being validated.
        max_length: Maximum permitted identifier length.


    Returns:
        A normalized identifier.


    Raises:
        ValidationError: If the identifier is missing, invalid, or too long.
    """
    return validate_required_string(
        value,
        field_name=field_name,
        max_length=max_length,
    )



def validate_string_list(
    value: list[str] | None,
    *,
    field_name: str,
    max_items: int = MAX_SAFE_LIST_ITEMS,
    max_item_length: int = MAX_SAFE_STRING_CHARS,
    allow_empty_items: bool = False,
) -> list[str]:
    """
    Validate and normalize a bounded list of strings.


    Args:
        value: Caller-supplied list of strings.
        field_name: Name of the field being validated.
        max_items: Maximum permitted number of items.
        max_item_length: Maximum permitted length per item.
        allow_empty_items: Whether blank items are retained.


    Returns:
        A bounded list of normalized strings.


    Raises:
        ValidationError: If the list or its items are invalid.
    """
    if value is None:
        return []


    if not isinstance(value, list):
        raise ValidationError(
            f"{field_name} must be a list."
        )


    if len(value) > max_items:
        raise ValidationError(
            f"{field_name} cannot contain more than {max_items} items."
        )


    normalized_items: list[str] = []


    for item in value:
        if not isinstance(item, str):
            raise ValidationError(
                f"Each item in {field_name} must be a string."
            )


        normalized_item = item.strip()


        if not normalized_item:
            if allow_empty_items:
                normalized_items.append(normalized_item)

            continue


        if len(normalized_item) > max_item_length:
            raise ValidationError(
                f"Each item in {field_name} must be at most "
                f"{max_item_length} characters."
            )


        normalized_items.append(normalized_item)


    return normalized_items



def validate_metadata(
    value: dict[str, Any] | None,
    *,
    field_name: str = "metadata",
    max_keys: int = MAX_SAFE_METADATA_KEYS,
    max_value_length: int = MAX_SAFE_METADATA_VALUE_CHARS,
) -> dict[str, Any]:
    """
    Validate bounded, non-sensitive metadata.


    Args:
        value: Caller-supplied metadata dictionary.
        field_name: Name of the field being validated.
        max_keys: Maximum permitted number of metadata keys.
        max_value_length: Maximum permitted string-value length.


    Returns:
        A bounded metadata dictionary.


    Raises:
        ValidationError: If metadata is malformed or exceeds limits.
    """
    if value is None:
        return {}


    if not isinstance(value, dict):
        raise ValidationError(
            f"{field_name} must be an object."
        )


    if len(value) > max_keys:
        raise ValidationError(
            f"{field_name} cannot contain more than {max_keys} keys."
        )


    safe_metadata: dict[str, Any] = {}


    for key, item in value.items():
        if not isinstance(key, str) or not key.strip():
            raise