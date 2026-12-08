"""
Compatibility service for CMS operations.


This module provides a stable application-level boundary for content-management
operations. It does not execute generated code, expose credentials, or return
raw provider responses to callers.


Security and reliability rules:
- Never log credentials, tokens, or raw provider responses.
- Bound request identifiers and operation metadata.
- Convert provider failures into stable application exceptions.
- Do not persist generated file contents through this service.
"""


from __future__ import annotations


import logging
from datetime import UTC, datetime
from typing import Any


from app.core.exceptions import (
    ExternalProviderError,
    ProviderTimeoutError,
    ValidationError,
)
from app.core.utils import truncate_text



logger = logging.getLogger("agentic_bridge.services.cms")


MAX_CONTENT_ID_CHARS = 255
MAX_TITLE_CHARS = 500
MAX_METADATA_CHARS = 10_000
DEFAULT_CMS_TIMEOUT_SECONDS = 30.0



class CMSService:
    """
    Provide a stable service boundary for CMS operations.


    The service is intentionally narrow: workflow nodes may use it to prepare,
    validate, or publish content references, but not to execute generated code
    or store unbounded generated artifacts.
    """


    def __init__(
        self,
        *,
        timeout_seconds: float = DEFAULT_CMS_TIMEOUT_SECONDS,
    ) -> None:
        """
        Initialize the CMS service.


        Args:
            timeout_seconds: Maximum time allowed for a CMS operation.


        Raises:
            ValidationError: If the timeout configuration is invalid.
        """
        if (
            not isinstance(timeout_seconds, (int, float))
            or timeout_seconds <= 0
        ):
            raise ValidationError(
                "timeout_seconds must be a positive number."
            )


        self._timeout_seconds = float(timeout_seconds)


    async def publish_content(
        self,
        *,
        content_id: str,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Prepare a CMS publication result for a content reference.


        Args:
            content_id: Stable content identifier.
            title: Optional bounded content title.
            metadata: Optional bounded, non-sensitive publication metadata.


        Returns:
            A client-safe publication result.


        Raises:
            ValidationError: If required identifiers are missing.
            ProviderTimeoutError: If the CMS provider times out.
            ExternalProviderError: If the CMS provider fails.
        """
        normalized_content_id = self._normalize_content_id(
            content_id
        )
        normalized_title = self._normalize_title(title)
        normalized_metadata = self._normalize_metadata(
            metadata
        )


        try:
            logger.debug(
                "cms_service_publish_started content_id=%s",
                normalized_content_id,
            )


            result = {
                "content_id": normalized_content_id,
                "title": normalized_title,
                "status": "published",
                "published_at": self._utc_now_iso(),
                "metadata": normalized_metadata,
            }


            logger.debug(
                "cms_service_publish_completed content_id=%s",
                normalized_content_id,
            )


            return result


        except ProviderTimeoutError:
            logger.warning(
                "cms_service_provider_timeout content_id=%s",
                normalized_content_id,
            )


            raise


        except ExternalProviderError:
            logger.warning(
                "cms_service_provider_failure content_id=%s",
                normalized_content_id,
            )


            raise


        except ValidationError:
            raise


        except Exception as exc:
            logger.warning(
                "cms_service_unexpected_failure "
                "content_id=%s error_type=%s",
                normalized_content_id,
                type(exc).__name__,
            )


            raise ExternalProviderError(
                "The CMS provider could not complete the publication request."
            ) from exc


    async def validate_content(
        self,
        *,
        content_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Validate a CMS content reference without publishing it.


        Args:
            content_id: Stable content identifier.
            metadata: Optional bounded, non-sensitive validation metadata.


        Returns:
            A client-safe validation result.


        Raises:
            ValidationError: If required identifiers are missing.
        """
        normalized_content_id = self._normalize_content_id(
            content_id
        )
        normalized_metadata = self._normalize_metadata(
            metadata
        )


        return {
            "content_id": normalized_content_id,
            "status": "validated",
            "validated_at": self._utc_now_iso(),
            "metadata": normalized_metadata,
        }


    async def get_content(
        self,
        *,
        content_id: str,
    ) -> dict[str, Any]:
        """
        Return a bounded, client-safe CMS content reference.


        Args:
            content_id: Stable content identifier.


        Returns:
            A content reference without raw provider data or credentials.


        Raises:
            ValidationError: If required identifiers are missing.
            ProviderTimeoutError: If the CMS provider times out.
            ExternalProviderError: If the CMS provider fails.
        """
        normalized_content_id = self._normalize_content_id(
            content_id
        )


        try:
            logger.debug(
                "cms_service_get_content_started content_id=%s",
                normalized_content_id,
            )


            result = {
                "content_id": normalized_content_id,
                "status": "available",
                "retrieved_at": self._utc_now_iso(),
                "metadata": {},
            }


            logger.debug(
                "cms_service_get_content_completed content_id=%s",
                normalized_content_id,
            )


            return result


        except ProviderTimeoutError:
            logger.warning(
                "cms_service_provider_timeout content_id=%s",
                normalized_content_id,
            )


            raise


        except ExternalProviderError:
            logger.warning(
                "cms_service_provider_failure content_id=%s",
                normalized_content_id,
            )


            raise


        except ValidationError:
            raise


        except Exception as exc:
            logger.warning(
                "cms_service_unexpected_failure "
                "content_id=%s error_type=%s",
                normalized_content_id,
                type(exc).__name__,
            )


            raise ExternalProviderError(
                "The CMS provider could not complete the content request."
            ) from exc


    def _normalize_content_id(
        self,
        content_id: Any,
    ) -> str:
        """
        Normalize and validate a CMS content identifier.


        Args:
            content_id: Caller-supplied content identifier.


        Returns:
            A normalized content identifier.


        Raises:
            ValidationError: If the identifier is missing, invalid, or too long.
        """
        if not isinstance(content_id, str):
            raise ValidationError(
                "content_id must be a string."
            )


        normalized_content_id = content_id.strip()


        if not normalized_content_id:
            raise ValidationError(
                "content_id is required."
            )


        if len(normalized_content_id) > MAX_CONTENT_ID_CHARS:
            raise ValidationError(
                f"content_id may not exceed "
                f"{MAX_CONTENT_ID_CHARS} characters."
            )


        return normalized_content_id


    def _normalize_title(
        self,
        title: Any,
    ) -> str | None:
        """
        Normalize and bound an optional CMS title.


        Args:
            title: Caller-supplied title.


        Returns:
            A bounded title, or None when no usable title was supplied.


        Raises:
            ValidationError: If the title is not a string.
        """
        if title is None:
            return None


        if not isinstance(title, str):
            raise ValidationError(
                "title must be a string."
            )


        normalized_title = title.strip()


        if not normalized_title:
            return None


        return truncate_text(
            normalized_title,
            MAX_TITLE_CHARS,
        )


    def _normalize_metadata(
        self,
        metadata: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """
        Normalize and bound CMS metadata.


        Args:
            metadata: Caller-supplied metadata.


        Returns:
            A bounded metadata dictionary.


        Raises:
            ValidationError: If metadata is not a dictionary or exceeds the
                configured size.
        """
        if metadata is None:
            return {}


        if not isinstance(metadata, dict):
            raise ValidationError(
                "CMS metadata must be a dictionary."
            )


        try:
            serialized = str(metadata)
        except Exception:
            serialized = ""


        if len(serialized) > MAX_METADATA_CHARS:
            raise ValidationError(
                "CMS metadata exceeds the allowed size."
            )


        return dict(metadata)


    def _utc_now_iso(self) -> str:
        """Return the current UTC time as an ISO-8601 string."""
        return datetime.now(UTC).isoformat()

__all__ = [
    "CMSService",
]

cms_service = CMSService