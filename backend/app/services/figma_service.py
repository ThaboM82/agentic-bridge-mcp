"""
Figma application service.

This service provides tenant-scoped, workflow-safe access to Figma design
context. It validates requests, delegates provider communication to the
Figma integration client, and returns bounded response models.

Security and architecture rules:
- Never expose Figma access tokens, raw API responses, source files, image
  URLs, comments, or customer PII.
- Enforce tenant isolation on every operation.
- Keep provider normalization, caching, retries, and API policy in the
  integration layer.
- Keep business rules and response shaping in this service.
"""


from __future__ import annotations


import logging
from importlib import import_module
from typing import Any


from app.core.exceptions import IntegrationError, ValidationError
from app.schemas.figma import (
    FigmaDesignContextRequest,
    FigmaDesignContextResponse,
    FigmaFrameRequest,
    FigmaFrameResponse,
)



logger = logging.getLogger(
    "agentic_bridge.services.figma",
)


MAX_FIGMA_FILE_KEY_CHARS = 100
MAX_FIGMA_NODE_ID_CHARS = 100
MAX_FIGMA_QUERY_CHARS = 500
MAX_FIGMA_LIMIT = 50
DEFAULT_FIGMA_LIMIT = 20



class FigmaService:
    """
    Application service for workflow-safe Figma design context.
    """

    def __init__(
        self,
        *,
        figma_client: Any | None = None,
    ) -> None:
        """
        Initialize the Figma service.


        Args:
            figma_client: Optional Figma integration client. When omitted,
                the configured integration client is resolved lazily.
        """
        self._figma_client = figma_client

    async def _get_client(self) -> Any:
        """
        Resolve the configured Figma integration client.


        Returns:
            A Figma integration client.


        Raises:
            IntegrationError: If Figma integration is not configured.
        """
        if self._figma_client is not None:
            return self._figma_client


        try:
            figma_service = import_module(
                "app.integrations.figma.service",
            )
            get_figma_client = figma_service.get_figma_client
        except ImportError as exc:
            raise IntegrationError(
                "Figma integration is not available."
            ) from exc


        try:
            client = get_figma_client()
        except Exception as exc:
            logger.warning(
                "figma_client_resolution_failed",
                exc_info=True,
            )


            raise IntegrationError(
                "Figma integration is not configured."
            ) from exc


        if client is None:
            raise IntegrationError(
                "Figma integration is not configured."
            )


        return client

    @staticmethod
    def _validate_request(
        request: FigmaDesignContextRequest | FigmaFrameRequest,
    ) -> None:
        """
        Validate common Figma request boundaries.


        Args:
            request: Figma request model.


        Raises:
            ValidationError: If request values are invalid.
        """
        if not isinstance(
            request,
            (FigmaDesignContextRequest, FigmaFrameRequest),
        ):
            raise ValidationError(
                "A valid Figma request is required."
            )


        file_key = getattr(request, "figma_file_key", None)


        if not isinstance(file_key, str) or not file_key.strip():
            raise ValidationError(
                "Figma file key is required."
            )


        if len(file_key) > MAX_FIGMA_FILE_KEY_CHARS:
            raise ValidationError(
                "Figma file key exceeds the allowed length."
            )


        node_id = getattr(request, "figma_node_id", None)


        if node_id is not None:
            if not isinstance(node_id, str) or not node_id.strip():
                raise ValidationError(
                    "Figma node ID is required."
                )


            if len(node_id) > MAX_FIGMA_NODE_ID_CHARS:
                raise ValidationError(
                    "Figma node ID exceeds the allowed length."
                )


        query = getattr(request, "query", None)


        if query is not None:
            if not isinstance(query, str):
                raise ValidationError(
                    "Figma query must be a string."
                )


            if len(query) > MAX_FIGMA_QUERY_CHARS:
                raise ValidationError(
                    "Figma query exceeds the allowed length."
                )


        limit = getattr(request, "limit", None)


        if limit is not None:
            if not isinstance(limit, int) or isinstance(limit, bool):
                raise ValidationError(
                    "Figma result limit must be an integer."
                )


            if limit < 1 or limit > MAX_FIGMA_LIMIT:
                raise ValidationError(
                    f"Figma result limit must be between 1 and "
                    f"{MAX_FIGMA_LIMIT}."
                )

    async def get_design_context(
        self,
        *,
        tenant_id: str,
        user_id: str,
        request: FigmaDesignContextRequest,
    ) -> FigmaDesignContextResponse:
        """
        Retrieve workflow-safe Figma design context.


        Args:
            tenant_id: Authenticated tenant identifier.
            user_id: Authenticated user identifier.
            request: Validated design-context request.


        Returns:
            A bounded Figma design-context response.


        Raises:
            ValidationError: If the request is invalid.
            IntegrationError: If Figma integration is unavailable or fails.
        """
        if not tenant_id or not user_id:
            raise ValidationError(
                "Authenticated tenant and user context are required."
            )


        self._validate_request(request)


        client = await self._get_client()


        try:
            payload = await client.get_design_context(
                tenant_id=tenant_id,
                user_id=user_id,
                request=request,
            )
        except ValidationError:
            raise
        except Exception as exc:
            logger.warning(
                "figma_design_context_request_failed",
                extra={
                    "tenant_id": tenant_id,
                },
                exc_info=True,
            )


            raise IntegrationError(
                "Figma design context could not be retrieved."
            ) from exc


        try:
            return FigmaDesignContextResponse.model_validate(payload)
        except (TypeError, ValueError) as exc:
            logger.warning(
                "figma_design_context_response_invalid",
                extra={
                    "tenant_id": tenant_id,
                },
                exc_info=True,
            )


            raise IntegrationError(
                "Figma design context response was invalid."
            ) from exc

    async def get_frame_summary(
        self,
        *,
        tenant_id: str,
        user_id: str,
        request: FigmaFrameRequest,
    ) -> FigmaFrameResponse:
        """
        Retrieve a workflow-safe Figma frame or component summary.


        Args:
            tenant_id: Authenticated tenant identifier.
            user_id: Authenticated user identifier.
            request: Validated Figma frame request.


        Returns:
            A bounded Figma frame summary response.


        Raises:
            ValidationError: If the request is invalid.
            IntegrationError: If Figma integration is unavailable or fails.
        """
        if not tenant_id or not user_id:
            raise ValidationError(
                "Authenticated tenant and user context are required."
            )


        self._validate_request(request)


        client = await self._get_client()


        try:
            payload = await client.get_frame_summary(
                tenant_id=tenant_id,
                user_id=user_id,
                request=request,
            )
        except ValidationError:
            raise
        except Exception as exc:
            logger.warning(
                "figma_frame_summary_request_failed",
                extra={
                    "tenant_id": tenant_id,
                },
                exc_info=True,
            )


            raise IntegrationError(
                "Figma frame summary could not be retrieved."
            ) from exc


        try:
            return FigmaFrameResponse.model_validate(payload)
        except (TypeError, ValueError) as exc:
            logger.warning(
                "figma_frame_summary_response_invalid",
                extra={
                    "tenant_id": tenant_id,
                },
                exc_info=True,
            )


            raise IntegrationError(
                "Figma frame summary response was invalid."
            ) from exc



__all__ = [
    "FigmaService",
]

figma_service = FigmaService