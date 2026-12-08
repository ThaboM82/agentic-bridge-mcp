"""Google Workspace service-account authentication.

This module obtains short-lived Google access tokens for server-to-server
API access. It never logs service-account contents, private keys, tokens,
or delegated user identities.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Any

from google.auth.transport.requests import Request
from google.oauth2.service_account import Credentials

from app.core.exceptions import AuthenticationError


logger = logging.getLogger(
    "agentic_bridge.integrations.google_workspace.auth",
)


DRIVE_READONLY_SCOPE = (
    "https://www.googleapis.com/auth/drive.readonly"
)

CALENDAR_READONLY_SCOPE = (
    "https://www.googleapis.com/auth/calendar.readonly"
)

DEFAULT_GOOGLE_SCOPES = (
    DRIVE_READONLY_SCOPE,
    CALENDAR_READONLY_SCOPE,
)

TOKEN_EXPIRY_MARGIN_SECONDS = 300


class GoogleWorkspaceAuth:
    """Authenticate Google Workspace API requests with a service account."""

    def __init__(
        self,
        *,
        service_account_file: str,
        delegated_subject: str,
        scopes: tuple[str, ...] = DEFAULT_GOOGLE_SCOPES,
    ) -> None:
        """Initialize Google Workspace authentication.

        Args:
            service_account_file: Path to the service-account JSON key.
            delegated_subject: Workspace user to impersonate.
            scopes: OAuth scopes requested for API access.
        """
        self._service_account_file = service_account_file
        self._delegated_subject = delegated_subject
        self._scopes = scopes
        self._credentials: Credentials | None = None
        self._lock = Lock()

    async def get_access_token(
        self,
        *,
        scopes: tuple[str, ...] | None = None,
    ) -> str:
        """Obtain a valid Google access token.

        Args:
            scopes: Optional scopes for this request.

        Returns:
            A short-lived OAuth access token.

        Raises:
            AuthenticationError: If credentials are unavailable or invalid.
        """
        requested_scopes = scopes or self._scopes

        credentials = await asyncio.to_thread(
            self._get_credentials,
            requested_scopes,
        )

        if not credentials.token:
            raise AuthenticationError(
                "Google Workspace access token is unavailable."
            )

        return credentials.token

    def _get_credentials(
        self,
        scopes: tuple[str, ...],
    ) -> Credentials:
        """Load, impersonate, and refresh service-account credentials."""
        with self._lock:
            credentials = self._credentials

            if (
                credentials is None
                or not credentials.valid
                or set(credentials.scopes or ()) != set(scopes)
            ):
                credentials = (
                    Credentials.from_service_account_file(
                        self._service_account_file,
                        scopes=scopes,
                    )
                )

                if self._delegated_subject:
                    credentials = credentials.with_subject(
                        self._delegated_subject,
                    )

                self._credentials = credentials

            if not credentials.valid:
                credentials.refresh(Request())

            return credentials