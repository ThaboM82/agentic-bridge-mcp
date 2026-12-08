"""HTTP client for Google Drive and Google Calendar APIs."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from app.integrations.google_workspace.auth import (
    GoogleWorkspaceAuth,
)


logger = logging.getLogger(
    "agentic_bridge.integrations.google_workspace.client",
)


GOOGLE_DRIVE_BASE_URL = "https://www.googleapis.com/drive/v3"
GOOGLE_CALENDAR_BASE_URL = (
    "https://www.googleapis.com/calendar/v3"
)

DEFAULT_TIMEOUT_SECONDS = 30.0


class GoogleWorkspaceClient:
    """Thin HTTP client for read-only Google Workspace APIs."""

    def __init__(
        self,
        *,
        auth: GoogleWorkspaceAuth,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        """Initialize the Google Workspace HTTP client.

        Args:
            auth: Google Workspace authentication provider.
            timeout_seconds: HTTP request timeout in seconds.
        """
        self._auth = auth
        self._timeout_seconds = timeout_seconds
        self._http_client = httpx.AsyncClient(
            timeout=timeout_seconds,
        )

    async def close(self) -> None:
        """Release the underlying HTTP connection pool."""
        await self._http_client.aclose()

    async def search_drive_files(
        self,
        *,
        query: str,
        limit: int,
        page_token: str | None = None,
    ) -> dict[str, Any]:
        """Search Google Drive files.

        Args:
            query: Safe, server-controlled Drive query expression.
            limit: Maximum number of results.
            page_token: Optional Google-provided page token.

        Returns:
            A raw Google Drive API response dictionary.
        """
        params: dict[str, Any] = {
            "q": query,
            "pageSize": limit,
            "orderBy": "modifiedTime desc",
            "fields": (
                "nextPageToken,files("
                "id,name,mimeType,modifiedTime,"
                "webViewLink,owners(displayName,emailAddress)"
                ")"
            ),
        }

        if page_token:
            params["pageToken"] = page_token

        return await self._request(
            method="GET",
            url=(
                f"{GOOGLE_DRIVE_BASE_URL}/files"
            ),
            params=params,
            scopes=(
                "https://www.googleapis.com/auth/drive.readonly",
            ),
        )

    async def get_drive_file(
        self,
        *,
        file_id: str,
    ) -> dict[str, Any]:
        """Read bounded metadata for a Google Drive file.

        Args:
            file_id: Google Drive file identifier.

        Returns:
            A raw Google Drive API response dictionary.
        """
        return await self._request(
            method="GET",
            url=(
                f"{GOOGLE_DRIVE_BASE_URL}/files/{file_id}"
            ),
            params={
                "fields": (
                    "id,name,mimeType,createdTime,modifiedTime,"
                    "size,webViewLink,"
                    "owners(displayName,emailAddress)"
                ),
            },
            scopes=(
                "https://www.googleapis.com/auth/drive.readonly",
            ),
        )

    async def list_calendar_events(
        self,
        *,
        calendar_id: str,
        time_min: str,
        time_max: str,
        limit: int,
        page_token: str | None = None,
    ) -> dict[str, Any]:
        """List Google Calendar events in a time window.

        Args:
            calendar_id: Google Calendar identifier.
            time_min: Inclusive lower time bound.
            time_max: Exclusive upper time bound.
            limit: Maximum number of events.
            page_token: Optional Google-provided page token.

        Returns:
            A raw Google Calendar API response dictionary.
        """
        params: dict[str, Any] = {
            "timeMin": time_min,
            "timeMax": time_max,
            "maxResults": limit,
            "singleEvents": True,
            "orderBy": "startTime",
            "fields": (
                "nextPageToken,items("
                "id,summary,start,end,status,htmlLink,"
                "attendees(email,displayName)"
                ")"
            ),
        }

        if page_token:
            params["pageToken"] = page_token

        return await self._request(
            method="GET",
            url=(
                f"{GOOGLE_CALENDAR_BASE_URL}/calendars/"
                f"{calendar_id}/events"
            ),
            params=params,
            scopes=(
                "https://www.googleapis.com/auth/calendar.readonly",
            ),
        )

    async def _request(
        self,
        *,
        method: str,
        url: str,
        params: dict[str, Any],
        scopes: tuple[str, ...],
    ) -> dict[str, Any]:
        """Execute an authenticated Google API request."""
        access_token = await self._auth.get_access_token(
            scopes=scopes,
        )

        response = await self._http_client.request(
            method=method,
            url=url,
            params=params,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Accept": "application/json",
            },
        )

        if response.status_code >= 400:
            logger.warning(
                "google_workspace_request_failed",
                extra={
                    "status_code": response.status_code,
                    "url_path": response.request.url.path,
                },
            )

            response.raise_for_status()

        return response.json()