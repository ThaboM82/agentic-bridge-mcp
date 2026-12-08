"""Tenant-scoped Google Workspace application service."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import quote

from app.core.exceptions import ValidationError
from app.integrations.google_workspace.client import (
    GoogleWorkspaceClient,
)
from app.integrations.google_workspace.schemas import (
    CalendarEvent,
    CalendarEventsResponse,
    DriveFile,
    DriveFileMetadata,
    DriveSearchResponse,
)


logger = logging.getLogger(
    "agentic_bridge.integrations.google_workspace.service",
)


MAX_DRIVE_QUERY_CHARS = 200
MAX_DRIVE_RESULTS = 50
MAX_CALENDAR_RESULTS = 50
DEFAULT_RESULT_LIMIT = 20
MAX_EVENT_WINDOW_DAYS = 90


class GoogleWorkspaceService:
    """Provide tenant-scoped, read-only Google Workspace operations."""

    def __init__(
        self,
        *,
        client: GoogleWorkspaceClient,
    ) -> None:
        """Initialize the Google Workspace service.

        Args:
            client: Authenticated Google Workspace HTTP client.
        """
        self._client = client

    async def search_drive_files(
        self,
        *,
        tenant_id: str,
        user_id: str,
        query: str,
        limit: int | None = None,
        page_token: str | None = None,
    ) -> DriveSearchResponse:
        """Search Google Drive file metadata.

        Args:
            tenant_id: Authenticated tenant identifier.
            user_id: Authenticated user identifier.
            query: File-name search text.
            limit: Maximum number of results.
            page_token: Optional Google-provided page token.

        Returns:
            A bounded Drive search response.

        Raises:
            ValidationError: If arguments are invalid.
        """
        normalized_query = self._validate_query(query)
        normalized_limit = self._validate_limit(
            limit,
            default_value=DEFAULT_RESULT_LIMIT,
            max_value=MAX_DRIVE_RESULTS,
        )

        drive_query = (
            "trashed=false and "
            f"name contains '{self._escape_drive_query(normalized_query)}'"
        )

        response = await self._client.search_drive_files(
            query=drive_query,
            limit=normalized_limit,
            page_token=page_token,
        )

        files = [
            DriveFile(
                id=item["id"],
                name=item.get("name", ""),
                mime_type=item.get("mimeType"),
                modified_at=self._parse_datetime(
                    item.get("modifiedTime")
                ),
                web_view_link=item.get("webViewLink"),
                owners=[
                    DriveOwner(
                        id=owner.get("permissionId"),
                        display_name=owner.get("displayName"),
                        email_address=owner.get("emailAddress"),
                    )
                    for owner in item.get("owners", [])
                ],
            )
            for item in response.get("files", [])
        ]

        return DriveSearchResponse(
            tenant_id=tenant_id,
            files=files,
            next_page_token=response.get("nextPageToken"),
            result_count=len(files),
        )

    async def get_drive_file_metadata(
        self,
        *,
        tenant_id: str,
        user_id: str,
        file_id: str,
    ) -> DriveFileMetadata:
        """Read bounded metadata for a Google Drive file.

        Args:
            tenant_id: Authenticated tenant identifier.
            user_id: Authenticated user identifier.
            file_id: Google Drive file identifier.

        Returns:
            Bounded Drive file metadata.

        Raises:
            ValidationError: If the file identifier is invalid.
        """
        normalized_file_id = self._validate_file_id(file_id)

        response = await self._client.get_drive_file(
            file_id=normalized_file_id,
        )

        owners = [
            DriveOwner(
                id=owner.get("permissionId"),
                display_name=owner.get("displayName"),
                email_address=owner.get("emailAddress"),
            )
            for owner in response.get("owners", [])
        ]

        return DriveFileMetadata(
            tenant_id=tenant_id,
            id=response["id"],
            name=response.get("name", ""),
            mime_type=response.get("mimeType"),
            created_at=self._parse_datetime(
                response.get("createdTime")
            ),
            modified_at=self._parse_datetime(
                response.get("modifiedTime")
            ),
            size_bytes=response.get("size"),
            web_view_link=response.get("webViewLink"),
            owners=owners,
        )

    async def list_calendar_events(
        self,
        *,
        tenant_id: str,
        user_id: str,
        calendar_id: str = "primary",
        starts_after: datetime | None = None,
        ends_before: datetime | None = None,
        limit: int | None = None,
        page_token: str | None = None,
    ) -> CalendarEventsResponse:
        """List Google Calendar events in a bounded time window.

        Args:
            tenant_id: Authenticated tenant identifier.
            user_id: Authenticated user identifier.
            calendar_id: Google Calendar identifier.
            starts_after: Inclusive window start.
            ends_before: Exclusive window end.
            limit: Maximum number of events.
            page_token: Optional Google-provided page token.

        Returns:
            A bounded Calendar event response.

        Raises:
            ValidationError: If arguments are invalid.
        """
        now = datetime.now(UTC)

        normalized_start = starts_after or now
        normalized_end = ends_before or (
            normalized_start + timedelta(days=7)
        )

        self._validate_event_window(
            starts_after=normalized_start,
            ends_before=normalized_end,
        )

        normalized_limit = self._validate_limit(
            limit,
            default_value=DEFAULT_RESULT_LIMIT,
            max_value=MAX_CALENDAR_RESULTS,
        )

        response = await self._client.list_calendar_events(
            calendar_id=self._validate_calendar_id(calendar_id),
            time_min=normalized_start.isoformat(),
            time_max=normalized_end.isoformat(),
            limit=normalized_limit,
            page_token=page_token,
        )

        events = [
            CalendarEvent(
                id=item["id"],
                title=item.get("summary"),
                status=item.get("status"),
                starts_at=self._parse_event_time(
                    item.get("start")
                ),
                ends_at=self._parse_event_time(
                    item.get("end")
                ),
                web_link=item.get("htmlLink"),
                attendee_count=len(
                    item.get("attendees", [])
                ),
            )
            for item in response.get("items", [])
        ]

        return CalendarEventsResponse(
            tenant_id=tenant_id,
            calendar_id=calendar_id,
            events=events,
            next_page_token=response.get("nextPageToken"),
            result_count=len(events),
        )

    def _validate_query(self, query: str) -> str:
        """Validate a Drive search query."""
        if not isinstance(query, str):
            raise ValidationError(
                "Drive search query must be a string."
            )

        normalized_query = query.strip()

        if not normalized_query:
            raise ValidationError(
                "Drive search query is required."
            )

        if len(normalized_query) > MAX_DRIVE_QUERY_CHARS:
            raise ValidationError(
                f"Drive search query must not exceed "
                f"{MAX_DRIVE_QUERY_CHARS} characters."
            )

        return normalized_query

    def _validate_file_id(self, file_id: str) -> str:
        """Validate a Google Drive file identifier."""
        if not isinstance(file_id, str):
            raise ValidationError(
                "Drive file ID must be a string."
            )

        normalized_file_id = file_id.strip()

        if not normalized_file_id:
            raise ValidationError(
                "Drive file ID is required."
            )

        if len(normalized_file_id) > 256:
            raise ValidationError(
                "Drive file ID is invalid."
            )

        return normalized_file_id

    def _validate_calendar_id(self, calendar_id: str) -> str:
        """Validate a Google Calendar identifier."""
        if not isinstance(calendar_id, str):
            raise ValidationError(
                "Calendar ID must be a string."
            )

        normalized_calendar_id = calendar_id.strip()

        if not normalized_calendar_id:
            raise ValidationError(
                "Calendar ID is required."
            )

        if len(normalized_calendar_id) > 256:
            raise ValidationError(
                "Calendar ID is invalid."
            )

        return normalized_calendar_id

    def _validate_limit(
        self,
        limit: int | None,
        *,
        default_value: int,
        max_value: int,
    ) -> int:
        """Validate a bounded result limit."""
        if limit is None:
            return default_value

        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValidationError(
                "Result limit must be an integer."
            )

        if limit < 1:
            raise ValidationError(
                "Result limit must be at least 1."
            )

        if limit > max_value:
            raise ValidationError(
                f"Result limit must not exceed {max_value}."
            )

        return limit

    def _validate_event_window(
        self,
        *,
        starts_after: datetime,
        ends_before: datetime,
    ) -> None:
        """Validate a Calendar query window."""
        if ends_before <= starts_after:
            raise ValidationError(
                "Calendar end time must be after start time."
            )

        if (
            ends_before - starts_after
            > timedelta(days=MAX_EVENT_WINDOW_DAYS)
        ):
            raise ValidationError(
                f"Calendar query window must not exceed "
                f"{MAX_EVENT_WINDOW_DAYS} days."
            )

    def _escape_drive_query(self, value: str) -> str:
        """Escape a value for inclusion in a Drive query expression."""
        return quote(value, safe="")

    def _parse_datetime(
        self,
        value: str | None,
    ) -> datetime | None:
        """Parse an ISO-8601 Google timestamp."""
        if not value:
            return None

        try:
            return datetime.fromisoformat(
                value.replace("Z", "+00:00")
            )
        except ValueError:
            return None

    def _parse_event_time(
        self,
        value: dict[str, Any] | None,
    ) -> datetime | None:
        """Parse a Google Calendar event time object."""
        if not value:
            return None

        return self._parse_datetime(
            value.get("dateTime") or value.get("date")
        )