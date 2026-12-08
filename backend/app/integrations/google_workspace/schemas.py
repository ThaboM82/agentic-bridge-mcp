"""Strict schemas for Google Workspace integration responses."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class DriveOwner(BaseModel):
    """Safe Google Drive owner metadata."""

    model_config = {
        "extra": "forbid",
    }

    id: str | None = None
    display_name: str | None = None
    email_address: str | None = None


class DriveFile(BaseModel):
    """Bounded Google Drive search result."""

    model_config = {
        "extra": "forbid",
    }

    id: str
    name: str
    mime_type: str | None = None
    modified_at: datetime | None = None
    web_view_link: str | None = None
    owners: list[DriveOwner] = Field(
        default_factory=list,
    )


class DriveSearchResponse(BaseModel):
    """Bounded Google Drive search response."""

    model_config = {
        "extra": "forbid",
    }

    tenant_id: str
    files: list[DriveFile] = Field(
        default_factory=list,
    )
    next_page_token: str | None = None
    result_count: int = 0


class DriveFileMetadata(BaseModel):
    """Bounded Google Drive file metadata."""

    model_config = {
        "extra": "forbid",
    }

    tenant_id: str
    id: str
    name: str
    mime_type: str | None = None
    created_at: datetime | None = None
    modified_at: datetime | None = None
    size_bytes: int | None = None
    web_view_link: str | None = None
    owners: list[DriveOwner] = Field(
        default_factory=list,
    )


class CalendarEvent(BaseModel):
    """Bounded Google Calendar event."""

    model_config = {
        "extra": "forbid",
    }

    id: str
    title: str | None = None
    status: str | None = None
    starts_at: datetime | None = None
    ends_at: datetime | None = None
    web_link: str | None = None
    attendee_count: int = 0


class CalendarEventsResponse(BaseModel):
    """Bounded Google Calendar event list."""

    model_config = {
        "extra": "forbid",
    }

    tenant_id: str
    calendar_id: str
    events: list[CalendarEvent] = Field(
        default_factory=list,
    )
    next_page_token: str | None = None
    result_count: int = 0


class GoogleWorkspaceErrorResponse(BaseModel):
    """Safe Google Workspace error response."""

    model_config = {
        "extra": "forbid",
    }

    error_code: str
    message: str
    details: dict[str, Any] = Field(
        default_factory=dict,
    )