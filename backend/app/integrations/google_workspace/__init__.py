"""Google Workspace integration package."""

from app.integrations.google_workspace.auth import GoogleWorkspaceAuth
from app.integrations.google_workspace.client import GoogleWorkspaceClient
from app.integrations.google_workspace.schemas import (
    CalendarEvent,
    CalendarEventsResponse,
    DriveFile,
    DriveFileMetadata,
    DriveSearchResponse,
)
from app.integrations.google_workspace.service import (
    GoogleWorkspaceService,
)

__all__ = [
    "CalendarEvent",
    "CalendarEventsResponse",
    "DriveFile",
    "DriveFileMetadata",
    "DriveSearchResponse",
    "GoogleWorkspaceAuth",
    "GoogleWorkspaceClient",
    "GoogleWorkspaceService",
]