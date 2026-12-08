"""Strict schemas for Slack integration responses."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class SlackChannel(BaseModel):
    """Bounded Slack channel summary."""

    model_config = {
        "extra": "forbid",
    }

    id: str
    name: str | None = None
    is_private: bool = False
    is_archived: bool = False
    member_count: int | None = None


class SlackChannelsResponse(BaseModel):
    """Bounded Slack channel list."""

    model_config = {
        "extra": "forbid",
    }

    tenant_id: str
    channels: list[SlackChannel] = Field(
        default_factory=list,
    )
    next_cursor: str | None = None
    result_count: int = 0


class SlackChannelMetadata(BaseModel):
    """Bounded Slack channel metadata."""

    model_config = {
        "extra": "forbid",
    }

    tenant_id: str
    id: str
    name: str | None = None
    is_private: bool = False
    is_archived: bool = False
    created_at: datetime | None = None


class SlackMessageSummary(BaseModel):
    """Bounded Slack message-search result."""

    model_config = {
        "extra": "forbid",
    }

    channel_id: str | None = None
    channel_name: str | None = None
    message_ts: str | None = None
    permalink: str | None = None
    snippet: str | None = None
    sent_at: datetime | None = None


class SlackMessageSearchResponse(BaseModel):
    """Bounded Slack message-search response."""

    model_config = {
        "extra": "forbid",
    }

    tenant_id: str
    query: str
    messages: list[SlackMessageSummary] = Field(
        default_factory=list,
    )
    total_count: int = 0
    page: int = 1