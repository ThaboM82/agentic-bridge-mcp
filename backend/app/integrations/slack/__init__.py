"""Slack integration package."""

from app.integrations.slack.auth import SlackAuth
from app.integrations.slack.client import SlackClient
from app.integrations.slack.schemas import (
    SlackChannel,
    SlackChannelMetadata,
    SlackChannelsResponse,
    SlackMessageSearchResponse,
    SlackMessageSummary,
)
from app.integrations.slack.service import SlackService

__all__ = [
    "SlackAuth",
    "SlackClient",
    "SlackChannel",
    "SlackChannelMetadata",
    "SlackChannelsResponse",
    "SlackMessageSearchResponse",
    "SlackMessageSummary",
    "SlackService",
]