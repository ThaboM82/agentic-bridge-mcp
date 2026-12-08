"""Slack authentication and token-resolution boundary.

For the initial single-workspace integration, the bot token is supplied
through configuration. Multi-workspace deployments must replace this with
encrypted, tenant-scoped token storage and OAuth token refresh handling.
"""

from __future__ import annotations

import logging

from app.core.exceptions import AuthenticationError


logger = logging.getLogger(
    "agentic_bridge.integrations.slack.auth",
)


class SlackAuth:
    """Resolve a Slack bot token for an authorized tenant."""

    def __init__(
        self,
        *,
        bot_token: str,
    ) -> None:
        """Initialize Slack authentication.

        Args:
            bot_token: Slack bot token for the configured workspace.
        """
        self._bot_token = bot_token

    async def get_bot_token(
        self,
        *,
        tenant_id: str,
    ) -> str:
        """Resolve the Slack bot token for a tenant.

        Args:
            tenant_id: Authenticated tenant identifier.

        Returns:
            A Slack bot token.

        Raises:
            AuthenticationError: If no Slack integration is configured.
        """
        if not self._bot_token:
            raise AuthenticationError(
                "Slack integration is not configured."
            )

        return self._bot_token