"""Per-tenant, per-role tool allow-list with an approval requirement for writes."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ToolDecision:
    allowed: bool
    needs_approval: bool = False
    reason: str = ""


@dataclass
class ToolPolicy:
    allowed_tools: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    side_effect_tools: set[str] = field(default_factory=set)

    def allow(self, tenant_id: str, role: str, *tools: str) -> None:
        self.allowed_tools.setdefault((tenant_id, role), set()).update(tools)

    def decide(self, tenant_id: str, role: str, tool: str) -> ToolDecision:
        if tool not in self.allowed_tools.get((tenant_id, role), set()):
            return ToolDecision(False, reason="tool_not_allowed")
        return ToolDecision(True, needs_approval=tool in self.side_effect_tools)