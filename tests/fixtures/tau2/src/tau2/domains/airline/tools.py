"""Miniature stand-in for tau2's airline tools.py (fixture: only the is_tool decorators are read, statically)."""

from __future__ import annotations

from collections.abc import Callable


class ToolType:
    READ = "READ"
    WRITE = "WRITE"
    GENERIC = "GENERIC"


def is_tool(kind: str) -> Callable:
    return lambda f: f


class AirlineTools:
    @is_tool(ToolType.READ)
    def get_user_details(self, user_id: str) -> dict:
        return {}

    @is_tool(ToolType.WRITE)
    def cancel_reservation(self, reservation_id: str) -> dict:
        return {}

    @is_tool(ToolType.GENERIC)
    def transfer_to_human_agents(self, summary: str) -> str:
        return ""

    def _helper(self) -> None:
        return None
