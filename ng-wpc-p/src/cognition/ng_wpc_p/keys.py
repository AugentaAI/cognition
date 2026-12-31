"""Store keys for documents and claims, grouped under one prefix per workspace."""
from __future__ import annotations

from typing import Optional


def seg(value: str) -> str:
    """Encode an identifier as one path segment, including dots and literal tildes."""
    if not isinstance(value, str) or not value:
        raise ValueError("expected a nonempty identifier")
    return "".join(c if c.isascii() and (c.isalnum() or c in "-_") else f"~{ord(c):x}~"
                   for c in value)


def workspace_prefix(org: str, workspace: str) -> str:
    """The final slash keeps a listing for ws-a from also matching ws-a2."""
    return f"org/{seg(org)}/workspaces/{seg(workspace)}/"


def experience_workspace_prefix(experience: object) -> Optional[str]:
    """The Workspace prefix of a LANDED experience, from its immutable routing snapshot
    (`routing.orgId`, `routing.workspaceId`), or ``None`` when it carries none.

    Only the routing snapshot supplies cache coordinates. A missing workspace must
    never fall back to a default or an unprefixed key.
    """
    routing = experience.get("routing") if isinstance(experience, dict) else None
    if not isinstance(routing, dict):
        return None
    org, workspace = routing.get("orgId"), routing.get("workspaceId")
    try:
        return workspace_prefix(org, workspace)
    except ValueError:
        return None


def scope_workspace_prefix(scope: object) -> Optional[str]:
    """Return the workspace prefix for a scope of the form "org:workspace"."""
    if not isinstance(scope, str) or ":" not in scope:
        return None
    org, workspace = scope.split(":", 1)
    try:
        return workspace_prefix(org, workspace)
    except ValueError:
        return None
