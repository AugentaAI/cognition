"""Plain (non-fixture) helpers — unique module name so combined multi-app pytest runs
never collide on basenames."""
from __future__ import annotations

SCOPE = "org-1:ws-default"


def make_node(seq: int, text: str, members=None) -> dict:
    return {
        "node_id": f"claude-code:sess-b2:{seq}",
        "text": text,
        "timestamp": f"2026-07-20T15:{seq:02d}:00Z",
        "members": members or [],
        "frame": {"modality": "agent-trajectory", "role": "assistant", "class": "procedural"},
        "metadata": {"src": "claude-code", "sid": "sess-b2", "seq": seq},
    }


class RecordingStore:
    """Capture exactly the rows and fingerprint passed to upsert_nodes."""

    def __init__(self):
        self.rows = {}
        self.fingerprints = {}

    def upsert_nodes(self, scope, records, fingerprint):
        if self.fingerprints.setdefault(scope, fingerprint.copy()) != fingerprint:
            raise ValueError("inconsistent embedder fingerprint")
        self.rows.setdefault(scope, {}).update((r["node_id"], r) for r in records)
