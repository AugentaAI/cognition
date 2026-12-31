"""Optional notification protocol and no-op adapter for process_batch."""
from __future__ import annotations

import warnings as _warnings
from typing import List

try:
    from typing import Protocol
except ImportError:                     # pragma: no cover
    Protocol = object  # type: ignore


_warnings.warn(
    "cognition.ng_embedder.publisher is deprecated. Pass a publisher to process_batch "
    "or omit the argument.",
    DeprecationWarning, stacklevel=2)


class Publisher(Protocol):
    name: str

    def publish_created(self, scope: str, node_ids: List[str]) -> None: ...


class NoopPublisher:
    name = "none"

    def publish_created(self, scope: str, node_ids: List[str]) -> None:
        return None


def resolve_publisher() -> Publisher:
    return NoopPublisher()
