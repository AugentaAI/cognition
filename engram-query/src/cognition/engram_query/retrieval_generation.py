"""Memoize a search matrix only for the lifetime of its input records.

A reader can expose generation(scope), returning a hashable token that changes
when the node pool or its engram memberships change. No token disables reuse.
"""
from __future__ import annotations

from typing import Hashable, Optional, Protocol, runtime_checkable


@runtime_checkable
class HasGeneration(Protocol):
    def generation(self, scope: str) -> Optional[Hashable]:
        """A token that changes whenever this scope's records might have. Opaque: an int, a tuple
        of store counters, anything hashable. Only CHANGE is load-bearing, since consumers compare
        for equality rather than ordering. `None` means the reader cannot tell."""
        ...


def generation_of(reader: object, scope: str) -> Optional[Hashable]:
    """Return the opaque generation token or None when caching is unavailable."""
    fn = getattr(reader, "generation", None)
    if fn is None:
        return None
    try:
        return fn(scope)
    except Exception:
        # A reader that raises here is telling us it cannot answer. Same handling as not having
        # the method: no memo. Never a crash on a read path over a diagnostic.
        return None
