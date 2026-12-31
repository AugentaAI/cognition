"""Bounded cleanup of one workspace's claims cache."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def check_erase_prefix(prefix: str) -> None:
    """Only accept a complete workspace prefix, including its final separator."""
    segment = r"(?:[A-Za-z0-9_-]|~[0-9a-f]{1,6}~)+"
    if not isinstance(prefix, str) or not re.fullmatch(f"org/{segment}/workspaces/{segment}/", prefix):
        raise ValueError("expected a complete workspace prefix")


@dataclass
class LocalArtifactEraser:
    root: Path

    def erase_prefix(self, prefix: str, *, deadline: float) -> tuple[int, bool]:
        check_erase_prefix(prefix)
        folder = self.root
        for part in Path(prefix).parts:
            folder = folder / part
            if folder.is_symlink():
                raise ValueError("cannot erase through a symbolic link")
        if not folder.exists():
            return 0, True

        deleted = 0
        for directory, _, files in folder.walk(top_down=False, on_error=_raise):
            for name in files:
                (directory / name).unlink()
                deleted += 1
                if time.monotonic() >= deadline:
                    return deleted, False
            directory.rmdir()
        return deleted, True


def _raise(error: OSError) -> None:
    raise error


@dataclass
class ObjectArtifactEraser:
    store: Any

    def erase_prefix(self, prefix: str, *, deadline: float) -> tuple[int, bool]:
        check_erase_prefix(prefix)
        deleted = 0
        while True:
            # Re-list the first page after deleting it. Some stores cap enumeration.
            page = self.store.list(prefix, limit=200)
            if not page.keys:
                return deleted, not (page.truncated or page.cursor)
            if any(not key.startswith(prefix) for key in page.keys):
                raise ValueError("store returned an object outside the prefix")
            for key in page.keys:
                self.store.delete(key)
                deleted += 1
                if time.monotonic() >= deadline:
                    return deleted, False
