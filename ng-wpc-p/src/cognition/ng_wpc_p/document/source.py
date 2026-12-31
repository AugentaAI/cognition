"""Read an uploaded document by reference and verify its size and SHA-256.

Build the key from routing coordinates and the content hash. Ignore any
caller-specified path. An invalid reference raises ValueError. A transient
failure reading the store raises DocumentSourceUnavailable."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol, runtime_checkable

from ..keys import workspace_prefix

SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


class DocumentSourceUnavailable(RuntimeError):
    """The documents store could not be read. Retryable; never a verdict on the document."""


@runtime_checkable
class DocumentBlobs(Protocol):
    def read(self, key: str) -> Optional[bytes]:
        """The bytes at ``key``, ``None`` when absent, or `DocumentSourceUnavailable`."""
        ...


def document_object_key(org: str, workspace: str, sha256: str) -> str:
    """The documents-store key for one uploaded file's bytes. Raises ``ValueError`` on an empty
    coordinate or anything but a lowercase hex sha256 -- the hash is the only part a producer
    chose."""
    if not org or not workspace:
        raise ValueError("a document reference needs its organization and Workspace")
    if not isinstance(sha256, str) or not SHA256_HEX.fullmatch(sha256):
        raise ValueError("a document reference's sha256 must be 64 lowercase hex characters")
    # The Workspace's prefix (`keys.workspace_prefix`, slash-terminated) plus the hash: the one
    # spelling of `org/{seg(org)}/workspaces/{seg(ws)}/` every Workspace-keyed container shares.
    return workspace_prefix(org, workspace) + sha256


def document_reference(data: Any) -> Optional[Any]:
    """``data.object`` when the payload is a reference, else ``None``. Whatever its shape: a
    malformed reference is still a reference, and `read_reference` is what refuses it."""
    if isinstance(data, dict) and "object" in data:
        return data["object"]
    return None


def read_reference(experience: dict, reference: Any, blobs: Optional[DocumentBlobs]) -> bytes:
    """The verified bytes a reference names. See the module docstring for the two failure
    classes. Never reads a key out of ``data``."""
    if not isinstance(reference, dict):
        raise ValueError("data.object must be an object carrying sha256 and size")
    sha256, size = reference.get("sha256"), reference.get("size")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ValueError("data.object.size must be a non-negative integer")
    routing = experience.get("routing")
    routing = routing if isinstance(routing, dict) else {}
    org, workspace = routing.get("orgId"), routing.get("workspaceId")
    # NOT `envelope.scope_of`, which falls back to `ws-default` for a missing Workspace: a
    # reference with no Workspace has no key, and inventing one is how a read crosses tenants.
    if not isinstance(org, str) or not isinstance(workspace, str):
        raise ValueError("a document reference needs its routing's organization and Workspace")
    key = document_object_key(org, workspace, sha256)
    if blobs is None:
        raise DocumentSourceUnavailable(
            "this processor has no documents store configured")
    body = blobs.read(key)
    if body is None:
        raise ValueError("the referenced document is not in the documents store")
    if len(body) != size:
        raise ValueError(f"the stored document is {len(body)} bytes, not the {size} referenced")
    if hashlib.sha256(body).hexdigest() != sha256:
        raise ValueError("the stored document's sha256 does not match its reference")
    return body


@dataclass
class LocalDocumentBlobs:
    """A directory standing in for the documents store: ``{root}/{key}``. Tests and a
    single-machine run, the same layout the `fs` binding writes."""

    root: Path

    def __post_init__(self) -> None:
        self.root = Path(self.root)

    def read(self, key: str) -> Optional[bytes]:
        path = self.root / key
        try:
            return path.read_bytes() if path.is_file() else None
        except OSError as exc:
            raise DocumentSourceUnavailable(f"documents directory unreadable: {exc}") from exc


@dataclass
class ObjectDocumentBlobs:
    """Read document bytes using a caller-supplied object store."""

    store: "object"

    def read(self, key: str) -> Optional[bytes]:
        try:
            return self.store.get_bytes(key)
        except Exception as exc:  # noqa: BLE001 - every failure to ASK is the same retryable one
            raise DocumentSourceUnavailable(f"documents store unavailable: {exc}") from exc
