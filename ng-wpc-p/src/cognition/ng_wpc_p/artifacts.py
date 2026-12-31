"""Cache validated claims for replay by experience, model and prompt version.

The filesystem and object adapters share names and verify the full content key
on load. A missing routing snapshot disables caching. Keeping the cache separate
from its inputs prevents new artifacts from being treated as source material.
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Protocol, Tuple, runtime_checkable

from .erasure import check_erase_prefix, LocalArtifactEraser, ObjectArtifactEraser
from .keys import experience_workspace_prefix, seg
from .segment import is_finite_seq
from . import segment, turn_render


DEFAULT_ARTIFACT_CONTAINER = "wpc-claims"


def resolve_artifact_container(name: Optional[str], *, experiences_container: str = "experiences") -> str:
    container = (name or "").strip() or DEFAULT_ARTIFACT_CONTAINER
    if container == experiences_container:
        raise ValueError("claims must be stored separately from the EXPERIENCES container")
    return container


def _warn(message: str) -> None:
    print(f"[ng-wpc-p] {message}", file=sys.stderr, flush=True)


def _uncached(name: Optional[str]) -> bool:
    """True, with a warning, when there is no Workspace to name the artifact under."""
    if name is None:
        _warn("claims artifact not cached: the experience carries no routing coordinates "
              "(routing.orgId / routing.workspaceId), and the cache keys only under a Workspace")
        return True
    return False


def experience_seq_range(experience: dict) -> Tuple[int, int]:
    """`(min_seq, max_seq)` over the experience's `events[].seq` -- mirrors the landed blob's
    own naming convention (`experience-{minSeq}-{maxSeq}.json`) so an artifact's filename
    lines up with the experience it was synthesized from. `(0, 0)` when no event carries a
    usable seq (defensive; the validator requires a non-empty `events` for trajectories,
    but this module must not raise on a malformed input). Uses the SAME seq predicate as unit
    segmentation -- a float seq must not put the artifact filename at `0-0` while the node ids
    it contains say otherwise."""
    events = experience.get("events") if isinstance(experience, dict) else None
    seqs = [int(e["seq"]) for e in (events or [])
            if isinstance(e, dict) and is_finite_seq(e.get("seq"))]
    return (min(seqs), max(seqs)) if seqs else (0, 0)


def content_key(experience: dict, *, prompt_version: str, model: str, granularity: str = "unit") -> str:
    """`sha256(experience + prompt + model + segmentation + granularity + turn renderer)` -- the idempotency key.
    The experience is serialized with sorted keys so key stability does not depend on dict
    insertion order (redelivery of the same landed blob must hash identically)."""
    payload = json.dumps(experience, sort_keys=True, default=str, ensure_ascii=False)
    h = hashlib.sha256()
    h.update(payload.encode("utf-8"))
    h.update(b"\0")
    h.update(prompt_version.encode("utf-8"))
    h.update(b"\0")
    h.update(model.encode("utf-8"))
    h.update(b"\0")
    h.update(segment.SEGMENTATION_VERSION.encode("utf-8"))
    h.update(b"\0")
    h.update(granularity.encode("utf-8"))
    if granularity == "turn" or granularity.startswith("turn:"):
        h.update(b"\0")
        h.update(turn_render.TURN_RENDER_VERSION.encode("utf-8"))
    return h.hexdigest()


@runtime_checkable
class ArtifactStore(Protocol):
    def load(self, experience: dict, *, prompt_version: str, model: str, granularity: str = "unit") -> Optional[List[dict]]:
        """The cached node list on an exact-key hit, else `None` (a miss -- caller
        re-synthesizes)."""
        ...

    def save(self, experience: dict, nodes: List[dict], *, prompt_version: str, model: str, granularity: str = "unit") -> None:
        ...

    def load_payload(self, name: str) -> Optional[dict]:
        """The raw document stored under `name`, or `None` for a miss, a read error, or corrupt
        JSON -- never a raise, the same posture as `load`.

        `load`/`save` key an artifact off an EXPERIENCE. The document path also caches
        per CHUNK, whose identity is a rendered chunk rather than an envelope, so it needs to
        address a name directly and interpret the body itself. Adding the two verbs here rather
        than growing a second store protocol keeps one adapter per backend: the caller that
        holds a store for whole-document artifacts is the same one that holds it for chunks.
        """
        ...

    def save_payload(self, name: str, payload: dict) -> None:
        ...

    def erase_prefix(self, prefix: str, *, deadline: float) -> Tuple[int, bool]:
        """Delete every artifact under ``prefix`` -- one Workspace's, `keys.workspace_prefix` --
        until ``deadline`` (a `time.monotonic()` instant): ``(deleted this call, done)``. Done
        means the prefix lists EMPTY and the listing was not truncated. One deletion always
        happens before the deadline is asked, so a caller with a tiny budget still progresses.
        Refuses a prefix that is not slash-terminated (`check_erase_prefix`)."""
        ...


#: Chars of the content key that ride in the artifact filename. 16 hex chars = 64 bits, the
#: same truncation the landed-blob convention already uses for its no-events name
#: (`experience-{sha256(data)[:16]}.json`).
KEY_CHARS = 16


def artifact_name(experience: dict, *, prompt_version: str, model: str,
                  granularity: str = "unit") -> Optional[str]:
    """`{workspace}{sid}/wpc-claims-{minSeq}-{maxSeq}-{prompt_version}-{key[:16]}.json`, where
    `{workspace}` is `org/{org}/workspaces/{ws}/` (each id `seg`-escaped) -- the store-relative
    path, shared by every adapter so a local artifact and its blob twin agree on identity.
    ``None`` when the experience carries no routing coordinates: such an experience is not
    cached (see the module docstring)."""
    workspace = experience_workspace_prefix(experience)
    if workspace is None:
        return None
    sid = seg(str(experience.get("sid") or "unknown"))
    lo, hi = experience_seq_range(experience)
    key = content_key(experience, prompt_version=prompt_version, model=model, granularity=granularity)
    return f"{workspace}{sid}/wpc-claims-{lo}-{hi}-{prompt_version}-{key[:KEY_CHARS]}.json"


def artifact_payload(experience: dict, nodes: List[dict], *, prompt_version: str,
                     model: str, granularity: str = "unit") -> dict:
    return {
        "content_key": content_key(experience, prompt_version=prompt_version, model=model, granularity=granularity),
        "segmentation_version": segment.SEGMENTATION_VERSION,
        "prompt_version": prompt_version,
        "model": model,
        "granularity": granularity,
        "turn_render_version": (turn_render.TURN_RENDER_VERSION
                               if granularity == "turn" or granularity.startswith("turn:") else None),
        "nodes": nodes,
    }


def nodes_from_payload(payload: object, experience: dict, *, prompt_version: str,
                       model: str, granularity: str = "unit") -> Optional[List[dict]]:
    """The node list from a loaded artifact, or `None` for ANY reason not to trust it.

    Shared by every adapter deliberately: the full `content_key` is stored inside the document
    and re-checked here, so a 64-bit truncation collision in the *name* degrades to a cache miss
    rather than serving another experience's claims. That check is the store's one correctness
    property -- duplicating it per adapter is how one of them eventually loses it.
    """
    if not isinstance(payload, dict):
        return None
    expected = content_key(experience, prompt_version=prompt_version, model=model, granularity=granularity)
    if payload.get("content_key") != expected:
        return None                         # stale / mismatched -- re-synthesize, don't misserve
    nodes = payload.get("nodes")
    return list(nodes) if isinstance(nodes, list) else None


@dataclass
class LocalArtifactStore(LocalArtifactEraser):
    """File-backed cache with paths relative to the configured root directory."""

    def path_for(self, experience: dict, *, prompt_version: str, model: str,
                 granularity: str = "unit") -> Optional[Path]:
        name = artifact_name(experience, prompt_version=prompt_version, model=model,
                             granularity=granularity)
        return None if name is None else self.root / name

    def load(self, experience: dict, *, prompt_version: str, model: str, granularity: str = "unit") -> Optional[List[dict]]:
        path = self.path_for(experience, prompt_version=prompt_version, model=model, granularity=granularity)
        if path is None or not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None                     # a corrupt artifact is a miss, never a crash
        return nodes_from_payload(payload, experience, prompt_version=prompt_version, model=model, granularity=granularity)

    def save(self, experience: dict, nodes: List[dict], *, prompt_version: str, model: str, granularity: str = "unit") -> None:
        path = self.path_for(experience, prompt_version=prompt_version, model=model, granularity=granularity)
        if _uncached(None if path is None else str(path)):
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = artifact_payload(experience, nodes, prompt_version=prompt_version, model=model, granularity=granularity)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
                        encoding="utf-8")

    def load_payload(self, name: str) -> Optional[dict]:
        path = self.root / name
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None                     # a corrupt artifact is a miss, never a crash
        return payload if isinstance(payload, dict) else None

    def save_payload(self, name: str, payload: dict) -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
                        encoding="utf-8")


@dataclass
class ObjectArtifactStore(ObjectArtifactEraser):
    """Object cache backed by a caller-supplied store with get, put, list and delete."""

    def load(self, experience: dict, *, prompt_version: str, model: str, granularity: str = "unit") -> Optional[List[dict]]:
        name = artifact_name(experience, prompt_version=prompt_version, model=model, granularity=granularity)
        if name is None:
            return None
        try:
            raw = self.store.get(name)
            if raw is None:
                return None
            payload = json.loads(raw)
        except Exception:
            # A miss, a transient read error, and a corrupt document all mean the same thing to
            # the caller: re-synthesize. Never raise -- the artifact store is a cache in front of
            # the LLM, so a broken cache must degrade to a paid call, never sink the sweep.
            return None
        return nodes_from_payload(payload, experience, prompt_version=prompt_version, model=model, granularity=granularity)

    def save(self, experience: dict, nodes: List[dict], *, prompt_version: str, model: str, granularity: str = "unit") -> None:
        name = artifact_name(experience, prompt_version=prompt_version, model=model, granularity=granularity)
        if _uncached(name):
            return
        payload = artifact_payload(experience, nodes, prompt_version=prompt_version, model=model, granularity=granularity)
        body = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
        # Overwrite is safe BECAUSE the content key is in the name: the same name can only ever
        # be produced by the same (landed bytes, prompt_version, model) triple, so a rewrite is
        # byte-identical. It is also necessary -- at-least-once redelivery re-saves.
        self.store.put(name, body, content_type="application/json")

    def load_payload(self, name: str) -> Optional[dict]:
        try:
            raw = self.store.get(name)
            if raw is None:
                return None
            payload = json.loads(raw)
        except Exception:
            return None                     # a cache, never a reason to sink the caller
        return payload if isinstance(payload, dict) else None

    def save_payload(self, name: str, payload: dict) -> None:
        body = json.dumps(payload, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
        self.store.put(name, body, content_type="application/json")
