"""Cache whole-document nodes and individual chunk results.

A retry can reuse completed chunks and run them through the current validation
rules. Whole-document cache keys cover content, model, prompt and all processing
stages that can change the resulting nodes. Both caches require workspace routing."""
from __future__ import annotations

import hashlib
import json
from typing import List, Optional

from ..artifacts import KEY_CHARS
from ..keys import experience_workspace_prefix, seg
from ..segment import ClaimUnit
from ..synthesizer import SynthesisResult, SynthesizedClaim
from .render import DOC_RENDER_VERSION, render_document_text
from .segment import DOC_SEGMENTATION_VERSION
from .decode import DOC_FORMATS_VERSION

DOC_IDENTITY_VERSION = "i2"


def _sha256(*parts: str) -> str:
    h = hashlib.sha256()
    for index, part in enumerate(parts):
        if index:
            h.update(b"\0")
        h.update(part.encode("utf-8"))
    return h.hexdigest()


def document_content_key(experience: dict, *, prompt_version: str, model: str,
                         chunk_chars: int, single_call_chars: int = 0, whole_input_tokens: int = 0) -> str:
    """The idempotency key for a whole document's claims.

    Everything that can change the node list is in it: the landed bytes, the prompt, the model,
    and the three versioned stages between them (decode, segmentation, rendering). `chunk_chars`
    is in it too, and it is the non-obvious one -- it changes the CHUNK BOUNDARIES, which changes
    both what each call sees and the chunk index in every node id. An operator raising the chunk
    size must get new claims, not the old ones under new boundaries. `single_call_chars` moves
    them too (a short document is one chunk), so it joins `chunk_chars` when it is on; off, the
    key is exactly what it was before it existed.
    """
    payload = json.dumps(experience, sort_keys=True, default=str, ensure_ascii=False)
    chunking = str(chunk_chars) + (f"/{single_call_chars}" if single_call_chars else "")
    if whole_input_tokens:
        from ..input_budget import INPUT_BUDGET_VERSION
        chunking += f"/whole:{INPUT_BUDGET_VERSION}:{whole_input_tokens}"
    return _sha256(payload, prompt_version, model, DOC_SEGMENTATION_VERSION, DOC_RENDER_VERSION,
                   DOC_FORMATS_VERSION, DOC_IDENTITY_VERSION, chunking)


def document_artifact_name(experience: dict, key: str, *, prompt_version: str, model: str,
                           chunk_chars: int, single_call_chars: int = 0, whole_input_tokens: int = 0) -> Optional[str]:
    """`{workspace}{sid}/wpc-doc-claims-{key}-{prompt_version}-{content_key[:16]}.json`, where
    `{workspace}` is `org/{org}/workspaces/{ws}/` -- or ``None`` when the experience carries no
    routing coordinates (and so is not cached).

    The document key is spelled out beside the hash for the same reason the trajectory name
    spells out its seq range: a human listing the container can see WHICH document an artifact
    belongs to without opening it. The hash is what guarantees distinctness.
    """
    workspace = experience_workspace_prefix(experience)
    if workspace is None:
        return None
    sid = seg(str(experience.get("sid") or "unknown"))
    content_key = document_content_key(experience, prompt_version=prompt_version, model=model,
                                       chunk_chars=chunk_chars, single_call_chars=single_call_chars,
                                       whole_input_tokens=whole_input_tokens)
    return f"{workspace}{sid}/wpc-doc-claims-{key}-{prompt_version}-{content_key[:KEY_CHARS]}.json"


def document_artifact_payload(nodes: List[dict], content_key: str, *, prompt_version: str,
                              model: str, chunk_chars: int, single_call_chars: int = 0, whole_input_tokens: int = 0) -> dict:
    return {
        "content_key": content_key,
        "doc_segmentation_version": DOC_SEGMENTATION_VERSION,
        "doc_render_version": DOC_RENDER_VERSION,
        "doc_formats_version": DOC_FORMATS_VERSION,
        "prompt_version": prompt_version,
        "model": model,
        "granularity": "chunk",
        "chunk_chars": chunk_chars,
        **({"whole_input_tokens": whole_input_tokens} if whole_input_tokens else {}),
        # A short document is one chunk of this size instead (`segment.SINGLE_CALL_CHARS`).
        **({"single_call_chars": single_call_chars} if single_call_chars else {}),
        "nodes": nodes,
        # The verdict the document reached. Only a kept or an all-noise document is
        # saved, so an empty node list carries "noise" -- the marker a reader requires before
        # replaying an empty artifact.
        "claims": "kept" if nodes else "noise",
    }


def document_nodes_from_payload(payload: object, content_key: str) -> Optional[List[dict]]:
    """The cached node list, or `None` for any reason not to trust it. The FULL content key is
    re-checked inside the document, so a 64-bit collision in the name degrades to a miss rather
    than serving another document's claims.

    An EMPTY node list is a hit only when it records the all-noise verdict. One written
    before that verdict existed may be a cached model miss, and replaying it would own the
    document's prefix and retract an earlier revision's nodes on the strength of that miss.
    """
    if not isinstance(payload, dict) or payload.get("content_key") != content_key:
        return None
    nodes = payload.get("nodes")
    if not isinstance(nodes, list):
        return None
    if not nodes and payload.get("claims") != "noise":
        return None
    return list(nodes)


def chunk_content_key(unit: ClaimUnit, *, prompt_version: str, model: str) -> str:
    """The idempotency key for ONE chunk: the exact text the model is shown, plus the prompt and
    the model and decoder version. A format-version bump must invalidate both caches.

    Keyed on the RENDERED text rather than on (document key, chunk index) deliberately. Chunk 3
    of an edited document is not the same chunk as chunk 3 of the previous version, and a
    positional key would serve the old claims for new text. Keying on content means a re-shipped
    document re-pays only for the chunks whose text actually changed.
    """
    return _sha256(render_document_text(unit), prompt_version, model, DOC_SEGMENTATION_VERSION,
                   DOC_RENDER_VERSION, DOC_FORMATS_VERSION)


def chunk_artifact_name(workspace: str, sid: str, key: str, index: int, *, prompt_version: str,
                        content_key: str) -> str:
    """`{workspace}{sid}/wpc-doc-chunk-{key}-{index:04d}-{prompt_version}-{content_key[:16]}.json`,
    ``workspace`` being the document's slash-terminated Workspace prefix (`keys.workspace_prefix`).

    The index is zero-padded so a listing sorts in document order, and it is in the name only
    for that readability -- identity is the content key, which is why a chunk that moves
    position without changing text still hits.
    """
    if not workspace.endswith("/"):
        raise ValueError("a chunk artifact is named under a slash-terminated Workspace prefix")
    return (f"{workspace}{seg(sid)}/wpc-doc-chunk-{key}-{index:04d}-{prompt_version}-"
            f"{content_key[:KEY_CHARS]}.json")


def chunk_payload(result: SynthesisResult, content_key: str) -> dict:
    return {
        "content_key": content_key,
        "claims": [{"text": c.text, "class": c.cls, "source_seqs": list(c.source_seqs)}
                   for c in result.claims],
        "dropped_as_noise": list(result.dropped_as_noise),
        "empty": result.empty,
    }


def chunk_result_from_payload(payload: object, content_key: str) -> Optional[SynthesisResult]:
    """The cached `SynthesisResult`, or `None` on a miss/mismatch/corrupt document.

    `source_seqs` is NOT re-bounded here: it was bounded to this chunk's seqs by
    `model_io._bound_seqs` before it was ever written, and the content key pins the chunk the
    bounding was done against.

    An EMPTY payload is a hit only when it records the all-noise verdict. One written
    before that verdict existed may be a cached model miss, and replaying it would make every
    re-drive of the document lose the same chunk again.

    A legacy claim may carry an `atc_prior`. It is ignored rather than
    treated as a mismatch, so those chunks still hit and are not paid for twice.
    """
    if not isinstance(payload, dict) or payload.get("content_key") != content_key:
        return None
    raw_claims = payload.get("claims")
    if not isinstance(raw_claims, list):
        return None
    if not raw_claims and payload.get("empty") != "noise":
        return None
    claims: List[SynthesizedClaim] = []
    for raw in raw_claims:
        if not isinstance(raw, dict):
            return None
        text = str(raw.get("text") or "").strip()
        if not text:
            return None
        seqs = raw.get("source_seqs")
        claims.append(SynthesizedClaim(
            text=text, cls=str(raw.get("class") or "semantic"),
            source_seqs=[int(s) for s in seqs if isinstance(s, int) and not isinstance(s, bool)]
            if isinstance(seqs, list) else []))
    dropped = payload.get("dropped_as_noise")
    return SynthesisResult(
        claims=claims,
        dropped_as_noise=[int(s) for s in dropped
                          if isinstance(s, int) and not isinstance(s, bool)]
        if isinstance(dropped, list) else [],
        empty=None if claims else "noise")
