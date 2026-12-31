"""Decode and segment a document, then synthesize and validate its claims.

Chunk boundaries may change between revisions. All nodes for a document share
one prefix, so callers can retract stale claims even if the document shrinks.
Parts have distinct subprefixes. DocumentResult.stale_node_ids protects sibling
parts. Per-chunk caching allows a retry to reuse the completed work."""
from __future__ import annotations

import re
import copy
import sys
import threading
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Callable, ContextManager, Dict, List, Optional, Protocol

from ..artifacts import ArtifactStore
from ..core import WpcConfig, WpcResult, assemble_node, attribution_of
from ..keys import experience_workspace_prefix
from ..prompts import DEFAULT_DOCUMENT_PROMPT_VERSION
from ..segment import ClaimUnit
from ..synthesizer import (SynthesisError, SynthesisLimiter, SynthesizedClaim, Synthesizer,
                           SynthesisResult, unit_frame)
from ..parallel import check_cancelled, ordered_parallel
from ..telemetry import extraction_formation
from ..validate import LintWarning, validate_nodes
from .artifacts import (chunk_artifact_name, chunk_content_key, chunk_payload,
                        chunk_result_from_payload, document_artifact_name,
                        document_artifact_payload, document_content_key,
                        document_nodes_from_payload)
from .decode import DecodedDocument, STATUS_NO_TEXT, STATUS_OK, decode_document
from .identity import DocumentIdentity, document_identity, document_prefix
from .payload import DocumentPayload, read_document_payload
from .source import DocumentBlobs, document_reference, read_reference

#: The `decode` verdict of a tombstone: nothing was read, because the producer said the document
#: is gone. Every node it owned is retracted; no model is called.
DECODE_DELETED = "deleted"
from .render import render_document_text
from .segment import DEFAULT_CHUNK_CHARS, DEFAULT_CONCURRENCY, segment_text, subdivide_chunk

#: Nouns a claim about a document may name without inventing anything -- the document path's
#: counterpart to `core._actor_vocabulary`. The grounding gate is lexical, and the doc-v1 prompt
#: REQUIRES a claim to name its subject ("the document", "the author"), so without these the
#: gate would reject the very words the prompt demands. Same standard as the trajectory side:
#: these come from the envelope's own structure, not from the claim.
_DOCUMENT_VOCABULARY = ("document", "author", "page", "para", "paragraph", "section", "file")

_WORDS = re.compile(r"[^A-Za-z0-9]+")

ProgressFn = Callable[[str, int, int], None]

DOCUMENT_ARTIFACT_MAX_NODES = 2000


class DocumentLimiter(SynthesisLimiter, Protocol):
    """Caller-supplied limits on concurrent decodes and synthesis calls."""

    def decoding(self) -> ContextManager[None]: ...


def _warn(message: str) -> None:
    print(f"[ng-wpc-p document] {message}", file=sys.stderr)


@dataclass(frozen=True)
class DocumentOptions:
    """Chunking, input budget and concurrency parameters for document processing."""

    chunk_chars: int = DEFAULT_CHUNK_CHARS
    concurrency: int = DEFAULT_CONCURRENCY
    #: A document this short stays one call (`segment.SINGLE_CALL_CHARS`); 0 is off. In the
    #: artifact key with `chunk_chars`, because it moves chunk boundaries the same way.
    single_call_chars: int = 0
    #: Whole rendered document prompt budget, after reserving model output. 0 keeps
    #: explicit chunking. Estimated with headroom by `segment_text`, and in cache keys.
    whole_input_tokens: int = 0


@dataclass
class DocumentInfo:
    """Document identity, decoding status, sizes and claim counts."""

    key: str
    decode: str
    format: Optional[str] = None
    modality: str = "doc"
    paragraphs: int = 0
    chunks: int = 0
    pages: Optional[int] = None
    part: Optional[int] = None
    parts: Optional[int] = None
    revision: Optional[str] = None
    captured_at: Optional[str] = None
    deleted: bool = False
    applied: Optional[bool] = None
    #: What synthesis made of a READABLE document, so an empty one is never just a
    #: `decode: ok` with zero nodes. `kept`: at least one node passed validation. `rejected`:
    #: the model claimed something and validation refused all of it (`claims.rejected` says
    #: why). `unexplained`: no node, and some chunk's final answer was empty without
    #: accounting for its paragraphs -- see `unexplained_chunks`. `noise`: no node, and every
    #: chunk's final answer, after the synthesizer's resamples, was the prompt's "nothing worth
    #: keeping" shape. `None` when nothing was synthesized (unreadable, tombstone, superseded,
    #: conflict).
    claims: Optional[str] = None
    #: Chunks whose final answer was empty and NOT the prompt's all-noise shape, or came from a
    #: backend that cannot say. Non-zero next to `kept` means part of the document was lost.
    unexplained_chunks: int = 0

    def as_dict(self) -> dict:
        return {"key": self.key, "decode": self.decode, "format": self.format,
                "modality": self.modality, "paragraphs": self.paragraphs, "chunks": self.chunks,
                "pages": self.pages, "part": self.part,
                "parts": self.parts, "revision": self.revision,
                "captured_at": self.captured_at, "deleted": self.deleted,
                "applied": self.applied, "claims": self.claims,
                "unexplained_chunks": self.unexplained_chunks}


def document_info(identity: DocumentIdentity, decode: str, **fields) -> DocumentInfo:
    """A `DocumentInfo` carrying the identity's coordinates."""
    return DocumentInfo(key=identity.key, decode=decode,
                        part=identity.part if identity.split else None,
                        parts=identity.parts if identity.split else None,
                        revision=identity.revision, captured_at=identity.order,
                        deleted=identity.deleted, **fields)


@dataclass
class DocumentResult(WpcResult):
    """A claim result with document metadata and a separate chunk count."""

    units: int = 0
    document: Optional[DocumentInfo] = None
    identity: Optional[DocumentIdentity] = None

    @property
    def keep_prefixes(self) -> List[str]:
        """The live sibling parts this write must spare. DERIVED from the identity rather than
        stored, so every return path -- the artifact-cache hit included -- carries it."""
        return self.identity.sibling_prefixes if self.identity is not None else []

    def stale_node_ids(self, stored_node_ids: List[str]) -> List[str]:
        keep = tuple(self.keep_prefixes)
        stale = super().stale_node_ids(stored_node_ids)
        return [nid for nid in stale if not (keep and nid.startswith(keep))]


def document_timestamp(payload: DocumentPayload, experience: dict) -> str:
    """Use the document timestamp or fall back to receivedAt. Every node needs one."""
    if payload.ts:
        return str(payload.ts)
    received = experience.get("receivedAt")
    if not received:
        raise ValueError("document has no 'data.ts' and the experience carries no 'receivedAt' "
                         "fallback -- a node cannot be written without a timestamp")
    return str(received)


def _document_vocabulary(src: str, key: str, payload: DocumentPayload,
                         decoded: DecodedDocument) -> List[str]:
    vocab = set(_DOCUMENT_VOCABULARY)
    for source in (src, key, payload.filename or "", payload.path or "",
                   payload.display_name or "", decoded.format or ""):
        vocab |= {t.lower() for t in _WORDS.split(source or "") if len(t) > 1}
    return sorted(vocab)


def build_document_node(claim: SynthesizedClaim, unit: ClaimUnit, k: int, *, src: str, sid: str,
                        prefix: str, chunk_index: int, cfg: WpcConfig, attribution: Dict,
                        contributor: Optional[str], timestamp: str, document: DocumentInfo,
                        backend: str = "unknown") -> dict:
    """One node from one claim about one chunk. `{prefix}{chunk_index}#{k}` mirrors the
    trajectory's `{unit_prefix}{k}`: the chunk index takes the place of the seq range, and `#`
    still separates the claim ordinal within its unit."""
    cited = [s for s in claim.source_seqs if s in set(unit.seqs)]
    pages = sorted({int(e["page"]) for e in unit.events
                    if e.get("page") is not None and e.get("seq") in set(cited or unit.seqs)})
    meta_document = {"key": document.key, "format": document.format,
                     "chunk": chunk_index,
                     "paragraphs": [unit.min_seq, unit.max_seq]}
    if pages:
        meta_document["page"] = pages[0]
    if document.pages is not None:
        meta_document["pages"] = document.pages
    # Node IDs remain stable across document revisions.
    if document.part is not None:
        meta_document["part"] = document.part

    return assemble_node(
        claim, node_id=f"{prefix}{chunk_index}#{k}", structural=unit_frame(unit),
        timestamp=timestamp, cfg=cfg, attribution=attribution, contributor=contributor,
        # A document has no run to resolve. "" is what `TrajectoryTelemetry` reads as absent,
        # which makes the terminal-state kernel neutral rather than wrong.
        terminal_state="",
        metadata_extra={"src": src, "sid": sid, "unit_kind": "document",
                        "document": meta_document},
        backend=backend, granularity="chunk")


#: `_synthesize_chunk`'s answer for a chunk its cache says to split: it hit the output ceiling
#: before, so a retry or re-ship goes straight to its cached halves instead of re-paying the
#: parent's full-ceiling attempts. The marker sits under the chunk's own artifact name, and a
#: reader that predates it sees a payload with no claims list: a miss, never a wrong answer.
SPLIT_CHUNK = object()


def _chunk_store(unit: ClaimUnit, index: int, *, synthesizer: Synthesizer, cfg: WpcConfig,
                 artifact_store: Optional[ArtifactStore], workspace: Optional[str], sid: str,
                 key: str) -> tuple:
    """`(store, name, content_key)` for one chunk's cached answer; `store` is None when the
    chunk is not cached at all."""
    # An undeclared custom renderer carries its ACTUAL evidence on the live
    # result. Chunk artifacts omit that request-local text, so do not read or
    # write those artifacts unless replay can independently attest the answer.
    if getattr(synthesizer, "cacheable_synthesis_result", True) is False:
        artifact_store = None
    content_key = chunk_content_key(unit, prompt_version=cfg.prompt_version, model=cfg.model)
    # `process_document` drops the store when the document has no Workspace to name it under.
    name = (chunk_artifact_name(workspace, sid, key, index, prompt_version=cfg.prompt_version,
                                content_key=content_key) if workspace is not None else None)
    return (artifact_store if name is not None else None), name, content_key


def _synthesize_chunk(unit: ClaimUnit, index: int, *, synthesizer: Synthesizer, cfg: WpcConfig,
                      artifact_store: Optional[ArtifactStore], workspace: Optional[str], sid: str,
                      key: str, limiter: Optional[DocumentLimiter] = None,
                      cancelled: Optional[Callable[[], bool]] = None,
                      may_split: bool = False) -> SynthesisResult:
    check_cancelled(cancelled)
    artifact_store, name, content_key = _chunk_store(
        unit, index, synthesizer=synthesizer, cfg=cfg, artifact_store=artifact_store,
        workspace=workspace, sid=sid, key=key)
    if artifact_store is not None:
        payload = artifact_store.load_payload(name)
        if (may_split and isinstance(payload, dict) and payload.get("split") is True
                and payload.get("content_key") == content_key):
            return SPLIT_CHUNK
        cached = chunk_result_from_payload(payload, content_key)
        if cached is not None:
            return cached
    # Only the model call takes the limiter: a cache hit costs nothing it bounds.
    with limiter.model_call() if limiter is not None else nullcontext():
        check_cancelled(cancelled)
        result = synthesizer.synthesize(unit, ())
    check_cancelled(cancelled)
    # An empty answer is cached only when it is the prompt's own all-noise verdict. Any
    # other empty one may be a model miss, and a cached miss would be replayed on every re-drive.
    if artifact_store is not None and name is not None and (result.claims
                                                             or result.empty == "noise"):
        # A cache, never a reason to sink the call it caches: a failed save loses only the
        # resume point for this chunk, while raising would throw away an answer already paid for
        # and fail the document over it.
        try:
            artifact_store.save_payload(name, chunk_payload(result, content_key))
        except Exception as e:
            _warn(f"chunk {index} artifact not saved: {type(e).__name__}")
    return result


def _record_split(unit: ClaimUnit, index: int, **where) -> None:
    """Mark `unit` as one to split (see `SPLIT_CHUNK`). Best-effort like a chunk's own artifact:
    a lost marker costs only the parent's attempts on the next retry."""
    artifact_store, name, content_key = _chunk_store(unit, index, **where)
    if artifact_store is None:
        return
    try:
        artifact_store.save_payload(name, {"content_key": content_key, "split": True})
    except Exception as e:
        _warn(f"chunk {index} split marker not saved: {type(e).__name__}")


def _claims_verdict(results: List[SynthesisResult], accepted: int) -> tuple:
    """`(DocumentInfo.claims, unexplained_chunks)` for a synthesized document."""
    unexplained = sum(1 for r in results if not r.claims and r.empty != "noise")
    if accepted:
        return "kept", unexplained
    if any(r.claims for r in results):
        return "rejected", unexplained
    return ("unexplained" if unexplained else "noise"), unexplained


def process_document(experience: dict, *, synthesizer: Synthesizer,
                     cfg: Optional[WpcConfig] = None,
                     artifact_store: Optional[ArtifactStore] = None,
                     options: Optional[DocumentOptions] = None,
                     document_blobs: Optional[DocumentBlobs] = None,
                     progress: Optional[ProgressFn] = None,
                     limiter: Optional[DocumentLimiter] = None,
                     on_batch: Optional[Callable[[int, List[dict]], None]] = None,
                     cancelled: Optional[Callable[[], bool]] = None, executor=None) -> DocumentResult:
    """The full document pipeline. Raises `ValueError` on a duplicate `node_id` (a producer
    bug, mirroring the trajectory core's own invariant) or a document with no usable timestamp;
    lets a synthesizer's exception propagate, which is what makes a document all-or-nothing.

    ``progress`` and ``limiter`` are a background job's hooks: how far this document
    has got, and the process-wide bounds on decodes and model calls. Neither changes the answer.

    ``document_blobs`` reads an uploaded document's bytes when ``data`` is a reference
    (`source.py`). A store that cannot be asked raises `DocumentSourceUnavailable`,
    which is NOT a ``ValueError`` and so is never recorded as ``unreadable`` here.
    """
    cfg = cfg or WpcConfig(prompt_version=DEFAULT_DOCUMENT_PROMPT_VERSION, processor_name="doc-wpc-p")
    check_cancelled(cancelled)
    options = options or DocumentOptions()
    report: ProgressFn = progress or (lambda phase, done, total: None)

    identity = document_identity(experience)
    src, sid, key = identity.src, identity.sid, identity.key
    attribution, contributor = attribution_of(experience)
    # Every artifact of this document -- the whole-document one and each chunk's -- is named under
    # its Workspace. With no routing coordinates there is nowhere to name them, so the
    # document runs uncached rather than under a key no Workspace owns.
    workspace = experience_workspace_prefix(experience)
    if artifact_store is not None and workspace is None:
        _warn("document artifacts not cached: the experience carries no routing coordinates")
        artifact_store = None

    data = experience.get("data")
    # `owned` is what a write scans and retracts under; `prefix` is where THIS experience's nodes
    # are named. The same string for a document without a `documentId`; for a split one, the
    # part prefix inside a wider owned space (see `identity.py`).
    owned_prefix, prefix = identity.owned_prefix, identity.node_prefix

    if identity.deleted:
        # A TOMBSTONE is the producer asserting the document is gone -- unlike an undecodable
        # payload, which only says these bytes could not be read. So it owns the space, emits
        # nothing, and every stored node of the document is retracted. Nothing is decoded and no
        # model is called: there is nothing to claim.
        return DocumentResult(owned_unit_prefixes=[owned_prefix], identity=identity,
                              document=document_info(identity, DECODE_DELETED))

    report("reading", 0, 0)
    with limiter.decoding() if limiter is not None else nullcontext():
        check_cancelled(cancelled)
        try:
            reference = document_reference(data)
            blob = None if reference is None else read_reference(experience, reference, document_blobs)
            payload = read_document_payload(data, blob=blob)
        except ValueError as exc:
            return DocumentResult(
                owned_unit_prefixes=[], identity=identity,
                warnings=[LintWarning(node_id=prefix, message=f"unreadable: {exc}")],
                document=document_info(identity, "unreadable"))
        decoded = getattr(limiter, "decode", decode_document)(payload)
        if decoded.ok:
            timestamp = document_timestamp(payload, experience)
            paragraphs, units = segment_text(decoded.text, pages=decoded.pages,
                                             chunk_chars=options.chunk_chars, ts=timestamp,
                                             single_call_chars=options.single_call_chars,
                                             whole_input_tokens=options.whole_input_tokens,
                                             prompt_version=cfg.prompt_version,
                                             modality=decoded.modality,
                                             document=payload.display_name or key)

    page_count = len(decoded.pages) if decoded.pages is not None else None
    if not decoded.ok:
        warning = LintWarning(node_id=prefix,
                              message=f"{decoded.status}: {decoded.detail or ''}".strip(": "))
        info = document_info(identity, decoded.status, format=decoded.format,
                             modality=decoded.modality, pages=page_count)
        if (decoded.status == STATUS_NO_TEXT and identity.split and payload.text is not None):
            # An EMPTIED file: the producer shipped its identity with empty text, which is a
            # revision that says "nothing here any more" -- the same fact a tombstone states, so
            # it owns the space and what the previous revision claimed goes.
            return DocumentResult(owned_unit_prefixes=[owned_prefix], identity=identity,
                                  warnings=[warning], document=info)
        # NOT an owned prefix. We could not read these bytes, so we do not know that the nodes a
        # previous, readable version of this document produced are stale -- and retracting them
        # on the strength of a decode failure would delete good memory because a producer
        # shipped one bad revision.
        return DocumentResult(owned_unit_prefixes=[], identity=identity, warnings=[warning],
                              document=info)

    info = document_info(identity, STATUS_OK, format=decoded.format,
                         modality=decoded.modality, paragraphs=len(paragraphs),
                         chunks=len(units), pages=page_count)
    warnings: List[LintWarning] = []

    # A decoded document owns its prefix even when it yields nothing -- unlike an undecodable
    # one. Zero paragraphs here means the document genuinely holds no claimable text, so the
    # nodes an earlier version produced ARE stale and must go. Same reasoning as the trajectory
    # path's zero-claim unit.
    owned = [owned_prefix]

    content_key = document_content_key(experience, prompt_version=cfg.prompt_version,
                                       model=cfg.model, chunk_chars=options.chunk_chars,
                                       single_call_chars=options.single_call_chars,
                                       whole_input_tokens=options.whole_input_tokens)
    if artifact_store is not None:
        name = document_artifact_name(experience, key, prompt_version=cfg.prompt_version,
                                      model=cfg.model, chunk_chars=options.chunk_chars,
                                      single_call_chars=options.single_call_chars,
                                       whole_input_tokens=options.whole_input_tokens)
        cached = document_nodes_from_payload(artifact_store.load_payload(name), content_key)
        if cached is not None:
            # Only a kept or an all-noise document is ever cached (see below).
            info.claims = "kept" if cached else "noise"
            check_cancelled(cancelled)
            if on_batch is not None:
                on_batch(0, copy.deepcopy(list(cached)))
            return DocumentResult(nodes=list(cached), from_cache=True, owned_unit_prefixes=owned,
                                  warnings=warnings, units=len(units), document=info,
                                  identity=identity)

    # Bounded fan-out. The synthesizers hold no per-call state and the artifact adapters write
    # distinct names, so chunks are independent; ordering is restored by the index, never by
    # completion, so the node ids a document produces do not depend on which call finished
    # first. The first exception cancels what has not started and propagates: one failed chunk
    # fails the document (see the module docstring on why partial + one prefix deletes memory).
    finished = [0]
    finished_lock = threading.Lock()

    window = getattr(synthesizer, "source_text", None)

    where = dict(synthesizer=synthesizer, cfg=cfg, artifact_store=artifact_store,
                 workspace=workspace, sid=sid, key=key)

    def recover(children, i: int, depth: int):
        with getattr(limiter, "splitting", nullcontext)():
            leaves = []
            for child in children:
                check_cancelled(cancelled)
                leaves.extend(synthesize(child, i, depth + 1))
            return leaves

    def synthesize(unit: ClaimUnit, i: int, depth: int = 0, may_split: bool = True):
        try:
            with extraction_formation("document" if len(units) == 1 and depth == 0 else "chunk"):
                result = _synthesize_chunk(unit, i, **where, limiter=limiter, cancelled=cancelled,
                                           may_split=may_split and depth < 2)
        except SynthesisError as failure:
            # The backend has already exhausted its repair budget. Change source
            # granularity only for an explicit output ceiling, at most twice:
            # seven synthesis invocations per original chunk, each independently
            # bounded by the backend. Transport/parse failures still propagate.
            children = (subdivide_chunk(unit)
                        if failure.code == "output_token_ceiling" and depth < 2 else None)
            if children is None:
                raise
            # Before the children, so a retry after a failing child skips this parent too.
            _record_split(unit, i, **where)
            return recover(children, i, depth)
        if result is SPLIT_CHUNK:
            children = subdivide_chunk(unit)
            if children is None:
                return synthesize(unit, i, depth, may_split=False)
            return recover(children, i, depth)
        source = (result.attestation_text if result.attestation_text is not None
                  else window(unit) if callable(window) else render_document_text(unit))
        return [(unit, result, source)]

    def chunk(unit: ClaimUnit, i: int):
        leaves = synthesize(unit, i)
        with finished_lock:
            finished[0] += 1
            report("synthesizing", finished[0], len(units))
        return leaves

    report("synthesizing", 0, len(units))
    built: List[dict] = []
    source_texts: Dict[str, str] = {}
    actor_texts: Dict[str, List[str]] = {}
    actors = _document_vocabulary(src, key, payload, decoded)
    seen_ids: set = set()
    batches = {}
    provisional_ids = set()

    def build(index, leaves):
        block, block_source, block_actors = [], {}, {}
        for unit, result, source in leaves:
            for claim in result.claims:
                node = build_document_node(claim, unit, len(block), src=src, sid=sid, prefix=prefix,
                                           chunk_index=index, cfg=cfg,
                                           attribution=attribution, contributor=contributor,
                                           timestamp=timestamp, document=info,
                                           backend=getattr(synthesizer, "backend",
                                                           type(synthesizer).__name__))
                nid = node["node_id"]
                block_source[nid] = source
                block_actors[nid] = actors
                block.append(node)
        batches[index] = (block, block_source, block_actors)
        if on_batch is not None:
            for node in block:
                if node["node_id"] in provisional_ids:
                    raise ValueError("duplicate node_id in provisional document batches")
                provisional_ids.add(node["node_id"])
            provisional = validate_nodes(block, source_texts=block_source, context_texts={},
                                         actor_tokens=block_actors,
                                         grounding=getattr(cfg, "grounding", "enforce"))
            check_cancelled(cancelled)
            on_batch(index, copy.deepcopy(provisional.accepted))

    results = ordered_parallel(chunk, units, options.concurrency, on_result=build,
                               cancelled=cancelled, executor=executor)
    for index in range(len(results)):
        block, block_source, block_actors = batches[index]
        for node in block:
            nid = node["node_id"]
            if nid in seen_ids:
                raise ValueError(f"duplicate node_id {nid!r} produced within one document — "
                                 f"chunks must not overlap")
            seen_ids.add(nid)
        built.extend(block)
        source_texts.update(block_source)
        actor_texts.update(block_actors)

    report("validating", 0, len(built))
    verdict = validate_nodes(built, source_texts=source_texts, context_texts={},
                             actor_tokens=actor_texts,
                             grounding=getattr(cfg, "grounding", "enforce"))
    check_cancelled(cancelled)
    report("validating", len(built), len(built))

    info.claims, _ = _claims_verdict(
        [result for leaves in results for _, result, _ in leaves], len(verdict.accepted))
    info.unexplained_chunks = sum(
        any(not result.claims and result.empty != "noise" for _, result, _ in leaves)
        for leaves in results)
    if info.unexplained_chunks:
        warnings.append(LintWarning(
            node_id=prefix,
            message=f"unexplained-empty: {info.unexplained_chunks} of {len(units)} chunks came "
                    f"back with no claims and did not account for their paragraphs"))
    if info.claims == "unexplained":
        owned = []

    if (artifact_store is not None and info.claims in ("kept", "noise")
            and not info.unexplained_chunks and len(verdict.accepted) <= DOCUMENT_ARTIFACT_MAX_NODES):
        # Best-effort, like a chunk's: the claims are already in hand, and a cache write that
        # failed must not turn a finished document into a failed one.
        check_cancelled(cancelled)
        try:
            artifact_store.save_payload(
                document_artifact_name(experience, key, prompt_version=cfg.prompt_version,
                                       model=cfg.model, chunk_chars=options.chunk_chars,
                                       single_call_chars=options.single_call_chars,
                                        whole_input_tokens=options.whole_input_tokens),
                document_artifact_payload(verdict.accepted, content_key,
                                          prompt_version=cfg.prompt_version, model=cfg.model,
                                          chunk_chars=options.chunk_chars,
                                          single_call_chars=options.single_call_chars,
                                       whole_input_tokens=options.whole_input_tokens))
        except Exception as e:
            _warn(f"document artifact not saved: {type(e).__name__}")

    return DocumentResult(nodes=verdict.accepted, rejected=verdict.rejected,
                          ungrounded=verdict.ungrounded,
                          warnings=warnings + list(verdict.warnings),
                          owned_unit_prefixes=owned, units=len(units), document=info,
                          identity=identity)
