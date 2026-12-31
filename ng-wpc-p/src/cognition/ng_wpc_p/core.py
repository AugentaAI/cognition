"""Segment an experience, synthesize claims, validate them and emit nodes.

Cache hits reuse validated nodes. Each run reports the node prefixes it owns
so callers can retract stale claims, even for a unit with no surviving claims."""
from __future__ import annotations

import re
import copy
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from cognition.at_classifier import trajectory_class

from . import prompts
from .bounds import nearest_context
from .turn_render import render_turn_text, STRUCTURAL_VOCABULARY
from .artifacts import ArtifactStore
from .segment import ClaimUnit, _unit_kind, derive_terminal_state, is_finite_seq, segment_events
from .source_filter import SOURCE_FILTER_VERSION, extraction_sources
from .synthesizer import SynthesisError, SynthesisLimiter, Synthesizer, SynthesizedClaim, unit_frame
from .parallel import check_cancelled, ordered_parallel
from .packing import DEFAULT_PACK_TOKENS
from .telemetry import extraction_formation
from .validate import LintWarning, Rejection, validate_nodes

ATTRIBUTION_KEYS = ("org", "workspace", "connectorId", "connectorRevision")


@dataclass
class WpcConfig:
    prompt_version: str = prompts.DEFAULT_PROMPT_VERSION
    model: str = "stub"
    processor_name: str = "at-wpc-p"
    #: The grounding gate's attestation window. ``"turn"`` attests a claim against
    #: its own unit PLUS the rest of the turn's units -- required for WPC-2, whose "name every
    #: subject explicitly" can only be satisfied by resolving referents from context.
    #: ``"unit"`` is the strict window (unit text only), available for ablating the gate.
    grounding_window: str = "turn"
    #: "record" retains unattested claims with grounded=False. "enforce" discards them.
    #: Token matching can miss a paraphrase and can pass a reversal of meaning.
    grounding: str = "record"
    #: Estimated tokens one model call may carry when a turn is packed (`packing`).
    pack_tokens: int = DEFAULT_PACK_TOKENS
    #: Full-turn input budget after reserving model output. None leaves context
    #: planning to the library caller; the API supplies the configured model budget.
    turn_input_tokens: Optional[int] = None


@dataclass
class WpcResult:
    nodes: List[dict] = field(default_factory=list)
    rejected: List[Rejection] = field(default_factory=list)
    #: Grounding failures, recorded whether or not `WpcConfig.grounding` enforced them. Under
    #: "record" these claims ARE in `nodes`, stamped `frame.provenance.grounded = False`.
    ungrounded: List[Rejection] = field(default_factory=list)
    warnings: List[LintWarning] = field(default_factory=list)
    from_cache: bool = False
    #: Every ``{src}:{sid}:{minSeq}-{maxSeq}#`` prefix this run is AUTHORITATIVE for -- one per
    #: claim unit, emitted even when a unit yielded zero accepted claims. This is the
    #: supersession contract: the id space is a deterministic function of
    #: ``events[]`` (segmentation is pre-LLM), so a reprocessor can retract every stored
    #: node_id that starts with an owned prefix and is absent from ``nodes`` -- WITHOUT needing
    #: a record of what a previous run emitted. Zero-claim units matter here: a unit that used
    #: to yield a claim and now yields none is exactly the case a naive diff would miss.
    owned_unit_prefixes: List[str] = field(default_factory=list)
    #: What ANY earlier pass of this same experience may have written: one
    #: `{src}:{sid}:{a}-` scan prefix per seq the experience holds. A compact pass, a windowed
    #: one, and a packing under another `pack_tokens` all name their units `{a}-{b}#`, so a pass
    #: retracts every id under these whose range `{a}-{b}` lies inside `seq_range` and which it
    #: did not re-emit: the same turn is never stored twice, whatever formed it before. An id
    #: whose range runs past the experience is another experience's and is never touched. Never
    #: reported as `node_prefixes`: they name space to clean, not where this run's nodes are.
    superseded_prefixes: List[str] = field(default_factory=list)
    #: The experience's own `(min, max)` seq, which bounds what `superseded_prefixes` may retract.
    seq_range: Optional[Tuple[int, int]] = None
    #: Whether the claims came from lossless conversation windows (`windowed=True`).
    windowed: bool = False
    #: The claims-artifact key's input grouping: context-bounded full turns (`…:ft3:{budget}`),
    #: legacy `window:…`, or packed `{turn|unit}:p1:{budget}`.
    cache_granularity: Optional[str] = None

    def stale_node_ids(self, stored_node_ids: List[str]) -> List[str]:
        """Return previously stored IDs that this run owns but did not emit."""
        emitted = {n.get("node_id") for n in self.nodes}
        owned = tuple(self.owned_unit_prefixes)
        starts = set(self.superseded_prefixes)
        if not owned and not starts:
            return []
        top = self.seq_range[1] if self.seq_range else None
        stale = []
        for nid in stored_node_ids:
            if nid in emitted:
                continue
            if owned and nid.startswith(owned):
                stale.append(nid)
                continue
            unit = _UNIT_ID.match(nid) if starts and top is not None else None
            if unit and f"{unit[1]}{unit[2]}-" in starts and int(unit[3]) <= top:
                stale.append(nid)
        return sorted(stale)


#: A trajectory node id, `{src}:{sid}:{a}-{b}#{k}`: the session part, then the unit's range.
_UNIT_ID = re.compile(r"^(.*:)(\d+)-(\d+)#\d+$")


def _events_of(experience: dict) -> List[dict]:
    events = experience.get("events") if isinstance(experience, dict) else None
    return [e for e in (events or []) if isinstance(e, dict)]


def _include_emitted_prefixes(owned, nodes):
    """Adaptive turn recovery can emit narrower namespaces than its planned root.

    Reconstruct them from final nodes on both synthesis and cache replay. Noise
    windows need no additional namespace; seq-range supersession covers them.
    """
    return list(dict.fromkeys([*owned, *(node["node_id"].rsplit("#", 1)[0] + "#" for node in nodes)]))


#: The subject nouns `prompts.PROMPT_V2` explicitly permits a claim to name, keyed by what has to
#: be present in the envelope for each to be a FACT about it rather than an invention. An agent
#: turn has an agent whether or not any event says the word.
_ROLE_NOUNS = {
    "assistant": ("agent", "assistant"),
    "user": ("user",),
    "system": ("system",),
    "tool": ("tool", "agent"),          # a tool call is the agent acting
}


def _actor_vocabulary(events: List[dict], src: str) -> List[str]:
    """Derive actor names from source, role, kind and tool fields present in this experience."""
    vocab: set = {t.lower() for t in re.split(r"[^A-Za-z0-9]+", src or "") if len(t) > 1}
    for ev in events or ():
        for key in ("role", "kind"):
            for noun in _ROLE_NOUNS.get(str(ev.get(key) or "").lower(), ()):
                vocab.add(noun)
        tool = str(ev.get("tool_name") or "")
        vocab |= {t.lower() for t in re.split(r"[^A-Za-z0-9]+", tool) if len(t) > 1}
    return sorted(vocab)


def unit_id_prefix(src: str, sid: str, unit: ClaimUnit) -> str:
    """`{src}:{sid}:{minSeq}-{maxSeq}#` -- the id namespace ONE claim unit owns. Every node
    derived from that unit (LLM claim or re-ided fallback node) lives under it, which is what
    makes supersession a prefix scan instead of a stored diff (`WpcResult.stale_node_ids`)."""
    return f"{src}:{sid}:{unit.min_seq}-{unit.max_seq}#"


def attribution_of(experience: dict) -> tuple:
    """``(attribution, contributor)`` for one landed envelope -- the metadata every node of it
    carries, and who to credit.

    Public because the DOCUMENT path (``document.core.process_document``) stamps the same keys:
    two copies of this would let a document's provenance drift from a trajectory's for the same
    Connector, which is precisely the drift `ATTRIBUTION_KEYS` exists to prevent.
    """
    attribution = {k: experience[k] for k in ATTRIBUTION_KEYS if experience.get(k) is not None}
    routing = experience.get("routing") if isinstance(experience.get("routing"), dict) else {}
    if routing:
        attribution["connectorKind"] = routing.get("kind")
        attribution["connectorDirection"] = routing.get("direction")
        attribution["connectorName"] = routing.get("name")
    caller = routing.get("caller") if isinstance(routing.get("caller"), dict) else {}
    contributor = caller.get("userId") or (f"api-key:{caller.get('apiKeyId')}" if routing.get("sourceType") == "api-key" else experience.get("connectorId"))
    return attribution, contributor


def assemble_node(claim: SynthesizedClaim, *, node_id: str, structural: Dict, timestamp: str,
                  cfg: WpcConfig, attribution: Dict, contributor: Optional[str],
                  terminal_state: str, metadata_extra: Dict,
                  backend: str = "unknown", granularity: str = "unit") -> dict:
    """One node from one claim, given its id, its structural frame and its timestamp.

    The SHAPE of a WPC node lives here and nowhere else. The trajectory path
    (``_build_node``) derives the three inputs from a claim unit's seq range; the document path
    derives them from a document key and chunk index. Everything after that -- the class
    fallback, `trajectory_class`, the provenance block, the members rule -- is identical by
    construction rather than by review, which is what keeps a document node loadable by every
    reader that reads a trajectory node.
    """
    from .validate import CLASSES

    cls = claim.cls if claim.cls in CLASSES else "semantic"

    frame = {
        "modality": structural["modality"],
        "role": structural["role"],
        "class": cls,
        # Derived from the CLAIM text (not the raw span): the claim is what gets embedded, so
        # its trajectory class is the one that should describe the node.
        "trajectory_class": trajectory_class(claim.text, structural),
        "terminal_state": terminal_state,
        "provenance": {
            "processor": cfg.processor_name,
            "prompt_version": cfg.prompt_version,
            "model": cfg.model,
            "source_seqs": list(claim.source_seqs),
            "fallback": None,
            "backend": backend,
            "granularity": granularity,
        },
    }
    if structural.get("tools"):
        frame["tools"] = structural["tools"]

    metadata = dict(metadata_extra)
    metadata.update(attribution)

    return {
        "node_id": node_id,
        "text": claim.text,
        "timestamp": timestamp,
        "members": [contributor] if contributor else [],
        "frame": frame,
        "metadata": metadata,
    }


def _unit_ts(unit: ClaimUnit, default_ts: Optional[str]) -> str:
    for ev in unit.events:
        if ev.get("ts"):
            return str(ev["ts"])
    if not default_ts:
        raise ValueError(f"claim unit seq={unit.min_seq}-{unit.max_seq} has no event 'ts' and "
                         f"the experience carries no 'receivedAt' fallback")
    return str(default_ts)


def _build_node(claim: SynthesizedClaim, unit: ClaimUnit, k: int, *, src: str, sid: str,
                cfg: WpcConfig, attribution: Dict, contributor: Optional[str],
                default_ts: Optional[str], terminal_state: str, source_units: Optional[List[ClaimUnit]] = None,
                backend: str = "unknown", granularity: str = "unit") -> dict:
    if getattr(unit, "lossless", False):
        from .conversation import CLAIMS_PER_WINDOW, CLAIMS_PER_SUBWINDOW
        subdivision = unit.subdivision_index
        if k >= (CLAIMS_PER_SUBWINDOW if subdivision else CLAIMS_PER_WINDOW):
            raise ValueError("a conversation window produced too many claims")
        k = unit.slice_index * CLAIMS_PER_WINDOW + subdivision * CLAIMS_PER_SUBWINDOW + k
    node_id = f"{unit_id_prefix(src, sid, unit)}{k}"

    structural = frame_for_seqs(source_units, claim.source_seqs) if source_units is not None else unit_frame(unit)

    metadata = {"src": src, "sid": sid, "unit_kind": unit.kind}
    if getattr(unit, "lossless", False):
        metadata["source_spans"] = copy.deepcopy(unit.source_spans + unit.context_spans)
        metadata["conversation_window"] = unit.window_index
        metadata["conversation_slice"] = unit.slice_index
        if unit.encoded_segments is not None:
            from .exact_source import encoding_metadata
            metadata["source_encoding"] = encoding_metadata(unit.encoded_segments)
        if unit.subdivision_index:
            metadata["conversation_subdivision"] = {"depth": unit.subdivision_depth,
                                                      "index": unit.subdivision_index}
        metadata["tool_relationships"] = [{key: value for key, value in relation.items()
                                            if key != "context"} for relation in unit.related]
    if source_units is not None:
        metadata["source_unit_kinds"] = sorted({u.kind for u in source_units if set(u.seqs) & set(claim.source_seqs)})

    return assemble_node(claim, node_id=node_id, structural=structural,
                         timestamp=_unit_ts(unit, default_ts), cfg=cfg,
                         attribution=attribution, contributor=contributor,
                         terminal_state=terminal_state, metadata_extra=metadata,
                         backend=backend, granularity=granularity)


def frame_for_seqs(units: List[ClaimUnit], seqs: List[int]) -> dict:
    first = next((u for u in units if seqs and seqs[0] in u.seqs), None)
    frame = {"modality": "agent-trajectory", "role": unit_frame(first)["role"] if first else "assistant"}
    tools = sorted({str(e["tool_name"]) for u in units for e in u.events
                    if e.get("seq") in seqs and e.get("tool_name")})
    if tools:
        frame["tools"] = tools
    return frame


def process_experience(experience: dict, *, synthesizer: Synthesizer,
                       cfg: Optional[WpcConfig] = None,
                       artifact_store: Optional[ArtifactStore] = None,
                       concurrency: int = 1,
                       limiter: Optional[SynthesisLimiter] = None,
                       on_batch: Optional[Callable[[int, List[dict]], None]] = None,
                       cancelled: Optional[Callable[[], bool]] = None,
                       windowed: bool = False, full_turn: bool = False, executor=None,
                       on_units: Optional[Callable[[int], None]] = None) -> WpcResult:
    """Extract claims from a trajectory. Duplicate node IDs raise ValueError.

    Execution is serial by default. Set concurrency for thread-safe synthesizers.
    Full-turn mode retains the configured prompt and renderer. The on_units callback
    reports the number of units before the cache lookup."""
    cfg = cfg or WpcConfig()
    check_cancelled(cancelled)

    src = str(experience.get("src") or "agent")
    sid = str(experience.get("sid") or "unknown")
    default_ts = experience.get("receivedAt")
    attribution, contributor = attribution_of(experience)

    events = _events_of(experience)
    terminal_state = derive_terminal_state(events)
    # What the model may read: no tool activity, no signed or encrypted content
    # (`source_filter`). Id ownership, the seq range and supersession stay over the RAW events,
    # so a reprocess retracts whatever an earlier pass formed from a step this now drops.
    sourced = extraction_sources(events)
    source = [event for _, event in sourced]
    units = segment_events(source)
    source_units = units
    granularity = getattr(synthesizer, "granularity", "unit")
    whole_turn = full_turn and granularity == "turn"
    backend = getattr(synthesizer, "backend", type(synthesizer).__name__)
    # Segmentation runs BEFORE the cache check on purpose: it is deterministic, stdlib-cheap,
    # and pre-LLM, so a cache hit can still report the id space it is authoritative for. A
    # cache hit that claimed no prefixes would silently skip supersession on replay.
    exact_repeats = getattr(synthesizer, "supports_exact_source_encoding", False) is True
    if whole_turn:
        from .turns import TURN_FORMATION_VERSION, bounded_agent_turns
        # The filtered source, like the other formations: its span indexes are remapped to the
        # raw events below, and a full turn must not show the model what the filter dropped.
        units = bounded_agent_turns(source, windowed=windowed,
                                   input_tokens=cfg.turn_input_tokens,
                                   render=getattr(synthesizer, "render", None),
                                   prompt_version=cfg.prompt_version)
        if windowed:
            granularity = "window"
        cache_granularity = (f"{granularity}:{TURN_FORMATION_VERSION}:{cfg.turn_input_tokens}"
                             f":{SOURCE_FILTER_VERSION}")
        owners = units
    elif windowed:
        from .conversation import conversation_cache_granularity, conversation_windows
        units = conversation_windows(source, exact_repeats=exact_repeats)
        granularity = "window"
        cache_granularity = conversation_cache_granularity(synthesizer)
        # Every event owns its id space in a window, including a call-only message that has no
        # window of its own and a step the source filter dropped.
        owners = [ClaimUnit(kind="turn", events=[e]) for e in events if isinstance(e, dict)]
    else:
        # A turn's whole spans, up to one call's budget each; no text is cut.
        from .packing import PACK_VERSION, pack_units
        measure = ((lambda evs: len(render_turn_text(ClaimUnit(kind="turn", events=evs))))
                   if granularity == "turn" else
                   (lambda evs: len(ClaimUnit(kind="unit", events=evs).joined_text())))
        units = pack_units(units, granularity=granularity, pack_tokens=cfg.pack_tokens,
                           measure=measure, events=source, exact_repeats=exact_repeats)
        cache_granularity = f"{granularity}:{PACK_VERSION}:{cfg.pack_tokens}:{SOURCE_FILTER_VERSION}"
        owners = units
    # A source span's `index` names the step in the experience's own list, as it did before any
    # step was dropped: a caller reads it as the position of its message. Its
    # `start`/`end` index the text extraction read. For a step the filter changed, that is not the
    # caller's text, so the span says so with `filtered: true`; an untouched step's offsets are
    # exactly the caller's.
    for unit in units:
        for span in getattr(unit, "source_spans", None) or ():
            position, step = sourced[span["index"]]
            span["index"] = position
            if step is not events[position]:
                span["filtered"] = True
    if on_units is not None:
        on_units(len(units))
    owned = list(dict.fromkeys(unit_id_prefix(src, sid, u) for u in owners))
    # Whatever an earlier pass of this experience wrote: compact, windowed,
    # or packed under another budget. See `WpcResult.superseded_prefixes`.
    seqs = sorted(set(ClaimUnit(kind="turn", events=events).seqs))
    seq_range = (seqs[0], seqs[-1]) if seqs else None
    superseded = [f"{src}:{sid}:{seq}-" for seq in seqs]
    unit_texts = [u.joined_text() for u in units]
    if artifact_store is not None:
        cached = artifact_store.load(experience, prompt_version=cfg.prompt_version, model=cfg.model, granularity=cache_granularity)
        if cached is not None:
            check_cancelled(cancelled)
            if whole_turn:
                owned = _include_emitted_prefixes(owned, cached)
            if on_batch is not None:
                on_batch(0, copy.deepcopy(list(cached)))
            return WpcResult(nodes=list(cached), from_cache=True, owned_unit_prefixes=owned,
                             superseded_prefixes=superseded, seq_range=seq_range, windowed=windowed,
                             cache_granularity=cache_granularity)

    built: List[dict] = []
    source_texts: Dict[str, str] = {}
    context_texts: Dict[str, List[str]] = {}
    actor_texts: Dict[str, List[str]] = {}
    actors = _actor_vocabulary(source, src)
    if granularity in ("turn", "window"):
        actors += sorted(getattr(synthesizer, "structural_vocabulary", STRUCTURAL_VOCABULARY))
        actors += [e["tool_status"] for e in source if e.get("tool_status") in ("ok", "error", "denied")]
    seen_ids: set = set()
    contexts = [(() if granularity in ("turn", "window") else nearest_context(unit_texts, index)
                 if cfg.grounding_window == "turn" else []) for index in range(len(units))]

    def synthesize(unit: ClaimUnit, index: int):
        check_cancelled(cancelled)
        try:
            with limiter.model_call() if limiter is not None else nullcontext():
                check_cancelled(cancelled)
                formation = (unit.extraction_formation if whole_turn else
                             "window" if getattr(unit, "lossless", False) else
                             "packed" if granularity == "turn" else "unit")
                with extraction_formation(formation):
                    result = synthesizer.synthesize(unit, contexts[index])
        except SynthesisError as failure:
            # The backend has already exhausted its finite parse/repair budget.
            # Only an explicit output budget failure justifies changing source
            # granularity; malformed JSON and transport/provider failures keep
            # their existing behavior.
            if failure.code != "output_token_ceiling":
                raise
            if whole_turn:
                from .turns import output_recovery_windows
                children = output_recovery_windows(
                    # Raw positions of the filtered steps the unit holds, as the spans above use.
                    unit, positions={id(step): position for position, step in sourced},
                    input_tokens=cfg.turn_input_tokens, render=getattr(synthesizer, "render", None),
                    prompt_version=cfg.prompt_version)
            else:
                from .conversation import subdivide_window
                children = subdivide_window(unit) if getattr(unit, "lossless", False) else None
            if children is None:
                raise
            check_cancelled(cancelled)
            leaves = []
            for child in children:
                leaves.extend(synthesize(child, index))
            return leaves
        # Capture the backend's exact attestation window alongside its result, once per unit.
        # Serial callers can supply a backend that remembers its most recent rendering;
        # parallel callers must supply a thread-safe backend, as the API's LLM backend is.
        window = getattr(synthesizer, "source_text", None)
        if getattr(result, "attestation_text", None) is not None:
            source = result.attestation_text
        elif callable(window):
            source = window(unit)
        elif windowed and unit.encoded_segments is not None:
            from .conversation import window_literal_evidence
            # Codec labels are not source assertions, and decompressed copies
            # were not separately shown. Only displayed literals attest.
            source = window_literal_evidence(unit)
        else:
            source = (render_turn_text(unit) if granularity in ("turn", "window")
                      else unit.joined_text())
        return [(unit, result, source)]

    # Synthesize everything before building/validating/caching any nodes: one failed unit
    # fails the experience, with no partial output available for supersession.
    batches = {}
    provisional_ids = set()

    def build(index, value):
        block = []
        block_source, block_context, block_actors = {}, {}, {}
        # The attestation window: the unit itself, plus -- under the default "turn"
        # window -- every OTHER unit of the same turn, so a referent the unit left elliptical
        # can be resolved and still attest. Computed BEFORE the synthesize call and handed to
        # it verbatim: a synthesizer may only resolve a referent from context it was actually
        # given, and the grounding check below must validate against exactly that same window
        # -- never a wider one the synthesizer never saw.
        context = contexts[index]
        for unit, result, source in value:
            structural_units = ([ClaimUnit(kind=_unit_kind(event), events=[event])
                                 for event in unit.events] if windowed else source_units)
            for k, claim in enumerate(result.claims):
                node = _build_node(claim, unit, k, src=src, sid=sid, cfg=cfg,
                                   attribution=attribution, contributor=contributor,
                                   default_ts=default_ts, terminal_state=terminal_state,
                                   source_units=structural_units if granularity in ("turn", "window") else None,
                                   backend=backend, granularity=granularity)
                nid = node["node_id"]
                block_source[nid] = source
                block_context[nid] = list(context)
                block_actors[nid] = actors
                block.append(node)
        batches[index] = (block, block_source, block_context, block_actors)
        if on_batch is not None:
            for node in block:
                if node["node_id"] in provisional_ids:
                    raise ValueError("duplicate node_id in provisional experience batches")
                provisional_ids.add(node["node_id"])
            provisional = validate_nodes(block, source_texts=block_source,
                                         context_texts=block_context, actor_tokens=block_actors,
                                         grounding=getattr(cfg, "grounding", "enforce"))
            check_cancelled(cancelled)
            on_batch(index, copy.deepcopy(provisional.accepted))

    results = ordered_parallel(synthesize, units, concurrency, on_result=build,
                               cancelled=cancelled, executor=executor)
    for index in range(len(results)):
        block, block_source, block_context, block_actors = batches[index]
        for node in block:
            nid = node["node_id"]
            if nid in seen_ids:
                raise ValueError(f"duplicate node_id {nid!r} produced within one experience — "
                                 f"claim units must not overlap")
            seen_ids.add(nid)
        built.extend(block)
        source_texts.update(block_source)
        context_texts.update(block_context)
        actor_texts.update(block_actors)

    report = validate_nodes(built, source_texts=source_texts, context_texts=context_texts,
                            actor_tokens=actor_texts,
                            grounding=getattr(cfg, "grounding", "enforce"))
    check_cancelled(cancelled)

    if whole_turn:
        owned = _include_emitted_prefixes(owned, report.accepted)
    if artifact_store is not None:
        check_cancelled(cancelled)
        artifact_store.save(experience, report.accepted, prompt_version=cfg.prompt_version,
                            model=cfg.model, granularity=cache_granularity)

    return WpcResult(nodes=report.accepted, rejected=report.rejected,
                     ungrounded=report.ungrounded, warnings=report.warnings,
                     owned_unit_prefixes=owned, superseded_prefixes=superseded, seq_range=seq_range,
                     windowed=windowed,
                     cache_granularity=cache_granularity)


def experience_to_wpc_expnodes(experience: dict, *, synthesizer: Synthesizer,
                               cfg: Optional[WpcConfig] = None,
                               artifact_store: Optional[ArtifactStore] = None) -> List[dict]:
    """Return only the nodes from process_experience."""
    return process_experience(experience, synthesizer=synthesizer, cfg=cfg,
                              artifact_store=artifact_store).nodes


def mark_as_fallback(nodes: List[dict], *, experience: Optional[dict] = None) -> List[dict]:
    """Copy and tag fallback nodes, preserving legacy provenance.

    With an experience, map sequence numbers onto deterministic unit IDs so a
    later run can replace the fallback nodes. Include raw tool steps here to
    retain ownership even when a later pass filters them out."""
    seq_to_prefix: Dict[int, str] = {}
    if experience is not None:
        src = str(experience.get("src") or "agent")
        sid = str(experience.get("sid") or "unknown")
        for unit in segment_events(_events_of(experience)):
            prefix = unit_id_prefix(src, sid, unit)
            for seq in unit.seqs:
                seq_to_prefix[seq] = prefix

    counters: Dict[str, int] = {}
    out = []
    for n in nodes:
        n2 = dict(n)
        frame = dict(n2.get("frame") or {})
        provenance = {"processor": "atc+tp", "fallback": "atc+tp",
                      "legacy_provenance": frame.get("provenance")}

        seq = (n2.get("metadata") or {}).get("seq")
        # Same seq predicate as segmentation, and coerced the same way: an int-only guard here
        # would leave every node from a float-seq producer un-re-ided, so nothing would
        # overwrite in place and the supersession contract would silently not hold.
        prefix = seq_to_prefix.get(int(seq)) if is_finite_seq(seq) else None
        if prefix is not None:
            k = counters.get(prefix, 0)
            counters[prefix] = k + 1
            provenance["superseded_node_id"] = n2.get("node_id")
            n2["node_id"] = f"{prefix}{k}"
        # A node whose seq maps to NO unit (WPC segmentation dropped that event as harness
        # noise) keeps its legacy id: no WPC unit will ever own that id, so re-iding it would
        # invent an id in a namespace nothing is authoritative for. It stays retractable by
        # its legacy id instead.

        frame["provenance"] = provenance
        n2["frame"] = frame
        out.append(n2)
    return out
