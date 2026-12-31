"""Execute one neurogenesis job for library callers, services and CLI adapters.

Input carries embedded experience nodes, recall activations and an optional opaque
prior snapshot. Output carries the new snapshot and client-facing projections.
Storage and transport belong to callers; optional prose refinement leaves the
snapshot digest unchanged.
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from typing import Callable, List, Optional, Tuple

from . import instrument as _instrument
from .contract import Activation, ExpNode, iso
from .heat import heat_share
from .labels import engram_labels
from .volume import member_token_volume
from .persistence import (SCHEMA_VERSION, _cfg_from_dict, _engram_to_dict, _role_to_dict,
                          _skill_to_dict, embedding_source_from, load_snapshot, resume,
                          snapshot_parts, snapshot_text)
from .pipeline import NGConfig, replay

_KEEP_STAGES = {"forgetting", "lineage", "skill-lineage", "role-lineage"}


def _engram_members(prev: Optional[dict]) -> dict:
    """engram_id → member exp-node ids, read from the prior snapshot's ledger (read-only; safe to
    parse). Empty on genesis (no ledger yet)."""
    if not prev:
        return {}
    engrams = ((prev.get("ledger") or {}).get("engrams")) or {}
    return {eid: list((e or {}).get("member_ids") or []) for eid, e in engrams.items()}


def _resolve_activation_ids(node_ids: List[str], members: dict) -> List[str]:
    """Expand a recall's ids to EXP-NODE ids: an engram id → its member nodes; anything else passes
    through (a live/cold node id the engine will inject, or an unknown it will orphan). Order-
    preserving dedup so repeated members don't double-inject."""
    out: List[str] = []
    seen = set()
    for rid in node_ids:
        expanded = members.get(rid, [rid])          # engram id → members; else the id itself
        for nid in expanded:
            if nid not in seen:
                seen.add(nid)
                out.append(nid)
    return out


def _resolve_weighted_ids(node_ids: List[str], weights: List[float],
                          members: dict) -> Tuple[List[str], List[float]]:
    """`_resolve_activation_ids` for a record that weighs each id: an engram id's
    members each inherit its weight, and a repeated node keeps its first weight."""
    if len(weights) != len(node_ids):
        raise ValueError("an activation's node_weights must give one weight per node_id")
    out: List[str] = []
    out_weights: List[float] = []
    seen = set()
    for rid, weight in zip(node_ids, weights):
        for nid in members.get(rid, [rid]):
            if nid not in seen:
                seen.add(nid)
                out.append(nid)
                out_weights.append(float(weight))
    return out, out_weights


def _activation(d: dict, members: dict) -> Activation:
    raw = list(d.get("node_ids") or [])
    weight = float(d.get("weight", 1.0))
    if d.get("node_weights") is None:
        ids = _resolve_activation_ids(raw, members)
        return Activation(timestamp=d["timestamp"], node_ids=ids, weight=weight)
    ids, node_weights = _resolve_weighted_ids(raw, list(d["node_weights"]), members)
    return Activation(timestamp=d["timestamp"], node_ids=ids, weight=weight,
                      node_weights=node_weights)


class _TextResolver:
    """Adapt a `.embed(text) -> unit vector` embedder to the pipeline's `.resolve(node)` contract,
    so text-only exp-nodes get embeddings computed in-process. Unit-
    normalizes (bonds read cosine geometry)."""

    def __init__(self, base):
        self.base = base

    def resolve(self, node):
        import numpy as np
        v = self.base.embed(node.text)
        if v is None:
            raise ValueError(f"embedder produced no vector for exp-node {node.node_id!r}")
        v = np.asarray(v, dtype=np.float64).ravel()
        n = float(np.linalg.norm(v))
        if not (n > 0):
            raise ValueError(f"embedder produced a zero vector for exp-node {node.node_id!r}")
        return v / n


def _make_embedder(spec: Optional[dict]):
    """Build the embedder from a job `embedder` spec. None / {kind:"passthrough"} ⇒ PassthroughEmbedder
    (exp-nodes must carry embeddings, e.g. precomputed upstream). {kind:"deterministic",dim} ⇒ the
    offline hash embedder (deterministic, dependency-light — for tests). {kind:"bge-m3"|"minilm",
    model?} ⇒ a semantic sentence-transformer. Returns None for passthrough."""
    if not spec or spec.get("kind", "passthrough") == "passthrough":
        return None
    kind = spec["kind"]
    if kind == "deterministic":
        from .embedders import DeterministicEmbedder
        return _TextResolver(DeterministicEmbedder(int(spec.get("dim", 256))))
    if kind in ("bge-m3", "minilm", "sentence-transformer"):
        from cognition.ng_embedder import SentenceTransformerEmbedder
        default = "BAAI/bge-m3" if kind == "bge-m3" else "all-MiniLM-L6-v2"
        return _TextResolver(SentenceTransformerEmbedder(spec.get("model", default)))
    raise ValueError(f"unknown embedder kind {kind!r}")


def _prose_context(state):
    """Build (obs_by_id, emb_by_id) over the living nodes, the inputs the LLM prose refiners expect.

    These carriers used to blank `timestamp` and `metadata` and pass text alone, on the reasoning
    that "only `.text` is read". That was true of the v1 prompt and is a real cost under v2: the
    engine already knows each node's class, tools, terminal_state, and time, and discarding them
    here forced the model to re-derive structure NG had computed — or, for `terminal_state`, to
    guess at something it simply could not know. A `procedural` engram cannot distinguish a failed
    attempt from a successful one without it.

    Only frame fields the prompt actually renders are threaded through; the rest of the frame
    (embeddings, posteriors, provenance) stays out of the prompt as noise.
    """
    from ._kernel.models import Observation
    obs_by_id: dict = {}
    emb_by_id: dict = {}
    for nid, nd in (getattr(state, "nodes", None) or {}).items():
        frame = getattr(nd, "frame", None) or {}
        meta = {k: frame[k] for k in ("class", "tools", "terminal_state") if frame.get(k)}
        ts = getattr(nd, "timestamp", "")
        obs_by_id[nid] = Observation(
            observation_id=nid, source_user="", text=getattr(nd, "text", ""),
            timestamp=ts.isoformat() if hasattr(ts, "isoformat") else str(ts or ""),
            metadata=meta)
        emb = getattr(nd, "embedding", None)
        if emb is not None:
            emb_by_id[nid] = emb
    return obs_by_id, emb_by_id


#: `prose_source` of an engram whose LLM summary has been asked for and not yet written.
#: Its `summary` is the extractive one meanwhile. Only a deferred pass ever serves it: inline,
#: `ProseWork.run` settles every engram to "llm" or "extractive" before `run_job` returns.
PROSE_PENDING = "pending"


def _engram_prose(eg) -> dict:
    """What a deferred caller stores when one engram's prose settles: the display layer only."""
    return {"engram_id": eg.engram_id, "prose_key": eg.prose_key,
            "summary": eg.summary, "prose_source": eg.prose_source}


class ProseWork:
    """The LLM prose a pass still owes once its fold is ready.

    `prepare_prose` builds one: every engram's `prose_key` is set, cached summaries are applied,
    and every engram still to be asked is marked `prose_source="pending"` with its extractive
    summary in place. `run` then sends those requests and applies each answer AS IT ARRIVES,
    calling `on_engram` with that engram's settled prose. The caller can persist
    the fold before requesting summaries and save each summary as it arrives."""

    def __init__(self, summ, state, asked, obs_by_id, emb_by_id, cached: int, failures=None):
        self._summ, self._state = summ, state
        self._asked = asked                   # [(engram, prompt, texts)]
        self._obs_by_id, self._emb_by_id = obs_by_id, emb_by_id
        self._cached = cached
        self._failures = failures             # llm.ProseFailures, fed by the summarizer's hook
        self._ran = False

    def counts(self) -> dict:
        """`{"cached", "requested"}`: engrams that took a cached summary, and engrams asked."""
        return {"cached": self._cached, "requested": len(self._asked)}

    def run(self, on_engram: Optional[Callable[[dict], None]] = None) -> dict:
        """Ask for every pending engram's prose, hottest first, up to the summarizer's concurrency.

        Each answer is interpreted and applied on the calling thread as soon as its request
        finishes, then reported through `on_engram` (`{"engram_id", "prose_key", "summary",
        "prose_source"}`, the source now "llm" or "extractive"). An engram's prose depends only
        on its own answer, so the end state does not depend on the concurrency or on the order
        the answers arrive in. Skill and role prose runs afterwards.

        Never raises. `on_engram` failing for one engram is logged and the pass goes on; anything
        else that fails leaves every engram not yet settled on its extractive summary, reported
        as such. Returns `{"written", "extractive", "failures"}`: the first two over the engrams
        asked, `failures` the pass's bounded failure codes and how often each occurred
        (`{code: n}`), skill and role prose included. Runs once."""
        if self._ran:
            raise RuntimeError("ProseWork.run called twice")
        self._ran = True
        written = extractive = 0

        def settle(eg, refined) -> None:
            nonlocal written, extractive
            if refined is not None and refined.summary:
                eg.summary = refined.summary
                eg.prose_source = "llm"
                # Companions ride along only with an insight that was kept.
                eg.prospective = refined.prospective
                eg.prose_confidence = refined.confidence
                written += 1
            else:
                # empty / failed call / opt-in gate rejected → keep the extractive summary
                eg.prose_source = "extractive"
                extractive += 1
            if on_engram is not None:
                try:
                    on_engram(_engram_prose(eg))
                except Exception as e:                    # noqa: BLE001 — one engram, not the pass
                    print(f"NG engine: prose for {eg.engram_id} not stored ({e})", file=sys.stderr)

        def on_answer(j: int, answer: str) -> None:
            eg, _, texts = self._asked[j]
            # Per-engram guard: a failure on one engram must not leave it "pending".
            try:
                refined = self._summ.interpret(answer, texts)
            except Exception:                             # noqa: BLE001
                refined = None
            settle(eg, refined)

        try:
            from .llm import generate_many
            # Hottest first; `sorted` is stable, so equal heat keeps engram order.
            order = sorted(range(len(self._asked)),
                           key=lambda j: -float(self._asked[j][0].heat or 0.0))
            generate_many(self._summ.generate, [prompt for _, prompt, _ in self._asked],
                          concurrency=self._summ.concurrency, order=order, on_answer=on_answer)
        except Exception as e:                            # never let the optional layer break a pass
            print(f"NG engine: LLM prose refine stopped ({e})", file=sys.stderr)
        finally:
            for eg, _, _ in self._asked:
                if eg.prose_source == PROSE_PENDING:
                    settle(eg, None)
        try:
            from .skills import llm_skill_prose
            from .agents import refine_role_with_llm
            for sk in self._state.skill_ledger.living():
                llm_skill_prose(sk, self._summ, self._obs_by_id)
            for rl in self._state.role_ledger.living():
                refine_role_with_llm(rl, self._summ, self._obs_by_id, self._emb_by_id)
        except Exception as e:                            # noqa: BLE001
            print(f"NG engine: LLM skill/role prose skipped ({e})", file=sys.stderr)
        return {"written": written, "extractive": extractive,
                "failures": self._failures.counts() if self._failures is not None else {}}

def prepare_prose(state, cache: Optional[dict] = None, members: Optional[dict] = None,
                  basis: Optional[list] = None) -> Optional[ProseWork]:
    """Prepare the optional prose layer. With NEUROGENESIS_LLM_PROSE=on (off by default),
    an API key and consent for external requests, engram/skill/role
    prose is rewritten via the LLM (`llm.build_llm_summarizer_from_env`), ungated unless
    NEUROGENESIS_LLM_GATE opts in, within one pass's prose budget
    (NEUROGENESIS_LLM_PROSE_BUDGET_SECONDS), so it cannot hold the pass past its deadline. Applied
    to the LIVING objects (which the result serializes) AFTER snapshot(state) — so the persisted
    snapshot and its digest stay deterministic and prose is a recomputed display layer. Returns
    None (never raises) when disabled, unconfigured, or on any failure; the model being
    unreachable surfaces later, as extractive prose from `ProseWork.run`.

    Engram requests run up to NEUROGENESIS_LLM_PROSE_CONCURRENCY at a time, hottest
    engram first, so a spent budget leaves the coldest ones extractive. Only the request leaves
    the calling thread: every prompt is built here, before the first one is sent.

    `cache` (`job["prose_cache"]`) maps a `prose_key` to a previously generated summary.
    An engram whose key is there takes that summary here, is
    `prose_source="llm"`, and sends no request; the rest are marked `PROSE_PENDING` for
    `ProseWork.run` to ask, and an engram whose prompt cannot be built is "extractive" at once.

    `members` maps an exact member set (a frozenset of node ids) to the LLM summary an earlier
    pass wrote for it (`job["prose_members"]`), consulted when the key misses: the key
    also hashes status, core and contradiction, which move between passes while the members
    stand still, and an engram whose members did not change keeps its summary with no request.
    The engram keeps its NEW key, so the next pass hits by key.

    `basis` lists the LLM summaries an earlier pass served with what each was written from
    (`job["prose_basis"]`: `{"prose_key", "summary", "prose_basis": {"ask", "members"}}`). An
    engram that every exact match missed takes the summary whose members its own overlap by
    `LlmSummarizer.reuse_jaccard` or more, asked the same way, so a minor membership change sends
    no request. Each summary goes to one engram at most. Every engram that holds an LLM summary,
    or is asked for one, carries `prose_basis`: an engram that took an earlier summary keeps
    that summary's basis, so the overlap is always measured against the members it was written
    from."""
    client = []
    try:
        from .llm import ProseFailures, build_llm_summarizer_from_env, reset_envelope_miss_warning
        # Why each request of this pass ended extractive: bounded codes, reported by the
        # summarizer and its generator, returned by `ProseWork.run`.
        failures = ProseFailures()
        summ = build_llm_summarizer_from_env(on_failure=failures.add)
        if summ is None:
            return None
        # This function starts the pass's prose, so it is where the once-a-pass warning re-arms.
        reset_envelope_miss_warning()
        obs_by_id, emb_by_id = _prose_context(state)
        if not obs_by_id:
            return None
        cache = {k: v for k, v in (cache or {}).items()
                 if isinstance(k, str) and isinstance(v, str) and v.strip()}
        candidates = _basis_candidates(basis)
        by_key = {c["prose_key"]: i for i, c in enumerate(candidates) if c["prose_key"]}
        taken = set()                         # candidates an engram of this pass already took
        client = state.client_engrams()
        misses, cached = [], 0
        for eg in client:
            try:
                eg.prose_key = summ.prose_key(eg, obs_by_id, cls=eg.memory_class)
                eg.prose_basis = summ.prose_basis(eg, obs_by_id)
            except Exception:
                eg.prose_key, eg.prose_basis = "", None
            hit = cache.get(eg.prose_key) if eg.prose_key else None
            if _usable(hit):
                if (i := by_key.get(eg.prose_key)) is not None:
                    # The summary's own basis, which an earlier near match may have carried here.
                    eg.prose_basis = _basis_of(candidates[i])
                    taken.add(i)
            elif not (members and _usable(hit := members.get(frozenset(eg.member_ids)))):
                misses.append(eg)
                continue
            eg.summary, eg.prose_source = hit, "llm"
            cached += 1
        # A minor membership change keeps a summary. Matched only after every exact hit, so a
        # near match never takes the summary an unchanged engram holds.
        index = defaultdict(list)             # member fingerprint -> candidates holding it
        for i, c in enumerate(candidates):
            for fp in c["members"]:
                index[fp].append(i)
        asked = []                            # (engram, prompt, texts)
        for eg in misses:
            i = _closest_basis(eg.prose_basis, candidates, index, taken, summ.reuse_jaccard)
            if i is not None:
                taken.add(i)
                eg.summary, eg.prose_source = candidates[i]["summary"], "llm"
                eg.prose_basis = _basis_of(candidates[i])
                cached += 1
                continue
            try:
                built = summ.prompt_for(eg, obs_by_id, emb_by_id, cls=eg.memory_class)
            except Exception:
                built = None
            if built is None or built[0] is None:
                eg.prose_source, eg.prose_basis = "extractive", None
                continue
            eg.prose_source = PROSE_PENDING
            asked.append((eg, *built))
        return ProseWork(summ, state, asked, obs_by_id, emb_by_id, cached, failures)
    except Exception as e:                                # never let the optional layer break a pass
        for eg in client:
            if eg.prose_source == PROSE_PENDING:
                eg.prose_source = ""
        print(f"NG engine: LLM prose refine skipped ({e})", file=sys.stderr)
        return None


def _usable(summary) -> bool:
    return isinstance(summary, str) and bool(summary.strip())


def _basis_candidates(rows) -> list:
    """The well-formed entries of `job["prose_basis"]`, in the order given:
    `{"prose_key", "summary", "ask", "members": frozenset}`. Anything malformed is skipped."""
    out = []
    for row in rows or ():
        basis = row.get("prose_basis") if isinstance(row, dict) else None
        if not (isinstance(basis, dict) and isinstance(basis.get("ask"), str)
                and isinstance(basis.get("members"), list) and _usable(row.get("summary"))):
            continue
        fps = frozenset(fp for fp in basis["members"] if isinstance(fp, str))
        if fps:
            key = row.get("prose_key")
            out.append({"prose_key": key if isinstance(key, str) else "",
                        "summary": row["summary"], "ask": basis["ask"], "members": fps})
    return out


def _basis_of(candidate: dict) -> dict:
    return {"ask": candidate["ask"], "members": sorted(candidate["members"])}


def _closest_basis(basis: Optional[dict], candidates: list, index: dict, taken: set,
                   threshold: float) -> Optional[int]:
    """The untaken candidate asked the same way whose members overlap `basis`'s most, by Jaccard,
    if that is at least `threshold`; ties go to the earlier candidate. None otherwise."""
    if not basis or not basis["members"]:
        return None
    mine = basis["members"]
    shared = Counter(i for fp in mine for i in index.get(fp, ()))
    best = None
    for i, n in shared.items():
        c = candidates[i]
        if i in taken or c["ask"] != basis["ask"]:
            continue
        overlap = n / (len(mine) + len(c["members"]) - n)
        if overlap >= threshold and (best is None or (overlap, -i) > (best[0], -best[1])):
            best = (overlap, i)
    return None if best is None else best[1]


def _maybe_refine_prose(state, cache: Optional[dict] = None,
                        basis: Optional[list] = None) -> Optional[dict]:
    """The prose layer inline: `prepare_prose`, then `ProseWork.run` at once, so every engram is
    "llm" or "extractive" on return. Returns `{"cached", "requested"}`, or None when the layer
    did not run."""
    work = prepare_prose(state, cache, basis=basis)
    if work is None:
        return None
    work.run()
    return work.counts()


def _tick_records(state) -> list[dict]:
    consolidations = state.chronicle.by_stage("consolidation")
    forgettings = state.chronicle.by_stage("forgetting")
    if len(consolidations) != len(forgettings):
        raise ValueError("consolidation and forgetting profiles must pair")
    records = []
    for consolidation, forgetting in zip(consolidations, forgettings):
        if consolidation.t != forgetting.t:
            raise ValueError("consolidation and forgetting timestamps differ")
        records.append({
            "t": consolidation.t,
            **{key: getattr(consolidation, key) for key in (
                "n_active", "n_cold", "n_bonds", "n_membranes", "mean_permeability", "total_heat")},
            **{key: len(getattr(forgetting, key)) for key in (
                "bonds_broken", "nodes_detached", "engrams_weakened", "engrams_forgotten")},
        })
    if len({record["t"] for record in records}) != len(records):
        raise ValueError("duplicate consolidation timestamp")
    return records


def run_job(job: dict) -> dict:
    """Execute one pass. Pure in (job); deterministic (given a deterministic embedder).

    Continuation inputs (a snapshot carries no node embeddings):
      prev_snapshot     the prior snapshot: its stored TEXT (verified against `prev_digest` by its
                        bytes, then parsed once) or an already-parsed dict.
      prev_digest       the digest stored beside that text.
      embedding_source  in-process callers: `ids -> {id: admitted vector}`
      prev_nodes        JSON callers (the CLI): the exp-node records folded so far, whose vectors
                        are admitted exactly as their first fold admitted them.
    Prose input:
      prose_cache       `{prose_key: summary}` from the LLM summaries the last pass served. An
                        engram whose key matches takes that summary and sends no request.
      prose_mode        "deferred" (in-process callers only): return before any prose
                        request, with the engrams still to be asked at `prose_source="pending"`
                        and `result["prose_work"]`, the `ProseWork` that asks them, for the
                        caller to run once it has committed the fold. It is a live object, never
                        serialized. Otherwise ("inline", the default) prose runs here.
                        "disabled" skips the optional model layer even if the process enables it.
      prose_members     `{frozenset(member node ids): summary}`: consulted when the key
                        misses, so an engram whose members did not change keeps its summary.
      prose_basis       `[{"prose_key", "summary", "prose_basis"}]`, the LLM summaries the last
                        pass served with what each was written from: consulted after every exact
                        match, so an engram whose members changed a little keeps its summary
                        (`prepare_prose`).
    Label input:
      labels            "ctfidf" (the default) gives every client-facing engram a `label` and a
                        `label_support` (`labels.engram_labels`, no model call); "off" omits both.
    The result carries `snapshot_text` (canonical, encoded once) and `digest` (sha256 of that
    text); `snapshot`, the dict form, only while `include_snapshot_dict` (default True).
    `materialize_checkpoint=False` is a genesis-only projection path: no snapshot
    construction, encoding or digest work. Durable callers keep the default."""
    materialize_checkpoint = job.get("materialize_checkpoint", True)
    if type(materialize_checkpoint) is not bool:
        raise ValueError("materialize_checkpoint must be boolean")
    if not materialize_checkpoint and job.get("prev_snapshot") is not None:
        raise ValueError("projection-only jobs cannot resume a checkpoint")
    prose_mode = job.get("prose_mode") or "inline"
    if prose_mode not in ("inline", "deferred", "disabled"):
        raise ValueError(f"unknown prose_mode {prose_mode!r} (want 'inline', 'deferred' or 'disabled')")
    labels_mode = job.get("labels") or "ctfidf"
    if labels_mode not in ("ctfidf", "off"):
        raise ValueError(f"unknown labels {labels_mode!r} (want 'ctfidf' or 'off')")
    # `consume_inputs` is a caller saying it will not read `exp_nodes` or a `prev_snapshot` dict
    # again. The job then lets go of each as it finishes with it, rather than holding every raw
    # record (its stored vector among them) and the whole parsed snapshot for the length of the
    # fold: each record is released once its ExpNode exists, and the restore empties the
    # snapshot as it reads it. It changes nothing the fold computes.
    consume = bool(job.get("consume_inputs"))
    raw_nodes = job.get("exp_nodes") or []
    if consume and isinstance(raw_nodes, list):
        nodes: List[ExpNode] = []
        for index in range(len(raw_nodes)):
            nodes.append(ExpNode.from_dict(raw_nodes[index]))
            raw_nodes[index] = None
        raw_nodes.clear()
    else:
        nodes = [ExpNode.from_dict(n) for n in raw_nodes]
    del raw_nodes
    t_now = job.get("t_now")
    prev = job.get("prev_snapshot")
    # prev_snapshot may arrive as an OPAQUE JSON STRING (the transport-safe form: a cross-language
    # JSON.parse→stringify round-trip collapses float 1.0→int 1 and breaks the digest, so callers
    # keep the snapshot as text and pass it back verbatim). Parse it HERE, in Python, losslessly.
    prev_parsed_here = isinstance(prev, str)
    if prev_parsed_here:
        prev = load_snapshot(prev, job.get("prev_digest"))
    source = job.get("embedding_source")
    if source is None and job.get("prev_nodes") is not None:
        source = embedding_source_from(ExpNode.from_dict(n) for n in job["prev_nodes"])

    # Resolve an omitted mode BEFORE validating a continuation's partial cfg: a flat
    # snapshot may use m_membranes, which the new recursive default would reject.
    # Explicit mode changes are rejected by restore; they require a source-node rebuild.
    cfg_data = dict(job.get("cfg") or {})
    if prev and cfg_data and "membrane_fold" not in cfg_data:
        cfg_data["membrane_fold"] = (prev.get("cfg") or {}).get("membrane_fold", "flat")
    cfg: Optional[NGConfig] = _cfg_from_dict(cfg_data) if cfg_data else None
    embedder = _make_embedder(job.get("embedder"))

    # Resolve recall ids to exp-node ids off the PRIOR ledger: a recall surfaces engram ids,
    # but heat injects at exp-nodes. Expand engram id → member nodes; pass everything else through.
    members = _engram_members(prev)
    raw_acts = job.get("activations") or []
    acts: List[Activation] = [_activation(a, members) for a in raw_acts]
    if members and raw_acts:
        expanded = sum(1 for a in raw_acts for rid in (a.get("node_ids") or []) if rid in members)
        if expanded:
            print(f"NG engine: expanded {expanded} recalled engram id(s) to member exp-nodes",
                  file=sys.stderr)

    if prev:
        state = resume(prev, nodes, acts, t_now, cfg=cfg, embedder=embedder,
                       embedding_source=source,
                       # a dict parsed a few lines up is this job's own; a caller's dict is
                       # emptied only on its say-so
                       consume=prev_parsed_here or (consume and isinstance(prev, dict)))
        prev = None
    else:
        state = replay(nodes, acts, t_now, cfg or NGConfig(), embedder=embedder)

    # deterministic; digested BEFORE any prose refine. Encoded ONCE: the text is what callers store.
    checkpoint = {}
    if materialize_checkpoint:
        if job.get("include_snapshot_dict", True):
            body, text, snap_digest = snapshot_parts(state)
            snap = {**body, "digest": snap_digest}
            del body
        else:
            # The durable path stores only the text, so it never builds the dict: the same
            # bytes and digest, one section at a time (`persistence.snapshot_text`).
            text, snap_digest = snapshot_text(state)
            snap = None
        checkpoint = {"schema_version": SCHEMA_VERSION, "digest": snap_digest,
                      "snapshot_text": text, "snapshot": snap}
    # optional sampled prose (LLM); client-facing only
    prose_work = None
    if prose_mode == "deferred":
        prose_work = prepare_prose(state, job.get("prose_cache"), job.get("prose_members"),
                                   job.get("prose_basis"))
        prose = prose_work.counts() if prose_work is not None else None
    elif prose_mode == "disabled":
        prose = None
    else:
        prose = _maybe_refine_prose(state, job.get("prose_cache"), job.get("prose_basis"))
    client = state.client_engrams()                      # living minus junk/redundant
    labels = {}
    if labels_mode == "ctfidf":
        with _instrument.stage("labels"):
            labels = engram_labels(client, state.nodes)
    total_heat = state.heat.total
    chronicle = [e.__dict__ if hasattr(e, "__dict__") else e
                 for e in state.chronicle.entries if getattr(e, "stage", None) in _KEEP_STAGES]
    deferred = {"prose_work": prose_work} if prose_mode == "deferred" else {}
    return {
        **deferred,
        **checkpoint,
        "t_last": iso(state.t_last) if state.t_last else None,
        "summary": state.summary(),
        # prose_source, heat_share, member_token_volume and prose_key ride ONLY on the
        # client-facing result — _engram_to_dict also serializes the digested snapshot, whose
        # shape must not carry any of them. member_token_volume is the claim text the
        # engram holds, excluding its summary.
        # prose_key is there only when the prose layer ran, and prose_basis only on an
        # engram it gave or asked for an LLM summary. label and label_support are there
        # unless the job turned labels off.
        "engrams": [{**_engram_to_dict(e), "prose_source": e.prose_source,
                     "heat_share": heat_share(e.heat, total_heat),
                     "member_token_volume": member_token_volume(e.member_ids, state.nodes),
                     **({"prose_key": e.prose_key} if e.prose_key else {}),
                     **({"prose_basis": e.prose_basis} if e.prose_basis else {}),
                     **({"label": labels[e.engram_id][0], "label_support": labels[e.engram_id][1]}
                        if e.engram_id in labels else {})} for e in client],
        # {"cached", "requested"} engram prose counts, or None when the prose layer did not run.
        "prose": prose,
        "skills": [_skill_to_dict(s) for s in state.skill_ledger.living()],
        "roles": [_role_to_dict(r) for r in state.role_ledger.living()],
        "trajectories": state.trajectories(),
        "chronicle": chronicle,
        "ticks": _tick_records(state),
    }
