"""NG — state persistence: snapshot an engram space and RESUME it across computations.

`replay()` (pipeline.py) is a pure fold from genesis: every call rebuilds the whole engram space
from the two input streams. That is ideal for determinism but means a separate neurogenesis
computation (a later worker run, a new process) re-derives everything from the full log. This
module adds the missing seam: serialize the living `NGState` to a JSON-safe dict, restore it,
and continue folding only the NEW events forward.

  snapshot(state) -> dict     durable state: ids, nodes, bonds (+graveyard), heat, cold storage,
                              aliases, ever-bonded, the engram ledger (with lineage), membrane
                              labels, epochs, the cadence anchor, and the config. Derived objects
                              (the embedding matrix, the heat kernel, the membrane set) are NOT
                              stored — they rebuild deterministically. The chronicle is per-run
                              (an interpretability log, not durable state) and is not stored.
                              Since schema 5, `embedding_source` supplies the node vectors
                              separately during restore.
  snapshot_parts(state)       the body, its canonical text and its digest, encoded ONCE: the text
                              is what a caller stores, the digest is sha256 of exactly that text.
  restore(d, embedding_source=…) -> NGState
                              reconstruct a fully readable state, hydrating the active nodes'
                              vectors from `embedding_source` (cold nodes at rebirth, merged never);
                              the membrane set is re-formed lazily, on first read.
  resume(prev, new_nodes, new_activations, t_now) -> NGState
                              restore, then fold only events in (t_last, t_now], consolidating on
                              the SAME cadence grid (anchored to the stored genesis time).

Determinism (the acceptance criteria, see tests/test_ng_persistence.py):
  * JSON round-trip is exact — Python's json round-trips float64 losslessly. Embeddings do not
    travel through it: `embedding_source` hands back each node's ADMITTED vector (the node
    store's row through `contract.normalize_embedding`, the function admission applied to that
    same row), so a restored state computes with bit-identical vectors.
  * Pure identity: resume(snapshot(S), [], [], S.t_last) returns S unchanged (no new events,
    t_now == t_last ⇒ no extra consolidation).
  * Continuation ≡ genesis: resume(snapshot(replay(E≤t1, t1)), E∈(t1,t2], t2) is byte-identical
    to replay(E, t2) WHENEVER t1 is a genesis cadence instant (t1 = t0 + k·cadence). Off a
    cadence instant the checkpoint carries an extra consolidation at its own t_now.
    Exception: with recall activations in the log, bond phi and
    heat can differ from genesis in the last bits (~1e-16) while every structural field matches;
    tests/test_knn_persistence.py pins both halves. The kNN buckets (schema 4) round-trip
    losslessly, so they add no difference of their own.

Every field is validated at the boundary; a `digest` guards against silent corruption.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timedelta
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .contract import (Activation, EMBEDDING_DTYPE, ExpNode, HydrationMiss, PassthroughEmbedder, as_embedding,
                       as_utc, iso, merge_streams, replay_window, validate_inputs)
from .engram import Engram, EngramLedger
from .forgetting import ColdStorage
from .heat import HeatField
from ._kernel.knn import KnnBuckets
from .interpret import LineageProfile
from .pipeline import NGConfig, NGState, config_dict, fold_events
from .plasticity import Bond, BondGraph, _key
from .skills import Skill, SkillLedger
from .agents import AgentRole, RoleLedger
from .quality import QualityConfig
from .telemetry import TelemetryGates

SCHEMA_VERSION = 6       # v2: skill+role ledgers · v3: engram quality/contradiction + QualityConfig
#                          v4: persistent kNN buckets (`knn`)
#                          v5: no node embeddings, no inline digest
#                          v6: columnar bonds

#: `ids -> {id: admitted vector}`: where a restore reads the vectors a snapshot does not carry.
EmbeddingSource = Callable[[Sequence[str]], Mapping[str, object]]


# --------------------------------------------------------------------- leaf (de)serializers
def _frame_to_dict(frame: Optional[dict]) -> Optional[dict]:
    """JSON-safe copy of a node's frame: `TrajectoryTelemetry.from_frame` supports a `datetime`
    in frame["timestamp"] (see telemetry.py), which json.dumps cannot serialize verbatim."""
    if frame is None:
        return None
    f = dict(frame)
    ts = f.get("timestamp")
    if isinstance(ts, datetime):
        f["timestamp"] = iso(ts)
    return f


def _frame_from_dict(frame: Optional[dict]) -> Optional[dict]:
    """Inverse of `_frame_to_dict`: restore a serialized frame timestamp to a `datetime`."""
    if frame is None:
        return None
    f = dict(frame)
    ts = f.get("timestamp")
    if isinstance(ts, str):
        f["timestamp"] = as_utc(ts)
    return f


def _node_to_dict(n: ExpNode) -> dict:
    """A node WITHOUT its embedding (schema 5): the vector lives in the node store and is
    hydrated on restore through an `EmbeddingSource`."""
    return {
        "node_id": n.node_id,
        "text": n.text,
        "timestamp": iso(n.timestamp),
        "members": list(n.members),
        "frame": _frame_to_dict(n.frame),
        "metadata": dict(n.metadata),
    }


def _node_from_dict(d: dict) -> ExpNode:
    """Rebuild an ExpNode with no embedding; `restore` hydrates the ones it needs."""
    return ExpNode(node_id=d["node_id"], text=d["text"], timestamp=d["timestamp"],
                   embedding=None, members=list(d.get("members") or []),
                   frame=_frame_from_dict(d.get("frame")), metadata=dict(d.get("metadata") or {}))


def embedding_source_from(*collections: Iterable) -> EmbeddingSource:
    """An `EmbeddingSource` over in-memory nodes: ExpNode iterables, id->ExpNode mappings, or
    live NGStates (their active and cold nodes). Each node's `.embedding` is already the admitted
    vector, so it is handed back as is. For callers that hold the nodes they folded -- tests,
    offline harnesses, `resume(live_state)`; a fold with a separate embedding source reads the node store instead."""
    vectors: Dict[str, np.ndarray] = {}
    for coll in collections:
        if isinstance(coll, NGState):
            items = list(coll.nodes.values()) + list(coll.cold.nodes.values())
        elif isinstance(coll, Mapping):
            items = list(coll.values())
        else:
            items = list(coll)
        for n in items:
            if getattr(n, "embedding", None) is not None:
                vectors.setdefault(n.node_id, n.embedding)
    return lambda ids: {i: vectors[i] for i in ids if i in vectors}


#: The per-bond fields of a schema-6 snapshot, one array each, in bond order.
_BOND_COLUMNS = ("semantic", "phi", "born_t", "last_reinforced_t", "reinforcements", "telemetry")


def _bonds_to_columns(bonds: Iterable[Bond], ids: Sequence[str]) -> dict:
    """The bond table as COLUMNS: one array per field, in bond (dict) order, each endpoint a
    position into `ids` followed by `extra_ids` (endpoints outside the active set: cold nodes).

    Schema 5 wrote one object per bond, its field names and two string ids repeated for every
    bond: 40% of a 30k-claim snapshot (28.6 MB of 71) and most of the objects encoding and
    parsing walked. The values are the same floats and timestamps, written the same way, and
    the order is kept, since the bond table's order is the order the fold reads it in. `snn` is
    written only when some bond's factor moved, as schema 5 wrote it per bond."""
    pos = {nid: i for i, nid in enumerate(ids)}
    extra: List[str] = []
    a: List[int] = []
    b: List[int] = []
    col: Dict[str, list] = {k: [] for k in _BOND_COLUMNS}
    snn: List[float] = []
    stamp: Dict[datetime, str] = {}

    def at(nid: str) -> int:
        p = pos.get(nid)
        if p is None:
            p = pos[nid] = len(pos)
            extra.append(nid)
        return p

    def iso_of(t: Optional[datetime]) -> Optional[str]:
        if t is None:
            return None
        s = stamp.get(t)
        if s is None:
            s = stamp[t] = iso(t)
        return s

    for bond in bonds:
        a.append(at(bond.a_id))
        b.append(at(bond.b_id))
        col["semantic"].append(float(bond.semantic))
        col["phi"].append(float(bond.phi))
        col["born_t"].append(iso_of(bond.born_t))
        col["last_reinforced_t"].append(iso_of(bond.last_reinforced_t))
        col["reinforcements"].append(int(bond.reinforcements))
        col["telemetry"].append(float(bond.telemetry))
        snn.append(float(bond.snn))
    out = {"extra_ids": extra, "a": a, "b": b, **col}
    if any(s != 1.0 for s in snn):
        out["snn"] = snn
    return out


def _bonds_from_columns(c: dict, ids: Sequence[str]) -> List[Bond]:
    """Inverse of `_bonds_to_columns`, in the stored order. Refuses a ragged or out-of-range
    table rather than pairing the wrong endpoints."""
    table = list(ids) + list(c["extra_ids"])
    n = len(c["a"])
    cols = [c["b"]] + [c[k] for k in _BOND_COLUMNS] + ([c["snn"]] if "snn" in c else [])
    if any(len(v) != n for v in cols):
        raise ValueError("snapshot bond columns have different lengths")
    if n and (min(min(c["a"]), min(c["b"])) < 0 or max(max(c["a"]), max(c["b"])) >= len(table)):
        raise ValueError("snapshot bond endpoints point outside the node table")
    parsed: Dict[str, datetime] = {}

    def when(s: Optional[str]) -> Optional[datetime]:
        if not s:
            return None
        t = parsed.get(s)
        if t is None:
            t = parsed[s] = as_utc(s)
        return t

    snn = c.get("snn")
    return [Bond(a_id=table[c["a"][i]], b_id=table[c["b"][i]], semantic=float(c["semantic"][i]),
                 phi=float(c["phi"][i]), born_t=when(c["born_t"][i]),
                 last_reinforced_t=when(c["last_reinforced_t"][i]),
                 reinforcements=int(c["reinforcements"][i]), telemetry=float(c["telemetry"][i]),
                 snn=float(snn[i]) if snn is not None else 1.0)
            for i in range(n)]


def _engram_to_dict(e: Engram) -> dict:
    return {
        "engram_id": e.engram_id, "born_t": iso(e.born_t), "member_ids": list(e.member_ids),
        "summary": e.summary, "core_id": e.core_id, "memory_class": e.memory_class,
        "status": e.status, "permeability": float(e.permeability), "strength": float(e.strength),
        "peak_strength": float(e.peak_strength), "heat": float(e.heat),
        "quality": float(e.quality), "quality_verdict": e.quality_verdict,
        "contradiction": bool(e.contradiction), "contradiction_reason": e.contradiction_reason,
        "contradiction_split": [list(g) for g in e.contradiction_split],
        "strength_history": [[t, float(s)] for t, s in e.strength_history],
        "changelog": [asdict(c) for c in e.changelog],
    }


def _engram_from_dict(d: dict) -> Engram:
    return Engram(
        engram_id=d["engram_id"], born_t=as_utc(d["born_t"]), member_ids=list(d["member_ids"]),
        summary=d["summary"], core_id=d["core_id"], memory_class=d["memory_class"],
        status=d["status"], permeability=float(d["permeability"]), strength=float(d["strength"]),
        peak_strength=float(d["peak_strength"]), heat=float(d["heat"]),
        quality=float(d.get("quality", 0.0)), quality_verdict=d.get("quality_verdict", ""),
        contradiction=bool(d.get("contradiction", False)),
        contradiction_reason=d.get("contradiction_reason", ""),
        contradiction_split=[list(g) for g in d.get("contradiction_split", [])],
        strength_history=[(t, float(s)) for t, s in d["strength_history"]],
        changelog=[LineageProfile(**c) for c in d["changelog"]],
    )


def _skill_to_dict(s: Skill) -> dict:
    return {
        "skill_id": s.skill_id, "title": s.title, "steps": list(s.steps),
        "engram_ids": list(s.engram_ids), "member_ids": list(s.member_ids),
        "strength": float(s.strength), "epochs_stable": int(s.epochs_stable),
        "born_t": iso(s.born_t), "status": s.status, "prose_source": s.prose_source,
        "quality": float(s.quality), "peak_quality": float(s.peak_quality),
        "quality_history": [[t, float(q)] for t, q in s.quality_history],
        "changelog": [asdict(c) for c in s.changelog], "lifecycle": s.lifecycle,
    }


def _skill_from_dict(d: dict) -> Skill:
    return Skill(
        skill_id=d["skill_id"], title=d["title"], steps=list(d["steps"]),
        engram_ids=list(d["engram_ids"]), member_ids=list(d["member_ids"]),
        strength=float(d["strength"]), epochs_stable=int(d["epochs_stable"]),
        born_t=as_utc(d["born_t"]), status=d["status"], prose_source=d["prose_source"],
        quality=float(d["quality"]), peak_quality=float(d["peak_quality"]),
        quality_history=[(t, float(q)) for t, q in d["quality_history"]],
        changelog=[LineageProfile(**c) for c in d["changelog"]], lifecycle=d["lifecycle"])


def _role_to_dict(r: AgentRole) -> dict:
    return {
        "role_id": r.role_id, "title": r.title, "mandate": r.mandate,
        "engram_ids": list(r.engram_ids), "skill_ids": list(r.skill_ids),
        "member_ids": list(r.member_ids), "sigma_c": dict(r.sigma_c),
        "centroid": [float(x) for x in r.centroid], "strength": float(r.strength),
        "born_t": iso(r.born_t), "status": r.status, "prose_source": r.prose_source,
        "competency": float(r.competency), "peak_competency": float(r.peak_competency),
        "competency_history": [[t, float(c)] for t, c in r.competency_history],
        "changelog": [asdict(c) for c in r.changelog], "lifecycle": r.lifecycle,
    }


def _role_from_dict(d: dict) -> AgentRole:
    return AgentRole(
        role_id=d["role_id"], title=d["title"], mandate=d["mandate"],
        engram_ids=list(d["engram_ids"]), skill_ids=list(d["skill_ids"]),
        member_ids=list(d["member_ids"]), sigma_c=dict(d["sigma_c"]),
        centroid=[float(x) for x in d["centroid"]], strength=float(d["strength"]),
        born_t=as_utc(d["born_t"]), status=d["status"], prose_source=d["prose_source"],
        competency=float(d["competency"]), peak_competency=float(d["peak_competency"]),
        competency_history=[(t, float(c)) for t, c in d["competency_history"]],
        changelog=[LineageProfile(**c) for c in d["changelog"]], lifecycle=d["lifecycle"])


def _cfg_to_dict(cfg: NGConfig) -> dict:
    # `config_dict`, not bare `asdict`: an opt-in knob that is off is left out, so the snapshot of a
    # fold that does not use it is the one an engine from before the knob would have written.
    return config_dict(cfg)


def _cfg_from_dict(cd: dict, *, legacy_snapshot: bool = False) -> NGConfig:
    # asdict() flattened the nested dataclasses (TelemetryGates, QualityConfig) to plain dicts;
    # rebuild them so the restored config behaves as objects (e.g. cfg.quality.good), not dicts.
    kwargs = dict(cd)
    # A snapshot serialized before `membrane_fold` existed can only have been folded FLAT — that
    # was the only former. Without this the field's own (now recursive) default would restore over
    # a flat `label_of`, reporting membranes that disagree with the persisted labels, and nothing
    # would raise. New job configs also use this decoder: omitted fields there take current
    # defaults, so only restore opts into the historical fallback.
    if legacy_snapshot:
        kwargs.setdefault("membrane_fold", "flat")
    tele = kwargs.pop("telemetry", None)
    if tele is not None:
        kwargs["telemetry"] = TelemetryGates(**tele)
    q = kwargs.pop("quality", None)
    if q is not None:
        kwargs["quality"] = QualityConfig(**q) if isinstance(q, dict) else q
    return NGConfig(**kwargs)


# --------------------------------------------------------------------- digest / integrity
def _canonical(d: dict) -> str:
    """Deterministic JSON of the state, excluding the digest field itself. This IS the stored
    snapshot text (`snapshot_parts`), so a digest of a dict and a digest of the stored bytes are
    one number."""
    return json.dumps({k: v for k, v in d.items() if k != "digest"},
                      sort_keys=True, ensure_ascii=False)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest(d: dict) -> str:
    return _sha256(_canonical(d))


def load_snapshot(text: str, expected_digest: Optional[str] = None) -> dict:
    """Parse stored snapshot text, verifying it BY ITS BYTES first when a digest is given.

    Hashing canonical snapshot bytes avoids re-encoding the entire parsed dictionary."""
    if expected_digest is not None and _sha256(text) != expected_digest:
        raise ValueError("NG snapshot digest mismatch — the stored text is corrupt or altered")
    return json.loads(text)


# --------------------------------------------------------------------- snapshot / restore
def snapshot(state: NGState) -> dict:
    """The living engram space as a JSON-safe dict carrying its own `digest` (library and test
    form; a stored checkpoint is `snapshot_parts`' text, with the digest kept beside it)."""
    body, _, d = snapshot_parts(state)
    body["digest"] = d
    return body


def snapshot_parts(state: NGState) -> Tuple[dict, str, str]:
    """`(body, text, digest)`: the state built once, encoded ONCE (canonical, sorted keys), and
    digested from that same text. A caller stores `text` verbatim and keeps `digest` beside it;
    the next restore verifies the bytes against it (`load_snapshot`) and parses them once.

    For a caller that wants the dict. One that stores only the text uses `snapshot_text`, which
    never builds the whole dict."""
    body = _snapshot_body(state)
    text = _canonical(body)
    return body, text, _sha256(text)


#: The top-level keys whose value is `{node_id: node}`. `snapshot_text` encodes these one node at
#: a time; they are most of a snapshot.
_NODE_MAPS = ("nodes", "merged")


def snapshot_text(state: NGState) -> Tuple[str, str]:
    """`(text, digest)`, the same bytes and the same digest as `snapshot_parts`, without ever
    holding the whole state as one JSON-safe dict beside the text and a UTF-8 copy of it.

    `snapshot_parts` builds the body (a dict per node, a boxed number per kNN slot), encodes all
    of it, then encodes the text again to hash it: three forms of the state alive at once, on
    top of the state itself. Here each top-level section is built, encoded, hashed and dropped
    before the next one is built, and the two node maps go one node at a time.

    BYTE-IDENTICAL BY CONSTRUCTION, and by test. `_canonical` is `json.dumps(sort_keys=True,
    ensure_ascii=False)` with the default separators: top-level keys in sorted order, `", "`
    between items and `": "` after a key. That is exactly what is written here, and each value
    is encoded by the same call with the same arguments, so nesting sorts as it always did.
    `tests/test_snapshot_sectioned.py` holds the two equal on states with cold, merged and
    non-ASCII nodes; a snapshot is verified by its bytes, so a difference here is a checkpoint
    no build can resume."""
    sections = _snapshot_sections(state)
    hasher = hashlib.sha256()
    parts: List[str] = []

    def emit(chunk: str) -> None:
        hasher.update(chunk.encode("utf-8"))
        parts.append(chunk)

    def encode(value) -> str:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)

    def emit_node_map(nodes: Dict[str, ExpNode]) -> None:
        emit("{")
        for position, node_id in enumerate(sorted(nodes)):
            emit(("" if position == 0 else ", ")
                 + json.dumps(node_id, ensure_ascii=False) + ": " + encode(_node_to_dict(nodes[node_id])))
        emit("}")

    emit("{")
    for position, key in enumerate(sorted(sections)):
        emit(("" if position == 0 else ", ") + json.dumps(key, ensure_ascii=False) + ": ")
        if key in _NODE_MAPS:
            emit_node_map(sections[key])
        elif key == "cold":
            # {"nodes": {...}, "records": {...}}, its two keys already in sorted order.
            emit('{"nodes": ')
            emit_node_map(state.cold.nodes)
            emit(', "records": ' + encode({nid: dict(r) for nid, r in state.cold.records.items()}) + "}")
        else:
            emit(encode(sections[key]()))
    emit("}")
    return "".join(parts), hasher.hexdigest()


def _snapshot_body(state: NGState) -> dict:
    """Serialize the living engram space to a JSON-safe dict (durable state only)."""
    sections = _snapshot_sections(state)
    return {key: ({nid: _node_to_dict(n) for nid, n in value.items()} if key in _NODE_MAPS
                  else value())
            for key, value in sections.items()}


def _snapshot_sections(state: NGState) -> dict:
    """The snapshot, one top-level key at a time: a builder for each value, or for the two node
    maps the `{node_id: ExpNode}` itself. ONE table behind both `_snapshot_body` (the dict) and
    `snapshot_text` (the text), so the two cannot come to hold different keys."""
    # `_bonds_to_columns` writes `phi` AS STORED and the schema carries no decay clock, so decay
    # that `decay_deferred` has banked but not yet written would be silently dropped by the
    # round-trip -- a snapshot taken one half-life into a pending interval would persist
    # phi=1.0 where the fold was already using 0.5. Settling here makes the round-trip exact
    # regardless of when a caller snapshots, instead of relying on `replay` always ending on a
    # consolidation tick. A no-op when nothing is pending, which is every call site today.
    state.bonds.settle()
    # The same for a binned heat field: a snapshot holds h with its bin closed, and no
    # queue, so a restore starts from a field that owes nothing.
    state.sync_heat()
    return {
        "schema_version": lambda: SCHEMA_VERSION,
        "t_last": lambda: iso(state.t_last) if state.t_last else None,
        "t_genesis": lambda: iso(state._t_genesis) if state._t_genesis else (
            iso(state.t_last) if state.t_last else None),
        "epochs": lambda: int(state.epochs),
        "cfg": lambda: _cfg_to_dict(state.cfg),
        "ids": lambda: list(state.ids),
        "nodes": state.nodes,
        # aligned to `ids`, neighbours as positions in it: the next fold refreshes only new rows
        "knn": lambda: state.knn.to_dict(),
        "bonds": lambda: _bonds_to_columns(state.bonds.bonds.values(), state.ids),
        "graveyard": lambda: [list(k) for k in sorted(state.bonds.graveyard)],
        "heat": lambda: {
            "h": [float(x) for x in state.heat.h],
            "half_life_days": float(state.heat.half_life_days),
            "diffusion_rate": float(state.heat.diffusion_rate),
        },
        "cold": lambda: {
            "nodes": {nid: _node_to_dict(n) for nid, n in state.cold.nodes.items()},
            "records": {nid: dict(r) for nid, r in state.cold.records.items()},
        },
        "alias": lambda: dict(state.alias),
        "merged": state.merged,
        "ever_bonded": lambda: sorted(state.ever_bonded),
        "ledger": lambda: {
            "jaccard_match": float(state.ledger.jaccard_match),
            "min_membrane_size": int(state.ledger.min_membrane_size),
            "_counter": int(state.ledger._counter),
            "engrams": {eid: _engram_to_dict(e) for eid, e in state.ledger.engrams.items()},
        },
        "label_of": lambda: dict(state.label_of),
        "engram_of_membrane": lambda: {str(k): v for k, v in state.engram_of_membrane.items()},
        "skill_ledger": lambda: {
            "match_jaccard": float(state.skill_ledger.match_jaccard),
            "_counter": int(state.skill_ledger._counter),
            "skills": {sid: _skill_to_dict(s) for sid, s in state.skill_ledger.skills.items()},
        },
        "role_ledger": lambda: {
            "match_jaccard": float(state.role_ledger.match_jaccard),
            "_counter": int(state.role_ledger._counter),
            "roles": {rid: _role_to_dict(r) for rid, r in state.role_ledger.roles.items()},
        },
    }


def restore(d: dict, cfg: Optional[NGConfig] = None, verify: bool = True,
            embedding_source: Optional[EmbeddingSource] = None, *,
            consume: bool = False) -> NGState:
    """Reconstruct a fully-readable NGState from a snapshot dict.

    `consume=True` is for a caller that will not read `d` again: each large section is removed
    from `d` as soon as the state has been rebuilt from it, so the parsed snapshot shrinks while
    the state grows instead of standing beside it for as long as anything still names `d`. A
    parsed snapshot is several times its text in Python objects (146 MiB for a 23 MB snapshot
    of 10,000 nodes), and the fold's pass used to keep it through the whole fold. The state
    built is the same either way; `d` is left with its small scalars. On an exception part-way
    `d` is partly consumed, so such a caller must not retry from it.

    `cfg` overrides the stored config (they must be compatible); `verify` checks an inline
    `digest` (the dict form; stored text is verified by its bytes in `load_snapshot`).
    `embedding_source` supplies the vectors the snapshot does not carry: the active nodes' are
    read here, in one batch; a cold node's only if a recall reborns it; a merged droplet's never
    (nothing reads it). A missing vector raises `HydrationMiss`. The membrane set is re-formed
    lazily from the restored bonds, on first read.
    """
    if verify and "digest" in d and digest(d) != d["digest"]:
        raise ValueError("NG snapshot digest mismatch — the state dict is corrupt or altered")
    if d.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported NG snapshot schema_version {d.get('schema_version')!r} "
                         f"(this build reads {SCHEMA_VERSION})")

    stored_cfg = _cfg_from_dict(d["cfg"], legacy_snapshot=True)
    if cfg is not None and cfg.membrane_fold != stored_cfg.membrane_fold:
        raise ValueError(
            f"membrane_fold={cfg.membrane_fold!r} is incompatible with the snapshot's "
            f"membrane_fold={stored_cfg.membrane_fold!r}; keep the stored mode to resume, "
            "or rebuild from source nodes to change modes"
        )
    # The capped stage is part of how the stored membranes were formed, exactly as the
    # fold mode is: resuming under another cap or co-session weight would re-form membranes the
    # labels and engrams of this snapshot were never built from.
    if cfg is not None and (
            cfg.membrane_token_cap != stored_cfg.membrane_token_cap
            or (cfg.membrane_token_cap is not None
                and cfg.cosession_beta != stored_cfg.cosession_beta)):
        raise ValueError(
            f"membrane_token_cap={cfg.membrane_token_cap!r} (cosession_beta="
            f"{cfg.cosession_beta!r}) is incompatible with the snapshot's membrane_token_cap="
            f"{stored_cfg.membrane_token_cap!r} (cosession_beta={stored_cfg.cosession_beta!r}); "
            "keep the stored cap to resume, or rebuild from source nodes to change it")
    # The gate's thread count can decide how its product is summed, so a resume at another
    # count could mix two summation orders in one state that no genesis produces.
    if cfg is not None and cfg.novelty_gate_threads != stored_cfg.novelty_gate_threads:
        raise ValueError(
            f"novelty_gate_threads={cfg.novelty_gate_threads!r} is incompatible with the snapshot's "
            f"novelty_gate_threads={stored_cfg.novelty_gate_threads!r}; keep the stored count to "
            "resume, or rebuild from source nodes to change it")
    cfg = cfg or stored_cfg
    state = NGState(cfg)

    def done(*keys: str) -> None:
        if consume:
            for key in keys:
                d.pop(key, None)

    state.ids = list(d["ids"])
    state.nodes = {nid: _node_from_dict(nd) for nid, nd in d["nodes"].items()}
    done("nodes")
    state.embedding_source = embedding_source
    if state.ids:
        vecs = state.hydrate_embeddings(state.ids)
        for nid in state.ids:
            state.nodes[nid].embedding = vecs[nid]
        # Restore owns this fresh buffer. The public emb setter deliberately copies
        # caller-owned arrays; vstack -> setter retained two complete scope matrices.
        n = len(state.ids)
        state._emb_buf = np.empty((max(16, n), len(vecs[state.ids[0]])), dtype=EMBEDDING_DTYPE)
        state._emb_n = n
        for i, nid in enumerate(state.ids):
            state._emb_buf[i] = vecs[nid]
    state.knn = KnnBuckets.from_dict(d["knn"], len(state.ids))
    done("knn")
    if state.knn.width != cfg.knn_width:
        raise ValueError(f"snapshot kNN bucket width {state.knn.width} does not match "
                         f"max(k, snn_k) + knn_slack = {cfg.knn_width}")

    bonds = BondGraph()
    for b in _bonds_from_columns(d["bonds"], d["ids"]):
        bonds.bonds[_key(b.a_id, b.b_id)] = b
    bonds.graveyard = set(tuple(k) for k in d["graveyard"])
    state.bonds = bonds
    done("bonds", "graveyard", "ids")

    heat = HeatField(len(state.ids), d["heat"]["half_life_days"], d["heat"]["diffusion_rate"],
                     cfg.heat_bin_days)
    h = np.asarray(d["heat"]["h"], dtype=np.float64)
    if h.size != len(state.ids):
        raise ValueError(f"heat vector ({h.size}) misaligned with active ids ({len(state.ids)})")
    heat.h = h
    state.heat = heat
    done("heat")

    cold = ColdStorage()
    cold.nodes = {nid: _node_from_dict(nd) for nid, nd in d["cold"]["nodes"].items()}
    cold.records = {nid: dict(r) for nid, r in d["cold"]["records"].items()}
    state.cold = cold

    state.alias = dict(d["alias"])
    state.merged = {nid: _node_from_dict(nd) for nid, nd in d["merged"].items()}
    state.ever_bonded = set(d["ever_bonded"])
    done("cold", "alias", "merged", "ever_bonded")

    ledger = EngramLedger(d["ledger"]["jaccard_match"], d["ledger"]["min_membrane_size"])
    ledger._counter = int(d["ledger"]["_counter"])
    ledger.engrams = {eid: _engram_from_dict(ed) for eid, ed in d["ledger"]["engrams"].items()}
    state.ledger = ledger

    state.label_of = dict(d["label_of"])
    state._lab_dirty = True
    state.engram_of_membrane = {int(k): v for k, v in d["engram_of_membrane"].items()}
    done("ledger", "label_of", "engram_of_membrane")

    sl = d.get("skill_ledger", {})
    skl = SkillLedger(sl.get("match_jaccard", 0.3))
    skl._counter = int(sl.get("_counter", 0))
    skl.skills = {sid: _skill_from_dict(sd) for sid, sd in sl.get("skills", {}).items()}
    state.skill_ledger = skl
    rl = d.get("role_ledger", {})
    rll = RoleLedger(rl.get("match_jaccard", 0.3))
    rll._counter = int(rl.get("_counter", 0))
    rll.roles = {rid: _role_from_dict(rd) for rid, rd in rl.get("roles", {}).items()}
    state.role_ledger = rll
    del sl, rl
    done("skill_ledger", "role_ledger")

    state.t_last = as_utc(d["t_last"]) if d.get("t_last") else None
    state._t_genesis = as_utc(d["t_genesis"]) if d.get("t_genesis") else state.t_last
    state.epochs = int(d["epochs"])
    state._kernel_dirty = True

    # The membrane set (derived) is re-formed from these bonds on FIRST READ, through the same
    # `form_membranes_for` the fold uses (`label_of` above was restored from the snapshot, so a
    # flat rebuild over recursively-folded labels would disagree with them silently). A resume
    # that consolidates sets it itself and never pays for this one.
    state._membranes_stale = True
    return state


# --------------------------------------------------------------------- resume (incremental fold)
def resume(prev, new_exp_nodes: Sequence[ExpNode] = (),
           new_activations: Sequence[Activation] = (), t_now=None,
           cfg: Optional[NGConfig] = None, embedder=None,
           embedding_source: Optional[EmbeddingSource] = None,
           retention_probe: bool = False, *, consume: bool = False) -> NGState:
    """Continue an engram space from a snapshot, folding ONLY events after the checkpoint.

    `consume=True` lets the restore empty a snapshot DICT as it reads it (`restore`); it has no
    effect on a live state passed as `prev`.

    `prev` is a snapshot dict (or a live NGState, which is snapshotted first and, absent an
    `embedding_source`, hydrated from its own nodes). New exp-nodes / activations must be
    timestamped strictly after the checkpoint's t_last. Consolidation ticks fire on the same
    cadence grid as genesis (anchored to the stored genesis time), plus a terminal consolidation
    at t_now when t_now advances past the checkpoint. `retention_probe` is `replay`'s.
    """
    if isinstance(prev, dict):
        d = prev
    else:
        d = snapshot(prev)
        embedding_source = embedding_source or embedding_source_from(prev)
        consume = True                      # ours, built a line ago
    state = restore(d, cfg=cfg, embedding_source=embedding_source, consume=consume)
    del d
    state.retention_probe = retention_probe
    cfg = state.cfg
    embedder = embedder or PassthroughEmbedder()

    t_last = state.t_last
    t_genesis = state._t_genesis or t_last
    t_now = as_utc(t_now) if t_now is not None else t_last
    if t_now < t_last:
        raise ValueError("resume cannot run backwards: t_now precedes the checkpoint's t_last")

    new_nodes = list(new_exp_nodes)
    new_acts = list(new_activations)
    validate_inputs(new_nodes, new_acts)          # internal consistency of the incoming batch
    events = replay_window(merge_streams(new_nodes, new_acts), t_now)
    early = [e for e in events if e[0] <= t_last]
    if early:
        raise ValueError(f"resume received {len(early)} event(s) at or before the checkpoint "
                         f"t_last={iso(t_last)}; incremental events must be strictly after it "
                         f"(the past is already consolidated into the snapshot)")

    # Cadence ticks strictly inside (t_last, t_now], on the genesis grid, + a terminal t_now.
    ticks: List = []
    if cfg.consolidate_every_days > 0:
        k = 1
        while True:
            try:
                tk = t_genesis + timedelta(days=cfg.consolidate_every_days * k)
            except OverflowError:
                break
            if tk >= t_now:
                break
            if tk > t_last:
                ticks.append(tk)
            k += 1
    if t_now > t_last:
        ticks.append(t_now)

    merged = []
    for seq, (t, kind, obj) in enumerate(events):
        merged.append((t, 0 if kind == "arrival" else 1, seq, kind, obj))
    for seq, t in enumerate(ticks):
        merged.append((t, 2, seq, "consolidate", None))
    merged.sort(key=lambda e: (e[0], e[1], e[2]))

    # The same loop genesis runs (`pipeline.fold_events`), so the batched novelty gate cuts its
    # batches where the genesis did and a resumed fold stays byte-identical to it.
    fold_events(state, merged, embedder)
    state.t_last = t_now
    return state
