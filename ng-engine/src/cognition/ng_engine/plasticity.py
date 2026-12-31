"""NG — exp-node bonds with bounded Hebbian plasticity.

A bond is an undirected edge between two exp-nodes with TWO factors, kept separate for
interpretability:

  semantic     the fixed affinity the bond was born with (max(0, cosine) of the embeddings —
               "how alike the two experiences are"). Never changes.
  plasticity   φ ∈ (0, φ_max], born at 1.0. Strengthens when both endpoints are hot at the
               same time (Hebbian: experiences relived together consolidate together) and
               decays toward 0 between reinforcements. The effective bond weight the heat
               kernel sees is semantic × φ.

Stability disciplines (mandatory — raw Hebbian is the classic unstable rule):
  - HOMEOSTATIC CAP: φ ← min(φ_max, φ + η·h_i·h_j). Bounded reinforcement means the
    hot→stronger→hotter feedback loop saturates instead of running away (same discipline as
    v2's tanh salience-mass).
  - Reinforcement NEVER creates structure: it only strengthens existing bonds. New structure
    comes from sparks (novelty.py); this keeps plasticity linear-in-edges and auditable.

Every bond carries its own record (born, last reinforced, reinforcement count), so the
answer to "why are these two experiences still bonded?" is always one lookup away.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from .contract import iso
from .interpret import BondProfile

_REINFORCE_EPS = 1e-9      # co-heat below this is not a reinforcement (bookkeeping noise floor)


@dataclass
class Bond:
    """One undirected bond. Node identity is by STABLE id (never positional index), so the
    bond table survives node admission/detachment without re-indexing bugs."""
    a_id: str
    b_id: str
    semantic: float
    phi: float = 1.0
    born_t: Optional[datetime] = None
    last_reinforced_t: Optional[datetime] = None
    reinforcements: int = 0
    telemetry: float = 1.0            # composite typed-telemetry edge factor Π_r g_r (1.0 = off);
    #                                  set by the consolidation semantic refresh, symmetric & ≥0.
    #: `BondGraph._decay_clock` reading at which `phi` was last made real. Deferred decay is
    #: owed only for the interval since -- a bond born mid-epoch must NOT be charged for decay
    #: that elapsed before it existed. See `BondGraph.decay_deferred`.
    decay_clock: float = 0.0
    snn: float = 1.0                  # shared-nearest-neighbour factor in [floor, 1] (1.0 = off);
    #                                  written by `pipeline` when `NGConfig.snn_k` > 0.

    @property
    def effective(self) -> float:
        # W_eff = semantic × plasticity × telemetry × snn (all symmetric nonnegative ⇒ L stays PSD).
        #
        # READS `phi` AS STORED, so it does NOT include decay `decay_deferred` has banked but
        # not yet written. It equals the weight `BondGraph.effective_W` reports only when the
        # graph is settled. Callers that touch Bond objects directly (`agents._bridge_edges`,
        # `induce_agent_roles`) are correct today because they run inside `_consolidate`, which
        # calls `BondGraph.settle()` before the slow phase; anything reading this from a NEW
        # call site has to settle first or it will read a stale, too-high weight.
        return self.semantic * self.phi * self.telemetry * self.snn

    def profile(self) -> BondProfile:
        return BondProfile(
            a_id=self.a_id, b_id=self.b_id, semantic=round(self.semantic, 4),
            plasticity=round(self.phi, 4), effective=round(self.effective, 4),
            born_t=iso(self.born_t) if self.born_t else "",
            last_reinforced_t=iso(self.last_reinforced_t) if self.last_reinforced_t else None,
            reinforcements=self.reinforcements)


def _key(a: str, b: str) -> Tuple[str, str]:
    return (a, b) if a <= b else (b, a)


class BondGraph:
    """The bond table: canonical undirected edges keyed by (min_id, max_id).

    Carries a GRAVEYARD of pairs broken by neglect: a pruned bond cannot be resurrected by
    the routine semantic (k-NN) refresh — embeddings never change, so without the graveyard
    every broken bond would re-form at the next consolidation and forgetting would be
    structurally impossible. Only EVIDENCE re-wires a broken pair: sparks and rebirths add
    with force=True."""

    def __init__(self):
        self.bonds: Dict[Tuple[str, str], Bond] = {}
        self.graveyard: set = set()          # pairs broken by neglect (prune)
        #: Half-life the accrued days were measured against; a change forces a settle.
        self._half_life_days: Optional[float] = None
        #: Monotonic total of decay-days ever accrued. Each bond owes decay for
        #: `_decay_clock - bond.decay_clock` days. See `decay_deferred`.
        self._decay_clock: float = 0.0
        # --- array mirror of the five weight fields; see `effective_W` for why it exists ---
        self._ord: Dict[str, int] = {}                    # node id -> stable ordinal
        self._row_of: Dict[Tuple[str, str], int] = {}      # bond key -> row in the arrays
        self._keys: List[Tuple[str, str]] = []             # row -> bond key (inverse of _row_of)
        self._m = 0                                        # rows in use
        self._rows_dirty = False                           # set when the bond SET changed
        self._a_ord = np.empty(0, dtype=np.int64)
        self._b_ord = np.empty(0, dtype=np.int64)
        self._sem = np.empty(0, dtype=np.float64)
        self._phi = np.empty(0, dtype=np.float64)
        self._tel = np.empty(0, dtype=np.float64)
        self._snn = np.empty(0, dtype=np.float64)
        self._stamp = np.empty(0, dtype=np.float64)

    # ------------------------------------------------------- array mirror (private)
    def _ordinal(self, nid: str) -> int:
        o = self._ord.get(nid)
        if o is None:
            o = len(self._ord)
            self._ord[nid] = o
        return o

    def _reserve(self, need: int) -> None:
        cap = self._a_ord.size
        if need <= cap:
            return
        cap = max(16, cap * 2, need)
        self._a_ord = np.resize(self._a_ord, cap)
        self._b_ord = np.resize(self._b_ord, cap)
        self._sem = np.resize(self._sem, cap)
        self._phi = np.resize(self._phi, cap)
        self._tel = np.resize(self._tel, cap)
        self._snn = np.resize(self._snn, cap)
        self._stamp = np.resize(self._stamp, cap)

    def _append_row(self, k: Tuple[str, str], b: Bond) -> None:
        i = self._m
        self._reserve(i + 1)
        self._a_ord[i] = self._ordinal(b.a_id)
        self._b_ord[i] = self._ordinal(b.b_id)
        self._sem[i] = b.semantic
        self._phi[i] = b.phi
        self._tel[i] = b.telemetry
        self._snn[i] = b.snn
        self._stamp[i] = b.decay_clock
        self._row_of[k] = i
        del self._keys[i:]
        self._keys.append(k)
        self._m = i + 1

    def _rebuild_rows(self) -> None:
        """Rebuild the mirror from `self.bonds`. The fallback whenever the bond SET changed
        outside `add` -- prune, detachment, or a snapshot restore writing the dict directly."""
        self._row_of.clear()
        self._keys.clear()
        self._rows_dirty = False
        self._m = 0
        self._reserve(len(self.bonds))
        for k, b in self.bonds.items():
            self._append_row(k, b)

    def _rows_valid(self) -> bool:
        """Cheap O(1) invariant, both halves load-bearing. The flag catches removals, which
        `add` could otherwise mask -- prune one bond and add another and the COUNT matches again
        while the mirror still holds the pruned row. The count catches set changes that never
        told the mirror at all, such as `persistence` restoring a snapshot by assigning into
        `.bonds` directly (which builds into a FRESH graph, so the count moves off `_m == 0`).

        What it deliberately does NOT catch, because no O(1) check can and nothing in this
        package does either: an out-of-band write that leaves `len(self.bonds)` unchanged --
        REPLACING an existing key's Bond object (the mirror keeps reporting the old weights),
        or a bare `del` plus a bare insert of a different key (`_row_of` then names a key that
        is gone, and `_settle`/`reinforce` raise KeyError on it). Every mutation path INSIDE
        this class flags or mirrors itself, so the only way to reach either is to mutate
        `.bonds` directly on a graph the mirror has already been populated for. Don't."""
        return not self._rows_dirty and len(self.bonds) == self._m

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_semantic(cls, W: sp.spmatrix, ids: Sequence[str], t: datetime) -> "BondGraph":
        """Bonds from a symmetric nonnegative affinity matrix (e.g. v2 build_weights)."""
        g = cls()
        coo = sp.coo_matrix(W)
        coo.sum_duplicates()               # an unsummed COO would double-count a pair's affinity
        for i, j, w in zip(coo.row, coo.col, coo.data):
            if i < j and w > 0:
                g.add(ids[int(i)], ids[int(j)], float(w), t)
        return g

    def add(self, a_id: str, b_id: str, semantic: float, t: datetime,
            phi: float = 1.0, force: bool = False) -> Optional[Bond]:
        """Add / refresh a bond. Pairs in the graveyard are refused unless `force=True`
        (evidence-driven re-wiring: sparks, rebirths). Returns None when refused."""
        if a_id == b_id:
            raise ValueError(f"an exp-node cannot bond with itself ({a_id!r})")
        if not np.isfinite(semantic) or semantic <= 0:
            raise ValueError(f"bond {a_id}—{b_id} needs a positive finite semantic affinity")
        if not np.isfinite(phi) or phi <= 0:
            raise ValueError(f"bond {a_id}—{b_id} needs a positive finite plasticity phi")
        k = _key(a_id, b_id)
        if k in self.graveyard:
            if not force:
                return None
            self.graveyard.discard(k)          # evidence resurrects; the record starts fresh
        if k in self.bonds:                    # re-wiring an existing pair refreshes semantics,
            b = self.bonds[k]                  # keeps accumulated plasticity (consolidation
            b.semantic = max(b.semantic, semantic)   # survives topology refreshes)
            if self._rows_valid():
                self._sem[self._row_of[k]] = b.semantic
            return b
        b = Bond(a_id=k[0], b_id=k[1], semantic=float(semantic), phi=float(phi), born_t=t,
                 decay_clock=self._decay_clock)   # owes nothing for decay that predates it
        valid = self._rows_valid()      # test BEFORE the insert, which changes the count
        self.bonds[k] = b
        if valid:
            self._append_row(k, b)      # grow the mirror in step rather than invalidating it
        return b

    def add_many(self, a_ids: Sequence[str], b_ids: Sequence[str], semantics,
                 t: datetime) -> List[Optional[Bond]]:
        """`[self.add(a, b, s, t) for a, b, s in zip(...)]`, in that order and with the same
        result -- same bonds, same dict order, same mirror -- for the consolidation refresh,
        which re-adds every k-NN pair each epoch. Validation runs once over the whole
        batch, and BEFORE any write: a bad entry raises with the graph untouched, where the loop
        would have applied the entries before it. Never forces (sparks use `add`)."""
        sem = np.asarray(semantics, dtype=np.float64)
        if not (len(a_ids) == len(b_ids) == sem.size):
            raise ValueError("a_ids, b_ids and semantics must align")
        bad = ~(np.isfinite(sem) & (sem > 0))
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            raise ValueError(f"bond {a_ids[i]}—{b_ids[i]} needs a positive finite semantic affinity")
        for a, b in zip(a_ids, b_ids):
            if a == b:
                raise ValueError(f"an exp-node cannot bond with itself ({a!r})")
        # `add` tests `_rows_valid` per call; one test is the same answer for the whole batch:
        # a valid mirror stays valid (each new bond is appended to it) and an invalid one stays
        # invalid (the flag stays set, or the count stays off by the same amount).
        valid = self._rows_valid()
        bonds, grave, row_of, mirror = self.bonds, self.graveyard, self._row_of, self._sem
        clock = self._decay_clock
        out: List[Optional[Bond]] = []
        for a, b, s in zip(a_ids, b_ids, sem.tolist()):
            k = (a, b) if a <= b else (b, a)
            if k in grave:
                out.append(None)
                continue
            bond = bonds.get(k)
            if bond is not None:
                if s > bond.semantic:                     # max(old, new), as `add`
                    bond.semantic = s
                    if valid:
                        mirror[row_of[k]] = s
                out.append(bond)
                continue
            bond = Bond(a_id=k[0], b_id=k[1], semantic=s, phi=1.0, born_t=t, decay_clock=clock)
            bonds[k] = bond
            if valid:
                self._append_row(k, bond)
                mirror = self._sem                        # `_reserve` may have reallocated it
            out.append(bond)
        return out

    # ------------------------------------------------------------------ dynamics
    def decay(self, dt_days: float, half_life_days: float) -> None:
        """φ ← φ·2^{−dt/half_life}: unreinforced bonds monotonically weaken.

        Applied immediately: callers that read `b.phi` straight after see the decayed value.
        `decay_deferred` is the hot-path variant.
        """
        if not (dt_days >= 0):            # catches NaN too (NaN < 0 is False → would slip through)
            raise ValueError("time cannot run backwards in a replay")
        if dt_days == 0 or half_life_days <= 0:
            return
        if self._half_life_days is not None and self._half_life_days != half_life_days:
            # A changed half-life cannot be folded into days already accrued under the old one.
            self._settle()
        self._half_life_days = half_life_days
        self._decay_clock += float(dt_days)
        self._settle()

    def decay_deferred(self, dt_days: float, half_life_days: float) -> None:
        """`decay`, but ACCRUED instead of written -- O(1) per call rather than O(bonds).

        The factor is multiplicatively separable (decaying by dt1 then dt2 equals decaying once
        by dt1+dt2), so the days can be banked and spent later without changing the arithmetic.
        Two properties make this exact rather than an approximation:
          - `effective_W` folds the accrued factor in as a scalar, so every kernel the fold builds
            mid-epoch sees precisely the phi it would have seen under eager decay; and
          - every reader that consumes or writes phi (`reinforce`, `prune`, `profiles`, `settle`)
            settles first, so no stale value is ever observed or overwritten.
        `pipeline._advance` runs per EVENT: on a 4,000-node fold eager decay was 4,000 passes over
        ~7,000 bonds -- 27.5M attribute writes, profiled at 5.5s of a 13.6s fold -- to produce a
        value only the nine consolidation epochs actually read.
        """
        if not (dt_days >= 0):
            raise ValueError("time cannot run backwards in a replay")
        if dt_days == 0 or half_life_days <= 0:
            return
        if self._half_life_days is not None and self._half_life_days != half_life_days:
            self._settle()
        self._half_life_days = half_life_days
        self._decay_clock += float(dt_days)

    def _decay_factors(self, stamps: np.ndarray) -> np.ndarray | float:
        """Per-bond deferred-decay multipliers for bonds stamped at `stamps`, without writing
        them back. Each bond owes decay only for the days that elapsed while IT existed."""
        hl = self._half_life_days
        if not hl or hl <= 0:
            return 1.0
        owed = self._decay_clock - stamps
        if not owed.any():
            return 1.0
        return np.exp2(-owed / hl)

    def _settle(self) -> None:
        """Make every bond's phi real: charge each the decay it owes and re-stamp it.
        Idempotent -- a settled bond owes zero days, so a second call is a no-op.

        Uses the same `np.exp2` the deferred path uses, so a settled phi equals to the bit what
        `effective_W` was already reporting for that bond."""
        hl = self._half_life_days
        if not hl or hl <= 0 or not self.bonds:
            return
        # A key-set compare here, on top of `_rows_valid`'s O(1) check. This method is already
        # O(bonds) -- the write-back loop below indexes `self.bonds[k]` for every row -- so the
        # comparison is free in order terms, and it is a C-level dict-keys equality in practice.
        # What it buys: the one out-of-band pattern `_rows_valid` cannot see that would otherwise
        # CRASH rather than merely go stale (a bare `del` plus a bare insert of a different key
        # leaves the count unchanged, and `_row_of` then names a key that is gone). Turning that
        # into a rebuild is strictly better than a KeyError out of a public method.
        # Still NOT caught, and deliberately: replacing an existing key's Bond in place. Detecting
        # it needs per-row identity tracking, `add` is the sanctioned way to replace a bond and
        # mirrors itself, and nothing in the tree does it out of band.
        if not self._rows_valid() or self._row_of.keys() != self.bonds.keys():
            self._rebuild_rows()
        m, clock = self._m, self._decay_clock
        owed = clock - self._stamp[:m]
        if not (owed > 0).any():
            return
        self._phi[:m] *= np.exp2(-owed / hl)
        self._stamp[:m] = clock
        phi = self._phi
        for k, i in self._row_of.items():
            b = self.bonds[k]
            b.phi = float(phi[i])
            b.decay_clock = clock

    def reinforce(self, heat_by_id: Dict[str, float], eta: float, phi_max: float,
                  t: datetime, floor: float = _REINFORCE_EPS) -> int:
        """Bounded Hebbian: a bond consolidates only when BOTH endpoints are meaningfully
        hot — min(h_a, h_b) ≥ `floor` — and then φ ← min(φ_max, φ + η·h_a·h_b).

        The floor is on the MIN endpoint, not the product: a product floor cannot tell
        co-reliving (0.3 × 0.3) from a one-sided flame (1.2 × 0.08), and the one-sided case
        must NOT consolidate — otherwise a hot membrane's recalls keep its noise-level
        cross bonds alive while the neighbour's internal bonds starve, and the neighbour's
        remnants get grafted onto the hot membrane instead of being forgotten.
        Returns the number of bonds reinforced.

        VECTORIZED over the array mirror: every bond's test and update is the same
        float arithmetic the per-bond loop did -- `phi + eta*h_a*h_b` evaluated left to right,
        capped at `phi_max` -- so the result is identical, and only the bonds that consolidate
        are touched as objects. The loop it replaces ran once per recall over EVERY bond: 75 ms
        per recall on a 30k-node fold, 93% of a recall's fold cost."""
        if not np.isfinite(phi_max) or phi_max <= 0:
            raise ValueError("phi_max must be a positive finite number (the homeostatic cap)")
        if not np.isfinite(eta) or eta < 0:
            raise ValueError("eta (learning rate) must be a nonnegative finite number")
        floor = max(float(floor), _REINFORCE_EPS)
        self._settle()          # phi is about to be READ AND WRITTEN; accrued decay must land first
        if not self.bonds:
            return 0
        if not self._rows_valid() or self._row_of.keys() != self.bonds.keys():
            self._rebuild_rows()
        m = self._m
        # Heat per node ordinal; a bond endpoint the caller did not name is cold (0.0), as before.
        heat = np.zeros(len(self._ord), dtype=np.float64)
        ordinal = self._ord
        for nid, h in heat_by_id.items():
            o = ordinal.get(nid)
            if o is not None:
                heat[o] = h
        ha, hb = heat[self._a_ord[:m]], heat[self._b_ord[:m]]
        # A NaN heat makes min()/the product order-dependent and can jump φ→φ_max; a non-finite
        # endpoint is never "meaningfully hot", so it is skipped outright.
        with np.errstate(invalid="ignore"):
            hot = np.isfinite(ha) & np.isfinite(hb) & (np.minimum(ha, hb) >= floor)
        rows = np.flatnonzero(hot)
        if rows.size == 0:
            return 0
        grown = self._phi[rows] + eta * ha[rows] * hb[rows]
        below = grown < phi_max
        self._phi[rows] = np.where(below, grown, phi_max)
        keys, bonds = self._keys, self.bonds
        for i, x, under in zip(rows.tolist(), grown.tolist(), below.tolist()):
            b = bonds[keys[i]]
            b.phi = x if under else phi_max     # `min(phi_max, x)`, the cap kept as given
            b.last_reinforced_t = t
            b.reinforcements += 1
        return int(rows.size)

    def set_telemetry(self, b: Bond, value: float) -> None:
        """Set a bond's typed-telemetry factor, keeping the array mirror in step.

        `telemetry` is the only weight field written from OUTSIDE this class (the consolidation
        semantic refresh in `pipeline`), and a mirror that misses it would hand the fold a matrix
        it never agreed to -- the `_rows_valid` count check cannot see an in-place field write."""
        b.telemetry = float(value)
        if self._rows_valid():
            i = self._row_of.get(_key(b.a_id, b.b_id))
            if i is not None:
                self._tel[i] = b.telemetry

    def set_snn(self, b: Bond, value: float) -> None:
        """Set one bond's shared-nearest-neighbour factor, keeping the array mirror in step (the
        same reason `set_telemetry` exists: an in-place field write is invisible to the mirror)."""
        b.snn = float(value)
        if self._rows_valid():
            i = self._row_of.get(_key(b.a_id, b.b_id))
            if i is not None:
                self._snn[i] = b.snn

    def set_snn_factors(self, ids: Sequence[str], factor_of_pairs) -> int:
        """Rewrite the SNN factor of every bond whose endpoints are BOTH in `ids`.

        `factor_of_pairs(a_pos, b_pos) -> factors` receives the endpoints as positions in `ids`
        and returns one factor per pair. Bonds touching a node outside `ids` (cold storage) keep
        the factor they had: they are not in any matrix the fold builds until that node returns,
        and a rebirth rewires them. Returns the number of bonds rewritten."""
        if not self._rows_valid():
            self._rebuild_rows()
        ai, bi = self._endpoint_positions(ids)
        live = np.flatnonzero((ai >= 0) & (bi >= 0))
        if live.size == 0:
            return 0
        self._snn[live] = np.asarray(factor_of_pairs(ai[live], bi[live]), dtype=np.float64)
        keys = [None] * self._m
        for k, i in self._row_of.items():
            keys[i] = k
        for i in live:
            self.bonds[keys[i]].snn = float(self._snn[i])
        return int(live.size)

    def prune(self, phi_break: float) -> List[Bond]:
        """Remove bonds whose plasticity decayed below the survival threshold, registering
        each pair in the graveyard (broken by neglect ⇒ no spontaneous re-formation).
        Returns the broken bonds (for the forgetting profile)."""
        if not np.isfinite(phi_break):    # a NaN threshold would silently prune nothing
            raise ValueError("phi_break must be a finite survival threshold")
        self._settle()          # the survival test compares against a real phi, not a stale one
        broken = [b for b in self.bonds.values() if b.phi < phi_break]
        for b in broken:
            k = _key(b.a_id, b.b_id)
            del self.bonds[k]
            self.graveyard.add(k)
        if broken:
            self._rows_dirty = True     # rows shifted; the mirror is rebuilt on next read
        return broken

    def drop_nodes(self, node_ids: Sequence[str]) -> List[Bond]:
        """Remove every bond touching the given nodes (detachment). Returns removed bonds."""
        gone = set(node_ids)
        removed = [b for b in self.bonds.values() if b.a_id in gone or b.b_id in gone]
        for b in removed:
            del self.bonds[_key(b.a_id, b.b_id)]
        if removed:
            self._rows_dirty = True
        return removed

    # ------------------------------------------------------------------ views
    def degree_ids(self) -> Dict[str, int]:
        deg: Dict[str, int] = {}
        for b in self.bonds.values():
            deg[b.a_id] = deg.get(b.a_id, 0) + 1
            deg[b.b_id] = deg.get(b.b_id, 0) + 1
        return deg

    def isolated(self, ids: Sequence[str]) -> List[str]:
        """Active nodes with no surviving bonds (candidates for detachment)."""
        deg = self.degree_ids()
        return [i for i in ids if deg.get(i, 0) == 0]

    def _endpoint_positions(self, ids: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Each mirror row's endpoints as positions in `ids` (-1 for a node not in it). The mirror
        must be valid. Ordinals are stable for the life of the graph, so the only per-call Python
        work is mapping this call's `ids` onto them; a node that never bonded has no ordinal."""
        n, m = len(ids), self._m
        og = self._ord
        oi = np.fromiter((og.get(i, -1) for i in ids), dtype=np.int64, count=n)
        pos = np.full(len(og), -1, dtype=np.int64)
        known = oi >= 0
        pos[oi[known]] = np.flatnonzero(known)
        return pos[self._a_ord[:m]], pos[self._b_ord[:m]]

    def effective_W(self, ids: Sequence[str]) -> sp.csr_matrix:
        """The symmetric nonnegative matrix the heat kernel and membrane formation see:
        W_eff[i,j] = semantic × φ × telemetry × snn × (deferred decay owed). Bonds to nodes not
        in `ids` are ignored (cold storage).

        Built entirely from the array mirror -- no Python pass over the bond dict. This is the
        hot spot of the whole fold: `pipeline` admits one node per event and every admission
        dirties the kernel, so a 4,000-node fold calls this ~2,800 times over ~15,700 bonds.
        Reading the fields off the Bond objects each time cost six Python passes per call
        (118M generator steps, 45M dict lookups) and dominated the profile; the mirror reduces
        the per-call Python work to one pass over `ids` to resolve positions, which is 2,794
        steps instead of 94,302.
        """
        n = len(ids)
        if not self._rows_valid():
            self._rebuild_rows()
        m = self._m
        if m == 0:
            return sp.csr_matrix((n, n), dtype=np.float64)

        ai, bi = self._endpoint_positions(ids)
        w = (self._sem[:m] * self._phi[:m] * self._tel[:m] * self._snn[:m]
             * self._decay_factors(self._stamp[:m]))

        keep = (ai >= 0) & (bi >= 0) & (w > 0)
        ai, bi, w = ai[keep], bi[keep], w[keep]
        # Symmetrize by stacking both orientations, exactly as the original loop did.
        rows = np.concatenate((ai, bi))
        cols = np.concatenate((bi, ai))
        vals = np.concatenate((w, w))
        return sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)

    def profiles(self) -> List[BondProfile]:
        self._settle()          # profiles are reported and persisted; they must be current
        return [self.bonds[k].profile() for k in sorted(self.bonds)]

    def settle(self) -> None:
        """Public: force accrued decay into phi. For readers that touch Bond objects directly
        (snapshot serialization, engram bridge weights) rather than going through this class."""
        self._settle()

    def __len__(self) -> int:
        return len(self.bonds)
