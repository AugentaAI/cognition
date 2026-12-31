"""NG — the replayable engram-dynamics pipeline.

One pure function, `replay(exp_nodes, activations, t_now, cfg)`, folds the two input streams
(contract.py) forward in time and returns the engram space state as of `t_now`:

  arrivals      → novelty gate: FOUNDER (empty space) / DROPLET (redundant: alias + local
                  heat) / SPARK (novel: admit, bond, inject heat ∝ novelty)
  activations   → heat injection at the recalled exp-nodes (+ REBIRTH of cold nodes),
                  then bounded Hebbian reinforcement of co-hot bonds
  between events→ heat decays and DIFFUSES on the frozen epoch kernel; bond plasticity decays
  consolidation → on a fixed cadence (and always at t_now): forgetting sweep (prune bonds,
                  detach isolated nodes to cold storage) → semantic bond refresh → kernel
                  re-solve → membrane formation → engram-ledger reconciliation (lineage)

Determinism: the state is a deterministic function of (content, ordered activation history,
t_now) — same inputs, byte-identical state and chronicle WITHIN a fixed numerical environment.
The algorithm adds no nondeterminism of its own (no clock read, no RNG, eigenvectors canonicalized
for sign and degenerate basis), but dense `eigh` is not bit-reproducible across BLAS builds, thread
counts, or hardware, and canonicalization does not fix that. Replay-prefix consistency holds
unconditionally, by construction: replay(…, t1) equals replay of the log truncated at t1.

Cadence discipline: the spectral kernel is FROZEN
between structural changes —
plasticity decay and Hebbian reinforcement do NOT trigger re-solves; sparks/rebirths GROW the
kernel (their node and bonds are appended to it); detachments mark it dirty (rebuilt
lazily); membranes re-form only at consolidation.

Every step appends an interpretable profile to the chronicle (interpret.py) — the run's
complete account of bonding, membrane formation, and forgetting under heat diffusion.
"""
from __future__ import annotations

import math
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ._kernel import weights as _v2weights
from ._kernel.knn import KnnBuckets
from ._kernel.srit import srit_test

from cognition import at_classifier as _classify
from . import forgetting as _forgetting
from . import instrument as _instrument
from . import novelty as _novelty
from . import quality as _quality
from ._util import num_suffix
from .contract import (EMBEDDING_DTYPE, Activation, ExpNode, HydrationMiss, PassthroughEmbedder,
                       as_embedding, as_utc, days_between, iso, merge_streams, replay_window,
                       validate_inputs)
from .engram import Engram, EngramLedger
from .forgetting import ColdStorage
from .heat import HeatField, HeatKernel, membrane_heat, membrane_retention_batch
from .interpret import (Chronicle, ConsolidationProfile, HeatEventProfile, NoveltyProfile)
from .membrane import (DEFAULT_MIN_CLUSTER, MembraneSet, MembraneTree, apply_cap, form_membranes,
                       form_membranes_recursive_flat, membrane_profiles)
from .plasticity import BondGraph
from .volume import token_count_of
from .plasticity import _key as _bond_key
from .telemetry import TelemetryGates, TrajectoryTelemetry, telemetry_multiplier
from .skills import SkillInductionConfig, SkillLedger, induce_skills
from .agents import RoleInductionConfig, RoleLedger, induce_agent_roles

#: Grow the heat kernel between consolidations instead of rebuilding it per admission.
#: False restores the reference rebuild-on-every-admission behaviour; the parity tests run the
#: fold both ways and compare.
INCREMENTAL_HEAT = True

#: Consecutive arrivals gated with one GEMM instead of one mat-vec each. The gate reads
#: the whole active embedding matrix per arrival, so one-at-a-time it is memory-bandwidth-bound
#: (~1.5 ms per arrival at 30k nodes); a batch of 64 reads it once (~63 us per arrival). Values
#: <= 1 gate every arrival on its own; the parity tests compare the two.
NOVELTY_BATCH = 64

# Comparison arm for profiling/parity: keep the novelty GEMM but let the old
# consolidation refresh compute its products again. No snapshot/config change.
REUSE_NOVELTY_KNN = True

#: Active rows per thread below which a gate product stays one block: a thread hand-off
#: costs tens of microseconds, a 64 x 512 x 1024 product about a millisecond.
GATE_MIN_ROWS_PER_THREAD = 512

_GATE_POOLS: Dict[int, ThreadPoolExecutor] = {}
_GATE_POOLS_LOCK = threading.Lock()


def _gate_pool(threads: int) -> ThreadPoolExecutor:
    with _GATE_POOLS_LOCK:
        pool = _GATE_POOLS.get(threads)
        if pool is None:
            pool = _GATE_POOLS[threads] = ThreadPoolExecutor(threads, thread_name_prefix="ng-gate")
        return pool


def gate_product(X: np.ndarray, base: np.ndarray, threads: int) -> np.ndarray:
    """`X @ baseᵀ`, split into up to `threads` contiguous column blocks multiplied concurrently
    (the novelty gate's product is the fold's one N² term).

    NOT BLAS threading. OpenBLAS's thread count is process-wide, so scoping it to this product would
    let one fold's setting reach another's products in a server folding several requests at once --
    and a threaded product sums in another order, so a fold's bits would depend on its neighbours.
    Each block here is an ordinary product on the process's own BLAS setting (numpy releases the
    GIL while it runs), so the result is a function of the shapes and `threads` alone:
    deterministic, but not guaranteed to be the one-block product's bits (x86-64 OpenBLAS sums
    each element the same way whatever the split; other kernels need not), which is why the count
    is fold configuration (`NGConfig.novelty_gate_threads`) rather than a deployment setting."""
    n = base.shape[0]
    blocks = min(threads, n // GATE_MIN_ROWS_PER_THREAD)
    if blocks <= 1:
        return X @ base.T
    out = np.empty((X.shape[0], n), dtype=np.result_type(X, base))
    bounds = [n * i // blocks for i in range(blocks + 1)]

    def block(i: int) -> None:
        lo, hi = bounds[i], bounds[i + 1]
        out[:, lo:hi] = X @ base[lo:hi].T

    list(_gate_pool(threads).map(block, range(blocks)))
    return out


@dataclass
class NGConfig:
    # --- bonds (semantic backbone; v2 committed kernel) ---
    k: int = 5                       # k-NN neighbours for the semantic refresh
    kernel: str = "cosine"           # v3 default: bond weight = max(0, cosine) — one
    #                                  interpretable bond semantics everywhere (sparks incl.)
    sigma_scale: int = 2             # only used if kernel="gaussian"
    # The k-NN is kept between consolidations (`_kernel.knn.KnnBuckets`): a refresh computes only
    # the rows admitted since the last one, plus any row forgetting left short of k exact
    # neighbours. `knn_slack` extra entries per bucket are what let a row absorb removals before
    # it must be recomputed. `knn_incremental=False` recomputes the whole graph every time.
    knn_incremental: bool = True
    knn_slack: int = 5
    # Shared-nearest-neighbour bond reweighting (OFF by default: byte-identical). With
    # snn_k > 0 every bond carries a factor max(snn_floor, |N(a) & N(b)| / snn_k), the share of
    # their snn_k nearest neighbours the two endpoints have in common, read from the persistent
    # kNN buckets; W_eff = semantic × φ × telemetry × snn. A bond between two density modes shares
    # almost no neighbours, so the factor pushes cross-mode bonds toward the floor.
    # A zero floor can leave some nodes with no bond. A positive floor preserves
    # connectivity. Both settings are excluded from snapshots and config hashes while off.
    snn_k: int = 0
    snn_floor: float = 0.0
    # --- membranes ---
    kmax: int = 10
    m_membranes: Optional[int] = None      # explicit membrane count (None = auto eigengap)
    gap_prominence: float = 1.5
    min_membrane_size: int = 2
    # Membrane formation mode. "recursive" (the default) splits a part again while its OWN
    # spectrum still shows a prominent eigengap, then projects the leaves back onto the flat
    # MembraneSet every consumer reads (membrane.flatten_membrane_tree), so nothing downstream
    # learns what a tree is. `membrane_fold="flat"` takes a single spectral partition.
    # If speakers dominate the graph, recursion within a speaker's cluster can reveal topics.
    membrane_fold: str = "recursive"                       # "recursive" | "flat"
    membrane_min_cluster: int = DEFAULT_MIN_CLUSTER         # recursive: smallest admissible part
    membrane_max_depth: int = 4                            # recursive: a runaway guard, NOT the
    #                                                        control — each branch reads its own
    #                                                        spectrum and stops on its own
    membrane_reattach_dropped: bool = True                 # recursive: an id the min_cluster floor
    #                                                        drops rejoins its strongest-bonded
    #                                                        leaf instead of going unmembraned
    # The second consolidation stage (OFF by default: byte-identical). With a cap, every
    # membrane the former (flat or recursive) produced whose members hold more than this many
    # claim-text tokens -- the sum of each member's `token_count` (`volume.token_count_of`) -- is
    # split into parts that fit (`membrane.apply_cap`, `_kernel.capsplit`): METIS over W_eff plus
    # `cosession_beta` x mean(W_eff) x co-session bonds, then refinement. The former cannot split a
    # smooth semantic continuum, so without this one membrane can hold a whole corpus and one
    # summary is asked to carry thousands of claims.
    membrane_token_cap: Optional[int] = None
    cosession_beta: float = 1.0
    # --- heat (salience) ---
    heat_half_life_days: float = 30.0
    diffusion_rate: float = 1.0            # diffusion-time units per wall-clock day
    # The heat clock's resolution. 0 evolves the field at every event, one whole-graph
    # propagation per arrival -- 45% of a 30k-node fold. A value b evolves it once per bin of up
    # to b days and always before anything reads heat (a recall, a consolidation, a snapshot),
    # with each deposit diffusing for exactly its own elapsed time (`HeatField`, binned); only
    # the graph is coarsened: a bin diffuses on the bonds present when it closes. Opt-in, so a
    # config without it hashes and folds exactly as before.
    heat_bin_days: float = 0.0
    # Saturating deposits. None keeps every injection additive, so total heat is only
    # bounded by its inflow: H_inf = J * half_life / ln 2, and one recall that credits n notes
    # adds n * weight. A value c makes the field's capacity c * n_active and every deposit
    # saturate against it (`HeatField.deposit`): no deposit lifts H to c * n_active, whatever
    # the recall traffic. Detaching nodes can lower the capacity below H; deposits then add
    # nothing until decay brings H back under. Units: heat per active exp-node; a fully novel
    # spark deposits 1.
    heat_capacity_per_node: Optional[float] = None
    # How one recall's weight reaches the notes it credits. "per_note" gives each
    # credited entry the full weight, so a recall crediting n notes deposits n * weight and a big
    # engram's recalls dominate the field. "equal" gives each DISTINCT recorded id weight / n,
    # n = distinct ids in the activation record, so a recall deposits at most its weight. The
    # share is fixed by the record, not by fold-time state: an id that no longer resolves (a
    # retracted or forgotten node) forfeits its share rather than handing it to the survivors,
    # so a rebuild does not inflate a note's heat because other notes went away.
    # `Activation.node_weights` can weight the IDs individually. In "equal" mode
    # each weight is divided by the sum for the record, retaining the overall cap.
    activation_split: str = "per_note"
    # --- plasticity (consolidation) ---
    bond_half_life_days: float = 60.0
    # Reinforcement gain. Sized so AMBIENT co-heat cannot sustain a bond against decay
    # (eta·co_heat_ambient ≪ per-week decay loss) while genuine co-recall (co-heat ≈ 1)
    # consolidates strongly: sustained phi needs eta·E[co-heat/wk] > (1−2^{−7/hl})·phi.
    # This depends on the input. Ambient heat above the floor can reinforce nearly
    # every bond, while equal splitting can dilute a recall across many nodes.
    hebbian_eta: float = 0.25
    phi_max: float = 3.0                   # the homeostatic cap (mandatory)
    phi_break: float = 0.15                # bond survival threshold
    hebbian_floor: float = 0.1             # min heat BOTH endpoints need for a bond to count
    #                                        as co-relived (min(h_a,h_b) ≥ floor): ambient
    #                                        warmth or a one-sided flame cannot consolidate
    min_semantic: float = 0.15             # min alignment for ANY bond: k-NN must not force
    #                                        spurious cross-membrane edges (bath conduits)
    # --- novelty gate ---
    novelty_tau: float = 0.35
    # Vector similarity cannot establish factual or
    # temporal equivalence. False preserves the embedding-only baseline.
    preserve_distinct_observations: bool = False
    spark_k: int = 3                       # neighbours a spark bonds to
    droplet_heat: float = 0.25
    spark_heat: float = 1.0                # scaled by the node's novelty
    # Threads for the gate's arrival x active-set product (`gate_product`), the one stage
    # whose arithmetic grows as N². 1 is the single product every fold took before. A BLAS may sum
    # a column block in another order than the whole product, so p > 1 is not guaranteed p = 1's
    # float bits. Resume checkpoints with the same thread count.
    novelty_gate_threads: int = 1
    # --- cadence & lineage ---
    consolidate_every_days: float = 7.0
    jaccard_match: float = 0.3
    # --- typed-telemetry edge kernels (off by default: composite edge == semantic-only edge) ---
    telemetry: TelemetryGates = field(default_factory=TelemetryGates)
    # yield-matrix terminal routing at typing (off by default: memory class == majority vote) ---
    terminal_routing: bool = False
    # --- second-order evolution (off by default: replay behaves exactly as before) ---
    # When on, each consolidation also induces skills + agent roles STRUCTURALLY and reconciles
    # them into per-epoch lineage ledgers, so their quality/competency trajectories accrue and
    # persist in the snapshot (agents evolve as a function of their engrams across NG executions).
    evolve_skills_roles: bool = False
    evolve_skill_min_epochs: int = 3       # a procedural engram must recur this many epochs
    # Induce skills from the procedural CORE of semantic-majority topic membranes (off by default),
    # so how-to steps embedded in descriptive prose are not stranded. Built from procedural members
    # only; a pure-fact membrane never becomes a skill. See skills.SkillInductionConfig.
    skills_from_procedural_core: bool = False
    skills_min_core: int = 3
    evolve_role_bridge_min: float = 0.1    # cross-membrane bond weight that links a role
    # Role grouping operator: "union" (single-linkage; default, byte-identical) or "modularity"
    # (community detection — avoids collapsing a densely cross-bonded engram space into one mega-role;
    # see agents.RoleInductionConfig). Modularity is an option for dense corpora.
    evolve_role_grouping: str = "union"
    evolve_role_modularity_resolution: float = 1.0
    # --- class typing & synthesis quality (off by default: byte-identical to the old path) -------
    # type engrams from a salience-weighted posterior (structure+telemetry-aware, cognition.at_classifier)
    # instead of the hard majority vote that defaults to 'semantic'. When on, per-node posteriors are
    # optionally label-propagated over the bond graph so weak/isolated nodes inherit neighbour mass.
    posterior_typing: bool = False
    class_propagation_iters: int = 0       # >0 ⇒ run this many label-propagation sweeps (needs posterior_typing)
    class_propagation_alpha: float = 0.6   # retention of a node's own posterior each sweep (0..1)
    # compose an extractive summary from the top informative members instead of the core medoid.
    composed_summary: bool = False
    # Quality panel/gate: when on, each consolidation scores every living engram with a label-free
    # quality panel (quality.py) and stores engram.quality / engram.quality_verdict. Purely
    # additive (does NOT change lineage/status); consumers filter on the verdict. Off ⇒ unscored.
    score_quality: bool = False
    quality: "QualityConfig" = field(default_factory=lambda: _quality.QualityConfig())
    # Contradiction detection: flag an engram whose members carry conflicting polarity/outcome
    # (negation split, or resolved-vs-failed terminals) instead of silently averaging them.
    detect_contradictions: bool = False
    # When flagging, also PARTITION a contradictory membrane into its conflicting positions
    # (engram.contradiction_split) so a consumer can present them separately. Partition-for-
    # presentation only — does not re-run the spectral solve. Requires detect_contradictions.
    split_contradictions: bool = False
    # Consolidation-time redundancy dedup: SRIT in its correct (between-ENGRAM) domain — mark a
    # engram 'redundant' when it is a subspace-duplicate of a stronger topically-overlapping engram.
    dedup_engrams: bool = False
    dedup_min_overlap: float = 0.3        # min centroid cosine for two engrams to be compared
    # Admission gate: how the droplet-vs-spark novelty decision is made. "cosine" (default) is the
    # v3 affinity-deficit ν=1−max cos. "srit" uses the Subspace-Residual Informativeness Test
    # (srit.py) CLASS-SCOPED — a candidate is admitted (spark) iff its displacement from its
    # same-class neighbours is conformally novel; a sharper redundancy discriminator than cosine.
    admission_gate: str = "cosine"        # "cosine" | "srit"
    srit_alpha: float = 0.1               # conformal significance (p ≤ alpha)
    srit_tau: float = 0.2                 # min residual (effect size) to count as novel
    srit_theta: float = 0.1               # subspace singular-value cutoff
    srit_max_members: int = 8             # nearest same-class members used as the SRIT cluster

    def __post_init__(self):
        if self.phi_max <= 0:
            raise ValueError("phi_max (homeostatic cap) must be positive")
        cap = self.heat_capacity_per_node
        # A JSON job cfg reaches here verbatim: a string must be a ValueError, not numpy's
        # TypeError, and `true` must not pass as capacity 1.
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, (int, float))
                                or not (np.isfinite(cap) and cap > 0)):
            raise ValueError("heat_capacity_per_node must be a positive finite number (or None)")
        b = self.heat_bin_days
        if isinstance(b, bool) or not isinstance(b, (int, float)) or not (math.isfinite(b) and b >= 0):
            raise ValueError("heat_bin_days must be a finite number >= 0 (0 = evolve per event)")
        if self.consolidate_every_days <= 0:
            raise ValueError("consolidate_every_days must be positive")
        if self.k < 1 or self.knn_slack < 0:
            raise ValueError("k must be >= 1 and knn_slack >= 0")
        if self.snn_k < 0:
            raise ValueError("snn_k must be >= 0 (0 = shared-neighbour reweighting off)")
        if not (0.0 <= self.snn_floor <= 1.0):
            raise ValueError("snn_floor must lie in [0, 1]")
        if self.bond_half_life_days <= 0:
            raise ValueError("bond_half_life_days must be positive")
        if not (0.0 <= self.novelty_tau <= 1.0):
            raise ValueError("novelty_tau must lie in [0, 1]")
        if (isinstance(self.novelty_gate_threads, bool) or not isinstance(self.novelty_gate_threads, int)
                or self.novelty_gate_threads < 1):
            raise ValueError("novelty_gate_threads must be a positive int")
        if self.class_propagation_iters < 0:
            raise ValueError("class_propagation_iters must be >= 0")
        if not (0.0 <= self.class_propagation_alpha <= 1.0):
            raise ValueError("class_propagation_alpha must lie in [0, 1]")
        if self.admission_gate not in ("cosine", "srit"):
            raise ValueError("admission_gate must be 'cosine' or 'srit'")
        if self.membrane_fold not in ("flat", "recursive"):
            raise ValueError("membrane_fold must be 'flat' or 'recursive'")
        if self.activation_split not in ("per_note", "equal"):
            raise ValueError("activation_split must be 'per_note' or 'equal'")
        if self.membrane_min_cluster < 1:
            raise ValueError("membrane_min_cluster must be >= 1")
        if self.membrane_max_depth < 0:
            raise ValueError("membrane_max_depth must be >= 0")
        if self.membrane_token_cap is not None and (
                isinstance(self.membrane_token_cap, bool)
                or not isinstance(self.membrane_token_cap, int) or self.membrane_token_cap < 1):
            raise ValueError("membrane_token_cap must be None or a positive int")
        if not (math.isfinite(self.cosession_beta) and self.cosession_beta >= 0):
            raise ValueError("cosession_beta must be finite and >= 0")
        if self.membrane_fold == "recursive" and self.m_membranes is not None:
            # Rejected rather than ignored: the recursion reads a per-level eigengap and has no
            # single m to fix, so honouring one knob and silently dropping the other would leave an
            # operator reading a membrane count that never applied.
            raise ValueError("m_membranes (an explicit flat membrane count) cannot be combined "
                             "with membrane_fold='recursive': the recursion decides each level "
                             "from that level's own spectrum — pass membrane_fold='flat' "
                             "alongside m_membranes")
        self.telemetry.validate()

    @property
    def knn_width(self) -> int:
        """Entries kept per kNN bucket: the widest neighbourhood any reader needs (the graph's k,
        or shared-neighbour reweighting's snn_k) plus the slack that absorbs removals."""
        return max(self.k, self.snn_k) + self.knn_slack


#: Exclude these fields from serialized configuration at their default values.
#: Each disabled option preserves the results and snapshot bytes of the original
#: algorithm. Restoring an older snapshot fills in the same default values.
OPT_IN_DEFAULTS: Dict[str, object] = {"snn_k": 0, "snn_floor": 0.0,
                                      "membrane_token_cap": None, "cosession_beta": 1.0,
                                      "heat_bin_days": 0.0, "novelty_gate_threads": 1}


def config_dict(cfg: NGConfig) -> dict:
    """Canonical snapshot configuration with disabled options omitted.
    `cosession_beta` has no effect when the cap is off, so it too is omitted."""
    d = asdict(cfg)
    for key, off in OPT_IN_DEFAULTS.items():
        if key in d and d[key] == off:
            d.pop(key)
    if "membrane_token_cap" not in d:
        d.pop("cosession_beta", None)
    return d


def form_membranes_for(cfg: NGConfig, W_eff, ids, nodes=None, prev_label_of=None,
                       recorded: bool = False) -> Tuple[MembraneSet, Optional[MembraneTree]]:
    """Membrane formation for `cfg` — the ONE place the flat/recursive choice is made.

    Both formation sites go through here on purpose: the consolidation below, and
    `persistence.restore`, which re-forms membranes so the read-views (summary, heat-by-membrane,
    profiles) match the snapshot it just loaded. Those two branching independently is a silent
    failure, not a loud one — `label_of` IS persisted while the MembraneSet is not, so a snapshot
    folded recursively and restored flat would report membranes that disagree with the labels every
    consumer keys by, and nothing would raise.

    Returns `(mset, tree)`; the tree is None under the flat fold and is derived state either way —
    never snapshotted, so no schema version has to grow to hold it.

    With `cfg.membrane_token_cap` set, the second stage (`membrane.apply_cap`) then splits every
    membrane over the cap; `nodes` (id -> node) is where the token counts are read, and is
    required then. The tree is left as the former built it: a split is recorded on the
    MembraneSet (`cap_splits`), so depth and leaf counts still describe the former.
    `prev_label_of` (the previous consolidation's labels) warm-starts that split; with `recorded`
    they are this graph's own split, rebuilt rather than re-made (`membrane.apply_cap`).
    """
    if cfg.membrane_fold == "recursive":
        mset, tree = form_membranes_recursive_flat(
            W_eff, ids, kmax=cfg.kmax, gap_prominence=cfg.gap_prominence,
            min_cluster=cfg.membrane_min_cluster, max_depth=cfg.membrane_max_depth,
            reattach_dropped=cfg.membrane_reattach_dropped)
    else:
        mset, tree = form_membranes(W_eff, ids, kmax=cfg.kmax, m_override=cfg.m_membranes,
                                    gap_prominence=cfg.gap_prominence), None
    if cfg.membrane_token_cap is None:
        return mset, tree
    if nodes is None:
        raise ValueError("membrane_token_cap is set, so form_membranes_for needs the nodes: the "
                         "cap is read off each member's token_count")
    cost_of = {nid: token_count_of(nodes[nid]) for mb in mset.membranes for nid in mb.member_ids}
    return apply_cap(mset, W_eff, cost_of, cfg.membrane_token_cap, beta=cfg.cosession_beta,
                     min_part=cfg.membrane_min_cluster, prev_label_of=prev_label_of,
                     recorded=recorded), tree


class NGState:
    """The living engram space. Mutated only by the replay loop; read freely afterwards."""

    def __init__(self, cfg: NGConfig):
        self.cfg = cfg
        self.ids: List[str] = []                    # active exp-node ids, admission order
        self.nodes: Dict[str, ExpNode] = {}         # active nodes by id
        self._emb_buf: Optional[np.ndarray] = None  # capacity buffer behind `emb`; see the property
        self._emb_n = 0                            # rows of `_emb_buf` in use
        self.emb: Optional[np.ndarray] = None      # (n, d) unit rows, aligned to ids
        # each active row's top-`cfg.knn_width` neighbours, aligned to ids; persisted in the snapshot
        self.knn = KnnBuckets(cfg.knn_width)
        self.bonds = BondGraph()
        self.heat = HeatField(0, cfg.heat_half_life_days, cfg.diffusion_rate, cfg.heat_bin_days)
        self.cold = ColdStorage()
        self.alias: Dict[str, str] = {}             # droplet id -> surviving active id
        self.merged: Dict[str, ExpNode] = {}        # droplet nodes, kept for provenance
        self.ever_bonded: Set[str] = set()
        self.ledger = EngramLedger(cfg.jaccard_match, cfg.min_membrane_size)
        self.skill_ledger = SkillLedger()       # second-order lineage (populated iff evolve on)
        self.role_ledger = RoleLedger()
        self.chronicle = Chronicle()
        self.label_of: Dict[str, int] = {}          # id -> membrane label (last consolidation)
        self._lab_buf: Optional[np.ndarray] = None  # growable cache behind `labels_array`
        self._lab_n = 0
        self._lab_dirty = True                      # set by every `label_of` / `ids` mutation
        self.engram_of_membrane: Dict[int, str] = {}
        # DERIVED, never snapshotted (`mset`/`mtree` properties). A consolidation sets them; a
        # restore only marks them stale, and they are re-formed on first READ -- which a resume
        # that consolidates never does, since its closing consolidation sets them first.
        self._mset: Optional[MembraneSet] = None
        self._mtree: Optional[MembraneTree] = None  # recursive fold only
        self._membranes_stale = False
        #: Where a restored state reads embeddings the snapshot does not carry: a callable mapping
        #: node ids to their admitted vectors (`persistence.restore`). None on a genesis state.
        self.embedding_source = None
        self.t_last: Optional[datetime] = None
        self._t_genesis: Optional[datetime] = None   # first-event time: the cadence anchor
        #                                              (persistence.py resumes ticks from it)
        self.epochs: int = 0
        self._kernel: Optional[HeatKernel] = None
        # The kernel is REBUILT only when `_kernel_dirty` (consolidation, restore) or when nodes
        # and bonds are pending while `_phi_stale`; otherwise new nodes and the bonds queued in
        # `_kernel_bonds` are APPENDED to it. See `kernel()`.
        self._kernel_dirty = True
        self._kernel_bonds: List[Tuple[int, int, float]] = []   # (pos, pos, weight on base scale)
        self._phi_stale = False                     # reinforced phi not yet in the kernel
        self._gate: Optional["_GateBatch"] = None   # the open arrival batch; never snapshotted
        self._pos_of: Dict[str, int] = {}           # id -> position in `ids`; see `position`
        self._pos_list: Optional[List[str]] = None  # the `ids` list `_pos_of` was built from
        self._pos_n = 0                             # leading entries of it already mapped
        #: Whether each consolidation runs the membrane retention probe (`replay`'s argument).
        #: Diagnostic only, so neither config nor snapshot: see `_consolidate`, step 4.
        self.retention_probe = False

    # ------------------------------------------------------------------ views
    @property
    def n_active(self) -> int:
        return len(self.ids)

    def _form_if_stale(self) -> None:
        if self._membranes_stale:
            self._membranes_stale = False
            if self.n_active > 0:
                # `label_of` is the split this state recorded at its last consolidation; a capped
                # split is history-dependent, so it is rebuilt from those labels, not re-made.
                self._mset, self._mtree = form_membranes_for(
                    self.cfg, self.bonds.effective_W(self.ids), self.ids, self.nodes,
                    prev_label_of=self.label_of, recorded=True)

    @property
    def mset(self) -> Optional[MembraneSet]:
        self._form_if_stale()
        return self._mset

    @mset.setter
    def mset(self, value: Optional[MembraneSet]) -> None:
        self._mset = value
        self._membranes_stale = False

    @property
    def mtree(self) -> Optional[MembraneTree]:
        self._form_if_stale()
        return self._mtree

    @mtree.setter
    def mtree(self, value: Optional[MembraneTree]) -> None:
        self._mtree = value
        self._membranes_stale = False

    def hydrate_embeddings(self, node_ids: Sequence[str]) -> Dict[str, np.ndarray]:
        """The admitted vectors of `node_ids`, from `embedding_source` (a restored state's node
        store). Raises `HydrationMiss` for any it cannot supply."""
        ids = list(node_ids)
        if not ids:
            return {}
        got = dict(self.embedding_source(ids)) if self.embedding_source is not None else {}
        missing = [i for i in ids if got.get(i) is None]
        if missing:
            raise HydrationMiss(missing)
        out = {}
        for i in ids:
            v = as_embedding(got[i])
            if v.size == 0 or not np.isfinite(v).all() or not (np.linalg.norm(v) > 0):
                raise ValueError(f"ExpNode {i!r} hydrated embedding must be finite and nonzero")
            out[i] = v
        return out

    def labels_array(self) -> np.ndarray:
        """Membrane label per active node, aligned to `ids` (-1 = unlabelled).

        Cached and extended rather than rebuilt. Every arrival asks for this, and rebuilding it
        was an O(n) Python pass with a dict lookup per node -- 0.83s over 6,653 calls on a
        4,833-node fold. Labels are only ASSIGNED at consolidation, so between two of them the
        array changes exactly by the nodes admitted since, each of which is unlabelled until the
        next membrane pass. `_lab_dirty` is set by the three sites that touch `label_of` or `ids`
        wholesale (the consolidation assignment, the detach pop + compaction, snapshot restore),
        so a stale label can never be served. The length check is what catches a compaction; the
        flag is what catches a same-length reassignment, which no length check could see.
        """
        n = len(self.ids)
        if self._lab_dirty or self._lab_buf is None or self._lab_n > n:
            arr = np.fromiter((self.label_of.get(i, -1) for i in self.ids),
                              dtype=np.int64, count=n)
            self._lab_buf = np.empty(max(16, n), dtype=np.int64)
            self._lab_buf[:n] = arr
            self._lab_n = n
            self._lab_dirty = False
            return self._lab_buf[:n]
        if self._lab_n < n:                       # only the newly admitted tail is unknown
            if n > self._lab_buf.shape[0]:
                cap = max(16, self._lab_buf.shape[0] * 2, n)
                grown = np.empty(cap, dtype=np.int64)
                grown[:self._lab_n] = self._lab_buf[:self._lab_n]
                self._lab_buf = grown
            get = self.label_of.get
            for p in range(self._lab_n, n):
                self._lab_buf[p] = get(self.ids[p], -1)
            self._lab_n = n
        return self._lab_buf[:n]

    def sync_heat(self) -> None:
        """Close the heat field's open bin (`NGConfig.heat_bin_days`) on the graph as it stands
        now. A no-op for the per-event field and when no bin is open."""
        if self.heat.stale:
            with _instrument.stage("clock.heat_evolve"):
                self.heat.flush(self.kernel())

    def heat_by_id(self) -> Dict[str, float]:
        self.sync_heat()
        return {nid: float(self.heat.h[p]) for p, nid in enumerate(self.ids)}

    def heat_by_membrane(self) -> Dict[int, float]:
        self.sync_heat()
        hm = membrane_heat(self.heat.h, self.labels_array()) if self.n_active else {}
        hm.pop(-1, None)
        return hm

    def engrams(self) -> List[Engram]:
        return sorted(self.ledger.engrams.values(), key=lambda e: num_suffix(e.engram_id))

    def client_engrams(self, allow=("good", "weak", "")) -> List[Engram]:
        """The client-facing engram set: living engrams the quality gate accepts (excludes 'junk'
        and 'redundant'). With the quality/dedup passes off (all verdicts ''), this equals the
        living set — back-compatible."""
        return sorted(_quality.client_facing(self.ledger.living(), allow),
                      key=lambda e: num_suffix(e.engram_id))

    def resolve(self, node_id: str) -> str:
        """Follow the droplet-alias chain to the surviving id (cycle-guarded)."""
        seen = set()
        while node_id in self.alias and node_id not in seen:
            seen.add(node_id)
            node_id = self.alias[node_id]
        return node_id

    def position(self, node_id: str) -> int:
        """`self.ids.index(node_id)` in O(1) amortized: a recall crediting k ids paid
        k scans of the active list, O(n) each. The map follows `ids` without hooks: `ids` only
        ever grows by `append` or is REPLACED by a new list (compaction, restore), so a longer
        list of the same identity is extended and any other change rebuilds it. First
        occurrence wins, as `list.index` does. Raises ValueError for an inactive id, like it."""
        ids = self.ids
        pos = self._pos_of
        if self._pos_list is not ids or self._pos_n > len(ids):
            pos.clear()
            self._pos_list = ids
            self._pos_n = 0
        for p in range(self._pos_n, len(ids)):
            pos.setdefault(ids[p], p)
        self._pos_n = len(ids)
        try:
            return pos[node_id]
        except KeyError:
            raise ValueError(f"{node_id!r} is not an active exp-node") from None

    # ------------------------------------------------------- active embedding matrix
    # Backed by a capacity-doubling buffer instead of being reassigned per admission. `_admit`
    # used to do `np.vstack([state.emb, emb])`, which copies the WHOLE (n, d) matrix every time
    # a node is admitted -- quadratic in the admitted count. Profiled at 5.84s of an 8.01s
    # `arrival` stage on a 4,833-node fold, roughly 95 GB of copying to add 4,833 rows.
    #
    # Readers get a VIEW of the used rows, so `state.emb @ x`, `state.emb[p]` and
    # `state.emb[keep]` all behave exactly as before, and assigning `state.emb = <array>`
    # (snapshot restore, the detach compaction) still works through the setter.
    @property
    def emb(self) -> Optional[np.ndarray]:
        if self._emb_buf is None or self._emb_n == 0:
            return None
        return self._emb_buf[:self._emb_n]

    @emb.setter
    def emb(self, value) -> None:
        if value is None:
            self._emb_buf, self._emb_n = None, 0
            return
        a = np.asarray(value, dtype=EMBEDDING_DTYPE)
        if a.ndim == 1:
            a = a[None, :]
        self._emb_n = int(a.shape[0])
        self._emb_buf = np.empty((max(16, self._emb_n), int(a.shape[1])), dtype=EMBEDDING_DTYPE)
        self._emb_buf[:self._emb_n] = a

    def emb_append(self, row: np.ndarray) -> None:
        """Append one unit row to the active embedding matrix, O(1) amortized."""
        r = as_embedding(row)
        buf = self._emb_buf
        if buf is None:
            self._emb_buf = np.empty((16, r.size), dtype=EMBEDDING_DTYPE)
            self._emb_n = 0
        elif self._emb_n == buf.shape[0]:
            grown = np.empty((buf.shape[0] * 2, buf.shape[1]), dtype=EMBEDDING_DTYPE)
            grown[:self._emb_n] = buf[:self._emb_n]
            self._emb_buf = grown
        self._emb_buf[self._emb_n] = r
        self._emb_n += 1

    def kernel(self) -> Optional[HeatKernel]:
        """The heat kernel over the active nodes, brought up to date.

        Between two consolidations the graph only GROWS -- an admission adds one node, its spark
        wiring a few new bonds -- so those are appended to the live kernel (`HeatKernel.append`)
        instead of rebuilding it per admission, which was ~60% of a genesis. A full
        rebuild from `effective_W` happens when the graph changes in a way an append cannot
        express:
          * `_kernel_dirty`: consolidation (detach, semantic refresh) and restore;
          * pending growth while `_phi_stale`: Hebbian reinforcement re-weights EXISTING bonds.
            It never dirties the kernel on its own (cadence discipline). The change
            reaches the kernel at the next admission's rebuild.
        Plain bond decay never needs a rebuild: it scales every bond by one common factor, which
        L_sym cannot see (`HeatKernel.decay_days`).

        Determinism: a genesis and a resume from its checkpoint agree byte for byte. Every
        consolidation ends on a full build, every checkpoint is taken at a consolidation, and a
        restore starts from a full build of the same bonds -- after which both see the same
        appends and the same `decay_days` sequence."""
        if self.n_active == 0:
            return None
        k = self._kernel
        grown = k is not None and (k.n != self.n_active or bool(self._kernel_bonds))
        if (self._kernel_dirty or k is None or k.n > self.n_active
                or (grown and (self._phi_stale or not INCREMENTAL_HEAT))):
            # Preserve the stage name used in profiler reports.
            with _instrument.stage("kernel_eigensolve"):
                self._kernel = HeatKernel(self.bonds.effective_W(self.ids))
            self._kernel_dirty = False
            self._phi_stale = False
            self._kernel_bonds = []
        elif grown:
            with _instrument.stage("kernel_append"):
                bonds = self._kernel_bonds
                k.append(self.n_active - k.n, [b[0] for b in bonds], [b[1] for b in bonds],
                         [b[2] for b in bonds])
            self._kernel_bonds = []
        return self._kernel

    def summary(self) -> Dict:
        living = [e for e in self.engrams() if e.status != "forgotten"]
        return {
            "t": iso(self.t_last) if self.t_last else None,
            "active_nodes": self.n_active,
            "cold_nodes": len(self.cold),
            "bonds": len(self.bonds),
            "membranes": len(self.mset.membranes) if self.mset else 0,
            # Which former actually ran, and how deep it went. An operator confirming a fold mode
            # from the outside has nothing else to read: under the recursive fold `membranes` is a
            # leaf count, which looks like an ordinary flat count of a different size.
            "membrane_fold": self.cfg.membrane_fold,
            "membrane_depth": self.mtree.depth if self.mtree else 0,
            "engrams_living": len(living),
            "engrams_forgotten": sum(1 for e in self.engrams() if e.status == "forgotten"),
            "total_heat": round(self.heat.total, 4),
            "epochs": self.epochs,
            "skills_living": len(self.skill_ledger.living()),
            "roles_living": len(self.role_ledger.living()),
            # How many of the former's membranes the capped stage split. Present only
            # with the cap on, so a fold without it reports exactly the keys it always did.
            **({"membranes_capped": len(self.mset.cap_splits) if self.mset else 0}
               if self.cfg.membrane_token_cap is not None else {}),
        }

    def trajectories(self) -> Dict:
        """State trajectories across neuro-epochs for each rung of the emergence chain:
        engram (strength), skill (quality), and role (competency), keyed by lineage id."""
        return {
            "engrams": self.ledger.forgetting_curves(),
            "skills": self.skill_ledger.quality_curves(),
            "roles": self.role_ledger.competency_curves(),
        }


def replay(exp_nodes: Sequence[ExpNode], activations: Sequence[Activation], t_now,
           cfg: Optional[NGConfig] = None, embedder=None,
           retention_probe: bool = False) -> NGState:
    """The pure entry point: fold both streams (events ≤ t_now only) into an engram space.

    `retention_probe` measures each membrane's retention at every consolidation and writes it to
    the chronicle (`ConsolidationProfile.membranes[].retention`). It is off unless a caller reads
    that: it changes nothing else, and its eigensolve was 94-97% of a capped fold."""
    cfg = cfg or NGConfig()
    embedder = embedder or PassthroughEmbedder()
    t_now = as_utc(t_now)
    # Validate only the events actually folded in (≤ t_now): a future exp-node (e.g. a new
    # embedding dimension, or a duplicate id not yet admitted) must not fail an earlier as-of
    # replay — the guarantee is that state at t_now depends ONLY on events with timestamp <= t_now.
    events = replay_window(merge_streams(exp_nodes, activations), t_now)
    folded_nodes = [obj for (_, kind, obj) in events if kind == "arrival"]
    folded_acts = [obj for (_, kind, obj) in events if kind == "activation"]
    validate_inputs(folded_nodes, folded_acts)
    state = NGState(cfg)
    state.retention_probe = retention_probe
    if not events:
        state.t_last = t_now
        state._t_genesis = t_now
        return state

    # Consolidation ticks: every cadence step after the first event, plus ALWAYS one at
    # t_now so the returned state is freshly consolidated.
    t0 = events[0][0]
    state._t_genesis = t0
    ticks: List[datetime] = []
    if cfg.consolidate_every_days > 0:
        k = 1
        while True:
            try:
                tk = t0 + timedelta(days=cfg.consolidate_every_days * k)
            except OverflowError:
                # An absurdly far-future t_now walks tk past datetime.max; the remaining
                # cadence ticks would all be clamped to t_now anyway, so stop generating them.
                break
            if tk >= t_now:
                break
            ticks.append(tk)
            k += 1
    ticks.append(t_now)

    # Merge ticks in (consolidation runs AFTER any event at the same instant).
    merged: List[Tuple[datetime, int, int, str, object]] = []
    for seq, (t, kind, obj) in enumerate(events):
        merged.append((t, 0 if kind == "arrival" else 1, seq, kind, obj))
    for seq, t in enumerate(ticks):
        merged.append((t, 2, seq, "consolidate", None))
    merged.sort(key=lambda e: (e[0], e[1], e[2]))

    state.t_last = t0
    fold_events(state, merged, embedder)
    return state


def fold_events(state: NGState, merged: Sequence[Tuple[datetime, int, int, str, object]],
                embedder) -> None:
    """Apply a time-ordered `(t, rank, seq, kind, obj)` event list to `state`.

    The one event loop, for genesis (`replay`) and continuation (`persistence.resume`) alike --
    which matters for the batched novelty gate: a batch is a run of consecutive arrivals, cut at
    every activation and consolidation and chunked at `NOVELTY_BATCH` from the run's start, so
    its boundaries are a function of the event sequence alone. A checkpoint is always taken at a
    consolidation, so a resumed fold sees exactly the batches its genesis did."""
    batch_end = -1
    try:
        for i, (t, _, _, kind, obj) in enumerate(merged):
            if kind == "arrival":
                if i > batch_end:
                    if state._gate is not None:
                        state._gate.finish(state)
                    j = i
                    while (j < len(merged) and merged[j][3] == "arrival"
                           and j - i < max(1, NOVELTY_BATCH)):
                        j += 1
                    batch_end = j - 1
                    state._gate = None
                    if NOVELTY_BATCH > 1:
                        with _instrument.stage("novelty_gate_batch"):
                            state._gate = _GateBatch(state, [m[4] for m in merged[i:j]],
                                                     embedder)
                with _instrument.stage("arrival"):
                    _on_arrival(state, obj, t, embedder)
                continue
            if state._gate is not None:
                state._gate.finish(state)
            state._gate = None
            if kind == "activation":
                _instrument.note("A_activations")
                _instrument.note("B_activation_node_ids", len(obj.node_ids))
                with _instrument.stage("activation"):
                    _on_activation(state, obj, t)
            else:
                with _instrument.stage("consolidate"):
                    _consolidate(state, t)
    finally:
        if state._gate is not None:
            state._gate.finish(state)
        state._gate = None


class _GateBatch:
    """The novelty gate's similarities for one run of consecutive arrivals, precomputed.

    Between two consolidations the active set only GROWS, and within a run of arrivals only by the
    run's own sparks (nothing else admits: rebirth is a recall, detachment a consolidation). So
    the space arrival j is gated against is exactly the rows active when the batch opened, plus
    whichever earlier batch members were admitted, in admission order. Both blocks are computed
    up front -- `T = X @ A_baseᵀ` (b x n0) and `G = X @ Xᵀ` (b x b) -- and arrival j's
    similarity vector is assembled from them: the same decisions the per-arrival mat-vec takes,
    from numbers that can differ from it only in float32's last bit (a GEMM sums in its own
    order). The embeddings are resolved here, once, and reused by `_on_arrival`."""

    __slots__ = ("n0", "col", "emb", "T", "G")

    def __init__(self, state: NGState, nodes: Sequence[ExpNode], embedder):
        self.n0 = state.n_active
        self.col: Dict[str, int] = {}
        for j, node in enumerate(nodes):
            self.col.setdefault(node.node_id, j)          # a repeated id fails in _on_arrival
        self.emb = [as_embedding(embedder.resolve(node)) for node in nodes]
        X = np.ascontiguousarray(np.vstack(self.emb), dtype=EMBEDDING_DTYPE)
        # row j: arrival j vs the base rows
        self.T = (gate_product(X, state.emb, state.cfg.novelty_gate_threads)
                  if self.n0 else None)
        self.G = X @ X.T

    def embedding(self, node: ExpNode) -> Optional[np.ndarray]:
        j = self.col.get(node.node_id)
        return self.emb[j] if j is not None else None

    def finish(self, state: NGState) -> None:
        """Stage only accepted rows; do not change spark-time bucket reads."""
        if not state.cfg.knn_incremental or not REUSE_NOVELTY_KNN:
            return
        admitted = state.ids[self.n0:]
        if not admitted:
            return
        rows = [self.col.get(nid) for nid in admitted]
        if any(row is None for row in rows):
            return                 # same defensive fallback as sims()
        with _instrument.stage("novelty_knn_merge"):
            state.knn.stage_batch(self.n0, np.arange(self.n0, state.n_active),
                self.T[rows] if self.T is not None else None,
                self.G[np.ix_(rows, rows)])

    def sims(self, state: NGState, node: ExpNode) -> Optional[np.ndarray]:
        """Arrival `node`'s similarity to every active row, aligned to `state.ids`; None when
        the active set is not what the batch assumed (the caller then multiplies afresh)."""
        j = self.col.get(node.node_id)
        if j is None or state.n_active < self.n0:
            return None
        rows = []
        for nid in state.ids[self.n0:]:                  # batch members admitted so far
            r = self.col.get(nid)
            if r is None or r >= j:
                return None
            rows.append(r)
        base = self.T[j] if self.T is not None else np.zeros(0, dtype=EMBEDDING_DTYPE)
        return np.concatenate([base, self.G[rows, j]]) if rows else base


# ---------------------------------------------------------------------- event handlers

def _telemetry_of(node: ExpNode) -> TrajectoryTelemetry:
    """TrajectoryTelemetry for a node's temporal kernel: `TrajectoryTelemetry.from_frame` only
    reads a `datetime` from `frame["timestamp"]` (an explicit override), but the event time for
    an ordinary exp-node lives on `ExpNode.timestamp` — fall back to it so `temporal_kernel` is
    not silently inert for the standard ingestion path."""
    tele = TrajectoryTelemetry.from_frame(node.frame)
    if tele.timestamp is None:
        tele.timestamp = node.timestamp
    return tele


def _advance(state: NGState, t: datetime) -> None:
    """Move the clock: heat decays + diffuses on the frozen kernel; plasticity decays."""
    dt = days_between(state.t_last, t)
    if dt < 0:
        raise ValueError("event stream is not time-ordered (replay cannot run backwards)")
    if dt > 0:
        with _instrument.stage("clock.heat_evolve"):
            if state.heat.bin_days > 0:
                # The kernel must exist from the first tick after a restore, as the per-event
                # path ensures by building it here: bonds a spark wires are then APPENDED to it,
                # exactly as in the genesis this resumes, not folded into a later rebuild.
                if state._kernel is None:
                    state.kernel()
                state.heat.advance(dt, state.kernel)
            else:
                state.heat.evolve(dt, state.kernel())
        with _instrument.stage("clock.plasticity_decay"):
            # Deferred: accrues the days and lets `effective_W` charge each bond what it owes.
            # This runs per EVENT and the eager pass is O(bonds). See `decay_deferred`.
            state.bonds.decay_deferred(dt, state.cfg.bond_half_life_days)
            if state._kernel is not None:
                state._kernel.decay_days += dt   # what a bond born from now on weighs on its scale
    state.t_last = t


def _admit(state: NGState, node: ExpNode, emb: np.ndarray) -> int:
    """Add an exp-node to the active engram space; returns its position."""
    if node.embedding is None:
        # The advertised embedder path resolves a vector for nodes that don't carry one; persist
        # it on the node itself so a later cold-storage round-trip (_rebirth / snapshot+restore)
        # has something to read instead of crashing on a None embedding.
        node.embedding = emb
    state.ids.append(node.node_id)
    state.nodes[node.node_id] = node
    state.emb_append(emb)
    state.knn.append()
    pos = state.heat.add_node()
    # No kernel rebuild: `kernel()` appends the new row (n_active > kernel.n) on its next call.
    return pos


def _wire_spark_bonds(state: NGState, node_id: str, emb: np.ndarray,
                      neighbor_pos: List[int], t: datetime) -> int:
    """Bond a newly admitted node to its positive-affinity neighbours (cosine weights)."""
    gates = state.cfg.telemetry
    # Gate telemetry at wiring time too: without this, a spark/rebirth bond sits at the default
    # telemetry=1.0 (ungated) until the next consolidation's semantic refresh happens to revisit
    # the pair, so any heat evolution/activation before that leaks across an edge that a gated
    # corpus should already have attenuated or zeroed.
    ti = _telemetry_of(state.nodes[node_id]) if gates.any_on else None
    own_hood = (_spark_neighbourhood(state, node_id, emb)
                if state.cfg.snn_k > 0 and neighbor_pos else None)
    # A live kernel takes the new bonds as an append, each weighed on the kernel's own scale: the
    # base bonds have decayed by 2^{-decay_days/hl} since it was built, a bond born now by nothing.
    k = state._kernel
    queue = k is not None and not state._kernel_dirty
    if queue:
        hl = state.cfg.bond_half_life_days
        scale = float(np.exp2(k.decay_days / hl)) if hl > 0 and k.decay_days > 0 else 1.0
        pos = len(state.ids) - 1                 # both callers admit the node just before wiring
        if state.ids[pos] != node_id:
            raise RuntimeError(f"spark wiring expects {node_id!r} to be the newest active node")
    wired = 0
    for p in neighbor_pos[: state.cfg.spark_k]:
        sim = float(state.emb[p] @ emb)
        if sim >= state.cfg.min_semantic:
            existed = queue and _bond_key(node_id, state.ids[p]) in state.bonds.bonds
            # force=True: sparks/rebirths are EVIDENCE and may re-wire graveyarded pairs.
            b = state.bonds.add(node_id, state.ids[p], sim, t, force=True)
            if b is not None and ti is not None:
                tj = _telemetry_of(state.nodes[state.ids[p]])
                state.bonds.set_telemetry(b, telemetry_multiplier(ti, tj, gates))
            if b is not None and own_hood is not None:
                state.bonds.set_snn(b, _spark_snn_factor(state, own_hood, p))
            if queue and b is not None:
                if existed:
                    # Re-wiring a live pair re-weights it, which an append cannot express. Not
                    # reached today (a spark's id is new, and a reborn node left with no bonds).
                    state._kernel_dirty = True
                    queue = False
                else:
                    # Every factor `effective_W` multiplies, snn included: the appended row must
                    # weigh what a rebuild of the kernel at this instant would.
                    w = b.semantic * b.phi * b.telemetry * b.snn * scale
                    if w > 0:
                        state._kernel_bonds.append((pos, p, w))
            state.ever_bonded.update((node_id, state.ids[p]))
            wired += 1
    return wired


def _spark_neighbourhood(state: NGState, node_id: str, emb: np.ndarray) -> Set[int]:
    """The just-admitted node's snn_k nearest active neighbours, itself excluded by position."""
    own = len(state.ids) - 1
    if state.ids[own] != node_id:
        raise RuntimeError(f"spark wiring expected {node_id!r} to be the newest admission")
    sims = (state.emb @ emb).astype(np.float64)
    sims[own] = -np.inf
    return set(_novelty._top_k(sims, min(state.cfg.snn_k, len(sims) - 1)))


def _spark_snn_factor(state: NGState, own_hood: Set[int], p: int) -> float:
    """A spark bond's shared-neighbour factor until the next consolidation recomputes it exactly.

    The new node's neighbourhood is exact over the current active set; the existing endpoint's is
    its bucket as last refreshed, so it has not seen nodes admitted since. A bucket not refreshed
    yet (before the first consolidation) carries no evidence either way and leaves the factor at
    1.0, which is what every bond has with the reweighting off."""
    hood = state.knn.peek(p, state.cfg.snn_k)
    if hood.size == 0:
        return 1.0
    overlap = len(own_hood.intersection(int(j) for j in hood))
    return max(state.cfg.snn_floor, overlap / state.cfg.snn_k)


def _class_posterior_of(node: ExpNode) -> Dict[str, float]:
    """Prefer a stamped posterior, then `frame.class`. Only use the rule-based
    classifier if neither field supplies a valid label."""
    fr = node.frame or {}
    stamped = fr.get("class_posterior")
    if isinstance(stamped, dict) and stamped:
        return stamped
    c = fr.get("class")
    if c in _classify.CLASSES:
        return _classify.to_posterior(c)
    return _classify.class_posterior(node.text, fr)


def _class_label_of(node: ExpNode) -> str:
    """A node's hard class: `frame.class` when it is one, else the argmax of its class vector."""
    c = (node.frame or {}).get("class")
    return c if c in _classify.CLASSES else _classify.argmax(_class_posterior_of(node))


def _node_class(state: NGState, pos: int) -> str:
    """Hard class of an active node (`_class_label_of`)."""
    return _class_label_of(state.nodes[state.ids[pos]])


def _srit_admits(state: NGState, emb: np.ndarray, cand_class: str):
    """CLASS-SCOPED SRIT admission verdict for a candidate: run the subspace-residual test against
    the candidate's nearest SAME-CLASS active members (so a novel procedure is judged among
    procedures, not against a large doc subspace). Returns the SritResult, or None when there is no
    usable cluster (caller then keeps the cosine decision)."""
    cfg = state.cfg
    if state.emb is None or state.n_active < 2:
        return None
    sims = state.emb @ emb
    same = [p for p in range(state.n_active) if _node_class(state, p) == cand_class]
    pool = same if len(same) >= 2 else list(range(state.n_active))
    if len(pool) < 2:
        return None
    order = sorted(pool, key=lambda p: -float(sims[p]))[: max(2, cfg.srit_max_members)]
    members = state.emb[order]
    if members.shape[0] < 2:
        return None
    try:
        return srit_test(emb, members, alpha=cfg.srit_alpha, tau=cfg.srit_tau, theta=cfg.srit_theta)
    except Exception:
        return None


def _on_arrival(state: NGState, node: ExpNode, t: datetime, embedder) -> None:
    # ENCODING WIRES; RECALL CONSOLIDATES: arrivals inject heat (salience) and may add
    # structure (sparks), but Hebbian reinforcement fires ONLY on activation events —
    # otherwise a dense ingestion burst (arrivals hours apart, heat half-life in days)
    # pins every bond at the cap and gives all structure the same mortality floor.
    _advance(state, t)
    if node.node_id in state.nodes or node.node_id in state.alias or node.node_id in state.cold:
        raise ValueError(f"exp-node id {node.node_id!r} already exists in the engram space")
    # The one cast for every embedder path: a model-backed embedder returns float64, and a node
    # vector must match the rows it is compared against and the snapshot it round-trips through.
    # An open gate batch has already resolved (and cast) it.
    gate = state._gate
    emb = gate.embedding(node) if gate is not None else None
    if emb is None:
        emb = as_embedding(embedder.resolve(node))

    if state.n_active == 0:                                     # FOUNDER
        _admit(state, node, emb)
        state.chronicle.add(NoveltyProfile(t=iso(t), node_id=node.node_id, novelty=1.0,
                                           threshold=state.cfg.novelty_tau,
                                           decision="founder"))
        return

    a = _novelty.assess(emb, state.emb, state.labels_array(), state.cfg.novelty_tau,
                        k_nearest=state.cfg.spark_k,
                        sims=gate.sims(state, node) if gate is not None else None)
    if state.cfg.admission_gate == "srit":                      # class-scoped SRIT overrides cosine
        cand_cls = _class_label_of(node)
        res = _srit_admits(state, emb, cand_cls)
        if res is not None:
            a.decision = "spark" if res.informative else "droplet"
            a.novelty = float(res.residual)
    nearest_ids = [state.ids[p] for p in a.nearest_pos]

    redundancy_heat = 0.0
    if a.decision == "droplet" and state.cfg.preserve_distinct_observations:
        target_node = state.nodes[state.resolve(nearest_ids[0])]
        # Do not normalize case, punctuation or whitespace: those can carry facts
        # (identifiers/code). A later identical claim is also a new observation:
        # merging A -> B -> A into the first A would erase the final transition.
        equivalent = (node.text == target_node.text
                      and node.timestamp == target_node.timestamp
                      and node.frame == target_node.frame)
        if not equivalent:
            # Preserve the observation AND its salience signal. Near-zero novelty
            # must not erase the re-experience deposit into the standing region.
            redundancy_heat = _deposit(state, [_nearest_position(state, a, target_node.node_id)],
                                       [state.cfg.droplet_heat])[0]
            a.decision = "spark"

    if a.decision == "droplet":                                 # redundant re-experience
        target = state.resolve(nearest_ids[0])
        state.alias[node.node_id] = target
        state.merged[node.node_id] = node
        tp = _nearest_position(state, a, target)
        droplet_in = _deposit(state, [tp], [state.cfg.droplet_heat])[0]
        state.chronicle.add(_novelty.profile(a, iso(t), node.node_id, state.cfg.novelty_tau,
                                             nearest_ids, droplet_in))
        return

    # SPARK: admit + bond + heat proportional to novelty
    good = _novelty.positive_neighbors(a, emb, state.emb)
    pos = _admit(state, node, emb)
    _wire_spark_bonds(state, node.node_id, emb, good, t)
    heat_in = _deposit(state, [pos], [state.cfg.spark_heat * min(1.0, a.novelty)])[0]
    state.chronicle.add(_novelty.profile(a, iso(t), node.node_id, state.cfg.novelty_tau,
                                         [state.ids[p] for p in good], heat_in + redundancy_heat))


def _deposit(state: NGState, positions: Sequence[int], amounts: Sequence[float]) -> List[float]:
    """Every heat injection goes through here: additive, or saturating against
    `heat_capacity_per_node * n_active` when that is configured."""
    per_node = state.cfg.heat_capacity_per_node
    capacity = None if per_node is None else per_node * state.n_active
    return state.heat.deposit(positions, amounts, capacity)


def _rebirth(state: NGState, node_id: str, t: datetime) -> Optional[int]:
    """A recall reached a cold node: re-admit it and re-bond it to the active space."""
    node = state.cold.take(node_id)
    if node.embedding is None:
        # A restored state keeps cold nodes without vectors (the snapshot carries none) and
        # reads one from the node store only here, at the rare rebirth that needs it.
        node.embedding = state.hydrate_embeddings([node_id])[node_id]
    emb = node.embedding
    if state.n_active > 0:
        a = _novelty.assess(emb, state.emb, state.labels_array(), state.cfg.novelty_tau,
                            k_nearest=state.cfg.spark_k)
        good = _novelty.positive_neighbors(a, emb, state.emb)
    else:
        good = []
    pos = _admit(state, node, emb)
    _wire_spark_bonds(state, node_id, emb, good, t)
    return pos


def _nearest_position(state: NGState, a, node_id: str) -> int:
    """Where `node_id` sits in `ids`, given that it is (almost always) the gate's nearest hit,
    whose position the gate already returned: no search at all on that path. Falls
    back to the position map if an alias ever pointed elsewhere."""
    p = int(a.nearest_pos[0])
    return p if state.ids[p] == node_id else state.position(node_id)


def _on_activation(state: NGState, act: Activation, t: datetime) -> None:
    _advance(state, t)
    # A recall READS heat (Hebbian reinforcement below): a binned field's open bin closes here,
    # on the graph as it stood before this recall's rebirths re-wire anything.
    state.sync_heat()
    credited: List[Tuple[str, int, float]] = []
    orphaned: List[str] = []
    reborn: List[str] = []
    equal = state.cfg.activation_split == "equal"
    # Each recorded id's relative weight: 1 unless the record ranked its evidence.
    weights = act.node_weights or [1.0] * len(act.node_ids)
    if equal:
        # Equal split: one share per DISTINCT recorded id (first occurrence order, at its first
        # weight), so a repeated id cannot take two shares and the divisor never depends on what
        # resolves at fold time.
        first: Dict[str, float] = {}
        for raw, w in zip(act.node_ids, weights):
            first.setdefault(raw, w)
        recorded = list(first.items())
    else:
        recorded = list(zip(act.node_ids, weights))
    for raw, w in recorded:
        rid = state.resolve(raw)
        if rid in state.nodes:
            credited.append((rid, state.position(rid), w))
        elif rid in state.cold:
            credited.append((rid, _rebirth(state, rid, t), w))
            reborn.append(rid)
        else:
            orphaned.append(raw)
    # ONE deposit for the whole recall, after every rebirth: a reborn node adds to the capacity
    # it is deposited against, and a saturating split is proportional within the batch, so the
    # order of `node_ids` cannot favour the first. Uncapped, this is the same injections in the
    # same order as before. Under the equal split a recall still deposits at most its weight: a
    # weighted id's share is its weight over the record's summed weight, which is weight / n when
    # every id weighs 1.
    total = sum(w for _, w in recorded)
    shares = [act.weight * w / total if equal else act.weight * w for _, _, w in credited]
    received = _deposit(state, [p for _, p, _ in credited], shares)
    injected: Dict[str, float] = {}
    for (rid, _, _), amount in zip(credited, received):
        injected[rid] = injected.get(rid, 0.0) + amount
    if injected:                                     # Hebbian: co-hot bonds consolidate
        state.bonds.reinforce(state.heat_by_id(), state.cfg.hebbian_eta,
                              state.cfg.phi_max, t, floor=state.cfg.hebbian_floor)
        # Not a rebuild (cadence discipline): reinforced phi reaches the kernel at the next
        # admission, which `kernel()` then serves with a full rebuild instead of an append.
        state._phi_stale = True
    hm = state.heat_by_membrane()
    state.chronicle.add(HeatEventProfile(
        t=iso(t), injected={k: round(v, 4) for k, v in injected.items()},
        orphaned=orphaned, reborn=reborn, total_heat_after=round(state.heat.total, 4),
        hottest_membrane=(max(hm, key=hm.get) if hm else None)))


def _propagate_posteriors(posterior_of: Dict[str, Dict[str, float]], state: NGState,
                          iters: int, alpha: float) -> Dict[str, Dict[str, float]]:
    """Label propagation on the effective bond graph: each sweep pulls a fraction (1−alpha) of
    a node's class mass from its bonded neighbours (weighted by bond strength), so a weak/isolated
    node firms up toward the class of the membrane it sits in. Deterministic; row-normalized each
    sweep. `alpha` is how much of a node's OWN posterior it retains. No bonds ⇒ returns input."""
    ids = state.ids
    n = len(ids)
    if n == 0 or iters <= 0:
        return posterior_of
    C = _classify.CLASSES
    P0 = np.array([[posterior_of.get(nid, {}).get(c, 0.0) for c in C] for nid in ids],
                  dtype=np.float64)
    row = P0.sum(axis=1, keepdims=True)
    P0 = np.divide(P0, row, out=np.full_like(P0, 1.0 / len(C)), where=row > 0)   # normalize / uniform
    W = state.bonds.effective_W(ids)                     # sparse, symmetric, nonnegative
    deg = np.asarray(W.sum(axis=1)).ravel()
    deg_safe = np.where(deg > 0, deg, 1.0)
    P = P0.copy()
    for _ in range(int(iters)):
        neigh = np.asarray(W @ P) / deg_safe[:, None]    # bond-weighted neighbour average
        P = alpha * P0 + (1.0 - alpha) * neigh
        s = P.sum(axis=1, keepdims=True)
        P = np.divide(P, s, out=np.full_like(P, 1.0 / len(C)), where=s > 0)
    return {nid: {c: float(P[i, j]) for j, c in enumerate(C)} for i, nid in enumerate(ids)}


def _consolidate(state: NGState, t: datetime) -> None:
    """The slow phase: forgetting sweep → semantic refresh → re-solve → membranes → lineage."""
    _advance(state, t)
    # Close a binned heat field's open bin BEFORE the sweep and the refresh re-bond the graph:
    # the bin accrued on the bonds it had.
    state.sync_heat()
    # Everything below reads phi OUTSIDE `effective_W` -- the forgetting sweep's survival test,
    # the semantic refresh, and the engram bridge weights all touch Bond objects directly -- so the
    # decay `_advance` accrued has to be written by now, not pending. `effective_W` charges it as a
    # per-bond factor for the fast path; this is the boundary where the slow phase needs it real.
    state.bonds.settle()
    cfg = state.cfg

    # 1) forgetting: prune decayed bonds; detach nodes that lost all bonds → cold storage.
    with _instrument.stage("consolidate.forgetting"):
        detach, fprofile = _forgetting.sweep(state.bonds, state.ids, state.ever_bonded,
                                             cfg.phi_break, t)
    if detach:
        pos_of = {nid: p for p, nid in enumerate(state.ids)}
        positions = [pos_of[i] for i in detach]
        for nid in detach:
            state.cold.store(state.nodes.pop(nid), t, "all bonds decayed below phi_break")
            state.label_of.pop(nid, None)
            state._lab_dirty = True
        state.heat.remove_nodes(positions)
        gone = set(positions)
        keep = [p for p in range(len(state.ids)) if p not in gone]
        state.emb = state.emb[keep] if state.emb is not None and keep else None
        state.ids = [state.ids[p] for p in keep]
        state.knn.compact(keep)
        # Belt-and-braces: a compaction only ever SHORTENS `ids`, which `labels_array` already
        # catches via `_lab_n > n`. Also covers an in-place compaction that preserves the
        # length would still invalidate. No test can distinguish it today, by construction.
        state._lab_dirty = True
        state._kernel_dirty = True

    # 2) semantic refresh: (re-)derive k-NN bonds over the active embeddings; existing bonds
    #    keep their accumulated plasticity (consolidation survives topology refreshes), and
    #    graveyarded pairs are NOT resurrected (force=False) — without that, a broken bond
    #    would re-form every epoch (embeddings never change) and forgetting would be
    #    structurally impossible. Only sparks/rebirths (evidence) may re-wire broken pairs.
    if state.n_active >= 2:
        # Exact k-NN, kept incrementally: O(delta * N * D) for the delta rows admitted since the
        # last consolidation (O(N^2 D / 2) on a full rebuild).
        with _instrument.stage("consolidate.knn_build_weights"):
            refreshed = state.knn.refresh(state.emb, max(cfg.k, cfg.snn_k),
                                          incremental=cfg.knn_incremental,
                                          preserve_sources=REUSE_NOVELTY_KNN)
            idx, sim = state.knn.neighbours(cfg.k)
            W_sem = _v2weights.weights_from_neighbours(idx, sim, kernel=cfg.kernel,
                                                       sigma_scale=cfg.sigma_scale)
        _instrument.note("knn_rows_computed", refreshed["rows"])
        _instrument.note(f"knn_refresh_{refreshed['mode']}")
        # Typed-telemetry edge gating (off by default). The composite factor Π_r g_r is stored
        # as a SEPARATE bond factor (bond.telemetry), so stored `semantic` stays pure cosine and
        # W_eff = semantic × φ × telemetry — PSD-safe by construction.
        gates = cfg.telemetry
        tele = ({nid: _telemetry_of(n) for nid, n in state.nodes.items()}
                if gates.any_on else None)
        with _instrument.stage("consolidate.bond_assembly"):
            # The upper-triangle pairs above the floor, in COO order, filtered as arrays and
            # added as one batch: the same bonds in the same order as adding them one
            # pair at a time, without a Python-level comparison per stored entry.
            coo = W_sem.tocoo()
            take = (coo.row < coo.col) & (coo.data >= cfg.min_semantic)
            ids = state.ids
            a_ids = [ids[i] for i in coo.row[take].tolist()]
            b_ids = [ids[j] for j in coo.col[take].tolist()]
            added = state.bonds.add_many(a_ids, b_ids, coo.data[take], t)
            for a_id, b_id, b in zip(a_ids, b_ids, added):
                if b is not None:
                    if tele is not None:
                        state.bonds.set_telemetry(
                            b, telemetry_multiplier(tele[a_id], tele[b_id], gates))
                    state.ever_bonded.add(a_id)
                    state.ever_bonded.add(b_id)
        if cfg.snn_k > 0:
            # EVERY bond between active nodes, not only this refresh's k-NN pairs: a spark bond
            # outside the k-NN topology is reweighted from the same exact buckets.
            with _instrument.stage("consolidate.snn"):
                nb, _ = state.knn.neighbours(cfg.snn_k)
                state.bonds.set_snn_factors(
                    state.ids, lambda a, b: _v2weights.shared_neighbour_factor(
                        nb, a, b, cfg.snn_k, cfg.snn_floor))
        state._kernel_dirty = True

    # 3) membranes over the effective (semantic × plasticity) bond graph.
    with _instrument.stage("consolidate.membrane_formation"):
        # Seeded by the previous consolidation's split (still `label_of` here): a capped stage
        # re-splits only what changed.
        mset, mtree = form_membranes_for(cfg, state.bonds.effective_W(state.ids), state.ids,
                                         state.nodes, prev_label_of=state.label_of)
    state.mset = mset
    state.mtree = mtree
    state.label_of = {nid: int(mset.labels[p]) for p, nid in enumerate(state.ids)}
    state._lab_dirty = True      # labels reassigned in place for ids that already existed

    # 4) heat + wall-quality probes per membrane. Always on a FULL build: a checkpoint is taken at
    #    a consolidation and a restore starts from a full build, so this is what keeps a resumed
    #    fold byte-identical to its genesis (see `NGState.kernel`).
    state._kernel_dirty = True
    kernel = state.kernel()
    hm = state.heat_by_membrane()
    retention: Dict[int, float] = {}
    # The retention probe only when asked. Its values reach the chronicle's membrane
    # profiles and nothing else -- not the snapshot, not run_job's result, not the membranes,
    # which step 3 already formed -- and its eigensolve cost ~n*m^2 per consolidation, 94-97% of
    # a capped fold. tests/test_retention_probe_nondurable.py pins that skipping it moves nothing.
    if state.retention_probe and kernel is not None and mset.membranes:
        # Probe timescale: the first INTRA-membrane mixing mode (eigenvalue index m), not the
        # global gap lambda_2 — with m well-sealed membranes the bottom m eigenvalues are ~0
        # (near-components) and lambda_2 would push the probe to t→inf, washing out the walls.
        m = len(mset.membranes)
        # `eigenvalue_at(m)` asks for lambda_m alone: exactly (`eigenvalues(m + 1)[m]`, the bottom
        # m + 1 resolved lazily, since m is bounded by `kmax` -- configuration, and no bound at all
        # under the recursive fold) while m is small, and by Chebyshev eigenvalue counting once m
        # is large enough to trust it. The kernel was just rebuilt over `state.ids`, so
        # its rows are the node ids the counting probes are keyed by.
        lam_mix = (kernel.eigenvalue_at(m, probe_keys=state.ids)
                   if kernel.n > m else kernel.spectral_gap)
        _instrument.note(f"mixing_eig.{kernel.mixing_rung if kernel.n > m else 'spectral_gap'}")
        t_ref = min(0.5 / max(lam_mix, 1e-3), 500.0)
        pos_of = {nid: p for p, nid in enumerate(state.ids)}
        # One block propagate per RETENTION_BLOCK membranes rather than one per membrane.
        # Each value equals the single-impulse probe bit for bit.
        probes = membrane_retention_batch(kernel, state.labels_array(),
                                          [pos_of[mb.core_id] for mb in mset.membranes], t_ref)
        for mb, r in zip(mset.membranes, probes):
            retention[mb.index] = r

    # 5) engram-ledger reconciliation (lineage: born / evolved / weakened / forgotten).
    class_of = {nid: (n.frame or {}).get("class", "semantic")
                for nid, n in state.nodes.items()}
    text_of = {nid: n.text for nid, n in state.nodes.items()}
    # Yield-matrix terminal routing (off by default): an engram's class depends on how its
    # trajectory ENDED — a failed 'how-to' is not minted as a reusable procedure (see engram.py).
    terminal_of = ({nid: TrajectoryTelemetry.from_frame(n.frame).terminal_state
                    for nid, n in state.nodes.items()} if cfg.terminal_routing else None)
    # Posterior typing (off by default): a salience-weighted, structure-aware class posterior per node,
    # optionally label-propagated over the effective bond graph, replaces the hard majority vote.
    posterior_of = weight_of = None
    if cfg.posterior_typing:
        # a posterior stamped on the frame, else one-hot of
        # the node's class, else computed deterministically from (text, frame).
        posterior_of = {nid: _class_posterior_of(n) for nid, n in state.nodes.items()}
        weight_of = state.heat_by_id()                       # heat = salience weight for the vote
        if cfg.class_propagation_iters > 0:
            posterior_of = _propagate_posteriors(posterior_of, state,
                                                 cfg.class_propagation_iters,
                                                 cfg.class_propagation_alpha)
    with _instrument.stage("consolidate.engram_reconcile"):
        matched, lineage_events = state.ledger.reconcile(
            mset, t, hm, class_of, text_of, terminal_of,
            posterior_of_node=posterior_of, weight_of_node=weight_of,
            compose_summaries=cfg.composed_summary)
    state.engram_of_membrane = matched
    fprofile.engrams_weakened = [ev.engram_id for ev in lineage_events if ev.kind == "weakened"]
    fprofile.engrams_forgotten = [ev.engram_id for ev in lineage_events if ev.kind == "forgotten"]

    # Quality panel/gate (off by default): score every living engram (label-free) and stash the
    # verdict on it. Additive only — never changes status/lineage; consumers filter on the verdict.
    if cfg.score_quality or cfg.detect_contradictions:
        # terminal map for the contradiction screen (built even when terminal_routing is off, so
        # the resolved-vs-failed conflict signal is available; polarity split needs only text).
        term_for_panel = terminal_of or {nid: TrajectoryTelemetry.from_frame(n.frame).terminal_state
                                          for nid, n in state.nodes.items()}
        panel = _quality.score_ledger(state.ledger.living(), text_of, posterior_of, cfg.quality,
                                      term_for_panel)
        for eid, q in panel.items():
            e = state.ledger.engrams.get(eid)
            if e is None:
                continue
            if cfg.score_quality:
                e.quality = round(q.score, 4)
                e.quality_verdict = q.verdict
            if cfg.detect_contradictions:
                e.contradiction = q.contradiction
                e.contradiction_reason = q.contradiction_reason
                if cfg.split_contradictions and q.contradiction:
                    groups, _basis = _quality.split_contradiction(e.member_ids, text_of,
                                                                  term_for_panel)
                    e.contradiction_split = groups
                else:
                    e.contradiction_split = []
    if cfg.dedup_engrams and state.n_active >= 2 and state.emb is not None:
        emb_of = {state.ids[p]: state.emb[p] for p in range(state.n_active)}
        redundant = _quality.find_redundant(state.ledger.living(), emb_of, alpha=cfg.srit_alpha,
                                            tau=cfg.srit_tau, theta=cfg.srit_theta,
                                            min_overlap=cfg.dedup_min_overlap)
        for eid in redundant:                            # additive: mark, never delete (lineage kept)
            e = state.ledger.engrams.get(eid)
            if e is not None:
                e.quality_verdict = "redundant"

    # 6) chronicle: forgetting first (what decayed), then the epoch summary, then lineage.
    state.chronicle.add(fprofile)
    mprofiles = membrane_profiles(mset, iso(t), hm, retention, matched, class_of)
    state.chronicle.add(ConsolidationProfile(
        t=iso(t), n_active=state.n_active, n_cold=len(state.cold), n_bonds=len(state.bonds),
        n_membranes=len(mset.membranes),
        mean_permeability=(round(float(np.mean([m.permeability for m in mset.membranes])), 4)
                           if mset.membranes else 0.0),
        total_heat=round(state.heat.total, 4), membranes=mprofiles))
    for ev in lineage_events:
        state.chronicle.add(ev)
    state.epochs += 1

    # 7) second-order evolution (off by default): induce + reconcile skills and roles so their
    #    lineage trajectories accrue this epoch. Structural/deterministic — no LLM in the loop.
    if cfg.evolve_skills_roles:
        with _instrument.stage("consolidate.skills_roles"):
            _evolve_skills_roles(state, t)


def _evolve_skills_roles(state: NGState, t: datetime) -> None:
    """Fold the current engram inventory one rung further up the emergence chain: engrams →
    skills → agent roles, each reconciled into its lineage ledger so quality/competency
    trajectories are recorded per neuro-epoch. Deterministic; runs only when the flag is on."""
    cfg = state.cfg
    text_of = {nid: n.text for nid, n in state.nodes.items()}
    sk_cfg = SkillInductionConfig(min_epochs_stable=cfg.evolve_skill_min_epochs,
                                  from_procedural_core=cfg.skills_from_procedural_core,
                                  min_core=cfg.skills_min_core)
    class_of_node = None
    if cfg.skills_from_procedural_core:
        # per-node class for the procedural-core test: the node's own class, else the argmax of
        # a stamped posterior, else the structure+telemetry-aware classifier engram typing uses.
        class_of_node = {nid: _class_label_of(n) for nid, n in state.nodes.items()}
    skill_cands = induce_skills(state.ledger, text_of, cfg=sk_cfg, class_of_node=class_of_node)
    for ev in state.skill_ledger.reconcile(skill_cands, t, engrams_by_id=state.ledger.engrams):
        state.chronicle.add(ev)
    role_cfg = RoleInductionConfig(bridge_min=cfg.evolve_role_bridge_min,
                                   grouping=cfg.evolve_role_grouping,
                                   modularity_resolution=cfg.evolve_role_modularity_resolution)
    role_cands = induce_agent_roles(state, state.skill_ledger.living(), cfg=role_cfg)
    for ev in state.role_ledger.reconcile(role_cands, t, skills_by_id=state.skill_ledger.skills,
                                          engrams_by_id=state.ledger.engrams):
        state.chronicle.add(ev)
