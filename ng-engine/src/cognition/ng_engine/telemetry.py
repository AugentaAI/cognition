"""NG — typed trajectory telemetry and the composite (multi-relational) edge kernel.

Today an NG bond weight comes from ONE signal: the cosine similarity of two exp-node
embeddings. This module lets typed trajectory telemetry (the reasoning class of the work, how it
ended, the tools it touched, when it happened, where it came from) ALSO shape the edge — so
membranes form class-coherently, rather than being formed by semantics and only labelled by class
afterward.

The mechanism generalises the stage-3.1 frame's ``edge_multiplier``: the composite weight is

    W_eff[i,j] = sem(i,j) · Π_r g_r(τ_i, τ_j) · φ_ij

where each telemetry kernel g_r is
  (K1) SYMMETRIC              g_r(τ_i, τ_j) = g_r(τ_j, τ_i)
  (K2) NONNEGATIVE            g_r ≥ 0
  (K3) NEUTRAL BY DEFAULT     g_r ≡ 1 when its strength is 0 OR the signal is absent on either node.
(K1)+(K2) keep W_eff symmetric nonnegative, so L = D − W stays PSD and the entire spectral stack
(heat semigroup, permeability, plasticity, forgetting) is untouched. (K3) makes the change a
strict, back-compatible superset — all strengths 0 reproduces today's kernel byte-for-byte — and
gives graceful degradation on partial/absent telemetry (mixed typed+bare corpora are well defined).

Everything here is deterministic in the telemetry it is given (telemetry is CONTENT, part of the
exp-node input); the temporal kernel uses event timestamps from the replay stream, never
wall-clock, so replay-prefix consistency is preserved.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np

from ._util import jaccard as _jaccard

# Re-export the classifier’s canonical class order for posterior vectors.
from cognition.at_classifier import CLASSES
TERMINALS = ("resolved", "abandoned", "failed", "handed-off")


@dataclass
class TrajectoryTelemetry:
    """Typed capture-time signal for one exp-node. Every field is enum'd or defaulted; a
    partial/absent record degrades to a NEUTRAL telemetry whose kernels all evaluate to 1.0."""
    class_posterior: Dict[str, float] = field(default_factory=lambda: {"semantic": 1.0})
    class_present: bool = True                       # False only when `from_frame` found no
                                                       # class signal at all (K3 needs this: a
                                                       # bare node must not read as one-hot "semantic")
    terminal_state: str = ""                         # "" = unknown (neutral)
    tools: List[str] = field(default_factory=list)   # tool / code-ref identifiers
    timestamp: Optional[datetime] = None             # event time (replay stream), not wall-clock
    trajectory_id: str = ""
    span_ids: List[str] = field(default_factory=list)
    modality: str = ""                               # agent-trajectory | code | doc | audio | …
    sigma_c: Dict[str, str] = field(default_factory=dict)   # populated per-class typed fields

    def class_vec(self) -> np.ndarray:
        v = np.array([float(self.class_posterior.get(c, 0.0)) for c in CLASSES], dtype=np.float64)
        s = v.sum()
        return v / s if s > 0 else np.array([1.0, 0.0, 0.0, 0.0])

    @classmethod
    def from_frame(cls, frame: Optional[dict]) -> "TrajectoryTelemetry":
        """Build a telemetry record from an exp-node's (untyped) ``frame`` dict, robustly.
        A bare ``{"class": "procedural"}`` frame — what today's exp-nodes carry — yields a
        one-hot class posterior and neutral everything else."""
        f = frame or {}
        cp = f.get("class_posterior") or f.get("class")
        post: Dict[str, float] = {}
        if isinstance(cp, dict):
            for k, val in cp.items():
                if k in CLASSES:
                    try:
                        fv = float(val)
                        if fv > 0:
                            post[k] = fv
                    except (TypeError, ValueError):
                        pass
        elif isinstance(cp, str) and cp.strip().lower() in CLASSES:
            post = {cp.strip().lower(): 1.0}
        class_present = bool(post)
        if not post:
            post = {"semantic": 1.0}
        tot = sum(post.values())
        post = {k: v / tot for k, v in post.items()}

        term = str(f.get("terminal_state", "") or "").strip().lower()
        if term not in TERMINALS:
            term = ""
        tools = f.get("tools") or []
        tools = [str(t).strip().lower() for t in tools if str(t).strip()] if isinstance(tools, (list, tuple)) else []
        sigma = f.get("sigma_c") or {}
        sigma = {str(k): str(v) for k, v in sigma.items()} if isinstance(sigma, dict) else {}
        return cls(class_posterior=post, class_present=class_present, terminal_state=term, tools=tools,
                   timestamp=f.get("timestamp") if isinstance(f.get("timestamp"), datetime) else None,
                   trajectory_id=str(f.get("trajectory_id", "") or ""),
                   span_ids=list(f.get("span_ids") or []),
                   modality=str(f.get("modality", "") or "").strip().lower(), sigma_c=sigma)


# --------------------------------------------------------------------------- gate config
@dataclass
class TelemetryGates:
    """Kernel strengths. ALL default 0 (off): the composite edge then equals the semantic-only
    edge exactly. Each strength lies in [0, 1] except temporal_lambda (a positive day-scale, 0=off)."""
    traj_class: float = 0.0        # class-agreement gate:   (1-a) + a·⟨p_i,p_j⟩
    terminal: float = 0.0          # terminal-state gate:    (1-g) + g·compat(τ_i,τ_j)
    tool: float = 0.0              # tool/code-ref boost:    (1-b) + b·jaccard(tools)
    temporal_lambda: float = 0.0   # temporal proximity:     exp(-|Δt_days|/λ)   (0 = off)
    provenance: float = 0.0        # same-modality gate:     (1-p) + p·1{same modality}
    sigma: float = 0.0             # Σc-overlap boost:       (1-s) + s·jaccard(Σc fields)

    @property
    def any_on(self) -> bool:
        return (self.traj_class > 0 or self.terminal > 0 or self.tool > 0
                or self.temporal_lambda > 0 or self.provenance > 0 or self.sigma > 0)

    def validate(self) -> None:
        for name, v in (("traj_class", self.traj_class), ("terminal", self.terminal),
                        ("tool", self.tool), ("provenance", self.provenance), ("sigma", self.sigma)):
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"telemetry gate {name} must lie in [0, 1]")
        if not (self.temporal_lambda >= 0.0) or not np.isfinite(self.temporal_lambda):
            raise ValueError("temporal_lambda must be a nonnegative finite day-scale (0 = off)")


# --------------------------------------------------------------------------- kernels
def _terminal_compat(ti: str, tj: str) -> float:
    """1 if the same terminal state; 0 if directly contradictory (a resolved and a failed run
    should not co-consolidate into one 'how to do X' engram); 0.5 otherwise."""
    if ti == tj:
        return 1.0
    if {ti, tj} == {"resolved", "failed"}:
        return 0.0
    return 0.5


def class_kernel(a: float, ti: TrajectoryTelemetry, tj: TrajectoryTelemetry) -> float:
    if a <= 0.0 or not ti.class_present or not tj.class_present:     # absent => neutral (K3)
        return 1.0
    return (1.0 - a) + a * float(ti.class_vec() @ tj.class_vec())


def terminal_kernel(g: float, ti: TrajectoryTelemetry, tj: TrajectoryTelemetry) -> float:
    if g <= 0.0 or not ti.terminal_state or not tj.terminal_state:   # absent => neutral (K3)
        return 1.0
    return (1.0 - g) + g * _terminal_compat(ti.terminal_state, tj.terminal_state)


def tool_kernel(b: float, ti: TrajectoryTelemetry, tj: TrajectoryTelemetry) -> float:
    if b <= 0.0 or not ti.tools or not tj.tools:                     # absent => neutral (K3)
        return 1.0
    return (1.0 - b) + b * _jaccard(ti.tools, tj.tools)


def temporal_kernel(lam: float, ti: TrajectoryTelemetry, tj: TrajectoryTelemetry) -> float:
    if lam <= 0.0 or ti.timestamp is None or tj.timestamp is None:   # absent => neutral (K3)
        return 1.0
    dt_days = abs((ti.timestamp - tj.timestamp).total_seconds()) / 86400.0
    return float(np.exp(-dt_days / lam))


def provenance_kernel(p: float, ti: TrajectoryTelemetry, tj: TrajectoryTelemetry) -> float:
    if p <= 0.0 or not ti.modality or not tj.modality:              # absent => neutral (K3)
        return 1.0
    return (1.0 - p) + p * (1.0 if ti.modality == tj.modality else 0.0)


def sigma_kernel(s: float, ti: TrajectoryTelemetry, tj: TrajectoryTelemetry) -> float:
    if s <= 0.0 or not ti.sigma_c or not tj.sigma_c:               # absent => neutral (K3)
        return 1.0
    shared = [f"{k}={ti.sigma_c[k]}" for k in ti.sigma_c if ti.sigma_c.get(k) == tj.sigma_c.get(k)]
    union = set(ti.sigma_c) | set(tj.sigma_c)
    return (1.0 - s) + s * (len(shared) / len(union) if union else 0.0)


def telemetry_multiplier(ti: TrajectoryTelemetry, tj: TrajectoryTelemetry,
                         gates: TelemetryGates) -> float:
    """The composite per-edge factor Π_r g_r(τ_i, τ_j) ∈ [0, 1+]. Symmetric, nonnegative,
    and exactly 1.0 when every gate is off (or every signal is absent)."""
    return (class_kernel(gates.traj_class, ti, tj)
            * terminal_kernel(gates.terminal, ti, tj)
            * tool_kernel(gates.tool, ti, tj)
            * temporal_kernel(gates.temporal_lambda, ti, tj)
            * provenance_kernel(gates.provenance, ti, tj)
            * sigma_kernel(gates.sigma, ti, tj))
