"""NG — salience as HEAT diffusing across membranes (spreading activation).

v2 rolls recall salience up per node and sums it per engram. NG replaces that with genuine
graph heat diffusion: an activation injects heat at an exp-node; heat flows across bonds and
leaks out of a low-permeability membrane wall SLOWLY — at exactly that wall's permeability, to
first order; an engram's salience is the heat mass inside its membrane. Between events, heat also
decays with wall-clock time (recency), so salience = decayed, diffused, membrane-trapped heat.

Mathematical basis (every theorem below is unit-tested in tests/test_ng_heat.py):
  - L_sym = I − D^{−1/2} W D^{−1/2} is symmetric PSD; the heat semigroup e^{−tL} has spectrum
    in (0,1] for t>0 and is nonnegativity-preserving (−L is Metzler), so heat can neither go
    negative nor blow up.
  - We evolve heat AS A MEASURE: ρ(t) = D^{1/2} e^{−t L_sym} D^{−1/2} ρ(0), the transpose
    action of the random-walk semigroup e^{−t L_rw}. This CONSERVES total heat exactly
    (1ᵀρ(t) = 1ᵀρ(0)), because e^{−tL_sym} fixes D^{1/2}·1 — so heat is redistributed by
    bonds, and only the explicit recency decay removes it. Interpretable: "heat goes
    somewhere, or it fades; it never silently vanishes into the algebra."
  - ESCAPE RATE: started from the degree profile on S, the retained mass R(t) = Σ_{i∈S} ρ_i(t)
    obeys R(0) = 1 and dR/dt|₀ = −w(∂S)/vol(S), where w(∂S) = Σ_{i∈S, j∉S} w_ij is the cut
    weight (the total weight of the cut-set ∂S, the bonds crossing the cut (S, Sᶜ)). When S is
    the smaller side, vol(S) ≤ vol(Sᶜ), that is −φ(S) exactly. So permeability IS the initial
    leak rate, with no constant and no inequality — halving φ(S) halves the rate at which the
    membrane loses heat, over the interval the linearization holds. That is the theorem, and
    it is LOCAL to S. (For the larger side the rate is φ(S)·vol(Sᶜ)/vol(S), below φ(S).)
  - WHAT IS *NOT* A THEOREM: long-run per-membrane trapping. The Cheeger inequality
    (h_G²/2 ≤ λ₂ ≤ 2 h_G, with λ₂ the second-SMALLEST eigenvalue) bounds λ₂ by the graph's
    Cheeger CONSTANT h_G = min_S φ(S), not by the permeability of an arbitrary cut, and λ₂
    is GLOBAL: a small λ₂ says the slowest mixing mode is slow somewhere,
    not that heat injected inside THIS S is retained. A real per-membrane retention bound would
    need a Dirichlet (killed-on-exit) eigenvalue on S, which NG does not compute. Long-run
    trapping is therefore an EMPIRICAL claim here, measured per membrane per epoch by
    `membrane_retention` and written to the chronicle when a caller asks for the probe
    (`replay(..., retention_probe=True)`; the fold path does not). Membrane strength
    ≈ 1/φ is a modeling choice motivated by the escape-rate identity, not derived from Cheeger.
  - Isolated exp-nodes (degree 0) are inert: their rows/cols of L are zeroed AND both D^{±1/2}
    factors take d_i := 1, so the two cancel and the propagator acts as the identity there —
    their heat neither diffuses nor leaks (it still decays with time). The L_ii = 1 the formula
    would give is deliberately NOT used: it would fictitiously dissipate that heat and break
    conservation. (`laplacian.normalized_sym` makes the opposite choice for the *spectral*
    solve, where diag 1 is right; the two operators answer different questions.) No 1/0 anywhere.

NUMERICS: every theorem above is about the OPERATOR e^{−tL}. What `HeatKernel.propagate`
actually computes is a truncated Chebyshev polynomial in L that agrees with it to ~1e-14
relative L2 and never forms the spectrum — so conservation and nonnegativity hold to that
accuracy rather than identically, and the tiny negative dust that escapes is clipped.
Isolated-node inertness is the one invariant restored exactly rather than approximated.

Deterministic given (W, injections, t).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import scipy.sparse as sp
from scipy.special import ive

from ._kernel import eigcount as _eigcount
from ._kernel.spectral import DENSE_CROSSOVER, smallest_eigpairs

_DUST = 1e-12          # numerical dust tolerance for clipping tiny negatives from the propagator

#: Read the retention probe's lambda_m by Chebyshev eigenvalue counting where it can be trusted
#: (`eigenvalue_at`, `_kernel.eigcount`) instead of resolving m + 1 eigenpairs.
#: Only the opt-in probe reads it, so nothing stored changes. False always solves exactly.
KPM_MIXING = True

#: Chebyshev degree padding. exp(-t*lam) on lam in [0,2] converges superexponentially once the
#: degree exceeds t; +16 puts the truncation tail below double epsilon across the measured range
#: (relative L2 error 9.9e-15 at t=7, K=24, flat thereafter).
_CHEB_PAD = 16
#: Largest t applied in one expansion. Beyond this the degree would grow with t, so the semigroup
#: is split -- e^{-tL} = (e^{-(t/j)L})^j -- keeping each factor cheap. Exact in theory; each factor
#: contributes its own ~1e-15 truncation, so error grows linearly in j rather than exponentially.
_CHEB_T_STEP = 20.0
#: Chebyshev tail cut, relative to |c_0|. `K = ceil(dt) + _CHEB_PAD` is sized for the largest dt a
#: fold applies, but a genesis evolves heat once per EVENT, where dt is a fraction of a day: at
#: 500 arrivals/day the series carries 18 terms of which the last 12 are below double epsilon.
#: |T_k| <= 1 on the spectrum, so the summed magnitude of the dropped tail bounds the truncation
#: error. The cutoff is the
#: unit roundoff 2^-53, the size of the rounding error already committed when c_0 y is formed, so
#: what is dropped is below what the arithmetic resolves. At a per-event step (dt = 0.002) that
#: drops c_5 = 1.7e-17: one sparse product fewer per arrival, a fifth of the heat stage.
_CHEB_TAIL_RTOL = 2.0 ** -53
#: Default width of the lazy `vals` resolve. Callers index the bottom of the spectrum only
#: (`spectral_gap` -> vals[1]; the mixing probe's exact rung of `eigenvalue_at` -> the membrane
#: count). A WIDTH, not a cap: `eigenvalues(count)` resolves wider on demand, because the membrane
#: count is bounded by the CONFIGURABLE `kmax` and is not bounded by
#: it at all under the recursive fold. The full spectrum is never formed.
_LAZY_EIGS = 32


def _cheb_coeffs(t: float, K: int) -> np.ndarray:
    """Chebyshev coefficients of exp(-t*lam) for lam in [0,2], in the T_k(lam-1) basis.

    exp(z*x) = I_0(z) + 2*sum_k I_k(z) T_k(x) with z = -t and I_k(-t) = (-1)^k I_k(t). `ive` is
    the exponentially scaled modified Bessel, ive(k,t) = I_k(t)*exp(-t), which folds the exp(-t)
    prefactor in analytically -- computing I_k(t) directly overflows for t of any size."""
    k = np.arange(K + 1)
    c = 2.0 * ((-1.0) ** k) * ive(k, t)
    c[0] *= 0.5
    return c


def _cheb_coeffs_rows(ts: np.ndarray, K: int) -> np.ndarray:
    """`_cheb_coeffs(t, K)` for every t in `ts`, one row each: shape (len(ts), K + 1)."""
    k = np.arange(K + 1)
    c = 2.0 * ((-1.0) ** k)[None, :] * ive(k[None, :], np.asarray(ts, dtype=np.float64)[:, None])
    c[:, 0] *= 0.5
    return c


def _cheb_trim(c: np.ndarray) -> np.ndarray:
    """`c` without the trailing terms whose combined magnitude is below `_CHEB_TAIL_RTOL * |c_0|`.

    The coefficients of exp(-t*lam) decay superexponentially past k ~ t, so the cut is a prefix.
    At least two terms survive: the recurrence in `HeatKernel._cheb_step` reads c[0] and c[1]."""
    tail = np.cumsum(np.abs(c[::-1]))[::-1]          # tail[j] = sum_{k >= j} |c_k|
    keep = np.flatnonzero(tail > _CHEB_TAIL_RTOL * abs(c[0]))
    k = int(keep[-1]) + 1 if keep.size else 0
    return c[:max(2, min(k, c.size))]


def _normalized_laplacian_sym_sparse(W: sp.spmatrix) -> sp.csr_matrix:
    """L = I − D^{−1/2} W D^{−1/2}, kept SPARSE, isolated rows/cols zeroed (inert).

    The propagator never densifies: `HeatKernel` only ever multiplies by L."""
    W = sp.csr_matrix(W).astype(np.float64)
    n = W.shape[0]
    d = np.asarray(W.sum(axis=1)).ravel()
    iso = d <= 0
    dinv = np.where(iso, 0.0, 1.0 / np.sqrt(np.where(iso, 1.0, d)))
    L = sp.eye(n) - sp.diags(dinv) @ W @ sp.diags(dinv)
    # Isolated nodes: no bonds -> no diffusion. Zero their rows/cols (identity action under
    # e^{-tL}), instead of the L_ii = 1 the formula would give (which would fictitiously
    # dissipate their heat in the symmetric picture).
    if iso.any():
        keep = sp.diags((~iso).astype(np.float64))
        L = keep @ L @ keep            # zero rows AND cols: isolated nodes are inert
    return sp.csr_matrix(0.5 * (L + L.T))   # exact symmetry


def normalized_laplacian_sym(W: sp.spmatrix) -> np.ndarray:
    """L = I − D^{−1/2} W D^{−1/2}, dense, with isolated-node rows/cols zeroed (inert).

    Public contract unchanged (dense ndarray). `HeatKernel` uses the sparse builder above."""
    return _normalized_laplacian_sym_sparse(W).toarray()


#: When the delta of appended bonds is folded into the CSR base (`HeatKernel._merge_delta`):
#: past 1/_MERGE_FRACTION of the base's entries, and never below _MERGE_MIN entries.
_MERGE_FRACTION = 10
_MERGE_MIN = 1024


class HeatKernel:
    """The heat propagator on a bond graph: evolve any heat measure to any time by Chebyshev
    expansion. The spectrum is NOT formed to propagate; `vals` / `eigenvalues` resolve the bottom
    of it lazily for the callers that read a mixing rate.

    MATVEC-ONLY. Propagation applies L_sym as L y = y - D^{-1/2} W D^{-1/2} y (isolated rows zero)
    straight from W and the degrees, so building a kernel costs one degree pass, not a Laplacian
    assembly. `_L` is materialized lazily, by the same builder as before, for the spectrum and for
    tests that inspect the operator.

    GROWABLE. `append` admits new nodes and new bonds without a rebuild: their edges sit
    in a delta beside the CSR base (`W = W_base + W_delta`), and every endpoint's degree is updated
    in place. The pipeline used to rebuild the whole kernel once per admitted node -- a 5,000-node
    genesis built it 5,000 times, ~60% of the fold -- and now rebuilds it only where the graph
    changes wholesale (consolidation, restore, reinforced phi). Weights an append carries must be
    on the SAME scale as the base: `decay_days` (the bond-decay days banked since this kernel was
    built) is what the caller needs to put a newly born bond on it.
    """

    def __init__(self, W: sp.spmatrix):
        W = sp.csr_matrix(W).astype(np.float64)
        n = W.shape[0]
        self.n = n
        # Per-node arrays live in capacity buffers: an append writes the new rows and the
        # touched degrees in place instead of re-deriving every array -- O(touched), not O(n).
        self._cap = max(16, n)
        self._d_buf = np.zeros(self._cap)
        self._dsq_buf = np.ones(self._cap)
        self._dinv_buf = np.ones(self._cap)
        self._m2dinv_buf = np.full(self._cap, -2.0)      # -2 d^{-1/2}: the fused recurrence's scale
        self._iso_buf = np.ones(self._cap, dtype=bool)
        self._act_buf = np.zeros(self._cap)
        self._x_buf = np.zeros(self._cap)                  # `_apply_L` scratch
        self._d_buf[:n] = np.asarray(W.sum(axis=1)).ravel()
        self._set_degrees(None)
        # The base W, padded to n rows as nodes arrive: the CSR row pointer lives in a capacity
        # buffer too, so padding is a view, and `W @ x` runs on the full vector (no zero-fill, no
        # slice copy per Chebyshev term).
        self._W_data, self._W_indices = W.data, W.indices
        self._indptr_buf = np.empty(self._cap + 1, dtype=W.indptr.dtype)
        self._indptr_buf[:n + 1] = W.indptr
        self._W = W
        self._dr = np.zeros(0, dtype=np.int64)             # delta: both orientations of each bond
        self._dc = np.zeros(0, dtype=np.int64)
        self._dv = np.zeros(0, dtype=np.float64)
        self._m = 0                                        # delta entries in use
        self._L_cache: Optional[sp.csr_matrix] = None
        self._vals: Optional[np.ndarray] = None            # resolved lazily, bottom of spectrum only
        #: Which rung of `eigenvalue_at` last answered: "exact", "kpm", or the guard that declined.
        self.mixing_rung = ""
        #: Bond-decay days accrued since this kernel was built (`pipeline._advance` adds them).
        #: Bond decay is one global exponential, so every bond present at build time has since
        #: been scaled by the same 2^{-decay_days/half_life} -- a factor L_sym does not see. A bond
        #: born now owes nothing yet, so relative to the base it weighs 2^{+decay_days/half_life}.
        self.decay_days = 0.0

    # Views of the capacity buffers, length n: what every reader (and every test) sees.
    _d = property(lambda self: self._d_buf[:self.n])
    d_sqrt = property(lambda self: self._dsq_buf[:self.n])
    d_inv_sqrt = property(lambda self: self._dinv_buf[:self.n])
    _iso = property(lambda self: self._iso_buf[:self.n])
    _active = property(lambda self: self._act_buf[:self.n])

    def _set_degrees(self, idx) -> None:
        """Re-derive the degree-dependent arrays for positions `idx` (None: all n). The same
        element-wise formula either way, so a partial update is bit-identical to a full one."""
        d = self._d_buf[:self.n] if idx is None else self._d_buf[idx]
        if not np.isfinite(d).all():       # degree overflow → silent NaN through the whole kernel
            raise ValueError("bond weights produced a non-finite degree (overflow) — rescale W")
        iso = d <= 0
        safe_d = np.where(iso, 1.0, d)                     # iso nodes are inert; factor 1 is exact
        dsq = np.sqrt(safe_d)
        at = slice(0, self.n) if idx is None else idx
        self._dsq_buf[at] = dsq
        self._dinv_buf[at] = 1.0 / dsq
        self._m2dinv_buf[at] = -2.0 * self._dinv_buf[at]
        self._iso_buf[at] = iso                            # degree-0: propagator is the identity
        self._act_buf[at] = (~iso).astype(np.float64)

    def _grow(self, n_new: int) -> None:
        """Make room for `n_new` rows in every capacity buffer (doubling, amortized O(1))."""
        if n_new <= self._cap:
            return
        cap = max(n_new, 2 * self._cap)
        for name, fill in (("_d_buf", 0.0), ("_dsq_buf", 1.0), ("_dinv_buf", 1.0),
                           ("_m2dinv_buf", -2.0), ("_iso_buf", True), ("_act_buf", 0.0),
                           ("_x_buf", 0.0)):
            old = getattr(self, name)
            grown = np.full(cap, fill, dtype=old.dtype)
            grown[:self.n] = old[:self.n]
            setattr(self, name, grown)
        indptr = np.empty(cap + 1, dtype=self._indptr_buf.dtype)
        indptr[:self.n + 1] = self._indptr_buf[:self.n + 1]
        self._indptr_buf = indptr
        self._cap = cap

    def append(self, new_nodes: int = 0, rows=(), cols=(), weights=()) -> None:
        """Grow the graph by `new_nodes` isolated rows, then add the bonds `rows[i]—cols[i]`.

        `weights` are on the scale of the base W (see `decay_days`). Every bond must be new: a pair
        already in the graph cannot be re-weighted here, which is a full rebuild's job."""
        new_nodes = int(new_nodes)
        if new_nodes < 0:
            raise ValueError("a kernel only grows; shrinking it is a rebuild")
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        w = np.asarray(weights, dtype=np.float64)
        if not (rows.shape == cols.shape == w.shape):
            raise ValueError("rows, cols and weights must align")
        if new_nodes:
            old = self.n
            self._grow(old + new_nodes)
            self.n = old + new_nodes
            self._d_buf[old:self.n] = 0.0
            self._set_degrees(np.arange(old, self.n))
            # pad the base with empty rows: the row pointer repeats its last value
            self._indptr_buf[old + 1:self.n + 1] = self._indptr_buf[old]
            self._W = sp.csr_matrix((self._W_data, self._W_indices,
                                     self._indptr_buf[:self.n + 1]),
                                    shape=(self.n, self.n), copy=False)
        if rows.size:
            if rows.min() < 0 or cols.min() < 0 or max(rows.max(), cols.max()) >= self.n:
                raise ValueError("appended bond endpoints must be nodes of the kernel")
            if np.any(rows == cols):
                raise ValueError("an exp-node cannot bond with itself")
            if not np.all(np.isfinite(w)) or np.any(w <= 0):
                raise ValueError("appended bond weights must be positive and finite")
            add = 2 * rows.size
            if self._m + add > self._dr.size:
                cap = max(64, 2 * self._dr.size, self._m + add)
                for name in ("_dr", "_dc", "_dv"):
                    buf = getattr(self, name)
                    grown = np.zeros(cap, dtype=buf.dtype)
                    grown[:self._m] = buf[:self._m]
                    setattr(self, name, grown)
            s = slice(self._m, self._m + add)
            self._dr[s] = np.concatenate([rows, cols])
            self._dc[s] = np.concatenate([cols, rows])
            self._dv[s] = np.concatenate([w, w])
            self._m += add
            # In bond order, row endpoint then column endpoint: the degree sums are a function of
            # the append sequence alone, so a resumed fold reproduces them bit for bit.
            d = self._d_buf[:self.n]
            np.add.at(d, rows, w)
            np.add.at(d, cols, w)
            self._set_degrees(np.unique(np.concatenate([rows, cols])))
            if self._m > max(_MERGE_MIN, self._W_data.size // _MERGE_FRACTION):
                self._merge_delta()
        if new_nodes or rows.size:
            self._L_cache = None
            self._vals = None

    def _merge_delta(self) -> None:
        """Fold the delta into the CSR base. The delta's matvec is a gather plus a
        `bincount` over every delta entry -- several passes per Chebyshev term where the base
        pays one -- so a delta left to grow until the next consolidation comes to cost more than
        the base it sits beside. Merging once it passes a fixed fraction of the base keeps it
        small at O(nnz) per merge, amortized: the base grows by that fraction each time.

        Changes only the ORDER in which each row's products are summed, so results move at
        rounding (~1e-16 relative). The merge points are a function of the append sequence since
        the last build, which a resumed fold replays exactly, so genesis and resume merge at the
        same appends and stay bit-identical to each other."""
        m = self._m
        W = self._W + sp.csr_matrix((self._dv[:m], (self._dr[:m], self._dc[:m])),
                                    shape=(self.n, self.n))
        W = sp.csr_matrix(W)
        W.sort_indices()
        self._W_data, self._W_indices = W.data, W.indices
        self._indptr_buf[:self.n + 1] = W.indptr
        self._W = sp.csr_matrix((self._W_data, self._W_indices, self._indptr_buf[:self.n + 1]),
                                shape=(self.n, self.n), copy=False)
        self._m = 0

    def _W_full(self) -> sp.csr_matrix:
        """W_base + W_delta as one (n x n) CSR matrix (materialized only for `_L`)."""
        W = self._W
        if self._m:
            W = W + sp.csr_matrix((self._dv[:self._m], (self._dr[:self._m], self._dc[:self._m])),
                                  shape=(self.n, self.n))
        return sp.csr_matrix(W)

    @property
    def _L(self) -> sp.csr_matrix:
        """L_sym, isolated rows/cols zeroed -- built on first use (the spectrum; tests)."""
        if self._L_cache is None:
            self._L_cache = _normalized_laplacian_sym_sparse(self._W_full())
        return self._L_cache

    def _W_times(self, x: np.ndarray) -> np.ndarray:
        """(W_base + W_delta) x, for a vector or a block of columns, into a fresh array."""
        wx = self._W @ x
        if self._m:
            m = self._m
            dr, dc, dv = self._dr[:m], self._dc[:m], self._dv[:m]
            if x.ndim == 1:
                wx += np.bincount(dr, weights=dv * x[dc], minlength=self.n)
            else:
                for j in range(x.shape[1]):
                    wx[:, j] += np.bincount(dr, weights=dv * x[dc, j], minlength=self.n)
        return wx

    def _apply_L(self, y: np.ndarray) -> np.ndarray:
        """L_sym y without forming L: y - D^{-1/2} W D^{-1/2} y, zero on isolated nodes.

        `y` is a vector (n,) or a block of columns (n, k); a block is the same arithmetic per
        column, bit for bit (`csr_matvecs` accumulates each column in the order `csr_matvec`
        does, and the delta is summed per column by the same `bincount`).

        `d_inv_sqrt` is 1 on isolated nodes, which is harmless inside the product: an isolated
        node has no entry in W, so it neither receives nor sends anything; the mask then zeroes
        its row, exactly as `_normalized_laplacian_sym_sparse` does. The element-wise steps run
        in place on the product's own buffer: same operations, same order, no
        temporaries."""
        n = self.n
        dinv, active = self._dinv_buf[:n], self._act_buf[:n]
        if y.ndim == 1:
            x = np.multiply(dinv, y, out=self._x_buf[:n])
        else:
            dinv, active = dinv[:, None], active[:, None]
            x = dinv * y
        wx = self._W_times(x)
        np.multiply(dinv, wx, out=wx)
        np.subtract(y, wx, out=wx)
        np.multiply(active, wx, out=wx)
        return wx

    def eigenvalues(self, count: int) -> np.ndarray:
        """The bottom `count` eigenvalues, ascending, resolved on first use and cached.

        The cache GROWS when a caller needs more than an earlier resolve produced. `_LAZY_EIGS`
        is only the default width: the pipeline's mixing probe indexes by the membrane count,
        which `kmax` caps but does not fix (it is configuration, and the recursive fold's flat
        membrane count is not bounded by it), so a caller that needs lambda_m must be able to ask
        for it. Ask for what you will index — `eigenvalues(m + 1)[m]`, not `vals[m]`.

        Returns exactly `min(count, n)` values however wide the cache happens to be, so what a
        caller sees does not depend on who asked first."""
        if self.n == 0:
            return np.zeros(0)
        want = int(min(max(1, int(count)), self.n))
        if self._vals is None or self._vals.size < want:
            w, _ = smallest_eigpairs(self._L, want)
            self._vals = np.clip(np.asarray(w, dtype=np.float64), 0.0, None)
        return self._vals[:want]

    def eigenvalue_at(self, index: int, probe_keys: Optional[Sequence[str]] = None) -> float:
        """lambda_index alone -- the retention probe's mixing eigenvalue (`pipeline._consolidate`).

        A selection ladder, like `smallest_eigpairs`' own dense/ARPACK crossover:
          * EXACT, `eigenvalues(index + 1)[index]`, when the spectrum is small (n <= the dense
            crossover), the index is a large share of it (4 * (index + 1) >= n), the index is below
            `_eigcount.KPM_MIN_INDEX` (the counting method's bias floor, ~2/m, would eat the error
            budget), no `probe_keys` were given, or KPM_MIXING is off;
          * otherwise Chebyshev eigenvalue counting (`_eigcount.kpm_eigenvalue`), whose guards decline
            -- and this falls back to EXACT -- at a gap, a degenerate cluster or over budget.
        `probe_keys` are one stable key per row (node ids), so a node keeps its probe signs across
        passes. Which rung answered is left in `mixing_rung`."""
        index = int(index)
        if not 0 <= index < self.n:
            raise ValueError(f"eigenvalue index {index} outside [0, {self.n})")
        if (KPM_MIXING and probe_keys is not None and self.n > DENSE_CROSSOVER
                and 4 * (index + 1) < self.n and index >= _eigcount.KPM_MIN_INDEX):
            if len(probe_keys) != self.n:
                raise ValueError(f"{len(probe_keys)} probe keys for a {self.n}-node kernel")
            got = _eigcount.kpm_eigenvalue(self._L, index, probe_keys)
            self.mixing_rung = got.reason
            if got.value is not None:
                return float(got.value)
        else:
            self.mixing_rung = "exact"
        return float(self.eigenvalues(index + 1)[index])

    @property
    def vals(self) -> np.ndarray:
        """The bottom of the spectrum, ascending — `_LAZY_EIGS` wide unless a caller has asked
        `eigenvalues` for more.

        Kept lazy rather than an __init__ product because propagation no longer needs a spectrum:
        only `spectral_gap` and the pipeline's intra-membrane mixing probe index this, both at the
        low end. Resolved through the same partial solver the membrane partition uses, so the two
        agree by construction.

        CALL-ORDER SENSITIVE on the ARPACK path, and deliberately so: this returns a prefix of
        whatever width was resolved last, and a Krylov solve for k eigenpairs is not obliged to
        agree to the last bit with a solve for k' > k. `eigenvalues(45)` followed by `vals` can
        therefore differ from `vals` alone in the final digits. **The widest resolve is
        authoritative** -- it is the better-converged one. Narrowing that guarantee would mean
        resolving on a fixed ladder and discarding work, which costs more than the difference is
        worth; nothing that reaches a digest reads this spectrum at all (the mixing probe's
        values stay in the chronicle, tests/test_retention_probe_nondurable.py), and both
        readers ask for the width they index."""
        return self.eigenvalues(_LAZY_EIGS)

    @property
    def spectral_gap(self) -> float:
        """The second-smallest eigenvalue: the graph's GLOBAL slowest mixing rate, so 1/lambda
        is its slowest mixing timescale. Not a per-membrane escape rate — see the module
        docstring; a membrane's own initial leak rate is its permeability phi(S)."""
        return float(self.vals[1]) if self.n > 1 else 0.0

    def propagate(self, rho: np.ndarray, t: float) -> np.ndarray:
        """Evolve the heat measure: ρ(t) = D^{1/2} e^{−tL_sym} D^{−1/2} ρ. Conserves 1ᵀρ and
        preserves nonnegativity to the propagator's truncation accuracy (~1e-14 per split
        factor; tiny negative dust clipped).

        `rho` may be a block (n, k) of measures, evolved together and returned as a block: one
        sparse pass per Chebyshev term serves all k, and each column equals `propagate` of that
        column alone, bit for bit (the dust floor is per column)."""
        rho = np.asarray(rho, dtype=np.float64)
        if t <= 0 or self.n == 0:
            return rho.copy()
        block = rho.ndim == 2
        col = (lambda a: a[:, None]) if block else (lambda a: a)
        y = y_in = col(self.d_inv_sqrt) * rho
        if not self._iso.all():
            # e^{-tL} y by Chebyshev expansion on M = L - I (spectrum in [-1,1]), split into j
            # factors so the degree never has to track t. K sparse matvecs per factor, no
            # eigendecomposition and no factorization -- and, being a matrix POLYNOMIAL, no
            # sensitivity to the conditioning of L. Cost is O(t) matvecs, where the old
            # eigendecomposition made each propagate O(n^2) independent of t: the trade is
            # overwhelmingly favourable at the t a fold uses (diffusion_rate x epoch length,
            # ~7), and the crossover is far past any t reached outside the tests.
            steps = max(1, int(np.ceil(t / _CHEB_T_STEP)))
            dt = t / steps
            # Every split factor applies the SAME e^{-dt L}, so the coefficients are computed
            # once here rather than per step -- at large t, `steps` runs to the tens of
            # thousands and recomputing a Bessel series inside the loop is pure overhead.
            c = _cheb_trim(_cheb_coeffs(dt, int(np.ceil(dt)) + _CHEB_PAD))
            for _ in range(steps):
                y = self._cheb_step(y, c)
            if self._iso.any():
                # Exact, not approximate: the series does evaluate to e^0 = 1 on these
                # coordinates, but j split factors accumulate ~1e-16 each, and inertness is a
                # stated invariant. (An ALL-isolated graph skips the expansion entirely — the
                # propagator is exactly the identity and this restoration would discard it.)
                y = np.where(col(self._iso), y_in, y)
        out = col(self.d_sqrt) * y
        if block:
            floor = -_DUST * np.maximum(1.0, np.abs(rho).sum(axis=0))
        else:
            floor = -_DUST * max(1.0, abs(rho).sum())
        return np.where(out < 0, np.where(out > floor, 0.0, out), out)

    def _cheb_step(self, y: np.ndarray, c: np.ndarray) -> np.ndarray:
        """One Chebyshev application of e^{-dt L} to y, via the T_k three-term recurrence.

        `c` is `_cheb_trim(_cheb_coeffs(dt, K))`; its length fixes the degree, so the caller owns
        dt.

        FUSED. On a node with bonds, M = L - I = -D^{-1/2} W D^{-1/2}, so the recurrence
        T_{k+1} = 2 M T_k - T_{k-1} is one sparse product, one scale by -2 d^{-1/2} (a power of two
        times the degree factor: exact) and one subtraction -- three element-wise passes, plus the
        c_j accumulation, per term where `2 (apply_L(t) - t) - t_prev` took nine. Equal to that
        form up to rounding (it no longer forms y - a and then subtracts y back out).

        On an ISOLATED node that identity does not hold (M is -I there, the product gives 0), so
        this step leaves garbage on isolated coordinates -- and only there: their rows and columns
        of W are empty, so nothing reaches them or leaves them. `propagate` restores isolated
        coordinates exactly afterwards, which it did already."""
        n = self.n
        if y.ndim == 1:
            dinv, m2dinv = self._dinv_buf[:n], self._m2dinv_buf[:n]
            x = self._x_buf[:n]
        else:
            dinv, m2dinv = self._dinv_buf[:n, None], self._m2dinv_buf[:n, None]
            x = np.empty_like(y)
        t_km1 = y                                   # T_0(M) y
        np.multiply(dinv, y, out=x)
        t_k = self._W_times(x)                      # T_1(M) y = -D^{-1/2} W D^{-1/2} y
        np.multiply(m2dinv, t_k, out=t_k)
        t_k *= 0.5                                  # exact: undoes the 2 in m2dinv
        out = c[0] * t_km1
        tmp = c[1] * t_k
        out += tmp
        for j in range(2, c.size):
            np.multiply(dinv, t_k, out=x)
            t_kp1 = self._W_times(x)
            np.multiply(m2dinv, t_kp1, out=t_kp1)   # 2 M t_k
            t_kp1 -= t_km1                          # T_{k+1}
            np.multiply(c[j], t_kp1, out=tmp)
            out += tmp
            t_km1, t_k = t_k, t_kp1
        return out

    def propagate_sources(self, rho: np.ndarray, t: float, positions: Sequence[int],
                          amounts: Sequence[float], times: Sequence[float]) -> np.ndarray:
        """`propagate(rho, t)` plus, for every j, `amounts[j]` deposited at node `positions[j]` and
        evolved for `times[j]` (0 <= times[j] <= t) -- the sum, in ONE Chebyshev pass.

        Each term is P(tau) v = sum_k c_k(tau) T_k(M) v, so the whole sum is sum_k T_k(M) u_k with
        VECTOR coefficients u_k = c_k(t) D^{-1/2} rho + sum_j c_k(tau_j) a_j D^{-1/2} e_j. Clenshaw's
        recurrence evaluates that in K sparse products, K set by the longest time t, where one
        `propagate` per term would pay K products each. Equal to the sum of separate propagations
        to the truncation accuracy of the longest one (a shorter time's coefficients decay faster,
        so cutting them at the same degree drops less). One split factor only: t <= _CHEB_T_STEP.
        Conservation and nonnegativity hold as for `propagate`, isolated nodes stay exactly inert
        (their deposits simply stay), and tiny negative dust is clipped."""
        rho = np.asarray(rho, dtype=np.float64)
        pos = np.asarray(positions, dtype=np.int64).reshape(-1)
        amt = np.asarray(amounts, dtype=np.float64).reshape(-1)
        tau = np.asarray(times, dtype=np.float64).reshape(-1)
        n = self.n
        if rho.shape != (n,):
            raise ValueError(f"rho must be a vector of the kernel's {n} nodes")
        if not (pos.size == amt.size == tau.size):
            raise ValueError("positions, amounts and times must align")
        if pos.size and (pos.min() < 0 or pos.max() >= n):
            raise ValueError("a deposit position is outside the kernel")
        if not (0.0 <= t <= _CHEB_T_STEP):
            raise ValueError(f"t must lie in [0, {_CHEB_T_STEP}] (one split factor)")
        if tau.size and (tau.min() < 0.0 or tau.max() > t):
            raise ValueError("every deposit time must lie in [0, t]")
        undiffused = rho + np.bincount(pos, weights=amt, minlength=n)
        if t == 0 or n == 0 or self._iso.all():
            return undiffused
        c0 = _cheb_trim(_cheb_coeffs(t, int(np.ceil(t)) + _CHEB_PAD))
        K = c0.size - 1
        C = _cheb_coeffs_rows(tau, K)
        dinv, m2dinv = self._dinv_buf[:n], self._m2dinv_buf[:n]
        v0 = dinv * rho
        w = amt * dinv[pos]

        def coeff(k: int) -> np.ndarray:
            u = c0[k] * v0
            if pos.size:
                u += np.bincount(pos, weights=C[:, k] * w, minlength=n)
            return u

        def two_m(x: np.ndarray) -> np.ndarray:              # 2 M x on bonded nodes, as `_cheb_step`
            y = self._W_times(dinv * x)
            np.multiply(m2dinv, y, out=y)
            return y

        b1 = np.zeros(n)                                      # Clenshaw: b_k = u_k + 2M b_{k+1} - b_{k+2}
        b2 = np.zeros(n)
        for k in range(K, 0, -1):
            b0 = coeff(k) + two_m(b1) - b2
            b2, b1 = b1, b0
        y = coeff(0) + 0.5 * two_m(b1) - b2                   # u_0 + M b_1 - b_2 (0.5 is exact)
        if self._iso.any():
            # d^{-1/2} = 1 on isolated nodes, so their y IS their measure: restored exactly.
            y = np.where(self._iso, undiffused, y)
        out = self.d_sqrt * y
        floor = -_DUST * max(1.0, float(np.abs(rho).sum() + np.abs(amt).sum()))
        return np.where(out < 0, np.where(out > floor, 0.0, out), out)

    def impulse(self, index, amount: float = 1.0) -> np.ndarray:
        rho = np.zeros(self.n)
        for i in np.atleast_1d(index):
            rho[int(i)] += amount
        return rho


def membrane_retention(kernel: HeatKernel, labels: np.ndarray, source: int,
                       t_grid: Sequence[float]) -> List[float]:
    """Fraction of a unit impulse (injected at `source`) still inside the source's membrane
    at each diffusion time. The interpretable 'wall quality' probe, and NG's actual evidence
    for long-run trapping: the escape-rate identity is exact only at t=0, so retention past
    that is MEASURED here per membrane per epoch rather than derived (module docstring)."""
    labels = np.asarray(labels)
    inside = labels == labels[int(source)]
    rho0 = kernel.impulse(int(source), 1.0)
    out = []
    for t in t_grid:
        rho = np.clip(kernel.propagate(rho0, float(t)), 0.0, None)
        tot = float(rho.sum())
        out.append(float(rho[inside].sum() / tot) if tot > 0 else 0.0)
    return out


#: Impulses per block in `membrane_retention_batch`: wide enough to amortize each sparse pass,
#: narrow enough that the (n x block) temporaries stay small at large n.
RETENTION_BLOCK = 64


def membrane_retention_batch(kernel: HeatKernel, labels: np.ndarray, sources: Sequence[int],
                             t: float) -> List[float]:
    """`membrane_retention(kernel, labels, s, [t])[0]` for every s in `sources`, propagated
    as blocks of impulses: one sparse pass per Chebyshev term serves a whole block
    instead of one membrane. Each value equals the single-source probe bit for bit -- the block
    propagate is column-wise exact and the sums below are the same reductions."""
    labels = np.asarray(labels)
    sources = [int(s) for s in sources]
    out: List[float] = []
    for lo in range(0, len(sources), RETENTION_BLOCK):
        chunk = sources[lo:lo + RETENTION_BLOCK]
        rho0 = np.zeros((kernel.n, len(chunk)))
        rho0[chunk, np.arange(len(chunk))] = 1.0
        rho = np.clip(kernel.propagate(rho0, float(t)), 0.0, None)
        for j, s in enumerate(chunk):
            r = np.ascontiguousarray(rho[:, j])
            tot = float(r.sum())
            out.append(float(r[labels == labels[s]].sum() / tot) if tot > 0 else 0.0)
    return out


def membrane_heat(heat: np.ndarray, labels: np.ndarray) -> Dict[int, float]:
    """Per-membrane salience: the heat mass currently trapped inside each membrane."""
    labels = np.asarray(labels)
    h = np.clip(np.asarray(heat, dtype=np.float64), 0.0, None)
    return {int(s): float(h[labels == s].sum()) for s in sorted(set(int(x) for x in labels))}


def heat_share(membrane_heat_mass: float, total_heat: float) -> float:
    """An engram's heat as its fraction of the whole field, in [0, 1].

    Raw heat has no scale: it grows with recall traffic, and an engram's long-run share of it
    tends to its share of bond volume, vol(E)/vol(G), because diffusion equalizes heat per unit
    degree. The share is what a reader can compare across engrams, folds and corpora. The
    shares of all engrams sum to at most 1: nodes outside an engram (unmembraned, or in a
    membrane too small or too junk to serve) hold the rest. 0 for an empty field."""
    if not (total_heat > 0):
        return 0.0
    return float(min(1.0, max(0.0, membrane_heat_mass / total_heat)))


#: Below this, `2^{-dt/half_life}` has annihilated the field: diffusing first cannot change a
#: result that is about to be multiplied by ~0. See `HeatField.evolve`.
_DECAY_FLOOR = 1e-15


class HeatField:
    """The stateful heat vector over the ACTIVE exp-nodes, evolving by (decay × diffusion).

    evolve(dt):  h ← 2^{−dt/half_life} · Propagate(h, diffusion_rate·dt)
    inject(i,a): h_i ← h_i + a       (an activation / droplet / spark)

    Decay is the ONLY sink (recency forgetting of salience); diffusion merely redistributes.
    Alignment with the active-node index is owned by the pipeline (rows added on spark /
    rebirth, removed on detachment).

    BINNED (`bin_days` > 0). Evolving per event costs a whole-graph propagation per
    arrival -- 45% of a 30k-node fold. A binned field instead keeps h at the time its open bin
    started plus a QUEUE of the deposits made since, each with its time, and evolves once when
    the bin closes: `advance` closes it when the next event would take it past `bin_days`, and
    `flush` closes it on demand (the pipeline does, before anything reads heat). The close is one
    `HeatKernel.propagate_sources` pass in which every deposit still diffuses and decays for
    exactly its own elapsed time. The one approximation is the graph: the whole bin diffuses on
    the graph as it stands at the close, so a node admitted mid-bin is bonded for the whole bin.
    `bin_days=0` uses per-event propagation. A saturating deposit reads the TOTAL, which
    diffusion conserves, so the binned field tracks it exactly (decay is one scalar).
    Reading `h` while a bin is open raises: every reader must see a closed bin.
    """

    def __init__(self, n: int, half_life_days: float = 30.0, diffusion_rate: float = 1.0,
                 bin_days: float = 0.0):
        if half_life_days <= 0:
            raise ValueError("half_life_days must be positive")
        if diffusion_rate < 0:
            raise ValueError("diffusion_rate must be nonnegative")
        if isinstance(bin_days, bool) or not (np.isfinite(bin_days) and bin_days >= 0):
            raise ValueError("bin_days must be a finite number >= 0 (0 = evolve per event)")
        self._h = np.zeros(int(n), dtype=np.float64)
        self.half_life_days = float(half_life_days)
        self.diffusion_rate = float(diffusion_rate)
        self.bin_days = float(bin_days)
        self._open = 0.0                         # days the open bin spans (binned only)
        self._queue: List[tuple] = []            # (offset into the bin, position, amount)
        self._total = 0.0                        # binned only: the exact running total

    @property
    def h(self) -> np.ndarray:
        if self.stale:
            raise RuntimeError("heat read while its bin is open: close it first "
                               "(HeatField.flush, or NGState.sync_heat in the pipeline)")
        return self._h

    @h.setter
    def h(self, value) -> None:
        self._h = value
        self._open, self._queue = 0.0, []
        self._total = float(np.sum(value))

    @property
    def stale(self) -> bool:
        """Whether a bin is open: time has passed or heat was deposited since the last close."""
        return self._open > 0.0 or bool(self._queue)

    @property
    def total(self) -> float:
        if self.bin_days > 0:
            return float(self._total)
        return float(self._h.sum())

    def advance(self, dt_days: float, kernel_of) -> None:
        """Move a BINNED field's clock by `dt_days`; `kernel_of()` returns the kernel to close the
        bin on, and is called only when it closes. A bin that would pass `bin_days` closes at
        the new time in one pass; a gap too long for one Chebyshev factor closes the bin first,
        then evolves the plain field across the gap (`evolve`, which splits)."""
        if self.bin_days <= 0:
            raise RuntimeError("advance is the binned field's clock; a per-event field evolves")
        if not (dt_days >= 0):
            raise ValueError("time cannot run backwards in a replay")
        if dt_days == 0 or self._h.size == 0:
            return
        self._total *= 2.0 ** (-dt_days / self.half_life_days)
        span = self._open + dt_days
        rate = self.diffusion_rate
        # A bin never outgrows one Chebyshev factor, so a flush is always a single pass.
        longest = self.bin_days if rate == 0 else min(self.bin_days, _CHEB_T_STEP / rate)
        if span <= longest:
            self._open = span
            return
        if rate * span <= _CHEB_T_STEP:
            self._open = span
            self.flush(kernel_of())
            return
        self.flush(kernel_of())
        self._evolve(dt_days, kernel_of())
        self._total = float(self._h.sum())

    def flush(self, kernel: Optional[HeatKernel]) -> None:
        """Close the open bin on `kernel` (the graph as it stands): h, and every queued deposit,
        evolved to now in one pass. A no-op when no bin is open."""
        if not self.stale:
            return
        span, queue = self._open, self._queue
        self._open, self._queue = 0.0, []
        hl, rate, n = self.half_life_days, self.diffusion_rate, self._h.size
        pos = np.fromiter((q[1] for q in queue), dtype=np.int64, count=len(queue))
        tau = np.fromiter((span - q[0] for q in queue), dtype=np.float64, count=len(queue))
        amt = np.fromiter((q[2] for q in queue), dtype=np.float64, count=len(queue))
        amt = amt * np.exp2(-tau / hl)
        rho = self._h * 2.0 ** (-span / hl)
        if kernel is None or rate == 0 or span == 0:
            out = rho + np.bincount(pos, weights=amt, minlength=n)
        else:
            if kernel.n != n:
                raise ValueError(f"heat/kernel size mismatch: {n} vs {kernel.n}")
            out = kernel.propagate_sources(rho, rate * span, pos, amt, rate * tau)
        np.clip(out, 0.0, None, out=out)
        self._h = out
        self._total = float(out.sum())

    def evolve(self, dt_days: float, kernel: Optional[HeatKernel]) -> None:
        if self.bin_days > 0:
            raise RuntimeError("a binned field moves with advance(), not evolve()")
        self._evolve(dt_days, kernel)

    def _evolve(self, dt_days: float, kernel: Optional[HeatKernel]) -> None:
        if not (dt_days >= 0):             # catches NaN (NaN < 0 is False → would slip through)
            raise ValueError("time cannot run backwards in a replay")
        if dt_days == 0 or self._h.size == 0:
            return
        decay = 2.0 ** (-dt_days / self.half_life_days)
        if kernel is not None and self.diffusion_rate > 0:
            if kernel.n != self._h.size:
                raise ValueError(f"heat/kernel size mismatch: {self._h.size} vs {kernel.n}")
            # Chebyshev propagation costs O(t * nnz), where the old dense exponential cost
            # O(n^2) regardless of t. So a large dt now buys real work -- and once `decay`
            # has underflowed, every bit of it is multiplied by exactly 0.0. Measured before
            # this guard: evolve(dt_days=1e5) at n=3000 spent 2.39s to produce an all-zero
            # field. Unreachable through the pipeline (consolidation ticks bound dt to
            # `consolidate_every_days`), so this guards the public API, and documents that
            # cost is now sensitive to t.
            if decay > _DECAY_FLOOR:
                self._h = kernel.propagate(self._h, self.diffusion_rate * dt_days)
        self._h = self._h * decay
        np.clip(self._h, 0.0, None, out=self._h)

    def inject(self, index: int, amount: float) -> None:
        if not (amount >= 0):              # catches NaN too — a NaN injection poisons the field
            raise ValueError("heat injections are nonnegative finite amounts")
        self._add(int(index), float(amount))

    def _add(self, index: int, amount: float) -> None:
        """One deposit: into h directly, or onto the open bin's queue at the bin's current time."""
        if self.bin_days > 0:
            if not 0 <= index < self._h.size:
                raise IndexError(f"heat position {index} outside the field of {self._h.size}")
            self._queue.append((self._open, index, amount))
            self._total += amount
        else:
            self._h[index] += amount

    def deposit(self, positions: Sequence[int], amounts: Sequence[float],
                capacity: Optional[float] = None) -> List[float]:
        """Inject one event's heat as a batch; returns the amount each position received.

        `capacity=None` is plain `inject`, in order, so an uncapped field is unchanged to the bit.

        With a capacity M, the batch's raw total A raises the field's total H along

            H  ->  M - (M - H) * exp(-A / M)

        and each position receives its raw amount's share of that increase. Three properties
        follow, and they are why this form and not a clip:
          - BOUNDED: a deposit never lifts H to M, however large A is; one recall that credits
            a hundred notes cannot overfill the field.
          - LINEAR WHEN COLD: the increase is A * (1 - H/M) to first order, so a field far
            below capacity behaves as the additive one did.
          - ORDER-FREE: two deposits A then B compose to M - (M - H) * exp(-(A + B)/M), which is
            one deposit of A + B. The split is proportional within a batch, so the order of a
            recall's node ids cannot favour the first id.
        A field already at or above M (decay never adds heat, but detaching nodes lowers M)
        receives nothing until decay brings it back under."""
        amounts = [float(a) for a in amounts]
        # Finite as well as nonnegative: an infinite amount would make the saturating split
        # inf * 0 = NaN and poison the whole field.
        if any(not (np.isfinite(a) and a >= 0) for a in amounts):
            raise ValueError("heat injections are nonnegative finite amounts")
        if capacity is None:
            for i, a in zip(positions, amounts):
                self.inject(i, a)
            return amounts
        raw = float(sum(amounts))
        # An empty batch deposits nothing BEFORE the capacity is judged: a recall none of whose
        # ids resolve, replayed while no node is active, arrives with capacity 0 and must stay
        # the no-op it always was rather than fail every fold of its scope.
        if raw <= 0:
            return [0.0] * len(amounts)
        capacity = float(capacity)
        if not (np.isfinite(capacity) and capacity > 0):
            raise ValueError("heat capacity must be a positive finite number")
        room = capacity - self.total
        if room <= 0:
            return [0.0] * len(amounts)
        scale = float(room * -np.expm1(-raw / capacity) / raw)
        out = [a * scale for a in amounts]
        for i, a in zip(positions, out):
            self._add(int(i), a)
        return out

    def add_node(self) -> int:
        """Append a (cold) row for a newly admitted exp-node; returns its index."""
        self._h = np.append(self._h, 0.0)
        return self._h.size - 1

    def remove_nodes(self, positions: Sequence[int]) -> None:
        h = self.h                          # a binned field must be closed: positions move here
        keep = np.ones(h.size, dtype=bool)
        keep[list(positions)] = False
        self._h = h[keep]
        self._total = float(self._h.sum())
