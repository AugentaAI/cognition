"""One interior eigenvalue by Chebyshev eigenvalue counting -- the kernel polynomial method (KPM).

The retention probe (`pipeline._consolidate`, step 4, opt-in) needs ONE number,
lambda_m, the (m+1)-th smallest eigenvalue of the heat kernel's L_sym, where m is the membrane
count. The exact path resolves the bottom m + 1 eigenpairs with ARPACK, which keeps about 2m
Lanczos vectors: about n * m^2 work and n * 2m memory. Under the token cap m grows with n, so that
is cubic. This module reads lambda_m off the eigenvalue COUNT instead:

    N(sigma) = #{i : lambda_i < sigma} = tr theta(sigma - L),    lambda_m = N^{-1}(m + 1/2).

  * The step theta(sigma - L) is expanded in Chebyshev polynomials of M = L - I (spectrum in
    [-1, 1]). With x = cos(theta) a Chebyshev series is a Fourier cosine series, so the step's
    coefficients are c_0 = (pi - a)/pi and c_k = -2 sin(k a)/(k pi), a = arccos(sigma - 1), and the
    truncation's Gibbs ringing is damped by a kernel g_k -- Lanczos sigma-factors for the estimate,
    the positive Jackson kernel for the guards (Silver & Roeder, IJMPC 5, 735 (1994); Weisse,
    Wellein, Alvermann & Fehske, Rev. Mod. Phys. 78, 275 (2006)).
  * The trace is estimated with Rademacher probes, tr A ~ (1/p) sum_j z_j^T A z_j (Hutchinson
    1989), so only the moments mu_k = z^T T_k(M) z are needed, K/2 sparse block products with the
    doubling identities T_2k = 2 T_k^2 - T_0 and T_2k+1 = 2 T_k+1 T_k - T_1 (Weisse et al. II.D).
  * N(sigma) is then an O(K) sum for any sigma, and bisection inverts it. Counting eigenvalues in
    an interval this way is Di Napoli, Polizzi & Saad, NLAA 23, 674 (2016).

Cost O(K * p * nnz), memory O(n * p): no Krylov basis.

WHAT IT CAN AND CANNOT RESOLVE. At any affordable K the method inverts a SMOOTHED counting function,
and the eigenvalue staircase sits up to ~2 eigenvalues away from it: a relative bias floor of about
2/m (worst measured 1.71/m over five real operators at K = 96). It is therefore only used for
m >= 4/eps (`KPM_MIN_INDEX`). Near a spectral gap or a degenerate cluster the count is flat or
jumps, the inversion is ill-posed, and the guards hand the call back to the exact solver.

The constants below document parameter calibration and the fallback conditions.

Contract
--------
Input : `L`      -- (n x n) symmetric sparse operator with spectrum in [0, 2] (the heat kernel's
                    L_sym; isolated nodes may be zeroed rows/cols, eigenvalue 0).
        `index`  -- the 0-based eigenvalue index wanted (the probe asks for m).
        `keys`   -- one stable key per row (node ids): probe signs are a hash of the key, so a
                    node keeps its signs across passes, compaction and restore.
        `eps`    -- relative accuracy target at 95%, two-sided.
Output: `kpm_eigenvalue(L, index, keys, eps)` -> `KpmResult(value, reason, probes, rel_sd)`:
                    `value` is the estimate, or None when a guard or the budget declines (then
                    `reason` names which and the caller must solve exactly).
        `probe_signs(keys, start, stop)` -> (n, stop - start) float64 array of +/-1.
        `chebyshev_moments(L, signs, K)` -> (K + 1, p) per-probe moments z_j^T T_k(L - I) z_j.
        `count`, `density`, `root` -- the damped count, its derivative, and its inverse.
Pure  : deterministic given the inputs (the probes are a keyed hash, not an RNG); no I/O or global
        state. Exactly reproducible within one BLAS build, like every sparse product here.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import scipy.sparse as sp

#: Relative accuracy target on lambda_m, 95% two-sided. lambda_m itself moves 1-3% between daily
#: passes and 0.1-0.4% between hourly ones (most of it m changing), and the retention probe moves
#: about 0.25x the relative error in lambda_m.
KPM_EPS = 0.01
#: Below this index the staircase floor (~2/m) leaves no error budget at KPM_EPS. Equal-cost
#: break-even against ARPACK measured near 3/eps; 4/eps keeps KPM at least ~5x cheaper.
KPM_MIN_INDEX = math.ceil(4 / KPM_EPS)
#: Chebyshev degree. With Lanczos sigma-factors K = 96 already reaches the staircase floor (worst
#: exact bias 1.71/m over five real operators); the Jackson kernel needed ~160.
KPM_DEGREE = 96
#: Probes in the first stage; its own variance sizes the second (Stein's two-stage estimate).
KPM_PILOT = 32
#: Probe columns generated and propagated together: bounds the working set at 3 x n x KPM_BLOCK
#: float64 (plus the signs of one block).
KPM_BLOCK = 128
#: Hard ceiling on probes, whatever the budget below allows.
KPM_MAX_PROBES = 4096
#: Budget: K * p <= KPM_COST_RATIO * m^2, i.e. KPM at most a fifth of ARPACK's predicted cost.
#: ARPACK ~ alpha * n * m^2 and KPM ~ beta * n * K * p measured alpha/beta ~ 2.4 (M5, one thread).
KPM_COST_RATIO = 0.48
#: Bias allowance max(BIAS_MIN, BIAS_FLOOR / m): the staircase floor, worst measured 1.71/m.
BIAS_FLOOR = 2.0
BIAS_MIN = 0.001
#: Gap guard: over +/-GAP_STEP of the estimate the (Jackson) count must move by at least
#: GAP_MIN_CHANGE of the target in each direction, or lambda_m sits at a gap edge.
GAP_STEP = 0.2
GAP_MIN_CHANGE = 0.1
#: Local spectral dimension guard: d = 2 lambda rho / (m + 1/2), the Weyl exponent the (Jackson)
#: count implies at the estimate. Calibrated: real capped claim graphs 1.9-2.9, a 64-d
#: synthetic kNN graph 13-14, degenerate clique fixtures (an eigenvalue of multiplicity ~2,000 at
#: the target) 76-84. Above DIM_MAX the count jumps there and the inversion is declined.
DIM_MAX = 40.0
#: Kernel agreement guard, in local eigenvalue spacings: the Lanczos and Jackson roots from the same
#: moments differ by their smoothing biases in the bulk (calibrated 0.3-3.7 on real graphs, up to
#: 19.6 on the 64-d synthetic) but by a kernel width at a jump (271-285 on the clique fixtures).
AGREE_SPACINGS = 50.0

_T975 = {31: 2.0395134464}           # Student t, 0.975 quantile, by degrees of freedom
_BISECT_STEPS = 64
_PERSON = b"ng-kpm"                    # blake2b personalization: these probes and nothing else


@dataclass(frozen=True)
class KpmResult:
    value: Optional[float]   # the estimate, or None: solve exactly
    reason: str              # "kpm", or why it declined: "gap", "cluster", "floor", "budget"
    probes: int
    rel_sd: float            # self-reported relative standard deviation of `value`


def probe_signs(keys: Sequence[str], start: int, stop: int) -> np.ndarray:
    """Rademacher probes [start, stop) as an (n, stop - start) float64 array of +/-1.

    The sign of probe j at a node is bit (j mod 512) of blake2b(key, salt=j // 512), 64-byte
    digest: a function of the node's key alone, so a node keeps its signs when others arrive,
    leave or move (common random numbers: pass-to-pass jitter measured 0.06% against 0.93% for
    fresh probes), and platform-independent."""
    n = len(keys)
    if stop <= start:
        return np.zeros((n, 0))
    first, last = start // 512, (stop - 1) // 512
    blocks = []
    for block in range(first, last + 1):
        salt = block.to_bytes(16, "little")
        raw = b"".join(hashlib.blake2b(str(k).encode("utf-8"), digest_size=64, person=_PERSON,
                                       salt=salt).digest() for k in keys)
        blocks.append(np.unpackbits(np.frombuffer(raw, dtype=np.uint8).reshape(n, 64),
                                    axis=1, bitorder="little"))
    bits = np.concatenate(blocks, axis=1)[:, start - 512 * first:stop - 512 * first]
    return bits.astype(np.float64) * 2.0 - 1.0


def chebyshev_moments(L: sp.spmatrix, signs: np.ndarray, K: int) -> np.ndarray:
    """Per-probe moments z_j^T T_k(L - I) z_j for k = 0..K, as a (K + 1, p) array.

    The doubling identities give two moments per sparse block product: with t_k = T_k(M) z,
    z^T T_2k z = 2 t_k.t_k - z.z and z^T T_2k+1 z = 2 t_k+1.t_k - z^T M z."""
    n = L.shape[0]
    M = (sp.csr_matrix(L) - sp.eye(n, format="csr")).tocsr()
    p = signs.shape[1]
    mu = np.empty((K + 1, p))
    for c0 in range(0, p, KPM_BLOCK):
        z = signs[:, c0:c0 + KPM_BLOCK]
        t_prev, t_cur = z, M @ z
        d0, d1 = (z * z).sum(axis=0), (z * t_cur).sum(axis=0)
        cols = slice(c0, c0 + z.shape[1])
        mu[0, cols] = d0
        if K >= 1:
            mu[1, cols] = d1
        for k in range(1, K // 2 + 1):
            mu[2 * k, cols] = 2.0 * (t_cur * t_cur).sum(axis=0) - d0
            if 2 * k + 1 > K:
                break
            t_next = 2.0 * (M @ t_cur) - t_prev
            mu[2 * k + 1, cols] = 2.0 * (t_next * t_cur).sum(axis=0) - d1
            t_prev, t_cur = t_cur, t_next
    return mu


def lanczos_kernel(K: int) -> np.ndarray:
    """Lanczos sigma-factors sinc(k / (K + 1)): the estimate's damping."""
    return np.sinc(np.arange(K + 1) / (K + 1))


def jackson_kernel(K: int) -> np.ndarray:
    """The Jackson kernel: positive, so the damped count is monotone -- the guards' damping."""
    k = np.arange(K + 1)
    q = np.pi / (K + 1)
    return ((K - k + 1) * np.cos(q * k) + np.sin(q * k) / np.tan(q)) / (K + 1)


def _step(K: int, sigma: float) -> np.ndarray:
    a = math.acos(min(1.0, max(-1.0, sigma - 1.0)))
    k = np.arange(1, K + 1)
    return np.concatenate([[(math.pi - a) / math.pi], -2.0 * np.sin(k * a) / (k * math.pi)])


def _step_slope(K: int, sigma: float) -> np.ndarray:
    x = min(1.0 - 1e-15, max(-1.0 + 1e-15, sigma - 1.0))
    a = math.acos(x)
    k = np.arange(1, K + 1)
    return np.concatenate([[1.0 / math.pi], 2.0 * np.cos(k * a) / math.pi]) / math.sqrt(1.0 - x * x)


def count(mom: np.ndarray, sigma: float, g: np.ndarray) -> float:
    """The damped eigenvalue count below `sigma` from mean moments `mom`."""
    K = g.size - 1
    return float((g * _step(K, sigma) * mom[:K + 1]).sum())


def density(mom: np.ndarray, sigma: float, g: np.ndarray) -> float:
    """d count / d sigma: the damped density of states at `sigma`, eigenvalues per unit."""
    K = g.size - 1
    return float((g * _step_slope(K, sigma) * mom[:K + 1]).sum())


def root(mom: np.ndarray, target: float, g: np.ndarray) -> float:
    """sigma in [0, 2] where the damped count crosses `target`, by a fixed-step bisection."""
    lo, hi = 0.0, 2.0
    for _ in range(_BISECT_STEPS):
        mid = 0.5 * (lo + hi)
        if count(mom, mid, g) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _rel_sd(mu: np.ndarray, sigma: float, g: np.ndarray, rho: float) -> float:
    K = g.size - 1
    per_probe = (g[:, None] * _step(K, sigma)[:, None] * mu[:K + 1]).sum(axis=0)
    sd_count = float(per_probe.std(ddof=1)) / math.sqrt(mu.shape[1])
    return sd_count / max(rho, 1e-300) / max(sigma, 1e-300)


def _guard(mom: np.ndarray, index: int, lam: float, gj: np.ndarray) -> Optional[str]:
    """Why the inversion at `lam` is not trustworthy, or None."""
    t = index + 0.5
    up = count(mom, min(lam * (1.0 + GAP_STEP), 2.0), gj)
    dn = count(mom, lam * (1.0 - GAP_STEP), gj)
    if up < t * (1.0 + GAP_MIN_CHANGE) or dn > t * (1.0 - GAP_MIN_CHANGE):
        return "gap"
    rho = density(mom, lam, gj)
    if not rho > 0.0:
        return "gap"
    if 2.0 * lam * rho / t > DIM_MAX:
        return "cluster"
    return None


def kpm_eigenvalue(L: sp.spmatrix, index: int, keys: Sequence[str],
                   eps: float = KPM_EPS) -> KpmResult:
    """lambda_index of `L` to relative `eps` at 95%, or a reason to solve exactly instead."""
    n = L.shape[0]
    if len(keys) != n:
        raise ValueError(f"{len(keys)} probe keys for a {n}-row operator")
    index = int(index)
    if not (0 <= index < n):
        raise ValueError(f"eigenvalue index {index} outside [0, {n})")
    K, t = KPM_DEGREE, index + 0.5
    allowance = max(BIAS_MIN, BIAS_FLOOR / max(index, 1))
    if eps <= allowance:
        return KpmResult(None, "floor", 0, math.inf)
    gl, gj = lanczos_kernel(K), jackson_kernel(K)

    mu = chebyshev_moments(L, probe_signs(keys, 0, KPM_PILOT), K)
    mom = mu.mean(axis=1)
    lam_j = root(mom, t, gj)
    why = _guard(mom, index, lam_j, gj)
    if why:
        return KpmResult(None, why, KPM_PILOT, math.inf)
    lam = root(mom, t, gl)
    rho = density(mom, lam, gl)
    if not rho > 0.0:
        return KpmResult(None, "gap", KPM_PILOT, math.inf)
    rel_sd = _rel_sd(mu, lam, gl, rho)

    need = int(math.ceil(KPM_PILOT * (_T975[KPM_PILOT - 1] * rel_sd / (eps - allowance)) ** 2))
    budget = min(KPM_MAX_PROBES, int(KPM_COST_RATIO * index * index / K))
    if need > budget:
        return KpmResult(None, "budget", KPM_PILOT, rel_sd)
    if need > KPM_PILOT:
        # One KPM_BLOCK of signs at a time, so the probes never sit in memory all at once.
        edges = [KPM_PILOT, *range((KPM_PILOT // KPM_BLOCK + 1) * KPM_BLOCK, need, KPM_BLOCK), need]
        mu = np.concatenate([mu, *(chebyshev_moments(L, probe_signs(keys, a, b), K)
                                   for a, b in zip(edges, edges[1:]))], axis=1)
        mom = mu.mean(axis=1)
        lam = root(mom, t, gl)
        rho = density(mom, lam, gl)
        if not rho > 0.0:
            return KpmResult(None, "gap", need, math.inf)
        rel_sd = _rel_sd(mu, lam, gl, rho)
    lam_j = root(mom, t, gj)
    spacing = 1.0 / rho
    if abs(lam - lam_j) > AGREE_SPACINGS * spacing + 2.0 * _T975[KPM_PILOT - 1] * rel_sd * lam:
        return KpmResult(None, "cluster", mu.shape[1], rel_sd)
    return KpmResult(lam, "kpm", mu.shape[1], rel_sd)
