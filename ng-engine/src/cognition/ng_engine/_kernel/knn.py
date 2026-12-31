"""Exact k-nearest neighbours by inner product: a symmetric, tiled, bucketed top-k.

The fold's semantic graph needs, for every active node, its k largest inner products with every
other node. The brute-force answer is the whole Gram matrix X Xᵀ, and that is what this computes
-- but never all at once, and each product only once:

  * SYMMETRIC TILES. Only tiles (I, J) with J >= I of X Xᵀ are multiplied (the strict upper
    triangle inside a diagonal tile). A tile feeds the buckets of its rows I directly and the
    buckets of its rows J through its transpose, so s_ij = s_ji is one computed number:
    n(n-1)/2 * d multiply-adds instead of n^2 * d, and the graph cannot be asymmetric by rounding.
  * BOUNDED BUCKETS. Each node keeps its k best candidates from the start, never a full row.
    Memory is O(n*k) plus one tile, where sklearn's chunked brute force held a ~1 GiB distance
    slab and copies of it (2.4 GB measured from ~11.6k nodes, over the fold pod's 2 GiB limit).
  * ROOT REJECTION. Before a tile is merged, every entry is compared against its row's current
    k-th best (the "heap root"); only entries that could enter the bucket are merged. After the
    first tiles almost nothing passes, so selection costs one comparison per entry.
  * NO RENORMALIZATION. Inputs are taken as given; the fold's embeddings are unit vectors
    already, so the inner product is the cosine.

Determinism. Neighbours are ranked by a strict total order -- similarity descending, then
`order_key` ascending -- so the result is a function of the similarities alone: ties are broken
by key, not by which tile a candidate arrived in or where it sat in a buffer. The self pair is
excluded by index (a duplicate vector is a legitimate neighbour, not "self"). Every tile is one
BLAS product whose inputs do not depend on the thread count, so with the fold's pinned BLAS
threads the similarities are reproducible bit for bit.

Contract
--------
Input : `x`         -- (n, d) float array; computed in `dtype` (default float32).
        `k`         -- neighbours per node; clamped to n - 1.
        `block`     -- tile edge; working memory is a few block^2 arrays (one tile, its masks
                       and a partition), ~25 MB at the default 1024 in float32.
        `order_key` -- optional length-n integer tie-break key (default: row position).
Output: `(idx, sim)` -- (n, min(k, n-1)) int64 neighbour rows and their similarities in `dtype`,
        each row ordered best first by the total order above.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

_NO_KEY = np.iinfo(np.int64).max          # sorts an empty bucket slot after every real neighbour
#: A heavy row wider than twice this is cut at the kk-th best of a strided sample of about this
#: many of its columns, not of all of them (`_merge`). The cut keeps a few times kk
#: candidates instead of kk, and the sort that follows is what picks the top kk either way.
SAMPLE_COLUMNS = 2048


def topk_symmetric(x: np.ndarray, k: int, *, block: int = 1024,
                   order_key: Optional[np.ndarray] = None,
                   dtype=np.float32) -> Tuple[np.ndarray, np.ndarray]:
    """The k largest inner products of every row with every other row (see module docstring)."""
    x = np.ascontiguousarray(x, dtype=dtype)
    if x.ndim != 2:
        raise ValueError("x must be a 2-D (n, d) array")
    n = x.shape[0]
    if k < 1:
        raise ValueError("k must be >= 1")
    if block < 1:
        raise ValueError("block must be >= 1")
    kk = min(int(k), max(n - 1, 0))
    best_j = np.full((n, kk), -1, dtype=np.int64)
    best_s = np.full((n, kk), -np.inf, dtype=dtype)
    if kk == 0:
        return best_j, best_s
    keys = (np.arange(n, dtype=np.int64) if order_key is None
            else np.asarray(order_key, dtype=np.int64))
    if keys.shape != (n,):
        raise ValueError("order_key must have one entry per row")

    _symmetric_tiles(x, np.arange(n), best_s, best_j, keys, kk, block)
    return best_j, best_s


def _symmetric_tiles(x: np.ndarray, members: np.ndarray, best_s: np.ndarray, best_j: np.ndarray,
                     keys: np.ndarray, kk: int, block: int) -> None:
    """Every pair within `members` exactly once, into both endpoints' buckets."""
    for a in range(0, members.size, block):
        ri = members[a:a + block]
        xi = _rows_of(x, ri)
        for b in range(a, members.size, block):
            rj = members[b:b + block]
            t = xi @ _rows_of(x, rj).T
            diagonal = b == a
            if diagonal:
                # keep the strict upper triangle; its transpose carries the lower
                t[np.tril_indices(t.shape[0], m=t.shape[1])] = -np.inf
            _merge(best_s, best_j, ri, t, rj, keys, kk, diagonal)
            _merge(best_s, best_j, rj, t.T, ri, keys, kk, diagonal)   # a view: no copy


def _rows_of(x: np.ndarray, r: np.ndarray) -> np.ndarray:
    """x[r], as a view when `r` is one contiguous ascending run (the full-build case)."""
    if r.size and r[-1] - r[0] + 1 == r.size and (r.size == 1 or np.all(np.diff(r) == 1)):
        return x[r[0]:r[-1] + 1]
    return x[r]


def _merge(best_s: np.ndarray, best_j: np.ndarray, rows: np.ndarray, t: np.ndarray,
           cols: np.ndarray, keys: np.ndarray, kk: int, masked: bool) -> None:
    """Merge tile `t` (row indices `rows`, column indices `cols`) into the buckets of `rows`.

    Buckets are kept sorted best first, so column kk-1 is each row's current k-th best: the root.
    An entry below its root can never enter the bucket; an entry EQUAL to it can, if its key is
    lower, so the comparison is >=. A row whose surviving entries are many (a bucket still being
    filled) is first cut to the entries at or above its own k-th largest in this tile -- anything
    lower is beaten by k entries of the tile alone -- so the sort below stays small. `masked`
    marks a diagonal tile, whose -inf entries must never count even against an empty bucket.

    On a wide tile the cut is taken at the kk-th best of a strided SAMPLE of the row's columns.
    The kk-th best of a subset is at most the row's own, so that cut keeps every entry
    the exact one keeps, plus some below it that kk better entries outrank in the sort. Same
    buckets, without partitioning every column of every new row of every novelty batch.
    """
    m, c = t.shape
    if m == 0 or c == 0:
        return
    tau = best_s[rows, kk - 1]
    mask = t >= tau[:, None]
    if masked:
        mask &= np.isfinite(t)
    counts = mask.sum(axis=1)
    heavy = np.flatnonzero(counts > 4 * kk)
    if heavy.size and c > kk:
        whole = heavy.size == m
        sub = t if whole else t[heavy]
        if c > 2 * SAMPLE_COLUMNS and SAMPLE_COLUMNS >= kk:     # the probe holds >= SAMPLE_COLUMNS
            probe = sub[:, ::c // SAMPLE_COLUMNS]
            kth = np.partition(probe, probe.shape[1] - kk, axis=1)[:, probe.shape[1] - kk]
        else:
            kth = np.partition(sub, c - kk, axis=1)[:, c - kk]  # each row's kk-th largest
        if whole:
            mask &= t >= kth[:, None]
        else:
            mask[heavy] &= sub >= kth[:, None]
    hit = np.flatnonzero(mask.any(axis=1))
    if hit.size == 0:
        return

    # The (row, column) pairs of the mask in row-major order: what `np.nonzero(mask[hit])` gave,
    # mapped back through `hit`, but a flat scan is ~10x faster than a 2-D one on a wide mask.
    cand_r, c_loc = np.divmod(np.flatnonzero(mask), c)
    cand_s = t[cand_r, c_loc]
    cand_j = cols[c_loc]
    old_rows = rows[hit]
    R = np.concatenate([np.repeat(hit, kk), cand_r])
    S = np.concatenate([best_s[old_rows].ravel(), cand_s])
    J = np.concatenate([best_j[old_rows].ravel(), cand_j])
    K = np.where(J >= 0, keys[np.maximum(J, 0)], _NO_KEY)
    order = np.lexsort((K, -S, R))               # by row, then similarity desc, then key asc
    R, S, J = R[order], S[order], J[order]
    starts = np.flatnonzero(np.r_[True, R[1:] != R[:-1]])
    rank = np.arange(R.size) - np.repeat(starts, np.diff(np.r_[starts, R.size]))
    keep = rank < kk
    dest = rows[R[keep]]
    best_s[dest, rank[keep]] = S[keep]
    best_j[dest, rank[keep]] = J[keep]


class KnnBuckets:
    """Every active row's top-`width` neighbours, kept from one consolidation to the next.

    A full `topk_symmetric` at every consolidation recomputes all n(n-1)/2 products although only
    the rows admitted since the last one are new, and a genesis replay consolidates once per week
    of event time. These buckets make a refresh cost O(delta * n * d) for delta new rows: the new
    rows against the old (merged into both sides), the new rows among themselves (symmetric
    tiles), and nothing else.

    EXACT DEPTH. `depth[i]` counts the leading entries of row i's bucket that are guaranteed to be
    the best of the CURRENT active set. After a full computation it is min(width, n - 1).
      * Merging every new row's candidates keeps it: the top-d of (an exact top-d, plus all the
        new rows) is the top-d of the enlarged set.
      * Removing a node that sits inside that prefix (forgetting detaches it) lowers it by one:
        the survivors are still the best of the smaller set, but the vacated slot could belong to
        a node the bucket never kept. An entry removed from beyond the prefix costs nothing.
    A row whose depth falls below the k the graph needs is recomputed against every row, from an
    empty bucket. The slack in `width = k + slack` is what lets a row absorb a few removals first.

    Rows are positions in the caller's active matrix: `append` adds rows at the end (O(1); they
    are materialized at the next refresh), `compact` drops rows and renumbers every reference.
    Ties are broken by position, which compaction and appends both preserve for surviving rows.
    """

    def __init__(self, width: int):
        if width < 1:
            raise ValueError("bucket width must be >= 1")
        self.width = int(width)
        self.idx = np.full((0, self.width), -1, dtype=np.int64)
        self.sim = np.full((0, self.width), -np.inf, dtype=np.float32)
        self.depth = np.zeros(0, dtype=np.int64)
        self._pending = 0
        # Staged arrival products are invisible to peek() until consolidation.
        self._staged: Optional[KnnBuckets] = None
        self._covered: Optional[np.ndarray] = None

    @property
    def n(self) -> int:
        return self.depth.size + self._pending

    def append(self, count: int = 1) -> None:
        """New rows at the end, with no bucket yet."""
        self._pending += int(count)
        if self._staged is not None:
            self._staged.append(count)

    def _materialize(self) -> None:
        if self._pending:
            p = self._pending
            self.idx = np.vstack([self.idx, np.full((p, self.width), -1, dtype=np.int64)])
            self.sim = np.vstack([self.sim, np.full((p, self.width), -np.inf, dtype=np.float32)])
            self.depth = np.concatenate([self.depth, np.zeros(p, dtype=np.int64)])
            if self._covered is not None:
                self._covered = np.concatenate([self._covered, np.zeros(p, dtype=bool)])
            self._pending = 0

    def _reset(self, n: int) -> None:
        self.idx = np.full((n, self.width), -1, dtype=np.int64)
        self.sim = np.full((n, self.width), -np.inf, dtype=np.float32)
        self.depth = np.zeros(n, dtype=np.int64)
        self._pending = 0
        self._staged = None
        self._covered = None

    def stage_batch(self, n0: int, admitted: np.ndarray, base: Optional[np.ndarray],
                    within: np.ndarray) -> None:
        """Merge accepted batch products into a bounded shadow, never the live peek view.

        The new rows are exactly n0..n-1, in admission order. `base` is new x
        all rows at batch start; `within` is new x new. Only the upper triangle
        of the latter is used, so both endpoints receive one source per pair.
        Droplets have already been removed by the caller. Cross-batch pairs are
        in the next batch's base product; unbatched admissions remain uncovered.
        Storage stays O(n * width); batch matrices are consumed, never retained.
        """
        admitted = np.asarray(admitted, dtype=np.int64)
        count = admitted.size
        if not count:
            return
        if n0 + count != self.n or not np.array_equal(admitted, np.arange(n0, self.n)):
            raise ValueError("batch admission rows must be the active suffix")
        if within.shape != (count, count) or (n0 and (base is None or base.shape != (count, n0))):
            raise ValueError("batch similarities are not aligned with admitted rows")
        if self._staged is None:
            # Materialized rows were covered at the previous consolidation,
            # even if forgetting has emptied their exact prefix. They need
            # repair, not another merge into their surviving slack candidates.
            covered = np.arange(self.n) < self.depth.size
            self._materialize()
            staged = KnnBuckets(self.width)
            staged.idx, staged.sim, staged.depth = self.idx.copy(), self.sim.copy(), self.depth.copy()
            staged._covered = covered
            self._staged = staged
        staged = self._staged
        staged._materialize()
        complete_old = staged._covered[:n0] & (staged.depth[:n0] >= max(n0 - 1, 0))
        keys = np.arange(staged.n, dtype=np.int64)
        old = keys[:n0]
        if n0:
            _merge(staged.sim, staged.idx, admitted, base, old, keys, self.width, False)
            # An old row's bucket changes only if some arrival reaches its root (`_merge`'s >=):
            # one contiguous reduction finds those rows, typically ~width per arrival, and only
            # they are merged. Every other row would come out of the full merge untouched.
            reach = np.flatnonzero(base.max(axis=0) >= staged.sim[:n0, self.width - 1])
            if reach.size:
                _merge(staged.sim, staged.idx, old[reach], base[:, reach].T, admitted, keys,
                       self.width, False)
        triangle = np.asarray(within, dtype=staged.sim.dtype).copy()
        triangle[np.tril_indices(count)] = -np.inf
        _merge(staged.sim, staged.idx, admitted, triangle, admitted, keys, self.width, True)
        _merge(staged.sim, staged.idx, admitted, triangle.T, admitted, keys, self.width, True)
        staged._covered[admitted] = True
        staged.depth[admitted] = min(self.width, staged.n - 1)
        staged.depth[np.flatnonzero(complete_old)] = min(self.width, staged.n - 1)

    def compact(self, keep) -> None:
        """Keep only rows `keep` (ascending positions), renumbered 0..; drop references to the rest."""
        self._materialize()
        keep = np.asarray(keep, dtype=np.int64)
        if self._staged is not None:
            self._staged.compact(keep)
        if self._covered is not None:
            self._covered = self._covered[keep]
        new_pos = np.full(self.depth.size, -1, dtype=np.int64)
        new_pos[keep] = np.arange(keep.size)
        idx, sim, depth = self.idx[keep], self.sim[keep], self.depth[keep]
        mapped = np.where(idx >= 0, new_pos[np.maximum(idx, 0)], -1)
        removed = (idx >= 0) & (mapped < 0)
        in_prefix = np.arange(self.width)[None, :] < depth[:, None]
        depth = depth - (removed & in_prefix).sum(axis=1)
        valid = mapped >= 0
        order = np.argsort(~valid, axis=1, kind="stable")       # survivors shift left, in order
        mapped = np.take_along_axis(mapped, order, axis=1)
        sim = np.take_along_axis(sim, order, axis=1)
        valid = np.take_along_axis(valid, order, axis=1)
        mapped[~valid] = -1
        sim[~valid] = -np.inf
        self.idx, self.sim, self.depth = mapped, sim, depth

    def refresh(self, x: np.ndarray, k: int, *, incremental: bool = True,
                block: int = 1024, preserve_sources: bool = False) -> dict:
        """Bring every bucket up to date for the rows of `x`; returns what was computed.

        Falls back to a full `topk_symmetric` on the first refresh, for graphs no larger than a
        bucket, when rows needing work are at least half the graph (a full symmetric build is
        then no dearer), when `incremental` is off, or when `x` does not have one row per bucket.
        Staged batches instead supply their own deterministic pair values; only
        uncovered rows and short exact prefixes need products. `preserve_sources`
        uses the same retained-pair repair for epochs without an arrival batch.
        A full fallback replaces all sources together. Gate and tile GEMMs can
        round differently, so near-tie rankings need not match the former path.
        """
        x = np.ascontiguousarray(x, dtype=self.sim.dtype)
        if self._staged is not None:
            staged, self._staged = self._staged, None
            if incremental:
                result = staged._refresh_staged(x, k, block=block)
                self.idx, self.sim, self.depth = staged.idx, staged.sim, staged.depth
                self._pending = 0
                return result
        self._materialize()
        n = x.shape[0]
        if self.depth.size != n:
            self._reset(n)
        kk = min(int(k), max(n - 1, 0))
        if kk > self.width:
            raise ValueError(f"k={k} exceeds the bucket width {self.width}")
        if kk == 0:
            self._reset(n)
            return {"mode": "trivial", "rows": 0}
        new = np.flatnonzero(self.depth == 0)
        stale = np.flatnonzero((self.depth > 0) & (self.depth < kk))
        old = np.flatnonzero(self.depth > 0)
        if (not incremental or old.size == 0 or n <= self.width + 1
                or 2 * (new.size + stale.size) >= n):
            width = min(self.width, n - 1)
            idx, sim = topk_symmetric(x, width, block=block)
            self._reset(n)
            self.idx[:, :width] = idx
            self.sim[:, :width] = sim
            self.depth[:] = width
            return {"mode": "full", "rows": n}

        if preserve_sources:
            # Activation-only epochs can need repair without a new gate batch.
            # Rebuild all short rows and feed new candidates into both endpoints,
            # retaining one source for already-known pairs. No transient cache
            # flag needs to cross a checkpoint.
            self._covered = np.ones(n, dtype=bool)
            return self._refresh_staged(x, k, block=block)

        keys = np.arange(n, dtype=np.int64)
        w = self.width
        for a in range(0, new.size, block):                      # new x old: both sides
            rn = new[a:a + block]
            xn = _rows_of(x, rn)
            for b in range(0, old.size, block):
                ro = old[b:b + block]
                t = xn @ _rows_of(x, ro).T
                _merge(self.sim, self.idx, rn, t, ro, keys, w, False)
                _merge(self.sim, self.idx, ro, t.T, rn, keys, w, False)
        _symmetric_tiles(x, new, self.sim, self.idx, keys, w, block)     # new x new
        if stale.size:                                            # lost their exact k: redo
            self.idx[stale] = -1
            self.sim[stale] = -np.inf
            for a in range(0, stale.size, block):
                rs = stale[a:a + block]
                xs = _rows_of(x, rs)
                for b in range(0, n, block):
                    rc = np.arange(b, min(b + block, n))
                    t = xs @ x[b:b + block].T
                    self_pair = rs[:, None] == rc[None, :]
                    masked = bool(self_pair.any())
                    if masked:
                        t[self_pair] = -np.inf
                    _merge(self.sim, self.idx, rs, t, rc, keys, w, masked)
        self.depth[new] = w
        self.depth[stale] = w
        return {"mode": "incremental", "rows": int(new.size + stale.size)}

    def _refresh_staged(self, x: np.ndarray, k: int, *, block: int) -> dict:
        self._materialize()
        n = x.shape[0]
        if self.n != n:
            return self.refresh(x, k, incremental=False, block=block)
        kk = min(int(k), max(n - 1, 0))
        if k > self.width:
            raise ValueError(f"k={k} exceeds the bucket width {self.width}")
        if kk == 0:
            self._reset(n)
            return {"mode": "trivial", "rows": 0}
        missing = np.flatnonzero(~self._covered)
        keys = np.arange(n, dtype=np.int64)
        for a in range(0, missing.size, block):
            rows = missing[a:a + block]
            for b in range(0, n, block):
                cols = keys[b:b + block]
                tile = _rows_of(x, rows) @ _rows_of(x, cols).T
                # A later covered row already supplied this pair. Every missing
                # pair is owned by its later (uncovered) endpoint, exactly once.
                tile[cols[None, :] >= rows[:, None]] = -np.inf
                _merge(self.sim, self.idx, rows, tile, cols, keys, self.width, True)
                _merge(self.sim, self.idx, cols, tile.T, rows, keys, self.width, True)
        self.depth[missing] = min(self.width, n - 1)
        stale = np.flatnonzero(self.depth < kk)
        if stale.size:
            # A short prefix may still hold cached candidates beyond its exact
            # depth. Reset repair rows, rather than treating them as empty new
            # admissions and duplicating those candidates into both endpoints.
            if 2 * stale.size >= n:
                return self.refresh(x, k, incremental=False, block=block)
            sources = _pair_sources(self.idx, self.sim)
            if sources[3]:
                # Legacy incremental repair could retain two last-bit variants.
                # A whole symmetric refresh gives every pair one source again.
                return self.refresh(x, k, incremental=False, block=block)
            self.idx[stale] = -1
            self.sim[stale] = -np.inf
            good = np.flatnonzero(self.depth >= kk)
            for a in range(0, stale.size, block):
                rows = stale[a:a + block]
                for b in range(0, good.size, block):
                    cols = good[b:b + block]
                    tile = _rows_of(x, rows) @ _rows_of(x, cols).T
                    _apply_pair_sources(tile, rows, cols, sources)
                    _merge(self.sim, self.idx, rows, tile, cols, keys, self.width, False)
                    # Repair may discover a new neighbour for the other endpoint.
                    # Ignore identities it already holds rather than duplicating them.
                    reverse = tile.T.copy()
                    for slot in range(self.width):
                        reverse[self.idx[cols, slot][:, None] == rows[None, :]] = -np.inf
                    _merge(self.sim, self.idx, cols, reverse, rows, keys, self.width, True)
                for b in range(a, stale.size, block):
                    cols = stale[b:b + block]
                    tile = _rows_of(x, rows) @ _rows_of(x, cols).T
                    _apply_pair_sources(tile, rows, cols, sources)
                    diagonal = b == a
                    if diagonal:
                        tile[np.tril_indices(len(rows), m=len(cols))] = -np.inf
                    _merge(self.sim, self.idx, rows, tile, cols, keys, self.width, diagonal)
                    _merge(self.sim, self.idx, cols, tile.T, rows, keys, self.width, diagonal)
            self.depth[stale] = min(self.width, n - 1)
        self._covered = None
        return {"mode": "incremental" if stale.size else "reused",
                "rows": int(missing.size + stale.size)}

    def peek(self, row: int, k: int) -> np.ndarray:
        """Up to the first `k` neighbours of `row` AS CURRENTLY HELD, without refreshing: cut at the
        row's exact depth (so fewer than `k` when forgetting left it short), and empty for a row
        admitted since the last refresh. Rows admitted since then are not among them. For a caller that
        needs the best available answer between consolidations (spark-time shared-neighbour
        reweighting); everything else should `refresh` and read `neighbours`."""
        if row >= self.depth.size or self.depth[row] == 0:
            return np.zeros(0, dtype=np.int64)
        r = self.idx[row, :min(int(k), int(self.depth[row]))]
        return r[r >= 0]

    def neighbours(self, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """(idx, sim) of every row's k best, best first -- exact after `refresh`."""
        self._materialize()
        kk = min(int(k), max(self.depth.size - 1, 0))
        if kk and np.any(self.depth < kk):
            raise RuntimeError("buckets are not exact to depth k; call refresh() first")
        return self.idx[:, :kk], self.sim[:, :kk]

    def to_dict(self) -> dict:
        """JSON-safe and lossless: float32 similarities are exact as JSON floats."""
        self._materialize()
        counts = (self.idx >= 0).sum(axis=1)
        return {"width": self.width,
                "depth": [int(v) for v in self.depth],
                "rows": [[int(j) for j in self.idx[i, :c]] for i, c in enumerate(counts)],
                "sims": [[float(s) for s in self.sim[i, :c]] for i, c in enumerate(counts)]}

    @classmethod
    def from_dict(cls, d: dict, n: int) -> "KnnBuckets":
        b = cls(int(d["width"]))
        if not (len(d["depth"]) == len(d["rows"]) == len(d["sims"]) == n):
            raise ValueError(f"kNN buckets ({len(d['depth'])} rows) misaligned with {n} active ids")
        b._reset(n)
        for i, (row, sims) in enumerate(zip(d["rows"], d["sims"])):
            if len(row) != len(sims) or len(row) > b.width:
                raise ValueError(f"kNN bucket {i} is malformed")
            b.idx[i, :len(row)] = row
            b.sim[i, :len(row)] = sims
        b.depth[:] = np.asarray(d["depth"], dtype=np.int64)
        return b


def _pair_sources(idx: np.ndarray, sim: np.ndarray):
    """Bounded symmetric CSR of retained pair values, lowest endpoint wins.

    A depth repair must not give a retained arrival pair a second BLAS value.
    Only O(n*width) retained entries are stored, never an n*n similarity slab.
    """
    n = len(idx)
    valid = idx >= 0
    row = np.broadcast_to(np.arange(n)[:, None], idx.shape)[valid]
    col, values = idx[valid], sim[valid]
    lower, upper = np.minimum(row, col), np.maximum(row, col)
    order = np.lexsort((row, upper, lower))
    lower, upper, values = lower[order], upper[order], values[order]
    unique = np.r_[True, (lower[1:] != lower[:-1]) | (upper[1:] != upper[:-1])]
    if not len(values):
        return np.zeros(n + 1, dtype=np.int64), col, values, False
    first = np.flatnonzero(unique)
    owner = np.repeat(first, np.diff(np.r_[first, len(values)]))
    asymmetric = bool(np.any(values.view(np.uint32) != values[owner].view(np.uint32)))
    lower, upper, values = lower[unique], upper[unique], values[unique]
    rows, cols, values = np.r_[lower, upper], np.r_[upper, lower], np.r_[values, values]
    order = np.lexsort((cols, rows))
    rows, cols, values = rows[order], cols[order], values[order]
    starts = np.r_[0, np.cumsum(np.bincount(rows, minlength=n))]
    return starts, cols, values, asymmetric


def _apply_pair_sources(tile, rows, cols, sources):
    starts, known_cols, values, _ = sources
    positions = np.full(len(starts) - 1, -1, dtype=np.int64)
    positions[cols] = np.arange(len(cols))
    for local, row in enumerate(rows):
        a, b = starts[row:row + 2]
        target = positions[known_cols[a:b]]
        keep = target >= 0
        tile[local, target[keep]] = values[a:b][keep]
