"""Capsplit: one membrane split into parts under a token cap, cutting little."""
import json
import math
import os
import platform
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp

from cognition.ng_engine._kernel import capsplit
from cognition.ng_engine._kernel.capsplit import (CapSplit, bonded, cosession_bonds, cosession_key,
                                                  cut_weight, split_membrane)


def _chain(n, seed=0, reach=8):
    """A 1-D continuum: n points on a line, each bonded to its next `reach` neighbours with a
    Gaussian of their distance. No eigengap anywhere -- the shape the former cannot split."""
    rng = np.random.default_rng(seed)
    x = np.sort(rng.random(n))
    rows, cols, vals = [], [], []
    for i in range(n):
        for j in range(i + 1, min(n, i + reach + 1)):
            w = float(np.exp(-((x[i] - x[j]) * n / 4) ** 2)) + 1e-3
            rows += [i, j]
            cols += [j, i]
            vals += [w, w]
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n)), rng.integers(35, 55, n)


def _tokens(cost, part):
    return int(np.asarray(cost)[list(part)].sum())


# ---------------------------------------------------------------- ids

@pytest.mark.parametrize("node_id,expected", [
    ("example-client:sess-1:12-15#0", ("example-client:sess-1", 0.0, 13.5, 24.0, 24.0)),
    ("example-client:sess-1:7-7#3", ("example-client:sess-1", 0.0, 7.0, 24.0, 24.0)),
    ("example-client:sess-1/agent-a1b2:3-5#2", ("example-client:sess-1/agent-a1b2", 0.0, 4.0, 24.0, 24.0)),
    ("client:5f0e-11aa:120-131#9", ("client:5f0e-11aa", 0.0, 125.5, 24.0, 24.0)),
    ("service:upload-1:doc:runbook.md-1:p0:7#2",
     ("service:upload-1:doc:runbook.md-1", 0.0, 7.0, 1.0, 1.0)),
    ("example-client:memory-ab12:doc:ab12:p3:0#1", ("example-client:memory-ab12:doc:ab12", 3.0, 0.0, 1.0, 1.0)),
    ("service:upload-1:doc:notes.md:12#0", ("service:upload-1:doc:notes.md", 0.0, 12.0, 1.0, 1.0)),
])
def test_ids_the_parser_places(node_id, expected):
    assert cosession_key(node_id) == expected


@pytest.mark.parametrize("node_id", [
    "n1",
    "example-client:sess-1:12#0",                  # a single event without a range
    "example-client:sess-1:12-15",                 # no claim index
    "service:upload-1:doc:k:pX:3#0",
    "",
])
def test_ids_the_parser_leaves_alone(node_id):
    assert cosession_key(node_id) is None


# ---------------------------------------------------------------- co-session bonds

def test_a_trajectory_bonds_within_its_window_and_drops_weak_bonds():
    ids = [f"cc:s:{t}-{t}#0" for t in (0, 24, 48, 72, 96)] + ["cc:other:0-0#0", "loose"]
    c = cosession_bonds(ids).toarray()
    assert np.allclose(c, c.T) and np.all(np.diag(c) == 0)
    # 24 turns apart: e^-1; 48: e^-2; 72: e^-3 = 0.0498 < 0.05, so dropped.
    assert c[0, 1] == pytest.approx(math.exp(-1)) and c[0, 2] == pytest.approx(math.exp(-2))
    assert c[0, 3] == 0 and c[1, 4] == 0
    assert np.count_nonzero(np.triu(c)) == 4 + 3
    assert not c[5].any() and not c[6].any(), "another trajectory, or an unparsed id, bonds nothing"
    assert c[c > 0].min() >= capsplit.MIN_COSESSION


def test_a_document_bonds_along_its_chunks_within_a_part_and_across_parts_through_the_boundary():
    head = "svc:up:doc:guide.md"
    ids = ([f"{head}:p0:{k}#0" for k in range(4)] + [f"{head}:p0:0#1"]
           + [f"{head}:p1:0#0", f"{head}:p3:0#0", f"{head}:p1:1#0"])
    c = cosession_bonds(ids).toarray()
    assert c[0, 4] == 1.0                                        # one chunk: full
    assert c[0, 1] == pytest.approx(math.exp(-1)) and c[0, 2] == pytest.approx(math.exp(-2))
    assert c[0, 3] == 0                                          # three chunks apart: dropped
    assert c[3, 5] == pytest.approx(math.exp(-1))                # last chunk to the next first
    assert c[3, 7] == pytest.approx(math.exp(-2))                # ... and one chunk further in
    assert c[2, 5] == pytest.approx(math.exp(-2))                # one chunk before the boundary
    assert c[0, 5] == 0, "no closer to the next part than to its own chunk three away"
    assert c[5, 6] == 0 and c[7, 6] == pytest.approx(math.exp(-2))  # through p1's last chunk
    assert c[0, 6] == 0                                          # three parts apart: dropped


def test_a_single_part_document_is_a_window_not_a_clique():
    """Every claim of an upload carries `p0`. Its bonds grow with its length, not its
    square: three claims per chunk bond fully, and to the claims one and two chunks away."""
    chunks, per = 500, 3
    ids = [f"svc:up:doc:book.pdf:p0:{k}#{j}" for k in range(chunks) for j in range(per)]
    upper = sp.triu(cosession_bonds(ids), k=1)
    assert upper.nnz == chunks * 3 + (chunks - 1) * per * per + (chunks - 2) * per * per
    assert upper.data.max() == 1.0 and upper.data.min() == pytest.approx(math.exp(-2))


def test_a_many_part_document_is_a_window_not_a_clique_between_parts():
    """Parts of many chunks bond across a boundary only near
    it, so the bonds still grow with the document's length, not with a part's square."""
    parts, chunks, per = 20, 40, 3
    ids = [f"svc:up:doc:big.md:p{p}:{k}#{j}"
           for p in range(parts) for k in range(chunks) for j in range(per)]
    upper = sp.triu(cosession_bonds(ids), k=1)
    within = parts * (chunks * 3 + (chunks - 1) * per * per + (chunks - 2) * per * per)
    # Across each boundary: end-to-start chunk distances 1 and 2 (3 is under the floor):
    # (last, first), then (last, second) and (second-last, first); and from a part's last chunk
    # to the first chunk two parts on, distance 2.
    across = (parts - 1) * 3 * per * per + (parts - 2) * per * per
    assert upper.nnz == within + across
    assert upper.data.min() == pytest.approx(math.exp(-2))


def test_beta_zero_is_the_semantic_graph_alone():
    w, _ = _chain(40)
    ids = [f"cc:s:{i}-{i}#0" for i in range(40)]
    assert (bonded(w, ids, 0.0) != capsplit._clean(w)).nnz == 0
    lifted = bonded(w, ids, 1.0)
    mean = float(capsplit._clean(w).data.mean())
    assert lifted[0, 1] == pytest.approx(w[0, 1] + mean * math.exp(-1 / 24))


# ---------------------------------------------------------------- the split

@pytest.mark.parametrize("seed", range(5))
def test_every_part_fits_the_cap(seed):
    w, cost = _chain(400, seed=seed)
    result = split_membrane(w, [f"n{i}" for i in range(400)], cost, 1000)
    assert sorted(v for p in result.parts for v in p) == list(range(400))
    assert all(_tokens(cost, p) <= 1000 for p in result.parts)
    assert len(result.parts) >= math.ceil(cost.sum() / 1000)
    assert all(len(p) >= 2 for p in result.parts)
    assert [p[0] for p in result.parts] == sorted(p[0] for p in result.parts)
    assert all(list(p) == sorted(p) for p in result.parts)


def test_a_claim_over_the_cap_is_kept_alone_and_flagged():
    w, cost = _chain(120)
    cost = cost.copy()
    cost[37] = 1500
    result = split_membrane(w, [f"n{i}" for i in range(120)], cost, 1000)
    assert result.oversized == (37,)
    assert (37,) in result.parts
    assert all(_tokens(cost, p) <= 1000 for p in result.parts if p != (37,))


def test_a_membrane_under_the_cap_is_one_part():
    w, cost = _chain(10)
    assert split_membrane(w, [f"n{i}" for i in range(10)], cost, 10_000) == \
        CapSplit((tuple(range(10)),))


def test_no_bonds_packs_in_order():
    n = 30
    result = split_membrane(sp.csr_matrix((n, n)), [f"n{i}" for i in range(n)], [100] * n, 1000)
    assert result.parts == tuple(tuple(range(i, i + 10)) for i in range(0, n, 10))


@pytest.mark.parametrize("bad", [0, -1, True, 2.5])
def test_the_cap_must_be_a_positive_int(bad):
    w, cost = _chain(10)
    with pytest.raises(ValueError):
        split_membrane(w, [f"n{i}" for i in range(10)], cost, bad)


def test_refinement_never_raises_the_cut_weight():
    w, cost = _chain(300, seed=3)
    wp = capsplit._clean(w)
    rng = np.random.default_rng(1)
    for trial in range(5):
        lab = capsplit._pack(cost[rng.permutation(300)], 1000)       # a feasible, careless start
        lab = lab[np.argsort(rng.permutation(300))]
        state = capsplit._Parts(capsplit._compact(lab.copy()), cost, 1000, capsplit._neighbours(wp))
        before = cut_weight(wp, state.parts())
        state.refine(capsplit.MAX_REFINE_PASSES)
        after = cut_weight(wp, state.parts())
        assert after <= before + 1e-9
        assert all(t <= 1000 for t in state.tok)
        assert after < before, "a careless start always has a move worth making"


# ---------------------------------------------------------------- warm start

def _labels(parts, n):
    lab = np.full(n, -1, dtype=np.int64)
    for q, part in enumerate(parts):
        lab[list(part)] = 100 + 7 * q                   # any integer labels, not 0..m-1
    return lab


def test_a_split_seeded_with_itself_comes_back_unchanged():
    w, cost = _chain(400, seed=2)
    ids = [f"n{i}" for i in range(400)]
    first = split_membrane(w, ids, cost, 1000)
    again = split_membrane(w, ids, cost, 1000, prev=_labels(first.parts, 400))
    assert again == first


def test_new_claims_re_split_only_their_region():
    """400 claims split once; 20 more join at one end of the continuum. Seeded, the parts far
    from them are kept as they were; METIS from scratch moves far more of them."""
    w, cost = _chain(420, seed=4)
    ids = [f"n{i}" for i in range(420)]
    old = list(range(20, 420))                           # the first fold saw these
    w_old = w[old][:, old]
    first = split_membrane(w_old, [ids[i] for i in old], cost[old], 1000)
    prev = np.full(420, -1, dtype=np.int64)
    for q, part in enumerate(first.parts):
        prev[[old[i] for i in part]] = q
    seeded = split_membrane(w, ids, cost, 1000, prev=prev)
    scratch = split_membrane(w, ids, cost, 1000)
    before = {tuple(old[i] for i in p) for p in first.parts}
    kept = lambda r: sum(1 for p in r.parts if tuple(p) in before)
    assert all(_tokens(cost, p) <= 1000 for p in seeded.parts)
    assert sorted(v for p in seeded.parts for v in p) == list(range(420))
    assert kept(seeded) >= 0.6 * len(first.parts)
    assert kept(seeded) > kept(scratch)


def test_a_previous_part_now_over_the_cap_is_re_split():
    w, cost = _chain(200, seed=5)
    ids = [f"n{i}" for i in range(200)]
    prev = np.zeros(200, dtype=np.int64)                 # one previous group: the whole membrane
    result = split_membrane(w, ids, cost, 1000, prev=prev)
    assert all(_tokens(cost, p) <= 1000 for p in result.parts)
    assert result == split_membrane(w, ids, cost, 1000)  # all of it dirty: METIS as from scratch


def test_equal_bonds_dirty_the_lower_previous_label_not_the_first_member():
    # First-member order is the reverse of previous-label order. The new claim bonds equally
    # to both parts; remapping labels for the splitter must not reverse the documented tie-break.
    w = sp.csr_matrix([[0, 10, 0, 0, 0], [10, 0, 0, 0, 1],
                       [0, 0, 0, 10, 0], [0, 0, 10, 0, 1], [0, 1, 0, 1, 0]])
    result = split_membrane(w, [f"n{i}" for i in range(5)], [1] * 5, 3,
                            prev=[100, 100, 7, 7, -1], max_passes=0)
    assert result.parts == ((0, 1), (2, 3, 4))


def test_too_few_seeds_split_from_scratch(monkeypatch):
    w, cost = _chain(300, seed=6)
    ids = [f"n{i}" for i in range(300)]
    scratch = split_membrane(w, ids, cost, 1000)
    prev = np.full(300, -1, dtype=np.int64)
    prev[:100] = 3                                       # a third of the members: under WARM_MIN
    assert split_membrane(w, ids, cost, 1000, prev=prev) == scratch
    monkeypatch.setattr(capsplit, "WARM_START", False)
    assert split_membrane(w, ids, cost, 1000, prev=_labels(scratch.parts, 300)) == scratch
    with pytest.raises(ValueError):
        split_membrane(w, ids, cost, 1000, prev=[0] * 299)


def test_cosession_bonds_hold_a_trajectory_together():
    """Two sessions whose claims are semantically interleaved at random: once co-session bonds
    outweigh the semantic ones (beta = 4 here), the parts follow the sessions."""
    rng = np.random.default_rng(0)
    n = 80
    w = sp.random(n, n, density=0.15, random_state=1, format="csr")
    w = w + w.T
    ids = [f"cc:s{i % 2}:{i // 2}-{i // 2}#0" for i in range(n)]
    cost = rng.integers(40, 50, n)
    result = split_membrane(w, ids, cost, 1000, beta=4.0)
    mixed = sum(len({i % 2 for i in p}) > 1 for p in result.parts)
    assert mixed <= 1


# ---------------------------------------------------------------- determinism

def _golden_case():
    """A fixed graph built from integers only, so the input is the same on every platform and
    only the partitioner can make the output differ."""
    n = 90
    rows, cols, vals = [], [], []
    for i in range(n):
        for d in range(1, 7):
            j = i + d
            if j < n:
                w = ((i * 7 + j * 13) % 17 + 1) / 17.0 / d
                rows += [i, j]
                cols += [j, i]
                vals += [w, w]
    w = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    ids = [f"cc:s{i // 30}:{i % 30}-{i % 30}#0" for i in range(n)]
    cost = [30 + (i * 11) % 25 for i in range(n)]
    return [list(p) for p in split_membrane(w, ids, cost, 600).parts]


#: The golden partition depends on the platform build of pymetis 2025.2.2.
#: The same seed can yield different boundaries across platforms.
_GOLDEN = {
    ("Linux", "x86_64"): [
        list(range(0, 12)), list(range(12, 26)), list(range(26, 37)), list(range(37, 51)),
        [51, 52, 53, 54, 55, 56, 57, 58, 59, 61, 62], [60] + list(range(63, 76)),
        list(range(76, 90))],
    ("Darwin", "arm64"): [
        list(range(0, 11)), list(range(11, 25)), [25, 26, 27, 28, 29, 30, 31, 33, 34],
        [32] + list(range(35, 48)), [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 61, 62],
        [60] + list(range(63, 76)), list(range(76, 90))],
}


def test_the_partition_is_pinned_per_platform_build():
    """A pymetis or METIS change that moves the partition must be a deliberate, visible change:
    it re-partitions every capped membrane on the next fold."""
    golden = _GOLDEN.get((platform.system(), platform.machine()))
    if golden is None:
        pytest.skip(f"no golden partition for {platform.system()} {platform.machine()}")
    assert _golden_case() == golden


_RUN = """
import json, sys
sys.path[:0] = {paths!r}
from tests_capsplit_case import case
print(json.dumps(case()))
"""


def test_two_processes_split_identically(tmp_path):
    (tmp_path / "tests_capsplit_case.py").write_text(
        "import numpy as np\n"
        "from cognition.ng_engine._kernel.capsplit import split_membrane\n"
        "from test_capsplit import _chain\n"
        "def case():\n"
        "    w, cost = _chain(500, seed=7)\n"
        "    ids = [f'cc:s{i % 3}:{i}-{i + 1}#0' for i in range(500)]\n"
        "    return [list(p) for p in split_membrane(w, ids, cost, 1000).parts]\n")
    code = _RUN.format(paths=[str(tmp_path), os.path.dirname(__file__)])
    outs = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": seed}).stdout
            for seed in ("1", "2")]
    assert outs[0] == outs[1] and json.loads(outs[0])
