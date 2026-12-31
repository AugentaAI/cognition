"""Arrival GEMMs feed bounded kNN buckets without changing spark-time peeks."""
import numpy as np
import pytest

from cognition.ng_engine._kernel.knn import KnnBuckets


def vectors(n=160, dim=32, seed=52):
    x = np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x


def source_graph(x, width, blocks, base_size):
    """Independent dense oracle using each supplied batch's one pair source."""
    n = len(x)
    gram = np.full((n, n), np.nan, dtype=np.float32)
    gram[:base_size, :base_size] = x[:base_size] @ x[:base_size].T
    for start, stop, base, within in blocks:
        gram[start:stop, :start] = base
        gram[:start, start:stop] = base.T
        upper = np.triu(within, 1)
        gram[start:stop, start:stop] = upper + upper.T
    np.fill_diagonal(gram, -np.inf)
    assert not np.isnan(gram).any(), "oracle missed a pair"
    idx = np.argsort(-gram, axis=1, kind="stable")[:, :min(width, n - 1)]
    return idx, np.take_along_axis(gram, idx, axis=1)


def test_multiple_batches_equal_their_single_source_graph_and_leave_peeks_unchanged():
    x = vectors(); width = 12; base_size = 80
    buckets = KnnBuckets(width)
    buckets.append(base_size)
    buckets.refresh(x[:base_size], 4)
    peeks = [buckets.peek(i, 4).copy() for i in range(base_size)]
    blocks = []
    for start, stop in [(80, 104), (104, 137), (137, 160)]:
        base = x[start:stop] @ x[:start].T
        within = x[start:stop] @ x[start:stop].T
        blocks.append((start, stop, base, within))
        buckets.append(stop - start)
        buckets.stage_batch(start, np.arange(start, stop), base, within)
        assert all(np.array_equal(buckets.peek(i, 4), peeks[i]) for i in range(base_size))
        assert all(buckets.peek(i, 4).size == 0 for i in range(base_size, stop))
    result = buckets.refresh(x, 4)
    assert result == {"mode": "reused", "rows": 0}
    idx, sim = source_graph(x, width, blocks, base_size)
    assert np.array_equal(buckets.idx, idx)
    assert np.array_equal(buckets.sim, sim)


def test_genesis_batches_use_all_pairs_once_without_a_second_product():
    x = vectors(96); buckets = KnnBuckets(10); blocks = []
    for start, stop in [(0, 24), (24, 48), (48, 96)]:
        base = x[start:stop] @ x[:start].T
        within = x[start:stop] @ x[start:stop].T
        blocks.append((start, stop, base, within))
        buckets.append(stop - start)
        buckets.stage_batch(start, np.arange(start, stop), base, within)
    assert buckets.refresh(x, 4) == {"mode": "reused", "rows": 0}
    idx, sim = source_graph(x, 10, blocks, 0)
    assert np.array_equal(buckets.idx, idx)
    assert np.array_equal(buckets.sim, sim)


def test_unbatched_rebirth_computes_only_its_missing_earlier_pairs():
    x = vectors(100); buckets = KnnBuckets(12)
    buckets.append(80); buckets.refresh(x[:80], 4)
    buckets.append(8)
    first_base, first_within = x[80:88] @ x[:80].T, x[80:88] @ x[80:88].T
    buckets.stage_batch(80, np.arange(80, 88), first_base, first_within)
    buckets.append()                 # rebirth/activation, outside a novelty batch
    buckets.append(11)
    second_base, second_within = x[89:] @ x[:89].T, x[89:] @ x[89:].T
    buckets.stage_batch(89, np.arange(89, 100), second_base, second_within)
    assert buckets.refresh(x, 4) == {"mode": "reused", "rows": 1}
    # The unbatched row owns only its earlier pairs; the next batch owns later ones.
    missing = x[88:89] @ x.T
    blocks = [(80, 88, first_base, first_within),
              (88, 89, missing[:, :88], np.ones((1, 1), dtype=np.float32)),
              (89, 100, second_base, second_within)]
    idx, sim = source_graph(x, 12, blocks, 80)
    assert np.array_equal(buckets.idx, idx)
    assert np.array_equal(buckets.sim, sim)


def test_compaction_preserves_staged_prefixes_and_snapshot_roundtrip():
    x = vectors(120); buckets = KnnBuckets(12)
    buckets.append(80); buckets.refresh(x[:80], 4)
    buckets.append(40)
    buckets.stage_batch(80, np.arange(80, 120), x[80:] @ x[:80].T, x[80:] @ x[80:].T)
    keep = np.array([i for i in range(120) if i not in (3, 14, 65, 102)])
    buckets.compact(keep)
    buckets.refresh(x[keep], 4)
    idx, sim = buckets.neighbours(4)
    assert all(len(set(row)) == 4 for row in idx), "duplicate neighbour after compaction"
    restored = KnnBuckets.from_dict(buckets.to_dict(), len(keep))
    assert np.array_equal(restored.idx, buckets.idx)
    assert np.array_equal(restored.sim, buckets.sim)
    assert np.array_equal(restored.depth, buckets.depth)
    # Ordinary full refresh remains the comparison arm, with GEMM rounding allowed.
    reference = KnnBuckets(12); reference.append(len(keep)); reference.refresh(x[keep], 4)
    ridx, rsim = reference.neighbours(4)
    assert np.array_equal(idx, ridx)
    np.testing.assert_allclose(sim, rsim, atol=1e-6, rtol=0)


def test_forgetting_after_a_small_base_and_rebirth_repairs_without_duplicate_neighbours():
    x = vectors(60, seed=10); buckets = KnnBuckets(8)
    buckets.append(4); buckets.refresh(x[:4], 4)
    buckets.append()                 # rebirth whose earlier products are still missing
    buckets.append(55)
    buckets.stage_batch(5, np.arange(5, 60), x[5:] @ x[:5].T, x[5:] @ x[5:].T)
    # Delete a row's guaranteed prefix, keeping later candidates beyond that prefix.
    staged = buckets._staged
    removed = set(staged.idx[0, :staged.depth[0]])
    keep = np.array([i for i in range(60) if i not in removed])
    buckets.compact(keep)
    buckets.refresh(x[keep], 4)
    idx, sim = buckets.neighbours(4)
    assert all(len(set(row)) == 4 for row in idx), "repair duplicated an existing candidate"
    for row, neighbours in enumerate(buckets.idx):
        for slot, neighbour in enumerate(neighbours):
            if neighbour < 0:
                continue
            reverse = np.flatnonzero(buckets.idx[neighbour] == row)
            if reverse.size:
                assert buckets.sim[row, slot] == buckets.sim[neighbour, reverse[0]], \
                    "repair gave a retained pair two different float32 sources"
    reference = KnnBuckets(8); reference.append(len(keep)); reference.refresh(x[keep], 4)
    ridx, rsim = reference.neighbours(4)
    assert np.array_equal(idx, ridx)
    np.testing.assert_allclose(sim, rsim, atol=1e-6, rtol=0)


def assert_pair_sources(buckets):
    for row, neighbours in enumerate(buckets.idx):
        for slot, neighbour in enumerate(neighbours):
            if neighbour < 0:
                continue
            reverse = np.flatnonzero(buckets.idx[neighbour] == row)
            if reverse.size:
                assert buckets.sim[row, slot].view(np.uint32) == \
                    buckets.sim[neighbour, reverse[0]].view(np.uint32)


def test_zero_depth_after_two_forgetting_cycles_is_repaired_as_an_existing_row():
    x = vectors(112, seed=522); buckets = KnnBuckets(12)
    buckets.append(80); buckets.refresh(x[:80], 4)
    ids = np.arange(80)
    for stop, remove_count in [(96, 8), (112, 4)]:
        row = int(np.flatnonzero(ids == 50)[0])
        removed = set(buckets.idx[row, :remove_count])
        keep = np.array([i for i in range(len(ids)) if i not in removed])
        buckets.compact(keep); ids = ids[keep]
        row = int(np.flatnonzero(ids == 50)[0])
        if stop == 112:
            assert buckets.depth[row] == 0
            assert np.any(buckets.idx[row] >= 0), "the row must retain slack candidates"
        start = len(ids)
        ids = np.r_[ids, np.arange(stop - 16, stop)]
        active = x[ids]
        buckets.append(16)
        buckets.stage_batch(start, np.arange(start, len(ids)),
                            active[start:] @ active[:start].T,
                            active[start:] @ active[start:].T)
        buckets.refresh(active, 4)
        idx, sim = buckets.neighbours(4)
        assert all(len(set(neighbours)) == 4 for neighbours in idx)
        assert_pair_sources(buckets)
        reference = KnnBuckets(12); reference.append(len(ids)); reference.refresh(active, 4)
        ridx, rsim = reference.neighbours(4)
        assert np.array_equal(idx, ridx)
        np.testing.assert_allclose(sim, rsim, atol=1e-6, rtol=0)


def test_activation_only_epoch_preserves_retained_sources_during_repair():
    x = vectors(88); buckets = KnnBuckets(12)
    buckets.append(80); buckets.refresh(x[:80], 4)
    buckets.append(8)
    buckets.stage_batch(80, np.arange(80, 88), x[80:] @ x[:80].T, x[80:] @ x[80:].T)
    buckets.refresh(x, 4)
    removed = set(buckets.idx[0, :9])
    keep = np.array([i for i in range(88) if i not in removed])
    buckets.compact(keep)
    assert buckets.depth[0] < 4
    buckets.refresh(x[keep], 4, preserve_sources=True)
    assert_pair_sources(buckets)
    reference = KnnBuckets(12); reference.append(len(keep)); reference.refresh(x[keep], 4)
    idx, sim = buckets.neighbours(4); ridx, rsim = reference.neighbours(4)
    assert np.array_equal(idx, ridx)
    np.testing.assert_allclose(sim, rsim, atol=1e-6, rtol=0)


def test_legacy_asymmetric_pair_values_get_one_full_symmetric_source():
    x = vectors(80); buckets = KnnBuckets(12)
    buckets.append(80); buckets.refresh(x, 4)
    row, slot = next((i, j) for i in range(80) for j in range(12)
                    if np.any(buckets.idx[buckets.idx[i, j]] == i))
    buckets.sim[row, slot] = np.nextafter(buckets.sim[row, slot], np.float32(np.inf))
    buckets.depth[row] = 3
    assert buckets.refresh(x, 4, preserve_sources=True)["mode"] == "full"
    assert_pair_sources(buckets)


@pytest.mark.parametrize("snn_k", [0, 8])
def test_pipeline_reuse_matches_old_arm_through_forgetting_and_rebirth(monkeypatch, snn_k):
    from datetime import timedelta
    from cognition.ng_engine import pipeline as P
    from test_knn_persistence import CFG, END, T0, _scenario

    nodes, activations = _scenario()
    cfg = P.NGConfig(**{**CFG.__dict__, "snn_k": snn_k})
    monkeypatch.setattr(P, "REUSE_NOVELTY_KNN", False)
    before = P.replay(nodes, activations, T0 + timedelta(days=END), cfg)
    monkeypatch.setattr(P, "REUSE_NOVELTY_KNN", True)
    after = P.replay(nodes, activations, T0 + timedelta(days=END), cfg)
    assert after.ids == before.ids
    assert sorted(after.cold.nodes) == sorted(before.cold.nodes)
    assert after.label_of == before.label_of and after.alias == before.alias
    # The graph reads k/snn_k exact neighbours. Slack beyond that prefix may
    # contain different extra candidates after repair; it is not a graph edge.
    count = max(cfg.k, cfg.snn_k)
    aidx, asim = after.knn.neighbours(count)
    bidx, bsim = before.knn.neighbours(count)
    assert np.array_equal(aidx, bidx)
    np.testing.assert_allclose(asim, bsim, atol=1e-6, rtol=0)
    assert set(after.bonds.bonds) == set(before.bonds.bonds)
    assert any(getattr(e, "reborn", None) for e in after.chronicle.entries)
    assert_pair_sources(after.knn)
