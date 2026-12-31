"""Engram reconciliation through an inverted member index.

`EngramLedger.reconcile` used to score every (membrane, living engram) pair. Under the token cap
every part is a membrane and every membrane an engram, so that product grew about m^2.3 a
consolidation: 4.4 s of a 22.9 s 20k-claim capped genesis. With a threshold above 0 a pair that
shares no member can never be accepted, so `_util.overlapping_pairs` generates only the pairs that
share one. These tests pin that the matching, the ledger and the folded state are identical to the
full product, and that the comparison is able to see a difference.
"""
from __future__ import annotations

import random
from dataclasses import asdict, replace
from datetime import timedelta

import numpy as np
import pytest

from cognition.ng_engine import engram as E
from cognition.ng_engine import replay, snapshot
from cognition.ng_engine._util import jaccard, overlapping_pairs
from cognition.ng_engine.engram import EngramLedger
from cognition.ng_engine.membrane import Membrane, MembraneSet
from cognition.ng_engine.pipeline import NGConfig
from cognition.ng_engine.synthetic import T0, planted_nodes


def _full_product(left, right):
    return [(jaccard(a, b), i, k) for i, a in enumerate(left) for k, b in enumerate(right)
            if set(a) & set(b)]


def test_overlapping_pairs_are_the_full_product_minus_the_disjoint_pairs():
    rng = random.Random(7)
    pool = [f"n{i}" for i in range(60)]
    left = [rng.sample(pool, rng.randint(0, 12)) for _ in range(40)]
    right = [rng.sample(pool, rng.randint(0, 12)) for _ in range(40)]
    left += [[], left[3][:], left[5] + left[5]]          # empty, a duplicate, repeated ids
    right += [[], left[3][:], right[0][::-1]]
    got = overlapping_pairs(left, right)
    assert got == _full_product(left, right)               # same floats, same order
    assert len(got) < len(left) * len(right)               # and it skipped something


def _membrane_sets(seed, epochs=8, pool=300):
    """Membranes that drift between epochs: some split, some merge, some repeat exactly (Jaccard
    ties), some are singletons (ineligible), and some are new."""
    rng = random.Random(seed)
    ids = [f"x{i:03d}" for i in range(pool)]
    groups = [ids[i:i + 12] for i in range(0, pool, 12)]
    out = []
    for _ in range(epochs):
        nxt = []
        for g in groups:
            r = rng.random()
            if r < 0.15 and len(g) > 4:
                cut = rng.randint(2, len(g) - 2)
                nxt += [g[:cut], g[cut:]]
            elif r < 0.25 and nxt:
                nxt[-1] = nxt[-1] + g
            elif r < 0.35:
                nxt.append(g[:1])
                nxt.append(g[1:])
            elif r < 0.40:
                nxt.append(g)
                nxt.append(list(g))                         # an identical twin: a Jaccard tie
            else:
                keep = [x for x in g if rng.random() > 0.1]
                nxt.append(keep + rng.sample(ids, rng.randint(0, 2)))
        groups = [g for g in nxt if g]
        membranes = [Membrane(index=s, member_ids=list(g), memberships={x: 1.0 for x in g},
                              permeability=0.1 + 0.8 * rng.random(), core_id=g[0])
                     for s, g in enumerate(groups)]
        out.append(MembraneSet(ids=ids, labels=np.full(len(ids), -1), membranes=membranes,
                               eigenvalues=np.zeros(0)))
    return out


def _run_ledger(sets, threshold, use_index, monkeypatch):
    monkeypatch.setattr(E, "RECONCILE_INDEX", use_index)
    ledger = EngramLedger(jaccard_match=threshold)
    trace = []
    for epoch, mset in enumerate(sets):
        matched, events = ledger.reconcile(mset, T0 + timedelta(days=epoch))
        trace.append((matched, [asdict(ev) for ev in events],
                      {eid: asdict(e) for eid, e in ledger.engrams.items()}))
    return trace


@pytest.mark.parametrize("threshold", [1e-9, 0.3, 1.0])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_reconcile_matches_the_full_product_epoch_by_epoch(threshold, seed, monkeypatch):
    sets = _membrane_sets(seed)
    with_index = _run_ledger(sets, threshold, True, monkeypatch)
    without = _run_ledger(sets, threshold, False, monkeypatch)
    assert with_index == without


def test_a_non_positive_threshold_falls_back_to_the_full_product(monkeypatch):
    """The attribute is public and could be lowered after construction, where a pair with no
    shared member could be accepted; the index must not be used then."""
    calls = []
    monkeypatch.setattr(E, "_overlapping_pairs", lambda *a: calls.append(1) or [])
    ledger = EngramLedger()
    ledger.reconcile(_membrane_sets(1)[0], T0)
    assert calls                                            # the index runs at the default
    calls.clear()
    ledger.jaccard_match = 0.0
    ledger.reconcile(_membrane_sets(1)[1], T0 + timedelta(days=1))
    assert not calls


CAP = 1000
BASE = NGConfig()


def _capped_nodes():
    """Six planted clusters of 40 claims at 100 tokens each: every cluster is over the 1,000-token
    cap, so the capped stage splits each into several parts and the ledger reconciles dozens of
    engrams per consolidation."""
    nodes = planted_nodes(n_membranes=6, per_membrane=40, dim=24, spread=0.3, seed=11,
                          arrival_gap_hours=6.0)[0]
    for x in nodes:
        x.metadata["token_count"] = 100
    return nodes


def _digest(nodes, cfg, use_index, monkeypatch):
    monkeypatch.setattr(E, "RECONCILE_INDEX", use_index)
    t_now = max(x.timestamp for x in nodes) + timedelta(hours=1)
    state = replay(nodes, [], t_now, cfg)
    return snapshot(state)["digest"], len(state.ledger.engrams)


@pytest.mark.parametrize("cfg", [replace(BASE, membrane_token_cap=CAP), BASE,
                                 replace(BASE, membrane_fold="flat")],
                         ids=["capped", "recursive", "flat"])
def test_folds_are_byte_identical_with_and_without_the_index(cfg, monkeypatch):
    nodes = _capped_nodes()
    fired = []
    real = E._overlapping_pairs
    monkeypatch.setattr(E, "_overlapping_pairs", lambda *a: fired.append(1) or real(*a))
    on, engrams = _digest(nodes, cfg, True, monkeypatch)
    assert fired                                            # the fast path actually ran
    off, _ = _digest(nodes, cfg, False, monkeypatch)
    assert on == off
    if cfg.membrane_token_cap:
        assert engrams > 6                                  # the cap split the clusters


def test_the_parity_check_can_see_a_lost_candidate(monkeypatch):
    """Drop every candidate pair of the first membrane that has any: its engram cannot continue,
    so the lineage changes and the digest must too -- or the parity test above proves nothing."""
    nodes = _capped_nodes()
    cfg = replace(BASE, membrane_token_cap=CAP)
    real = E._overlapping_pairs

    def lossy(left, right):
        pairs = real(left, right)
        if not pairs:
            return pairs
        first = pairs[0][1]
        return [p for p in pairs if p[1] != first]

    baseline, _ = _digest(nodes, cfg, True, monkeypatch)
    monkeypatch.setattr(E, "_overlapping_pairs", lossy)
    perturbed, _ = _digest(nodes, cfg, True, monkeypatch)
    assert perturbed != baseline
