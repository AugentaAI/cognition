"""The novelty gate's arrival x active-set product, split across threads.

One thread is the single product every fold took before the knob, bit for bit. A split product is
deterministic for its count, but a BLAS may sum a column block in another order than the whole
product, so the count is fold configuration: the same decisions here, and a checkpoint that only
resumes at the count it was built at.
"""
from dataclasses import replace

import numpy as np
import pytest

from cognition.ng_engine import NGConfig, embedding_source_from, replay, restore, snapshot
from cognition.ng_engine import pipeline as P
from cognition.ng_engine.persistence import snapshot_parts
from cognition.ng_engine.pipeline import config_dict
from cognition.ng_engine.synthetic import planted_nodes


def test_below_the_split_it_is_the_single_product_and_a_split_is_deterministic(monkeypatch):
    rng = np.random.default_rng(739)
    X = rng.standard_normal((64, 96)).astype(np.float32)
    A = rng.standard_normal((300, 96)).astype(np.float32)
    assert np.array_equal(P.gate_product(X, A, 4), X @ A.T)          # 300 rows < 2 x 512
    monkeypatch.setattr(P, "GATE_MIN_ROWS_PER_THREAD", 32)
    split = P.gate_product(X, A, 4)
    assert split.dtype == np.float32 and split.shape == (64, 300)
    assert np.array_equal(split, P.gate_product(X, A, 4))
    np.testing.assert_allclose(split, X @ A.T, rtol=1e-5, atol=1e-5)


def _fold(threads):
    nodes = planted_nodes(n_membranes=4, per_membrane=90, dim=48, spread=0.3, seed=739,
                          arrival_gap_hours=3.0)[0]
    cfg = NGConfig(novelty_gate_threads=threads)
    t_now = max(node.timestamp for node in nodes)
    return nodes, cfg, replay(nodes, [], t_now, cfg)


def _decisions(state):
    return {"ids": list(state.ids), "alias": dict(state.alias),
            "bonds": sorted(state.bonds.bonds), "labels": dict(state.label_of),
            "engrams": sorted(sorted(engram.member_ids) for engram in state.engrams())}


def test_a_split_gate_keeps_the_decisions_and_folds_deterministically(monkeypatch):
    monkeypatch.setattr(P, "GATE_MIN_ROWS_PER_THREAD", 32)       # split from 64 active rows on
    _, _, one = _fold(1)
    _, _, four = _fold(4)
    _, _, again = _fold(4)
    assert _decisions(four) == _decisions(one)
    assert snapshot_parts(four)[2] == snapshot_parts(again)[2]
    # The snapshot records the count, which is what lets `restore` refuse another one. Not the
    # float bits: x86-64 OpenBLAS folds this corpus to the same numbers at 1 and 4 threads.
    assert snapshot_parts(four)[0]["cfg"]["novelty_gate_threads"] == 4
    assert "novelty_gate_threads" not in snapshot_parts(one)[0]["cfg"]


def test_one_thread_serializes_as_before_the_knob_and_a_count_does_not():
    assert "novelty_gate_threads" not in config_dict(NGConfig())
    assert config_dict(NGConfig(novelty_gate_threads=4))["novelty_gate_threads"] == 4


def test_a_checkpoint_resumes_only_at_its_own_thread_count():
    nodes, cfg, state = _fold(4)
    saved = snapshot(state)
    source = embedding_source_from(nodes)
    assert restore(saved, cfg=cfg, embedding_source=source).cfg.novelty_gate_threads == 4
    with pytest.raises(ValueError, match="novelty_gate_threads"):
        restore(saved, cfg=replace(cfg, novelty_gate_threads=1), embedding_source=source)


@pytest.mark.parametrize("threads", [0, -2, True, 1.5, "4"])
def test_the_thread_count_is_a_positive_int(threads):
    with pytest.raises(ValueError, match="novelty_gate_threads"):
        NGConfig(novelty_gate_threads=threads)
