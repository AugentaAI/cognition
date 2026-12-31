"""A job that is told it may consume its inputs lets go of them as it goes, and folds the same.

The fold's pass used to hold every raw node record (stored vector included) and the whole parsed
previous snapshot for the length of the fold, although the job reads each exactly once: a record
to build its ExpNode, a snapshot section to rebuild that part of the state. `consume_inputs` on a
job, and `consume=True` on `restore` and `resume`, hand that ownership over. These tests pin both
halves: the inputs really are released, and nothing the fold computes moves.
"""
from __future__ import annotations

import copy
from datetime import timedelta

import numpy as np
import pytest

from cognition.ng_engine import persistence
from cognition.ng_engine.application import run_job
from cognition.ng_engine.contract import Activation, ExpNode, HydrationMiss
from cognition.ng_engine.persistence import (embedding_source_from, load_snapshot, restore, resume,
                                           snapshot_parts, snapshot_text)
from cognition.ng_engine.pipeline import NGConfig, replay
from cognition.ng_engine.synthetic import T0

DIM = 32
CFG = NGConfig(k=4, kmax=10, min_membrane_size=2, consolidate_every_days=1.0,
               bond_half_life_days=1.5, heat_half_life_days=1.0,
               preserve_distinct_observations=True)
#: The sections a snapshot is mostly made of. After a consuming restore none may remain.
LARGE = ("nodes", "knn", "bonds", "graveyard", "ids", "heat", "cold", "alias", "merged",
         "ever_bonded", "ledger", "label_of", "engram_of_membrane", "skill_ledger", "role_ledger")


def _near(anchor, rng, spread=0.25):
    v = anchor + spread * rng.standard_normal(DIM)
    return v / np.linalg.norm(v)


def _nodes(count=60, start=0, hours=6.0):
    rng = np.random.default_rng(7 + start)
    anchors = np.eye(DIM)[[0, 8, 16]]
    return [ExpNode(f"n{start + i:03d}", f"claim {start + i} — topic {i % 3}",
                    T0 + timedelta(hours=hours * (start + i + 1)), _near(anchors[i % 3], rng),
                    metadata={"token_count": 7}) for i in range(count)]


def _record(node: ExpNode) -> dict:
    return {"node_id": node.node_id, "text": node.text, "timestamp": node.timestamp.isoformat(),
            "embedding": node.embedding.tolist(), "metadata": dict(node.metadata)}


@pytest.fixture(scope="module")
def genesis():
    nodes = _nodes()
    recall = [Activation(T0 + timedelta(days=d, hours=1), ["n000", "n003"], 1.0) for d in range(1, 12)]
    return replay(nodes, recall, T0 + timedelta(days=16), CFG)


def test_a_consuming_restore_builds_the_same_state_and_empties_the_snapshot(genesis):
    text, digest = snapshot_text(genesis)
    source = embedding_source_from(genesis)
    kept, consumed = load_snapshot(text, digest), load_snapshot(text, digest)

    plain = restore(kept, embedding_source=source)
    eaten = restore(consumed, embedding_source=source, consume=True)

    assert snapshot_text(plain) == snapshot_text(eaten) == (text, digest)
    assert kept == load_snapshot(text, digest), "restore changed a snapshot it was not given"
    assert not set(LARGE) & set(consumed), f"left in the dict: {sorted(set(LARGE) & set(consumed))}"
    assert genesis.cold.nodes, "nothing went cold: the cold section is untested"


def test_restore_leaves_a_snapshot_alone_unless_told(genesis):
    text, digest = snapshot_text(genesis)
    parsed = load_snapshot(text, digest)
    before = copy.deepcopy(parsed)
    restore(parsed, embedding_source=embedding_source_from(genesis))
    resume(parsed, _nodes(4, start=200), [], T0 + timedelta(days=60),
           embedding_source=embedding_source_from(genesis))
    assert parsed == before


def test_resume_consumes_a_dict_on_request_and_never_a_live_state(genesis):
    text, digest = snapshot_text(genesis)
    source = embedding_source_from(genesis)
    later, t_now = _nodes(6, start=200), T0 + timedelta(days=60)

    parsed = load_snapshot(text, digest)
    from_dict = resume(parsed, later, [], t_now, embedding_source=source, consume=True)
    assert not set(LARGE) & set(parsed)

    untouched = load_snapshot(text, digest)
    reference = resume(untouched, _nodes(6, start=200), [], t_now, embedding_source=source)
    assert snapshot_text(from_dict) == snapshot_text(reference)

    resume(genesis, _nodes(6, start=200), [], t_now, consume=True)
    assert snapshot_text(genesis) == (text, digest), "resume consumed the live state it was handed"


def _job(nodes, **extra):
    return {"exp_nodes": [_record(n) for n in nodes], "activations": [],
            "t_now": (T0 + timedelta(days=16)).isoformat(), "embedder": {"kind": "passthrough"},
            "prose_mode": "disabled", "include_snapshot_dict": False,
            "cfg": persistence._cfg_to_dict(CFG), **extra}


def test_a_consuming_genesis_job_releases_every_record_and_folds_the_same():
    kept, eaten = _job(_nodes()), _job(_nodes(), consume_inputs=True)
    records = eaten["exp_nodes"]

    reference, result = run_job(kept), run_job(eaten)

    assert result["digest"] == reference["digest"]
    assert result["snapshot_text"] == reference["snapshot_text"]
    assert result["engrams"] == reference["engrams"]
    assert records == [] and eaten["exp_nodes"] is records, "the job did not release its records"
    assert len(kept["exp_nodes"]) == 60 and all(kept["exp_nodes"]), "a job consumed inputs it was not given"


def test_a_consuming_continuation_job_empties_the_snapshot_and_folds_the_same(genesis):
    text, digest = snapshot_text(genesis)
    source = embedding_source_from(genesis)
    later = _nodes(6, start=200)
    t_now = (T0 + timedelta(days=60)).isoformat()

    def job(**extra):
        return {**_job(later, **extra), "t_now": t_now, "prev_snapshot": load_snapshot(text, digest),
                "embedding_source": source}

    kept, eaten = job(), job(consume_inputs=True)
    reference, result = run_job(kept), run_job(eaten)

    assert result["digest"] == reference["digest"]
    assert result["snapshot_text"] == reference["snapshot_text"]
    assert not set(LARGE) & set(eaten["prev_snapshot"])
    assert eaten["exp_nodes"] == []
    assert set(LARGE) <= set(kept["prev_snapshot"]), "a job emptied a snapshot it was not given"


def test_a_snapshot_passed_as_text_is_the_jobs_own_to_consume(genesis):
    """Parsed inside the job, so nobody else can be reading the dict: no flag is needed."""
    text, digest = snapshot_text(genesis)
    seen = {}
    original = persistence.restore

    def spy(d, *args, **kwargs):
        seen["consume"] = kwargs.get("consume")
        return original(d, *args, **kwargs)

    job = {**_job(_nodes(4, start=200)), "t_now": (T0 + timedelta(days=60)).isoformat(),
           "prev_snapshot": text, "prev_digest": digest,
           "embedding_source": embedding_source_from(genesis)}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(persistence, "restore", spy)
        run_job(job)
    assert seen == {"consume": True}
    assert job["prev_snapshot"] is text


def test_a_hydration_miss_part_way_leaves_the_caller_able_to_rebuild(genesis):
    """The consuming restore fails after it has started emptying the dict. The pass answers a
    miss by replaying the node log, which needs nothing from the snapshot: this is the state it
    is left in."""
    text, digest = snapshot_text(genesis)
    parsed = load_snapshot(text, digest)
    with pytest.raises(HydrationMiss):
        restore(parsed, embedding_source=lambda ids: {}, consume=True)
    assert "nodes" not in parsed and "cfg" in parsed
