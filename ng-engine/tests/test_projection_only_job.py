"""Projection-only stateless folding shares math and never constructs a checkpoint."""
import copy
import importlib

import pytest

from cognition.ng_engine.application import run_job
from cognition.ng_engine.persistence import _node_to_dict
from cognition.ng_engine.synthetic import planted_nodes


def job():
    nodes = planted_nodes(n_membranes=3, per_membrane=6, dim=24, seed=7)[0]
    return {"exp_nodes": [{**_node_to_dict(node), "embedding": node.embedding.tolist()} for node in nodes],
            "t_now": max(node.timestamp for node in nodes).isoformat(), "prose_mode": "disabled"}


def test_projection_only_is_numerically_identical_without_snapshot_work(monkeypatch):
    incoming = job()
    untouched = copy.deepcopy(incoming)
    durable = run_job(incoming)
    def forbidden(*args, **kwargs):
        raise AssertionError("projection-only fold constructed a checkpoint")
    module = importlib.import_module("cognition.ng_engine.application")
    monkeypatch.setattr(module, "snapshot_parts", forbidden)
    projected = run_job({**incoming, "materialize_checkpoint": False})
    assert projected == {key: value for key, value in durable.items()
                         if key not in ("schema_version", "digest", "snapshot_text", "snapshot")}
    assert incoming == untouched
    with pytest.raises(AssertionError, match="constructed a checkpoint"):
        run_job(incoming)  # durable callers still require the original commit material


@pytest.mark.parametrize("value", [0, 1, "false", None])
def test_checkpoint_mode_is_explicit_and_typed(value):
    with pytest.raises(ValueError, match="must be boolean"):
        run_job({**job(), "materialize_checkpoint": value})


def test_projection_only_cannot_drop_a_continuations_checkpoint():
    initial = run_job(job())
    with pytest.raises(ValueError, match="cannot resume"):
        run_job({"prev_snapshot": initial["snapshot_text"], "prev_digest": initial["digest"],
                 "materialize_checkpoint": False})
