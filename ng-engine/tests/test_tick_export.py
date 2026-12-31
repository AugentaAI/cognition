"""The additive tick export uses the engine cadence without changing its digest."""
from datetime import datetime, timedelta, timezone

import pytest

from cognition.ng_engine.application import run_job
from cognition.ng_engine.contract import ExpNode
from cognition.ng_engine.persistence import snapshot
from cognition.ng_engine.pipeline import replay

GENESIS = datetime(2026, 1, 1, tzinfo=timezone.utc)


def instant(days):
    return (GENESIS + timedelta(days=days)).isoformat().replace("+00:00", "Z")


def node():
    return {"node_id": "n1", "timestamp": instant(0), "text": "a retained fact", "embedding": [1.0, 0.0]}


@pytest.mark.parametrize("days,count", [(0, 1), (6.9, 1), (7, 1), (7.1, 2), (21, 3)])
def test_genesis_tick_count_and_digest(days, count):
    result = run_job({"exp_nodes": [node()], "t_now": instant(days)})
    assert len(result["ticks"]) == result["summary"]["epochs"] == count
    assert result["ticks"][-1]["t"] == instant(days)
    assert result["digest"] == snapshot(replay([ExpNode.from_dict(node())], [], instant(days)))["digest"]
    assert all(isinstance(tick["nodes_detached"], int) for tick in result["ticks"])


def test_continuation_exports_only_new_ticks_including_a_grid_crossing():
    initial = run_job({"exp_nodes": [node()], "t_now": instant(6.9)})
    # the snapshot carries no vectors: a continuation names the nodes folded so far
    continued = run_job({"prev_snapshot": initial["snapshot"], "prev_nodes": [node()],
                         "t_now": instant(7.1)})
    assert [tick["t"] for tick in continued["ticks"]] == [instant(7), instant(7.1)]
    assert continued["summary"]["epochs"] == initial["summary"]["epochs"] + 2
    unchanged = run_job({"prev_snapshot": continued["snapshot"], "prev_nodes": [node()],
                         "t_now": instant(7.1)})
    assert unchanged["ticks"] == []
    assert unchanged["digest"] == continued["digest"]


def test_empty_replay_exports_no_ticks():
    result = run_job({"exp_nodes": [], "t_now": instant(0)})
    assert result["ticks"] == [] and result["summary"]["epochs"] == 0
