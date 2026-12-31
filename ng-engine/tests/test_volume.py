"""Token volume: `token_count_of`, and the client-only `member_token_volume` on run_job."""
import math

import pytest

from cognition.ng_engine.application import run_job
from cognition.ng_engine.persistence import _node_to_dict
from cognition.ng_engine.synthetic import planted_nodes
from cognition.ng_engine.volume import CHARS_PER_TOKEN, member_token_volume, token_count_of


def _estimate(text):
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


def test_a_stamped_count_wins():
    assert token_count_of({"text": "x" * 70, "metadata": {"token_count": 3}}) == 3


@pytest.mark.parametrize("bad", [None, 0, -4, True, "12", 2.5])
def test_an_unusable_stamp_falls_back_to_the_estimate(bad):
    node = {"text": "a" * 8, "metadata": {"token_count": bad}}
    assert token_count_of(node) == 3                    # ceil(8 / 3.5)


def test_a_node_without_metadata_is_estimated():
    assert token_count_of({"text": "abcdefg"}) == 2       # 7 / 3.5


def test_an_expnode_reads_the_same_way():
    node = planted_nodes(n_membranes=1, per_membrane=1, dim=8, seed=1)[0][0]
    assert token_count_of(node) == _estimate(node.text)
    node.metadata["token_count"] = 11
    assert token_count_of(node) == 11


def test_member_volume_sums_present_members_only():
    nodes = {"a": {"text": "x", "metadata": {"token_count": 5}},
             "b": {"text": "y" * 35}}
    assert member_token_volume(["a", "b", "gone"], nodes) == 5 + 10


def _job(nodes, stamps=None):
    rows = []
    for x in nodes:
        row = {**_node_to_dict(x), "embedding": [float(v) for v in x.embedding]}
        if stamps is not None:
            row["metadata"] = {**(row.get("metadata") or {}), "token_count": stamps[x.node_id]}
        rows.append(row)
    t_now = max(x.timestamp for x in nodes).isoformat()
    return {"prev_snapshot": None, "exp_nodes": rows, "activations": [], "t_now": t_now}


def test_run_job_reports_each_engrams_member_volume():
    nodes = planted_nodes(n_membranes=3, per_membrane=8, dim=24, spread=0.18, seed=11)[0]
    stamps = {x.node_id: 10 + i for i, x in enumerate(nodes)}
    result = run_job(_job(nodes, stamps))
    assert result["engrams"]
    for e in result["engrams"]:
        assert e["member_token_volume"] == sum(stamps[m] for m in e["member_ids"])


def test_run_job_estimates_unstamped_members():
    nodes = planted_nodes(n_membranes=3, per_membrane=8, dim=24, spread=0.18, seed=11)[0]
    by_id = {x.node_id: x for x in nodes}
    result = run_job(_job(nodes))
    for e in result["engrams"]:
        assert e["member_token_volume"] == sum(_estimate(by_id[m].text) for m in e["member_ids"])


def test_member_volume_is_client_only():
    """Like heat_share, the field must never enter the digested snapshot: adding it there would
    change every digest and rebuild every scope for a display number."""
    nodes = planted_nodes(n_membranes=3, per_membrane=8, dim=24, spread=0.18, seed=11)[0]
    result = run_job(_job(nodes))
    assert "member_token_volume" not in result["snapshot_text"]
    assert all("member_token_volume" not in e
               for e in result["snapshot"]["ledger"]["engrams"].values())
