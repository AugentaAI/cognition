"""NG CLI seam: JSON job → JSON result, genesis + resume, deterministic."""
import json
from datetime import datetime, timedelta, timezone

from cognition.ng_engine.application import (_activation, _engram_members,
                                              _resolve_activation_ids, run_job)
from cognition.ng_engine.contract import ExpNode
from cognition.ng_engine.embedders import DeterministicEmbedder
from cognition.ng_engine.heat import HeatField
from cognition.ng_engine.persistence import _node_to_dict

EMB = DeterministicEmbedder(64)
T = datetime(2026, 1, 1, tzinfo=timezone.utc)
STEPS = ["run the database migration on the staging service",
         "build and push the container image to the registry",
         "check the service health after the rollout completes",
         "verify the migration applied to the service cleanly"]


def _node(i, day=0):
    return ExpNode(node_id=f"n{i}", text=STEPS[i], timestamp=T + timedelta(hours=i, days=day),
                   embedding=EMB.embed(STEPS[i]), frame={"modality": "doc", "class": "semantic"})


def _record(n):
    """A job's exp-node RECORD: the node with its vector (snapshot node dicts carry none)."""
    return {**_node_to_dict(n), "embedding": [float(x) for x in n.embedding]}


def _job(prev, nodes, acts, t_now, cfg=None):
    job = {"prev_snapshot": prev,
           "exp_nodes": [_record(n) for n in nodes],
           "activations": acts, "t_now": t_now.isoformat().replace("+00:00", "Z"), "cfg": cfg}
    if prev is not None:
        # the snapshot carries no vectors: a continuation names the nodes folded so far
        job["prev_nodes"] = [_record(_node(i)) for i in range(4)]
    return job


CFG = {"k": 3, "kmax": 8, "min_membrane_size": 2, "consolidate_every_days": 1.0}


def test_genesis_job_produces_snapshot_and_outputs():
    r = run_job(_job(None, [_node(i) for i in range(4)], [], T + timedelta(days=1), CFG))
    assert r["snapshot"]["digest"] == r["digest"]
    assert r["summary"]["active_nodes"] >= 1
    assert isinstance(r["engrams"], list) and "trajectories" in r


def test_resume_job_evolves_prior_snapshot():
    g = run_job(_job(None, [_node(i) for i in range(4)], [], T + timedelta(days=1), CFG))
    # a later pass: recall the early nodes (heat) + no new nodes, advance the clock
    acts = [{"timestamp": (T + timedelta(days=2)).isoformat().replace("+00:00", "Z"),
             "node_ids": ["n0", "n1"], "weight": 1.0}]
    r = run_job(_job(g["snapshot"], [], acts, T + timedelta(days=3), CFG))
    assert r["summary"]["epochs"] >= g["summary"]["epochs"]      # consolidated further
    assert r["snapshot"]["digest"] == r["digest"]


def test_resume_accepts_snapshot_as_opaque_json_string():
    """Opaque JSON avoids changing number representations during transport.
    Resuming from a string must match resuming from a dictionary."""
    g = run_job(_job(None, [_node(i) for i in range(4)], [], T + timedelta(days=1), CFG))
    acts = [{"timestamp": (T + timedelta(days=2)).isoformat().replace("+00:00", "Z"),
             "node_ids": ["n0", "n1"], "weight": 1.0}]
    snap_str = json.dumps(g["snapshot"])                          # opaque text, as the worker stores it
    r_str = run_job(_job(snap_str, [], acts, T + timedelta(days=3), CFG))
    r_dict = run_job(_job(g["snapshot"], [], acts, T + timedelta(days=3), CFG))
    assert r_str["snapshot"]["digest"] == r_str["digest"]         # digest survived the string transport
    assert r_str["digest"] == r_dict["digest"]                    # string-resume ≡ dict-resume


def test_resolve_activation_ids_expands_engram_to_member_nodes():
    members = {"m1": ["n0", "n1", "n2"], "m2": ["n2", "n3"]}
    # engram id → its members
    assert _resolve_activation_ids(["m1"], members) == ["n0", "n1", "n2"]
    # a raw node id passes through untouched
    assert _resolve_activation_ids(["n5"], members) == ["n5"]
    # mixed + overlapping members → order-preserving dedup (n2 appears once)
    assert _resolve_activation_ids(["m1", "m2", "n0"], members) == ["n0", "n1", "n2", "n3"]
    # unknown id (neither engram nor known) passes through — the engine orphans it safely
    assert _resolve_activation_ids(["ghost"], members) == ["ghost"]
    # genesis (no ledger) ⇒ everything passes through
    assert _resolve_activation_ids(["m1", "n0"], {}) == ["m1", "n0"]


def test_recall_of_an_engram_reinforces_its_member_nodes_end_to_end():
    """The id-indirection that makes recall drive salience: a genesis pass forms engrams, then a
    later pass recalls one BY ITS ENGRAM ID. Because the CLI expands that engram id to its member
    exp-nodes, heat lands on the recalled engram's basin — whereas an UNRESOLVABLE id (which the
    engine orphans) injects nothing. So an engram-id recall leaves the engram space strictly hotter
    than a ghost recall from the same checkpoint."""
    g = run_job(_job(None, [_node(i) for i in range(4)], [], T + timedelta(days=1), CFG))
    members = _engram_members(g["snapshot"])
    assert members, "genesis should have formed at least one engram"
    eid = next(iter(members))                                      # recall this engram by engram id
    t_recall = (T + timedelta(days=2)).isoformat().replace("+00:00", "Z")

    def resume_with(recall_id):
        acts = [{"timestamp": t_recall, "node_ids": [recall_id], "weight": 3.0}]
        return run_job(_job(g["snapshot"], [], acts, T + timedelta(days=3), CFG))

    hot = resume_with(eid)                                          # resolves → member nodes get heat
    ghost = resume_with("no-such-id")                              # orphaned → no heat injected
    assert hot["snapshot"]["heat"]["h"] != ghost["snapshot"]["heat"]["h"]
    assert sum(hot["snapshot"]["heat"]["h"]) > sum(ghost["snapshot"]["heat"]["h"])



def test_an_activation_record_without_a_weight_is_a_full_one():
    """An omitted weight defaults to 1.0."""
    t = "2026-01-02T00:00:00Z"
    assert _activation({"timestamp": t, "node_ids": ["n0"]}, {}).weight == 1.0
    assert _activation({"timestamp": t, "node_ids": ["n0"], "weight": 0.25}, {}).weight == 0.25


def test_an_activation_record_without_node_weights_weighs_every_node_alike():
    """The absence of per-node weights is preserved."""
    t = "2026-01-02T00:00:00Z"
    assert _activation({"timestamp": t, "node_ids": ["n0", "n1"]}, {}).node_weights is None


def test_a_ranked_record_keeps_its_weights_through_engram_expansion():
    """A ranked recall weighs each claim by its rank. An engram id's members inherit
    its weight, and a node reached twice keeps the weight of its first occurrence."""
    t = "2026-01-02T00:00:00Z"
    members = {"m1": ["n0", "n1"]}
    act = _activation({"timestamp": t, "node_ids": ["n2", "m1", "n0"],
                       "node_weights": [1.0, 0.5, 0.25]}, members)
    assert act.node_ids == ["n2", "n0", "n1"]
    assert act.node_weights == [1.0, 0.5, 0.5]


def test_a_ranked_record_with_a_weight_per_node_missing_is_refused():
    import pytest
    t = "2026-01-02T00:00:00Z"
    with pytest.raises(ValueError):
        _activation({"timestamp": t, "node_ids": ["n0", "n1"], "node_weights": [1.0]}, {})


def test_an_automatic_recall_injects_a_quarter_of_a_manual_ones_heat(monkeypatch):
    """The activation weight reaches `HeatField.inject` unchanged, once per node."""
    g = run_job(_job(None, [_node(i) for i in range(4)], [], T + timedelta(days=1), CFG))
    t_recall = (T + timedelta(days=2)).isoformat().replace("+00:00", "Z")
    injected = []
    real_inject = HeatField.inject

    def spy(self, index, amount):
        injected.append(amount)
        return real_inject(self, index, amount)

    monkeypatch.setattr(HeatField, "inject", spy)

    def inject_amounts(record):
        injected.clear()
        run_job(_job(g["snapshot"], [], [record], T + timedelta(days=3), CFG))
        return list(injected)

    manual = inject_amounts({"timestamp": t_recall, "node_ids": ["n0", "n1"]})
    auto = inject_amounts({"timestamp": t_recall, "node_ids": ["n0", "n1"], "weight": 0.25})
    assert manual == [1.0, 1.0]
    assert auto == [0.25, 0.25]

def test_run_job_is_deterministic():
    job = _job(None, [_node(i) for i in range(4)], [], T + timedelta(days=1), CFG)
    assert run_job(job)["digest"] == run_job(job)["digest"]


def test_empty_job_is_safe():
    r = run_job({"prev_snapshot": None, "exp_nodes": [], "activations": [],
                 "t_now": T.isoformat().replace("+00:00", "Z"), "cfg": CFG})
    assert r["summary"]["active_nodes"] == 0 and r["engrams"] == []


def test_text_only_nodes_with_deterministic_embedder():
    # platform observations arrive text-only; the embedder job field embeds them in-process
    steps = ["run the database migration on the staging service",
             "build and push the container image to the registry",
             "verify the migration applied and check service health",
             "roll the deployment to the new container image"]
    exp = [{"node_id": f"o{i}", "text": t,
            "timestamp": (T + timedelta(hours=i)).isoformat().replace("+00:00", "Z"),
            "frame": {"modality": "doc"}} for i, t in enumerate(steps)]   # NO embedding
    job = {"prev_snapshot": None, "exp_nodes": exp, "activations": [],
           "t_now": (T + timedelta(days=1)).isoformat().replace("+00:00", "Z"),
           "cfg": {"k": 3, "kmax": 8, "min_membrane_size": 2},
           "embedder": {"kind": "deterministic", "dim": 128}}
    r = run_job(job)
    assert r["summary"]["active_nodes"] >= 1                    # text embedded, nodes admitted
    assert run_job(job)["digest"] == r["digest"]               # deterministic


def test_cli_only_adapts_json_files(tmp_path):
    import json
    from cognition.ng_engine.cli import main
    job = {"prev_snapshot": None, "exp_nodes": [], "activations": [],
           "t_now": "2026-09-09T00:00:00Z", "embedder": {"kind": "passthrough"}}
    source, output, checkpoint = (tmp_path / name for name in ("job.json", "result.json", "snapshot.json"))
    source.write_text(json.dumps(job))
    assert main(["--job", str(source), "--out", str(output), "--snapshot-out", str(checkpoint)]) == 0
    expected = run_job(job)
    snapshot_text = expected.pop("snapshot_text")
    assert json.loads(output.read_text()) == expected
    # the checkpoint file is the engine's canonical text, byte for byte: its digest is the result's
    assert checkpoint.read_text() == snapshot_text
    assert json.loads(snapshot_text) == {k: v for k, v in expected["snapshot"].items()
                                         if k != "digest"}
    source.write_text("{malformed")
    assert main(["--job", str(source)]) == 2
