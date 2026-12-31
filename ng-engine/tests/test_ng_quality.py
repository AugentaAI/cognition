"""NG quality panel: label-free memory quality + the salience-floor gate."""
from datetime import datetime, timezone

import pytest

from cognition.ng_engine.engram import Engram
from cognition.ng_engine.quality import QualityConfig, engram_quality, score_ledger

T = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _engram(eid, members, summary, permeability=0.2, heat=1.0, mem_class="semantic"):
    return Engram(engram_id=eid, born_t=T, member_ids=list(members), summary=summary,
                  core_id=members[0], memory_class=mem_class, permeability=permeability, heat=heat)


_GOOD_TEXT = {f"m{i}": "renew the library book and send a reminder with the due date"
              for i in range(5)}


def test_coherent_supported_engram_scores_good():
    e = _engram("e1", list(_GOOD_TEXT), _GOOD_TEXT["m0"], permeability=0.2)
    q = engram_quality(e, _GOOD_TEXT)
    assert q.verdict == "good" and q.score >= 0.55
    assert q.coherence > 0.8 and q.non_triviality == 1.0


def test_trivial_headline_is_penalized():
    text = {"m0": "hi there", "m1": "thanks", "m2": "ok"}
    e = _engram("e2", list(text), "hi there", permeability=0.2)
    q = engram_quality(e, text)
    assert q.verdict == "junk"                         # trivial summary + trivial members


def test_leaky_basin_scores_low():
    tight = engram_quality(_engram("e3", list(_GOOD_TEXT), _GOOD_TEXT["m0"], permeability=0.1),
                           _GOOD_TEXT)
    leaky = engram_quality(_engram("e4", list(_GOOD_TEXT), _GOOD_TEXT["m0"], permeability=3.0),
                           _GOOD_TEXT)
    assert leaky.coherence < tight.coherence and leaky.score < tight.score


def test_salience_floor_demotes_unused_engram():
    # same structural engram, low heat: without floor it is good; with a floor it drops to weak
    e = _engram("e5", list(_GOOD_TEXT), _GOOD_TEXT["m0"], permeability=0.2, heat=0.1)
    no_floor = engram_quality(e, _GOOD_TEXT, heat_ref=1.0, cfg=QualityConfig())
    with_floor = engram_quality(e, _GOOD_TEXT, heat_ref=1.0, cfg=QualityConfig(min_salience=0.5))
    assert no_floor.verdict == "good"
    assert with_floor.verdict == "weak"               # unused ⇒ not client-grade


def test_score_ledger_normalizes_salience_and_skips_forgotten():
    hot = _engram("e6", list(_GOOD_TEXT), _GOOD_TEXT["m0"], heat=10.0)
    cold = _engram("e7", list(_GOOD_TEXT), _GOOD_TEXT["m0"], heat=1.0)
    gone = _engram("e8", list(_GOOD_TEXT), _GOOD_TEXT["m0"], heat=5.0)
    gone.status = "forgotten"
    panel = score_ledger([hot, cold, gone], _GOOD_TEXT)
    assert "e8" not in panel                           # forgotten excluded
    assert panel["e6"].salience == 1.0                 # normalized against max heat (10)
    assert panel["e7"].salience == pytest.approx(0.1, abs=1e-6)


def test_find_redundant_flags_subspace_duplicate_not_distinct():
    import numpy as np
    from cognition.ng_engine.quality import find_redundant, client_facing
    rng = np.random.RandomState(0)
    unit = lambda v: v / np.linalg.norm(v)
    d = 32
    A = [unit(rng.randn(d)) for _ in range(3)]
    B = [unit(rng.randn(d)) for _ in range(3)]
    emb = {}
    for i, c in enumerate([A[0] + 0.3 * A[1], A[1] + 0.2 * A[2], A[2] + 0.1 * A[0], sum(A)]):
        emb[f"a1:{i}"] = unit(c)
    for i, c in enumerate([A[0] + 0.25 * A[1], A[1] + 0.15 * A[2]]):     # duplicates A1's subspace
        emb[f"a2:{i}"] = unit(c)
    for i, c in enumerate([B[0] + 0.3 * B[1], B[1] + 0.2 * B[2], B[2]]):
        emb[f"b:{i}"] = unit(c)
    a1 = _engram("e1", [f"a1:{i}" for i in range(4)], "A")
    a1.strength = 5.0
    a2 = _engram("e2", [f"a2:{i}" for i in range(2)], "A dup")
    a2.strength = 1.0
    b = _engram("e3", [f"b:{i}" for i in range(3)], "B")
    b.strength = 3.0
    red = find_redundant([a1, a2, b], emb, min_overlap=0.2)
    assert red == {"e2": "e1"}                          # weak duplicate flagged, distinct B kept
    for e in (a1, a2, b):
        e.quality_verdict = "redundant" if e.engram_id in red else "good"
    assert {e.engram_id for e in client_facing([a1, a2, b])} == {"e1", "e3"}


def test_keeper_member_cap_is_a_perf_bound_not_a_correctness_lever():
    # The keeper_max_members cap only bounds the SVD cost; at a sane value it must NOT change the
    # verdict. (Shrinking it too far would raise SRIT's p-floor and spuriously flag — documented.)
    import numpy as np
    from cognition.ng_engine.quality import find_redundant
    rng = np.random.RandomState(1)
    unit = lambda v: v / np.linalg.norm(v)
    d, A = 32, [unit(np.random.RandomState(s).randn(32)) for s in range(3)]
    emb = {}
    for i, c in enumerate([A[0] + 0.3 * A[1], A[1] + 0.2 * A[2], A[2] + 0.1 * A[0], sum(A)]):
        emb[f"a1:{i}"] = unit(c)
    for i, c in enumerate([A[0] + 0.25 * A[1], A[1] + 0.15 * A[2]]):
        emb[f"a2:{i}"] = unit(c)
    B = [unit(np.random.RandomState(9 + s).randn(32)) for s in range(3)]
    for i, c in enumerate([B[0] + 0.3 * B[1], B[1] + 0.2 * B[2], B[2]]):
        emb[f"b:{i}"] = unit(c)
    a1 = _engram("e1", [f"a1:{i}" for i in range(4)], "A"); a1.strength = 5.0
    a2 = _engram("e2", [f"a2:{i}" for i in range(2)], "A dup"); a2.strength = 1.0
    b = _engram("e3", [f"b:{i}" for i in range(3)], "B"); b.strength = 3.0
    big = find_redundant([a1, a2, b], emb, min_overlap=0.2, keeper_max_members=99)
    small = find_redundant([a1, a2, b], emb, min_overlap=0.2, keeper_max_members=64)
    assert big == small == {"e2": "e1"}                 # cap value doesn't change the verdict here


def test_client_facing_excludes_junk_and_redundant_but_keeps_unscored():
    from cognition.ng_engine.quality import client_facing
    good = _engram("g", list(_GOOD_TEXT), _GOOD_TEXT["m0"]); good.quality_verdict = "good"
    junk = _engram("j", list(_GOOD_TEXT), _GOOD_TEXT["m0"]); junk.quality_verdict = "junk"
    dup = _engram("d", list(_GOOD_TEXT), _GOOD_TEXT["m0"]); dup.quality_verdict = "redundant"
    unscored = _engram("u", list(_GOOD_TEXT), _GOOD_TEXT["m0"])   # verdict "" (pass off)
    ids = {e.engram_id for e in client_facing([good, junk, dup, unscored])}
    assert ids == {"g", "u"}


def test_class_purity_uses_posteriors():
    post = {m: {"procedural": 0.8, "semantic": 0.2, "episodic": 0.0, "prospective": 0.0}
            for m in _GOOD_TEXT}
    e = _engram("e9", list(_GOOD_TEXT), _GOOD_TEXT["m0"], mem_class="procedural")
    q = engram_quality(e, _GOOD_TEXT, posterior_of=post)
    assert q.class_purity == 1.0                       # all members argmax to procedural
