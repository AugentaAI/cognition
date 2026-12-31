"""Verify offline extraction, grounding, embedding and consolidation."""
from __future__ import annotations

import pytest

from cognition.ng_wpc_p import WpcConfig, grounding, process_experience
from cognition.ng_wpc_p.core import _actor_vocabulary
from cognition.ng_wpc_p.synthesizer import SynthesisResult, SynthesizedClaim

#: Raw events let us check the actor vocabulary before filtering.
EXPERIENCE = {
    "src": "claude", "sid": "e2e:sess-1", "proj": "example", "type": "trajectory",
    "receivedAt": "2026-07-28T10:00:00Z",
    "events": [
        {"kind": "msg", "role": "user", "seq": 1, "ts": "2026-07-28T10:00:00Z",
         "text": "Fix the failing test in auth.py"},
        {"kind": "tool", "role": "tool", "tool_name": "Bash", "seq": 2,
         "ts": "2026-07-28T10:00:05Z",
         "text": "pytest auth_test.py failed: AssertionError: expiry compared in seconds, not ms"},
    ],
}


#: Only messages reach grounding. Use a single assistant report of the failure
#: so the actor is attested and each grounding verdict covers exactly one unit.
SINGLE = {**EXPERIENCE, "sid": "e2e:single",
          "events": [{"kind": "msg", "role": "assistant", "seq": 1,
                      "ts": "2026-07-28T10:00:05Z",
                      "text": "pytest auth_test.py failed: AssertionError: expiry compared in seconds, not ms"}]}


#: Faithful, and unpassable: "corrected" and "resolved" are the restatement PROMPT_V2 asks for
#: and neither word is in the source. This is the shape the gate cannot admit.
PARAPHRASE = "In auth_test.py, the agent corrected the expiry unit, which resolved the failure."
#: Same claim, restricted to vocabulary the source (plus the actor table) actually attests.
#: Verified attested against SINGLE's source plus the actor table — every content token has a
#: relative in the window. "ran" would NOT be (the source says "failed", never "ran"), which is
#: itself a fair illustration of how tight lexical attestation is on a real restatement.
ATTESTED = ("In auth_test.py, pytest failed with an AssertionError because the agent compared "
            "expiry in seconds, not ms.")



class _Restater:
    """A synthesizer that behaves like a REAL one: it restates. That is the whole point — a stub
    echoing verbatim text makes the grounding gate a tautology and hides every bug in it."""

    model = "qwen/qwen3.7-flash"

    def __init__(self, text):
        self.text = text

    def synthesize(self, unit, context=()):
        return SynthesisResult(claims=[SynthesizedClaim(
            text=self.text, cls="procedural", source_seqs=list(unit.seqs))])


# ------------------------------------------------------------------ the three gate regressions

def test_actor_vocabulary_comes_from_the_envelope_not_from_thin_air():
    """"agent" is attestable for a turn that HAS an assistant/tool event, and only then. PROMPT_V2
    mandates naming the agent; the source text never contains the word."""
    assert "agent" in _actor_vocabulary(EXPERIENCE["events"], "claude")
    assert "bash" in _actor_vocabulary(EXPERIENCE["events"], "claude")
    user_only = [{"kind": "msg", "role": "user", "seq": 1, "text": "hi"}]
    assert "agent" not in _actor_vocabulary(user_only, "example-chat")


def test_a_tool_result_alone_never_reaches_grounding():
    raw = {**EXPERIENCE, "events": [EXPERIENCE["events"][1]]}
    res = process_experience(raw, synthesizer=_Restater(ATTESTED), cfg=WpcConfig(model="stub"))
    assert not res.nodes and not res.rejected and not res.ungrounded


def test_the_agent_noun_no_longer_sinks_an_otherwise_faithful_claim():
    """A reference to the agent is grounded by an assistant event."""
    res = process_experience(SINGLE, synthesizer=_Restater(ATTESTED),
                             cfg=WpcConfig(model="stub"))
    assert res.nodes, f"still rejected: {[r.reason for r in res.rejected]}"
    assert "agent" in res.nodes[0]["text"]


@pytest.mark.parametrize("claim_word,source_word", [
    ("failure", "failed"), ("failures", "failed"), ("inspecting", "inspect"),
    ("comparisons", "compared"), ("execution", "executed"),
])
def test_derivational_variants_attest(claim_word, source_word):
    """`_stem_eq` used to be prefix-only, so "failure"/"failed" matched in neither direction."""
    assert grounding._stem_eq(claim_word, source_word), f"{claim_word} !~ {source_word}"


def test_a_known_stemmer_limit_is_recorded_not_pretended_away():
    """These terms have different stems even after suffix removal."""
    assert not grounding._stem_eq("resolution", "resolved")


def test_stemming_still_refuses_an_unrelated_word():
    """The loosening must not become "anything goes" — that would make the gate decorative."""
    assert not grounding._stem_eq("kubernetes", "failed")
    assert not grounding.is_grounded("the agent deployed kubernetes", source="pytest failed")


# ------------------------------------------------------------------ grounding modes

def _paraphrase_result(mode):
    return process_experience(SINGLE, synthesizer=_Restater(PARAPHRASE),
                              cfg=WpcConfig(model="stub", grounding=mode))


def test_enforce_still_discards():
    res = _paraphrase_result("enforce")
    assert not res.nodes
    assert [r.reason for r in res.rejected] == ["ungrounded"]
    assert len(res.ungrounded) == 1        # recorded either way


def test_record_keeps_the_claim_and_stamps_it():
    """A surviving claim MUST be distinguishable from an attested one, or "record" is just the
    gate switched off with extra steps."""
    assert WpcConfig().grounding == "record"
    res = _paraphrase_result("record")
    assert len(res.nodes) == 1
    assert not res.rejected
    assert len(res.ungrounded) == 1
    assert res.nodes[0]["frame"]["provenance"]["grounded"] is False


def test_record_does_not_stamp_a_claim_that_actually_passed():
    res = process_experience(SINGLE, synthesizer=_Restater(ATTESTED),
                             cfg=WpcConfig(model="stub", grounding="record"))
    assert res.nodes and not res.ungrounded
    assert "grounded" not in res.nodes[0]["frame"].get("provenance", {})


# ------------------------------------------------------------------ the whole chain

def test_experience_to_folded_engram():
    """Check that the engine forms topics from the extracted claims."""
    from dataclasses import asdict

    from cognition.ng_engine.application import run_job
    from cognition.ng_engine.embedders import DeterministicEmbedder
    from cognition.ng_engine.pipeline import NGConfig

    # A dozen related claims, not two: the engine needs enough neighbours to form a membrane at
    # all (k=3 by default), so a two-node corpus folds to nothing for reasons that have nothing to
    # do with the chain being broken. Grounding is "record" below, so claim WORDING is free here —
    # what is under test is that valid nodes reach the engine and come back as engrams.
    claims = [ATTESTED] + [
        f"In auth_test.py, the agent compared token expiry in seconds rather than milliseconds "
        f"on attempt {i}, which failed the AssertionError check."
        for i in range(1, 12)
    ]
    nodes = []
    for i, c in enumerate(claims):
        exp = {**SINGLE, "sid": f"e2e:sess-{i}"}
        res = process_experience(exp, synthesizer=_Restater(c),
                                 cfg=WpcConfig(model="stub", grounding="record"))
        assert res.nodes, "WPC produced no nodes — the chain is broken at stage 1"
        nodes.extend(res.nodes)

    emb = DeterministicEmbedder(64)
    for n in nodes:
        n["embedding"] = list(emb.embed(n["text"]))

    # The engine's real job contract — `exp_nodes`, not `nodes`, plus a cfg and an explicit
    # t_now. Getting this wrong returns a well-formed result with zero engrams, which is exactly
    # how a broken chain looks like a working one.
    cfg = NGConfig(evolve_skills_roles=False)
    out = run_job({"prev_snapshot": None, "exp_nodes": nodes, "activations": [],
                   "t_now": "2026-07-28T12:00:00Z", "cfg": asdict(cfg), "embedder": None})
    assert isinstance(out, dict) and out, "the engine folded nothing from valid WPC nodes"
    # The specific assertion the chain was missing: nodes went IN, so something must come OUT.
    engrams = out.get("engrams") or out.get("memories") or []
    assert engrams, f"no engrams from {len(nodes)} nodes; run_job returned keys {sorted(out)}"
