"""Pure tests for the validation gate: contract errors + grounding reject; the
WPC lint only warns. No segmentation/synthesis involved -- these operate directly on
already-built ExpNode dicts rather than on segmented units."""
import json
from pathlib import Path

import pytest

from cognition.ng_wpc_p.validate import validate_nodes

#: Deliberately generous so every non-fabrication test claim below is a strict subset of its
#: vocabulary (case-insensitive) -- grounding is the gate under test in only ONE test here
#: (`test_fabricated_content_is_rejected_by_the_grounding_check`); every other test exercises a
#: specific contract check or lint rule and must not incidentally trip the grounding reject.
SOURCE = ("The team ran the migration alembic upgrade head against the staging database "
         "yesterday it finally succeeded here after retrying twice this migration ran fine "
         "again and this is a semantic claim about running the migration")

_NORMALIZED_CASES = json.loads(
    (Path(__file__).parent / "fixtures" / "normalized_tool_results.json").read_text()
)["cases"]


def _node(**overrides):
    node = {
        "node_id": "claude-code:sess-1:10-10#0",
        "text": ("The team ran the migration alembic upgrade head against the staging "
                 "database and it succeeded."),
        "timestamp": "2026-07-16T09:00:00Z",
        "members": [],
        "frame": {
            "class": "procedural",
            "provenance": {"processor": "at-wpc-p", "prompt_version": "v1", "model": "stub",
                          "source_seqs": [10], "fallback": None},
        },
        "metadata": {"src": "claude-code", "sid": "sess-1"},
    }
    node.update(overrides)
    return node


def _sources(*nodes):
    return {n["node_id"]: SOURCE for n in nodes}


def test_a_well_formed_grounded_claim_is_accepted_with_no_warnings():
    node = _node()
    report = validate_nodes([node], source_texts=_sources(node))
    assert report.accepted == [node]
    assert report.rejected == []
    assert report.warnings == []


@pytest.mark.parametrize("grounding", ["record", "enforce"])
def test_json_tool_result_claim_is_grounded(grounding):
    node = _node(text="The Build docs workflow on the main branch completed with conclusion failure.")
    source = ('[tool_result] {"workflowName":"Build docs","headBranch":"main",'
              '"status":"completed","conclusion":"failure"}')
    report = validate_nodes([node], source_texts={node["node_id"]: source}, grounding=grounding)
    assert report.accepted == [node]
    assert report.rejected == []
    assert report.ungrounded == []
    assert report.warnings == []
    assert "grounded" not in node["frame"]["provenance"]


@pytest.mark.parametrize("grounding", ["record", "enforce"])
def test_json_tool_result_keeps_fabrication_verdict(grounding):
    node = _node(text="The fetched Build docs workflow on the main branch completed with failure.")
    source = ('[tool_result] {"workflowName":"Build docs","headBranch":"main",'
              '"status":"completed","conclusion":"failure"}')
    report = validate_nodes([node], source_texts={node["node_id"]: source}, grounding=grounding)
    assert len(report.ungrounded) == 1
    if grounding == "record":
        assert report.accepted == [node]
        assert report.rejected == []
        assert node["frame"]["provenance"]["grounded"] is False
    else:
        assert report.accepted == []
        assert report.rejected[0].reason == "ungrounded"


@pytest.mark.parametrize("case", _NORMALIZED_CASES, ids=lambda case: case["normalizer"])
@pytest.mark.parametrize("grounding", ["record", "enforce"])
def test_plugin_normalized_tool_result_grounds_claim(case, grounding):
    node = _node(text=case["claim"])
    node["frame"]["provenance"]["source_seqs"] = [case["event"]["seq"]]
    report = validate_nodes([node], source_texts={node["node_id"]: case["event"]["text"]},
                            grounding=grounding)
    assert report.accepted == [node]
    assert report.rejected == []
    assert report.ungrounded == []
    assert report.warnings == []
    assert "grounded" not in node["frame"]["provenance"]


@pytest.mark.parametrize("case", _NORMALIZED_CASES, ids=lambda case: case["normalizer"])
@pytest.mark.parametrize("grounding", ["record", "enforce"])
def test_plugin_normalized_tool_result_does_not_attest_fetched(case, grounding):
    node = _node(text=case["claim"].replace("The ", "The fetched ", 1))
    report = validate_nodes([node], source_texts={node["node_id"]: case["event"]["text"]},
                            grounding=grounding)
    assert len(report.ungrounded) == 1
    if grounding == "record":
        assert report.accepted == [node]
        assert node["frame"]["provenance"]["grounded"] is False
    else:
        assert report.accepted == []
        assert report.rejected[0].reason == "ungrounded"


def test_missing_node_id_is_rejected():
    node = _node(node_id="")
    report = validate_nodes([node], source_texts={})
    assert report.accepted == []
    assert len(report.rejected) == 1
    assert "node_id" in report.rejected[0].reason


def test_missing_text_is_rejected():
    node = _node(text="   ")
    report = validate_nodes([node], source_texts=_sources(node))
    assert report.accepted == []
    assert "text" in report.rejected[0].reason


@pytest.mark.parametrize("text", ["dropped_as_noise: [23]}", "dropped_as_noise: []}],",
                                  '"source_seqs": [4, 5]}', "[source {\"seq\": 4, \"role\": \"tool\"}]"])
def test_a_fragment_of_the_reply_format_is_rejected(text):
    node = _node(text=text)
    report = validate_nodes([node], source_texts=_sources(node))
    assert report.accepted == []
    assert report.rejected[0].reason == "text is a fragment of the reply format"


def test_a_claim_about_the_reply_format_stands():
    node = _node(text="The user asks for the claims and dropped_as_noise keys in the reply.")
    source = "The user asks for the claims and dropped_as_noise keys in the reply."
    report = validate_nodes([node], source_texts={node["node_id"]: source})
    assert report.accepted == [node]


def test_unparseable_timestamp_is_rejected():
    node = _node(timestamp="not-a-date")
    report = validate_nodes([node], source_texts=_sources(node))
    assert report.accepted == []
    assert "timestamp" in report.rejected[0].reason


def test_class_outside_taxonomy_is_rejected():
    node = _node()
    node["frame"]["class"] = "vibes"
    report = validate_nodes([node], source_texts=_sources(node))
    assert report.accepted == []
    assert "class" in report.rejected[0].reason


def test_a_node_written_before_eng_514_still_validates():
    node = _node()
    node["frame"]["class_posterior"] = {"semantic": 0.0, "procedural": 1.0, "episodic": 0.0,
                                        "prospective": 0.0}
    node["frame"]["provenance"]["atc_prior"] = "semantic"
    report = validate_nodes([node], source_texts=_sources(node))
    assert report.rejected == []
    assert [n["node_id"] for n in report.accepted] == [node["node_id"]]


def test_empty_source_seqs_is_rejected_as_the_anti_fabrication_invariant():
    node = _node()
    node["frame"]["provenance"]["source_seqs"] = []
    report = validate_nodes([node], source_texts=_sources(node))
    assert report.accepted == []
    assert "source_seqs" in report.rejected[0].reason


def test_missing_provenance_is_rejected():
    node = _node()
    del node["frame"]["provenance"]
    report = validate_nodes([node], source_texts=_sources(node))
    assert report.accepted == []
    assert "provenance" in report.rejected[0].reason


def test_fabricated_content_is_rejected_by_the_grounding_check():
    node = _node(text="The migration was reviewed and approved by the entire engineering team.")
    report = validate_nodes([node], source_texts=_sources(node))
    assert report.accepted == []
    assert report.rejected[0].reason == "ungrounded"


def test_a_referent_resolved_from_context_is_grounded_not_rejected():
    """The WPC-2 / grounding tension: WPC-2 REQUIRES naming every subject explicitly, but a
    referent the unit left elliptical ("the file") can only be named by consulting context. A
    unit-only attestation window would reject exactly the claims WPC-2 asks for -- so the window
    is the unit UNION the context the synthesizer was allowed to consult."""
    node = _node(text="The team ran the migration alembic upgrade head against auth.py "
                      "and it succeeded.")
    elliptical_unit = "The team ran the migration alembic upgrade head against it and it succeeded"

    strict = validate_nodes([node], source_texts={node["node_id"]: elliptical_unit})
    assert strict.rejected[0].reason == "ungrounded"      # "auth.py" is nowhere in the unit

    widened = validate_nodes([node], source_texts={node["node_id"]: elliptical_unit},
                             context_texts={node["node_id"]: ["Read auth.py (120 lines)"]})
    assert widened.accepted == [node]                     # resolved from context, attested there


def test_context_does_not_license_fabrication_outside_the_window():
    """The window is still a window: widening it admits what the synthesizer SAW, never
    everything. A token in neither the unit nor the context is still rejected."""
    node = _node(text="The team ran the migration alembic upgrade head against auth.py "
                      "and it succeeded.")
    report = validate_nodes([node],
                            source_texts={node["node_id"]: "The team ran it and it succeeded"},
                            context_texts={node["node_id"]: ["unrelated context about billing"]})
    assert report.accepted == []
    assert report.rejected[0].reason == "ungrounded"


def test_missing_source_text_registration_is_rejected():
    node = _node()
    report = validate_nodes([node], source_texts={})   # node_id not registered at all
    assert report.accepted == []
    assert "source text" in report.rejected[0].reason


def test_duplicate_node_id_within_a_batch_is_rejected_on_the_second_occurrence():
    node = _node()
    report = validate_nodes([node, dict(node)], source_texts=_sources(node))
    assert len(report.accepted) == 1
    assert len(report.rejected) == 1
    assert "duplicate" in report.rejected[0].reason


def test_pronoun_initial_text_warns_but_is_still_accepted():
    node = _node(text="It succeeded here after retrying the migration alembic upgrade head twice.")
    report = validate_nodes([node], source_texts=_sources(node))
    assert report.accepted == [node]
    assert any("pronoun" in w.message for w in report.warnings)


def test_unresolved_deixis_warns():
    node = _node(text="Yesterday the migration alembic upgrade head finally succeeded here.")
    report = validate_nodes([node], source_texts=_sources(node))
    assert report.accepted == [node]
    assert any("deixis" in w.message for w in report.warnings)


def test_short_fragment_warns():
    node = _node(text="Migration ran fine.")
    report = validate_nodes([node], source_texts=_sources(node))
    assert report.accepted == [node]
    assert any("fragment" in w.message for w in report.warnings)


def test_class_token_leak_into_text_warns():
    node = _node(text="This is a semantic claim about running the migration alembic upgrade head.")
    report = validate_nodes([node], source_texts=_sources(node))
    assert report.accepted == [node]
    assert any("class token" in w.message for w in report.warnings)


def test_duplicate_text_across_the_batch_warns_on_the_second_occurrence():
    node_a = _node(node_id="claude-code:sess-1:10-10#0")
    node_b = _node(node_id="claude-code:sess-1:11-11#0")
    sources = _sources(node_a, node_b)
    report = validate_nodes([node_a, node_b], source_texts=sources)
    assert len(report.accepted) == 2
    assert any("duplicates node" in w.message for w in report.warnings)
