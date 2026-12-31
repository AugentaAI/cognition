"""Whole-document planning shares its input budget with estimates and cache identity."""
import pytest

from cognition.ng_wpc_p import WpcConfig
from cognition.ng_wpc_p.document import DocumentOptions, estimate_document, process_document
from cognition.ng_wpc_p.document.artifacts import document_content_key
from cognition.ng_wpc_p.document.segment import segment_text
from cognition.ng_wpc_p.synthesizer import SynthesisResult, SynthesizedClaim

AT = "2026-11-04T12:00:00Z"


def text():
    return "\n\n".join(f"Service service-{i:03d} has a maximum request payload of {1048576 + i * 101} bytes."
                       for i in range(40))


def experience():
    return {"src": "service", "sid": "whole-doc", "type": "doc", "receivedAt": AT,
            "routing": {"orgId": "org", "workspaceId": "ws"},
            "data": {"documentId": "policy", "text": text(), "ts": AT}}


def test_a_fitting_document_keeps_its_original_paragraphs_and_pages_in_one_input():
    pages = [text(), "The final page records that service-final retains logs for 47 days."]
    paragraphs, units = segment_text("\n".join(pages), pages=pages, chunk_chars=100,
                                     whole_input_tokens=20000, ts=AT)
    assert len(units) == 1 and len(paragraphs) == 41
    assert [p.page for p in paragraphs] == [1] * 40 + [2]
    assert [event["seq"] for event in units[0].events] == list(range(1, 42))
    assert "\n\n".join(p.text for p in paragraphs) == "\n\n".join(pages)


def test_a_document_over_the_whole_input_budget_uses_the_existing_chunks():
    legacy = segment_text(text(), chunk_chars=100, ts=AT)
    from cognition.ng_wpc_p.document.render import render_document_messages
    from cognition.ng_wpc_p.input_budget import prompt_token_bound
    budget = max(prompt_token_bound(render_document_messages(unit, (), "doc-v7"), unit.seqs)
                 for unit in legacy[1])
    bounded = segment_text(text(), chunk_chars=100, ts=AT, whole_input_tokens=budget)
    assert bounded == legacy and len(bounded[1]) > 1


def test_an_impossible_document_budget_is_rejected_instead_of_ignored():
    with pytest.raises(ValueError, match="cannot accommodate"):
        segment_text("A useful fact.", ts=AT, whole_input_tokens=100)


@pytest.mark.parametrize("budget,expected", [(0, 40), (20000, 1)])
def test_estimate_and_processing_use_the_same_whole_document_plan(budget, expected):
    class Counting:
        calls = 0
        def synthesize(self, unit, context):
            self.calls += 1
            return SynthesisResult(claims=[SynthesizedClaim(unit.events[0]["text"], "semantic", [unit.seqs[0]])])

    exp, synth = experience(), Counting()
    estimate = estimate_document(exp["data"], org="org", workspace="ws", document_blobs=None,
                                 chunk_chars=100, whole_input_tokens=budget)
    result = process_document(exp, synthesizer=synth, cfg=WpcConfig(prompt_version="doc-v5"),
                               options=DocumentOptions(chunk_chars=100, whole_input_tokens=budget))
    assert estimate.calls == synth.calls == result.document.chunks == expected


def test_whole_input_policy_cannot_reuse_a_chunked_document_artifact():
    common = dict(prompt_version="doc-v5", model="model", chunk_chars=3000)
    legacy = document_content_key(experience(), **common)
    whole = document_content_key(experience(), whole_input_tokens=20000, **common)
    different = document_content_key(experience(), whole_input_tokens=30000, **common)
    assert len({legacy, whole, different}) == 3
