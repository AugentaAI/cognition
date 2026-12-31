"""The documented inline title reaches the model without changing identity or decoding."""
import json

import pytest

from cognition.ng_wpc_p import LlmSynthesizer
from cognition.ng_wpc_p.artifacts import LocalArtifactStore
from cognition.ng_wpc_p.document import process_document
from cognition.ng_wpc_p.document import artifacts, payload as payload_module
from cognition.ng_wpc_p.document.decode import decode_document
from cognition.ng_wpc_p.document.payload import document_key, read_document_payload
from test_document_core import CFG, _ClaimsPerChunk, experience


def test_inline_title_names_model_evidence_without_becoming_a_decoder_or_identity():
    data = {"documentId": "opaque-123", "title": "  Deployment policy.pdf  ",
            "text": "Merging to main deploys checkout to dev."}
    payload = read_document_payload(data)
    decoded = decode_document(payload)
    assert decoded.ok and decoded.format == "text" and decoded.text == data["text"]
    assert payload.filename is None and payload.path is None
    assert document_key(data) == "opaque-123"
    seen = []
    def post(url, body, headers, timeout):
        seen.append(body["messages"][1]["content"])
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
            "claims": [{"text": data["text"], "class": "semantic", "source_seqs": [1]}],
            "dropped_as_noise": []})}}]}
    synth = LlmSynthesizer(endpoint="https://model.invalid/v1", api_key="offline", model=CFG.model,
                           granularity="chunk", prompt_version=CFG.prompt_version,
                           _post=post, retries=0, parse_retries=0)
    result = process_document(experience(data), synthesizer=synth, cfg=CFG)
    assert len(result.nodes) == 1
    assert seen[0].startswith("[document] Deployment policy.pdf\n")
    assert data["text"] in seen[0] and "opaque-123" not in seen[0]


@pytest.mark.parametrize("title", [None, "", "   ", 17, {}, []])
def test_missing_or_non_text_titles_preserve_the_existing_identity_fallback(title):
    payload = read_document_payload({"documentId": "opaque-123", "title": title, "text": "x"})
    assert payload.display_name is None


@pytest.mark.parametrize("metadata,expected", [
    ({"path": "handbook/deploy.md"}, "handbook/deploy.md"),
    ({"sourcePath": "notes/deploy.mdc"}, "notes/deploy.mdc"),
    ({"filename": "deploy.md"}, "deploy.md"),
])
def test_existing_file_names_keep_precedence_over_inline_titles(metadata, expected):
    payload = read_document_payload({**metadata, "title": "Deployment policy", "text": "x"})
    assert payload.display_name == expected


def test_a_pre_title_cached_document_is_recomputed_then_replayed(tmp_path, monkeypatch):
    raw = experience({"documentId": "opaque-123", "title": "Deployment policy",
                      "text": "Merging to main deploys checkout to dev."})
    cache = LocalArtifactStore(tmp_path)
    with monkeypatch.context() as legacy:
        legacy.setattr(artifacts, "DOC_RENDER_VERSION", "r1")
        legacy.setattr(payload_module, "_display_name", lambda data, path, filename: path or filename)
        old = process_document(raw, synthesizer=_ClaimsPerChunk(1), cfg=CFG, artifact_store=cache)
    synth = _ClaimsPerChunk(1)
    current = process_document(raw, synthesizer=synth, cfg=CFG, artifact_store=cache)
    assert not current.from_cache and synth.calls == 1
    assert [n["node_id"] for n in current.nodes] == [n["node_id"] for n in old.nodes]
    replay = process_document(raw, synthesizer=synth, cfg=CFG, artifact_store=cache)
    assert replay.from_cache and replay.nodes == current.nodes and synth.calls == 1
