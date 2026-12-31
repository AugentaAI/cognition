"""The pre-processing estimate: what an uploader sees before they commit to the spend.

`calls` must be the number of model calls processing will make -- not a guess -- so the central
test runs both on the same document and compares. The rest pins that the estimate reads bytes the
way processing does: by reference, verified, inside the caller's own Workspace.
"""
import hashlib

import pytest

from cognition.ng_wpc_p import WpcConfig
from cognition.ng_wpc_p.document import (DocumentOptions, DocumentSourceUnavailable,
                                         LocalDocumentBlobs, document_object_key,
                                         estimate_document, process_document)
from cognition.ng_wpc_p.document.estimate import CHARS_PER_TOKEN, ESTIMATOR_VERSION
from cognition.ng_wpc_p.prompts import DEFAULT_DOCUMENT_PROMPT_VERSION, get_prompt
from cognition.ng_wpc_p.synthesizer import SynthesisResult, SynthesizedClaim

ORG, WORKSPACE = "org_1", "ws_1"


def _text(paragraphs):
    return "\n\n".join(f"Paragraph {i} records that library {i} lends books once the "
                       "borrower shows a library card." for i in range(paragraphs))


def _stored(tmp_path, body: bytes, *, workspace=WORKSPACE):
    sha = hashlib.sha256(body).hexdigest()
    path = tmp_path / document_object_key(ORG, workspace, sha)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return sha, LocalDocumentBlobs(tmp_path)


def _data(sha, size, filename="runbook.md", media="text/markdown"):
    return {"kind": "upload", "documentId": f"upload:user_9:{filename}", "filename": filename,
            "mediaType": media, "size": size, "sha256": sha, "revision": sha,
            "capturedAt": "2026-10-07T10:00:00.000Z", "object": {"sha256": sha, "size": size}}


class _Counting:
    backend, granularity, model, prompt_version = "fake", "chunk", "fake", "doc-v2"

    def __init__(self):
        self.calls = 0

    def synthesize(self, unit, context=()):
        self.calls += 1
        return SynthesisResult(claims=[SynthesizedClaim(text=f"{unit.joined_text()} holds.",
                                                        cls="semantic", source_seqs=list(unit.seqs))])


@pytest.mark.parametrize("paragraphs,chunk_chars", [(3, 6000), (40, 500), (200, 1200)])
def test_calls_are_exactly_the_model_calls_processing_makes(tmp_path, paragraphs, chunk_chars):
    body = _text(paragraphs).encode()
    sha, blobs = _stored(tmp_path, body)
    estimate = estimate_document(_data(sha, len(body)), org=ORG, workspace=WORKSPACE,
                                 document_blobs=blobs, chunk_chars=chunk_chars)
    synth = _Counting()
    experience = {"v": 2, "receivedAt": "2026-10-07T10:00:00.000Z", "connectorId": "c",
                  "connectorRevision": 1, "org": ORG, "workspace": WORKSPACE,
                  "routing": {"orgId": ORG, "workspaceId": WORKSPACE, "connectorId": "c"},
                  "src": "service", "sid": "upload-x", "proj": "", "type": "doc",
                  "data": _data(sha, len(body))}
    process_document(experience, synthesizer=synth,
                     cfg=WpcConfig(prompt_version="doc-v2", model="fake", processor_name="doc-wpc-p"),
                     options=DocumentOptions(chunk_chars=chunk_chars), document_blobs=blobs)
    assert estimate.decode == "ok" and estimate.calls == synth.calls
    assert estimate.paragraphs >= paragraphs and estimate.characters > 0


def test_a_short_document_is_one_call_in_the_estimate_and_in_processing(tmp_path):
    """With the single-call rule on, the estimate and processing both keep a document
    that fits one call in one call; at 3,000-character chunks alone it would be two."""
    body = "\n\n".join(f"Section {i}: " + "the retention rule applies. " * 18 for i in range(8)).encode()
    assert 3000 < len(body) <= 6000
    sha, blobs = _stored(tmp_path, body)
    for single, expected in ((6000, 1), (0, 2)):
        estimate = estimate_document(_data(sha, len(body)), org=ORG, workspace=WORKSPACE,
                                     document_blobs=blobs, chunk_chars=3000, single_call_chars=single)
        synth = _Counting()
        experience = {"v": 2, "receivedAt": "2026-10-07T10:00:00.000Z", "connectorId": "c",
                      "connectorRevision": 1, "org": ORG, "workspace": WORKSPACE,
                      "routing": {"orgId": ORG, "workspaceId": WORKSPACE, "connectorId": "c"},
                      "src": "service", "sid": "upload-x", "proj": "", "type": "doc",
                      "data": _data(sha, len(body))}
        process_document(experience, synthesizer=synth,
                         cfg=WpcConfig(prompt_version="doc-v2", model="fake", processor_name="doc-wpc-p"),
                         options=DocumentOptions(chunk_chars=3000, single_call_chars=single),
                         document_blobs=blobs)
        assert estimate.calls == synth.calls == expected


def test_every_call_pays_for_the_system_prompt(tmp_path):
    """The prompt rides on every call and is about half of each one's input; an estimate from
    the file's size alone would miss exactly that."""
    body = _text(200).encode()
    sha, blobs = _stored(tmp_path, body)
    estimate = estimate_document(_data(sha, len(body)), org=ORG, workspace=WORKSPACE,
                                 document_blobs=blobs, chunk_chars=1200)
    prompt_tokens = len(get_prompt(DEFAULT_DOCUMENT_PROMPT_VERSION)) / CHARS_PER_TOKEN
    assert estimate.input_tokens > estimate.calls * prompt_tokens
    assert estimate.input_tokens > (estimate.characters / CHARS_PER_TOKEN) + estimate.calls * prompt_tokens * 0.99
    out = estimate.as_dict()
    assert out["estimator"] == ESTIMATOR_VERSION and out["tokens"]["total"] == \
        estimate.input_tokens + estimate.output_tokens and estimate.output_tokens > 0


def test_an_unlimited_output_ceiling_is_not_a_ceiling_of_zero(tmp_path):
    body = _text(5).encode()
    sha, blobs = _stored(tmp_path, body)
    estimate = estimate_document(_data(sha, len(body)), org=ORG, workspace=WORKSPACE,
                                 document_blobs=blobs, max_tokens=0)
    assert estimate.output_tokens > 0


def test_a_reference_outside_the_callers_workspace_is_unreadable(tmp_path):
    body = _text(3).encode()
    sha, blobs = _stored(tmp_path, body, workspace="ws_other")
    estimate = estimate_document(_data(sha, len(body)), org=ORG, workspace=WORKSPACE,
                                 document_blobs=blobs)
    assert estimate.decode == "unreadable" and estimate.calls == 0
    assert estimate.as_dict()["tokens"] == {"input": 0, "output": 0, "total": 0}


def test_bytes_that_disagree_with_the_reference_are_unreadable(tmp_path):
    body = _text(3).encode()
    sha, blobs = _stored(tmp_path, body)
    estimate = estimate_document(_data(sha, len(body) + 1), org=ORG, workspace=WORKSPACE,
                                 document_blobs=blobs)
    assert estimate.decode == "unreadable" and "bytes" in estimate.detail


def test_an_unsupported_file_says_so_before_anyone_pays(tmp_path):
    body = b"PK\x03\x04 not really a spreadsheet"
    sha, blobs = _stored(tmp_path, body)
    estimate = estimate_document(_data(sha, len(body), filename="sheet.xlsx",
                                       media="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
                                 org=ORG, workspace=WORKSPACE, document_blobs=blobs)
    assert estimate.decode == "unsupported_format" and estimate.calls == 0


def test_a_store_that_cannot_be_asked_is_not_a_verdict(tmp_path):
    body = _text(3).encode()
    sha = hashlib.sha256(body).hexdigest()
    with pytest.raises(DocumentSourceUnavailable):
        estimate_document(_data(sha, len(body)), org=ORG, workspace=WORKSPACE, document_blobs=None)
