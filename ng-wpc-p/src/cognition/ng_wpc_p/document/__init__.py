"""The DOCUMENT path of AT-WPC-P: a landed `type: "doc"|"document"` Experience read
out of the raw `data` channel, decoded, split into paragraphs, packed into chunks, and
synthesized into the same WPC claims a turn produces.

    payload.py   what shape the producer shipped, and what to call the document
    source.py    an uploaded document's bytes, fetched by reference and verified
    identity.py  which document, revision and part it is, and the ids it owns
    decode.py    which format it is, and its text (plain text, config, PDF, DOCX, PPTX, EML, HTML)
    segment.py   paragraphs (the integer `seq` everything downstream reads) and chunks
    render.py    one chunk as the `[para N]` lines `prompts.doc-v1` describes
    artifacts.py two caches: the whole document, and each chunk (the retry-resume one)
    core.py      the orchestration, and the one-prefix supersession contract

Everything that is about CLAIM FORM rather than about turns is reused unchanged from the
trajectory path: `validate.validate_nodes`, `grounding`, `bounds`, the `Synthesizer` protocol,
and `core.assemble_node`. That is the point of the split -- a document node differs from a turn
node in its id, its modality and its provenance, and in nothing else.
"""
from __future__ import annotations

from .artifacts import (DOC_IDENTITY_VERSION, chunk_artifact_name, chunk_content_key,
                        document_artifact_name, document_content_key)
from .core import (DECODE_DELETED, DocumentInfo, DocumentOptions, DocumentResult,
                   build_document_node, document_info, document_timestamp,
                   process_document)
from .identity import DocumentIdentity, document_identity, document_prefix
from .decode import (DECODERS, DOC_FORMATS_VERSION, DecodedDocument, decode_document,
                     sniff_format)
from .payload import DocumentPayload, document_key, read_document_payload, sanitize_key
from .render import DOC_RENDER_VERSION, render_document_messages, render_document_text
from .estimate import ESTIMATOR_VERSION, DocumentEstimate, estimate_document
from .source import (DocumentBlobs, DocumentSourceUnavailable, LocalDocumentBlobs,
                     ObjectDocumentBlobs, document_object_key, document_reference,
                     read_reference)
from .segment import (DEFAULT_CHUNK_CHARS, DEFAULT_CONCURRENCY, SINGLE_CALL_CHARS,
                      DOC_SEGMENTATION_VERSION, Paragraph, normalize_text,
                      pack_chunks, segment_text, split_oversized, split_paragraphs)

__all__ = [
    "DECODE_DELETED", "DOC_IDENTITY_VERSION", "DocumentIdentity", "document_identity",
    "document_info", "DocumentEstimate", "ESTIMATOR_VERSION", "estimate_document",
    "DECODERS", "DEFAULT_CHUNK_CHARS", "DEFAULT_CONCURRENCY", "SINGLE_CALL_CHARS",
    "DOC_FORMATS_VERSION", "DOC_RENDER_VERSION", "DOC_SEGMENTATION_VERSION", "DecodedDocument",
    "DocumentBlobs", "DocumentInfo", "DocumentOptions", "DocumentPayload", "DocumentResult",
    "DocumentSourceUnavailable", "LocalDocumentBlobs", "ObjectDocumentBlobs", "Paragraph",
    "document_object_key", "document_reference", "read_reference",
    "build_document_node", "chunk_artifact_name", "chunk_content_key",
    "decode_document", "document_artifact_name", "document_content_key",
    "document_key", "document_prefix", "document_timestamp",
    "normalize_text", "pack_chunks", "process_document", "read_document_payload",
    "render_document_messages", "render_document_text", "sanitize_key", "sniff_format",
    "segment_text", "split_oversized", "split_paragraphs",
]
