"""Extract single-topic, self-contained claims from agent trajectories and documents.

Use process_experience for turns or document.process_document for documents.
Both paths validate claims and their citations. IdentitySynthesizer works offline.
LlmSynthesizer and OllamaSynthesizer implement the same interface for chat models."""
from __future__ import annotations

from .llm_synthesizer import LlmSynthesizer, resolve_synthesizer
from .model_io import render_messages
from .ollama_synthesizer import OllamaSynthesizer, resolve_ollama_synthesizer
from .artifacts import (DEFAULT_ARTIFACT_CONTAINER, ArtifactStore, ObjectArtifactStore,
                        LocalArtifactStore, content_key, experience_seq_range,
                        resolve_artifact_container)
from .core import (ATTRIBUTION_KEYS, WpcConfig, WpcResult, experience_to_wpc_expnodes,
                   mark_as_fallback, process_experience, unit_id_prefix)
from .document import (DocumentInfo, DocumentOptions, DocumentResult, document_key,
                       document_prefix, process_document, render_document_messages)
from .keys import (experience_workspace_prefix, scope_workspace_prefix, seg,
                   workspace_prefix)
from .envelope import (DEFAULT_WORKSPACE, DOCUMENT_TYPES, SUPPORTED_VERSION, TRAJECTORY_TYPE,
                       document_writer, is_document_type, scope_of,
                       validate_document_experience, validate_experience)
from .segment import ClaimUnit, derive_terminal_state, segment_events
from .synthesizer import (SYNTHESIS_CODES, IdentitySynthesizer, Synthesizer, SynthesisError,
                          SynthesisResult, SynthesizedClaim, unit_frame)
from .validate import CLASSES, LintWarning, Rejection, ValidationReport, validate_nodes
from .parallel import SynthesisCancelled
from .conversation import (CONVERSATION_WINDOWS_VERSION, ConversationWindow,
                           conversation_cache_granularity, conversation_windows, render_window_text)
from .source_filter import SOURCE_FILTER_VERSION, extraction_events, extraction_sources

__all__ = [
    "LlmSynthesizer",
    "render_messages",
    "resolve_synthesizer",
    "ArtifactStore",
    "LocalArtifactStore",
    "ObjectArtifactStore",
    "OllamaSynthesizer",
    "resolve_ollama_synthesizer",
    "DEFAULT_ARTIFACT_CONTAINER",
    "resolve_artifact_container",
    "content_key",
    "experience_seq_range",
    "experience_workspace_prefix",
    "scope_workspace_prefix",
    "seg",
    "workspace_prefix",
    "ATTRIBUTION_KEYS",
    "WpcConfig",
    "WpcResult",
    "experience_to_wpc_expnodes",
    "mark_as_fallback",
    "process_experience",
    "unit_id_prefix",
    "DEFAULT_WORKSPACE",
    "DOCUMENT_TYPES",
    "SUPPORTED_VERSION",
    "TRAJECTORY_TYPE",
    "document_writer",
    "is_document_type",
    "scope_of",
    "validate_document_experience",
    "validate_experience",
    "DocumentInfo",
    "DocumentOptions",
    "DocumentResult",
    "document_key",
    "document_prefix",
    "process_document",
    "render_document_messages",
    "ClaimUnit",
    "derive_terminal_state",
    "segment_events",
    "IdentitySynthesizer",
    "Synthesizer",
    "SynthesisError",
    "SYNTHESIS_CODES",
    "SynthesisResult",
    "SynthesizedClaim",
    "unit_frame",
    "CLASSES",
    "LintWarning",
    "Rejection",
    "ValidationReport",
    "validate_nodes",
    "SynthesisCancelled",
    "CONVERSATION_WINDOWS_VERSION",
    "conversation_cache_granularity",
    "ConversationWindow",
    "conversation_windows",
    "render_window_text",
    "SOURCE_FILTER_VERSION",
    "extraction_events",
    "extraction_sources",
]
