"""Retrieve an evidence envelope and optionally answer a query with it."""
from .llm_answerer import (DEFAULT_MODEL, RENDERER_VERSION, Delta, LlmAnswerer, StreamEvent,
                           Thinking, answer_prompt_budget, render_messages, render_messages_v4,
                           resolve_answerer)
from .budget import (BudgetUnavailable, answer_input_budget, context_budget_tokens,
                     estimate_tokens)
from .evidence import EvidenceBudget, EvidenceOverBudget, bound_envelope
from .embedder import (Embedder, fingerprints_match, resolve_embedder,
                       resolve_embedder_with_fingerprint)
from .envelope import ContextEnvelope, EngramFields, ExperienceNodeFields, build_context_envelope
from .kernel import (POLICY_ALPHA, AlphaBlendedSimilarityKernel, SimilarityKernel,
                     best_match, engram_centroids, policy_kernel)
from .hybrid import HybridCandidates, fuse, tokenize
from .constraint_search import ConstraintCandidates, QueryAnalysis
from .processor import (CONSTRAINT, ENGRAM, HYBRID, POOL, RETRIEVALS, Answerer, EmptyQuery,
                        EmptyScope, EngramInducedQueryProcessor, EngramVanished, NoMatch)
from .recall_content import (CONTENT_NAMES, CONTENT_V2, CONTENT_V3, CONTENT_VERSIONS,
                             DEFAULT_CONTENT_VERSION, MAX_CONTENT_CLAIMS, ContentNames,
                             content_blocks, content_meta, content_names, context_budget)
from .search import (BLEND_FIELD, NO_MATCH, CandidateSearch,
                     DimensionMismatch, InProcessSearch, KernelSearch, Match, blend_matrix,
                     blended_vector, resolve_search)
from .stores import (
    EngramProjectionReader,
    ExperienceNodeReader,
    active_experience_nodes,
)


def __dir__():
    return sorted(__all__)


__all__ = [
    "Embedder", "resolve_embedder", "resolve_embedder_with_fingerprint", "fingerprints_match",
    "SimilarityKernel", "AlphaBlendedSimilarityKernel", "engram_centroids", "best_match",
    "POLICY_ALPHA", "policy_kernel",
    "ExperienceNodeReader", "EngramProjectionReader",
    "active_experience_nodes",
    "ContextEnvelope", "EngramFields", "ExperienceNodeFields", "build_context_envelope",
    "CandidateSearch", "InProcessSearch", "KernelSearch",
    "Match", "NO_MATCH", "DimensionMismatch",
    "resolve_search", "blended_vector", "blend_matrix", "BLEND_FIELD",
    "Answerer", "EngramInducedQueryProcessor", "ENGRAM", "HYBRID", "POOL", "CONSTRAINT",
    "RETRIEVALS", "HybridCandidates", "fuse", "tokenize", "ConstraintCandidates", "QueryAnalysis",
    "content_blocks", "content_meta", "content_names", "ContentNames", "CONTENT_NAMES",
    "CONTENT_V2", "CONTENT_V3", "CONTENT_VERSIONS", "DEFAULT_CONTENT_VERSION",
    "MAX_CONTENT_CLAIMS", "context_budget",
    "NoMatch", "EmptyQuery", "EmptyScope", "EngramVanished",
    "LlmAnswerer", "resolve_answerer", "render_messages", "render_messages_v4",
    "Thinking", "Delta", "StreamEvent",
    "RENDERER_VERSION", "DEFAULT_MODEL", "answer_prompt_budget",
    "EvidenceBudget", "EvidenceOverBudget", "bound_envelope",
    "BudgetUnavailable", "answer_input_budget", "context_budget_tokens", "estimate_tokens",
]
