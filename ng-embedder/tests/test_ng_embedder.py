"""Exercise the lexical encoder and check the optional dependency error without downloading weights."""
import builtins
import sys

import numpy as np
import pytest

from cognition.ng_embedder import SentenceTransformerEmbedder, TfidfEmbedder

CORPUS = [
    "Ran git commit on the feature branch",
    "Deployed the container app locally",
    "Fixed the failing pytest suite in the engine",
    "Planted rosemary in the garden",
]


# --- TfidfEmbedder: the .embed contract --------------------------------------

def test_embed_returns_unit_vector():
    emb = TfidfEmbedder(CORPUS)
    v = emb.embed("git commit on a branch")
    assert v is not None
    assert v.dtype == np.float64
    assert np.isclose(float(np.linalg.norm(v)), 1.0)


def test_empty_and_oov_text_return_none():
    emb = TfidfEmbedder(CORPUS)
    assert emb.embed("") is None
    assert emb.embed(None) is None
    assert emb.embed("zzzqqq xyzzyx") is None          # out-of-vocabulary


def test_deterministic_byte_identical():
    # Same corpus + same text => byte-identical vector.
    a = TfidfEmbedder(CORPUS).embed("deployed the container app")
    b = TfidfEmbedder(CORPUS).embed("deployed the container app")
    assert a.tobytes() == b.tobytes()


def test_lexical_geometry_is_sharp():
    # High-overlap paraphrase close; disjoint topics near-orthogonal.
    emb = TfidfEmbedder(CORPUS)
    commit = emb.embed("ran git commit on the feature branch")
    commit_para = emb.embed("git commit ran on a feature branch")
    garden = emb.embed("rosemary in the garden")
    assert float(commit @ commit_para) > 0.8
    assert float(commit @ garden) < 0.2


def test_empty_corpus_raises_at_construction():
    # Documents CURRENT behavior, moved verbatim from the retired v3 embedders façade: an all-empty
    # corpus has no vocabulary and sklearn raises at fit time — construction is the failure
    # point, not embed. (A fit-once embedder with nothing to fit on is a caller error;
    # loosening this would be a semantic change outside the A2 move.)
    with pytest.raises(ValueError, match="empty vocabulary"):
        TfidfEmbedder([])


# --- SentenceTransformerEmbedder: import-hint only (no model, no download) ----

def test_semantic_embedder_absent_dependency_raises_clear_hint(monkeypatch):
    """Constructing without sentence-transformers must raise the pip-install hint —
    simulated by blocking the import, so the test is honest even where the dependency
    happens to be installed."""
    real_import = builtins.__import__

    def block(name, *args, **kwargs):
        if name == "sentence_transformers" or name.startswith("sentence_transformers."):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "sentence_transformers", raising=False)
    monkeypatch.setattr(builtins, "__import__", block)
    with pytest.raises(RuntimeError, match="pip install sentence-transformers"):
        SentenceTransformerEmbedder()


def test_semantic_embedder_import_is_lazy():
    # Importing the package/class must NOT import the heavy dependency — only
    # construction may. (Guards CI images where the `st` extra is absent.)
    assert "cognition.ng_embedder" in sys.modules
    mod_source_imports = SentenceTransformerEmbedder.__init__.__code__.co_names
    assert "SentenceTransformer" in mod_source_imports   # imported inside __init__ …
    import cognition.ng_embedder as pkg
    assert not hasattr(pkg, "SentenceTransformer")       # … not at module level
