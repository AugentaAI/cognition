"""Check typed failures and embedding fingerprint comparisons."""
from sample_readers import Nodes, Engrams

import pytest

from cognition.engram_query import (
    AlphaBlendedSimilarityKernel,
    EmptyQuery,
    EmptyScope,
    EngramInducedQueryProcessor,
    EngramVanished,
    NoMatch,
    fingerprints_match,
    resolve_embedder,
    resolve_embedder_with_fingerprint,
)

SCOPE = "org1:ns1"


@pytest.fixture
def roots():
    text = "installed the drawing app"
    embedder = resolve_embedder({"kind": "deterministic"})
    nodes = Nodes([{"node_id": "n1", "text": text, "embedding": embedder.embed(text).tolist()}])
    engrams = Engrams()
    engrams.add(SCOPE, "e001", ["n1"])
    return nodes, engrams


def _processor(roots, **kw):
    nodes, engrams = roots
    return EngramInducedQueryProcessor(
        embedder=resolve_embedder({"kind": "deterministic"}),
        kernel=AlphaBlendedSimilarityKernel(alpha=0.5),
        nodes=nodes, engrams=engrams, **kw)


def test_every_subclass_is_still_a_no_match(roots):
    for cls in (EmptyQuery, EmptyScope, EngramVanished):
        assert issubclass(cls, NoMatch)


def test_unembeddable_query_raises_empty_query(roots):
    with pytest.raises(EmptyQuery):
        _processor(roots).resolve_envelope(SCOPE, "the and for that this with")


def test_scope_with_no_living_engram_raises_empty_scope(roots):
    with pytest.raises(EmptyScope):
        _processor(roots).resolve_envelope("org1:never-written", "how do I install it?")


def test_forgotten_engram_raises_empty_scope_not_engram_vanished(roots):
    """A scope whose only engram was FORGOTTEN is empty, not raced — the node never enters the
    S2 pool, so S3 is never reached. The distinction matters: one is a normal 404 and the other
    tells a client to retry a query that will never succeed."""
    roots[1].records[SCOPE]["e001"]["status"] = "forgotten"
    with pytest.raises(EmptyScope):
        _processor(roots).resolve_envelope(SCOPE, "how do I install the drawing app?")


def test_engram_deleted_after_the_match_raises_engram_vanished(roots):
    """The fold-raced-the-read case, reproduced exactly: S2 lists the engram as living and its
    join rows still name it (so the node enters the pool tagged `e001`), but the engram record
    is gone by the time S3 point-reads it. This is the only retryable one of the three."""
    processor = _processor(roots)
    processor.engrams.get_engram = lambda scope, eid: None
    with pytest.raises(EngramVanished):
        processor.resolve_envelope(SCOPE, "how do I install the drawing app?")


# ------------------------------------------------------------------------- the fingerprints
def test_deterministic_and_hashing_fingerprints_never_collide():
    """The check's whole value rests on this. Both are md5-signed-bag at dim 256, but
    `DeterministicEmbedder` drops stopwords and `HashingEmbedder` does not — so a shared model
    name would let the guard pass on a genuinely mismatched pairing, which is the same-dim
    different-model failure that produces a confident score over meaningless geometry."""
    _, deterministic = resolve_embedder_with_fingerprint({"kind": "deterministic"})
    _, hashing = resolve_embedder_with_fingerprint({"kind": "hashing"})
    assert deterministic["dim"] == hashing["dim"] == 256
    assert deterministic != hashing
    assert not fingerprints_match(deterministic, hashing)


def test_hashing_fingerprint_matches_the_write_paths_exactly():
    """The pairing that MUST be accepted: a corpus written by the write path's default embedder,
    read back by this package. If these two tables ever drift, every locally-written scope
    starts 409ing — so pin the write side's own output rather than a copy of its format."""
    from cognition.ng_embedder.embedding import resolve_embedder as write_side

    _, corpus = write_side()                    # NG_EMBEDDER unset -> "hashing", dim 256
    _, query = resolve_embedder_with_fingerprint({"kind": "hashing"})
    assert corpus == query
    assert fingerprints_match(corpus, query)


def test_hashing_kind_produces_the_write_paths_vectors():
    """Names matching is necessary but not sufficient — the fingerprint is only meaningful if
    equal fingerprints really do mean equal geometry."""
    from cognition.ng_embedder.embedding import resolve_embedder as write_side

    write_embedder, _ = write_side()
    read_embedder, _ = resolve_embedder_with_fingerprint({"kind": "hashing"})
    text = "the deploy pipeline pushed a new image to the registry"
    assert write_embedder.embed(text).tolist() == read_embedder.embed(text).tolist()


def test_absent_fingerprint_on_either_side_is_not_a_mismatch():
    """`None` must mean "unknown", never "wrong": an unwritten scope has no marker, and 409ing
    every empty workspace would be worse than the hole this closes."""
    known = {"kind": "hashing", "model": "md5-signed-bag-256", "dim": 256}
    assert fingerprints_match(None, known)
    assert fingerprints_match(known, None)
    assert fingerprints_match(None, None)
