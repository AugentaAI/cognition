"""Compare vectorized matching and the reference kernel loop."""
import numpy as np
import pytest

from cognition.engram_query import (POLICY_ALPHA, AlphaBlendedSimilarityKernel,
                                    InProcessSearch, KernelSearch,
                                    best_match, blend_matrix, blended_vector, policy_kernel,
                                    resolve_search)
from cognition.engram_query.search import BLEND_FIELD

SCOPE = "org1:ns1"
ALPHA = POLICY_ALPHA


def unit(rng, dim):
    v = rng.normal(size=dim)
    return v / np.linalg.norm(v)


class FakeNodes:
    """An `ExperienceNodeReader` over an in-memory list."""

    name = "fake"

    def __init__(self, records):
        self.records = records
        self.read_all_calls = 0

    def read_all(self, scope):
        self.read_all_calls += 1
        return [dict(r) for r in self.records]

    def read_index(self, scope):
        return [{"node_id": r["node_id"]} for r in self.records]

    def embedder_fingerprint(self, scope):
        return None


class FakeProjections:
    """An `EngramProjectionReader` over a `{engram_id: [node_id, ...]}` map."""

    name = "fake"

    def __init__(self, membership, forgotten=()):
        self.membership = membership
        self.forgotten = set(forgotten)

    def living_engram_ids(self, scope):
        return [e for e in self.membership if e not in self.forgotten]

    def get_engram(self, scope, engram_id):
        if engram_id not in self.membership:
            return None
        return {"id": engram_id, "engram_id": engram_id,
                "status": "forgotten" if engram_id in self.forgotten else "active",
                "summary": f"summary {engram_id}", "born_t": "2026-01-01T00:00:00Z",
                "memory_class": "procedural"}

    def is_living(self, engram):
        return engram.get("status", "active") != "forgotten"

    def member_node_ids(self, scope, engram_id):
        return list(self.membership.get(engram_id, []))

    def ledger_entries(self, scope, engram_id):
        return []

    def strength_history(self, scope, engram_id):
        return []

    def ledger_data(self, scope, engram_id):
        return [], []


@pytest.fixture
def corpus():
    """40 nodes over 5 engrams of uneven size, plus one forgotten engram. Uneven on purpose:
    equal-sized engrams make every centroid equally representative, which is the one arrangement
    where a centroid bug is least likely to show."""
    rng = np.random.default_rng(20260817)
    dim = 64
    membership, records = {}, []
    sizes = [3, 5, 8, 11, 13]
    nid = 0
    for k, size in enumerate(sizes):
        eid = f"e{k:03d}"
        membership[eid] = []
        for _ in range(size):
            node_id = f"n{nid:03d}"
            records.append({"node_id": node_id, "id": node_id, "text": f"node {node_id}",
                            "timestamp": "2026-01-01T00:00:00Z", "members": [], "frame": {},
                            "metadata": {}, "embedding": unit(rng, dim).tolist()})
            membership[eid].append(node_id)
            nid += 1
    # A forgotten engram whose members must never surface.
    membership["e-dead"] = []
    for _ in range(4):
        node_id = f"n{nid:03d}"
        records.append({"node_id": node_id, "id": node_id, "text": "retired",
                        "timestamp": "2026-01-01T00:00:00Z", "members": [], "frame": {},
                        "metadata": {}, "embedding": unit(rng, dim).tolist()})
        membership["e-dead"].append(node_id)
        nid += 1
    return FakeNodes(records), FakeProjections(membership, forgotten={"e-dead"}), rng, dim


# ============================================================= the identity option 2 rests on
def test_blended_vector_reproduces_the_kernel_exactly(corpus):
    """The algebra, at the level of one node. Dot is linear in its second argument, so the
    two-term blend collapses into one vector — and 'collapses' has to mean exactly, not nearly,
    because a store-side index computes the collapsed form and nothing compares the two again."""
    _, _, rng, dim = corpus
    kernel = AlphaBlendedSimilarityKernel(alpha=ALPHA)
    for _ in range(200):
        q, x, c = unit(rng, dim), unit(rng, dim), unit(rng, dim)
        assert np.isclose(kernel.score(q, x, c),
                          float(np.dot(q, blended_vector(x, c, ALPHA))), atol=1e-15)


def test_vectorized_matches_the_reference_loop(corpus):
    """THE test. `InProcessSearch` and `KernelSearch` must agree on the winner AND the score,
    over many queries — one query proves nothing, since any two rankings agree somewhere."""
    nodes, engrams, rng, dim = corpus
    fast = InProcessSearch(nodes=nodes, engrams=engrams, alpha=ALPHA)
    slow = KernelSearch(nodes=nodes, engrams=engrams,
                        kernel=AlphaBlendedSimilarityKernel(alpha=ALPHA))
    for _ in range(100):
        q = unit(rng, dim)
        f, sl = fast.top_match(SCOPE, q), slow.top_match(SCOPE, q)
        assert f.node["node_id"] == sl.node["node_id"]
        assert np.isclose(f.score, sl.score, atol=1e-12)
        assert (f.candidates, f.living_engrams) == (sl.candidates, sl.living_engrams)


def test_the_full_ranking_agrees_not_only_the_argmax(corpus):
    """The vectorized kernel must preserve the complete ordering."""
    nodes, engrams, rng, dim = corpus
    pool_kernel = AlphaBlendedSimilarityKernel(alpha=ALPHA)
    from cognition.engram_query.kernel import engram_centroids
    from cognition.engram_query.stores import active_experience_nodes

    pool = active_experience_nodes(SCOPE, nodes, engrams)
    centroids = engram_centroids(pool)
    Y, kept = blend_matrix(pool, ALPHA)
    for _ in range(25):
        q = unit(rng, dim)
        loop = np.array([pool_kernel.score(q, np.asarray(n["embedding"]),
                                           centroids[n["engram_id"]]) for n in kept])
        assert np.array_equal(np.argsort(-loop), np.argsort(-(Y @ q)))


def test_the_blended_vector_is_not_unit_norm(corpus):
    nodes, engrams, _, _ = corpus
    from cognition.engram_query.stores import active_experience_nodes

    Y, kept = blend_matrix(active_experience_nodes(SCOPE, nodes, engrams), ALPHA)
    norms = np.linalg.norm(Y, axis=1)
    assert not np.allclose(norms, 1.0)
    assert norms.std() > 1e-6          # and they differ from EACH OTHER, which is what bites


def test_member_ranking_agrees_with_the_kernel_order(corpus):
    nodes, engrams, rng, dim = corpus
    fast = InProcessSearch(nodes=nodes, engrams=engrams, alpha=ALPHA)
    slow = KernelSearch(nodes=nodes, engrams=engrams,
                        kernel=AlphaBlendedSimilarityKernel(alpha=ALPHA))
    for _ in range(25):
        q = unit(rng, dim)
        for engram_id in ("e000", "e002", "e004"):
            fast_ids = [nid for nid, _ in fast.rank_members(SCOPE, engram_id, q)]
            slow_ids = [nid for nid, _ in slow.rank_members(SCOPE, engram_id, q)]
            assert fast_ids == slow_ids
            assert sorted(fast_ids) == sorted(engrams.member_node_ids(SCOPE, engram_id))


def test_member_ranking_is_best_first_with_node_id_ties(corpus):
    nodes, engrams, rng, dim = corpus
    q = unit(rng, dim)
    twin = dict(nodes.records[0], node_id="n000b", id="n000b")       # same vector as n000
    nodes.records.append(twin)
    engrams.membership["e000"].append("n000b")
    ranked = InProcessSearch(nodes=nodes, engrams=engrams, alpha=ALPHA).rank_members(
        SCOPE, "e000", q)
    scores = [s for _, s in ranked]
    assert scores == sorted(scores, reverse=True)
    ids = [nid for nid, _ in ranked]
    assert ids.index("n000") == ids.index("n000b") - 1


def test_member_ranking_honours_exclusions_and_forgotten_engrams(corpus):
    nodes, engrams, rng, dim = corpus
    search = InProcessSearch(nodes=nodes, engrams=engrams, alpha=ALPHA)
    q = unit(rng, dim)
    assert search.rank_members(SCOPE, "e-dead", q) == []
    ranked = search.rank_members(SCOPE, "e001", q, exclude_node_ids={"n003"})
    assert "n003" not in [nid for nid, _ in ranked] and len(ranked) == 4


def test_member_ranking_names_a_dimension_mismatch(corpus):
    nodes, engrams, _, _ = corpus
    from cognition.engram_query import DimensionMismatch
    with pytest.raises(DimensionMismatch, match="EIQP_EMBEDDER"):
        InProcessSearch(nodes=nodes, engrams=engrams, alpha=ALPHA).rank_members(
            SCOPE, "e000", np.ones(8))


# ================================================================================ the seam
def test_resolve_search_vectorizes_the_alpha_blend_and_not_an_unknown_kernel(corpus):
    """Decided by CAPABILITY, not configuration: the identity holds because the alpha blend is
    linear in the query, so a kernel that is not must fall back rather than be silently
    vectorized into something it is not."""
    nodes, engrams, _, _ = corpus

    class Nonlinear:
        def score(self, q, x, c):
            return float(np.dot(q, x) ** 3)

    assert isinstance(resolve_search(nodes, engrams, policy_kernel()), InProcessSearch)
    assert isinstance(resolve_search(nodes, engrams, Nonlinear()), KernelSearch)


def test_an_unknown_kernel_still_gets_its_own_answers(corpus):
    """The fallback has to be correct, not merely present."""
    nodes, engrams, rng, dim = corpus

    class Nonlinear:
        def score(self, q, x, c):
            return float(np.dot(q, x) ** 3)

    kernel = Nonlinear()
    search = resolve_search(nodes, engrams, kernel)
    from cognition.engram_query.stores import active_experience_nodes
    q = unit(rng, dim)
    pool = active_experience_nodes(SCOPE, nodes, engrams)
    assert search.top_match(SCOPE, q).node["node_id"] == best_match(q, pool, kernel)[0]["node_id"]


def test_forgotten_engrams_never_surface(corpus):
    nodes, engrams, rng, dim = corpus
    search = InProcessSearch(nodes=nodes, engrams=engrams, alpha=ALPHA)
    dead = set(engrams.membership["e-dead"])
    for _ in range(50):
        assert search.top_match(SCOPE, unit(rng, dim)).node["node_id"] not in dead


def test_exclusions_are_honoured(corpus):
    """A question stored in the corpus could otherwise win its own search by cosine ~1."""
    nodes, engrams, rng, dim = corpus
    search = InProcessSearch(nodes=nodes, engrams=engrams, alpha=ALPHA)
    q = unit(rng, dim)
    winner = search.top_match(SCOPE, q).node
    second = search.top_match(SCOPE, q, exclude_node_ids=[winner["node_id"]]).node
    assert second["node_id"] != winner["node_id"]


def test_an_empty_scope_returns_no_match(corpus):
    _, _, rng, dim = corpus
    search = InProcessSearch(nodes=FakeNodes([]), engrams=FakeProjections({}), alpha=ALPHA)
    m = search.top_match(SCOPE, unit(rng, dim))
    assert m.node is None and m.score == float("-inf")
    # An in-process search DID look and found nothing — that is a measurement, not an unknown.
    assert m.candidates == 0


def test_the_matched_record_carries_its_engram_id(corpus):
    """S3 keys off `matched_node["engram_id"]`, so a search that returned a bare node record
    would KeyError one line later."""
    nodes, engrams, rng, dim = corpus
    m = InProcessSearch(nodes=nodes, engrams=engrams, alpha=ALPHA).top_match(SCOPE, unit(rng, dim))
    assert m.node["engram_id"] in engrams.living_engram_ids(SCOPE)
    # 3+5+8+11+13 live members; e-dead's 4 are not candidates.
    assert m.candidates == 40
    assert m.living_engrams == 5


# ============================================================ the memo, and why it is the point
class GenerationalNodes(FakeNodes):
    """A reader with an explicit cache generation."""

    def __init__(self, records):
        super().__init__(records)
        self.gen = 1

    def generation(self, scope):
        return self.gen

    def replace(self, records):
        """A fold: new records, new generation."""
        self.records = records
        self.gen += 1


def test_the_memo_is_what_makes_vectorizing_worth_anything(corpus):
    """The measured correction this whole seam turned on. Vectorizing WITHOUT a memo was 1.1x on
    the real corpus, because building the blend matrix is the same O(corpus) walk it was meant to
    remove. With one, S2 stops touching the corpus at all between folds."""
    nodes, engrams, rng, dim = corpus
    gen_nodes = GenerationalNodes(nodes.records)
    search = InProcessSearch(nodes=gen_nodes, engrams=engrams, alpha=ALPHA)
    for _ in range(20):
        search.top_match(SCOPE, unit(rng, dim))
    assert gen_nodes.read_all_calls == 1        # 20 queries, one hydration


def test_no_generation_means_no_memo(corpus):
    """A reader that cannot say when its data changed must not have derived state cached against
    it. Correct and slow beats fast and stale: the failure mode is a confident answer grounded in
    retired engram, which is indistinguishable from a right one."""
    nodes, engrams, rng, dim = corpus
    assert not hasattr(nodes, "generation")
    search = InProcessSearch(nodes=nodes, engrams=engrams, alpha=ALPHA)
    for _ in range(5):
        search.top_match(SCOPE, unit(rng, dim))
    assert nodes.read_all_calls == 5


def test_a_new_generation_is_seen_immediately(corpus):
    """The memo must not outlive the pool it was built from. A fold that retires the winning node
    has to change the answer on the very next query."""
    nodes, engrams, rng, dim = corpus
    gen_nodes = GenerationalNodes(nodes.records)
    search = InProcessSearch(nodes=gen_nodes, engrams=engrams, alpha=ALPHA)
    q = unit(rng, dim)
    winner = search.top_match(SCOPE, q).node

    # The fold drops the winning record entirely.
    gen_nodes.replace([r for r in nodes.records if r["node_id"] != winner["node_id"]])
    assert search.top_match(SCOPE, q).node["node_id"] != winner["node_id"]


class StoreTokenNodes(GenerationalNodes):
    """Reader publishing a tuple as its generation token."""

    def generation(self, scope):
        return (self.gen, 0, 0, f"etag-{self.gen}")


def test_a_token_generation_memoizes_like_a_counter(corpus):
    nodes, engrams, rng, dim = corpus
    token_nodes = StoreTokenNodes(nodes.records)
    search = InProcessSearch(nodes=token_nodes, engrams=engrams, alpha=ALPHA)
    for _ in range(5):
        search.top_match(SCOPE, unit(rng, dim))
    assert token_nodes.read_all_calls == 1
    token_nodes.replace(nodes.records)          # same data, new token
    search.top_match(SCOPE, unit(rng, dim))
    assert token_nodes.read_all_calls == 2


def test_a_stale_generation_is_never_served(corpus):
    """Belt and braces on the above: the memo key must be the generation, not merely the scope."""
    nodes, engrams, rng, dim = corpus
    gen_nodes = GenerationalNodes(nodes.records)
    search = InProcessSearch(nodes=gen_nodes, engrams=engrams, alpha=ALPHA)
    search.top_match(SCOPE, unit(rng, dim))
    assert gen_nodes.read_all_calls == 1
    gen_nodes.replace(nodes.records)            # same data, new generation
    search.top_match(SCOPE, unit(rng, dim))
    assert gen_nodes.read_all_calls == 2        # rebuilt rather than reused


def test_memoized_answers_match_the_reference_loop(corpus):
    """Speed must not move the answers. Same assertion as the load-bearing test above, but with
    the memo engaged — a memo that returned a subtly different matrix would pass that test and
    fail here."""
    nodes, engrams, rng, dim = corpus
    gen_nodes = GenerationalNodes(nodes.records)
    fast = InProcessSearch(nodes=gen_nodes, engrams=engrams, alpha=ALPHA)
    slow = KernelSearch(nodes=nodes, engrams=engrams,
                        kernel=AlphaBlendedSimilarityKernel(alpha=ALPHA))
    for _ in range(50):
        q = unit(rng, dim)
        assert fast.top_match(SCOPE, q).node["node_id"] == slow.top_match(SCOPE, q).node["node_id"]


def test_exclusions_bypass_the_memo_and_do_not_poison_it(corpus):
    """The excluded set varies per request, so caching one request's exclusions would leak them
    into the next — a later query silently unable to match a node it should."""
    nodes, engrams, rng, dim = corpus
    gen_nodes = GenerationalNodes(nodes.records)
    search = InProcessSearch(nodes=gen_nodes, engrams=engrams, alpha=ALPHA)
    q = unit(rng, dim)
    winner = search.top_match(SCOPE, q).node
    excluded = search.top_match(SCOPE, q, exclude_node_ids=[winner["node_id"]]).node
    assert excluded["node_id"] != winner["node_id"]
    # ...and the unexcluded query still finds the original winner afterwards.
    assert search.top_match(SCOPE, q).node["node_id"] == winner["node_id"]
