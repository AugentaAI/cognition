"""Engram labels: the c-TF-IDF terms, the label rules, and the client-only fields on run_job."""
import math
from types import SimpleNamespace

import pytest

from cognition.ng_engine.application import run_job
from cognition.ng_engine.labels import (SEPARATOR, class_tfidf, engram_labels, pick_terms,
                                        terms)
from cognition.ng_engine.persistence import _node_to_dict
from cognition.ng_engine.synthetic import planted_nodes

TOPICS = ["recall latency", "fold memory", "cluster bootstrap"]


def _engrams(classes):
    nodes, engrams = {}, []
    for eid, texts in classes.items():
        ids = [f"{eid}-{i}" for i in range(len(texts))]
        nodes.update({nid: SimpleNamespace(text=t) for nid, t in zip(ids, texts)})
        engrams.append(SimpleNamespace(engram_id=eid, member_ids=ids))
    return engrams, nodes


def test_terms_are_words_then_adjacent_bigrams():
    assert terms("The recall latency rose") == ["recall", "latency", "rose",
                                                "recall latency", "latency rose"]


def test_a_stop_word_breaks_a_phrase():
    assert terms("latency of recall") == ["latency", "recall"]


def test_punctuation_breaks_a_phrase():
    assert terms("recall latency: planted, here") == ["recall", "latency", "planted",
                                                     "recall latency"]


def test_provenance_is_not_a_term():
    found = terms("Applied per example-file.md at abc12345 from docs/examples/demo")
    assert found == ["applied"]


def test_a_hex_word_without_a_digit_is_kept():
    assert terms("decade facade") == ["decade", "facade", "decade facade"]


def test_weights_are_bertopics_class_tfidf():
    # a: "aa bb", "aa" -> aa 2, bb 1, "aa bb" 1 (4 terms); b: "bb cc" -> bb, cc, "bb cc" (3 terms).
    # f: aa 2, bb 2, cc 1, "aa bb" 1, "bb cc" 1; A = (4 + 3) / 2.
    weights, support = class_tfidf({"a": ["aa bb", "aa"], "b": ["bb cc"]})
    A = 3.5
    assert weights["a"]["aa"] == pytest.approx(2 / 4 * math.log(1 + A / 2))
    assert weights["a"]["bb"] == pytest.approx(1 / 4 * math.log(1 + A / 2))
    assert weights["a"]["aa bb"] == pytest.approx(1 / 4 * math.log(1 + A / 1))
    assert weights["b"]["cc"] == pytest.approx(1 / 3 * math.log(1 + A / 1))
    assert support["a"] == {"aa": 2, "bb": 1, "aa bb": 1}


def test_a_phrase_with_half_its_words_weight_replaces_it():
    weights = {"latency": 1.0, "recall latency": 0.6, "fold": 0.5}
    support = dict.fromkeys(weights, 5)
    assert pick_terms(weights, support, 2) == ["recall latency", "fold"]


def test_a_lighter_phrase_does_not_replace_its_word():
    weights = {"latency": 1.0, "recall latency": 0.4, "fold": 0.5}
    support = dict.fromkeys(weights, 5)
    assert pick_terms(weights, support, 2) == ["latency", "fold"]


def test_a_phrase_holding_two_picked_words_takes_both_places():
    weights = {"recall": 1.0, "latency": 0.9, "recall latency": 0.8, "fold": 0.2}
    support = dict.fromkeys(weights, 5)
    assert pick_terms(weights, support, 2) == ["recall latency", "fold"]


def test_an_unshared_term_is_never_picked():
    weights = {"hapax": 9.0, "shared": 1.0}
    assert pick_terms(weights, {"hapax": 1, "shared": 3}, 2) == ["shared"]


def test_each_engram_is_labelled_by_what_sets_it_apart():
    engrams, nodes = _engrams({
        "e1": ["Recall latency rose after the exact scan.", "Recall latency fell with caching.",
               "The exact scan dominates recall latency."],
        "e2": ["The fold ran out of memory.", "Fold memory is JSON serialization.",
               "The capped fold keeps memory low."]})
    labels = engram_labels(engrams, nodes)
    assert labels["e1"] == ("recall latency" + SEPARATOR + "exact scan", pytest.approx(5 / 6, abs=1e-4))
    assert labels["e2"][0].split(SEPARATOR)[:2] == ["fold", "memory"]


def test_the_share_floor_relaxes_when_no_term_clears_it():
    # 20 claims, no word shared by 3 (15%) of them: the label falls back to the 2-claim floor and
    # its support says how little is shared.
    texts = [f"alpha{i} beta{i}" for i in range(18)] + ["common thread here", "common thread there"]
    engrams, nodes = _engrams({"mixed": texts, "other": ["unrelated words", "unrelated text"]})
    label, support = engram_labels(engrams, nodes)["mixed"]
    assert label == "common thread"
    assert support == pytest.approx(2 / 20)


def test_an_engram_with_no_member_text_has_an_empty_label():
    engrams = [SimpleNamespace(engram_id="cold", member_ids=["gone"]),
               SimpleNamespace(engram_id="stop", member_ids=["s"])]
    labels = engram_labels(engrams, {"s": SimpleNamespace(text="the of and")})
    assert labels == {"cold": ("", 0.0), "stop": ("", 0.0)}


def test_a_single_claim_engram_is_labelled_from_that_claim():
    engrams, nodes = _engrams({"one": ["Bootstrap the cluster"], "two": ["Other topic", "Other one"]})
    label, support = engram_labels(engrams, nodes)["one"]
    assert label and support == 1.0


def _job(**extra):
    nodes = planted_nodes(n_membranes=3, per_membrane=8, dim=24, spread=0.18, seed=11,
                          topics=TOPICS)[0]
    rows = [{**_node_to_dict(x), "embedding": [float(v) for v in x.embedding]} for x in nodes]
    t_now = max(x.timestamp for x in nodes).isoformat()
    return {"prev_snapshot": None, "exp_nodes": rows, "activations": [], "t_now": t_now, **extra}


def test_run_job_labels_each_engram_by_its_planted_topic():
    result = run_job(_job())
    assert result["engrams"]
    for e in result["engrams"]:
        topic = TOPICS[int(e["member_ids"][0][1])]          # node ids are m{membrane}n{i}
        assert e["label"].split(SEPARATOR)[0] == topic
        assert 0.0 < e["label_support"] <= 1.0


def test_labels_off_omits_both_fields():
    result = run_job(_job(labels="off"))
    assert result["engrams"]
    assert all("label" not in e and "label_support" not in e for e in result["engrams"])


def test_labels_are_client_only():
    """Like member_token_volume: a label in the digested snapshot would change every digest and
    rebuild every scope for a display string."""
    on, off = run_job(_job()), run_job(_job(labels="off"))
    assert on["digest"] == off["digest"]
    assert "label_support" not in on["snapshot_text"]


def test_labels_are_deterministic():
    first, second = run_job(_job()), run_job(_job())
    assert [(e["label"], e["label_support"]) for e in first["engrams"]] == \
           [(e["label"], e["label_support"]) for e in second["engrams"]]


def test_an_unknown_labels_mode_is_refused():
    with pytest.raises(ValueError, match="unknown labels"):
        run_job(_job(labels="llm"))
