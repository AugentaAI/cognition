"""Token grounding against source, context, speaker names and pull request references."""
from __future__ import annotations

from cognition.ng_wpc_p import grounding as gates


_WORKFLOW_SOURCE = ('{"repository":"example/catalog","workflowName":"Build docs",'
                    '"headBranch":"main","createdAt":"2026-01-01T15:00:00Z",'
                    '"event":"push","status":"completed","conclusion":"failure",'
                    '"runId":10001}')
_WORKFLOW_CLAIM = ("In example/catalog, the Build docs workflow run created at "
                   "2026-01-01T15:00:00Z by a push to the main branch completed "
                   "with conclusion failure.")


def test_json_keys_expose_whole_tokens_and_case_parts():
    tokens = set(gates.content_tokens(
        '{"workflowName":"Build docs","headBranch":"main",'
        '"createdAt":"2026-01-01T15:00:00Z"}'))
    assert {"workflowname", "workflow", "name", "headbranch", "head", "branch",
            "createdat", "created", "t15"} <= tokens


def test_json_workflow_result_grounds_claim():
    assert gates.is_grounded(_WORKFLOW_CLAIM, source=_WORKFLOW_SOURCE)


def test_json_workflow_result_does_not_attest_fetched():
    assert not gates.is_grounded(_WORKFLOW_CLAIM.replace("run created", "run fetched created"),
                                 source=_WORKFLOW_SOURCE)


def test_sparse_json_does_not_attest_missing_workflow_facts():
    assert not gates.is_grounded(
        _WORKFLOW_CLAIM,
        source='{"workflowName":"Build docs","headBranch":"main",'
               '"createdAt":"2026-01-01T15:00:00Z"}')


def test_snake_and_camel_case_attest_each_other():
    assert gates.is_grounded("tool_name", source="toolName")
    assert gates.is_grounded("toolName", source="tool_name")
    assert gates.content_tokens("tool_name") == ["toolname", "tool", "name"]
    assert gates.content_tokens("toolName") == ["toolname", "tool", "name"]


def test_acronyms_split_but_letter_digit_boundaries_do_not():
    assert gates.content_tokens("HTTPServer") == ["httpserver", "http", "server"]
    assert gates.content_tokens("T15") == ["t15"]
    assert gates.content_tokens("HTTP_server") == ["httpserver", "http", "server"]


def test_compound_parts_still_filter_scaffold_and_single_characters():
    assert gates.content_tokens("theValue") == ["thevalue", "value"]
    assert gates.content_tokens("the_value") == ["thevalue", "value"]
    assert gates.content_tokens("a_value") == ["avalue", "value"]
    assert gates.content_tokens("the_and") == ["theand"]


def test_plain_tokens_keep_order_and_occurrences():
    assert gates.content_tokens("Deploy deploy web") == ["deploy", "deploy", "web"]


def test_drop_only_candidate_passes():
    assert gates.is_grounded("Alice mentioned the plan.",
                            source="Alice Example mentioned the plan today at the office.")


def test_ungrounded_addition_fails():
    assert not gates.is_grounded("Alice signed a permission slip.",
                                 source="Alice mentioned the plan.")


def test_addition_grounded_in_context_passes():
    assert gates.is_grounded("Charlie is sending the summary to students.",
                            source="She is sending the summary to students.",
                            context=["Charlie is our teacher."])


def test_addition_grounded_in_entity_table_passes():
    entity_tokens = gates.detect_speakers(["Charlie: let's ship this today"])
    assert gates.is_grounded("Charlie said let's ship this today.",
                            source="She said let's ship this today.",
                            entity_tokens=entity_tokens)


def test_pr_number_grounding():
    pr_refs = gates.detect_pr_refs(["please review #42 when you can"])
    assert "42" in pr_refs
    assert gates.is_grounded("Please review PR #42 when you can.",
                            source="please review #42 when you can",
                            pr_refs=pr_refs)


def test_empty_candidate_fails():
    assert not gates.is_grounded("", source="anything")


def test_detect_speakers_across_batch():
    names = gates.detect_speakers(["Alice Example: hello", "no prefix here", "Bob Sample: hi"])
    assert "alice" in names and "example" in names
    assert "bob" in names and "sample" in names


def test_stem_eq_matches_morphological_variants():
    assert gates._stem_eq("shipping", "ship")
    assert gates._stem_eq("discussed", "discuss")
    assert gates._stem_eq("logistics", "logistic")
    assert not gates._stem_eq("ship", "shop")
    assert not gates._stem_eq("an", "and")               # below the 3-char floor


def test_paraphrase_via_stemming_passes():
    # "discuss" -> "discussed", "ship" -> "shipping": legitimate register change (item 4), no
    # new claim -- this is exactly what a strict verbatim gate wrongly rejects.
    assert gates.is_grounded("Alice discussed shipping the feature today.",
                            source="Alice: we should discuss ship the feature today")


def test_paraphrase_of_a_wholly_new_word_still_fails():
    # "signed" has no morphological relative in the source at all -- stemming must not let this
    # slide; only variants of an ALREADY-grounded word are admitted.
    assert not gates.is_grounded("Alice signed the feature today.",
                                 source="Alice: we should discuss ship the feature today")
