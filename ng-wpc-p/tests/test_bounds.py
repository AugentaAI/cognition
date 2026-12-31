from cognition.ng_wpc_p.bounds import bound_text, nearest_context, CONTEXT_TOTAL


def test_bound_text_preserves_both_ends_and_exact_omission_count():
    assert bound_text("abcdefghij", 3, 2) == "abc [... 5 chars omitted ...] ij"
    assert bound_text("abc", 3, 2) == "abc"
    assert bound_text("abcdefghij", 3, 0) == "abc [... 7 chars omitted ...] "


def test_nearest_context_is_bounded_and_keeps_closest_entries():
    texts = [str(i) * 10000 for i in range(20)]
    context = nearest_context(texts, 10)
    assert sum(map(len, context)) <= CONTEXT_TOTAL
    assert context[0].startswith("9") and context[1].startswith("11")
