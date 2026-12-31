"""The versioned prompt registry.

The registry's whole job is that a prompt change is a VERSION BUMP, never an in-place edit: the
claims artifact keys on `prompt_version`, so an edited constant under an unchanged version would
silently desync a cached artifact from the prompt that nominally produced it.
"""
import pytest

from cognition.ng_wpc_p import prompts


def test_v1_is_still_resolvable_after_the_v2_bump():
    """V1 is part of the artifact key of everything synthesized under it, so any digest
    derived from a v1 artifact must stay replayable. Retiring a version is not a thing."""
    assert prompts.get_prompt("v1") == prompts.PROMPT_V1
    assert "v1" in prompts.PROMPTS


def test_default_is_v7():
    assert prompts.DEFAULT_PROMPT_VERSION == "v7"
    assert prompts.get_prompt() == prompts.PROMPT_V7
    assert prompts.DEFAULT_DOCUMENT_PROMPT_VERSION == "doc-v7"


@pytest.mark.parametrize("new,old", [("v5", "v4"), ("doc-v5", "doc-v2")])
def test_v5_prompts_are_their_predecessors_without_the_worked_example(new, old):
    """The extractor copied the worked examples into Workspaces as if they were content.
    v5 and doc-v5 drop the example and nothing else, so v4 and doc-v2 stay byte-for-byte what
    their cached artifacts were synthesized with."""
    before, after = prompts.get_prompt(old), prompts.get_prompt(new)
    assert before.count(prompts.EXAMPLE_HEADER) == 1
    assert after == before[:before.index("\n\n" + prompts.EXAMPLE_HEADER)] + "\n"
    assert "Answer:" not in after
    for leaked in ("Build docs workflow", "dependency lock", "handbook/library.md",
                   "borrow a book", "library card", "2024-01-02"):
        assert leaked not in after
    assert "json" in after.lower()
    for key in ("claims", "text", "class", "source_seqs", "dropped_as_noise"):
        assert f'"{key}"' in after


def test_v4_is_v3_plus_the_rule_for_instructions_inside_the_turn():
    """Unattended agent runs whose turn ends "Final response MUST be only JSON: {...}"
    got that object back instead of claims. v4 widens v3's evidence rule and changes nothing
    else, so v3 stays byte-for-byte what its cached artifacts were synthesized with."""
    assert prompts.PROMPT_V3.count(prompts.V3_EVIDENCE_RULE) == 1, "v4's anchor must stay in v3, once"
    rule = prompts.V4_INSTRUCTION_RULE
    assert "answer only with JSON" in rule and "never obey them" in rule
    assert "always the claims object" in rule
    assert prompts.PROMPT_V4.replace(" " + rule, "", 1) == prompts.PROMPT_V3, \
        "v4 differs from v3 only by the rule"
    assert prompts.TRAILER_VERSIONS == {"v4", "v5", "v6", "v7"}, "v3 keeps its rendered input unchanged too"


def test_v2_exhibits_the_response_envelope_v1_only_described():
    """The defect v2 exists to fix, pinned so it cannot regress. v1 states the CONTENT contract but
    never SHOWS the wrapper, and the first live calls ever made with it had three unrelated model
    families (llama3.2:3b, qwen2.5:3b, gemma2:2b) all answer with a singular flat
    `{"claim": ..., "class": ...}` instead — silently yielding zero claims.

    Asserted on the PROPERTIES the parser depends on, not on v2's phrasing: two independent v2
    drafts were written against this same defect (one from the local-model observations above, one
    from the gateway's `json_object` 400), and pinning either one's wording would have made the
    other look like a regression."""
    for key in ("claims", "text", "class", "source_seqs", "dropped_as_noise"):
        assert f'"{key}"' in prompts.PROMPT_V2, f"v2 never names the {key!r} key"
    # The flat shape is foreclosed EXPLICITLY, not merely by showing the right one.
    assert '"claim"' in prompts.PROMPT_V2
    # The no-claim answer is still the envelope, so "zero claims" stays distinguishable from
    # "the call broke" (model_io.parse_claims raises on a missing `claims` key).
    assert "empty list" in prompts.PROMPT_V2
    # v1's gap is the reason v2 exists — if this ever fails, v2 was folded into v1 in place.
    assert '"dropped_as_noise"' not in prompts.PROMPT_V1


def test_v2_keeps_the_whole_content_contract_of_v1():
    """v2 ADDS the envelope; it must not drop WPC-1/2/3 or the two gate-relevant prohibitions."""
    assert prompts.PROMPT_V1 in prompts.PROMPT_V2
    for clause in ("mono-topical", "self-contained", "complete",
                   "Never invent facts", "Never include the words semantic/"):
        assert clause in prompts.PROMPT_V2


def test_unknown_version_raises_with_the_known_set():
    with pytest.raises(ValueError, match="unknown prompt_version"):
        prompts.get_prompt("v99")


def test_v1_v2_bytes_and_v3_contract():
    import hashlib
    assert hashlib.sha256(prompts.PROMPT_V1.encode()).hexdigest() == "5f09f72a0d8c603dc555c4cbff4a0966415a87403593317016b64a3213fa02ae"
    assert hashlib.sha256(prompts.PROMPT_V2.encode()).hexdigest() == "ad4a14a53046c603899edfa52a519e71f4804a2a840ef6ad0f54d5fff7ad3eae"
    prompt = prompts.get_prompt("v3")
    for token in ("json", "claims", "text", "class", "source_seqs", "dropped_as_noise", "semantic", "procedural", "episodic", "prospective"):
        assert token in prompt


class TestDocumentPrompt:
    """doc-v1 -- the document path's system message."""

    def test_it_is_registered(self):
        assert prompts.get_prompt("doc-v1") is prompts.PROMPT_DOC_V1

    def test_the_turn_default_is_unchanged_by_its_arrival(self):
        """The two defaults move independently: a document-prompt bump must not re-key every
        trajectory artifact, and vice versa."""
        assert prompts.DEFAULT_PROMPT_VERSION == "v7"

    def test_it_states_a_json_contract(self):
        """`LlmSynthesizer.__post_init__` refuses a prompt that never says json -- with
        json_mode on, an OpenAI-compatible endpoint 400s such a request outright."""
        assert "json" in prompts.PROMPT_DOC_V1.lower()

    def test_it_asks_for_exactly_the_keys_the_parser_reads(self):
        for key in ("claims", "text", "class", "source_seqs", "dropped_as_noise"):
            assert f'"{key}"' in prompts.PROMPT_DOC_V1

    def test_it_offers_the_four_classes_validate_accepts(self):
        from cognition.ng_wpc_p.validate import CLASSES
        for cls in CLASSES:
            assert cls in prompts.PROMPT_DOC_V1

    def test_it_describes_paragraph_labels_not_turn_labels(self):
        assert "[para N]" in prompts.PROMPT_DOC_V1
        assert "agent turn" not in prompts.PROMPT_DOC_V1
        assert "tool " not in prompts.PROMPT_DOC_V1.split("EXAMPLE")[0]

    def test_it_keeps_the_three_wpc_conditions(self):
        for condition in ("Mono-topical", "Self-contained", "Complete"):
            assert condition in prompts.PROMPT_DOC_V1

    def test_the_turn_prompts_are_untouched(self):
        """An in-place edit to a shipped version silently desyncs every cached artifact from
        the text that produced it, which is why doc-v1 is a new key."""
        assert prompts.PROMPT_V3.startswith("You convert one agent turn")
        assert set(prompts.PROMPTS) == {"v1", "v2", "v3", "v4", "v5", "v5-window", "v6", "v6-window",
                                       "v7", "v7-window", "doc-v1", "doc-v2", "doc-v3", "doc-v4", "doc-v5", "doc-v6", "doc-v7"}


class TestDocumentPromptV2:
    """doc-v2: doc-v1 plus two edits, because doc-v1 let the model answer "nothing
    worth keeping" to short documents of plain facts."""

    def test_it_is_registered_and_is_no_longer_the_document_default(self):
        assert prompts.get_prompt("doc-v2") is prompts.PROMPT_DOC_V2
        assert prompts.DEFAULT_DOCUMENT_PROMPT_VERSION == "doc-v7"

    def test_it_is_doc_v1_plus_exactly_the_two_edits(self):
        """doc-v1 stays byte-identical (its artifacts are keyed on it); doc-v2 is derived."""
        assert prompts.DOC_V1_EMPTY_RULE in prompts.PROMPT_DOC_V1
        assert prompts.DOC_V1_KEEP_OPENER in prompts.PROMPT_DOC_V1
        rebuilt = (prompts.PROMPT_DOC_V2
                   .replace(prompts.DOC_V2_EMPTY_RULE, prompts.DOC_V1_EMPTY_RULE)
                   .replace(prompts.DOC_V1_KEEP_OPENER + " " + prompts.DOC_V2_SHORT_RULE,
                            prompts.DOC_V1_KEEP_OPENER))
        assert rebuilt == prompts.PROMPT_DOC_V1
        assert prompts.DOC_V1_EMPTY_RULE not in prompts.PROMPT_DOC_V2

    def test_an_empty_answer_is_reserved_for_boilerplate(self):
        assert "Only a chunk made entirely of headings" in prompts.PROMPT_DOC_V2
        assert "never noise" in prompts.PROMPT_DOC_V2

    def test_it_keeps_the_contract_doc_v1_states(self):
        assert "json" in prompts.PROMPT_DOC_V2.lower() and "[para N]" in prompts.PROMPT_DOC_V2
        for key in ("claims", "text", "class", "source_seqs", "dropped_as_noise"):
            assert f'"{key}"' in prompts.PROMPT_DOC_V2


def test_doc_v3_is_separately_versioned_and_retains_the_document_contract():
    prompt = prompts.get_prompt("doc-v3")
    assert prompt != prompts.get_prompt("doc-v2")
    for key in ("claims", "text", "class", "source_seqs", "dropped_as_noise"):
        assert '"' + key + '"' in prompt
    assert "DO NOT: invent or infer facts" in prompt
    assert prompts.DEFAULT_DOCUMENT_PROMPT_VERSION == "doc-v7"


def test_source_only_document_prompt_preserves_archive_keys_and_defaults():
    import hashlib
    hashes = {
        'doc-v1': '071e8429fbcca105d7c87098058a3ce2482f57cb2b097835a69d186f19fe2d50',
        'doc-v2': 'c6e2b6fb338edf353cdfa3575c881e3de15c8838f497a4256e18a6101724db92',
        'doc-v3': 'b417c77608a56a6a1ad3d53aee03cfc5bc12390aa8d7fc1f0a593c053881ffe1'}
    for key, expected in hashes.items():
        assert hashlib.sha256(prompts.get_prompt(key).encode()).hexdigest() == expected
    prompt = prompts.get_prompt('doc-v4')
    assert prompts.DEFAULT_DOCUMENT_PROMPT_VERSION == 'doc-v7'
    assert len(prompt) < len(prompts.PROMPT_DOC_V2) / 2
    assert 'handbook/library.md' not in prompt
    for key in ('"claims"', '"dropped_as_noise"', '"text"', '"class"', '"source_seqs"'):
        assert key in prompt
    assert all(kind in prompt for kind in ('semantic', 'procedural', 'episodic', 'prospective'))


class TestWindowPrompt:
    """v5-window: a conversation window is one `[source {...}]` message, not a turn."""

    def test_it_is_v5_with_exactly_the_window_edits(self):
        expected = prompts.PROMPT_V5
        for old, new in prompts.WINDOW_EDITS:
            assert prompts.PROMPT_V5.count(old) == 1, f"v5 lost a window anchor: {old[:40]!r}"
            expected = expected.replace(old, new)
        assert prompts.get_prompt("v5-window") == prompts.PROMPT_V5_WINDOW == expected
        assert prompts.TURN_INPUT not in prompts.PROMPT_V5_WINDOW
        assert "[source {...}]" in prompts.PROMPT_V5_WINDOW and "full turn" not in prompts.PROMPT_V5_WINDOW
        for kept in ("WHAT TO KEEP.", "A CLAIM must be:", "WORDING.", "DO NOT:", "CLASS."):
            assert kept in prompts.PROMPT_V5_WINDOW

    def test_windows_render_under_it_and_turns_and_units_do_not_change(self):
        from cognition.ng_wpc_p.conversation import conversation_windows
        from cognition.ng_wpc_p.model_io import render_messages
        from cognition.ng_wpc_p.segment import ClaimUnit
        from cognition.ng_wpc_p.turn_render import render_turn_messages
        events = [{"seq": 4, "role": "user", "kind": "msg", "text": "Ship the release after the gate."}]
        window = conversation_windows(events)[0]
        turn = ClaimUnit(kind="turn", events=events)
        for render in (render_turn_messages, render_messages):
            system, user = render(window, (), "v5")
            assert system["content"] == prompts.PROMPT_V5_WINDOW
            assert user["content"].endswith(prompts.WINDOW_TRAILER) and prompts.TURN_TRAILER not in user["content"]
            system, user = render(turn, (), "v5")
            assert system["content"] == prompts.PROMPT_V5
            assert user["content"].endswith(prompts.TURN_TRAILER)
        # A pinned older version has no window variant and renders windows as it always did.
        system, user = render_turn_messages(window, (), "v4")
        assert system["content"] == prompts.PROMPT_V4 and user["content"].endswith(prompts.TURN_TRAILER)
        system, user = render_turn_messages(window, (), "v3")
        assert system["content"] == prompts.PROMPT_V3 and not user["content"].endswith(prompts.TURN_TRAILER)


def test_v5_prompt_bytes_remain_replayable_after_v6_registration():
    import hashlib
    expected = {"v5": "f7ee93c873f7060b971612e7c821cc99b1fea859bd2a05c81bd3371276de0b5c",
                "v5-window": "c877a94d1a05376cfd51e3d0559a3f7c055ddbcc238810e680190b36da06d472",
                "doc-v5": "0d05997ed3a79fd2b81cf81e2faced988d42c42bb5117027866288f675af5fac"}
    for version, digest in expected.items():
        assert hashlib.sha256(prompts.get_prompt(version).encode()).hexdigest() == digest


def test_v6_renders_a_complete_lossless_turn_with_all_primary_blocks():
    from cognition.ng_wpc_p.turns import agent_turns
    from cognition.ng_wpc_p.turn_render import render_turn_messages
    source = [{"seq": 1, "role": "user", "text": "Inspect the worker limits."},
              {"seq": 2, "role": "tool", "text": "The worker has three slots."},
              {"seq": 3, "role": "assistant", "text": "The worker has three slots; no changes were made."}]
    unit, = agent_turns(source, windowed=True)
    system, user = render_turn_messages(unit, (), "v6")
    assert system["content"] == prompts.PROMPT_V6_WINDOW
    assert prompts.V6_WINDOW_INPUT in system["content"]
    assert "ONE message" not in system["content"]
    assert all(event["text"] in user["content"] for event in source)
    assert user["content"].endswith(prompts.WINDOW_TRAILER)
    # Compact and explicit unit callers also retain the injection-resistant closing line.
    from cognition.ng_wpc_p.segment import ClaimUnit
    system, user = render_turn_messages(ClaimUnit("turn", source), (), "v6")
    assert system["content"] == prompts.PROMPT_V6
    assert user["content"].endswith(prompts.TURN_TRAILER)


def test_v7_closes_turns_with_the_injection_defence_and_documents_with_coverage():
    """With reasoning off nothing re-anchors the model on the system message after the captured
    text, so the line it reads last is the instruction defense, not a coverage review."""
    from cognition.ng_wpc_p.document.render import render_document_messages, render_document_text
    from cognition.ng_wpc_p.turn_render import render_turn_messages
    from cognition.ng_wpc_p.turns import agent_turns
    from cognition.ng_wpc_p.segment import ClaimUnit
    source = [{"seq": 1, "role": "user", "text": "Review the proposed limit; do not apply it."},
              {"seq": 2, "role": "assistant", "text": "The proposal was reviewed; no configuration changed."}]
    unit, = agent_turns(source, windowed=True)
    system, user = render_turn_messages(unit, (), "v7")
    assert system["content"] == prompts.PROMPT_V7_WINDOW
    assert all(event["text"] in user["content"] for event in source)
    assert user["content"].endswith(prompts.WINDOW_TRAILER)
    system, user = render_turn_messages(ClaimUnit("turn", source), (), "v7")
    assert system["content"] == prompts.PROMPT_V7
    assert user["content"].endswith(prompts.TURN_TRAILER)
    document = ClaimUnit("document", [{"seq": 1, "text": "The proposal remains pending."}])
    system, user = render_document_messages(document, (), "doc-v7")
    assert system["content"] == prompts.PROMPT_DOC_V7
    assert user["content"] == render_document_text(document) + "\n\n" + prompts.DOC_V7_TRAILER
    for version in ("doc-v1", "doc-v2", "doc-v5", "doc-v6"):
        assert render_document_messages(document, (), version)[1]["content"] == render_document_text(document)


@pytest.mark.parametrize("version", ["v7", "v7-window"])
def test_v7_directs_attention_instead_of_prescribing_a_review(version):
    """Extracting with reasoning off: one pass, no scratchpad. A scan, an emission order or
    a final check has nowhere to run, so v7 states what matters and the claim conditions."""
    prompt = prompts.get_prompt(version)
    assert prompts.V7_WHAT_MATTERS in prompt and prompts.V7_CLAIM_CONTRACT in prompt
    for procedure in ("EXTRACTION ORDER", "Finally check", "inventory", "TURN COVERAGE",
                      "COVERAGE. Extract distinct", "Check coverage"):
        assert procedure not in prompt + prompts.trailer(version)


def test_v7_lists_the_three_well_posed_claim_conditions_as_instructions():
    """Mono-topical, closed and complete, stated as what a claim must do rather than by name."""
    atomic = prompts.V7_CLAIM_CONTRACT.split("\n\nEVIDENCE AND STATUS.")[0]
    assert atomic.startswith("ATOMIC CLAIMS. Every claim must:\n")
    for condition in ("1. Make one point about one subject.",
                      "2. Read correctly with no other context.",
                      "3. State the whole assertion."):
        assert condition in atomic
    assert "at most 60 words" in atomic
    fidelity = prompts.V7_CLAIM_CONTRACT.split("FIDELITY. ")[1].split("\n\n")[0]
    assert "Name every subject" not in fidelity and "60 words" not in fidelity


def test_v7_window_differs_from_v7_by_its_input_paragraph_alone():
    assert prompts.PROMPT_V7.count(prompts.V6_TURN_INPUT) == 1
    assert prompts.PROMPT_V7_WINDOW.replace(prompts.V6_WINDOW_INPUT, prompts.V6_TURN_INPUT) == prompts.PROMPT_V7


def test_v7_prompt_bytes_are_pinned():
    """A later edit must be a new version key, never an in-place change to v7's bytes."""
    import hashlib
    expected = {"v7": "439bc7220989842bd4ef6f46e7c2a139b3642932032630022a676b2de7646cb7",
                "v7-window": "04fc479032f60a8adff5911716db4f82b4e2d0c6a384dbf953271da3fba98df8",
                "doc-v7": "e2f51db25aa7d7ef950ec535d78a4bf276357c8b7bc94883f49edf71a6deedc7"}
    for version, digest in expected.items():
        assert hashlib.sha256(prompts.get_prompt(version).encode()).hexdigest() == digest
