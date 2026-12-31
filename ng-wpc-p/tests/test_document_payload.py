import pytest

from cognition.ng_wpc_p.document.payload import (canonical_data_bytes, document_key,
                                                 read_document_payload, sanitize_key)


def test_a_bare_string_is_the_document():
    payload = read_document_payload("just text")
    assert (payload.text, payload.shape, payload.blob) == ("just text", "string", None)


@pytest.mark.parametrize("key", ["text", "body", "content"])
def test_the_three_text_field_spellings(key):
    """Accept each supported text field."""
    payload = read_document_payload({key: "hello"})
    assert (payload.text, payload.shape) == ("hello", "text-field")


def test_text_wins_over_body_when_a_producer_sends_both():
    assert read_document_payload({"body": "second", "text": "first"}).text == "first"


def test_the_plugin_agent_memory_shape():
    payload = read_document_payload({"kind": "agent-memory", "text": "# notes"})
    assert (payload.text, payload.shape) == ("# notes", "text-field")


def test_a_list_of_strings_joins_with_a_blank_line():
    payload = read_document_payload(["one", "two"])
    assert (payload.text, payload.shape) == ("one\n\ntwo", "string-list")


def test_a_list_of_records_joins_and_takes_the_first_string_ts():
    """The first timestamp applies to all records in the joined document."""
    payload = read_document_payload([{"body": "no ts"},
                                     {"ts": "2026-07-11T09:00:00.000Z", "body": "has ts"}])
    assert payload.text == "no ts\n\nhas ts"
    assert payload.ts == "2026-07-11T09:00:00.000Z"
    assert payload.shape == "object-list"


def test_base64_decodes_to_bytes():
    payload = read_document_payload({"encoding": "base64", "content": "JVBERi0xLjQK",
                                     "mediaType": "application/pdf", "filename": "a.pdf"})
    assert payload.blob == b"%PDF-1.4\n"
    assert (payload.shape, payload.media_type, payload.filename) == ("base64", "application/pdf", "a.pdf")


def test_invalid_base64_raises_because_it_is_corrupt_not_unrecognized():
    with pytest.raises(ValueError, match="not valid base64"):
        read_document_payload({"encoding": "base64", "content": "not!base64!"})


@pytest.mark.parametrize("data", [{"kind": "agent-memory"}, {}, [], 42, None, [1, 2, 3]])
def test_an_unrecognized_shape_is_reported_never_raised(data):
    payload = read_document_payload(data)
    assert payload.shape == "unknown"
    assert payload.text is None and payload.blob is None


def test_filename_falls_back_to_the_basename_of_path():
    payload = read_document_payload({"path": "handbook/runbooks/deploy.md", "text": "x"})
    assert payload.filename == "deploy.md"
    assert payload.path == "handbook/runbooks/deploy.md"


class TestDocumentKey:
    def test_path_is_preferred(self):
        assert document_key({"path": "notes.md", "id": "abc", "text": "x"}).startswith("notes.md")

    def test_id_is_used_when_there_is_no_path(self):
        assert document_key({"id": "abc", "text": "x"}) == "abc"

    def test_an_integer_id_is_a_perfectly_good_key(self):
        assert document_key({"id": 17, "text": "x"}) == "17"

    def test_no_producer_key_falls_back_to_a_content_hash(self):
        key = document_key({"text": "x"})
        assert len(key) == 16 and int(key, 16) >= 0

    def test_the_hash_is_stable_under_dict_order(self):
        """Redelivery of the same landed blob must produce the same id space, and JSON object
        order is not meaningful."""
        assert document_key({"a": 1, "text": "x"}) == document_key({"text": "x", "a": 1})

    def test_different_content_gets_a_different_key(self):
        assert document_key({"text": "x"}) != document_key({"text": "y"})

    def test_filename_alone_is_not_a_key(self):
        """Two directories routinely hold the same basename; keying on it would merge two
        unrelated documents into one id space and retract half of each on replay. So a payload
        carrying only a filename falls back to a content hash -- and two identical documents
        under the same filename in different directories are then honestly the same document,
        while two DIFFERENT ones are not."""
        key = document_key({"filename": "notes.md", "text": "x"})
        assert len(key) == 16 and "notes" not in key
        assert key != document_key({"filename": "notes.md", "text": "y"})


class TestSanitizeKey:
    def test_an_already_safe_key_is_untouched(self):
        assert sanitize_key("notes.md") == "notes.md"

    def test_structural_characters_are_replaced(self):
        sanitized = sanitize_key("a/b:c#d.md")
        assert ":" not in sanitized and "#" not in sanitized and "/" not in sanitized

    def test_sanitizing_keeps_distinctness_with_a_hash_suffix(self):
        """`a/b.md` and `a_b.md` both reduce to `a_b.md`; without the suffix they would share an
        id space and delete each other's nodes on replay."""
        assert sanitize_key("a/b.md") != sanitize_key("a_b.md")
        assert sanitize_key("a/b.md").startswith("a_b.md-")

    def test_a_long_key_is_truncated_but_stays_distinct(self):
        a, b = sanitize_key("x" * 200 + "a"), sanitize_key("x" * 200 + "b")
        assert len(a) <= 90 and a != b

    def test_nothing_usable_returns_empty_so_the_caller_hashes(self):
        assert sanitize_key("///") == ""
        assert len(document_key({"path": "///", "text": "x"})) == 16


def test_canonical_bytes_are_stable_across_key_order():
    """Canonical document bytes are independent of dictionary key order."""
    assert canonical_data_bytes({"b": 1, "a": 2}) == canonical_data_bytes({"a": 2, "b": 1})
    assert canonical_data_bytes({"t": "x"}) == canonical_data_bytes({"t": "x"})
    assert canonical_data_bytes(1.0) == b"1.0"          # Python's spelling; JS would say "1"
