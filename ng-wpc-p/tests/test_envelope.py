"""The poison gate: what it accepts, what it refuses, and what it must NOT be wired into."""
import json
from pathlib import Path

import pytest

from cognition.ng_wpc_p import IdentitySynthesizer, process_experience
from cognition.ng_wpc_p.envelope import (DEFAULT_WORKSPACE, DOCUMENT_TYPES, document_writer,
                                         is_document_type, scope_of,
                                         validate_document_experience, validate_experience)

FIXTURES = Path(__file__).parent / "fixtures"


def _experience(name: str = "experience_codex.json") -> dict:
    return json.loads((FIXTURES / name).read_text())


def test_accepts_both_fixtures_unchanged():
    """Returns the SAME object, not a copy: `core.process_experience` consumes it natively and
    a defensive copy here would silently drop any key a newer producer added."""
    for name in ("experience_codex.json", "experience_claude.json"):
        exp = _experience(name)
        assert validate_experience(exp) is exp


def test_absent_type_is_a_trajectory():
    exp = _experience()
    del exp["type"]
    assert validate_experience(exp) is exp


@pytest.mark.parametrize("mutate, fragment", [
    (lambda e: e.update(v=1), "unsupported experience"),
    (lambda e: e.update(v=3), "unsupported experience"),
    (lambda e: e.pop("v"), "unsupported experience"),
    (lambda e: e.pop("routing"), "no immutable routing snapshot"),
    (lambda e: e.update(routing="not-a-dict"), "no immutable routing snapshot"),
    (lambda e: e.update(type="doc"), "unsupported experience type"),
    (lambda e: e.update(type="audio"), "unsupported experience type"),
    (lambda e: e.update(events=[]), "no events"),
    (lambda e: e.pop("events"), "no events"),
    (lambda e: e.update(events={"seq": 0}), "no events"),
])
def test_rejects_malformed_envelopes(mutate, fragment):
    exp = _experience()
    mutate(exp)
    with pytest.raises(ValueError, match=fragment):
        validate_experience(exp)


@pytest.mark.parametrize("key, value", [
    ("org", "org-someone-else"),
    ("workspace", "ns-someone-else"),
    ("connectorId", "link-someone-else"),
    ("connectorRevision", 99),
])
def test_rejects_attribution_that_contradicts_its_routing_snapshot(key, value):
    """The tenancy guard. Nothing downstream re-derives attribution -- `core._build_node`
    copies the flat keys straight onto every node's metadata -- so a flat/snapshot mismatch
    is only catchable here."""
    exp = _experience()
    exp[key] = value
    with pytest.raises(ValueError, match="does not match its routing snapshot"):
        validate_experience(exp)


def test_rejects_a_non_string_connector_id():
    exp = _experience()
    exp["connectorId"] = exp["routing"]["connectorId"] = None
    with pytest.raises(ValueError, match="does not match its routing snapshot"):
        validate_experience(exp)


def test_rejects_a_non_object():
    with pytest.raises(ValueError, match="must be a JSON object"):
        validate_experience(["not", "an", "object"])


def test_process_experience_does_not_validate():
    unvalidated = {"src": "bench", "sid": "s1", "v": 1,
                   "receivedAt": "2026-07-16T10:00:00.000Z",
                   "events": [{"seq": 0, "kind": "msg", "role": "user", "ts":
                               "2026-07-16T10:00:00.000Z",
                               "text": "The agent rebuilt the search index after the migration."}]}
    with pytest.raises(ValueError):
        validate_experience(unvalidated)
    # ...and yet the core handles it fine.
    result = process_experience(unvalidated, synthesizer=IdentitySynthesizer())
    assert [n["node_id"] for n in result.nodes] == ["bench:s1:0-0#0"]


def test_scope_of_matches_the_atc_default_for_an_absent_workspace():
    exp = _experience()
    # Deliberately NOT the fixture's own id, which is now `ws-default` — the same
    # string as DEFAULT_WORKSPACE. Asserting the fixture value here would pass
    # even if `scope_of` ignored a present workspace entirely and always fell
    # back, which is precisely the "silently split one workspace across two
    # scopes" failure this function exists to prevent.
    exp["workspace"] = "ws-elsewhere"
    assert scope_of(exp) == "org-demo:ws-elsewhere"
    del exp["workspace"]
    assert scope_of(exp) == f"org-demo:{DEFAULT_WORKSPACE}"


@pytest.mark.parametrize("org", [None, "", "   "])
def test_scope_of_refuses_an_experience_with_no_org(org):
    """No defensible default for a tenancy coordinate, unlike workspace."""
    exp = _experience()
    exp["org"] = org
    with pytest.raises(ValueError, match="cannot derive a scope coordinate"):
        scope_of(exp)


def test_scope_of_output_satisfies_the_embedder_batch_gate():
    """Check the input format accepted by ng_embedder.core.validate_batch."""
    import re
    shape = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._=-]{0,127}:[A-Za-z0-9][A-Za-z0-9._=-]{0,63}$")
    assert shape.fullmatch(scope_of(_experience()))


class TestDocumentGate:
    """`validate_document_experience`: the mirror image of the trajectory gate."""

    def _document(self, **overrides) -> dict:
        exp = _experience()
        exp.pop("events", None)
        exp.update({"type": "doc", "data": {"path": "a.md", "text": "x"}})
        exp.update(overrides)
        return exp

    @pytest.mark.parametrize("etype", ["doc", "document"])
    def test_accepts_both_spellings_unchanged(self, etype):
        """Both doc and document identify document records."""
        exp = self._document(type=etype)
        assert validate_document_experience(exp) is exp

    def test_refuses_a_trajectory(self):
        with pytest.raises(ValueError, match="the document path reads"):
            validate_document_experience(self._document(type="trajectory"))

    def test_refuses_an_absent_type(self):
        """An absent `type` is a TRAJECTORY by the wire contract's default, never a document."""
        exp = self._document()
        del exp["type"]
        with pytest.raises(ValueError, match="the document path reads"):
            validate_document_experience(exp)

    def test_refuses_events(self):
        with pytest.raises(ValueError, match="carries no events"):
            validate_document_experience(self._document(events=[{"seq": 1, "text": "x"}]))

    def test_refuses_a_missing_payload(self):
        with pytest.raises(ValueError, match="'data', which is absent"):
            validate_document_experience(self._document(data=None))

    def test_does_not_judge_the_payload_shape(self):
        assert validate_document_experience(self._document(data={"kind": "agent-memory"}))

    def test_still_enforces_the_routing_snapshot(self):
        with pytest.raises(ValueError, match="does not match its routing snapshot"):
            validate_document_experience(self._document(org="someone-else"))

    def test_still_enforces_the_version(self):
        with pytest.raises(ValueError, match="unsupported experience"):
            validate_document_experience(self._document(v=1))

    def test_the_trajectory_gate_still_refuses_a_document(self):
        with pytest.raises(ValueError, match="AT-WPC-P segments"):
            validate_experience(self._document())


class TestDocumentTypePredicate:
    @pytest.mark.parametrize("etype,expected", [
        ("doc", True), ("document", True), ("trajectory", False), (None, False),
        ("audio", False), ("", False),
    ])
    def test_is_document_type(self, etype, expected):
        assert is_document_type(etype) is expected

    def test_both_document_spellings_are_accepted(self):
        assert DOCUMENT_TYPES == {"doc", "document"}


class TestDocumentWriter:
    def test_a_person_is_the_writer_whatever_connector_carried_it(self):
        exp = _experience("experience_claude.json")      # routing.caller: user, user-demo
        assert document_writer(exp) == "user:user-demo"
        exp["connectorId"] = exp["routing"]["connectorId"] = "link-reconnected"
        assert document_writer(exp) == "user:user-demo"

    def test_a_user_without_an_org_is_still_the_writer(self):
        exp = _experience("experience_claude.json")
        exp["routing"]["caller"].pop("orgId")
        assert document_writer(exp) == "user:user-demo"

    def test_an_api_key_writes_as_its_connector(self):
        exp = _experience("experience_codex.json")       # routing.caller: api-key, key_demo
        assert document_writer(exp) == "connector:link-demo-codex"
        exp["routing"]["caller"]["apiKeyId"] = "key_rotated"
        assert document_writer(exp) == "connector:link-demo-codex"

    @pytest.mark.parametrize("user_id", [None, "", "   ", 42])
    def test_a_person_with_no_usable_user_id_falls_back_to_the_connector(self, user_id):
        exp = _experience("experience_claude.json")
        caller = exp["routing"]["caller"]
        if user_id is None:
            caller.pop("userId")
        else:
            caller["userId"] = user_id
        assert document_writer(exp) == "connector:link-demo-claude"

    @pytest.mark.parametrize("caller", [None, "user", {}, {"type": "service"}])
    def test_a_missing_or_unknown_caller_falls_back_to_the_connector(self, caller):
        exp = _experience("experience_claude.json")
        if caller is None:
            exp["routing"].pop("caller")
        else:
            exp["routing"]["caller"] = caller
        assert document_writer(exp) == "connector:link-demo-claude"


def test_direct_key_source_preserves_validation_and_writer_identity():
    exp = _experience()
    key = "test-direct-source"
    exp["connectorId"] = exp["routing"]["connectorId"] = key
    exp["routing"]["sourceType"] = "api-key"
    exp["routing"]["caller"] = {"type": "api-key", "apiKeyId": key}
    assert validate_experience(exp) is exp
    assert document_writer(exp) == f"api-key:{key}"
    from cognition.ng_wpc_p.core import attribution_of
    assert attribution_of(exp)[1] == f"api-key:{key}"
    exp["routing"]["caller"]["apiKeyId"] = "another-key"
    with pytest.raises(ValueError, match="invalid direct API-key attribution"):
        validate_experience(exp)
