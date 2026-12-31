"""Only an explicitly local stand-in may omit external model consent."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from cognition.engram_query.envelope import ContextEnvelope, EngramFields, ExperienceNodeFields
from cognition.engram_query.llm_answerer import (LOCAL_STANDIN_KEY, _http_post, _local_http_post,
                                                 resolve_answerer)
from cognition.llm_transport import ConsentError

STANDIN = "http://example-model:4200/api/v1"


@pytest.fixture(autouse=True)
def _no_acknowledgement(monkeypatch):
    for name in ("AUGENTA_ALLOW_EXTERNAL_MODEL", "EIQP_ALLOW_EXTERNAL_MODEL",
                 "EIQP_LLM_API_KEY", "OPENROUTER_API_KEY", "RECALL_ANSWER_INPUT_BUDGET"):
        monkeypatch.delenv(name, raising=False)


def _local(monkeypatch, endpoint):
    monkeypatch.setenv("EIQP_LLM_ENDPOINT", endpoint)
    return resolve_answerer({"local_only": True})


def test_a_local_standin_resolves_with_no_acknowledgement_and_no_key(monkeypatch):
    answerer = _local(monkeypatch, STANDIN)
    assert answerer.local_only is True
    assert answerer.endpoint == STANDIN
    assert answerer.api_key == LOCAL_STANDIN_KEY
    assert answerer._post is _local_http_post


def test_a_local_standin_never_carries_the_environments_real_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-provider-key")
    monkeypatch.setenv("EIQP_LLM_API_KEY", "test-answer-key")
    assert _local(monkeypatch, STANDIN).api_key == LOCAL_STANDIN_KEY


@pytest.mark.parametrize("endpoint", [
    "http://localhost:4200/api/v1",
    "http://127.0.0.1:4200/api/v1",
    "http://127.0.0.2:4200",
    "http://[::1]:4200/api/v1",
    "http://example-model:4200/api/v1",
    "http://example-model.example.svc:4200/api/v1",
    "http://EXAMPLE-MODEL.example.svc.cluster.local:4200/api/v1",
])
def test_loopback_and_cluster_internal_endpoints_are_local(monkeypatch, endpoint):
    assert _local(monkeypatch, endpoint).local_only is True


@pytest.mark.parametrize("endpoint", [
    "https://openrouter.ai/api/v1",          # a real provider, over https
    "http://openrouter.ai/api/v1",           # ... or plaintext: still a public name
    "http://example.com:4200",
    "http://8.8.8.8:4200",                   # a public address
    "http://10.0.0.5:4200",                  # a pod or node address: name the Service instead
    "http://standin.example.svc.evil.example", # a .svc label inside a public name
    "http://user@openrouter.ai/api/v1",
    "ftp://example-model:4200",
    "http://:4200",
    "http://134744072:4200",                 # inet_aton reads both of these as 8.8.8.8
    "http://0x08080808:4200",
    "http://standin.example.svc.:4200",      # an empty label
])
def test_anything_else_is_refused_before_it_could_skip_the_acknowledgement(monkeypatch, endpoint):
    with pytest.raises(RuntimeError, match="local-only answerer"):
        _local(monkeypatch, endpoint)


def test_the_default_endpoint_is_not_local(monkeypatch):
    """No `EIQP_LLM_ENDPOINT` means OpenRouter, which a local stand-in spec must refuse."""
    monkeypatch.delenv("EIQP_LLM_ENDPOINT", raising=False)
    with pytest.raises(RuntimeError, match="must be http://"):
        resolve_answerer({"local_only": True})


def test_without_the_flag_plaintext_is_still_refused(monkeypatch):
    monkeypatch.setenv("EIQP_LLM_ENDPOINT", STANDIN)
    monkeypatch.setenv("EIQP_LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AUGENTA_ALLOW_EXTERNAL_MODEL", "on")
    with pytest.raises(RuntimeError, match="must be https://"):
        resolve_answerer()


def test_without_the_flag_the_acknowledgement_still_applies(monkeypatch):
    monkeypatch.setenv("EIQP_LLM_ENDPOINT", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("EIQP_LLM_API_KEY", "sk-test")
    with pytest.raises(ConsentError):
        resolve_answerer()


class _Completion(BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):  # noqa: N802 -- http.server's spelling
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Completion.seen.append({"path": self.path, "auth": self.headers.get("Authorization"),
                                 "model": body.get("model")})
        payload = json.dumps({"choices": [{"message": {"content": "from the stand-in"},
                                           "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture
def loopback_standin():
    server = HTTPServer(("127.0.0.1", 0), _Completion)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _Completion.seen = []
    yield f"http://127.0.0.1:{server.server_port}/api/v1"
    server.shutdown()
    server.server_close()


def _envelope() -> ContextEnvelope:
    engram = EngramFields(engram_id="e001", born_t="2026-01-01T00:00:00Z",
                          summary="deployed the app", memory_class="procedural", changelog=[],
                          strength_history=[], contradiction=False, quality_verdict="good")
    node = ExperienceNodeFields(node_id="n1", text="installed the drawing app",
                                timestamp="2026-01-01T00:00:00Z", members=[], frame={},
                                metadata={})
    return ContextEnvelope(query="how did we install it?", matched_node_id="n1", match_score=0.9,
                           engram=engram, experience_nodes=[node])


def test_the_wire_call_crosses_as_local_with_egress_refused(monkeypatch, loopback_standin):
    """End to end through the real transport: `post_json` re-checks the acknowledgement at the
    point of egress, so this passes only because the call asserts `LOCAL`."""
    answerer = _local(monkeypatch, loopback_standin)
    assert answerer.answer("how did we install it?", _envelope()) == "from the stand-in"
    assert _Completion.seen == [{"path": "/api/v1/chat/completions",
                                 "auth": f"Bearer {LOCAL_STANDIN_KEY}",
                                 "model": answerer.model}]


def test_the_ordinary_seam_is_refused_at_the_wire_for_the_same_url(loopback_standin):
    """The control for the test above: the same URL through the non-local seam never connects."""
    with pytest.raises(ConsentError):
        _http_post(f"{loopback_standin}/chat/completions", {"model": "m"}, {}, 5.0)
    assert _Completion.seen == []
