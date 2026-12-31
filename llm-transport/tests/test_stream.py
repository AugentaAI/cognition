"""`stream_json`, the streaming twin of `post_json`, against a real local HTTP server.

Plain http to loopback with `local_only=True`, so the consent backstop is satisfied the way the
local model stand-in satisfies it; one case below checks that the backstop still runs first. The
pooled-HTTPS half (an abandoned stream is never pooled) is in `test_keepalive.py`, beside the TLS
fixture it needs.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from cognition.llm_transport import (ConsentError, TransportError, set_telemetry_hooks,
                                     stream_json)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _chunk(self, text: str) -> None:
        raw = text.encode("utf-8")
        self.wfile.write(f"{len(raw):x}\r\n".encode() + raw + b"\r\n")
        self.wfile.flush()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((body, dict(self.headers)))
        script = body.get("script", "events")
        if script == "status":
            raw = b'{"error":{"message":"synthetic provider reason"}}'
            self.send_response(body["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if script == "json":
            raw = json.dumps({"choices": [{"message": {"content": "whole"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            if script == "events":
                self._chunk(": OPENROUTER PROCESSING\n\n")
                self._chunk('data: {"n": 1}\n\n')
                # Split mid-event and CRLF framed: a parser that reads per chunk breaks here.
                self._chunk('data: {"n"')
                self._chunk(': 2}\r\n\r\n')
                self._chunk('event: ignored\ndata: {"n":\ndata: 3}\n\n')
                self._chunk("data: [DONE]\n\n")
                self._chunk('data: {"n": "after done"}\n\n')
            elif script == "endless":
                for n in range(400):
                    self._chunk(f'data: {{"n": {n}}}\n\n')
                    time.sleep(0.01)
            elif script == "silent":
                self._chunk('data: {"n": 1}\n\n')
                time.sleep(1.0)
                self._chunk('data: {"n": 2}\n\n')
            elif script == "cut":
                self._chunk('data: {"n": 1}\n\n')
                self.close_connection = True
                return
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except OSError:
            # The client went away mid-stream -- which is what the close tests want to see.
            self.server.disconnected.set()


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.daemon_threads = True
    srv.requests = []
    srv.disconnected = threading.Event()
    srv.url = f"http://127.0.0.1:{srv.server_port}/chat/completions"
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()
    thread.join(timeout=2)


def _stream(server, script, timeout=2.0, **body):
    return stream_json(server.url, {"script": script, "stream": True, **body},
                       {"Content-Type": "application/json"}, timeout, local_only=True)


def test_events_arrive_in_order_with_comments_as_heartbeats_and_done_ends_the_stream(server):
    assert list(_stream(server, "events")) == [None, {"n": 1}, {"n": 2}, {"n": 3}]


def test_a_provider_that_ignores_stream_true_yields_its_one_body(server):
    assert list(_stream(server, "json")) == [{"choices": [{"message": {"content": "whole"}}]}]


def test_nothing_is_sent_until_the_generator_is_started(server):
    stream = _stream(server, "events")
    time.sleep(0.05)
    assert server.requests == []
    next(stream)
    assert len(server.requests) == 1
    stream.close()


@pytest.mark.parametrize("status,retryable", [(429, True), (503, True), (400, False), (401, False)])
def test_a_status_before_the_body_is_classified_like_post_json(server, status, retryable):
    with pytest.raises(TransportError) as caught:
        next(_stream(server, "status", status=status))
    assert caught.value.status == status
    assert caught.value.retryable is retryable
    assert caught.value.provider_message == "synthetic provider reason"
    assert "synthetic provider reason" not in str(caught.value)


def test_closing_the_generator_part_way_closes_the_connection(server):
    stream = _stream(server, "endless")
    assert next(stream) == {"n": 0}
    stream.close()
    assert server.disconnected.wait(3.0), "the server kept streaming to a reader that had left"


def test_the_timeout_is_per_read_and_a_silent_stream_is_a_retryable_failure(server):
    stream = _stream(server, "silent", timeout=0.3)
    assert next(stream) == {"n": 1}
    with pytest.raises(TransportError) as caught:
        next(stream)
    assert caught.value.retryable and caught.value.status is None


def test_a_stream_the_server_cuts_short_simply_ends(server):
    """No `[DONE]` is not an error HERE: the transport does not know what the payloads mean. The
    answerer decides whether what it got amounts to an answer."""
    assert list(_stream(server, "cut")) == [{"n": 1}]


def test_the_consent_backstop_runs_before_any_connection(server, monkeypatch):
    for name in ("AUGENTA_ALLOW_EXTERNAL_MODEL", "EIQP_ALLOW_EXTERNAL_MODEL"):
        monkeypatch.delenv(name, raising=False)
    stream = stream_json("https://openrouter.example/api/v1/chat/completions", {}, {}, 1.0,
                         override_env="EIQP_ALLOW_EXTERNAL_MODEL")
    with pytest.raises(ConsentError):
        next(stream)


def test_the_model_span_is_held_open_until_the_stream_closes_and_traceparent_rides(server):
    entered = []

    class _Span:
        def __enter__(self):
            entered.append("enter")

        def __exit__(self, *args):
            entered.append("exit")

    traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    set_telemetry_hooks(lambda: traceparent, lambda _label: _Span())
    try:
        stream = _stream(server, "events")
        next(stream)
        next(stream)
        assert entered == ["enter"]
        stream.close()
        assert entered == ["enter", "exit"]
    finally:
        set_telemetry_hooks(None, None)
    assert server.requests[0][1]["Traceparent"] == traceparent
