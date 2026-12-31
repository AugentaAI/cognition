"""Real TLS connections, not mocked HTTPConnection calls."""
import concurrent.futures
import json
import multiprocessing
import os
import select
import socket
import ssl
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from cognition.llm_transport import TransportError, post_json, stream_json
from cognition.llm_transport import keepalive
from cognition.llm_transport.consent import ConsentError, PLATFORM_ENV


@pytest.fixture(scope="module")
def certificate(tmp_path_factory):
    root = tmp_path_factory.mktemp("model-tls")
    cert, key = root / "cert.pem", root / "key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                    "-keyout", str(key), "-out", str(cert), "-days", "1",
                    "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost"],
                   check=True, capture_output=True)
    return cert, key


@pytest.fixture
def tls_server(certificate, monkeypatch):
    cert, key = certificate
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        handshakes = 0
        calls = 0
        requests = []
        reset_once = False
        on_reset = None
        sockets = []
        guard = threading.Lock()

        def get_request(self):
            raw, address = super().get_request()
            try:
                connection = context.wrap_socket(raw, server_side=True)
            except Exception:
                raw.close()
                raise
            with self.guard:
                self.handshakes += 1
                self.sockets.append(connection)
            return connection, address

        def reset_idle(self):
            for connection in self.sockets:
                try:
                    connection.shutdown(socket.SHUT_RDWR)
                    connection.close()
                except OSError:
                    pass

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with self.server.guard:
                self.server.calls += 1
                self.server.requests.append((body, dict(self.headers), self.path))
                reset = body.get("reset_always") or (body.get("reset") and not self.server.reset_once)
                if reset:
                    self.server.reset_once = True
            if reset:
                if self.server.on_reset:
                    self.server.on_reset()
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_RDWR)
                return
            if body.get("redirect"):
                self.send_response(303)
                self.send_header("Location", "/redirected")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if body.get("sse"):
                # A chunked event stream, as OpenRouter sends one.
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                try:
                    for n in range(body["sse"]):
                        event = f'data: {{"n": {n}}}\n\n'.encode()
                        self.wfile.write(f"{len(event):x}\r\n".encode() + event + b"\r\n")
                        self.wfile.flush()
                        time.sleep(0.01)
                    done = b"data: [DONE]\n\n"
                    self.wfile.write(f"{len(done):x}\r\n".encode() + done + b"\r\n")
                    self.wfile.flush()
                    # A server that keeps trickling after `[DONE]`: one comment byte at a time,
                    # each well inside the client's per-read timeout.
                    for _ in range(body.get("trickle", 0)):
                        time.sleep(0.2)
                        self.wfile.write(b"1\r\n:\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    self.close_connection = True
                return
            time.sleep(body.get("delay", 0))
            raw = json.dumps({"echo": body}).encode()
            status = body.get("status", 200)
            if status != 200:
                raw = b'{"error":{"message":"synthetic provider reason"}}'
            self.send_response(status)
            self.send_header("Content-Length", str(len(raw) + (10 if body.get("truncated") else 0)))
            self.send_header("Content-Type", "application/json")
            self.send_header("Retry-After", "2")
            if body.get("truncated"):
                self.close_connection = True
            if body.get("close"):
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            try:
                self.wfile.write(raw)
                self.wfile.flush()
            except OSError:
                pass

        def do_GET(self):
            raw = b'{"redirected":true}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    monkeypatch.setenv("SSL_CERT_FILE", str(cert))
    monkeypatch.setenv("no_proxy", "localhost")
    keepalive._after_fork()
    server = Server(("localhost", 0), Handler)
    server.url = f"https://localhost:{server.server_port}/model?version=1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    keepalive._after_fork()
    server.reset_idle()
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


def call(server, body=None, timeout=2):
    return post_json(server.url, body or {}, {"Content-Type": "application/json",
                                            "Authorization": "Bearer fixture"}, timeout)


def test_repeated_calls_use_one_verified_tls_connection(tls_server):
    for n in range(6):
        assert call(tls_server, {"n": n}) == {"echo": {"n": n}}
    assert tls_server.handshakes == 1
    assert tls_server.calls == 6
    assert all(headers["Authorization"] == "Bearer fixture" and path == "/model?version=1"
               for _, headers, path in tls_server.requests)


def test_connection_counter_detects_the_previous_urllib_behavior(tls_server, certificate, monkeypatch):
    context = ssl.create_default_context(cafile=str(certificate[0]))
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=context))
    monkeypatch.setattr("cognition.llm_transport.transport._open_request", opener.open)
    for n in range(4):
        assert call(tls_server, {"n": n}) == {"echo": {"n": n}}
    assert tls_server.handshakes == 4


def test_a_dead_idle_socket_reconnects_once(tls_server):
    call(tls_server)
    tls_server.reset_idle()
    assert call(tls_server, {"n": 2}) == {"echo": {"n": 2}}
    assert tls_server.handshakes == 2


def test_reset_before_response_reconnects_once_but_not_again(tls_server):
    call(tls_server)
    assert call(tls_server, {"reset": True}) == {"echo": {"reset": True}}
    assert tls_server.handshakes == 2
    tls_server.reset_once = False
    assert call(tls_server, {"reset": True}) == {"echo": {"reset": True}}
    assert tls_server.handshakes == 3
    # A fresh connection failing before headers belongs to the caller's retry policy.
    keepalive._after_fork()
    tls_server.reset_once = False
    with pytest.raises(TransportError):
        call(tls_server, {"reset": True})
    assert tls_server.handshakes == 4


def test_server_close_is_not_retained(tls_server):
    call(tls_server, {"close": True})
    call(tls_server)
    assert tls_server.handshakes == 2


def test_reconnect_failure_does_not_start_a_third_attempt(tls_server):
    call(tls_server)
    with pytest.raises(TransportError):
        call(tls_server, {"reset_always": True})
    assert tls_server.handshakes == 2
    assert tls_server.calls == 3


def test_reconnect_rechecks_revoked_consent_before_egress(tls_server, monkeypatch):
    call(tls_server)
    tls_server.on_reset = lambda: monkeypatch.setenv(PLATFORM_ENV, "off")
    with pytest.raises(ConsentError):
        call(tls_server, {"reset": True})
    assert tls_server.handshakes == 1
    assert tls_server.calls == 2


def test_concurrent_calls_have_exclusive_leases_and_bounded_idle_retention(tls_server, monkeypatch):
    monkeypatch.setattr(keepalive, "_MAX_IDLE_PER_ORIGIN", 2)
    monkeypatch.setattr(keepalive, "_MAX_IDLE", 2)
    barrier = threading.Barrier(8)

    def worker(n):
        barrier.wait(timeout=5)
        return call(tls_server, {"n": n, "delay": .03})

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(worker, range(8)))
    assert results == [{"echo": {"n": n, "delay": .03}} for n in range(8)]
    assert tls_server.handshakes > 1
    assert len(keepalive._POOL.idle) == 2
    assert len(keepalive._POOL.connections) == 2


def _child_call(url, channel):
    try:
        result = post_json(url, {}, {}, 2)
        channel.send((os.getpid(), result))
    finally:
        channel.close()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork isolation is POSIX-specific")
def test_child_does_not_inherit_idle_connections_or_locked_pool(tls_server):
    call(tls_server)
    ctx = multiprocessing.get_context("fork")
    parent, child = ctx.Pipe(duplex=False)
    # A thread can own this lock at fork. The child must start with a fresh lock.
    with keepalive._POOL.lock:
        process = ctx.Process(target=_child_call, args=(tls_server.url, child))
        process.start()
    child.close()
    try:
        assert parent.poll(5), "child blocked on an inherited lock"
        pid, result = parent.recv()
        assert pid != os.getpid() and result == {"echo": {}}
        process.join(timeout=5)
        assert process.exitcode == 0
        assert tls_server.handshakes == 2
        call(tls_server)
        assert tls_server.handshakes == 2, "child invalidated the parent's connection"
    finally:
        if process.is_alive():
            process.kill()
            process.join()
        parent.close()


def test_consent_is_checked_again_with_an_idle_connection(tls_server, monkeypatch):
    call(tls_server)
    monkeypatch.setenv(PLATFORM_ENV, "off")
    with pytest.raises(ConsentError):
        call(tls_server)
    assert tls_server.calls == 1


def test_provider_error_classification_and_error_body_release(tls_server):
    with pytest.raises(TransportError) as caught:
        call(tls_server, {"status": 429})
    error = caught.value
    assert error.status == 429 and error.retryable and error.retry_after == 2
    assert error.provider_message == "synthetic provider reason"
    assert "synthetic provider reason" not in str(error)
    call(tls_server)
    assert tls_server.handshakes == 1


def test_reused_socket_gets_the_new_timeout_and_timeout_is_not_retried(tls_server):
    call(tls_server, timeout=None)
    started = time.monotonic()
    with pytest.raises(TransportError) as caught:
        call(tls_server, {"delay": .25}, timeout=.05)
    assert caught.value.retryable
    assert time.monotonic() - started < .2
    assert tls_server.handshakes == 1


def test_idle_expiry_closes_the_old_connection(tls_server, monkeypatch):
    call(tls_server)
    monkeypatch.setattr(keepalive, "_IDLE_SECONDS", 0)
    call(tls_server)
    assert tls_server.handshakes == 2


def test_a_truncated_response_discards_the_lease_without_replaying(tls_server):
    with pytest.raises(TransportError) as caught:
        call(tls_server, {"truncated": True})
    assert caught.value.retryable
    assert tls_server.calls == 1
    assert not keepalive._POOL.idle
    call(tls_server)
    assert tls_server.handshakes == 2


def test_certificate_verification_is_preserved(tls_server, monkeypatch):
    monkeypatch.delenv("SSL_CERT_FILE")
    keepalive._after_fork()
    with pytest.raises(TransportError, match="CERTIFICATE_VERIFY_FAILED"):
        call(tls_server)


def test_urllib_redirect_behavior_is_preserved(tls_server):
    assert call(tls_server, {"redirect": True}) == {"redirected": True}
    assert tls_server.handshakes == 1


def test_https_proxy_tunnel_is_reused_and_proxy_auth_stays_off_origin(tls_server, monkeypatch):
    class Proxy(BaseHTTPRequestHandler):
        connects = []

        def log_message(self, *args):
            pass

        def do_CONNECT(self):
            self.connects.append((self.path, self.headers.get("Proxy-Authorization")))
            host, port = self.path.rsplit(":", 1)
            with socket.create_connection((host, int(port)), timeout=2) as upstream:
                self.send_response(200)
                self.end_headers()
                while True:
                    readable, _, _ = select.select([self.connection, upstream], [], [], 2)
                    if not readable:
                        return
                    for source in readable:
                        raw = source.recv(65536)
                        if not raw:
                            return
                        (upstream if source is self.connection else self.connection).sendall(raw)

    proxy = ThreadingHTTPServer(("localhost", 0), Proxy)
    thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("no_proxy", "")
    monkeypatch.setenv("https_proxy", f"http://fixture:pass@localhost:{proxy.server_port}")
    keepalive._after_fork()
    try:
        call(tls_server, {"n": 1})
        call(tls_server, {"n": 2})
        assert tls_server.handshakes == 1
        assert Proxy.connects == [(f"localhost:{tls_server.server_port}", "Basic Zml4dHVyZTpwYXNz")]
        assert all("Proxy-Authorization" not in headers for _, headers, _ in tls_server.requests)
    finally:
        keepalive._after_fork()
        proxy.shutdown()
        proxy.server_close()
        thread.join(timeout=2)


def _stream(server, events, **body):
    return stream_json(server.url, {"sse": events, **body},
                       {"Content-Type": "application/json", "Authorization": "Bearer fixture"}, 2)


def test_a_stream_ends_at_done_even_when_the_server_keeps_trickling(tls_server):
    """`[DONE]` is the end. Reading on to the body's terminating chunk is bounded only per byte,
    so a server trickling after it would hold a finished answer -- and its deadline -- hostage.
    The cost is that a stream's connection is closed rather than pooled."""
    started = time.monotonic()
    assert list(_stream(tls_server, 3, trickle=15)) == [{"n": 0}, {"n": 1}, {"n": 2}]
    assert time.monotonic() - started < 1.5
    assert not keepalive._POOL.idle
    call(tls_server)
    assert tls_server.handshakes == 2


def test_an_abandoned_stream_is_never_pooled(tls_server):
    """closing a stream part-way must close its socket -- that is what tells the provider
    to stop generating -- and a half-read response on a pooled socket would hand the next caller
    the rest of somebody else's stream."""
    stream = _stream(tls_server, 200)
    assert next(stream) == {"n": 0}
    stream.close()
    assert not keepalive._POOL.idle
    call(tls_server)
    assert tls_server.handshakes == 2
