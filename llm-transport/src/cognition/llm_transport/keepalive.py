"""Process-local HTTPS leases beneath urllib's proxy/redirect/error handlers.

Only fully consumed responses return to the bounded idle pool. A lease belongs to
one request until its response closes; concurrent callers never share a socket.
"""
from __future__ import annotations

import atexit
import http.client
import os
import ssl
import threading
import time
import urllib.error
import urllib.request

_MAX_IDLE = 32
_MAX_IDLE_PER_ORIGIN = 4
_IDLE_SECONDS = 60.0


class _Pool:
    def __init__(self):
        self.pid = os.getpid()
        self.lock = threading.Lock()
        self.idle = []
        self.connections = set()

    def take(self, key, create, *, fresh=False):
        with self.lock:
            now = time.monotonic()
            for entry in self.idle[:]:
                if now - entry[2] >= _IDLE_SECONDS:
                    self.idle.remove(entry)
                    self.connections.discard(entry[1])
                    entry[1].close()
            for entry in reversed(self.idle):
                if not fresh and entry[0] == key:
                    self.idle.remove(entry)
                    return entry[1], True
            connection = create()
            self.connections.add(connection)
            return connection, False

    def put(self, key, connection, reusable):
        if self.pid != os.getpid():
            connection.close()
            return
        with self.lock:
            if reusable and sum(e[0] == key for e in self.idle) < _MAX_IDLE_PER_ORIGIN:
                self.idle.append((key, connection, time.monotonic()))
                if len(self.idle) <= _MAX_IDLE:
                    return
                _, connection, _ = self.idle.pop(0)
            self.connections.discard(connection)
            connection.close()

    def close(self):
        # Also used after fork: do not acquire a lock a vanished thread may own.
        for connection in self.connections:
            connection.close()
        self.connections.clear()
        self.idle.clear()


class _Response:
    def __init__(self, response, connection, pool, key):
        self.response, self.connection, self.pool, self.key = response, connection, pool, key
        self.closed = False
        self.failed = False

    def __getattr__(self, name):
        return getattr(self.response, name)

    def read(self, *args):
        return self._reading(self.response.read, *args)

    def readline(self, *args):
        # A streamed body is read a line at a time (`transport.stream_json`); the same failure
        # handling as `read`, so a socket that broke mid-stream is never returned to the pool.
        return self._reading(self.response.readline, *args)

    def _reading(self, method, *args):
        try:
            return method(*args)
        except (OSError, http.client.HTTPException) as error:
            self.failed = True
            self.close()
            if isinstance(error, http.client.HTTPException):
                raise urllib.error.URLError(error) from error
            raise

    def close(self):
        if self.closed:
            return
        self.closed = True
        reusable = (not self.failed and self.response.isclosed() and not self.response.will_close
                    and self.connection.sock is not None)
        self.response.close()
        self.pool.put(self.key, self.connection, reusable)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class _HTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, request):
        headers = dict(request.unredirected_hdrs)
        headers.update({k: v for k, v in request.headers.items() if k not in headers})
        headers = {name.title(): value for name, value in headers.items()}
        tunnel_headers = {}
        if request._tunnel_host and "Proxy-Authorization" in headers:
            tunnel_headers["Proxy-Authorization"] = headers.pop("Proxy-Authorization")
        # A proxy tunnel and its credentials must never be reused for another origin.
        key = (request.host, request._tunnel_host, tuple(tunnel_headers.items()), self._context)
        pool = _POOL
        started = time.monotonic()

        def create():
            connection = http.client.HTTPSConnection(request.host, timeout=request.timeout,
                                                     context=self._context)
            if request._tunnel_host:
                connection.set_tunnel(request._tunnel_host, headers=tunnel_headers)
            return connection

        connection, reused = pool.take(key, create)
        timeout = request.timeout
        for attempt in range(2):
            connection.timeout = timeout
            if connection.sock is not None:
                connection.sock.settimeout(timeout)
            try:
                connection.request(request.get_method(), request.selector, request.data, headers,
                                   encode_chunked=request.has_header("Transfer-encoding"))
                response = connection.getresponse()
            except (OSError, http.client.HTTPException) as error:
                pool.put(key, connection, False)
                stale = isinstance(error, (BrokenPipeError, ConnectionResetError,
                                           http.client.RemoteDisconnected, ssl.SSLEOFError))
                if not (reused and attempt == 0 and stale):
                    raise urllib.error.URLError(error) from error
                # One stale-socket reconnect, not another provider retry or timeout budget.
                if request.timeout is not None:
                    timeout = request.timeout - (time.monotonic() - started)
                    if timeout <= 0:
                        raise urllib.error.URLError(TimeoutError("HTTPS reconnect timeout")) from error
                check = getattr(request, "_cognition_reconnect_check", None)
                if check:
                    check()
                connection, _ = pool.take(key, create, fresh=True)
                continue
            response.url = request.get_full_url()
            response.msg = response.reason
            return _Response(response, connection, pool, key)


_POOL = _Pool()
_OPENER = None
_OPENER_LOCK = threading.Lock()


def _after_fork():
    global _POOL, _OPENER, _OPENER_LOCK
    _POOL.close()
    _POOL = _Pool()
    _OPENER = None
    _OPENER_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)
atexit.register(lambda: _POOL.close())


def open_request(request, *, timeout):
    global _OPENER
    with _OPENER_LOCK:
        if _OPENER is None:
            _OPENER = urllib.request.build_opener(_HTTPSHandler())
        opener = _OPENER
    return opener.open(request, timeout=timeout)
