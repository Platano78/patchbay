"""Tests for the image_search drop-in against a FAKE Brave endpoint and fake image host.
There is no Brave key in the test environment; the real API is not called.

    python3 -m pytest examples/tools/test_image_search.py -q
"""
from __future__ import annotations

import importlib
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import pytest
from PIL import Image


def _png():
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 10, 10)).save(buf, "PNG")
    return buf.getvalue()


class _Fake:
    def __init__(self):
        self.seen_token = None
        self.hits = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, data, ctype, code=200, extra=None):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                u = urlsplit(self.path)
                outer.hits.append(u.path)
                base = "http://127.0.0.1:%d" % outer.httpd.server_address[1]
                if u.path == "/search":
                    outer.seen_token = self.headers.get("X-Subscription-Token")
                    res = [{"properties": {"url": base + p}} for p in ("/page.html", "/huge.png", "/slow.png", "/ok.png")]
                    return self._send(json.dumps({"results": res}).encode(), "application/json")
                if u.path == "/page.html":
                    return self._send(b"<html>", "text/html")
                if u.path == "/huge.png":
                    return self._send(b"\0" * 5_500_000, "image/png")
                if u.path == "/slow.png":
                    time.sleep(1.5)
                    return self._send(b"not really an image", "image/png")
                if u.path == "/ok.png":
                    return self._send(_png(), "image/png")
                self._send(b"", "text/plain", 404)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = "http://127.0.0.1:%d" % self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


class _Media:
    def __init__(self):
        self.sent = []
        self.event = threading.Event()
        self.jobs = []

    def job_begin(self, kind, expect_s=None):
        self.jobs.append(("running", kind))
        return "abc123abc123"

    def job_end(self, job_id, result):
        self.jobs.append((result, job_id))

    def encode_square_jpeg(self, raw):
        from patches import client_media

        return client_media.encode_square_jpeg(raw)

    def send_image(self, raw, caption, source, *, job_id=None):
        self.sent.append((raw, caption, source, job_id))
        self.event.set()
        return True


@pytest.fixture
def fake():
    f = _Fake()
    yield f
    f.close()


def _load(monkeypatch, endpoint):
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "test-key")
    monkeypatch.setenv("BRAVE_IMAGE_SEARCH_URL", endpoint)
    from examples.tools import image_search

    mod = importlib.reload(image_search)
    mod._ALLOW_PRIVATE_HOSTS = True
    return mod


def test_not_offered_without_key(monkeypatch):
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    from examples.tools import image_search

    assert importlib.reload(image_search).TOOL_DEF is None


def test_skips_non_image_and_oversize_and_sends_first_good_one(monkeypatch, fake):
    mod = _load(monkeypatch, fake.url + "/search")
    media = _Media()
    monkeypatch.setattr(mod, "_media", lambda: media)
    t0 = time.time()
    out = mod.run("Knicks new jersey")
    assert time.time() - t0 < 1.0 and "looking" in out.lower()
    assert media.event.wait(10)
    raw, caption, source, job_id = media.sent[0]
    assert raw == _png() and caption == "Knicks new jersey" and source == "search"
    assert job_id == "abc123abc123" and media.jobs == [("running", "search")]
    assert fake.seen_token == "test-key"
    assert fake.hits.index("/page.html") < fake.hits.index("/ok.png")


def test_private_addresses_refused_by_default(monkeypatch, fake):
    mod = _load(monkeypatch, fake.url + "/search")
    mod._ALLOW_PRIVATE_HOSTS = False
    assert mod._download(fake.url + "/ok.png") is None
    assert fake.hits == []


def test_no_result_stays_quiet(monkeypatch, fake):
    mod = _load(monkeypatch, fake.url + "/nothing")
    media = _Media()
    monkeypatch.setattr(mod, "_media", lambda: media)
    mod.run("zzz")
    time.sleep(0.8)
    assert media.sent == []


# ---------------------------------------------------------------------------
# SSRF hardening: pinned connection, per-hop validation, bounded reads and DNS
# ---------------------------------------------------------------------------

import socket as _socket

_PUBLIC = "93.184.216.34"


class _FakeSock:
    def __init__(self, raw):
        self._raw = raw
        self.sent = b""

    def setsockopt(self, *a):
        pass

    def settimeout(self, *a):
        pass

    def sendall(self, data):
        self.sent += data

    def makefile(self, *a, **k):
        return io.BufferedReader(self._raw, buffer_size=65536)

    def close(self):
        pass


class _BytesRaw(io.RawIOBase):
    def __init__(self, data):
        self._b = io.BytesIO(data)

    def readable(self):
        return True

    def readinto(self, buf):
        return self._b.readinto(buf)


class _EndlessRaw(io.RawIOBase):
    """Headers, then an endless image body; counts what was pulled. Optional delay per read."""

    def __init__(self, delay=0.0):
        self._head = b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\n\r\n"
        self.body_read = 0
        self.delay = delay

    def readable(self):
        return True

    def readinto(self, buf):
        if self._head:
            n = min(len(buf), len(self._head))
            buf[:n] = self._head[:n]
            self._head = self._head[n:]
            return n
        time.sleep(self.delay)
        n = min(len(buf), 20_000_000 - self.body_read)
        buf[:n] = b"\0" * n
        self.body_read += n
        return n


def _strict(monkeypatch, mod, mapping):
    mod._ALLOW_PRIVATE_HOSTS = False
    lookups = []

    def fake(host, port, *a, **k):
        lookups.append(host)
        return [(_socket.AF_INET, _socket.SOCK_STREAM, 6, "", (mapping[host], port), b"")]

    monkeypatch.setattr(mod.socket, "getaddrinfo", fake)
    return lookups


def test_connection_is_pinned_to_the_validated_ip(monkeypatch):
    mod = _load(monkeypatch, "http://unused/")
    calls = []

    def rebinding(host, port, *a, **k):
        calls.append(host)
        ip = _PUBLIC if len(calls) == 1 else "127.0.0.1"
        return [(_socket.AF_INET, _socket.SOCK_STREAM, 6, "", (ip, port), b"")]

    mod._ALLOW_PRIVATE_HOSTS = False
    monkeypatch.setattr(mod.socket, "getaddrinfo", rebinding)
    dialled = []

    def create(address, *a, **k):
        dialled.append(address)
        raise OSError("stop: no network in tests")

    monkeypatch.setattr(mod.socket, "create_connection", create)
    assert mod._download("http://rebind.example/a.png") is None
    assert dialled == [(_PUBLIC, 80)] and len(calls) == 1


def test_redirect_to_private_address_is_refused(monkeypatch):
    mod = _load(monkeypatch, "http://unused/")
    _strict(monkeypatch, mod, {"pub.example": _PUBLIC, "internal.example": "10.0.0.5"})
    dialled = []

    def create(address, *a, **k):
        dialled.append(address)
        return _FakeSock(_BytesRaw(b"HTTP/1.1 302 Found\r\nLocation: http://internal.example/secret.png\r\nContent-Length: 0\r\n\r\n"))

    monkeypatch.setattr(mod.socket, "create_connection", create)
    assert mod._download("http://pub.example/a.png") is None
    assert dialled == [(_PUBLIC, 80)]  # the private hop was never dialled


def test_redirect_hop_is_pinned_to_its_own_ip(monkeypatch):
    mod = _load(monkeypatch, "http://unused/")
    _strict(monkeypatch, mod, {"a.example": _PUBLIC, "b.example": "8.8.8.8"})
    png = _png()
    socks = [
        _FakeSock(_BytesRaw(b"HTTP/1.1 302 Found\r\nLocation: http://b.example/x.png\r\nContent-Length: 0\r\n\r\n")),
        _FakeSock(_BytesRaw(b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: %d\r\n\r\n" % len(png) + png)),
    ]
    dialled = []

    def create(address, *a, **k):
        dialled.append(address)
        return socks[len(dialled) - 1]

    monkeypatch.setattr(mod.socket, "create_connection", create)
    assert mod._download("http://a.example/a.png") == png
    assert dialled == [(_PUBLIC, 80), ("8.8.8.8", 80)]
    assert b"Host: b.example" in socks[1].sent


def test_size_cap_stops_a_stream_midway(monkeypatch):
    mod = _load(monkeypatch, "http://unused/")
    _strict(monkeypatch, mod, {"big.example": _PUBLIC})
    raw = _EndlessRaw()
    monkeypatch.setattr(mod.socket, "create_connection", lambda *a, **k: _FakeSock(raw))
    assert mod._download("http://big.example/a.png") is None  # no Content-Length to trust
    assert raw.body_read < 5_000_000 + 200_000  # stopped at the cap, not at 20 MB


def test_deadline_covers_a_slow_read(monkeypatch):
    mod = _load(monkeypatch, "http://unused/")
    _strict(monkeypatch, mod, {"slow.example": _PUBLIC})
    mod._DOWNLOAD_S = 0.6
    raw = _EndlessRaw(delay=0.25)
    monkeypatch.setattr(mod.socket, "create_connection", lambda *a, **k: _FakeSock(raw))
    t0 = time.monotonic()
    assert mod._download("http://slow.example/a.png") is None
    assert time.monotonic() - t0 < 3.0


def test_deadline_covers_a_hung_dns_lookup(monkeypatch):
    mod = _load(monkeypatch, "http://unused/")
    mod._ALLOW_PRIVATE_HOSTS = False
    mod._DOWNLOAD_S = 0.4
    monkeypatch.setattr(mod.socket, "getaddrinfo", lambda *a, **k: time.sleep(3) or [])
    t0 = time.monotonic()
    assert mod._download("http://hang.example/a.png") is None
    assert time.monotonic() - t0 < 1.5
