"""Voice tool drop-in: "show me a picture of ..." from the web, shown on every client.

Uses the Brave image search API. The tool answers AT ONCE with a short line to speak; a
background thread takes the first search result that downloads as an image of at most 5 MB
within 8 s and hands it to client_media.send_image(source="search"). The voice reply never
waits on the download. On failure it logs and stays quiet.

Config (environment only):
  BRAVE_SEARCH_API_KEY  Brave Search API key. Unset = the tool is not offered.
  BRAVE_IMAGE_SEARCH_URL  override the endpoint (tests); default is Brave's image search.
"""
from __future__ import annotations

import http.client
import ipaddress
import json
import logging
import os
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

logger = logging.getLogger(__name__)

_KEY = os.environ.get("BRAVE_SEARCH_API_KEY", "").strip()
_ENDPOINT = os.environ.get("BRAVE_IMAGE_SEARCH_URL", "https://api.search.brave.com/res/v1/images/search")
_MAX_BYTES = 5_000_000
_DOWNLOAD_S = 8.0
_API_S = 8.0
_MAX_CANDIDATES = 8
_MAX_REDIRECTS = 3
_ALLOW_PRIVATE_HOSTS = False  # tests only: result URLs on private addresses are refused

TIMEOUT_S = 8.0
ARG_KEY = "query"
ARG_LABEL = "what to find a picture of"
TOOL_LABEL = "image search"
ACTIVITY_KIND = "search"
REQUIRED = True

# voice_tools skips a module whose TOOL_DEF is not a dict, so with no key the tool is not offered.
TOOL_DEF = (
    {
        "type": "function",
        "name": "image_search",
        "description": (
            "Find a picture on the web and show it on the user's screens, where they can keep or toss it. "
            "Use when they ask to see, show or pull up a picture or photo of a real thing, person, place or "
            "product ('show me the Knicks' new jersey'). For something imaginary use make_picture instead. "
            "You answer right away and the picture appears on its own."
        ),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to find, e.g. 'Knicks new jersey'."}},
            "required": ["query"],
        },
    }
    if _KEY
    else None
)

_STARTED = "Looking for that now, it'll pop up in a moment."


def _media():
    try:
        from speech_to_speech import client_media

        return client_media
    except ImportError:
        return None


def _resolve(host, port, remaining):
    """getaddrinfo bounded by `remaining` seconds (it has no timeout of its own). None on timeout."""
    box = {}

    def work():
        try:
            box["infos"] = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
        except Exception as e:  # noqa: BLE001
            box["err"] = e

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(max(0.0, remaining))
    return box.get("infos")


def _validate(url, deadline):
    """The address to connect to for `url`, or None. http(s) only, no credentials, and EVERY resolved
    address must be public (unless a test allows private hosts). The caller dials the returned IP, so
    nothing resolves the name a second time."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password:
        return None
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        return None
    infos = _resolve(parts.hostname, port, deadline - time.monotonic())
    if not infos:
        return None
    pinned = infos[0][4][0].split("%", 1)[0]
    for info in infos:
        try:
            addr = ipaddress.ip_address(info[4][0].split("%", 1)[0])
        except ValueError:
            return None
        if not _ALLOW_PRIVATE_HOSTS and addr.is_global is False:
            return None
    return pinned


def _search(query):
    url = _ENDPOINT + "?" + urllib.parse.urlencode({"q": query, "count": 10, "safesearch": "strict"})
    req = urllib.request.Request(url, headers={"X-Subscription-Token": _KEY, "Accept": "application/json"})
    data = json.loads(urllib.request.urlopen(req, timeout=_API_S).read())
    urls = []
    for r in data.get("results", []):
        u = (r.get("properties") or {}).get("url") or (r.get("thumbnail") or {}).get("src")
        if isinstance(u, str):
            urls.append(u)
    return urls[:_MAX_CANDIDATES]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # _download follows redirects itself so each hop is validated and pinned


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """Dials the validated IP, not the hostname; the Host header keeps the original name."""

    def __init__(self, *args, pinned_ip, **kwargs):
        super().__init__(*args, **kwargs)
        self._pinned_ip = pinned_ip

    def connect(self):
        self.sock = socket.create_connection((self._pinned_ip, self.port), self.timeout, self.source_address)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


class _PinnedHTTPSConnection(_PinnedHTTPConnection):
    default_port = http.client.HTTPS_PORT

    def __init__(self, *args, context, **kwargs):
        super().__init__(*args, **kwargs)
        self._context = context

    def connect(self):
        super().connect()
        self.sock = self._context.wrap_socket(self.sock, server_hostname=self.host)


def _pin_of(req):
    pin = getattr(req, "pinned_ip", None)
    if not pin:  # fail closed: never fall back to resolving the name
        raise urllib.error.URLError("no validated address for this request")
    return pin


class _PinnedHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        pin = _pin_of(req)
        return self.do_open(lambda host, **kw: _PinnedHTTPConnection(host, pinned_ip=pin, **kw), req)


class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        pin = _pin_of(req)
        ctx = ssl.create_default_context()
        return self.do_open(lambda host, **kw: _PinnedHTTPSConnection(host, pinned_ip=pin, context=ctx, **kw), req)


# ProxyHandler({}): an environment proxy would resolve and connect itself, defeating the pin.
_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}), _NoRedirect(), _PinnedHTTPHandler(), _PinnedHTTPSHandler()
)


def _download(url):
    """Image bytes (<= 5 MB) or None, all within one 8 s deadline covering DNS, connect and every
    read. Each redirect hop is validated and pinned on its own."""
    deadline = time.monotonic() + _DOWNLOAD_S
    current = url
    for _hop in range(_MAX_REDIRECTS + 1):
        pinned = _validate(current, deadline)
        remaining = deadline - time.monotonic()
        if pinned is None or remaining <= 0:
            return None
        req = urllib.request.Request(current, headers={"User-Agent": "Mozilla/5.0"})
        req.pinned_ip = pinned
        try:
            resp = _OPENER.open(req, timeout=remaining)
        except urllib.error.HTTPError as e:
            loc = e.headers.get("Location") if e.code in (301, 302, 303, 307, 308) else None
            e.close()
            if not loc:
                return None
            current = urllib.parse.urljoin(current, loc)
            continue
        except Exception as e:  # noqa: BLE001
            logger.debug("image_search: download failed %s: %r", url[:80], e)
            return None
        try:
            with resp:
                if not (resp.headers.get("Content-Type") or "").lower().startswith("image/"):
                    return None
                length = resp.headers.get("Content-Length")
                if length and length.isdigit() and int(length) > _MAX_BYTES:
                    return None
                buf = bytearray()
                while True:
                    if time.monotonic() >= deadline:
                        return None
                    chunk = resp.read(min(65536, _MAX_BYTES + 1 - len(buf)))
                    if not chunk:
                        break
                    buf += chunk
                    if len(buf) > _MAX_BYTES:
                        return None  # stop mid-stream, do not read the rest
                return bytes(buf) or None
        except Exception as e:  # noqa: BLE001
            logger.debug("image_search: read failed %s: %r", url[:80], e)
            return None
    return None


def _background(query, job_id=None):
    media = _media()
    try:
        if media is None:
            logger.warning("image_search: client_media unavailable; nothing to do")
            return
        for url in _search(query):
            raw = _download(url)
            if raw is None:
                continue
            try:
                media.encode_square_jpeg(raw)  # skip a result Pillow cannot read
            except ValueError:
                continue
            if not media.send_image(raw, query[:80], source="search", job_id=job_id) and job_id:
                media.job_end(job_id, "failed")
            return
        logger.warning("image_search: no usable image for %r", query)
    except Exception as e:  # noqa: BLE001
        logger.warning("image_search: failed: %r", e)
    if media is not None and job_id:
        media.job_end(job_id, "failed")


def run(query=None):
    query = (query or "").strip()
    if not query:
        return "What should I look for?"
    media = _media()
    job_id = media.job_begin("search", expect_s=24) if media is not None else None
    threading.Thread(target=_background, args=(query, job_id), name="image_search", daemon=True).start()
    return _STARTED
