"""Tests for the make_picture drop-in against a fake image server (no real network beyond localhost).

    python3 -m pytest examples/tools/test_make_picture.py -q
"""
from __future__ import annotations

import importlib
import io
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest
from PIL import Image


def _png():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 120, 200)).save(buf, "PNG")
    return buf.getvalue()


class _Fake:
    def __init__(self, lanes=None, job_delay=3.0, fail=False, fail_status="failed"):
        self.lanes = lanes if lanes is not None else {"rig": True, "pcreate": False}
        self.job_delay = job_delay
        self.fail = fail
        self.fail_status = fail_status
        self.posts = []
        self.view_queries = []
        self.born = None
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, body, ctype="application/json", code=200):
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                u = urlsplit(self.path)
                if u.path == "/api/lanes":
                    return self._send({"lanes": [{"id": k, "up": v, "able": {"flux3": True}} for k, v in outer.lanes.items()]})
                if u.path == "/api/engines":
                    return self._send({"image": {"modes": [{"id": "flux3", "available": True, "fields": [
                        {"id": "prompt", "default": "x"}, {"id": "width", "default": 1024}, {"id": "height", "default": 1024},
                        {"id": "seed", "default": 4242}, {"id": "steps", "default": 16}]}]}})
                if u.path == "/api/jobs":
                    done = outer.born is not None and time.time() - outer.born >= outer.job_delay
                    status = outer.fail_status if (done and outer.fail) else ("done" if done else "running")
                    other = {"id": "decoy0000000", "status": "done", "outputs": [{"filename": "WRONG.png", "subfolder": "", "type": "output", "media": "image"}]}
                    mine = {"id": "job123abc456", "status": status, "outputs": [{"filename": "a.png", "subfolder": "s", "type": "output", "media": "image"}]}
                    return self._send({"jobs": [other, mine]})
                if u.path == "/api/view":
                    outer.view_queries.append(parse_qs(u.query))
                    return self._send(_png(), "image/png")
                self._send({}, code=404)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                outer.posts.append((self.path, json.loads(self.rfile.read(n))))
                outer.born = time.time()
                self._send({"ok": True, "id": "job123abc456"})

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
        self.jobs.append(("running", kind, "abc123abc123"))
        self.expects = getattr(self, "expects", []) + [(kind, expect_s)]
        return "abc123abc123"

    def job_end(self, job_id, result):
        self.jobs.append((result, job_id))

    def send_image(self, raw, caption, source, *, job_id=None):
        self.sent.append((raw, caption, source, job_id))
        if job_id:
            self.jobs.append(("done", job_id))
        self.event.set()
        return True


def _load(monkeypatch, url, **env):
    monkeypatch.setenv("IMAGE_SERVER_URL", url)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    from examples.tools import make_picture

    mod = importlib.reload(make_picture)
    mod._POLL_S = 0.1
    return mod


@pytest.fixture
def fake():
    f = _Fake()
    yield f
    f.close()


def test_not_offered_without_server_url(monkeypatch):
    monkeypatch.delenv("IMAGE_SERVER_URL", raising=False)
    from examples.tools import make_picture

    mod = importlib.reload(make_picture)
    assert mod.TOOL_DEF is None


def test_returns_in_under_a_second_and_image_arrives_later(monkeypatch, fake):
    mod = _load(monkeypatch, fake.url)
    media = _Media()
    monkeypatch.setattr(mod, "_media", lambda: media)
    t0 = time.time()
    out = mod.run("a corgi astronaut")
    assert time.time() - t0 < 1.0
    assert "painting" in out.lower()
    assert media.sent == []  # fake takes 3 s to generate
    assert media.event.wait(10)
    raw, caption, source, job_id = media.sent[0]
    assert raw == _png() and caption == "a corgi astronaut" and source == "generated"
    assert job_id == "abc123abc123"
    assert media.jobs == [("running", "picture", "abc123abc123"), ("done", "abc123abc123")]
    assert time.time() - t0 >= 2.5


def test_request_shape_and_exact_job_id_view(monkeypatch, fake):
    fake.job_delay = 0.2
    mod = _load(monkeypatch, fake.url)
    media = _Media()
    monkeypatch.setattr(mod, "_media", lambda: media)
    mod.run("a lighthouse")
    assert media.event.wait(10)
    path, body = fake.posts[0]
    assert path == "/api/generate"
    assert body["lane"] == "rig" and body["kind"] == "image" and body["mode"] == "flux3"
    assert body["prompt"] == "a lighthouse" and body["width"] == 1024 and body["height"] == 1024 and body["steps"] == 16
    q = fake.view_queries[0]
    assert q["filename"] == ["a.png"] and q["subfolder"] == ["s"] and q["lane"] == ["rig"]  # not the decoy job's file


def test_offline_when_no_lane_up(monkeypatch):
    f = _Fake(lanes={"rig": False, "pcreate": False})
    try:
        mod = _load(monkeypatch, f.url)
        assert "offline" in mod.run("a cat").lower()
        assert f.posts == []  # never starts anything
    finally:
        f.close()


def test_lane_order_and_fallback(monkeypatch):
    f = _Fake(lanes={"rig": False, "pcreate": True}, job_delay=0.1)
    try:
        mod = _load(monkeypatch, f.url)
        media = _Media()
        monkeypatch.setattr(mod, "_media", lambda: media)
        mod.run("a cat")
        assert media.event.wait(10)
        assert f.posts[0][1]["lane"] == "pcreate"
    finally:
        f.close()


def test_failed_job_stays_quiet(monkeypatch):
    f = _Fake(job_delay=0.1, fail=True)
    try:
        mod = _load(monkeypatch, f.url)
        media = _Media()
        monkeypatch.setattr(mod, "_media", lambda: media)
        assert "painting" in mod.run("a cat").lower()
        assert media.event.wait(3) is False
        time.sleep(0.2)
        assert media.sent == []
        assert media.jobs[0][0:2] == ("running", "picture")
        assert media.jobs[-1] == ("failed", "abc123abc123")
    finally:
        f.close()


def test_unreachable_server_answers_offline(monkeypatch):
    mod = _load(monkeypatch, "http://127.0.0.1:9")
    assert "offline" in mod.run("a cat").lower()


def test_interrupted_job_is_terminal_and_quiet(monkeypatch):
    f = _Fake(job_delay=0.1, fail=True, fail_status="interrupted")
    try:
        mod = _load(monkeypatch, f.url, )
        media = _Media()
        monkeypatch.setattr(mod, "_media", lambda: media)
        t0 = time.time()
        with pytest.raises(RuntimeError, match="interrupted"):
            mod.generate("a cat", "rig", max_wait_s=30, poll_s=0.1)
        assert time.time() - t0 < 5  # did not poll to the 30 s limit
        assert media.sent == []
    finally:
        f.close()


def test_picture_uses_about_a_minute_in_description_and_spoken_line(monkeypatch):
    mod = _load(monkeypatch, "http://localhost/example")
    assert "about a minute" in mod._STARTED.lower()
    assert "few seconds" not in mod.TOOL_DEF["description"].lower()
    # The description must not quote a duration: a 12B stopped calling the tool when it read
    # "about a minute" (live probe 2026-12-03); the spoken line carries the honest timing.
    assert "minute" not in mod.TOOL_DEF["description"].lower()
    assert "always call it" in mod.TOOL_DEF["description"].lower()


# ---- songs, short videos and GIFs (forge mocked; never the live forge) ----------------------------


def _valid_url(url):
    """Python port of the phone app's MediaReady.validUrl (phone app)."""
    if len(url) > 1024:
        return False
    m = re.fullmatch(r"http://(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3}):3998/api/view(\?[A-Za-z0-9._~%&=+,:;/?@!*'()-]*)?", url)
    if not m:
        return False
    o = []
    for g in m.groups()[:4]:
        if not re.fullmatch(r"0|[1-9]\d{0,2}", g):
            return False
        o.append(int(g))
    if any(x > 255 for x in o):
        return False
    a, b = o[0], o[1]
    return a == 10 or (a == 172 and 16 <= b <= 31) or (a == 192 and b == 168) or (a == 100 and 64 <= b <= 127)


_OUTPUTS = {
    "song": [{"filename": "cover.png", "subfolder": "", "type": "output", "media": "image"},
             {"filename": "my song.mp3", "subfolder": "audio/x", "type": "output", "media": "audio"}],
    "ltx": [{"filename": "poster.png", "subfolder": "", "type": "output", "media": "image"},
            {"filename": "clip.mp4", "subfolder": "vid", "type": "output", "media": "video"}],
    "ltx_gif": [{"filename": "loop.gif", "subfolder": "g", "type": "output", "media": "image"}],
}
_SONG_FIELDS = [{"id": "tags", "default": "pop"}, {"id": "lyrics", "default": ""}, {"id": "bpm", "default": 138},
                {"id": "duration", "default": 120.0}, {"id": "seed", "default": 1}]


class _Forge:
    def __init__(self, lanes=None, job_delay=0.1, post_code=200, writer_reply=None, writer_fail=False, job_status="done"):
        self.lanes = lanes if lanes is not None else [
            {"id": "rig", "up": True, "running": 0, "pending": 0, "able": {"song": True, "ltx": True, "ltx_gif": True}},
            {"id": "pcreate", "up": False, "running": 0, "pending": 0, "able": {}}]
        self.job_delay, self.post_code, self.job_status = job_delay, post_code, job_status
        self.writer_reply, self.writer_fail = writer_reply, writer_fail
        self.posts, self.writer_calls, self.view_hits = [], [], 0
        self.born = {}
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, body, code=200):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                u = urlsplit(self.path)
                if u.path == "/api/lanes":
                    return self._send({"lanes": outer.lanes})
                if u.path == "/api/engines":
                    return self._send({
                        "audio": {"modes": [{"id": "song", "fields": _SONG_FIELDS}]},
                        "video": {"modes": [
                            {"id": "ltx", "fields": [{"id": "prompt", "default": ""}, {"id": "length", "default": 97},
                                                     {"id": "audio", "default": True}, {"id": "width", "default": 1024}]},
                            {"id": "ltx_gif", "fields": [{"id": "prompt", "default": ""}, {"id": "length", "default": 73},
                                                         {"id": "gif_fps", "default": 12}]}]},
                        "image": {"modes": []}})
                if u.path == "/api/jobs":
                    jobs = [{"id": "decoy0000000", "status": "done", "outputs": [{"filename": "WRONG.mp3", "media": "audio"}]}]
                    for jid, (mode, t0) in outer.born.items():
                        done = time.time() - t0 >= outer.job_delay
                        jobs.append({"id": jid, "status": outer.job_status if done else "running",
                                     "outputs": _OUTPUTS[mode] if done else []})
                    return self._send({"jobs": jobs})
                self._send({}, 404)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n))
                if self.path == "/v1/chat/completions":
                    outer.writer_calls.append(body)
                    if outer.writer_fail:
                        return self._send({"error": "down"}, 500)
                    return self._send({"choices": [{"message": {"content": outer.writer_reply}}]})
                outer.posts.append((self.path, body))
                if outer.post_code != 200:
                    return self._send({"error": "busy"}, outer.post_code)
                jid = "forgejob%04d" % len(outer.posts)
                outer.born[jid] = (body["mode"], time.time())
                self._send({"ok": True, "id": jid})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = "http://127.0.0.1:%d" % self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


class _MediaM(_Media):
    def __init__(self):
        super().__init__()
        self.ready = []

    def send_media_ready(self, kind, url, caption, job=""):
        self.ready.append((kind, url, caption, job))
        return True


GOOD_SONG = "TAGS: dreamy synth pop, warm, clear female vocals\nLYRICS:\n[Verse]\nOne\nTwo\n[Chorus]\nThree\nFour\n"


@pytest.fixture
def forge():
    f = _Forge()
    yield f
    f.close()


def _mload(monkeypatch, f, **env):
    env.setdefault("IMAGE_SERVER_PUBLIC_URL", "http://10.0.0.5:3998")
    mod = _load(monkeypatch, f.url, **env)
    mod._MEDIA_POLL_S = 0.05
    media = _MediaM()
    monkeypatch.setattr(mod, "_media", lambda: media)
    return mod, media


def _said(out):
    """The text a media line asks the model to speak (between the « » marks)."""
    assert out.startswith("Say the text between the « » marks now, exactly as written")
    return out[out.rindex("«") + 1:-1]


def _until(cond, s=10.0):
    end = time.time() + s
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def _finished(mod, media):
    return _until(lambda: mod._media_busy is None and any(j[0] in ("done", "failed") for j in media.jobs if len(j) == 2))


def test_tool_def_offers_kind_enum_and_keeps_picture_wording(monkeypatch):
    mod = _load(monkeypatch, "http://localhost/example")
    assert mod.TOOL_DEF["parameters"]["properties"]["kind"]["enum"] == ["picture", "song", "video", "gif"]
    assert mod.TOOL_DEF["parameters"]["required"] == ["idea"]
    d = mod.TOOL_DEF["description"].lower()
    assert "song" in d and "video" in d and "gif" in d and "minute" not in d and "always call it" in d


def test_media_not_set_up_without_a_phone_reachable_base(monkeypatch, forge):
    mod = _load(monkeypatch, forge.url)  # IMAGE_SERVER_URL is loopback, no public base
    monkeypatch.delenv("IMAGE_SERVER_PUBLIC_URL", raising=False)
    mod._PUBLIC_URL = ""
    assert _said(mod.run("a rainy day", kind="song")) == "Songs, videos and GIFs aren't set up here."
    assert forge.posts == [] and mod._media_busy is None


def test_public_base_rules(monkeypatch):
    mod = _load(monkeypatch, "http://10.0.0.7:3998")
    mod._PUBLIC_URL = ""
    assert mod._public_base() == "http://10.0.0.7:3998"  # IMAGE_SERVER_URL is itself usable
    for bad in ("http://127.0.0.1:3998", "https://10.0.0.7:3998", "http://example.com:3998", "http://8.8.8.8:3998",
                "http://172.32.0.1:3998", "http://10.0.0.7:3998/x", "http://10.0.0.07:3998"):
        mod._PUBLIC_URL = bad
        assert mod._public_base() is None, bad
    for good in ("http://10.0.0.7:3998", "http://172.16.0.1:3998", "http://192" ".168.4.4:3998", "http://100" ".64.0.9:3998"):
        mod._PUBLIC_URL = good
        assert mod._public_base() == good


def test_media_lane_is_strictly_up_and_able(monkeypatch):
    f = _Forge(lanes=[{"id": "rig", "up": True, "running": 0, "pending": 0, "able": {"flux3": True}},  # no "song" key
                      {"id": "pcreate", "up": True, "running": 0, "pending": 0, "able": {"song": True}}])
    try:
        mod, media = _mload(monkeypatch, f)
        assert _said(mod.run("a lullaby", kind="song")).startswith("Writing your song now")
        assert _finished(mod, media)
        assert f.posts[0][1]["lane"] == "pcreate"  # rig is up but not able for song
    finally:
        f.close()


def test_forge_off_line_when_no_lane_up(monkeypatch):
    f = _Forge(lanes=[{"id": "rig", "up": False, "able": {"song": True}}, {"id": "pcreate", "up": False, "able": {"song": True}}])
    try:
        mod, media = _mload(monkeypatch, f)
        assert _said(mod.run("a lullaby", kind="song")) == "The forge is off right now, try later."
        assert f.posts == [] and media.jobs == [] and mod._media_busy is None
    finally:
        f.close()


def test_forge_cant_line_when_up_but_not_able(monkeypatch):
    f = _Forge(lanes=[{"id": "rig", "up": True, "running": 0, "pending": 0, "able": {"song": False, "ltx": None}}])
    try:
        mod, media = _mload(monkeypatch, f)
        assert _said(mod.run("a clip", kind="video")) == "The forge can't make that right now."
        assert f.posts == [] and media.jobs == [] and mod._media_busy is None
    finally:
        f.close()


@pytest.mark.parametrize("running,pending", [(1, 0), (0, 2)])
def test_busy_line_and_nothing_submitted(monkeypatch, running, pending):
    f = _Forge(lanes=[{"id": "rig", "up": True, "running": running, "pending": pending, "able": {"ltx_gif": True}}])
    try:
        mod, media = _mload(monkeypatch, f)
        assert _said(mod.run("a dancing cat", kind="gif")) == "The forge is busy right now, try later."
        assert f.posts == [] and media.jobs == [] and mod._media_busy is None
    finally:
        f.close()


def test_one_media_job_at_a_time_and_released_after_failure(monkeypatch):
    f = _Forge(job_delay=0.4, job_status="failed")
    try:
        mod, media = _mload(monkeypatch, f)
        assert _said(mod.run("a lullaby", kind="song")).startswith("Writing your song")
        assert _said(mod.run("a clip", kind="video")) == "I'm still making your song."
        assert _until(lambda: len(f.posts) == 1)
        assert _finished(mod, media)
        assert media.jobs[-1] == ("failed", "abc123abc123") and media.ready == []
        assert _said(mod.run("a clip", kind="video")).startswith("Making your video now")  # released
        assert _finished(mod, media)
    finally:
        f.close()


def test_409_from_generate_fails_the_job_and_releases(monkeypatch):
    f = _Forge(post_code=409)
    try:
        mod, media = _mload(monkeypatch, f)
        assert _said(mod.run("a clip", kind="gif")).startswith("Making your GIF now")
        assert _finished(mod, media)
        assert media.jobs[-1] == ("failed", "abc123abc123") and media.ready == []
    finally:
        f.close()


def test_pictures_are_exempt_from_the_media_lock(monkeypatch, forge):
    mod, media = _mload(monkeypatch, forge)
    mod._media_busy = "song"
    forge.lanes[0]["able"]["flux3"] = True
    assert "painting" in mod.run("a cat").lower()


@pytest.mark.parametrize("kind,cap,mode,line,wait", [
    ("song", "audio", "song", "Writing your song now, it'll be on your phone in a few minutes.", 600.0),
    ("video", "video", "ltx", "Making your video now, it'll be on your phone in a few minutes.", 900.0),
    ("gif", "video", "ltx_gif", "Making your GIF now, it'll be on your phone in a few minutes.", 600.0),
])
def test_generate_values_line_and_expect_s_per_kind(monkeypatch, forge, kind, cap, mode, line, wait):
    mod, media = _mload(monkeypatch, forge)
    t0 = time.time()
    assert _said(mod.run("a cat on a skateboard", kind=kind)) == line
    assert time.time() - t0 < 1.0
    assert _finished(mod, media)
    path, body = forge.posts[0]
    assert path == "/api/generate" and body["lane"] == "rig" and body["kind"] == cap and body["mode"] == mode
    assert isinstance(body["seed"], int)
    if kind == "song":
        assert body["duration"] == 60 and body["bpm"] == 138  # override + merged default
        assert body["tags"] == "a cat on a skateboard, instrumental" and body["lyrics"] == ""
    elif kind == "video":
        assert body["prompt"] == "a cat on a skateboard" and body["length"] == 97 and body["audio"] is True and body["width"] == 1024
    else:
        assert body["prompt"] == "a cat on a skateboard" and body["length"] == 73 and body["gif_fps"] == 12
    assert media.expects == [(kind, wait)]


@pytest.mark.parametrize("kind,mime,name", [("song", "audio/mpeg", "my song.mp3"), ("video", "video/mp4", "clip.mp4"), ("gif", "image/gif", "loop.gif")])
def test_output_pick_and_media_ready_arguments(monkeypatch, forge, kind, mime, name):
    mod, media = _mload(monkeypatch, forge)
    mod.run("x" * 120, kind=kind)
    assert _finished(mod, media)
    assert media.jobs[-1] == ("done", "abc123abc123")
    k, url, caption, job = media.ready[0]
    assert k == kind and job == "forgejob0001" and caption == "x" * 80
    assert _valid_url(url)
    q = parse_qs(urlsplit(url).query)
    assert q["filename"] == [name] and q["lane"] == ["rig"] and q["dl"] == ["1"] and q["type"] == ["output"]
    assert url.startswith("http://10.0.0.5:3998/api/view?lane=rig&filename=")


def test_pick_output_rejects_a_missing_kind(monkeypatch, forge):
    mod = _load(monkeypatch, forge.url)
    assert mod._pick_output("song", [{"filename": "a.png", "media": "image"}]) is None
    assert mod._pick_output("gif", [{"filename": "a.mp4", "media": "video"}]) is None
    assert mod._pick_output("video", [{"filename": "a.mp4", "media": "video"}])["filename"] == "a.mp4"


def test_view_url_passes_the_app_validator_even_with_odd_filenames(monkeypatch, forge):
    mod = _load(monkeypatch, forge.url)
    url = mod._view_url("http://100" ".64.1.2:3998", "pcreate", {"filename": "Ünï & co's [1].mp3", "subfolder": "a b/c", "type": "output"})
    assert _valid_url(url)
    assert not _valid_url(url.replace("100" ".64.1.2", "127.0.0.1"))
    assert not _valid_url(url.replace(":3998", ":80"))


def test_song_writer_lyrics_flow_through(monkeypatch):
    f = _Forge(writer_reply=GOOD_SONG)
    try:
        mod, media = _mload(monkeypatch, f, SONG_WRITER_URL="PLACEHOLDER", SONG_WRITER_MODEL="m1")
        mod._WRITER_URL = f.url + "/v1/chat/completions"
        mod.run("a song about my cat", kind="song")
        assert _finished(mod, media)
        body = f.posts[0][1]
        assert body["tags"] == "dreamy synth pop, warm, clear female vocals"
        assert body["lyrics"].startswith("[Verse]") and "[Chorus]" in body["lyrics"] and body["duration"] == 60
        call = f.writer_calls[0]
        assert call["model"] == "m1" and call["max_tokens"] == 400
    finally:
        f.close()


def test_instrumental_request_never_calls_the_writer(monkeypatch):
    f = _Forge(writer_reply=GOOD_SONG)
    try:
        mod, media = _mload(monkeypatch, f)
        mod._WRITER_URL = f.url + "/v1/chat/completions"
        mod.run("instrumental rainy piano", kind="song")
        assert _finished(mod, media)
        assert f.writer_calls == []
        assert f.posts[0][1]["lyrics"] == "" and f.posts[0][1]["tags"] == "instrumental rainy piano, instrumental"
    finally:
        f.close()


def test_writer_failure_falls_back_to_instrumental(monkeypatch):
    f = _Forge(writer_fail=True)
    try:
        mod, media = _mload(monkeypatch, f)
        mod._WRITER_URL = f.url + "/v1/chat/completions"
        mod.run("a song about a dog", kind="song")
        assert _finished(mod, media)
        assert len(f.writer_calls) == 1
        assert f.posts[0][1]["lyrics"] == "" and f.posts[0][1]["tags"].endswith(", instrumental")
        assert media.ready  # it still arrives
    finally:
        f.close()


def test_clean_song_appends_a_voice_drops_directions_and_falls_back(monkeypatch):
    mod = _load(monkeypatch, "http://localhost/example")
    tags, lyrics = mod._clean_song(
        "TAGS: lo-fi hip hop, mellow\nLYRICS:\n[Verse]\n(soft piano intro)\nLine a\n(Whispered) Line b\n[Chorus]\nLine c\n", "idea")
    assert tags == "lo-fi hip hop, mellow, clear vocals"
    assert lyrics == "[Verse]\nLine a\n[Chorus]\nLine c"
    # a voice already named is left alone
    assert mod._clean_song(GOOD_SONG, "idea")[0] == "dreamy synth pop, warm, clear female vocals"
    # only one section with words -> instrumental
    one = "TAGS: pop, female vocals\nLYRICS:\n[Verse]\nLine a\n[Chorus]\n(only a direction)\n"
    assert mod._clean_song(one, "a cat") == ("a cat, instrumental", "")
    assert mod._clean_song("nonsense", "a cat") == ("a cat, instrumental", "")
    assert mod._clean_song("TAGS:\nLYRICS:\n[Verse]\na\n[Chorus]\nb", "a cat") == ("a cat, instrumental", "")


def test_cleaned_song_passes_the_forges_song_check_rules(monkeypatch):
    mod = _load(monkeypatch, "http://localhost/example")
    tags, lyrics = mod._clean_song("TAGS: folk\nLYRICS:\n[Verse]\na\n[Chorus]\nb\n", "x")
    assert mod._VOICE_RE.search(tags) and mod._sections_with_words(lyrics) >= 2
    assert not [l for l in lyrics.splitlines() if mod._DIRECTION_RE.match(l)]


def test_picture_run_signature_default_is_unchanged(monkeypatch, forge):
    mod, media = _mload(monkeypatch, forge)
    assert _said(mod.run("", kind="song")) == "What should the song be about?"
    assert mod.run("") == "What should the picture show?"
    assert "painting" in mod.run("a cat", kind="bogus").lower()  # an unknown kind is a picture


_SAY = "Say the text between the « » marks now, exactly as written, without reading the marks, and say nothing else about this request. «%s»"


def test_every_media_line_is_wrapped_to_be_spoken_verbatim(monkeypatch):
    f = _Forge(lanes=[{"id": "rig", "up": False, "able": {}}])
    try:
        mod, media = _mload(monkeypatch, f)
        assert mod.run("a frog", kind="gif") == _SAY % "The forge is off right now, try later."
        assert mod.run("", kind="song") == _SAY % "What should the song be about?"
        f.lanes[:] = [{"id": "rig", "up": True, "running": 0, "pending": 0, "able": {}}]
        assert mod.run("a frog", kind="gif") == _SAY % "The forge can't make that right now."
        f.lanes[:] = [{"id": "rig", "up": True, "running": 1, "pending": 0, "able": {"ltx_gif": True}}]
        assert mod.run("a frog", kind="gif") == _SAY % "The forge is busy right now, try later."
        mod._media_busy = "video"
        assert mod.run("a frog", kind="gif") == _SAY % "I'm still making your video."
        mod._media_busy = None
        mod._PUBLIC_URL = ""
        assert mod.run("a frog", kind="gif") == _SAY % "Songs, videos and GIFs aren't set up here."
    finally:
        f.close()


def test_started_line_is_wrapped_and_picture_lines_are_not(monkeypatch, forge):
    mod, media = _mload(monkeypatch, forge)
    assert mod.run("a frog", kind="gif") == _SAY % "Making your GIF now, it'll be on your phone in a few minutes."
    assert _finished(mod, media)
    assert mod.run("") == "What should the picture show?"
    assert "«" not in mod.run("a cat")
