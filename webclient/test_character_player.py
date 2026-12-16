"""Browser tests for webclient/characters/player.mjs, the generic character player.

They load the player on webclient/characters/test-fixture/harness.html, served by
the real serve.py handler, and drive it against the checked-in fixture engine
(a tiny freestanding wasm: a square, not a character). Strangers need no clang.

Needs playwright and a Chromium, like test_webclient.py; skipped without them.
"""

import http.client
import json
import os
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

sync_api = pytest.importorskip("playwright.sync_api", reason="playwright not installed")

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "characters", "test-fixture")
BASE = "/characters/test-fixture/"
sys.path.insert(0, HERE)
import serve  # noqa: E402


@pytest.fixture(scope="module")
def server():
    class Quiet(serve.Handler):
        def log_message(self, *a):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Quiet)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1]
    httpd.shutdown()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as pw:
        try:
            b = pw.chromium.launch(headless=True)
        except Exception as e:  # no browser installed
            pytest.skip(f"no chromium (run `python3 -m playwright install chromium`): {e}")
        yield b
        b.close()


class Harness:
    def __init__(self, page, port):
        self.page, self.port, self.errors = page, port, []
        page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.requests = []
        self.console = []
        page.on("console", lambda m: self.console.append(m.text))
        page.on("request", lambda r: self.requests.append(r.url))

    def load(self, query=""):
        self.page.goto(f"http://127.0.0.1:{self.port}/characters/test-fixture/harness.html{query}")
        self.page.wait_for_function("() => window.harnessReady === true")

    def make(self, base=BASE, **opts):
        """Create window.P and wait for it to finish loading; returns current()."""
        return self.page.evaluate(
            """async ([base, opts]) => {
                window.CLK = { currentTime: 0 };
                const o = Object.assign({}, opts);
                if (base !== null) o.base = base;
                if (o.useClock) { o.audioCtx = window.CLK; delete o.useClock; }
                window.P = createCharacterPlayer(document.getElementById('mount'), o);
                await P.ready;
                return P.current();
            }""", [base, opts])

    def js(self, expr):
        return self.page.evaluate(expr)

    def frames(self, n=3):
        self.page.evaluate("n => new Promise(r => { const f = () => (--n <= 0 ? r() : requestAnimationFrame(f)); f(); })", n)

    def lit(self):
        """(non-black pixel count, centre pixel rgb) of the player's canvas."""
        return self.js("""() => {
            const c = document.querySelector('#mount canvas');
            const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
            let n = 0;
            for (let i = 0; i < d.length; i += 4) if (d[i] || d[i + 1] || d[i + 2]) n++;
            const m = (c.height >> 1) * c.width * 4 + (c.width >> 1) * 4;
            return [n, [d[m], d[m + 1], d[m + 2]]];
        }""")

    def hash(self):
        return self.js("() => P.hash()")

    def wait_hash_change(self, from_hash):
        self.page.wait_for_function("h => P.hash() !== h", arg=from_hash, timeout=5000)


@pytest.fixture
def h(browser, server):
    ctx = browser.new_context(viewport={"width": 400, "height": 400})
    hh = Harness(ctx.new_page(), server)
    hh.load()
    yield hh
    ctx.close()


def test_wasm_is_served_as_application_wasm(server):
    with urllib.request.urlopen(f"http://127.0.0.1:{server}/characters/test-fixture/fixture.wasm") as r:
        assert r.headers.get_content_type() == "application/wasm"
        assert r.read(4) == b"\0asm"


def test_fixtures_ship_and_are_small():
    for name in ("fixture.wasm", "fixture-badabi.wasm", "fixture-noextra.wasm", "fixture.c", "manifest.json",
                 "raster.fx", "vec.fx", "extra/manifest.json", "extra/side.fx"):
        assert os.path.isfile(os.path.join(FIX, name)), name
    for name in ("fixture.wasm", "fixture-badabi.wasm", "fixture-noextra.wasm"):
        assert os.path.getsize(os.path.join(FIX, name)) < 4096, name


def test_raster_fixture_draws_and_hash_follows_the_state(h):
    cur = h.make()
    assert cur == {"id": "ring", "name": "Ring", "kind": "vector"}  # manifest default
    assert h.js("() => P.choose('sq')") == "sq"
    assert h.js("() => P.current().kind") == "raster"
    h.js("() => { P.setPhase('listening'); P.setLevelDb(-50); P.start(); }")
    h.frames(4)
    lit, centre = h.lit()
    assert lit > 100
    # fixture palette index 2 (listening = phase 1) = RGB565 0x3A3F -> (57, 69, 255)
    assert centre == [57, 69, 255]
    assert h.js("() => P.hash()") != 0
    listening = h.hash()
    h.frames(3)
    assert h.hash() == listening  # a still state does not move on its own

    h.js("() => P.setPhase('speaking')")
    h.wait_hash_change(listening)
    a = h.hash()
    h.wait_hash_change(a)  # speaking animates frame to frame

    h.js("() => P.setPhase('listening')")
    h.frames(3)
    quiet = h.hash()
    assert quiet == listening
    h.js("() => P.setLevelDb(-6)")
    h.wait_hash_change(quiet)  # a louder level draws a bigger square
    loud_lit, _ = h.lit()
    assert loud_lit > lit
    assert h.errors == []


def test_vector_fixture_draws(h):
    h.make()
    assert h.js("() => P.choose('ring')") == "ring"
    assert h.js("() => P.current().kind") == "vector"
    h.js("() => { P.setPhase('listening'); P.setLevelDb(-30); P.start(); }")
    h.frames(3)
    lit, _ = h.lit()
    assert lit > 200
    assert h.hash() == 0  # vector kinds return 0 from ce_step
    h.js("() => P.setLevelDb(0)")
    h.frames(3)
    assert h.lit()[0] != lit  # the ring grew
    assert h.errors == []


def test_placeholder_when_there_is_no_manifest(h):
    assert h.make(base=BASE + "nothing-here/") is None
    assert h.js("() => P.characters()") == []
    h.js("() => { P.setPhase('listening'); P.setLevelDb(-50); P.start(); }")
    h.frames(3)
    small, _ = h.lit()
    assert small > 0
    h.js("() => P.setLevelDb(-5)")
    h.frames(3)
    assert h.lit()[0] > small  # the ring's radius follows the level
    assert h.hash() == 0
    assert h.js("() => P.current()") is None
    assert h.errors == []


def test_placeholder_uses_the_accent_and_dims_on_failure(h):
    h.js("() => document.getElementById('mount').style.setProperty('--accent', '#00ff00')")
    h.make(base=BASE + "nothing-here/")
    h.js("() => { P.setPhase('listening'); P.setLevelDb(-5); }")
    h.frames(2)
    n, _ = h.lit()
    assert n > 0
    green = h.js("""() => {
        const c = document.querySelector('#mount canvas');
        const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
        for (let i = 0; i < d.length; i += 4) if (d[i + 1] > 100) return [d[i], d[i + 1], d[i + 2]];
        return null; }""")
    assert green is not None and green[0] < 60 and green[2] < 60
    h.js("() => P.setPhase('failed')")
    h.frames(2)
    red = h.js("""() => {
        const c = document.querySelector('#mount canvas');
        const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
        for (let i = 0; i < d.length; i += 4) if (d[i] > 40) return [d[i], d[i + 1], d[i + 2]];
        return null; }""")
    assert red is not None and red[0] > red[1] and red[0] > red[2]


def _routed(h, manifest=None, engine=None, file=None):
    """Serve doctored versions of the fixture's manifest / engine / character file."""
    def fulfil(route, body, ctype):
        route.fulfill(status=200, body=body, content_type=ctype)

    if manifest is not None:
        h.page.route("**/test-fixture/manifest.json",
                     lambda r: fulfil(r, manifest if isinstance(manifest, (str, bytes)) else json.dumps(manifest),
                                      "application/json"))
    if engine == 404:
        h.page.route("**/test-fixture/fixture.wasm", lambda r: r.fulfill(status=404, body="no"))
    elif engine:
        data = open(os.path.join(FIX, engine), "rb").read()
        h.page.route("**/test-fixture/fixture.wasm", lambda r: fulfil(r, data, "application/wasm"))
    if file:
        h.page.route("**/test-fixture/raster.fx", lambda r: fulfil(r, file, "application/octet-stream"))


def _manifest(**kw):
    m = json.load(open(os.path.join(FIX, "manifest.json")))
    m.update(kw)
    return m


@pytest.mark.parametrize("case", ["bad-json", "wrong-version", "engine-404", "bad-abi", "open-error", "file-404"])
def test_placeholder_when_the_engine_or_manifest_is_unusable(h, case):
    if case == "bad-json":
        _routed(h, manifest="{ not json")
    elif case == "wrong-version":
        _routed(h, manifest=_manifest(v=2))
    elif case == "engine-404":
        _routed(h, engine=404)
    elif case == "bad-abi":
        _routed(h, engine="fixture-badabi.wasm")
    elif case == "open-error":
        _routed(h, file=b"X")  # fixture rejects files not starting with F
    else:
        h.page.route("**/test-fixture/raster.fx", lambda r: r.fulfill(status=404, body="no"))
    cur = h.make()
    if case in ("bad-json", "wrong-version", "engine-404", "bad-abi"):
        assert cur is None
        assert h.js("() => P.choose('sq')") is None
    else:  # the default (vector) character is fine; the broken one is not
        assert cur is not None
        assert h.js("() => P.choose('sq')") is None
    assert h.js("() => P.current()") is None
    h.js("() => { P.setPhase('thinking'); P.start(); }")
    h.frames(3)
    assert h.lit()[0] > 0  # the ring, not a blank or a throw
    assert h.errors == []


def test_auto_choose_by_persona_text_default_and_first(h):
    h.make()
    assert h.js("() => P.characters()") == [{"id": "sq", "name": "Square"}, {"id": "ring", "name": "Ring"}]
    assert h.js("""async () => { P.setPersonaText('You are a SQUARE voice.'); return await P.choose('auto'); }""") == "sq"
    assert h.js("""async () => { P.setPersonaText('hello there'); return await P.choose('auto'); }""") == "ring"  # default
    # an explicit pick is not overridden by persona text...
    assert h.js("() => P.choose('sq')") == "sq"
    h.js("() => P.setPersonaText('a ring person')")
    h.frames(2)
    assert h.js("() => P.current().id") == "sq"
    # ...until auto is asked for again, which then also follows later text changes
    assert h.js("() => P.choose('auto')") == "ring"
    h.js("() => P.setPersonaText('square')")
    h.page.wait_for_function("() => P.current() && P.current().id === 'sq'")
    assert h.errors == []


def test_auto_choose_falls_back_to_the_first_character_without_a_default(h):
    _routed(h, manifest=_manifest(default="nobody"))
    h.make()
    assert h.js("""async () => { P.setPersonaText('zzz'); return await P.choose('auto'); }""") == "sq"


def test_cross_origin_base_is_rejected(h):
    foreign = "http://203.0.113.9:9/characters/"
    assert h.make(base=foreign) is None
    assert h.make(base="//203.0.113.9:9/characters/") is None
    assert h.js("() => resolveBase({ base: 'http://203.0.113.9:9/x/' })") is None
    assert h.js("() => resolveBase({ base: '/characters/a' })").endswith("/characters/a/")
    assert not [u for u in h.requests if "203.0.113.9" in u]
    assert h.errors == []


def test_base_from_query_then_local_storage_then_default(h, server):
    origin = f"http://127.0.0.1:{server}"
    h.load("?characters=/characters/test-fixture/")
    assert h.js("() => resolveBase()") == f"{origin}/characters/test-fixture/"
    assert h.make(base=None)["id"] == "ring"  # no opts.base: the query decided
    h.load("?characters=http://203.0.113.9:9/")
    assert h.js("() => resolveBase()") is None  # a rejected query is not silently replaced
    h.load()
    h.js("() => localStorage.setItem('va-characters-base', '/characters/test-fixture')")
    assert h.js("() => resolveBase()") == f"{origin}/characters/test-fixture/"
    assert h.js("() => resolveBase({ base: '/characters/x/' })") == f"{origin}/characters/x/"  # opts win
    h.js("() => localStorage.removeItem('va-characters-base')")
    assert h.js("() => resolveBase()") == f"{origin}/characters/test-fixture/characters/local/"  # default is page-relative


def test_speaker_change_waits_for_the_audio_clock(h):
    h.make(useClock=True)
    h.js("() => P.choose('sq')")
    h.js("() => { P.setPhase('listening'); P.setLevelDb(-30); P.start(); }")
    h.frames(3)
    before = h.hash()
    h.js("() => P.setSpeaker('second', 5)")  # audio for this plays at ctx time 5
    h.frames(5)
    assert h.hash() == before
    h.js("() => { CLK.currentTime = 4.9; }")
    h.frames(3)
    assert h.hash() == before
    h.js("() => { CLK.currentTime = 5.0; }")
    h.wait_hash_change(before)
    shifted = h.hash()
    # null with a future time resets later; without a time it applies at once
    h.js("() => P.setSpeaker(null, 9)")
    h.frames(3)
    assert h.hash() == shifted
    h.js("() => { CLK.currentTime = 9.5; }")
    h.wait_hash_change(shifted)
    assert h.hash() == before
    h.js("() => P.setSpeaker('third')")
    h.wait_hash_change(before)
    assert h.errors == []


def test_stop_halts_the_loop_and_start_resumes_it(h):
    h.make()
    h.js("() => P.choose('sq')")
    h.js("() => { P.setPhase('speaking'); P.setLevelDb(-20); P.start(); }")
    h.wait_hash_change(0)
    first = h.hash()
    h.wait_hash_change(first)
    h.js("() => P.stop()")
    stopped = h.hash()
    h.page.wait_for_timeout(300)
    assert h.hash() == stopped
    h.js("() => P.start()")
    h.wait_hash_change(stopped)


def test_destroy_removes_the_canvas_and_the_player_stays_quiet_afterwards(h):
    h.make()
    h.js("() => { P.choose('sq'); P.start(); }")
    assert h.js("() => document.querySelectorAll('#mount canvas').length") == 1
    h.js("() => P.destroy()")
    assert h.js("() => document.querySelectorAll('#mount canvas').length") == 0
    h.js("() => { P.setPhase('speaking'); P.setPhase('nonsense'); P.setLevelDb(NaN); P.setSpeaker('x', 3); P.tap(.5, .5); P.start(); P.stop(); }")
    h.page.wait_for_timeout(150)
    assert h.errors == []


def test_garbage_input_is_harmless(h):
    h.make()
    h.js("() => { P.choose('sq'); P.setPhase('speaking'); P.setPersonaText(null); P.setSpeaker(42); P.tap('a', {}); P.setLevelDb('loud'); P.start(); }")
    h.wait_hash_change(0)
    assert h.errors == []


def test_round_mask_and_square_sizing(h):
    h.make(round=True)
    assert h.js("() => document.querySelector('#mount canvas').style.borderRadius") == "50%"
    w, hgt = h.js("() => { const c = document.querySelector('#mount canvas'); return [c.clientWidth, c.clientHeight]; }")
    assert (w, hgt) == (240, 240)
    h.js("() => { const m = document.getElementById('mount'); m.style.width = '200px'; m.style.height = '120px'; }")
    h.page.wait_for_function("() => document.querySelector('#mount canvas').clientWidth === 120")


SW_PROBE = """async (src) => {
    const listeners = {};
    const self_ = { location: { origin: location.origin }, addEventListener: (t, f) => { listeners[t] = f; } };
    new Function('self', 'caches', 'Response', src)(self_, { open: () => new Promise(() => {}) }, Response);
    const ask = (path) => { let responded = false;
        listeners.fetch({ request: { method: 'GET', url: location.origin + path, mode: 'no-cors', headers: new Headers() },
                          respondWith: () => { responded = true; } });
        return responded; };
    return { local: ask('/characters/local/engine.wasm'), localDeep: ask('/characters/local/x/y.bin'),
             fixture: ask('/characters/test-fixture/fixture.wasm'), models: ask('/models') };
}"""


def test_service_worker_leaves_installed_characters_uncached(h, server):
    src = urllib.request.urlopen(f"http://127.0.0.1:{server}/sw.js").read().decode()
    got = h.page.evaluate(SW_PROBE, src)
    assert got["local"] is False and got["localDeep"] is False  # network-only: respondWith never called
    assert got["models"] is False  # existing rule still holds
    assert got["fixture"] is True  # other static assets keep their stale-while-revalidate handling


def test_absent_install_manifest_is_an_empty_object_not_a_404(tmp_path, monkeypatch):
    """serve.py answers characters/local/manifest.json with 200 {} when nothing is installed (so the
    page load logs no 404), and with the file's own bytes once something is. HERE is pointed at a temp
    dir so a real install cannot decide the outcome."""
    monkeypatch.setattr(serve, "HERE", str(tmp_path))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1])
        conn.request("GET", "/characters/local/manifest.json")
        resp = conn.getresponse()
        assert (resp.status, resp.read()) == (200, b"{}")
        conn.request("GET", "/characters/local/other.json")  # only the manifest is special-cased
        resp = conn.getresponse(); resp.read()
        assert resp.status == 404
        (tmp_path / "characters" / "local").mkdir(parents=True)
        (tmp_path / "characters" / "local" / "manifest.json").write_text('{"v": 1}')
        conn.request("GET", "/characters/local/manifest.json")
        resp = conn.getresponse()
        assert (resp.status, json.loads(resp.read())) == (200, {"v": 1})
        conn.close()
    finally:
        httpd.shutdown()


def test_audio_clock_may_be_a_function_read_at_each_check(h):
    """opts.audioCtx as a getter: null until the page has a context, then used for deferral."""
    h.js("""async () => { window.CLK = null;
        window.P = createCharacterPlayer(document.getElementById('mount'), { base: '/characters/test-fixture/', audioCtx: () => window.CLK });
        await P.ready; await P.choose('sq'); }""")
    h.js("() => { P.setPhase('listening'); P.setLevelDb(-30); P.start(); }")
    h.frames(3)
    before = h.hash()
    h.js("() => { window.CLK = { currentTime: 0 }; P.setSpeaker('second', 5); }")
    h.frames(4)
    assert h.hash() == before
    h.js("() => { CLK.currentTime = 5; }")
    h.wait_hash_change(before)


def test_read_manifest_lists_characters_without_the_engine(h):
    got = h.js("() => import('/characters/player.mjs').then(m => m.readManifest({ base: '/characters/test-fixture/' }))")
    assert got == [{"id": "sq", "name": "Square"}, {"id": "ring", "name": "Ring"}]
    assert h.js("() => import('/characters/player.mjs').then(m => m.readManifest({ base: '/characters/nope/' }))") == []
    assert h.js("() => import('/characters/player.mjs').then(m => m.readManifest({ base: 'http://203.0.113.9:9/x/' }))") == []
    assert not [u for u in h.requests if u.endswith(".wasm")]


# ---- per-character side files (manifest "extra" -> ce_add_file before ce_open) ----
# extra/manifest.json: "side" (kind 9, opens only once ce_add_file got a 5-byte "side" file) and "plain" (kind 1).

EXTRA = BASE + "extra/"


def _drive(h):
    h.js("() => { P.setPhase('listening'); P.setLevelDb(-30); P.start(); }")
    h.frames(3)


def test_extra_file_is_fetched_and_handed_over_before_open(h):
    assert h.make(base=EXTRA)["id"] == "side"  # kind 9 opens only if ce_add_file got "side" first
    assert h.js("() => P.current().kind") == "raster"
    assert any(u.endswith("/test-fixture/extra/side.fx") for u in h.requests)
    _drive(h)
    with_side = h.hash()
    assert with_side != 0 and h.lit()[0] > 100
    assert h.js("() => P.choose('plain')") == "plain"  # same square without the side block
    _drive(h)
    assert h.hash() != with_side
    assert h.errors == []


@pytest.mark.parametrize("case", ["404", "wrong-bytes"])
def test_failing_extra_fails_that_character_and_keeps_the_fallback(h, case):
    if case == "404":
        h.page.route("**/extra/side.fx", lambda r: r.fulfill(status=404, body="no"))
    else:  # fetched fine, but ce_add_file returns < 0
        h.page.route("**/extra/side.fx", lambda r: r.fulfill(status=200, body=b"nope!"))
    assert h.make(base=EXTRA) is None  # the default character is the one that needs the file
    assert any(u.endswith("/extra/side.fx") for u in h.requests)  # it was tried, and that failed the character
    assert any("character side unavailable" in m for m in h.console)
    assert h.js("() => P.current()") is None  # placeholder, as for any failed open
    h.js("() => { P.setPhase('thinking'); P.start(); }")
    h.frames(3)
    assert h.lit()[0] > 0
    assert h.js("() => P.choose('plain')") == "plain"  # and the player carries on afterwards
    assert h.errors == []


def test_cross_origin_extra_is_rejected_and_never_requested(h):
    m = json.load(open(os.path.join(FIX, "extra", "manifest.json")))
    m["characters"][0]["extra"] = {"side": "http://203.0.113.9:9/side.fx"}
    h.page.route("**/extra/manifest.json", lambda r: r.fulfill(status=200, body=json.dumps(m), content_type="application/json"))
    assert h.make(base=EXTRA) is None
    assert h.js("() => P.current()") is None
    assert not [u for u in h.requests if "203.0.113.9" in u]
    assert any("rejected cross-origin URL" in m and "203.0.113.9" in m for m in h.console)
    assert h.js("() => P.choose('plain')") == "plain"
    assert h.errors == []


def test_engine_without_ce_add_file_opens_characters_that_have_no_extra(h):
    _routed(h, engine="fixture-noextra.wasm")
    assert h.js("() => fetch('/characters/test-fixture/fixture.wasm').then(r => r.arrayBuffer()).then(b => WebAssembly.compile(b)).then(m => WebAssembly.Module.exports(m).some(e => e.name === 'ce_add_file'))") is False
    # "side" cannot open on such an engine (the fixture's kind 9 needs the file), and the player does
    # not fetch an extra it cannot hand over; "plain" has no extra and opens as before
    assert h.make(base=EXTRA) is None
    assert h.js("() => P.choose('plain')") == "plain"
    _drive(h)
    assert h.hash() != 0
    assert not [u for u in h.requests if u.endswith("side.fx")]
    assert h.errors == []


# ---- level unit and memory growth ----

CAPTURE_ENGINE = """() => {
    const inst = WebAssembly.instantiate;
    window.ENGINES = [];
    WebAssembly.instantiate = async (...a) => {
        const r = await inst.apply(WebAssembly, a);
        window.ENGINES.push((r.instance || r).exports);
        return r;
    };
}"""


def test_level_reaches_the_engine_as_dbfs_times_8(h):
    h.js(CAPTURE_ENGINE)
    h.make()
    h.js("() => P.choose('sq')")
    h.js("() => { P.setPhase('listening'); P.setLevelDb(-20); P.start(); }")
    h.frames(3)
    assert h.js("() => ENGINES[ENGINES.length - 1].ce_dbg_level()") == -160  # the board's unit: dBFS x 8
    loud = h.lit()[0]
    h.js("() => P.setLevelDb(-60)")
    h.frames(3)
    assert h.js("() => ENGINES[ENGINES.length - 1].ce_dbg_level()") == -480
    quiet = h.lit()[0]
    assert loud > 4 * quiet  # -20 dB draws a clearly bigger square than -60 dB
    # the level is also sent when a character is switched in, not only on setLevelDb
    h.js("() => P.setLevelDb(-10)")
    h.js("() => P.choose('ring')")
    h.js("() => P.choose('sq')")
    assert h.js("() => ENGINES[ENGINES.length - 1].ce_dbg_level()") == -80
    assert h.errors == []


def test_drawing_survives_memory_growth(h):
    """The fixture grows its memory on every ce_alloc and on the first ce_step after a phase change,
    which detaches every earlier memory.buffer view."""
    h.js(CAPTURE_ENGINE)
    h.make()
    h.js("() => P.choose('sq')")
    h.js("() => { P.setPhase('listening'); P.setLevelDb(-30); P.setSpeaker('alpha'); P.start(); }")
    h.frames(3)
    pages = h.js("() => ENGINES[ENGINES.length - 1].memory.buffer.byteLength")
    for phase in ("speaking", "thinking", "listening", "speaking"):
        h.js(f"() => P.setPhase('{phase}')")
        h.frames(3)
        assert h.lit()[0] > 100, phase
    assert h.js("() => ENGINES[ENGINES.length - 1].memory.buffer.byteLength") > pages  # it did grow while drawing
    h.js("() => P.setSpeaker('beta')")  # a speaker name is written into engine memory after the growth
    h.frames(3)
    assert h.lit()[0] > 100
    h.js("() => P.choose('ring')")  # vector path reads ce_vec through a fresh view too
    h.js("() => { P.setPhase('thinking'); }")
    h.frames(3)
    assert h.lit()[0] > 100 and h.js("() => P.current().kind") == "vector"
    assert h.errors == []
