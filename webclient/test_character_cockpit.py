"""The cockpit's character pane (index.html) driving characters/player.mjs.

A real Chromium with a fake microphone loads index.html from serve.py's handler
against the stub control socket from test_webclient.py. The character base is
the checked-in fixture engine (a square and a ring), so no private files are
involved. These tests pin the wiring: the phase feed, speaker timing, levels,
the Character select, and collapse. The player itself is covered by
test_character_player.py.
"""

import json
import math
import os
import struct
import sys
import threading
from http.server import ThreadingHTTPServer

import pytest

sync_api = pytest.importorskip("playwright.sync_api", reason="playwright not installed")
pytest.importorskip("websockets", reason="websockets not installed")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import serve  # noqa: E402
from test_webclient import StubControlServer, _hold  # noqa: E402

FIXTURE_BASE = "/characters/test-fixture/"

# Record every AudioBufferSourceNode.start(when), the way the cockpit schedules reply chunks.
RECORD_STARTS = """
window.__starts = [];
const __start = AudioBufferSourceNode.prototype.start;
AudioBufferSourceNode.prototype.start = function (when, ...rest) { window.__starts.push(when); return __start.call(this, when, ...rest); };
"""
# Wrap the player's setters once it exists, recording what the cockpit feeds it.
WRAP_PLAYER = """() => {
    window.__fed = { phases: [], levels: [], speakers: [], taps: [] };
    const p = characterPlayer, f = window.__fed;
    const sp = p.setPhase, sl = p.setLevelDb, ss = p.setSpeaker, st = p.tap;
    p.setPhase = (n) => { f.phases.push(n); return sp(n); };
    p.setLevelDb = (d) => { f.levels.push(d); return sl(d); };
    p.setSpeaker = (n, t) => { f.speakers.push([n, t === undefined ? null : t]); return ss(n, t); };
    p.tap = (x, y) => { f.taps.push([x, y]); return st(x, y); };
    characterLastPhase = null; // so the next tick feeds the current phase through the wrapper
}"""


@pytest.fixture(scope="module")
def web():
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
            b = pw.chromium.launch(headless=True, args=[
                "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
                "--autoplay-policy=no-user-gesture-required"])
        except Exception as e:
            pytest.skip(f"no chromium (run `python3 -m playwright install chromium`): {e}")
        yield b
        b.close()


class Cockpit:
    def __init__(self, browser, web, init="", pre_nav=None):
        self.server = StubControlServer()
        self.server.start()
        self.ctx = browser.new_context(permissions=["microphone"], viewport={"width": 1280, "height": 900})
        self.page = self.ctx.new_page()
        self.errors, self.requests = [], []
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.page.on("request", lambda r: self.requests.append(r.url))
        self.page.add_init_script(
            f"localStorage.setItem('va-ws-url', 'ws://127.0.0.1:{self.server.port}');"
            f"localStorage.setItem('va-characters-base', '{FIXTURE_BASE}');"
            "try{localStorage.setItem('va-firstrun-done','1')}catch(e){}" + RECORD_STARTS + init)
        self.web = web
        self.url = f"http://127.0.0.1:{web}/index.html"

    def open(self, wait_player=True):
        self.page.goto(self.url)
        self.page.wait_for_function("() => ws && ws.readyState === 1", timeout=15000)
        if wait_player:
            self.page.wait_for_function("() => characterPlayer && characterPlayer.current()", timeout=10000)
        return self

    def js(self, expr, arg=None):
        return self.page.evaluate(expr, arg)

    def wait(self, expr, timeout=8000):
        self.page.wait_for_function(expr, timeout=timeout)

    def close(self):
        self.ctx.close()
        self.server.stop()


@pytest.fixture
def cockpit(browser, web):
    made = []

    def make(init="", **kw):
        c = Cockpit(browser, web, init, **kw)
        made.append(c)
        return c

    yield make
    for c in made:
        c.close()


def send_pcm(server, seconds, amp=0.5, freq=440):
    """A TTS chunk: 16 kHz mono int16. A sine, so the level meter has something to read."""
    import asyncio
    n = int(16000 * seconds)
    data = struct.pack(f"<{n}h", *(int(amp * 32767 * math.sin(2 * math.pi * freq * i / 16000)) for i in range(n)))
    asyncio.run_coroutine_threadsafe(server._client.send(data), server._loop).result(timeout=5)


def test_the_old_avatar_stack_is_gone(cockpit):
    c = cockpit().open()
    assert c.js("() => document.querySelector('script[type=importmap]')") is None
    assert not [u for u in c.requests if "/avatar/" in u or "three" in u.lower()]
    assert c.js("() => document.getElementById('avatarSelect')") is None
    assert c.js("() => document.getElementById('avatarFallback')") is None
    assert c.js("() => !!document.querySelector('#avatarMount canvas')") is True
    assert c.errors == []


def test_phase_feed_follows_a_scripted_turn(cockpit):
    c = cockpit("localStorage.setItem('va-character','sq');").open()
    c.js(WRAP_PLAYER)
    c.wait("() => __fed.phases.length >= 1")
    _hold(c.page, "#ptt")
    c.wait("() => __fed.phases.includes('listening')")
    c.page.mouse.up()
    c.wait("() => __fed.phases.includes('thinking')")
    send_pcm(c.server, 1.0)
    c.wait("() => __fed.phases.includes('speaking')")
    c.server.send({"type": "assistant_text", "text": "hello"})  # the frame that ends the turn
    c.wait("() => __fed.phases[__fed.phases.length - 1] === 'idle'", timeout=10000)
    seq = c.js("() => __fed.phases")
    # collapse repeats, then the turn is the ordered subsequence we scripted
    order = [p for i, p in enumerate(seq) if i == 0 or p != seq[i - 1]]
    want = ["listening", "thinking", "speaking", "idle"]
    it = iter(order)
    assert all(any(p == w for p in it) for w in want), order
    assert c.errors == []


def test_connection_states_map_to_phases(cockpit):
    c = cockpit().open()
    c.js(WRAP_PLAYER)
    for state, text, phase in (("connecting", "connecting…", "connecting"),
                               ("error", "disconnected — retrying", "link_lost"),
                               ("error", "can't reach ws://x", "failed"),
                               ("connected", "connected", "idle")):
        c.js("([s, t]) => setStatus(s, t)", [state, text])
        c.wait(f"() => __fed.phases[__fed.phases.length - 1] === '{phase}'")
    # a wake-word "asleep" line reuses the connecting dot but is not a connection state
    c.js("() => setStatus('connecting', 'zzz — say \"x\" to wake')")
    c.page.wait_for_timeout(200)
    assert c.js("() => characterPhase()") == "idle"


def test_levels_come_from_the_mic_and_the_playback_tap(cockpit):
    c = cockpit().open()
    c.js(WRAP_PLAYER)
    _hold(c.page, "#ptt")
    c.wait("() => __fed.phases.includes('listening')")
    c.wait("() => __fed.levels.some(d => d > -60 && d < 0)")  # the fake mic beeps; mic RMS in dBFS
    c.page.mouse.up()
    c.js("() => { __fed.levels.length = 0; }")
    send_pcm(c.server, 1.0, amp=0.5)
    c.wait("() => __fed.phases.includes('speaking')")
    c.wait("() => __fed.levels.some(d => d > -20 && d < 0)")  # a 0.5-amplitude sine is about -9 dBFS


def test_speaker_frame_switches_at_the_next_chunks_start_time(cockpit):
    c = cockpit().open()
    c.js(WRAP_PLAYER)
    c.server.send({"type": "speaker", "name": "alpha"})
    c.page.wait_for_timeout(150)
    assert c.js("() => __fed.speakers") == []  # nothing scheduled yet: the name waits for audio
    send_pcm(c.server, 0.5)
    c.wait("() => __starts.length >= 1 && __fed.speakers.length >= 1")
    send_pcm(c.server, 0.5)  # a second chunk of the same speaker: no new switch
    c.server.send({"type": "speaker", "name": "beta"})
    send_pcm(c.server, 0.5)
    c.wait("() => __starts.length >= 3 && __fed.speakers.length >= 2")
    fed, starts = c.js("() => [__fed.speakers, __starts]")
    assert fed[0] == ["alpha", starts[0]]
    assert fed[1] == ["beta", starts[2]]
    assert starts[2] > starts[1] > starts[0]
    # the reply ends: back to the persona's own voice
    c.wait("() => __fed.speakers.some(s => s[0] === null)", timeout=10000)
    assert c.js("() => __fed.speakers[__fed.speakers.length - 1]") == [None, None]
    assert c.errors == []


def test_speaker_frame_is_dropped_while_a_barge_in_is_pending(cockpit):
    c = cockpit().open()
    c.js(WRAP_PLAYER)
    c.js("() => { bargeInDropping = true; }")
    c.server.send({"type": "speaker", "name": "ghost"})
    c.page.wait_for_timeout(150)
    c.js("() => { bargeInDropping = false; }")
    send_pcm(c.server, 0.3)
    c.page.wait_for_timeout(300)
    assert not any(s[0] == "ghost" for s in c.js("() => __fed.speakers"))


def _config(c, **kw):
    for _ in range(100):  # the socket the page just (re)opened may not be registered server-side yet
        if c.server._client is not None:
            break
        c.page.wait_for_timeout(50)
    frame = dict(c.server._state_frame(), **kw)
    c.server.send(frame)


def test_character_select_lists_the_manifest_and_persists(cockpit):
    c = cockpit().open()
    opts = c.js("() => Array.from(characterSelect.options).map(o => [o.value, o.textContent])")
    assert opts == [["auto", "Auto (follows persona)"], ["sq", "Square"], ["ring", "Ring"]]
    assert c.js("() => characterSelect.value") == "auto"
    assert c.js("() => localStorage.getItem('va-character')") is None  # default is not written
    c.js("() => { characterSelect.value = 'sq'; characterSelect.dispatchEvent(new Event('change')); }")
    assert c.js("() => localStorage.getItem('va-character')") == "sq"
    c.wait("() => characterPlayer.current().id === 'sq'")
    # a reload restores the explicit pick, and persona text does not override it
    c.page.reload()
    c.page.wait_for_function("() => characterPlayer && characterPlayer.current()", timeout=10000)
    assert c.js("() => characterPlayer.current().id") == "sq"
    assert c.js("() => characterSelect.value") == "sq"
    c.page.wait_for_function("() => ws && ws.readyState === 1")
    _config(c, persona="you are a ring person")
    c.page.wait_for_timeout(300)
    assert c.js("() => characterPlayer.current().id") == "sq"
    # back to Auto: the persona decides again
    c.js("() => { characterSelect.value = 'auto'; characterSelect.dispatchEvent(new Event('change')); }")
    assert c.js("() => localStorage.getItem('va-character')") == "auto"
    c.wait("() => characterPlayer.current().id === 'ring'")
    assert c.errors == []


def test_auto_follows_the_persona_with_the_device_tier_first(cockpit):
    c = cockpit().open()
    mine = c.js("() => clientDeviceId")
    _config(c, persona="You are a Square voice.")
    c.wait("() => characterPlayer.current().id === 'sq'")
    _config(c, persona="nothing that matches")
    c.wait("() => characterPlayer.current().id === 'ring'")  # manifest default
    # this device has its own persona: it wins over the global one
    _config(c, persona="You are a Square voice.",
            device_tier={"device_id": mine, "active": True, "persona": "a ring person", "voice": "",
                         "verbosity": "", "speakers": {}})
    c.wait("() => characterPlayer.current().id === 'ring'")
    # a broadcast frame (no device_tier) must not flip the device back to the global persona
    _config(c, persona="You are a Square voice.")
    c.page.wait_for_timeout(300)
    assert c.js("() => characterPlayer.current().id") == "ring"
    # another device's tier is not ours
    _config(c, persona="You are a Square voice.",
            device_tier={"device_id": "someone-else-1", "active": True, "persona": "a ring person"})
    c.wait("() => characterPlayer.current().id === 'sq'")
    # our tier becoming inactive hands the choice back to the active persona
    _config(c, persona="You are a Square voice.",
            device_tier={"device_id": mine, "active": False, "persona": ""})
    c.page.wait_for_timeout(300)
    assert c.js("() => characterPlayer.current().id") == "sq"
    assert c.errors == []


def test_collapse_stops_the_loop_and_expand_resumes_it(cockpit):
    c = cockpit("localStorage.setItem('va-character','sq');").open()
    c.js("() => { characterPhase = () => 'speaking'; }")  # the speaking marker animates every frame
    c.wait("() => characterPlayer.hash() !== 0")
    c.js("() => { window.__h = characterPlayer.hash(); }")
    c.wait("() => characterPlayer.hash() !== __h")
    c.page.click("#avatarToggle")
    assert c.js("() => localStorage.getItem('va-avatar')") == "off"
    assert c.js("() => characterFeedTimer") is None
    c.page.wait_for_timeout(150)
    c.js("() => { window.__h = characterPlayer.hash(); }")
    c.page.wait_for_timeout(400)
    assert c.js("() => characterPlayer.hash() === __h") is True
    c.page.click("#avatarToggle")
    assert c.js("() => localStorage.getItem('va-avatar')") == "on"
    c.wait("() => characterPlayer.hash() !== __h")


def test_collapsed_at_boot_never_loads_the_player(cockpit):
    c = cockpit("localStorage.setItem('va-avatar','off');").open(wait_player=False)
    c.page.wait_for_timeout(500)
    assert c.js("() => characterPlayer") is None
    assert not [u for u in c.requests if u.endswith((".wasm", ".fx"))]  # the manifest alone is read (for the select)
    assert c.js("() => document.getElementById('avatarPane').classList.contains('collapsed')") is True
    # expanding loads it then
    c.page.click("#avatarToggle")
    c.page.wait_for_function("() => characterPlayer && characterPlayer.current()", timeout=10000)


def test_tapping_the_canvas_taps_the_character(cockpit):
    c = cockpit().open()
    c.js(WRAP_PLAYER)
    box = c.page.locator("#avatarMount canvas").bounding_box()
    c.page.mouse.click(box["x"] + box["width"] * 0.25, box["y"] + box["height"] * 0.75)
    c.wait("() => __fed.taps.length === 1")
    x, y = c.js("() => __fed.taps[0]")
    assert abs(x - 0.25) < 0.02 and abs(y - 0.75) < 0.02


def test_pane_is_round_and_square_in_the_cockpit(cockpit):
    c = cockpit().open()
    m = c.js("""() => { const k = document.querySelector('#avatarMount canvas');
        const r = k.getBoundingClientRect(); return [r.width, r.height, k.style.borderRadius]; }""")
    assert m[2] == "50%"
    assert abs(m[0] - m[1]) < 1.5 and m[0] > 60


def test_speaker_switch_shows_when_the_chunk_plays_not_when_it_is_enqueued(cockpit):
    """The effect, not the call: with a raster character held in a still phase, the picture only
    changes (speaker shifts the square) once the AudioContext reaches the chunk's start time."""
    c = cockpit("localStorage.setItem('va-character','sq');").open()
    c.js("() => { characterPhase = () => 'listening'; }")  # a still state: the hash moves only on a speaker shift
    send_pcm(c.server, 0.5)  # the playhead is now ~0.5 s ahead of the context clock
    c.wait("() => __starts.length >= 1")
    c.page.wait_for_timeout(150)
    h0 = c.js("() => characterPlayer.hash()")
    c.server.send({"type": "speaker", "name": "alpha"})
    send_pcm(c.server, 0.5)
    c.wait("() => __starts.length >= 2")
    start = c.js("() => __starts[1]")
    lead = c.js("([s]) => s - playCtx.currentTime", [start])
    assert lead > 0.25, f"test needs the chunk scheduled well ahead, lead={lead}"
    c.page.wait_for_timeout(120)
    now = c.js("() => playCtx.currentTime")
    assert now < start - 0.05
    assert c.js("() => characterPlayer.hash()") == h0, "speaker shown before its chunk plays"
    c.wait(f"() => playCtx.currentTime > {start} + 0.05 && characterPlayer.hash() !== {h0}", timeout=5000)


def test_collapsed_at_boot_still_lists_the_manifest_without_the_engine(cockpit):
    c = cockpit("localStorage.setItem('va-avatar','off');").open(wait_player=False)
    c.wait("() => characterSelect.options.length === 3")
    assert c.js("() => Array.from(characterSelect.options).map(o => o.value)") == ["auto", "sq", "ring"]
    assert c.js("() => characterPlayer") is None
    assert not [u for u in c.requests if u.endswith(".wasm")], "engine fetched while collapsed"


def test_collapse_and_expand_refit_the_pane(cockpit):
    c = cockpit().open()
    c.js("() => { window.__fit = 0; s10UpdateFit = () => { window.__fit++; }; }")
    c.page.click("#avatarToggle")
    assert c.js("() => __fit") >= 1
    c.js("() => { window.__fit = 0; }")
    c.page.click("#avatarToggle")
    assert c.js("() => __fit") >= 1


def _pane_state(c):
    return c.js("""() => { const p = document.getElementById('avatarPane'), m = document.getElementById('avatarMount');
        const ms = getComputedStyle(m), h = document.querySelector('#avatarPane .lcd-head');
        return { pane: p.getBoundingClientRect().height, mountDisplay: ms.display,
                 mountH: m.getBoundingClientRect().height, head: h.getBoundingClientRect().height,
                 collapsed: p.classList.contains('collapsed'),
                 chev: getComputedStyle(document.querySelector('#avatarToggle svg')).transform }; }""")


def test_collapse_shrinks_the_pane_on_a_phone_and_expand_restores_it(cockpit):
    c = cockpit()
    c.page.set_viewport_size({"width": 390, "height": 844})
    c.open()
    c.wait("() => document.getElementById('avatarPane').getBoundingClientRect().height > 100")
    before = _pane_state(c)
    assert before["pane"] > 100 and not before["collapsed"]
    # a real pointer click, not a scripted one: the key must be reachable by a tap
    c.page.click("#avatarToggle", timeout=3000)
    c.page.wait_for_timeout(500)  # the height transition
    after = _pane_state(c)
    assert after["collapsed"]
    assert after["pane"] < before["pane"], f"phone pane did not shrink: {before} -> {after}"
    # the header bar only: the pane's own padding (10 + 12) plus the head row
    assert after["pane"] == after["head"] + 22, f"collapsed phone pane should be just the header bar: {after}"
    assert after["mountDisplay"] == "none", after
    assert after["chev"] != before["chev"], "chevron did not rotate"
    c.page.click("#avatarToggle", timeout=3000)
    c.page.wait_for_timeout(500)
    again = _pane_state(c)
    assert not again["collapsed"] and again["mountDisplay"] != "none"
    assert abs(again["pane"] - before["pane"]) < 1, f"expand did not restore: {before} -> {again}"
    assert c.errors == []


# ── Character stage: a theme entry with "stage": "character" ────────────────────
# The local-theme manifest and stylesheet are served by routes, so the real
# themes/local/ (gitignored, private) is never read or written.

def _fake_themes(c, stage_flag):
    entry = {"id": "stagefix", "name": "Stage Fixture", "swatch": ["#000000", "#ffffff"]}
    if stage_flag:
        entry["stage"] = "character"
    c.page.route("**/themes/local/themes.json", lambda r: r.fulfill(content_type="application/json", body=json.dumps([entry])))
    c.page.route("**/themes/local/stagefix.css", lambda r: r.fulfill(content_type="text/css", body="/* fixture */"))


def _open_with_theme(cockpit, stage_flag, size=(1440, 1000)):
    c = cockpit("localStorage.setItem('va-theme','stagefix');localStorage.setItem('va-character','sq');")
    c.page.set_viewport_size({"width": size[0], "height": size[1]})
    _fake_themes(c, stage_flag)
    c.open()
    c.wait("() => document.documentElement.getAttribute('data-theme') === 'stagefix'")
    return c


STAGE_ON = "() => document.documentElement.classList.contains('character-stage')"


def test_a_stage_theme_makes_the_character_the_full_screen_centrepiece(cockpit):
    c = _open_with_theme(cockpit, True)
    assert c.js(STAGE_ON) is True
    box = c.js("() => { const r = document.querySelector('#avatarMount canvas').getBoundingClientRect(); return [r.x, r.y, r.width, r.height]; }")
    assert abs(box[2] - 800) < 2 and abs(box[3] - 800) < 2  # 80% of the smaller side of 1440x1000
    assert abs(box[0] + box[2] / 2 - 720) < 2 and abs(box[1] + box[3] / 2 - 500) < 2  # centred in the viewport
    assert c.js("() => getComputedStyle(document.getElementById('avatarPane')).position") == "fixed"
    # an empty spot of the stage is the character's: a tap there reaches the canvas
    assert c.js("() => document.elementFromPoint(720, 500) === document.querySelector('#avatarMount canvas')") is True
    assert c.errors == []


def test_a_stage_keeps_talk_and_the_collapse_key_reachable_on_desktop_and_phone(cockpit):
    for size in ((1440, 1000), (1280, 720), (390, 844)):
        c = _open_with_theme(cockpit, True, size)
        c.js("() => s10UpdateFit()")
        hit = c.js("""() => { const out = {};
            for (const id of ['ptt', 'avatarToggle']) {
              const el = document.getElementById(id);
              const r = el.getBoundingClientRect();
              const top = document.elementsFromPoint(r.x + r.width / 2, r.y + r.height / 2)[0];
              out[id] = { onScreen: r.width > 0 && r.top >= 0 && r.bottom <= innerHeight && r.left >= 0 && r.right <= innerWidth,
                          hit: top === el || el.contains(top) };
            }
            return out; }""")
        assert hit["ptt"] == {"onScreen": True, "hit": True}, (size, hit)
        assert hit["avatarToggle"] == {"onScreen": True, "hit": True}, (size, hit)
        assert c.js("() => document.documentElement.hasAttribute('data-s10')") is False  # the stage lays itself out: no height cap


def test_the_stage_canvas_is_larger_than_the_normal_pane_and_stays_black_and_round(cockpit):
    c = _open_with_theme(cockpit, True)
    stage = c.js("() => document.querySelector('#avatarMount canvas').getBoundingClientRect().width")
    normal_page = _open_with_theme(cockpit, False)  # same theme and viewport, no stage flag
    normal = normal_page.js("() => document.querySelector('#avatarMount canvas').getBoundingClientRect().width")
    assert normal > 60 and stage > normal * 2, (stage, normal)
    css = c.js("() => { const k = document.querySelector('#avatarMount canvas'); return [k.style.background, k.style.borderRadius]; }")
    assert "0, 0, 0" in css[0] or css[0].startswith("#000"), css
    assert css[1] == "50%"


def test_collapse_takes_the_stage_down_and_expand_puts_it_back_with_the_same_player(cockpit):
    c = _open_with_theme(cockpit, True)
    c.js("() => { window.__player = characterPlayer; window.__fit = 0; const f = s10UpdateFit; s10UpdateFit = () => { window.__fit++; return f(); }; }")
    c.page.click("#avatarToggle")
    assert c.js(STAGE_ON) is False
    assert c.js("() => __fit") >= 1
    assert c.js("() => getComputedStyle(document.getElementById('avatarPane')).position") != "fixed"
    c.js("() => { window.__fit = 0; }")
    c.page.click("#avatarToggle")
    assert c.js(STAGE_ON) is True
    assert c.js("() => __fit") >= 1
    assert c.js("() => characterPlayer === __player") is True  # one instance, never rebuilt
    c.wait("() => characterPlayer.current() && !!document.querySelector('#avatarMount canvas')")
    assert c.errors == []


def test_a_stage_theme_collapsed_at_boot_starts_in_the_normal_layout(cockpit):
    c = cockpit("localStorage.setItem('va-theme','stagefix');localStorage.setItem('va-avatar','off');")
    _fake_themes(c, True)
    c.open(wait_player=False)
    c.wait("() => document.documentElement.getAttribute('data-theme') === 'stagefix'")
    assert c.js(STAGE_ON) is False
    c.page.click("#avatarToggle")
    c.wait(STAGE_ON)


def test_a_theme_without_the_stage_flag_never_gets_the_stage(cockpit):
    c = _open_with_theme(cockpit, False)
    assert c.js(STAGE_ON) is False
    c.page.click("#avatarToggle")
    c.page.click("#avatarToggle")
    assert c.js(STAGE_ON) is False
    c2 = cockpit().open()  # the built-in theme
    assert c2.js(STAGE_ON) is False
    c2.page.click("#avatarToggle")
    c2.page.click("#avatarToggle")
    assert c2.js(STAGE_ON) is False


def test_switching_theme_in_the_picker_turns_the_stage_on_and_off(cockpit):
    c = _open_with_theme(cockpit, True)
    assert c.js(STAGE_ON) is True
    c.js("() => setTheme('instrument')")
    assert c.js(STAGE_ON) is False
    c.js("() => setTheme('stagefix')")
    assert c.js(STAGE_ON) is True


# ── A picked character speaks for this screen: the device persona tier ────────
# The manifest is served by a route (fixture characters with generic personas), and
# the stub answers config_get with a device_tier we control, so the real server is
# never involved. Frames the page sends are read from the stub's text_msgs.

DEVICE_ID = "test-device-0001"
PERSONA_MANIFEST = {"v": 1, "engine": "fixture.wasm", "default": "ring", "characters": [
    {"id": "sq", "name": "Square", "kind": 1, "file": "raster.fx",
     "persona": {"text": "You are Test Bot.", "voice": "test-voice", "speakers": {"Alpha": "voice-a", "Beta": ""}}},
    {"id": "ring", "name": "Ring", "kind": 3, "file": "vec.fx"},
    {"id": "duo", "name": "Duo", "kind": 1, "file": "raster.fx", "persona": {"text": "You are Test Bot Two."}},
]}
SQ_TIER = {"text": "You are Test Bot.", "voice": "test-voice", "speakers": {"Alpha": "voice-a", "Beta": ""}}


def _tier(text="", voice="", speakers=None):
    return {"device_id": DEVICE_ID, "active": bool(text), "persona": text, "voice": voice,
            "verbosity": "", "speakers": speakers or {}}


def _sq_tier():
    return _tier(SQ_TIER["text"], SQ_TIER["voice"], SQ_TIER["speakers"])


def persona_cockpit(cockpit, pick=None, tier=None):
    init = f"localStorage.setItem('va-client-device-id','{DEVICE_ID}');"
    if pick:
        init += f"localStorage.setItem('va-character','{pick}');"
    c = cockpit(init)
    c.held = {"tier": tier or _tier()}
    orig = c.server._state_frame
    c.server._state_frame = lambda: dict(orig(), device_tier=c.held["tier"])
    c.page.route("**/characters/test-fixture/manifest.json",
                 lambda r: r.fulfill(content_type="application/json", body=json.dumps(PERSONA_MANIFEST)))
    return c


def acks_with(c, tier):
    """What the server holds once a device config_set succeeds. `brains` keeps the page from
    following the ack with a config_get (which would be answered with the older held tier)."""
    c.server.ack_payload = {"device_tier": tier, "brains": []}


def persona_frames(c):
    """Every config_set the page sent that touches a persona, voice, speakers or verbosity."""
    keys = {"persona", "persona_scope", "persona_mode", "voice", "speakers", "verbosity"}
    return [m for m in c.server.text_msgs if m.get("type") == "config_set" and keys & set(m)]


def pick(c, cid):
    c.js("(v) => { characterSelect.value = v; characterSelect.dispatchEvent(new Event('change')); }", cid)


def status(c):
    return c.js("() => document.getElementById('characterPersonaStatus').textContent")


def n_gets(c):
    return len([m for m in c.server.text_msgs if m.get("type") == "config_get"])


def reconnect(c):
    import asyncio
    before = n_gets(c)
    asyncio.run_coroutine_threadsafe(c.server._client.close(), c.server._loop).result(timeout=5)
    for _ in range(200):  # the page retries after 2 s
        if n_gets(c) > before:
            break
        c.page.wait_for_timeout(50)
    assert n_gets(c) > before, "the page never reconnected"
    c.page.wait_for_timeout(400)


def test_picking_a_character_with_a_persona_sends_one_device_persona(cockpit):
    c = persona_cockpit(cockpit).open()
    c.wait("() => characterPersonasReady && characterTierSeen")
    assert persona_frames(c) == []  # Auto and no device entry: nothing to say
    acks_with(c, _sq_tier())
    pick(c, "sq")
    c.wait("() => document.getElementById('characterPersonaStatus').textContent === 'speaking as Square'")
    assert persona_frames(c) == [{"type": "config_set", "persona_scope": "device", "persona": "You are Test Bot.",
                                  "voice": "test-voice", "speakers": {"Alpha": "voice-a", "Beta": ""}}]
    c.page.wait_for_timeout(400)
    assert len(persona_frames(c)) == 1
    assert c.errors == []


def test_a_persona_without_voice_or_speakers_sends_empty_ones(cockpit):
    c = persona_cockpit(cockpit).open()
    c.wait("() => characterPersonasReady && characterTierSeen")
    acks_with(c, _tier("You are Test Bot Two."))
    pick(c, "duo")
    c.wait("() => document.getElementById('characterPersonaStatus').textContent === 'speaking as Duo'")
    assert persona_frames(c) == [{"type": "config_set", "persona_scope": "device", "persona": "You are Test Bot Two.",
                                  "voice": "", "speakers": {}}]


def test_a_reconnect_whose_tier_already_matches_sends_nothing(cockpit):
    c = persona_cockpit(cockpit, "sq", _sq_tier()).open()
    c.wait("() => document.getElementById('characterPersonaStatus').textContent === 'speaking as Square'")
    reconnect(c)
    reconnect(c)
    assert persona_frames(c) == []


def test_a_reconnect_whose_tier_is_missing_or_different_sends_one_resend(cockpit):
    for held in (_tier(), _tier("You are somebody else."), _tier(SQ_TIER["text"], "other-voice", SQ_TIER["speakers"]),
                 _tier(SQ_TIER["text"], SQ_TIER["voice"], {"Alpha": "voice-a"})):
        c = persona_cockpit(cockpit, "sq", _sq_tier()).open()
        c.wait("() => document.getElementById('characterPersonaStatus').textContent === 'speaking as Square'")
        assert persona_frames(c) == []
        c.held["tier"] = held
        acks_with(c, _sq_tier())
        reconnect(c)
        c.wait("() => document.getElementById('characterPersonaStatus').textContent === 'speaking as Square'")
        c.page.wait_for_timeout(300)
        frames = persona_frames(c)
        assert len(frames) == 1 and frames[0]["persona"] == "You are Test Bot.", (held, frames)


def test_auto_clears_an_active_device_tier_and_does_nothing_without_one(cockpit):
    c = persona_cockpit(cockpit, None, _sq_tier())
    acks_with(c, _tier())
    c.open()
    c.wait("() => document.getElementById('characterPersonaStatus').textContent === 'follows persona'")
    c.wait("() => characterPersonaSentSig === 'inherit'")
    assert persona_frames(c) == [{"type": "config_set", "persona_scope": "device", "persona_mode": "inherit"}]
    c.held["tier"] = _tier()
    reconnect(c)  # the server now holds nothing: no second clear
    assert len(persona_frames(c)) == 1
    d = persona_cockpit(cockpit).open()
    d.wait("() => characterPersonasReady && characterTierSeen")
    d.page.wait_for_timeout(400)
    assert persona_frames(d) == []


def test_a_pick_without_a_persona_clears_the_tier_only_when_there_is_one(cockpit):
    c = persona_cockpit(cockpit, "sq", _sq_tier()).open()
    c.wait("() => document.getElementById('characterPersonaStatus').textContent === 'speaking as Square'")
    acks_with(c, _tier())
    pick(c, "ring")
    c.wait("() => document.getElementById('characterPersonaStatus').textContent === 'picture only'")
    c.wait("() => !characterPersonaPending")
    assert persona_frames(c) == [{"type": "config_set", "persona_scope": "device", "persona_mode": "inherit"}]
    d = persona_cockpit(cockpit, "ring").open()
    d.wait("() => document.getElementById('characterPersonaStatus').textContent === 'picture only'")
    d.page.wait_for_timeout(300)
    assert persona_frames(d) == []


def test_a_refused_device_persona_shows_its_error_in_the_status_line_and_the_log(cockpit):
    c = persona_cockpit(cockpit).open()
    c.wait("() => characterPersonasReady && characterTierSeen")
    pick(c, "sq")
    c.wait("() => characterPersonaPending")
    c.server.send({"type": "config_ack", "ok": False, "error": "voice not available on this backend"})
    c.wait("() => document.getElementById('characterPersonaStatus').textContent.includes('voice not available on this backend')")
    assert c.js("() => document.getElementById('characterPersonaStatus').classList.contains('error')") is True
    assert "voice not available on this backend" in c.js("() => document.getElementById('log').textContent")
    c.page.wait_for_timeout(300)
    assert len(persona_frames(c)) == 1  # a refusal is not retried


def test_nothing_is_sent_before_the_server_has_shown_a_device_view(cockpit):
    c = persona_cockpit(cockpit, "sq")
    orig = c.server._state_frame
    c.server._state_frame = lambda: {k: v for k, v in orig().items() if k != "device_tier"}  # an older server
    c.open()
    c.wait("() => characterPersonasReady")
    c.page.wait_for_timeout(500)
    assert persona_frames(c) == []
    assert "waiting" in status(c)


def test_the_picker_never_writes_the_global_or_a_brain_persona_or_verbosity(cockpit):
    c = persona_cockpit(cockpit, None, _tier("You are Test Bot Two."))
    acks_with(c, _tier())
    c.open()
    c.wait("() => characterPersonaSentSig === 'inherit'")
    for cid, tier in (("sq", _sq_tier()), ("ring", _tier()), ("duo", _tier("You are Test Bot Two.")), ("auto", _tier())):
        c.wait("() => !characterPersonaPending")
        acks_with(c, tier)
        pick(c, cid)
        c.page.wait_for_timeout(250)
    c.wait("() => !characterPersonaPending")
    frames = persona_frames(c)
    assert frames
    for m in frames:
        assert m.get("persona_scope") == "device", m
        assert "verbosity" not in m, m
        if "voice" in m or "speakers" in m:
            assert "persona" in m, m
