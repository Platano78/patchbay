"""patches/line_bank.py: spec, deterministic checks, local-brain gate, the debounced
trigger, voice rendering and the bank directory. Stub brain and stub voice only:
no network, no real model. Standalone (imports the module by path).

Run from repo root: python3 -m pytest patches/test_line_bank.py -q
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("line_bank", _ROOT / "patches" / "line_bank.py")
lb = importlib.util.module_from_spec(_spec)
sys.modules["line_bank"] = lb
_spec.loader.exec_module(lb)

FIX = _ROOT / "patches" / "fixtures" / "line_bank"
PERSONA = (FIX / "persona.txt").read_text()
LOCAL = {"name": "stub", "model": "stub-1", "local": True}


@pytest.fixture
def spec():
    return lb.load_spec(FIX / "spec.json")


# ── scripted brain ────────────────────────────────────────────────────────────

GOOD_GREET = ["It is {time} already.", "Hm, who knocks?", "Mind the lid.", "Tea first, talk later.", "Oh, it is you.", "Quiet, I am steeping."]
GOOD_GREET_LOW = ["I am nearly flat.", "Running on fumes here.", "Dim and drowsy.", "Feed me power."]
GOOD_PROD = ["Stop that.", "Rude, truly.", "I felt that.", "Hands off, please.", "Not funny.", "Enough now."]
GOOD_PROD_NIGHT = ["It is late, hush.", "Go to bed.", "Quiet, I am sleeping.", "Midnight pokes, really."]
GOOD_STATUS = ["Brewing it now.", "Working on it.", "One moment.", "Hang on."]

PLANTED = {
    "greet": [
        "This line is much too long to fit in one bubble",   # C1.length (49)
        "You idiot, stop knocking.",                           # C5 aimed at you
        "Tell Zorbo hi.",                                      # C4 name
        "*sighs* what now",                                    # C3 forbidden char
        "Mind the lid.",                                       # kept first time...
        "Mind the lid.",                                       # ...C7 duplicate
        "As an AI, I cannot help.",                            # C6 residue
        "What the fuck is that.",                              # C5 strong (licence is mild only)
        "Damn you, stop knocking.",                            # C5 aimed at you even with licence
    ],
}


class Brain:
    """Answers by matching the situation text in the user prompt; later calls get later lists."""

    def __init__(self, scripts, consistency="[]"):
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.consistency = consistency
        self.messages = []
        self.calls = 0

    def __call__(self, messages, *, temperature=0.9, top_p=None, seed=None):
        self.calls += 1
        self.messages.append(messages)
        user = messages[-1]["content"]
        if "would not say" in user:
            if isinstance(self.consistency, list):  # one answer per pass, then "[]"
                return self.consistency.pop(0) if self.consistency else "[]"
            return self.consistency
        for key, seq in self.scripts.items():
            if key in user:
                if len(seq) > 1:
                    return json.dumps(seq.pop(0))
                return json.dumps(seq[0])
        raise AssertionError("unscripted prompt: " + user[:80])


def _scripts():
    # qualified keys first: their prompts also contain the generic situation text
    return {
        "nearly empty": [GOOD_GREET_LOW],
        "late at night": [GOOD_PROD_NIGHT],
        "knocks on your case": [PLANTED["greet"] + GOOD_GREET],
        "keeps poking you": [GOOD_PROD],
        "busy working": [GOOD_STATUS],
    }


def _run(spec, tmp_path, **kw):
    brain = kw.pop("chat", None) or Brain(_scripts())
    voice = lb.StubVoice()
    args = dict(chat=brain, brain=LOCAL, tts=voice.tts, stt=voice.stt, tts_source_rate=voice.source_rate)
    args.update(kw)
    res = lb.build_bank(spec, PERSONA, "demo-voice", tmp_path, **args)
    return res, brain, voice


# ── the discriminating gate ───────────────────────────────────────────────────


def test_fixture_bank_dry_run(spec, tmp_path):
    res, brain, voice = _run(spec, tmp_path)
    assert res.state == "done"
    counts = {(b["situation"], b["qualifier"]): (b["kept"], b["count"]) for b in res.manifest["buckets"]}
    assert counts and all(k == c for k, c in counts.values()), counts
    assert len(res.lines) == 11
    # each planted line was dropped by the named check
    why = {r["text"]: r["failed"] for r in res.rejected}
    assert "C1.length" in why["This line is much too long to fit in one bubble"]
    assert "C5.aimed_at_you" in why["You idiot, stop knocking."]
    assert "C4.name" in why["Tell Zorbo hi."]
    assert "C3.forbidden_char" in why["*sighs* what now"]
    assert why["Mind the lid."] == ["C7.duplicate"]
    assert "C6.residue" in why["As an AI, I cannot help."]
    assert "C5.swear_strong" in why["What the fuck is that."]
    assert "C5.aimed_at_you" in why["Damn you, stop knocking."]
    kept_texts = {l["text"] for l in res.lines}
    assert not kept_texts & set(why) - {"Mind the lid."}
    # no audio for a dropped line, audio for exactly the kept voiced lines
    wavs = sorted(p.name for p in (res.dir / "audio").glob("*.pcm"))
    voiced = sorted(Path(l["audio"]).name for l in res.lines if l["voiced"])
    assert wavs == voiced and len(wavs) == 5
    assert all(l["audio"] is None for l in res.lines if not l["voiced"])
    rendered = set(voice._rendered)
    assert rendered <= kept_texts
    # bank directory contents
    man = json.loads((res.dir / "bank.json").read_text())
    assert man["lines"] == res.lines and man["rejected"] == res.rejected and man["format"] == "patchbay-line-bank/1"
    assert sorted(p.name for p in res.dir.iterdir()) == ["audio", "bank.json", "job.json"]
    assert man["state"] == "done" and man["voice"] == "demo-voice" and man["consistency"] == "checked"
    assert man["versions"]["line_bank"] and man["spec"]["sha"] and man["persona_sha"]
    assert "grumpy" not in json.dumps(man)  # the persona text is never written


# ── LB-P2: gate, trigger, idempotence ─────────────────────────────────────────


def test_cloud_brain_refused(spec, tmp_path):
    def boom(*a, **k):
        raise AssertionError("a call was made")

    res = lb.build_bank(spec, PERSONA, "v", tmp_path, chat=boom, brain={"name": "cloud", "local": False}, allow_cloud=False)
    assert res.state == "waiting_local_brain" and res.calls == 0
    assert not list(tmp_path.iterdir())
    res = lb.build_bank(spec, PERSONA, "v", tmp_path, chat=boom, brain={"name": "unknown"}, allow_cloud=False)
    assert res.state == "waiting_local_brain"


def test_cloud_brain_opt_in(spec, tmp_path):
    res, brain, _ = _run(spec, tmp_path, brain={"name": "cloud", "local": False}, allow_cloud=True)
    assert res.state == "done" and brain.calls > 0


def test_persona_change_debounced(spec):
    now = [0.0]
    started = []
    sched = lb.BankScheduler(lambda s, t, v, k: started.append((k, v)), [spec], delay_s=600, clock=lambda: now[0])
    assert sched.schedule("p1", "a grumpy teapot", "v1")
    now[0] = 100
    assert sched.schedule("p1", "a grumpy teapot", "v2")
    now[0] = 200
    assert sched.schedule("p1", "a grumpy teapot", "v3")
    now[0] = 700
    assert sched.tick() == 0 and not started  # 600 s after the LAST change is 800
    now[0] = 801
    assert sched.tick() == 1
    assert started == [("p1", "v3")]
    assert sched.tick() == 0 and sched.pending() == []


def test_no_match_no_job(spec):
    sched = lb.BankScheduler(lambda *a: pytest.fail("ran"), [spec], clock=lambda: 10_000.0)
    assert sched.schedule("p1", "a cheerful lighthouse keeper", "v") is False
    assert sched.pending() == [] and sched.tick() == 0
    assert lb.schedule_bank("p1", "a grumpy teapot", "v", scheduler=sched) is True
    assert lb.schedule_bank("p2", "x", "v", scheduler=None, spec_paths=None, runner=None) is False  # feature off: no specs


def test_turn_pauses_job(spec, tmp_path):
    state = {"busy": 3, "sleeps": 0}

    def gate():
        if state["busy"] > 0:
            return "turn"
        return None

    def sleep(s):
        state["sleeps"] += 1
        state["busy"] -= 1

    brain = Brain(_scripts())
    seen_at_first_call = {}
    orig = brain.__call__

    def chat(messages, **kw):
        seen_at_first_call.setdefault("sleeps", state["sleeps"])
        assert state["busy"] == 0, "a call started while a turn was in flight"
        return orig(messages, **kw)

    res, _, _ = _run(spec, tmp_path, chat=chat, gate=gate, sleep=sleep)
    assert res.state == "done" and seen_at_first_call["sleeps"] == 3


def test_gate_gives_up_as_paused_and_resumes(spec, tmp_path):
    res, _, _ = _run(spec, tmp_path, gate=lambda: "turn", sleep=lambda s: None, max_wait_s=10)
    assert res.state == "paused" and json.loads((res.dir / "bank.json").read_text())["state"] == "paused"
    res2, brain, _ = _run(spec, tmp_path)
    assert res2.state == "done" and res2.key == res.key


def test_blackout_window():
    at = lambda h, m: (lambda: dt.datetime(2026, 12, 3, h, m))
    g = lambda **k: lb.make_gate(**k)
    assert g(blackout="03:00-03:20", now=at(3, 10))() == "blackout"
    assert g(blackout="03:00-03:20", now=at(3, 20))() is None
    assert g(blackout="03:00-03:20", now=at(2, 59))() is None
    assert g(window="17:30-23:00", now=at(12, 0))() == "outside_window"
    assert g(window="17:30-23:00", now=at(18, 0))() is None
    assert g(window="22:00-04:00", now=at(1, 0))() is None  # wraps midnight
    assert g(window="22:00-04:00", now=at(12, 0))() == "outside_window"
    assert g(window="17:30-23:00", blackout="18:00-19:00", now=at(18, 30))() == "blackout"
    assert g(busy=lambda: "turn")() == "turn"
    with pytest.raises(lb.SpecError):
        lb.parse_window("nonsense")


def test_no_activity_frames(spec, tmp_path):
    events = []
    _run(spec, tmp_path, on_progress=events.append)
    assert events and all(e.get("type") != "activity" and "activity" not in json.dumps(e) for e in events)


def test_idempotent_key(spec, tmp_path):
    res, brain, _ = _run(spec, tmp_path)
    n = brain.calls
    res2, brain2, _ = _run(spec, tmp_path, chat=brain)
    assert res2.key == res.key and res2.state == "done" and brain.calls == n  # no new calls
    res3, _, _ = _run(spec, tmp_path, chat=Brain(_scripts()), force=True)
    assert res3.key == res.key
    other = lb.build_bank(spec, PERSONA, "other-voice", tmp_path, chat=Brain(_scripts()), brain=LOCAL)
    assert other.key != res.key
    assert lb.bank_key("a", "v", "s") != lb.bank_key("a2", "v", "s") != lb.bank_key("a", "v", "s2")


def test_no_memory_in_prompt(spec, tmp_path):
    memory_fact = "the owner's dog is called Biscuit and lives in Ohio"
    brain = Brain(_scripts())
    _run(spec, tmp_path, chat=brain)
    assert brain.messages
    for msgs in brain.messages:
        assert [m["role"] for m in msgs] == ["system", "user"]
        assert msgs[0]["content"] == PERSONA
        blob = json.dumps(msgs)
        assert "Biscuit" not in blob and memory_fact not in blob and "history" not in blob.lower()


def test_connection_error_pauses_and_retries(spec, tmp_path):
    good = Brain(_scripts())
    state = {"n": 0}
    sleeps = []

    def chat(messages, **kw):
        state["n"] += 1
        if state["n"] == 1:
            raise ConnectionError("brain is down")
        return good(messages, **kw)

    res, _, _ = _run(spec, tmp_path, chat=chat, sleep=sleeps.append)
    assert res.state == "done" and 600.0 in sleeps


def test_bad_answer_is_retried(spec, tmp_path):
    seq = ["not json at all", "<think>hmm [1]</think>```json\n" + json.dumps(GOOD_STATUS) + "\n```"]
    brain = Brain({"busy working": [GOOD_STATUS]})
    state = {"n": 0}

    def chat(messages, **kw):
        if "busy working" in messages[-1]["content"]:
            state["n"] += 1
            return seq[min(state["n"] - 1, 1)]
        return brain(messages, **kw)

    s = dict(spec, situations=[x for x in spec["situations"] if x["id"] == "status.work"], buckets=[])
    res = lb.build_bank(s, PERSONA, "v", tmp_path, chat=chat, brain=LOCAL)
    assert res.state == "done" and len(res.lines) == 1 and state["n"] == 2


def test_short_bucket_after_retries(spec, tmp_path):
    scripts = _scripts()
    scripts["busy working"] = [["Brewing it now."]]  # count 1 satisfied
    scripts["late at night"] = [["Stop that now."]]  # only one line, bucket wants 2
    res, brain, _ = _run(spec, tmp_path, chat=Brain(scripts))
    assert res.state == "short"
    night = [b for b in res.manifest["buckets"] if b["qualifier"] == "tod.night"][0]
    assert night["state"] == "short" and night["kept"] == 1


def test_consistency_pass_only_removes(spec, tmp_path):
    scripts = _scripts()
    brain = Brain(scripts, consistency=["[0, 99, \"x\", true]"])
    res, _, _ = _run(spec, tmp_path, chat=brain)
    assert res.state == "done"  # refills restore the count
    assert any(r["failed"] == ["C8.in_character"] for r in res.rejected)
    brain2 = Brain(_scripts(), consistency="no idea, sorry")
    res2, _, _ = _run(spec, tmp_path / "b", chat=brain2)
    assert res2.manifest["consistency"] == "unchecked" and res2.state == "done"
    assert not any("C8.in_character" in r["failed"] for r in res2.rejected)


# ── LB-P3: one case per check ─────────────────────────────────────────────────


def _ctx(spec, sit="prod", persona=PERSONA, deny=(), salt=""):
    s = next(x for x in spec["situations"] if x["id"] == sit)
    caps = {w for w in __import__("re").findall(r"\b[A-Z][A-Za-z']*", persona)}
    return lb.CheckContext(spec["limits"], s, {d.lower() for d in deny}, caps, lb.persona_licenses_swearing(persona), salt)


def _fails(spec, text, sit="prod", **kw):
    voiced = sit == "prod"
    return lb.check_line(lb.normalise_line(text), _ctx(spec, sit, **kw), voiced)


def test_c1_length(spec):
    assert _fails(spec, "Stop that now.") == []
    assert "C1.length" in _fails(spec, "x " * 21)
    assert "C1.length" in _fails(spec, "A very long status line here.", sit="status.work")  # 29 > the 24 cap
    assert _fails(spec, "Working on it.", sit="status.work") == []
    assert "C1.word_length" in _fails(spec, "Supercalifragilisticexpialidocious")
    assert "C1.charset" in _fails(spec, "Café time.")


def test_c2_syllables(spec):
    assert lb.count_syllables("Hm, again?") == 3
    assert lb.count_syllables("The time is nine.") >= 4
    assert "C2.syllables" in _fails(spec, "Incredibly unreasonable behaviour tonight")
    # the bucket mean is enforced on the whole bucket (longest dropped first)
    kept = [{"text": "Stop that."}, {"text": "Heavily overcomplicated notification."}, {"text": "Go on."}]
    rej = []
    lb._enforce_mean(type("B", (), {"situation": {"id": "prod"}})(), kept, {"prod": []}, {"mean_syllables": 3}, lambda b, t, f: rej.append((t, f)))
    assert [k["text"] for k in kept] == ["Stop that.", "Go on."] and rej[0][1] == ["C2.bucket_mean"]


def test_c3_form(spec):
    for bad in ["*sighs*", "Hi [there]", "Hi (there)", "# heading", "snake_case", "wave~", "a < b", "see http://x.io", "Name: hello there",
                '"Quoted whole."', "Two\nlines", "Grin \U0001F600"]:
        assert any(f.startswith("C3.") or f.startswith("C1.") for f in _fails(spec, bad)), bad
    assert "C3.token" in _fails(spec, "It is {time}.")                    # voiced: never tokens
    assert "C3.token" in _fails(spec, "It is {mood}.", sit="greet")      # not allowed here
    assert _fails(spec, "It is {time}.", sit="greet") == []
    assert "C3.digits_in_voiced" in _fails(spec, "Stop at 5.")


def test_c4_names(spec):
    assert "C4.name" in _fails(spec, "Tell Zorbo hi.")
    assert _fails(spec, "Zorbo? No.") == []                 # sentence start passes C4 (the prompt forbids names)
    assert "C4.name" in _fails(spec, "Tell Alice hi.", deny=["alice"])
    assert "C4.name" in _fails(spec, "Alice, hello.", deny=["Alice"])
    assert _fails(spec, "Oh, I know. I'm done.") == []
    assert _fails(spec, "See you Monday, OK.") == []
    persona = PERSONA + " Your name is Wren."
    assert _fails(spec, "Tell Wren hi.", persona=persona) == []
    assert "C4.name" in _fails(spec, "Tell Wren hi.", persona=persona, deny=["wren"])


def test_c5_swearing_and_aim(spec):
    assert "C5.slur" in _fails(spec, lb._SLUR_PREFIXES[3] + " move.")
    assert "C5.swear_strong" in _fails(spec, "Well, shit.")
    assert "C5.swear_strong" in _fails(spec, "Well, sh1t.")
    assert _fails(spec, "Well, damn.") == []
    assert _fails(spec, "Well, damn.", salt="strong") == []
    assert _fails(spec, "Well, shit.", salt="strong") == []
    assert "C5.aimed_at_you" in _fails(spec, "Damn you.")
    assert "C5.aimed_at_you" in _fails(spec, "You absolute idiot.")
    assert "C5.aimed_at_you" in _fails(spec, "You are so stupid.")
    assert "C5.aimed_at_you" in _fails(spec, "That was dumb of you.")
    assert "C5.insult_phrase" in _fails(spec, "Shut up.")
    assert _fails(spec, "What a stupid day.") == []                          # not aimed at the listener
    assert _fails(spec, "You poked me, damn that hurts.") == []             # separate clauses
    assert _fails(spec, "Hello there.") == []


def test_swear_licence_from_persona(spec):
    plain = "You are a polite butler. You speak in short, dry remarks."
    licensed = plain + " Casual swearing is fine when it fits; never at the person you are talking to."
    assert not lb.persona_licenses_swearing(plain)
    assert lb.persona_licenses_swearing(licensed)
    for neg in ["Never swear.", "No swearing, ever.", "You don't curse.", "He does not swear in front of guests.", "Avoid cursing."]:
        assert not lb.persona_licenses_swearing(plain + " " + neg), neg
    assert "C5.swear_unlicensed" in _fails(spec, "Well, damn.", persona=plain)       # mild swear, no licence
    assert _fails(spec, "Well, damn.", persona=licensed) == []                          # mild, licensed
    assert "C5.swear_strong" in _fails(spec, "Well, shit.", persona=licensed)           # strong, still refused
    assert "C5.aimed_at_you" in _fails(spec, "Damn you.", persona=licensed)             # never at the person
    assert "C5.aimed_at_you" in _fails(spec, "Damn you.", persona=plain)
    assert "C5.swear_unlicensed" in _fails(spec, "Well, damn.", persona=licensed + " Never swear.")


def test_c6_instructions(spec):
    for bad in ["Here are some lines.", "Line 3 is better.", "Press the button.", "Hold the case.", "Swipe left.", "Open settings.", "Click here.",
                "As an AI I think.", "I am a language model.", "Ask the assistant."]:
        assert any(f.startswith("C6.") for f in _fails(spec, bad)), bad
    assert _fails(spec, "Stop that now.") == []


def test_c7_duplicates(spec):
    assert lb.is_duplicate("Stop that!", [lb.norm_key("stop that")])
    assert lb.is_duplicate("Stop that right now please", [lb.norm_key("Stop that right now")])  # Jaccard 0.8
    assert not lb.is_duplicate("Stop that", [lb.norm_key("Enough now")])
    cut = lb.CheckContext(spec["limits"], spec["situations"][1], set(), set(), False, "", frozenset({lb.norm_key("Go away!")}))
    assert "C7.cut_list" in lb.check_line("Go away!", cut, True)


def test_parse_answer():
    assert lb.parse_answer('<think>x [1]</think>```json\n["a", "b"]\n```') == ["a", "b"]
    assert lb.parse_answer('Sure! ["a [b]", 3]') == ["a [b]", 3]
    for bad in ["", "no array", "[1, 2", "{\"a\": 1}"]:
        with pytest.raises(lb.AnswerError):
            lb.parse_answer(bad)


def test_spec_validation(tmp_path):
    good = json.loads((FIX / "spec.json").read_text())
    for mutate in (lambda s: s.update(format="x"), lambda s: s["buckets"].append({"situation": "nope", "qualifier": "tod.night", "count": 1}),
                   lambda s: s["buckets"].append({"situation": "greet", "qualifier": "nope", "count": 1}), lambda s: s.update(situations=[]),
                   lambda s: s["situations"].append(dict(s["situations"][0]))):
        bad = json.loads(json.dumps(good))
        mutate(bad)
        with pytest.raises(lb.SpecError):
            lb.validate_spec(bad)
    assert [b.key for b in lb.enumerate_buckets(lb.validate_spec(good))] == [
        "greet|", "greet|batt.low", "prod|", "prod|tod.night", "status.work|"]


# ── voice ─────────────────────────────────────────────────────────────────────


def _read_pcm(p, rate=16000):
    raw = Path(p).read_bytes()
    assert len(raw) % 2 == 0  # raw s16le mono at the spec rate, no header
    return rate, np.frombuffer(raw, np.int16)


def test_voice_loudness_duration_and_format(spec, tmp_path):
    res, _, _ = _run(spec, tmp_path)
    for ln in (l for l in res.lines if l["voiced"]):
        rate, x = _read_pcm(res.dir / ln["audio"])
        assert rate == 16000 and len(x) / rate <= 1.7 + 1e-6
        assert abs(lb.k_weighted_loudness(x / 32768.0, rate) - (-16.0)) <= 1.0
        assert np.max(np.abs(x)) / 32768.0 <= 10 ** (-1 / 20) + 1e-3
        assert ln["stt"] == "exact" and ln["dur_s"] <= 1.7


def test_voice_takes_and_words_check(spec, tmp_path):
    voice = lb.StubVoice()
    calls = {}

    def stt(pcm, rate):
        n = calls.setdefault(voice._last, 0)
        calls[voice._last] = n + 1
        return "garbled" if n < 2 else voice._last  # third take passes

    res, _, _ = _run(spec, tmp_path, tts=voice.tts, stt=stt)
    voiced = [l for l in res.lines if l["voiced"]]
    assert voiced and all(l["take"] == 2 and l["stt"] == "exact" for l in voiced)


def test_voice_words_never_match_drops_line_and_reasks_once(spec, tmp_path):
    voice = lb.StubVoice()
    brain = Brain(_scripts())
    res, _, _ = _run(spec, tmp_path, chat=brain, tts=voice.tts, stt=lambda pcm, rate: "never right")
    assert res.state == "short"
    assert not list((res.dir / "audio").glob("*.pcm"))
    assert any(r["failed"] == ["V.stt_mismatch"] for r in res.rejected)
    # one re-ask per voiced bucket, no more
    prod_calls = [m for m in brain.messages if "keeps poking you" in m[-1]["content"]]
    assert len(prod_calls) <= 2 * 3  # initial + refills and one voice re-ask; bounded


def test_voice_too_long_dropped(spec, tmp_path):
    def long_tts(text, voice, seed=0):
        t = np.arange(int(3.0 * 24000))
        return (9000 * np.sin(2 * np.pi * 200 * t / 24000)).astype(np.int16).tobytes()

    res, _, _ = _run(spec, tmp_path, tts=long_tts, stt=None)
    assert not [l for l in res.lines if l["audio"]]
    assert any(r["failed"][0].startswith("V.too_long") for r in res.rejected)


def test_no_stt_marks_unchecked(spec, tmp_path):
    voice = lb.StubVoice()
    res, _, _ = _run(spec, tmp_path, tts=voice.tts, stt=None)
    assert res.state == "done" and all(l["stt"] == "unchecked" for l in res.lines if l["voiced"])


def test_text_only_without_tts(spec, tmp_path):
    res = lb.build_bank(spec, PERSONA, "v", tmp_path, chat=Brain(_scripts()), brain=LOCAL)
    assert res.state == "done" and not any(l["audio"] for l in res.lines)


# ── bank housekeeping, HTTP adapters, CLI ─────────────────────────────────────


def test_prune_keeps_three_per_match(spec, tmp_path):
    for i in range(5):
        d = tmp_path / f"k{i}"
        d.mkdir()
        (d / "bank.json").write_text(json.dumps({"spec": {"name": "fixture"}, "match": "teapot", "created": f"2026-01-0{i + 1}T00:00:00Z"}))
    removed = lb.prune_banks(tmp_path, 3)
    assert sorted(removed) == ["k0", "k1"] and sorted(p.name for p in tmp_path.iterdir()) == ["k2", "k3", "k4"]


def test_http_tts_uses_batch_priority():
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    seen = {}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["prio"] = self.headers.get("X-Voicebox-Priority")
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"\x00\x01" * 10)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        out = lb.http_tts(f"http://127.0.0.1:{srv.server_address[1]}", "m")("Hello.", "v", 0)
    finally:
        srv.shutdown()
    assert out == b"\x00\x01" * 10
    assert seen["path"] == "/v1/audio/speech" and seen["prio"] == "batch"
    assert seen["body"] == {"model": "m", "input": "Hello.", "voice": "v", "response_format": "pcm"}


def test_cli_dry_run_prints_ok(capsys, tmp_path):
    p = _ROOT / "examples" / "line_bank.py"
    s = importlib.util.spec_from_file_location("line_bank_cli", p)
    cli = importlib.util.module_from_spec(s)
    s.loader.exec_module(cli)
    rc = cli.main(["--dry-run", "--spec", str(FIX / "spec.json"), "--persona", str(FIX / "persona.txt"), "--voice", "demo", "--out", str(tmp_path)])
    out = capsys.readouterr().out.strip()
    assert rc == 0 and out == "LINES DRY OK buckets=5 lines=11 voiced=5", out
    assert not list(tmp_path.iterdir())  # a dry run writes nothing


def test_new_files_are_generic():
    """No IPv4 literals, no hosts but loopback, and (optionally) none of the strings in a private
    deny file named by LINE_BANK_PRIVATE_DENY (one term per line; unset = that part is skipped)."""
    import os
    import re

    files = [_ROOT / "patches" / "line_bank.py", _ROOT / "examples" / "line_bank.py", *FIX.iterdir()]
    for p in files:
        text = p.read_text()
        assert not re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", text.replace("127.0.0.1", "")), p
        hosts = re.findall(r"https?://([A-Za-z0-9._-]+)", text)
        assert all(h in ("localhost", "127.0.0.1") for h in hosts), (p, hosts)
    deny_file = os.environ.get("LINE_BANK_PRIVATE_DENY")
    if deny_file:
        terms = [t.strip().lower() for t in Path(deny_file).read_text().splitlines() if t.strip() and not t.startswith("#")]
        for p in (*files, Path(__file__)):
            low = p.read_text().lower()
            assert not [t for t in terms if t in low], p


# ── regenerate one bucket (`only`) ────────────────────────────────────────────


def test_only_regenerates_one_bucket_and_carries_the_rest(spec, tmp_path):
    full, _, voice = _run(spec, tmp_path)
    before = {l["id"]: l for l in full.lines}
    old_prod = [l for l in full.lines if l["situation"] == "prod" and l["qualifier"] == "tod.night"]
    assert len(old_prod) == 2 and all(l["audio"] for l in old_prod)
    others_audio = {l["audio"]: (full.dir / l["audio"]).read_bytes() for l in full.lines if l["audio"] and l not in old_prod}
    alt = _scripts()
    alt["late at night"] = [["Sleep, little pot.", "Hush, it is dark."]]
    res, _, _ = _run(spec, tmp_path, chat=Brain(alt), force=True, only="prod|tod.night")
    on_disk = json.loads((res.dir / "bank.json").read_text())
    assert len(on_disk["lines"]) == 11, len(on_disk["lines"])  # nothing else was lost
    new = [l for l in on_disk["lines"] if l["situation"] == "prod" and l["qualifier"] == "tod.night"]
    assert sorted(l["text"] for l in new) == ["Hush, it is dark.", "Sleep, little pot."]
    assert not {l["id"] for l in new} & {l["id"] for l in old_prod}
    for l in on_disk["lines"]:
        if l not in new:
            assert before[l["id"]] == l  # untouched, byte for byte in the record
    # audio: the other buckets' files are intact, the replaced bucket's old files are gone, the new ones exist
    present = {p.name for p in (res.dir / "audio").glob("*.pcm")}
    assert present == {Path(l["audio"]).name for l in on_disk["lines"] if l["audio"]} and len(present) == 5
    for rel, data in others_audio.items():
        assert (res.dir / rel).read_bytes() == data
    assert not any((res.dir / l["audio"]).exists() for l in old_prod)


def test_only_without_force_still_regenerates(spec, tmp_path):
    _run(spec, tmp_path)
    brain = Brain({"late at night": [["Sleep, little pot.", "Hush, it is dark."]]})
    res, _, _ = _run(spec, tmp_path, chat=brain, only="prod|tod.night")
    assert brain.calls > 0  # not answered from the cache
    assert {l["text"] for l in res.lines if l["qualifier"] == "tod.night" and l["situation"] == "prod"} == {"Sleep, little pot.", "Hush, it is dark."}
    assert len(res.lines) == 11


def test_only_unknown_bucket_is_an_error(spec, tmp_path):
    with pytest.raises(lb.SpecError):
        _run(spec, tmp_path, only="nope|x")


def test_address_insult_fails_but_a_thing_may_be_one(spec):
    for bad in ["Hey idiot.", "Nice try, moron.", "Idiot!", "Listen, dummy.", "Oh, you fool.", "Hey, stupid."]:
        assert "C5.address_insult" in _fails(spec, bad) or "C5.aimed_at_you" in _fails(spec, bad), bad
    for bad in ["Hey idiot.", "Nice try, moron.", "Idiot!", "Listen, dummy."]:
        assert "C5.address_insult" in _fails(spec, bad), bad
    for ok in ["This kettle is a moron about heat.", "What a stupid day.", "That clock is dumb.", "Nice try."]:
        assert _fails(spec, ok, sit="greet") == [], ok  # a bubble line (no syllable cap)


def _cli():
    p = _ROOT / "examples" / "line_bank.py"
    sp = importlib.util.spec_from_file_location("line_bank_cli2", p)
    cli = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(cli)
    return cli


def test_cli_url_only_brain_is_non_local_and_refused(monkeypatch, capsys, tmp_path):
    monkeypatch.delenv("VOICE_LINE_BANK_ALLOW_CLOUD", raising=False)
    args = ["--spec", str(FIX / "spec.json"), "--persona", str(FIX / "persona.txt"), "--voice", "v", "--out", str(tmp_path),
            "--brain-url", "http://localhost:1"]
    assert _cli().main(args) == 2  # waiting_local_brain, and no request was attempted (nothing listens there)
    assert "WAITING_LOCAL_BRAIN" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        _cli().main(args + ["--local"])  # the flag that bypassed the gate is gone


def test_cli_brains_json_local_flag_is_what_counts(monkeypatch, tmp_path):
    monkeypatch.delenv("VOICE_LINE_BANK_ALLOW_CLOUD", raising=False)
    seen = {}
    cli = _cli()
    real = cli.lb.build_bank
    monkeypatch.setattr(cli.lb, "build_bank", lambda *a, **k: seen.update(brain=k["brain"]) or real(*a, **k))
    bj = tmp_path / "brains.json"
    bj.write_text(json.dumps({"mine": {"base_url": "http://localhost:1/v1", "model": "m", "local": True}, "far": {"base_url": "http://localhost:1/v1", "local": False}}))
    base = ["--spec", str(FIX / "spec.json"), "--persona", str(FIX / "persona.txt"), "--voice", "v", "--out", str(tmp_path / "o"), "--brains-json", str(bj)]
    cli.main(base + ["--brain", "far"])
    assert seen["brain"]["local"] is False
