"""Multi-voice personas on every tier (spec: docs/plans/multi-voice-personas_spec.md MV1, maintainer notes, not in the public export).
speakers on the global and brain persona tiers, their storage,
resolution, chat reset, lint warnings on the ack, and a shared-persona turn split end to end through
LMOutputProcessor exactly as the pipeline calls it.
"""

from __future__ import annotations

import json
import sys
import types
from queue import Queue

import pytest

import patches.test_brain_control as bct  # installs the speech_to_speech stubs brain_control needs
from patches import brain_control, client_hello, device_persona

A = "device-aaaa"
VOICES = ["voice-house", "voice-a", "voice-b", "voice-c"]
TEXT = "Two heads of one dragon, Ada and Bo, argue.\n[Ada] I want to plan it. [Bo] I want to blast it."
SPEAKERS = {"Ada": "voice-a", "Bo": "voice-b"}


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_PERSONA_FILE", str(tmp_path / "persona.json"))
    device_persona.reset_for_tests()
    client_hello.reset_for_tests()
    yield
    device_persona.reset_for_tests()
    client_hello.reset_for_tests()


class _Chat:
    def __init__(self, size=10):
        self.size = size
        self.resets = 0

    def reset(self):
        self.resets += 1


def _remote_tts():
    return types.SimpleNamespace(base_url="http://127.0.0.1:9", voice="voice-house", instructions="")


def _bc(tmp_path, monkeypatch, tts=None, instructions="Shared persona."):
    rc = bct._FakeRuntimeConfig(instructions)
    rc.chat = _Chat()
    bc = bct._make_brain_control(tmp_path, runtime_config=rc, tts_handler=tts if tts is not None else _remote_tts())
    monkeypatch.setattr(bc, "_predefined_voices", lambda: list(VOICES))
    return bc


def _set(bc, **keys):
    return bc.handle({"type": "config_set", **keys})


# ── storage and compat ───────────────────────────────────────────────────


def test_old_persona_file_without_speakers_loads_unchanged(tmp_path, monkeypatch):
    (tmp_path / "persona.json").write_text(json.dumps(
        {"version": 2, "global": "Old global.", "brains": {"coder": {"mode": "custom", "text": "Old coder."}}}))
    store = brain_control.load_persona_store()
    assert store["global"] == "Old global." and store["global_speakers"] == {}
    assert store["brains"]["coder"] == {"mode": "custom", "text": "Old coder."}
    bc = _bc(tmp_path, monkeypatch)
    assert bc.persona_speakers == {} and bc._config_state()["persona"] == "Old coder."


def test_global_speakers_round_trip_through_the_file(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    ack = _set(bc, persona=TEXT, speakers=SPEAKERS)
    assert ack["ok"] is True, ack
    assert json.loads((tmp_path / "persona.json").read_text())["global_speakers"] == SPEAKERS
    again = _bc(tmp_path, monkeypatch)
    assert again.persona_speakers == SPEAKERS
    assert again._config_state()["persona_tiers"]["global_speakers"] == SPEAKERS
    assert device_persona.shared_speakers() == SPEAKERS


def test_brain_speakers_round_trip_and_ride_with_their_text(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    ack = _set(bc, persona_scope="brain", persona_mode="custom", persona=TEXT, speakers=SPEAKERS)
    assert ack["ok"] is True, ack
    tiers = ack["persona_tiers"]
    assert tiers["resolved_from"] == "brain_custom"
    assert tiers["brain_speakers"] == SPEAKERS and tiers["global_speakers"] == {} and tiers["speakers"] == SPEAKERS
    assert brain_control.load_persona_store()["brains"]["coder"]["speakers"] == SPEAKERS


def test_effective_speakers_are_those_of_the_tier_that_supplied_the_text(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    _set(bc, persona=TEXT, speakers={"Ada": "voice-a", "Bo": ""})
    assert bc.persona_speakers == {"Ada": "voice-a", "Bo": ""}
    # a brain tier with text and NO speakers takes precedence, so no speakers are in force
    _set(bc, persona_scope="brain", persona="Brain text, plain.")
    assert bc.persona_speakers == {} and device_persona.shared_speakers() == {}
    assert bc._config_state()["persona_tiers"]["global_speakers"] == {"Ada": "voice-a", "Bo": ""}
    # inherit again: the global's speakers come back with the global text
    _set(bc, persona_scope="brain", persona_mode="inherit")
    assert bc.persona_speakers == {"Ada": "voice-a", "Bo": ""}


def test_instructions_carry_the_rule_line_but_the_reported_persona_is_the_text(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    state = _set(bc, persona=TEXT, speakers=SPEAKERS)
    instructions = bc.runtime_config.session.instructions
    assert instructions.startswith(TEXT) and "Several voices speak in your replies: Ada, Bo" in instructions
    assert state["persona"] == TEXT  # the panel must not save the rule line back into the text


# ── speakers belong to the tier's text ───────────────────────────────────


def test_new_text_without_speakers_clears_them(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    _set(bc, persona=TEXT, speakers=SPEAKERS)
    ack = _set(bc, persona="A plain persona now.")
    assert ack["ok"] and ack["persona_tiers"]["global_speakers"] == {} and bc.persona_speakers == {}
    assert "global_speakers" not in json.loads((tmp_path / "persona.json").read_text())
    assert bc.runtime_config.session.instructions == "A plain persona now."


def test_speakers_alone_need_text_on_that_tier(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    ack = _set(bc, speakers=SPEAKERS)
    assert ack["ok"] is False and "persona text" in ack["error"]
    ack = _set(bc, persona_scope="brain", speakers=SPEAKERS)
    assert ack["ok"] is False and "persona text" in ack["error"]
    assert bc.persona_speakers == {}
    # speakers with a cleared text are refused too
    ack = _set(bc, persona="", speakers=SPEAKERS)
    assert ack["ok"] is False


def test_speakers_alone_attach_to_existing_text_and_keep_it(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    _set(bc, persona=TEXT)
    ack = _set(bc, speakers=SPEAKERS)
    assert ack["ok"] is True, ack
    assert ack["persona"] == TEXT and bc.persona_speakers == SPEAKERS
    ack = _set(bc, speakers={})
    assert ack["ok"] and bc.persona_speakers == {} and ack["persona"] == TEXT


# ── chat reset ───────────────────────────────────────────────────────────


def test_a_change_of_effective_speakers_resets_the_chat(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    _set(bc, persona=TEXT)
    before = bc.runtime_config.chat.resets
    ack = _set(bc, speakers=SPEAKERS)
    assert ack["chat_reset"] is True and bc.runtime_config.chat.resets == before + 1
    # a voice-only change of the same names is a change of speakers too (the device tier does the same)
    ack = _set(bc, speakers={"Ada": "voice-c", "Bo": "voice-b"})
    assert ack["chat_reset"] is True
    # the same speakers again: nothing changed, nothing reset
    before = bc.runtime_config.chat.resets
    ack = _set(bc, speakers={"Ada": "voice-c", "Bo": "voice-b"})
    assert ack["chat_reset"] is False and bc.runtime_config.chat.resets == before


# ── validation: the same function and backend check as the device tier ───


@pytest.mark.parametrize("scope", ["global", "brain"])
def test_speakers_are_refused_on_a_backend_without_per_request_voices(tmp_path, monkeypatch, scope):
    bc = _bc(tmp_path, monkeypatch, tts=types.SimpleNamespace(voice="v", instructions=""))
    ack = _set(bc, persona_scope=scope, persona=TEXT, speakers=SPEAKERS)
    assert ack["ok"] is False and "remote-speech" in ack["error"]
    assert bc.persona_speakers == {} and bc.persona_store["global"] == ""


@pytest.mark.parametrize("bad, fragment", [
    ({"a]b": "voice-a"}, "invalid speaker name"),
    ({"Ada": "no-such-voice"}, "unknown voice"),
    ({f"S{i}": "" for i in range(7)}, "at most"),
    ({"Ada": "", "ada": ""}, "duplicate"),
    ("Ada", "object"),
])
def test_bad_speakers_apply_nothing(tmp_path, monkeypatch, bad, fragment):
    bc = _bc(tmp_path, monkeypatch)
    ack = _set(bc, persona=TEXT, speakers=bad)
    assert ack["ok"] is False and fragment in ack["error"], ack
    assert bc.persona_store["global"] == "" and bc.runtime_config.session.instructions == "Shared persona."


# ── lint warnings on the ack ─────────────────────────────────────────────


def test_ack_carries_lint_warnings_only_when_there_are_some(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    clean = _set(bc, persona=TEXT, speakers=SPEAKERS)
    assert "warnings" not in clean
    narrated = _set(bc, persona="Name Ada when it speaks, like 'Ada wants to plan.' Bo bites. [Cy] hi",
                    speakers=SPEAKERS)
    assert narrated["ok"] is True  # warnings never block
    assert isinstance(narrated["warnings"], list) and all(isinstance(w, str) for w in narrated["warnings"])
    assert any("narrates Ada" in w for w in narrated["warnings"])
    assert any("[Cy]" in w for w in narrated["warnings"])
    plain = _set(bc, persona="No voices here [at all].")
    assert "warnings" not in plain


def test_device_scope_writes_are_linted_too(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    ack = bc.handle({"type": "config_set", "_device_id": A, "persona_scope": "device",
                     "persona": "Ada says hi. Bo is loud.", "speakers": SPEAKERS})
    assert ack["ok"] is True, ack
    assert any("narrates Ada" in w for w in ack["warnings"])


# ── the real call path: a shared-persona turn through LMOutputProcessor ──


def _lmp():
    """The lm_output_processor module under the stubs it was imported with. Imported lazily, and
    through test_lm_output_processor only when nothing has imported it yet: pytest also loads that
    file under its bare name, and a second import of its stubs would rebind the message classes
    out from under a processor that already holds the first set."""
    if "patches.lm_output_processor" not in sys.modules:
        import patches.test_lm_output_processor  # noqa: F401  (installs the upstream stubs)
    from patches import lm_output_processor
    return lm_output_processor


def _processor(lmp, **setup_kwargs):
    return lmp.LMOutputProcessor(None, queue_in=Queue(), queue_out=Queue(), setup_kwargs=setup_kwargs)


def _chunk(lmp, runtime_config, text):
    return lmp.LLMResponseChunk(
        text=text, tools=[], runtime_config=runtime_config, turn_id="turn-1", turn_revision=0,
        cancel_generation=False, language_code=None, response=None, speech_stopped_at_s=None)


class _Session:
    def __init__(self, instructions="Shared."):
        self.instructions = instructions

    def model_copy(self, update=None):
        s = _Session(self.instructions)
        for k, v in (update or {}).items():
            setattr(s, k, v)
        return s


class _SharedRC:
    def __init__(self):
        self.chat = _Chat()
        self.session = _Session()

    def model_copy(self, update=None):
        rc = _SharedRC()
        rc.chat = update.get("chat", self.chat)
        rc.session = update.get("session", self.session)
        return rc


def test_shared_turn_with_speakers_splits_into_per_speaker_tts_inputs(tmp_path, monkeypatch):
    lmp = _lmp()
    bc = _bc(tmp_path, monkeypatch)
    assert _set(bc, persona=TEXT, speakers={"Ada": "voice-a", "Bo": ""})["ok"]
    tq = Queue()
    proc = _processor(lmp, text_output_queue=tq)
    # exactly as the pipeline calls it: the shared runtime config, streamed chunks, then the end
    out = []
    for text in ("[Ada] Plan first.", "[Bo] Burn it down!", "[Ada] Fine."):
        out += list(proc.process(_chunk(lmp, bc.runtime_config, text)))
    out += list(proc.process(lmp.EndOfResponse(turn_id="turn-1", turn_revision=0, cancel_generation=None,
                                               error=None)))
    spoken = [o for o in out if isinstance(o, lmp.TTSInput)]
    # Bo's voice "" and the persona's own voice are the server's current voice: no per-request voice.
    assert [(o.text, o.speaker, o.voice, o.speaker_cue) for o in spoken] == [
        ("Plan first.", "Ada", "voice-a", True),
        ("Burn it down!", "Bo", None, True),
        ("Fine.", "Ada", "voice-a", True),
    ]
    texts = []
    while not tq.empty():
        texts.append(getattr(tq.get_nowait(), "text", ""))
    assert all("[" not in t and "]" not in t for t in texts)


def test_shared_turn_after_clearing_speakers_is_untouched_again(tmp_path, monkeypatch):
    lmp = _lmp()
    bc = _bc(tmp_path, monkeypatch)
    _set(bc, persona=TEXT, speakers=SPEAKERS)
    _set(bc, persona="Plain now.")
    out = [o for o in _processor(lmp).process(_chunk(lmp, bc.runtime_config, "[Ada] hi."))
           if isinstance(o, lmp.TTSInput)]
    assert [(o.text, o.speaker, o.voice) for o in out] == [("[Ada] hi.", None, None)]


def test_device_tier_keeps_precedence_over_shared_speakers(tmp_path, monkeypatch):
    lmp = _lmp()
    bc = _bc(tmp_path, monkeypatch)
    _set(bc, persona=TEXT, speakers=SPEAKERS)
    device_persona.set_entry(A, {"text": "Keeper.", "voice": "voice-c", "verbosity": "middle", "speakers": {}})
    rc = device_persona.runtime_config_for_turn(_SharedRC(), {"device_id": A})
    out = [o for o in _processor(lmp).process(_chunk(lmp, rc, "[Ada] hi.")) if isinstance(o, lmp.TTSInput)]
    # the device has no speakers of its own: its turn is not split by the shared persona's
    assert [(o.text, o.speaker, o.voice) for o in out] == [("[Ada] hi.", None, "voice-c")]
