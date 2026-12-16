"""Device persona tier through BrainControl and the streamer: config_set/config_get with
`persona_scope: "device"`, isolation of every other client, persistence, the clear path, global
verbosity, and the length advice in the device line yielding to the verbosity lever
(docs/plans/device-persona-tier_spec.md, maintainer notes, not in the public export).
"""

from __future__ import annotations

import json
import types

import pytest

import patches.test_brain_control as bct  # installs the speech_to_speech stubs brain_control needs
from patches import brain_control, client_hello, device_persona
from patches.test_client_hello import hello

A, B = "device-aaaa", "device-bbbb"
VOICES = ["voice-house", "voice-a", "voice-b", "voice-c"]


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
    # The remote-speech surface `_set_voice` feature-detects: base_url + a settable voice.
    return types.SimpleNamespace(base_url="http://127.0.0.1:9", voice="voice-house", instructions="")


def _bc(tmp_path, monkeypatch, tts=None):
    rc = bct._FakeRuntimeConfig("Shared persona.")
    rc.chat = _Chat()
    bc = bct._make_brain_control(tmp_path, runtime_config=rc, tts_handler=tts if tts is not None else _remote_tts())
    monkeypatch.setattr(bc, "_predefined_voices", lambda: list(VOICES))
    return bc


def _set(bc, device_id, **keys):
    return bc.handle({"type": "config_set", "_device_id": device_id, **keys})


def _get(bc, device_id):
    return bc.handle({"type": "config_get", "_device_id": device_id})


KEEPER = dict(persona_scope="device", persona="You are a lighthouse keeper.", voice="voice-a", verbosity="unhinged",
              speakers={"Bravo": "voice-b", "Charlie": "voice-c"})


def test_device_scope_applies_to_the_sender_only(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    before_b = _get(bc, B)

    ack = _set(bc, A, **KEEPER)

    assert ack["ok"] is True, ack
    assert ack["persona_tiers"]["resolved_from"] == "device"
    assert ack["device_tier"] == {
        "device_id": A, "active": True, "persona": "You are a lighthouse keeper.", "voice": "voice-a",
        "verbosity": "unhinged", "speakers": {"Bravo": "voice-b", "Charlie": "voice-c"},
    }
    # Nothing shared moved: global voice, shared instructions, shared chat.
    assert bc.tts_handler.voice == "voice-house"
    assert bc.runtime_config.session.instructions == "Shared persona."
    assert bc.runtime_config.chat.resets == 0
    assert ack["chat_reset"] is False

    after_b = _get(bc, B)
    assert after_b["device_tier"]["active"] is False
    for key in ("persona", "persona_tiers", "voice", "verbosity", "active_brain"):
        assert after_b[key] == before_b[key], key
    assert after_b["persona_tiers"]["resolved_from"] != "device"


def test_client_without_hello_cannot_use_device_scope(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    ack = bc.handle({"type": "config_set", **KEEPER})
    assert ack["ok"] is False
    assert "client_hello" in ack["error"]
    assert device_persona.entries() == {}
    assert bc.tts_handler.voice == "voice-house"


def test_device_scope_voice_never_touches_the_global_voice_even_when_it_fails(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    ack = _set(bc, A, persona_scope="device", persona="You are a lighthouse keeper.", voice="no-such-voice")
    assert ack["ok"] is False and "unknown voice" in ack["error"]
    assert device_persona.entries() == {}  # validated together, nothing applied
    assert bc.tts_handler.voice == "voice-house"


@pytest.mark.parametrize(
    "keys, fragment",
    [
        ({"verbosity": "loud"}, "verbosity"),
        ({"speakers": {"a]b": "voice-b"}}, "speaker"),
        ({"speakers": {"Bravo": "no-such-voice"}}, "unknown voice"),
        ({"persona_mode": "preset"}, "persona mode"),
        ({"persona": 5}, "persona must be text"),
    ],
)
def test_device_scope_validation_applies_nothing(tmp_path, monkeypatch, keys, fragment):
    bc = _bc(tmp_path, monkeypatch)
    ack = _set(bc, A, persona_scope="device", **{"persona": "You are a lighthouse keeper.", **keys})
    assert ack["ok"] is False and fragment in ack["error"], ack
    assert device_persona.entries() == {}


def test_partial_update_needs_an_entry_and_keeps_the_text(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    ack = _set(bc, A, persona_scope="device", verbosity="short")
    assert ack["ok"] is False and "persona text first" in ack["error"]

    assert _set(bc, A, **KEEPER)["ok"]
    ack = _set(bc, A, persona_scope="device", verbosity="short", voice="")
    assert ack["ok"] is True
    assert ack["device_tier"]["persona"] == "You are a lighthouse keeper."
    assert ack["device_tier"]["verbosity"] == "short"
    assert ack["device_tier"]["voice"] == ""
    assert ack["device_tier"]["speakers"] == {"Bravo": "voice-b", "Charlie": "voice-c"}
    ack = _set(bc, A, persona_scope="device", speakers={})
    assert ack["device_tier"]["speakers"] == {}


def test_new_entry_defaults_to_middle_verbosity(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    ack = _set(bc, A, persona_scope="device", persona="You are a gardener.")
    assert ack["device_tier"]["verbosity"] == "middle"
    assert ack["device_tier"]["voice"] == "" and ack["device_tier"]["speakers"] == {}


@pytest.mark.parametrize("clear", [{"persona": ""}, {"persona_mode": "inherit"}])
def test_clear_path_returns_the_device_to_the_shared_chain(tmp_path, monkeypatch, clear):
    bc = _bc(tmp_path, monkeypatch)
    shared_tier = _get(bc, A)["persona_tiers"]["resolved_from"]
    _set(bc, A, **KEEPER)
    ack = _set(bc, A, persona_scope="device", **clear)
    assert ack["ok"] is True
    assert ack["device_tier"]["active"] is False
    assert ack["persona_tiers"]["resolved_from"] == shared_tier
    assert device_persona.entry(A) is None


def test_device_tier_persists_in_the_persona_store_and_reloads(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    bc.handle({"type": "config_set", "persona": "Global words."})
    _set(bc, A, **KEEPER)
    bc.handle({"type": "config_set", "verbosity": "short"})

    stored = json.loads((tmp_path / "persona.json").read_text())
    assert stored["version"] == 3
    assert stored["global"] == "Global words."
    assert stored["verbosity"] == "short"
    assert stored["devices"][A]["voice"] == "voice-a"

    device_persona.reset_for_tests()
    again = _bc(tmp_path, monkeypatch)
    assert device_persona.entry(A)["speakers"] == {"Bravo": "voice-b", "Charlie": "voice-c"}
    assert _get(again, A)["persona_tiers"]["resolved_from"] == "device"
    assert _get(again, B)["verbosity"] == "short"

    _set(again, A, persona_scope="device", persona_mode="inherit")
    again.handle({"type": "config_set", "verbosity": ""})
    stored = json.loads((tmp_path / "persona.json").read_text())
    # Neither feature in use any more: back to the exact v2 file an older build reads.
    assert stored == {"version": 2, "global": "Global words.", "brains": {}}


def test_store_with_only_a_device_entry_is_not_deleted(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    _set(bc, A, **KEEPER)
    assert (tmp_path / "persona.json").is_file()
    _set(bc, A, persona_scope="device", persona="")
    assert not (tmp_path / "persona.json").exists()


def test_old_v2_store_still_loads(tmp_path, monkeypatch):
    (tmp_path / "persona.json").write_text(json.dumps({"version": 2, "global": "Old global.", "brains": {}}))
    bc = _bc(tmp_path, monkeypatch)
    assert bc.runtime_config.session.instructions == "Old global."
    assert device_persona.entries() == {} and device_persona.global_verbosity() == ""


def test_global_verbosity_is_set_reported_and_validated(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    state = _get(bc, B)
    assert state["verbosity"] == "" and state["verbosity_levels"] == ["short", "middle", "unhinged"]
    assert bc.handle({"type": "config_set", "verbosity": "loud"})["ok"] is False
    ack = bc.handle({"type": "config_set", "verbosity": "middle"})
    assert ack["ok"] is True and ack["verbosity"] == "middle"
    # A device-scope verbosity never moves the global one.
    _set(bc, A, **KEEPER)
    assert _get(bc, B)["verbosity"] == "middle"


def test_reset_chat_from_a_device_tier_resets_only_its_thread(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    _set(bc, A, **KEEPER)

    class RC:
        def __init__(self, chat, session):
            self.chat, self.session = chat, session

        def model_copy(self, update=None):
            return RC(update.get("chat", self.chat), update.get("session", self.session))

    class Session:
        instructions = "Shared persona."

        def model_copy(self, update=None):
            s = Session()
            s.instructions = update["instructions"]
            return s

    shared = RC(bc.runtime_config.chat, Session())
    thread = device_persona.runtime_config_for_turn(shared, {"device_id": A}).chat
    ack = _set(bc, A, reset_chat=True)
    assert ack["chat_reset"] is True
    assert thread.resets == 1 and bc.runtime_config.chat.resets == 0
    bc.handle({"type": "config_set", "_device_id": B, "reset_chat": True})
    assert bc.runtime_config.chat.resets == 1 and thread.resets == 1


def test_per_device_voice_needs_a_per_request_voice_backend(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch, tts=bct._FakeTTSHandler(voice="alba"))
    ack = _set(bc, A, persona_scope="device", persona="You are a lighthouse keeper.", voice="voice-a")
    assert ack["ok"] is False and "remote-speech" in ack["error"]
    ack = _set(bc, A, persona_scope="device", persona="You are a lighthouse keeper.", voice="")
    assert ack["ok"] is True


def test_device_personas_summary_names_known_devices(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    client_hello.update(1, hello(A, "Desk Pal"))
    _set(bc, A, **KEEPER)
    summary = _get(bc, B)["device_personas"]
    assert summary == [{
        "device_id": A, "name": "Desk Pal", "connected": True, "voice": "voice-a",
        "verbosity": "unhinged", "speakers": ["Bravo", "Charlie"], "chars": len("You are a lighthouse keeper."),
    }]


def _origin_for(client_id, device_id, **fields):
    client_hello.update(client_id, hello(device_id, **fields))
    client_hello.note_ptt(client_id, "down")


def test_device_line_length_advice_yields_to_a_verbosity_in_force(tmp_path, monkeypatch):
    bc = _bc(tmp_path, monkeypatch)
    bc.llm_handler.device_line_provider = None
    bc._configure_memory()
    _origin_for(1, A, kind="wearable", screen=None)
    assert "Keep answers" in bc.llm_handler.device_line_provider()
    _set(bc, A, **KEEPER)
    line = bc.llm_handler.device_line_provider()
    assert line and "Keep answers" not in line
    # Another device keeps its length advice while the global lever is unset.
    client_hello.note_ptt(1, "up")
    client_hello.release_turn()
    _origin_for(2, B, kind="wearable", screen=None)
    assert "Keep answers" in bc.llm_handler.device_line_provider()


def test_broadcast_snapshots_carry_no_device_tier_per_client_replies_do(tmp_path, monkeypatch):
    streamer = bct._FakeStreamer()
    bc = _bc(tmp_path, monkeypatch)
    bc.streamer = streamer
    bc.parrot_gate = bct._FakeParrotGate()
    _set(bc, A, **KEEPER)
    # Broadcast form: no requester, so no per-device view and no device tier in resolved_from.
    broadcast = bc._config_state()
    assert "device_tier" not in broadcast
    assert broadcast["persona_tiers"]["resolved_from"] != "device"
    bc.handle({"type": "config_set", "_device_id": A, "parrot": True})  # a branch that broadcasts
    assert streamer.broadcasts and all("device_tier" not in b for b in streamer.broadcasts)
    # Per-client replies keep it.
    assert _get(bc, A)["device_tier"]["active"] is True
    assert _get(bc, B)["device_tier"]["active"] is False
