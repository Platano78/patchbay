"""Device persona tier: per-device persona, voice, verbosity, speakers and conversation thread
(docs/plans/device-persona-tier_spec.md, maintainer notes, not in the public export).

The property that matters most: a device with an entry gets its own runtime config for its turns,
and every other client keeps the shared one, untouched.
"""

from __future__ import annotations

import pytest

from patches import device_persona as dp


class FakeChat:
    def __init__(self, size):
        self.size = size
        self.items = []

    def add_item(self, item):
        self.items.append(item)

    def reset(self):
        self.items = []


class FakeSession:
    def __init__(self, instructions=None, tools=None):
        self.instructions = instructions
        self.tools = tools if tools is not None else []

    def model_copy(self, update=None):
        clone = FakeSession(self.instructions, self.tools)
        for k, v in (update or {}).items():
            setattr(clone, k, v)
        return clone


class FakeRC:
    def __init__(self, chat=None, session=None):
        self.chat = chat or FakeChat(12)
        self.session = session or FakeSession("Shared persona.", ["tool-a"])

    def model_copy(self, update=None):
        clone = FakeRC(self.chat, self.session)
        for k, v in (update or {}).items():
            setattr(clone, k, v)
        return clone


A = {"device_id": "device-aaaa"}
B = {"device_id": "device-bbbb"}


@pytest.fixture(autouse=True)
def _clean():
    dp.reset_for_tests()
    yield
    dp.reset_for_tests()


def _entry(**kw):
    base = {"text": "You are a lighthouse keeper.", "voice": "", "verbosity": "middle", "speakers": {}}
    base.update(kw)
    return base


# ── verbosity ─────────────────────────────────────────────────────────────


def test_verbosity_lines_are_generic_and_distinct():
    short, middle, unhinged = (dp.verbosity_line(level) for level in dp.VERBOSITY_LEVELS)
    assert dp.VERBOSITY_LEVELS == ("short", "middle", "unhinged")
    assert "one to three sentences" in short
    assert "few sentences" in middle
    assert "in character" in unhinged and "fact" in unhinged
    assert len({short, middle, unhinged}) == 3
    assert dp.verbosity_line("") == "" and dp.verbosity_line("loud") == ""


def test_global_verbosity_defaults_to_unset_so_shared_turns_get_no_line():
    shared = FakeRC()
    assert dp.global_verbosity() == ""
    assert dp.verbosity_line_for(shared) == ""
    dp.set_global_verbosity("short")
    assert dp.verbosity_line_for(shared) == dp.verbosity_line("short")


def test_device_turn_uses_device_verbosity_not_global():
    dp.set_global_verbosity("short")
    dp.set_entry("device-aaaa", _entry(verbosity="unhinged"))
    rc = dp.runtime_config_for_turn(FakeRC(), A)
    assert dp.verbosity_line_for(rc) == dp.verbosity_line("unhinged")


def test_verbosity_in_force_by_origin():
    assert not dp.verbosity_in_force(B)
    dp.set_entry("device-aaaa", _entry())
    assert dp.verbosity_in_force(A)
    assert not dp.verbosity_in_force(B)
    assert not dp.verbosity_in_force(None)
    dp.set_global_verbosity("middle")
    assert dp.verbosity_in_force(B)


# ── tier resolution across two sockets ───────────────────────────────────


def test_device_with_entry_gets_its_own_runtime_config_other_device_gets_shared():
    shared = FakeRC()
    dp.set_entry("device-aaaa", _entry(voice="keeper-voice"))

    rc_a = dp.runtime_config_for_turn(shared, A)
    rc_b = dp.runtime_config_for_turn(shared, B)
    rc_none = dp.runtime_config_for_turn(shared, None)

    assert rc_b is shared and rc_none is shared
    assert rc_a is not shared
    assert rc_a.chat is not shared.chat
    assert rc_a.chat.size == shared.chat.size
    assert rc_a.session.instructions == "You are a lighthouse keeper."
    assert rc_a.session.tools == ["tool-a"]
    # The shared config is untouched by the device turn.
    assert shared.session.instructions == "Shared persona."


def test_device_thread_is_stable_across_turns_and_profile_resolves_from_it():
    shared = FakeRC()
    dp.set_entry("device-aaaa", _entry(voice="keeper-voice", speakers={"Bravo": "voice-b"}))
    first = dp.runtime_config_for_turn(shared, A)
    first.chat.add_item("user turn 1")
    second = dp.runtime_config_for_turn(shared, A)
    assert second.chat is first.chat and second.chat.items == ["user turn 1"]
    profile = dp.profile_for_runtime_config(second)
    assert profile["device_id"] == "device-aaaa"
    assert profile["voice"] == "keeper-voice"
    assert profile["speakers"] == {"Bravo": "voice-b"}
    assert dp.profile_for_runtime_config(shared) is None
    assert dp.profile_for_runtime_config(None) is None


def test_profile_resolves_through_a_request_scoped_chat_wrapper():
    shared = FakeRC()
    dp.set_entry("device-aaaa", _entry())
    rc = dp.runtime_config_for_turn(shared, A)

    class Wrapper:
        def __init__(self, chat):
            self._chat = chat

    wrapped = rc.model_copy(update={"chat": Wrapper(rc.chat)})
    assert dp.profile_for_runtime_config(wrapped)["device_id"] == "device-aaaa"


def test_speakers_line_is_appended_to_device_instructions():
    dp.set_entry("device-aaaa", _entry(speakers={"Alpha": "", "Bravo": "voice-b"}))
    rc = dp.runtime_config_for_turn(FakeRC(), A)
    assert rc.session.instructions.startswith("You are a lighthouse keeper.")
    assert "[Alpha]" in rc.session.instructions and "Bravo" in rc.session.instructions


def test_text_change_resets_the_thread_voice_change_does_not():
    shared = FakeRC()
    dp.set_entry("device-aaaa", _entry())
    rc = dp.runtime_config_for_turn(shared, A)
    rc.chat.add_item("x")
    assert dp.set_entry("device-aaaa", _entry(voice="other", verbosity="short")) is False
    assert rc.chat.items == ["x"]
    assert dp.set_entry("device-aaaa", _entry(text="You are a robot.")) is True
    assert rc.chat.items == []


def test_speakers_change_resets_the_thread():
    shared = FakeRC()
    dp.set_entry("device-aaaa", _entry())
    rc = dp.runtime_config_for_turn(shared, A)
    rc.chat.add_item("x")
    assert dp.set_entry("device-aaaa", _entry(speakers={"Charlie": ""})) is True
    assert rc.chat.items == []


def test_clearing_drops_the_thread_and_returns_the_device_to_shared():
    shared = FakeRC()
    dp.set_entry("device-aaaa", _entry())
    old = dp.runtime_config_for_turn(shared, A)
    dp.set_entry("device-aaaa", None)
    assert dp.entry("device-aaaa") is None
    assert dp.runtime_config_for_turn(shared, A) is shared
    assert dp.profile_for_runtime_config(old) is None
    dp.set_entry("device-aaaa", _entry())
    assert dp.runtime_config_for_turn(shared, A).chat is not old.chat


def test_reset_thread_only_touches_that_device():
    shared = FakeRC()
    shared.chat.add_item("shared turn")
    dp.set_entry("device-aaaa", _entry())
    dp.set_entry("device-bbbb", _entry(text="You are a gardener."))
    rc_a = dp.runtime_config_for_turn(shared, A)
    rc_b = dp.runtime_config_for_turn(shared, B)
    rc_a.chat.add_item("a")
    rc_b.chat.add_item("b")
    assert dp.reset_thread("device-aaaa") is True
    assert rc_a.chat.items == [] and rc_b.chat.items == ["b"] and shared.chat.items == ["shared turn"]
    assert dp.reset_thread("device-zzzz") is False


def test_voice_for_origin():
    dp.set_entry("device-aaaa", _entry(voice="keeper-voice"))
    assert dp.voice_for_origin(A) == "keeper-voice"
    assert dp.voice_for_origin(B) is None
    assert dp.voice_for_origin(None) is None
    dp.set_entry("device-aaaa", _entry(voice=""))
    assert dp.voice_for_origin(A) is None


# ── validation and load sanitising ───────────────────────────────────────


def test_validate_speakers():
    ok, err, clean = dp.validate_speakers({"Alpha": "v1", "Bravo": ""})
    assert ok and clean == {"Alpha": "v1", "Bravo": ""}
    assert dp.validate_speakers(None) == (True, "", {})
    assert dp.validate_speakers({})[0]
    assert not dp.validate_speakers(["Alpha"])[0]
    assert not dp.validate_speakers({"Alpha": "v", "alpha": "w"})[0]  # duplicate ignoring case
    assert not dp.validate_speakers({"a]b": "v"})[0]
    assert not dp.validate_speakers({"Ok": 3})[0]
    assert not dp.validate_speakers({"Ok": "bad\nvoice"})[0]
    assert not dp.validate_speakers({f"S{i}": "" for i in range(dp.MAX_SPEAKERS + 1)})[0]


def test_validate_voice_id():
    assert dp.validate_voice_id("") == (True, "")
    assert dp.validate_voice_id("voice-abc_1")[0]
    assert not dp.validate_voice_id(5)[0]
    assert not dp.validate_voice_id("x" * 101)[0]
    assert not dp.validate_voice_id("a\x00b")[0]


def test_sanitize_entry_drops_bad_fields_and_entries():
    assert dp.sanitize_entry({"text": "Hi.", "voice": "v", "verbosity": "short", "speakers": {"A": "v"}}) == {
        "text": "Hi.", "voice": "v", "verbosity": "short", "speakers": {"A": "v"}}
    # Defaults fill in, junk fields are dropped rather than failing the entry.
    assert dp.sanitize_entry({"text": "Hi.", "verbosity": "loud", "voice": 3, "speakers": "x"}) == {
        "text": "Hi.", "voice": "", "verbosity": "middle", "speakers": {}}
    assert dp.sanitize_entry({"text": ""}) is None
    assert dp.sanitize_entry({"text": "bad\x01"}) is None
    assert dp.sanitize_entry("text") is None


def test_load_takes_only_valid_device_ids_and_entries():
    dp.load({"device-aaaa": {"text": "Hi."}, "bad id!": {"text": "Hi."}, "device-cccc": {"text": ""}}, "short")
    assert set(dp.entries()) == {"device-aaaa"}
    assert dp.global_verbosity() == "short"
    dp.load(None, "nonsense")
    assert dp.entries() == {} and dp.global_verbosity() == ""


def test_entries_is_a_copy():
    dp.set_entry("device-aaaa", _entry())
    snapshot = dp.entries()
    snapshot["device-aaaa"]["text"] = "mutated"
    assert dp.entry("device-aaaa")["text"] == "You are a lighthouse keeper."


# ── the transcription notifier's per-turn swap ───────────────────────────


def test_turn_runtime_config_swaps_for_the_turn_and_restores():
    holder = type("Notifier", (), {})()
    holder.runtime_config = shared = FakeRC()
    dp.set_entry("device-aaaa", _entry())
    with dp.turn_runtime_config(holder, A) as rc:
        assert holder.runtime_config is rc and rc is not shared
        holder.runtime_config.chat.add_item("user words")
    assert holder.runtime_config is shared
    assert shared.chat.items == []
    assert dp.runtime_config_for_turn(shared, A).chat.items == ["user words"]
    with dp.turn_runtime_config(holder, B) as rc:
        assert rc is shared
    holder.runtime_config = None
    with dp.turn_runtime_config(holder, A) as rc:  # realtime mode: no runtime config
        assert rc is None


# ── caps ─────────────────────────────────────────────────────────────────


def test_entries_are_capped_least_recently_seen_goes_first(caplog):
    import time as _time

    old = _time.time() - 40 * 86400
    for i in range(dp.MAX_DEVICES):
        dp.set_entry(f"device-{i:04d}", {**_entry(), "seen": old + i})
    shared = FakeRC()
    dp.runtime_config_for_turn(shared, {"device_id": "device-0000"})  # a turn marks it seen now
    with caplog.at_level("INFO"):
        dp.set_entry("device-new1", _entry())
    assert len(dp.entries()) == dp.MAX_DEVICES
    assert dp.entry("device-0000") is not None  # seen just now
    assert dp.entry("device-0001") is None  # least recently seen
    assert "device-0001" in caplog.text
    assert len(dp._threads) <= dp.MAX_DEVICES


def test_evicting_an_entry_seen_within_30_days_logs_a_warning(caplog):
    for i in range(dp.MAX_DEVICES):
        dp.set_entry(f"device-{i:04d}", _entry())
    with caplog.at_level("WARNING"):
        dp.set_entry("device-new1", _entry())
    assert len(dp.entries()) == dp.MAX_DEVICES
    assert any(r.levelname == "WARNING" and "evict" in r.getMessage() for r in caplog.records)


def test_seen_survives_sanitize_and_load():
    dp.load({"device-aaaa": {"text": "Hi.", "seen": 123.0}}, "")
    assert dp.entry("device-aaaa")["seen"] == 123.0
