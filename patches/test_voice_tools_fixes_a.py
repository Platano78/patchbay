"""Slice A of docs/plans/voice-tools-fixes-2026-12-13.md: the server says what really happened. (maintainer notes, not in the public export)

One group per audit item. Each spoken reply is the server's own result text, so the model cannot
claim a success that did not happen. No network, no model.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from patches import client_hello, client_status, memory_store, phone_context, reminders, turn_intents
from patches.test_brain_control import _intent_bc, _serialize_turn
from patches.test_reminder_turns import turn  # noqa: F401  (fixture)
from patches.test_weather_forecast import voice_tools

NY = ZoneInfo("America/New_York")


def _notes(messages) -> str:
    return " ".join(m["content"] for m in messages if m["role"] == "system")


# ── 1. time and date ──────────────────────────────────────────────────────────

def test_parse_time_and_date_questions():
    assert turn_intents.parse_time("What time is it?").kind == "time"
    assert turn_intents.parse_time("what's the time").kind == "time"
    assert turn_intents.parse_time("Hey, what's the date today?").kind == "date"
    assert turn_intents.parse_time("What day is it?").kind == "date"
    for other in ("what time does the store close", "what time is my next meeting", "set the time", "time to go"):
        assert turn_intents.parse_time(other) is None


def test_what_time_is_it_says_the_tool_result_verbatim(turn, monkeypatch):
    bc, serialize, _cards = turn
    calls = []
    bc.tools_armed_names = [*bc.tools_armed_names, "current_time"]  # the drop-in is armed live
    monkeypatch.setattr(voice_tools, "execute",
                        lambda name, kwargs: calls.append(name) or "It's Sunday, December 13, 2026, 01:18 AM.")
    notes = serialize("What time is it?")
    assert calls == ["current_time"]
    assert "«It's Sunday, December 13, 2026, 01:18 AM.»" in notes
    assert "do not call current_time" in notes
    # a tool round re-serializes the turn: the clock is read once
    serialize("What time is it?")
    assert calls == ["current_time"]


def test_time_questions_fall_through_when_the_tool_is_not_armed(turn, monkeypatch):
    bc, serialize, _cards = turn
    bc.tools_armed_names = [n for n in bc.tools_armed_names if n != "current_time"] or ["get_weather"]
    monkeypatch.setattr(voice_tools, "execute", lambda name, kwargs: pytest.fail("must not run"))
    assert "The server already read the clock" not in serialize("What time is it?")


# ── 2. mood ───────────────────────────────────────────────────────────────────

def test_parse_mood_phrases():
    for text, mood in (("Look happy.", "happy"), ("please look serious", "serious"),
                       ("Set your mood to playful", "playful"), ("change your mood to excited", "excited"),
                       ("be concerned", "concerned"), ("Please look neutral.", "neutral")):
        got = turn_intents.parse_mood(text)
        assert (got.mood, got.known) == (mood, True), text
    unknown = turn_intents.parse_mood("set your mood to grumpy")
    assert (unknown.mood, unknown.known) == ("grumpy", False)
    for other in ("look at this", "look it up", "be quiet", "look grumpy", "be careful", "what's your mood"):
        assert turn_intents.parse_mood(other) is None, other


class _Streamer:
    def __init__(self):
        self.frames = []

    def broadcast_json(self, payload):
        self.frames.append(payload)


def test_look_happy_runs_set_mood_and_the_client_gets_the_tool_frame(turn, monkeypatch):
    bc, serialize, _cards = turn
    bc.streamer = _Streamer()
    calls = []

    def fake(name, kwargs):
        calls.append((name, dict(kwargs)))
        return voice_tools._run_set_mood(kwargs["mood"])

    monkeypatch.setattr(voice_tools, "execute", fake)
    notes = serialize("Look happy.")
    assert calls == [("set_mood", {"mood": "happy"})]
    assert "«Okay, I'm looking happy.»" in notes
    [frame] = bc.streamer.frames
    assert frame["type"] == "assistant_text" and frame["text"] == ""
    assert frame["tools"][0]["name"] == "set_mood"
    assert json.loads(frame["tools"][0]["arguments"]) == {"mood": "happy"}


def test_unknown_mood_names_the_moods_that_exist(turn, monkeypatch):
    bc, serialize, _cards = turn
    bc.streamer = _Streamer()
    calls = []
    monkeypatch.setattr(voice_tools, "execute", lambda name, kwargs: calls.append(name) or "x")
    notes = serialize("Set your mood to grumpy.")
    assert calls == [] and bc.streamer.frames == []
    assert "neutral, happy, excited, thinking, concerned, playful and serious" in notes
    assert "grumpy" in notes


# ── 3. undo ───────────────────────────────────────────────────────────────────

def test_undo_that_undoes_the_last_memory_and_says_what(tmp_path, monkeypatch):
    bc = _intent_bc(tmp_path, monkeypatch)
    bc.memory_store.add("The owner's audit favorite color is teal", "fact", "said")
    notes = _notes(_serialize_turn(bc, "Undo that."))
    assert bc.memory_store.list()["active"] == []
    assert "I took back: The owner's audit favorite color is teal" in notes


def test_undo_with_nothing_to_undo_says_so(tmp_path, monkeypatch):
    bc = _intent_bc(tmp_path, monkeypatch)
    notes = _notes(_serialize_turn(bc, "Undo the last memory."))
    assert "«There is nothing to undo.»" in notes
    assert "Do not say" in notes


def test_model_undo_after_the_server_undid_it_is_a_noop(tmp_path, monkeypatch):
    bc = _intent_bc(tmp_path, monkeypatch)
    monkeypatch.setattr(voice_tools, "set_memory_turn_handled", voice_tools.set_memory_turn_handled, raising=False)
    from patches import brain_control
    monkeypatch.setattr(brain_control, "voice_tools", voice_tools)
    voice_tools.configure_memory(bc.memory_store)
    try:
        bc.memory_store.add("The owner likes jazz", "fact", "said")
        bc.memory_store.add("The owner likes rock", "fact", "said")
        _serialize_turn(bc, "Undo that")
        assert voice_tools._memory_undo() == "Already handled this turn."
        assert [m["text"] for m in bc.memory_store.list()["active"]] == ["The owner likes jazz"]
    finally:
        voice_tools.configure_memory(None)
        voice_tools.set_memory_turn_handled(False)


# ── 4. forget ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("stored", ["The owner parked on level three", "The owner parkeds on level three"])
def test_forget_matches_by_stem(tmp_path, monkeypatch, stored):
    bc = _intent_bc(tmp_path, monkeypatch)
    bc.memory_store.add(stored, "fact", "said")
    bc.memory_store.add("The owner lives in Queens", "fact", "said")
    notes = _notes(_serialize_turn(bc, "Forget the parking thing."))
    assert [m["text"] for m in bc.memory_store.list()["active"]] == ["The owner lives in Queens"]
    assert "forgot" in notes


def test_forget_with_no_match_says_it_found_nothing(tmp_path, monkeypatch):
    bc = _intent_bc(tmp_path, monkeypatch)
    bc.memory_store.add("The owner lives in Queens", "fact", "said")
    notes = _notes(_serialize_turn(bc, "Forget the pineapple thing."))
    assert [m["text"] for m in bc.memory_store.list()["active"]] == ["The owner lives in Queens"]
    assert "«I didn't find a memory about the pineapple thing.»" in notes
    assert "Do not say" in notes


# ── 5. remember ───────────────────────────────────────────────────────────────

def test_third_person_keeps_past_tense_verbs():
    assert memory_store.third_person_facts("I parked on level 3") == ["The owner parked on level 3"]
    assert memory_store.third_person_facts("I went to Boston and I like jazz")[0].startswith("The owner went to Boston")
    assert memory_store.third_person_facts("I like jazz") == ["The owner likes jazz"]
    assert memory_store.third_person_facts("I need a new phone") == ["The owner needs a new phone"]
    assert memory_store.third_person_facts("I can swim") == ["The owner can swim"]


def test_remember_i_parked_is_stored_in_good_grammar(tmp_path, monkeypatch):
    bc = _intent_bc(tmp_path, monkeypatch)
    _serialize_turn(bc, "Remember I parked on level 3.")
    assert [m["text"] for m in bc.memory_store.list()["active"]] == ["The owner parked on level 3"]


def test_remember_that_needs_a_rephrase_must_not_be_reported_as_saved(tmp_path, monkeypatch):
    bc = _intent_bc(tmp_path, monkeypatch)
    bc._memory_normalizer = lambda _body: ""
    notes = _notes(_serialize_turn(bc, "Remember the audit probe word is pineapple."))
    assert bc.memory_store.list()["active"] == []
    assert "«I didn't save that. Say it again starting with 'I' or 'my'.»" in notes
    assert "Do not say" in notes


# ── 6. reminders: in N days ───────────────────────────────────────────────────

def test_resolve_when_in_n_days():
    now = datetime(2026, 12, 13, 1, 18, tzinfo=NY)
    assert reminders.resolve_when("in 3 days at 4 pm", now) == datetime(2026, 12, 16, 16, 0, tzinfo=NY)
    assert reminders.resolve_when("in three days", now) == datetime(2026, 12, 16, 1, 18, tzinfo=NY)
    assert reminders.resolve_when("in 2 weeks", now) == datetime(2026, 12, 27, 1, 18, tzinfo=NY)
    assert reminders.resolve_when("in a day at noon", now) == datetime(2026, 12, 14, 12, 0, tzinfo=NY)
    assert reminders.resolve_when("in 20 minutes", now) == datetime(2026, 12, 13, 1, 38, tzinfo=NY)


def test_remind_in_three_days_at_4_pm_is_stored_for_that_day_and_said(turn):
    bc, serialize, _cards = turn
    notes = serialize("Remind me to do the audit probe in 3 days at 4 pm.")
    [item] = reminders.service().store.pending({"nook-007", "shared"})
    due = datetime.fromtimestamp(item["due"], reminders.zone())
    assert item["text"] == "do the audit probe"
    assert (due.hour, due.minute) == (16, 0)
    assert due.date() in {(datetime.now(reminders.zone()) + timedelta(days=3)).date(),
                          (datetime.now(reminders.zone()) + timedelta(days=3, minutes=-1)).date()}
    assert f"on {due.strftime('%A')} at 4 PM to do the audit probe" in notes


def test_remind_in_three_days_without_a_clock_keeps_the_clock_time(turn):
    bc, serialize, _cards = turn
    before = datetime.now(reminders.zone())
    notes = serialize("Remind me to do the audit probe in three days.")
    [item] = reminders.service().store.pending({"nook-007", "shared"})
    due = datetime.fromtimestamp(item["due"], reminders.zone())
    assert item["text"] == "do the audit probe"
    assert due.date() == (before + timedelta(days=3)).date()
    assert abs((due - (before + timedelta(days=3))).total_seconds()) < 120
    assert "Okay, I'll remind you on" in notes


def test_a_reminder_that_was_not_set_says_nothing_was_set(turn):
    bc, serialize, _cards = turn
    notes = serialize("Remind me to call Dana")
    assert reminders.service().store.pending({"nook-007", "shared"}) == []
    assert "Nothing was set" in notes and "do not say a reminder is set" in notes


# ── 7. battery ────────────────────────────────────────────────────────────────

@pytest.fixture
def clean_status(monkeypatch):
    monkeypatch.delenv("VOICE_CLIENT_STATUS", raising=False)
    client_status._state.clear()
    client_status._last_input = None
    client_hello.reset_for_tests()
    phone_context._state = None
    yield
    client_status._state.clear()
    client_hello.reset_for_tests()
    phone_context._state = None


def test_battery_says_no_phone_is_connected_before_the_phone(clean_status):
    client_status.update(1, {"type": "client_status", "device": "Pendant", "battery_pct": 94, "charging": True})
    text = client_status.describe()
    assert text.startswith("No phone is connected. Pendant: 94 percent, charging")


def test_battery_with_a_connected_phone_client_has_no_such_prefix(clean_status):
    from patches.test_client_hello import hello
    client_hello.update(2, hello("phone-1", "Fold", kind="phone"))
    client_status.update(1, {"type": "client_status", "device": "Pendant", "battery_pct": 94, "charging": True})
    assert not client_status.describe().startswith("No phone")


# ── 8. system_status probes the URL the tools use ─────────────────────────────

def test_system_status_dropin_probes_the_configured_agent_url(tmp_path, monkeypatch):
    (tmp_path / "system_status.py").write_text(
        'TOOL_DEF = {"type": "function", "name": "system_status", "parameters": {"type": "object", "properties": {}}}\n'
        '_HERMES_MCP = "http://10.0.0.95:8088/mcp"\n'
        'def run(_arg=None):\n    return _HERMES_MCP\n')
    monkeypatch.setattr(voice_tools, "_TOOLS_DIR", str(tmp_path))
    monkeypatch.setattr(voice_tools, "_HERMES_MCP_URL", "http://127.0.0.1:9/mcp")
    monkeypatch.setitem(voice_tools._DISPATCH, "system_status", None)
    voice_tools._load_dropin_tools()
    run = voice_tools._DISPATCH["system_status"][0]
    assert run() == "http://127.0.0.1:9/mcp"


# ── 9. calendar: log the fetch, retry a failed or empty first fetch once ──────

_GOOD_ICS = "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nEND:VCALENDAR\r\n"
_CAL_URL = "https://cal.example.invalid/ical/RETRYTOKEN0123/basic.ics"


def _scripted_calendar(monkeypatch, answers):
    pytest.importorskip("icalendar")
    from patches import calendar_ics
    calendar_ics._reset_for_tests()
    monkeypatch.setattr(calendar_ics, "_load_disk", lambda _url: None)
    monkeypatch.setattr(calendar_ics, "_save_disk", lambda _url, _entry: None)
    calls = []

    def fake_download(_url, _cached):
        calls.append(1)
        item = answers.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(calendar_ics, "_download", fake_download)
    return calendar_ics, calls


@pytest.mark.parametrize("first", [(200, "", {}), "error"])
def test_calendar_empty_or_failed_first_fetch_is_retried_once(monkeypatch, caplog, first):
    pytest.importorskip("icalendar")
    from patches import calendar_ics as ics
    if first == "error":
        first = ics.CalendarError("calendar fetch failed (ReadTimeout)")
    cal, calls = _scripted_calendar(monkeypatch, [first, (200, _GOOD_ICS, {})])
    with caplog.at_level("INFO", logger=cal.logger.name):
        body, _age = cal.fetch_calendar(_CAL_URL)
    assert body == _GOOD_ICS and len(calls) == 2
    assert any("calendar: fetch" in r.getMessage() for r in caplog.records)
    assert "RETRYTOKEN" not in caplog.text


def test_calendar_still_empty_after_the_retry_is_an_error_not_nothing(monkeypatch):
    pytest.importorskip("icalendar")
    cal, calls = _scripted_calendar(monkeypatch, [(200, "", {}), (200, "", {})])
    with pytest.raises(cal.CalendarError):
        cal.fetch_calendar(_CAL_URL)
    assert len(calls) == 2


# ── round 2, item 1: a mode phrase with a pause keeps its question ───────────

@pytest.fixture
def modes(turn, tmp_path, monkeypatch):
    bc, serialize, _cards = turn
    skills = tmp_path / "skills"
    for sid in ("settle", "roast"):
        (skills / sid).mkdir(parents=True)
        (skills / sid / "SKILL.md").write_text(f"---\nname: {sid}\n---\nGuide.\n", encoding="utf-8")
    intents = tmp_path / "skill_intents.json"
    intents.write_text(json.dumps({"skills": [
        {"id": "settle", "names": ["settle"], "patterns": ["settle this {rest}"]},
        {"id": "roast", "names": ["roast"], "patterns": ["roast {rest}"]}]}), encoding="utf-8")
    monkeypatch.setenv("VOICE_SKILLS_DIR", str(skills))
    monkeypatch.setenv("VOICE_SKILL_INTENTS", str(intents))
    bc.tools_armed_names = [*bc.tools_armed_names, "skill_mode"]
    calls = []
    monkeypatch.setattr(voice_tools, "execute_server_skill_intent",
                        lambda kwargs, turn_key, rev: calls.append(kwargs["request"]) or "VOICE MODE result",
                        raising=False)
    monkeypatch.setattr(voice_tools, "mark_server_skill_intent", lambda *a, **k: None, raising=False)
    from patches import brain_control
    clock = [1000.0]
    monkeypatch.setattr(brain_control.time, "monotonic", lambda: clock[0])
    return bc, serialize, calls, clock


def test_skill_request_detail_marks_a_bare_phrase(modes):
    assert turn_intents.parse_skill_request_detail("Settle this:")[2] is True
    assert turn_intents.parse_skill_request_detail("Settle this argument")[2] is False
    assert turn_intents.parse_skill_request_detail("Settle this: how tall is Everest?")[2] is False
    assert turn_intents.parse_skill_request_detail("what time is it") is None


def test_bare_mode_phrase_holds_the_mode_for_the_next_turn(modes):
    bc, serialize, calls, _clock = modes
    notes = serialize("Settle this")
    assert calls == []
    assert "«Go ahead, what's the argument?»" in notes and "do not call skill_mode" in notes
    notes = serialize("how tall is Mount Everest?")
    assert calls == ["settle: how tall is Mount Everest?"]
    assert "VOICE MODE result" in notes
    # the hold is spent: the turn after that is ordinary
    assert "VOICE MODE" not in serialize("tell me a joke")


def test_held_mode_times_out(modes):
    bc, serialize, calls, clock = modes
    serialize("Settle this")
    clock[0] += 31
    serialize("how tall is Mount Everest?")
    assert calls == []


def test_another_mode_phrase_clears_the_hold(modes):
    bc, serialize, calls, _clock = modes
    serialize("Settle this")
    serialize("Roast my brother")
    assert calls == ["roast: Roast my brother"]
    serialize("how tall is Mount Everest?")
    assert calls == ["roast: Roast my brother"]


def test_the_hold_belongs_to_one_client(modes):
    bc, serialize, calls, _clock = modes
    serialize("Settle this")
    client_hello.update(8, __import__("patches.test_client_hello", fromlist=["hello"]).hello(device_id="other", name="Other"))
    client_hello.note_ptt(8, "down")
    serialize("how tall is Mount Everest?")
    assert calls == []


# ── round 2, item 2: Home Assistant state questions run on the server ────────

def test_parse_home_query():
    for text, entity in (("Is the living room light on?", "living room light"),
                         ("is the kitchen lamp off", "kitchen lamp"),
                         ("Check if the porch light is on", "porch light"),
                         ("check whether the fan is off?", "fan"),
                         ("What's the state of the office lamp?", "office lamp"),
                         ("what is the status of the hall light", "hall light"),
                         ("what state is the hall light in", "hall light")):
        assert turn_intents.parse_home_query(text) == entity, text
    for other in ("turn on the kitchen light", "is it on", "is that on", "is the store open", "what's the weather",
                  "check if everything is on"):
        assert turn_intents.parse_home_query(other) is None, other


def test_home_state_question_runs_the_tool_and_says_its_result(turn, monkeypatch):
    bc, serialize, _cards = turn
    bc.tools_armed_names = [*bc.tools_armed_names, "home_assistant"]
    calls = []
    monkeypatch.setattr(voice_tools, "execute",
                        lambda name, kwargs: calls.append((name, dict(kwargs))) or "No, living room is off.")
    notes = serialize("Is the living room light on?")
    assert calls == [("home_assistant", {"command": "is the living room light on"})]
    assert "«No, living room is off.»" in notes and "do not call home_assistant" in notes
    serialize("Is the living room light on?")  # a tool round re-serializes the turn
    assert len(calls) == 1


def test_home_question_is_left_alone_when_the_tool_is_not_armed_or_it_is_a_command(turn, monkeypatch):
    bc, serialize, _cards = turn
    monkeypatch.setattr(voice_tools, "execute", lambda name, kwargs: pytest.fail("must not run"))
    bc.tools_armed_names = [n for n in bc.tools_armed_names if n != "home_assistant"]
    assert "Home Assistant" not in serialize("Is the living room light on?")
    bc.tools_armed_names = [*bc.tools_armed_names, "home_assistant"]
    assert "Home Assistant" not in serialize("Turn on the living room light")


# ── trivia redirect ───────────────────────────────────────────────────────────

def test_parse_trivia_requests_and_passing_mentions():
    for text in ("let's play trivia", "Play trivia", "trivia time", "Quiz me", "give me a trivia question",
                 "start a quiz", "ask me a trivia question", "Hey, let's play trivia!", "hey buddy play a quiz",
                 "can we play a game of trivia", "okay quiz me please"):
        assert turn_intents.parse_trivia(text) is not None, text
    for text in ("I went to trivia night yesterday", "what's the trivia about Everest", "trivia is fun",
                 "I like a quiz show", "we should quiz him on his homework", "what time is it", "play some music"):
        assert turn_intents.parse_trivia(text) is None, text


def test_trivia_request_gets_the_fixed_redirect_verbatim(turn, monkeypatch):
    bc, serialize, _cards = turn
    monkeypatch.setattr(voice_tools, "execute", lambda name, kwargs: pytest.fail("no tool runs"))
    notes = serialize("Let's play trivia")
    assert ("«Trivia isn't available in this installation. On here I can roast, settle an argument, do a fake horoscope "
            "or Sage.»") in notes
    assert "do not start a quiz" in notes
    assert "Trivia isn't available" not in serialize("I went to trivia night yesterday")
