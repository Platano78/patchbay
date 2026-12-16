"""Server-side weather intent: parse_weather, and the note a device-tier turn carries.

A small model skipped get_weather for "what's the weather right now?" and asked for a city
(a device client, 2026-12-05). The server now runs the lookup itself, with the client's context-correct
location, and hands the model the result, the same way the calendar intent does.
"""
from __future__ import annotations

import pytest

from patches import client_hello, device_persona, phone_context, turn_intents
from patches.test_client_hello import hello
from patches.test_weather_forecast import _US, _forecast_params, _install, voice_tools
from patches.turn_intents import WeatherIntent


@pytest.mark.parametrize("text,when", [
    ("what's the weather right now", "now"),
    ("Hey, what's the weather right now?", "now"),
    ("what is the weather", "now"),
    ("what's the weather like outside", "now"),
    ("how's the weather", "now"),
    ("what's the weather today", "today"),
    ("what's the weather tonight", "tonight"),
    ("what's the weather tomorrow", "tomorrow"),
    ("what's the weather like tomorrow morning", "tomorrow"),
    ("tell me the weather", "now"),
    ("can you tell me what the weather is", "now"),
    ("what's it like outside", "now"),
    ("what's the temperature outside", "now"),
    ("what's the forecast for tomorrow", "tomorrow"),
    ("is it going to rain", "today"),
    ("is it going to rain tonight", "tonight"),
    ("will it rain tomorrow", "tomorrow"),
    ("is it raining", "now"),
    ("is it snowing outside", "now"),
    ("how cold is it", "now"),
    ("how hot is it outside right now", "now"),
    ("how cold is it going to be tomorrow", "tomorrow"),
    ("do I need an umbrella", "today"),
    ("do I need a jacket today", "today"),
    ("should I bring an umbrella tomorrow", "tomorrow"),
    ("weather", "now"),
])
def test_positives(text, when):
    assert turn_intents.parse_weather(text) == WeatherIntent(when)


@pytest.mark.parametrize("text", [
    "what's the weather in Tokyo",
    "what's the weather like in Paris tomorrow",
    "how hot is it in Phoenix",
    "will it rain in Seattle tonight",
    "what's the weather like on Mars",
    "do I need an umbrella for my trip to Paris",
    "what's the weather this weekend",
    "what's the weather going to be like next week",
    "what was the weather yesterday",
    "the weather was nice",
    "it's cold",
    "how cold is it in here",
    "how hot is the sun",
    "how hot is it in the oven",
    "write a poem about the weather",
    "ask Hermes to check the weather",
    "remind me to bring an umbrella",
    "what's the weather app",
    "is it going to be a good movie",
    "what's the weather in my phone",
    "what's on my calendar today",
    "what time is it",
    "",
])
def test_negatives(text):
    assert turn_intents.parse_weather(text) is None


# ── a device-tier turn, end to end at the BrainControl / _places_prompt level ──────────────

@pytest.fixture
def device_turn(tmp_path, monkeypatch):
    """A local brain, a device client that said hello (home Wi-Fi), a device persona entry for it and a
    phone fix elsewhere. Yields (bc, calls, serialize) where serialize(utterance) runs the real
    handler's _serialize on the device's own thread, as the notifier does for a device turn."""
    import patches.test_stream_watchdog  # noqa: F401  (installs the upstream stubs)
    from patches.chat_completions_language_model import ChatCompletionsApiModelHandler
    from patches.test_brain_control import _make_brain_control

    for var in ("VOICE_WEATHER_UNITS", "VOICE_CALENDAR_CLOUD"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("VOICE_DEFAULT_PLACE", "40.7,-74.3")
    monkeypatch.setenv("VOICE_MEMORY_DB", str(tmp_path / "memory.sqlite"))
    monkeypatch.setenv("VOICE_MEMORY_EXTRACT", "off")
    monkeypatch.setenv("VOICE_PERSONA_FILE", str(tmp_path / "persona.json"))
    phone_context._state = None
    phone_context._client_states.clear()
    client_hello.reset_for_tests()
    device_persona.reset_for_tests()
    calls = _install(monkeypatch, [_US])
    from patches import brain_control
    monkeypatch.setattr(brain_control, "voice_tools", voice_tools)  # the real tool layer, not the suite's stub
    bc = _make_brain_control(tmp_path, brains={"desk": {"available": True, "local": True}})
    entry = device_persona.sanitize_entry({"text": "You are Rivet.", "voice": "rivet", "verbosity": "middle"})
    assert device_persona.set_entry("nook-007", entry) is not None or device_persona.entry("nook-007")

    def speak(context):
        assert client_hello.update(7, hello(device_id="nook-007", name="Nook", context=context))
        client_hello.note_ptt(7, "down")

    class _Chat:
        def __init__(self, utterance):
            self.utterance = utterance

        def to_transformers_chat(self):
            return [{"role": "system", "content": "You are Rivet."},
                    {"role": "user", "content": self.utterance}]

    def serialize(utterance):
        handler = object.__new__(ChatCompletionsApiModelHandler)
        for name in ("memory_prompt_provider", "memory_turn_observer", "location_context_allowed",
                     "turn_intent_provider", "device_line_provider", "location_note_provider"):
            setattr(handler, name, getattr(bc.llm_handler, name, None))
        return handler._serialize(_Chat(utterance))

    yield bc, calls, serialize, speak
    client_hello.reset_for_tests()
    device_persona.reset_for_tests()
    phone_context._state = None
    phone_context._client_states.clear()


def _notes(messages):
    return " ".join(m["content"] for m in messages if m["role"] == "system")


def test_device_turn_home_gets_the_server_weather_note_for_the_default_place(device_turn):
    bc, calls, serialize, speak = device_turn
    phone_context.update({"lat": 41.5, "lon": -72.5, "accuracy": 10}, client_id=7)
    speak("home")
    assert device_persona.verbosity_in_force(client_hello.origin_for_turn())  # really the device tier
    messages = serialize("Hey, what's the weather right now?")
    notes = _notes(messages)
    assert "The server already looked this up" in notes
    assert "do not call get_weather again" in notes
    assert "It's currently" in notes and "in the default location" in notes, notes
    params = _forecast_params(calls)
    assert (params["latitude"], params["longitude"]) == (40.7, -74.3)  # home beats the phone fix
    assert "at home on the home Wi-Fi" in notes  # the location note still rides the device turn


def test_device_turn_on_the_go_uses_the_fresh_phone_fix(device_turn):
    bc, calls, serialize, speak = device_turn
    phone_context.update({"lat": 41.5, "lon": -72.5, "accuracy": 10}, client_id=7)
    speak("on_the_go")
    notes = _notes(serialize("what's the weather tonight"))
    assert "The server already looked this up" in notes and "Tonight" in notes
    params = _forecast_params(calls)
    assert (params["latitude"], params["longitude"]) == (41.5, -72.5)


def test_device_turn_on_the_go_without_a_fix_asks_and_never_uses_home(device_turn):
    bc, calls, serialize, speak = device_turn
    speak("on_the_go")
    notes = _notes(serialize("is it going to rain"))
    assert "The server already looked this up" in notes
    assert "don't know where you are" in notes
    assert not [c for c in calls if "forecast" in c[0]]


def test_the_lookup_runs_once_per_turn_across_tool_rounds(device_turn):
    bc, calls, serialize, speak = device_turn
    speak("home")
    first = _notes(serialize("what's the weather right now"))
    again = _notes(serialize("what's the weather right now"))
    assert "The server already looked this up" in first and "The server already looked this up" in again
    assert len([c for c in calls if "forecast" in c[0]]) == 1


def test_a_repeat_question_later_looks_again(device_turn, monkeypatch):
    bc, calls, serialize, speak = device_turn
    speak("home")
    serialize("what's the weather right now")
    stamp = bc._weather_intent
    bc._weather_intent = (stamp[0], stamp[1], stamp[2], stamp[3] - 600)
    serialize("what's the weather right now")
    assert len([c for c in calls if "forecast" in c[0]]) == 2


def test_other_questions_and_named_places_stay_with_the_model(device_turn):
    bc, calls, serialize, speak = device_turn
    speak("home")
    for text in ("what's the weather in Tokyo", "tell me a joke", "how hot is it in here"):
        assert "The server already looked this up" not in _notes(serialize(text))
    assert not [c for c in calls if "forecast" in c[0]]


def test_unarmed_weather_tool_means_no_server_lookup(device_turn):
    bc, calls, serialize, speak = device_turn
    bc.tools_armed_names = ["web_search"]
    speak("home")
    assert "The server already looked this up" not in _notes(serialize("what's the weather right now"))
    assert not [c for c in calls if "open-meteo" in c[0]]
