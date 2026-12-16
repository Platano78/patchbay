"""Where the speaking client is (home / on the go / unknown) steers "here" questions."""
from __future__ import annotations

import sys
import time

import pytest

from patches import client_hello, phone_context
from patches.test_client_hello import hello
from patches.test_places import _fixture_db
from patches.test_weather_forecast import _FC, _US, _forecast_params, _install, voice_tools

HOME = "40.7000,-73.9000"
PHONE = {"lat": 41.5, "lon": -72.5, "accuracy": 10}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for var in ("VOICE_DEFAULT_PLACE", "VOICE_WEATHER_UNITS", "VOICE_PHONE_CONTEXT"):
        monkeypatch.delenv(var, raising=False)
    phone_context._state = None
    phone_context._client_states.clear()
    phone_context._client_closed_at.clear()
    client_hello.reset_for_tests()
    yield
    phone_context._state = None
    phone_context._client_states.clear()
    client_hello.reset_for_tests()


def _speak(context, **fields):
    assert client_hello.update(7, hello(device_id="nook-007", name="Nook", context=context, **fields))
    client_hello.note_ptt(7, "down")
    return client_hello.origin_for_turn()


# ── the note ─────────────────────────────────────────────────────────

def test_note_home_says_home_wifi_and_here_means_home():
    note = client_hello.location_note(_speak("home"), True, True)
    assert "Nook is at home on the home Wi-Fi" in note
    assert "here means home" in note


def test_note_on_the_go_phone_shared_and_not_shared():
    origin = _speak("on_the_go")
    shared = client_hello.location_note(origin, True, True)
    assert "away from home" in shared and "phone's location, which is shared" in shared
    unshared = client_hello.location_note(origin, True, False)
    assert "not shared" in unshared and "do not assume home" in unshared and "ask for a place" in unshared


def test_note_names_the_phone_relay():
    origin = _speak("home", relay={"by": "phone", "camera": False, "context": "on_the_go"})
    note = client_hello.location_note(origin, True, True)
    assert "away from home, connected through the phone" in note


def test_note_unknown_none_and_cloud_are_empty():
    assert client_hello.location_note(_speak("unknown"), True, True) == ""
    assert client_hello.location_note(None, True, True) == ""
    assert client_hello.location_note(_speak("home"), False, True) == ""


def test_note_never_carries_coordinates():
    phone_context.update(PHONE, client_id=7)
    for context in ("home", "on_the_go"):
        note = client_hello.location_note(_speak(context), True, True)
        assert not any(ch.isdigit() for ch in note)


def test_note_reaches_the_model_request_for_local_brain_only(tmp_path):
    import patches.test_brain_control as bt
    _speak("home")
    local = bt._make_brain_control(tmp_path, brains={"desk": {"available": True, "local": True}})
    cloud = bt._make_brain_control(tmp_path, brains={"hosted": {"available": True, "local": False}})
    assert "at home on the home Wi-Fi" in local.llm_handler.location_note_provider()
    assert cloud.llm_handler.location_note_provider() == ""


def test_cloud_fallback_strips_the_note():
    import patches.test_stream_watchdog  # noqa: F401
    from patches.chat_completions_language_model import _fallback_memory_safe_input
    note = "Nook is at home on the home Wi-Fi."
    out, _ = _fallback_memory_safe_input(
        [{"role": "system", "content": note}, {"role": "user", "content": "Hi"}], {}, False, "", "", "", note)
    assert all(note not in str(m["content"]) for m in out)


# ── weather ──────────────────────────────────────────────────────────

def _weather(monkeypatch):
    calls = _install(monkeypatch, [_US])
    out = voice_tools._run_get_weather(None)
    return out, calls


def test_weather_home_uses_default_even_with_a_fresh_phone_fix(monkeypatch):
    monkeypatch.setenv("VOICE_DEFAULT_PLACE", "40.7,-74.3")
    phone_context.update(PHONE, client_id=7)
    _speak("home")
    out, calls = _weather(monkeypatch)
    p = _forecast_params(calls)
    assert (p["latitude"], p["longitude"]) == (40.7, -74.3)


def test_weather_on_the_go_uses_phone_fix_not_default(monkeypatch):
    monkeypatch.setenv("VOICE_DEFAULT_PLACE", "40.7,-74.3")
    phone_context.update(PHONE, client_id=7)
    _speak("on_the_go")
    out, calls = _weather(monkeypatch)
    p = _forecast_params(calls)
    assert (p["latitude"], p["longitude"]) == (41.5, -72.5)


def test_weather_on_the_go_without_fix_asks_and_never_uses_home(monkeypatch):
    monkeypatch.setenv("VOICE_DEFAULT_PLACE", "40.7,-74.3")
    _speak("on_the_go")
    out, calls = _weather(monkeypatch)
    assert "don't know where you are" in out
    assert not [c for c in calls if "forecast" in c[0]]


def test_weather_on_the_go_stale_fix_asks(monkeypatch):
    monkeypatch.setenv("VOICE_DEFAULT_PLACE", "40.7,-74.3")
    phone_context.update(PHONE, client_id=7)
    phone_context._state["ts"] = time.time() - 4000
    _speak("on_the_go")
    out, _ = _weather(monkeypatch)
    assert "don't know where you are" in out


def test_weather_unknown_keeps_phone_then_default(monkeypatch):
    monkeypatch.setenv("VOICE_DEFAULT_PLACE", "40.7,-74.3")
    _speak("unknown")
    p = _forecast_params(_weather(monkeypatch)[1])
    assert (p["latitude"], p["longitude"]) == (40.7, -74.3)
    phone_context.update(PHONE, client_id=7)
    p = _forecast_params(_weather(monkeypatch)[1])
    assert (p["latitude"], p["longitude"]) == (41.5, -72.5)


def test_weather_home_without_default_still_uses_phone_fix(monkeypatch):
    phone_context.update(PHONE, client_id=7)
    _speak("home")
    p = _forecast_params(_weather(monkeypatch)[1])
    assert (p["latitude"], p["longitude"]) == (41.5, -72.5)


def test_weather_explicit_place_wins_in_every_context(monkeypatch):
    for context in ("home", "on_the_go", "unknown"):
        _speak(context)
        calls = _install(monkeypatch, [_US])
        voice_tools._run_get_weather("Springfield")
        assert any("geocoding" in c[0] for c in calls)


# ── nearby ───────────────────────────────────────────────────────────

@pytest.fixture
def nearby(tmp_path, monkeypatch):
    from patches import places
    db = tmp_path / "places.sqlite"
    _fixture_db(db)
    monkeypatch.setenv("VOICE_PLACES_DB", str(db))
    monkeypatch.setenv("VOICE_DEFAULT_PLACE", HOME)
    monkeypatch.setattr(voice_tools, "phone_context", phone_context)
    monkeypatch.setattr(voice_tools, "_voice_controller",
                        type("L", (), {"_location_context_allowed": lambda self: True})())
    monkeypatch.setattr(voice_tools, "search_places_online", lambda *a, **k: "online")
    seen = []
    original = places.search

    def spy(anchor, *a, **k):
        seen.append((anchor, k.get("anchor_kind")))
        return original(anchor, *a, **k)
    monkeypatch.setattr(places, "search", spy)
    return seen


def test_nearby_home_uses_home_despite_phone_fix(nearby):
    phone_context.update(PHONE, client_id=7)
    _speak("home")
    voice_tools._run_nearby("coffee")
    assert nearby and nearby[0][1] == "home" and nearby[0][0] == (40.7, -73.9)


def test_nearby_on_the_go_uses_phone_fix(nearby):
    phone_context.update(PHONE, client_id=7)
    _speak("on_the_go")
    voice_tools._run_nearby("coffee")
    assert nearby[0][1] == "you" and nearby[0][0] == (41.5, -72.5)


def test_nearby_on_the_go_without_fresh_fix_asks_not_home(nearby):
    _speak("on_the_go")
    assert "don't know where you are" in voice_tools._run_nearby("coffee")
    phone_context.update(PHONE, client_id=7)
    phone_context._client_states[7]["ts"] = time.time() - 4000
    assert "don't know where you are" in voice_tools._run_nearby("coffee")
    assert nearby == []


def test_nearby_unknown_keeps_phone_then_home(nearby):
    _speak("unknown")
    voice_tools._run_nearby("coffee")
    assert nearby[-1][1] == "home"
    phone_context.update(PHONE, client_id=7)
    voice_tools._run_nearby("coffee")
    assert nearby[-1][1] == "you"


def test_server_nearby_turn_follows_context(tmp_path, nearby, monkeypatch):
    import patches.test_brain_control as bt
    from patches import brain_control
    monkeypatch.setattr(brain_control.voice_tools, "search_places_online", lambda *a, **k: "online", raising=False)
    bc = bt._make_brain_control(tmp_path, brains={"desk": {"available": True, "local": True}})
    phone_context.update(PHONE, client_id=7)
    _speak("home")
    bc._places_prompt("coffee near me", turn_key=1)
    assert nearby[-1][1] == "home"
    bc._finish_places_turn()
    _speak("on_the_go")
    bc._places_prompt("coffee near me", turn_key=2)
    assert nearby[-1][1] == "you"
    bc._finish_places_turn()
    phone_context._client_states.clear(); phone_context._state = None
    assert "don't know where you are" in bc._places_prompt("pizza near me", turn_key=3)
