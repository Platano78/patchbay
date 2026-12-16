"""The live "what you can say" list (docs/plans/capabilities-list_spec.md). (maintainer notes, not in the public export)

Gate 1 (the socket) lives in test_websocket_streamer.py, which owns the streamer stubs.
Gate 2: every tool is listed or hidden with a reason.
Gate 3: every say line of a server-parsed entry parses to that entry with the live parsers.
Gate 4: the JSON passes the phone app's parser rules (the client limits in docs/plans/capabilities-list_spec.md). (maintainer notes, not in the public export)"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from patches import capabilities, memory_store, turn_intents
from patches.agent_names import agent_name
from patches.test_weather_forecast import voice_tools  # imports voice_tools with the framework stubs it needs

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = Path(__file__).parent / "fixtures" / "skill_intents.json"


# ---- gate 4 (the phone app rules, replicated) -------------------------------------------------

def _client_parse(text):
    """CapabilitiesParser.kt: None for a bad message; entries failing entry() are dropped."""
    if len(text) > 16 * 1024:
        return None
    o = json.loads(text)
    if o.get("type") != "capabilities" or o.get("v") != 1 or not isinstance(o.get("entries"), list):
        return None
    out = []
    for e in o["entries"][:100]:
        if not isinstance(e, dict) or not isinstance(e.get("id"), str) or not isinstance(e.get("title"), str):
            continue
        if not e["id"] or not e["title"] or len(e["title"]) > 60 or e.get("kind") not in ("tool", "skill"):
            continue
        say = e.get("say")
        if say is not None:
            if not isinstance(say, list) or len(say) > 6 or any(not isinstance(t, str) or len(t) > 140 for t in say):
                continue
        note = e.get("note")
        if note is not None and (not isinstance(note, str) or len(note) > 200):
            continue
        out.append(e["id"])
    return out


def test_reply_passes_the_phone_app_rules_with_nothing_dropped():
    text = capabilities.reply_json()
    assert len(text.encode("utf-8")) < 16 * 1024
    kept = _client_parse(text)
    assert kept == [e["id"] for e in capabilities.ENTRIES]
    assert len(set(kept)) == len(kept) and len(kept) <= 100
    assert agent_name() == json.loads(text)["agent_name"]


def test_phone_replica_rejects_what_the_app_rejects():
    bad = json.loads(capabilities.reply_json())
    bad["entries"][0]["title"] = "x" * 61
    bad["entries"][1]["say"] = ["y"] * 7
    bad["entries"][2]["kind"] = "other"
    assert len(_client_parse(json.dumps(bad))) == len(bad["entries"]) - 3


# ---- gate 2 -------------------------------------------------------------------------------------

def _all_tool_names(monkeypatch, tmp_path):
    # make_picture, skill_mode and image_search only define themselves when configured.
    skills = tmp_path / "skills" / "sage"
    skills.mkdir(parents=True)
    (skills / "SKILL.md").write_text("---\nname: sage\ndescription: d\n---\nGuide.\n", encoding="utf-8")
    monkeypatch.setenv("IMAGE_SERVER_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "x")
    monkeypatch.setenv("VOICE_SKILLS_DIR", str(tmp_path / "skills"))
    monkeypatch.setenv("VOICE_SKILL_INTENTS", str(FIXTURE))
    monkeypatch.setattr(voice_tools, "_DISPATCH", dict(voice_tools._DISPATCH))
    monkeypatch.setattr(voice_tools, "_TOOLS_DIR", str(ROOT / "examples" / "tools"))
    loaded = {d["name"] for d in voice_tools._load_dropin_tools()}
    assert {"current_time", "home_assistant", "make_picture", "news_headlines", "skill_mode"} <= loaded
    return set(voice_tools._DISPATCH) | loaded


def test_every_tool_is_listed_or_hidden_with_a_reason(monkeypatch, tmp_path):
    listed = {t for e in capabilities.ENTRIES for t in e["tools"]}
    for name in sorted(_all_tool_names(monkeypatch, tmp_path)):
        assert name in listed or capabilities.HIDDEN.get(name), f"{name}: neither listed nor hidden with a reason"
    assert not listed & set(capabilities.HIDDEN)
    assert all(isinstance(r, str) and r for r in capabilities.HIDDEN.values())


def test_listed_tools_exist(monkeypatch, tmp_path):
    names = _all_tool_names(monkeypatch, tmp_path)
    for e in capabilities.ENTRIES:
        assert set(e["tools"]) <= names, e["id"]


# ---- gate 3 -------------------------------------------------------------------------------------

def _say(entry_id):
    return next(e for e in capabilities.ENTRIES if e["id"] == entry_id)["say"]


def _skills(tmp_path, monkeypatch):
    skills = tmp_path / "skills"
    for sid in ("sage", "roast", "fake-horoscope", "settle"):
        (skills / sid).mkdir(parents=True)
        (skills / sid / "SKILL.md").write_text(f"---\nname: {sid}\ndescription: d\n---\nGuide.\n", encoding="utf-8")
    shutil.copy(FIXTURE, tmp_path / "skill_intents.json")
    monkeypatch.setenv("VOICE_SKILLS_DIR", str(skills))
    monkeypatch.setenv("VOICE_SKILL_INTENTS", str(tmp_path / "skill_intents.json"))


@pytest.mark.parametrize("entry_id", ["roast", "sage", "fake-horoscope", "settle"])
def test_skill_say_lines_parse_to_their_skill(entry_id, tmp_path, monkeypatch):
    _skills(tmp_path, monkeypatch)
    for line in _say(entry_id):
        found = turn_intents.parse_skill_request(line)
        assert found and found[0] == entry_id, line


def test_server_parsed_say_lines_parse_to_their_entry():
    p = turn_intents
    for line in _say("time"):
        assert p.parse_time(line), line
    assert [p.parse_time(x).kind for x in _say("time")] == ["time", "date"]
    for line in _say("mood"):
        intent = p.parse_mood(line)
        assert intent and intent.known and intent.mood in p.MOODS, line
    assert [p.parse_mood(x).mood for x in _say("mood")] == ["happy", "serious", "neutral"]
    kinds = [p.parse_reminder(x, ["Atlas"]).kind for x in _say("reminders")]
    assert kinds == ["add", "add", "list", "cancel"]
    assert [p.parse_reminder(x, ["Atlas"]).kind for x in _say("list")] == ["task_add", "task_list", "task_done"]
    assert p.parse_weather("What's the weather?") and p.parse_weather(_say("weather")[0])
    for line in _say("nearby"):
        assert p.parse_nearby(line), line
    assert [p.parse_calendar(x).kind for x in _say("calendar")] == ["day", "next"]
    for line in _say("lights"):
        assert p.parse_home_query(line), line
    assert p.parse_picture(_say("make_picture")[0]) == "a corgi astronaut"
    assert [p.parse_media(x) for x in _say("make_song")] == [
        ("song", "a sleepy dragon"), ("song", "instrumental rain")]
    assert p.parse_media(_say("make_video")[0]) == ("video", "a fox running through snow")
    assert p.parse_media(_say("make_gif")[0]) == ("gif", "a corgi astronaut")
    for entry_id in ("make_song", "make_video", "make_gif"):
        assert all(p.parse_picture(x) is None for x in _say(entry_id)), entry_id
    mem = [memory_store.parse_memory_intent(x) for x in _say("memory")]
    assert [m[0] if m else None for m in mem] == ["remember", None, "forget", "undo"]  # recall is model-chosen


def test_model_chosen_entries_name_real_tools():
    by_id = {e["id"]: e["tools"] for e in capabilities.ENTRIES}
    assert by_id["search"] == ["web_search"] and by_id["scores"] == ["sports_scores"]
    assert by_id["news"] == ["news_headlines"] and by_id["battery"] == ["get_device_battery"]
    assert "recall" in by_id["memory"]
