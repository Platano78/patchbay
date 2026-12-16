"""The live "what you can say" list (docs/plans/capabilities-list_spec.md). (maintainer notes, not in the public export)

A fixed, curated set: owner rule 2026-12-13, nothing is listed unless a live run showed it works.
A new tool or skill is therefore not listed until someone adds it here, and test_capabilities.py fails
until it is either listed or named in HIDDEN with a reason."""
from __future__ import annotations

import json

from .agent_names import agent_name
from .turn_intents import MOODS

MAX_BYTES = 16 * 1024


def _e(id, title, say, note=None, tools=(), kind="tool"):
    entry = {"id": id, "kind": kind, "title": title, "say": list(say)}
    if note:
        entry["note"] = note
    entry["tools"] = list(tools)
    return entry


ENTRIES = [
    _e("weather", "Weather", ["What's the weather?", "Will it rain tomorrow in Austin?"],
       "now, later today, tonight or tomorrow; leave the place out to use where the phone says you are", ["get_weather"]),
    _e("nearby", "Places near you", ["Where's the closest coffee?", "Is there a pharmacy nearby?"],
       "uses this phone's location when you share it, else home", ["nearby"]),
    _e("calendar", "Your calendar", ["What's on my calendar tomorrow?", "What's my next event?"], "read only", ["calendar_agenda"]),
    _e("reminders", "Reminders",
       ["Remind me to call Sam in 20 minutes.", "Remind me to pay rent in 3 days at 9 am.", "What reminders do I have?", "Cancel the Sam reminder."],
       "your device alerts you when one is due", ["reminder"]),
    _e("list", "Your list", ["Add milk to my list.", "Read my list.", "Check off milk."],
       "one simple list for shopping or to-dos", ["todo_list"]),
    _e("search", "Look something up", ["What's the latest Android version?", "Search for pizza ovens."],
       "for things that change: news, prices, versions", ["web_search"]),
    _e("scores", "Sports scores", ["When do the Lakers play?", "Did the Knicks win yesterday?"],
       "one league at a time; you can name a team and a day", ["sports_scores"]),
    _e("time", "Time and date", ["What time is it?", "What's the date today?"], None, ["current_time"]),
    _e("mood", "Change its look", ["Look happy.", "Look serious.", "Set your mood to neutral."],
       "moods: " + ", ".join(MOODS) + "; the character keeps it until you change it", ["set_mood"]),
    _e("battery", "Battery", ["How's my phone's battery?"], "your own connected devices, not the home servers", ["get_device_battery"]),
    _e("memory", "Remember things",
       ["Remember I parked on level 3.", "Where did I park?", "Forget the parking thing.", "Undo that."],
       None, ["remember", "recall", "forget", "undo_memory"]),
    _e("lights", "Lights", ["Is the living room light on?", "Check if the porch light is on."],
       "asks Home Assistant; it can tell you their state and, where configured, switch them, dim them or run scenes", ["home_assistant"]),
    _e("make_picture", "Make a picture", ["Make me a picture of a corgi astronaut."],
       "shows up on your screen in about a minute; the phone app keeps a copy", ["make_picture"]),
    _e("make_song", "Make a song", ["Make me a song about a sleepy dragon.", "Make me an instrumental song about rain."],
       "about a minute of music, lands on your phone in Pictures with a 'ready' alert; say 'instrumental' for no words",
       ["make_picture"]),
    _e("make_video", "Make a short video", ["Make me a short video of a fox running through snow."],
       "a few seconds with sound, on your phone in a few minutes", ["make_picture"]),
    _e("make_gif", "Make a GIF", ["Make me a gif of a corgi astronaut."],
       "on your phone in about a minute; tap 'Show on the phone' to show it there", ["make_picture"]),
    _e("news", "News", ["What's in the news about Nvidia?"], None, ["news_headlines"]),
    _e("roast", "Roast", ["Roast my car.", "Roast me.", "Roast my brother Dave."],
       "no holding back; say 'roast' and who or what", ["skill_mode"], "skill"),
    _e("sage", "Sage",
       ["What would Sage do about my traffic?", "Ask Sage about my inbox.", "Sage, my boss yelled at me."],
       "your character answers as Sage, in its own voice", ["skill_mode"], "skill"),
    _e("fake-horoscope", "Fake horoscope", ["Give me a fake horoscope for Leo."], None, ["skill_mode"], "skill"),
    _e("settle", "Settle it",
       ["Settle this argument: how tall is Mount Everest?", "Settle this argument: is a hot dog a sandwich?"],
       "checks the web first; you can say 'settle this', pause, then the question", ["skill_mode", "web_search"], "skill"),
]

# Tools deliberately not listed, each with the reason. The gate test fails on any tool in neither place.
HIDDEN = {
    "delegate_to_hermes": "agent hand-off: not listed in this release",
    "hermes_status": "agent hand-off: not listed in this release",
    "send_to_hermes": "agent hand-off: not listed in this release",
    "look": "camera: goes with the viewfinder",
    "design_voice": "voice design: not shown in the app list",
    "save_voice": "voice design: not shown in the app list",
    "restore_voice": "voice design: not shown in the app list",
    "confirm_action": "internal confirmation step, not a thing to ask for",
    "knowledge_lookup": "owner-only lookup, no live run listing it",
    "conversation_lookup": "owner-only lookup, no live run listing it",
    "decision_lookup": "owner-only lookup, no live run listing it",
    "system_status": "operator diagnostic, not for the app list",
    "read_webpage": "no live run showing it works for a spoken request",
    "gpu_status": "operator diagnostic, not for the app list",
    "model_server_status": "operator diagnostic, not for the app list",
    "service_health": "operator diagnostic, not for the app list",
    "image_search": "no live run showing it works",
    "trivia": "not available in this installation",
    "meme": "skill not loaded in voice (needs gif_search)",
    "inside-joke": "group-chat skill, meaningless in voice",
    "clap-back": "group-chat skill, meaningless in voice",
    "summary": "group-chat skill, no live run",
    "research": "skill not loaded in voice (requires tools)",
}


def reply() -> dict:
    return {"type": "capabilities", "v": 1, "agent_name": agent_name(), "entries": ENTRIES}


def reply_json() -> str:
    text = json.dumps(reply(), ensure_ascii=False, separators=(",", ":"))
    # Static data, pinned by test; a runtime guard keeps a future edit from sending what the app drops.
    if len(text.encode("utf-8")) >= MAX_BYTES:
        raise ValueError("capabilities reply over 16 KB")
    return text
