"""reminders: time words, the durable store, scope, firing, missed delivery and acknowledgements.

Spec: docs/plans/reminders-and-glance-cards_spec.md (maintainer notes, not in the public export).
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from patches import client_hello, device_persona, reminders
from patches.test_client_hello import hello

NY = ZoneInfo("America/New_York")
# A Wednesday afternoon.
NOW = datetime(2026, 12, 2, 15, 10, tzinfo=NY)


def at(day_offset: int, hour: int, minute: int = 0) -> datetime:
    base = NOW + timedelta(days=day_offset)
    return base.replace(hour=hour, minute=minute, second=0, microsecond=0)


# ── time words ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("phrase,expected", [
    ("in 20 minutes", NOW + timedelta(minutes=20)),
    ("in twenty minutes", NOW + timedelta(minutes=20)),
    ("in a minute", NOW + timedelta(minutes=1)),
    ("in an hour", NOW + timedelta(hours=1)),
    ("in 2 hours", NOW + timedelta(hours=2)),
    ("in half an hour", NOW + timedelta(minutes=30)),
    ("in an hour and a half", NOW + timedelta(minutes=90)),
    ("in 45 mins", NOW + timedelta(minutes=45)),
    ("at 4", at(0, 16)),                 # bare hour: next future 4 PM
    ("at 2", at(1, 14)),                 # 2 PM already passed, 2 AM skipped: tomorrow 2 PM
    ("at 9", at(0, 21)),                 # 9 PM today beats 9 AM tomorrow
    ("at 4:30", at(0, 16, 30)),
    ("at 4:30 pm", at(0, 16, 30)),
    ("at 7 am", at(1, 7)),
    ("at 7 a.m.", at(1, 7)),
    ("at 16:45", at(0, 16, 45)),
    ("at noon", at(1, 12)),
    ("at midnight", at(1, 0)),
    ("at five", at(0, 17)),
    ("at five thirty", at(0, 17, 30)),
    ("6 pm", at(0, 18)),
    ("at 6 o'clock", at(0, 18)),
    ("tomorrow", at(1, 9)),
    ("tomorrow morning", at(1, 9)),
    ("tomorrow afternoon", at(1, 14)),
    ("tomorrow evening", at(1, 18)),
    ("tomorrow night", at(1, 20)),
    ("tomorrow at 3", at(1, 15)),
    ("tomorrow morning at 8", at(1, 8)),
    ("at 8 tomorrow morning", at(1, 8)),
    ("at 3 tomorrow", at(1, 15)),
    ("tonight", at(0, 20)),
    ("this evening", at(0, 18)),
    ("on friday", at(2, 9)),
    ("on friday at 9 pm", at(2, 21)),
    ("friday at 5", at(2, 17)),
    ("on wednesday", at(7, 9)),          # today is Wednesday: next week's
])
def test_resolve_when(phrase, expected):
    assert reminders.resolve_when(phrase, NOW) == expected


@pytest.mark.parametrize("phrase", ["this morning", "", "whenever", "at 25", "in 0 minutes", "at 4:75"])
def test_resolve_when_refuses_the_past_and_nonsense(phrase):
    assert reminders.resolve_when(phrase, NOW) is None


def test_default_zone_is_new_york_and_env_overrides(monkeypatch):
    for var in ("VOICE_REMINDERS_TZ", "VOICE_CALENDAR_TZ"):
        monkeypatch.delenv(var, raising=False)
    assert reminders.zone() == ZoneInfo("America/New_York")
    monkeypatch.setenv("VOICE_CALENDAR_TZ", "Europe/Lisbon")
    assert reminders.zone() == ZoneInfo("Europe/Lisbon")
    monkeypatch.setenv("VOICE_REMINDERS_TZ", "Asia/Tokyo")
    assert reminders.zone() == ZoneInfo("Asia/Tokyo")


@pytest.mark.parametrize("due,expected", [
    (NOW + timedelta(minutes=20), "in 20 minutes"),
    (at(0, 18), "at 6 PM"),
    (at(0, 18, 30), "at 6:30 PM"),
    (at(1, 9), "tomorrow at 9 AM"),
    (at(2, 9), "on Friday at 9 AM"),
    (at(20, 9), "on December 22 at 9 AM"),
])
def test_spoken_time(due, expected):
    assert reminders.spoken_time(due, NOW) == expected


# ── the store ───────────────────────────────────────────────────────────────

@pytest.fixture
def store(tmp_path):
    return reminders.ReminderStore(tmp_path / "reminders.json")


def test_store_persists_across_reopen_with_private_mode(tmp_path):
    path = tmp_path / "sub" / "reminders.json"
    first = reminders.ReminderStore(path)
    result = first.add_reminder("call Dana", at(0, 16).timestamp(), "shared")
    assert result["action"] == "set"
    first.add_item("milk", "shared")
    assert oct(os.stat(path).st_mode & 0o777) == "0o600"
    again = reminders.ReminderStore(path)
    assert [r["text"] for r in again.pending({"shared"})] == ["call Dana"]
    assert [i["text"] for i in again.items({"shared"})] == ["milk"]
    assert json.loads(path.read_text())["reminders"][0]["state"] == "pending"


def test_unreadable_file_starts_empty_and_is_not_overwritten_silently(tmp_path):
    path = tmp_path / "reminders.json"
    path.write_text("{not json")
    s = reminders.ReminderStore(path)
    assert s.pending({"shared"}) == []
    s.add_reminder("x", at(0, 16).timestamp(), "shared")
    assert list(tmp_path.glob("reminders.json.corrupt-*"))


def test_duplicate_reminder_and_item_are_not_added_twice(store):
    due = at(0, 16).timestamp()
    assert store.add_reminder("call Dana", due, "shared")["action"] == "set"
    assert store.add_reminder("Call Dana.", due + 30, "shared")["action"] == "already set"
    assert store.add_reminder("call Dana", due + 3600, "shared")["action"] == "set"
    assert store.add_item("Milk", "shared")["action"] == "added"
    assert store.add_item("milk", "shared")["action"] == "already on your list"
    assert len(store.pending({"shared"})) == 2 and len(store.items({"shared"})) == 1


def test_text_is_cleaned_and_capped(store):
    item = store.add_reminder("call\x00 Dana\n now" + "x" * 300, at(0, 16).timestamp(), "shared")["item"]
    assert "\x00" not in item["text"] and "\n" not in item["text"]
    assert len(item["text"]) <= reminders.TEXT_MAX
    with pytest.raises(ValueError):
        store.add_reminder("   ", at(0, 16).timestamp(), "shared")


def test_scope_visibility(store):
    store.add_reminder("shared one", at(0, 16).timestamp(), "shared")
    store.add_reminder("nook one", at(0, 17).timestamp(), "nook-007")
    store.add_reminder("other one", at(0, 18).timestamp(), "other-device")
    assert [r["text"] for r in store.pending({"nook-007", "shared"})] == ["shared one", "nook one"]
    assert [r["text"] for r in store.pending({"shared"})] == ["shared one"]


def test_cancel_by_words_and_ambiguity(store):
    store.add_reminder("check the oven", at(0, 16).timestamp(), "shared")
    store.add_reminder("call Dana", at(0, 17).timestamp(), "shared")
    store.add_reminder("call the dentist", at(0, 18).timestamp(), "shared")
    assert store.cancel("oven", {"shared"})[0] == "cancelled"
    kind, found = store.cancel("call", {"shared"})
    assert kind == "ambiguous" and {r["text"] for r in found} == {"call Dana", "call the dentist"}
    assert store.cancel("dentist", {"shared"})[0] == "cancelled"
    assert store.cancel("haircut", {"shared"}) == ("none", None)
    # One left and no words: that one.
    assert store.cancel("", {"shared"})[0] == "cancelled"
    assert store.pending({"shared"}) == []


def test_list_items_check_off(store):
    for text in ("milk", "eggs", "bread"):
        store.add_item(text, "shared")
    assert store.check_off("the eggs", {"shared"})[0] == "done"
    assert [i["text"] for i in store.items({"shared"})] == ["milk", "bread"]
    assert store.check_off("bananas", {"shared"}) == ("none", None)


def test_caps(store, monkeypatch):
    monkeypatch.setattr(reminders, "MAX_OPEN", 2)
    store.add_reminder("a", at(0, 16).timestamp(), "shared")
    store.add_reminder("b", at(0, 17).timestamp(), "shared")
    with pytest.raises(ValueError):
        store.add_reminder("c", at(0, 18).timestamp(), "shared")


# ── scope from the asking device ────────────────────────────────────────────

@pytest.fixture
def clean_devices():
    client_hello.reset_for_tests()
    device_persona.reset_for_tests()
    yield
    client_hello.reset_for_tests()
    device_persona.reset_for_tests()


def test_scope_is_the_device_only_with_a_device_tier_entry(clean_devices):
    assert reminders.scope_for(None) == "shared"
    client_hello.update(7, hello(device_id="nook-007", name="Nook"))
    origin = client_hello.client_snapshot(7)
    assert reminders.scope_for(origin) == "shared"
    device_persona.set_entry("nook-007", device_persona.sanitize_entry({"text": "You are a robot.", "voice": ""}))
    assert reminders.scope_for(origin) == "nook-007"
    assert reminders.visible_scopes("nook-007") == {"nook-007", "shared"}
    assert reminders.visible_scopes(None) == {"shared"}


# ── the service: firing, missed delivery, acknowledgements ──────────────────

class _Transport:
    def __init__(self):
        self.to_devices: list[tuple[list[str], list[dict]]] = []
        self.broadcasts: list[list[dict]] = []
        self.connected: set[str] = set()
        self.any = False

    def install(self, service):
        service.register_transport(
            send_to_devices=lambda ids, frames: self.to_devices.append((list(ids), frames)) or True,
            broadcast=lambda frames: self.broadcasts.append(frames) or True,
            any_connected=lambda: self.any or bool(self.connected),
            connected_devices=lambda: set(self.connected),
        )

    def frames(self, kind):
        out = [f for _ids, frames in self.to_devices for f in frames if f["type"] == kind]
        return out + [f for frames in self.broadcasts for f in frames if f["type"] == kind]


@pytest.fixture
def service(store):
    clock = {"now": NOW.timestamp()}
    svc = reminders.ReminderService(store, clock=lambda: clock["now"])
    transport = _Transport()
    transport.install(svc)
    spoken: list[tuple[str, str | None]] = []
    cards: list[tuple[dict, list[str]]] = []
    svc.set_speaker(lambda text, device_id: spoken.append((text, device_id)))
    svc.set_card_sender(lambda item, device_ids: cards.append((item, list(device_ids))))
    svc.speak_inline = True  # tests: speak on the calling thread
    return svc, transport, clock, spoken, cards


def test_device_reminder_fires_to_its_connected_device_and_speaks(service):
    svc, transport, clock, spoken, cards = service
    transport.connected = {"nook-007"}
    item = svc.store.add_reminder("check the oven", NOW.timestamp() + 60, "nook-007")["item"]
    svc.tick()
    assert transport.frames("reminder") == []
    clock["now"] += 61
    svc.tick()
    [frame] = transport.frames("reminder")
    assert transport.to_devices[-1][0] == ["nook-007"]
    assert frame["id"] == item["id"] and frame["text"] == "check the oven"
    assert frame["late"] is False and frame["due_ts"] == int(item["due"])
    assert frame["due"].startswith("2026-12-02T15:11")
    assert spoken == [("Reminder: check the oven.", "nook-007")]
    assert cards and cards[0][1] == ["nook-007"]
    assert svc.store.get(item["id"])["state"] == "fired" and svc.store.get(item["id"])["delivered"]
    svc.tick()
    assert len(transport.frames("reminder")) == 1  # fires once


def test_offline_device_reminder_is_held_and_delivered_late_on_hello(service):
    svc, transport, clock, spoken, cards = service
    item = svc.store.add_reminder("call Dana", NOW.timestamp() + 60, "nook-007")["item"]
    clock["now"] += 120
    svc.tick()
    assert transport.frames("reminder") == [] and spoken == []
    assert svc.store.get(item["id"])["state"] == "fired" and not svc.store.get(item["id"])["delivered"]
    transport.connected = {"nook-007"}
    svc.on_client_hello("nook-007")
    [frame] = transport.frames("reminder")
    assert frame["late"] is True and frame["id"] == item["id"]
    assert svc.store.get(item["id"])["delivered"]
    svc.on_client_hello("nook-007")
    assert len(transport.frames("reminder")) == 1


def test_shared_reminder_broadcasts_when_anyone_is_connected(service):
    svc, transport, clock, spoken, cards = service
    transport.any = True
    svc.store.add_reminder("stretch", NOW.timestamp() + 5, "shared")
    clock["now"] += 10
    svc.tick()
    [frame] = transport.frames("reminder")
    assert transport.broadcasts and frame["text"] == "stretch"
    assert spoken == [("Reminder: stretch.", None)]


def test_shared_reminder_with_nobody_connected_goes_to_the_first_hello(service):
    svc, transport, clock, spoken, cards = service
    svc.store.add_reminder("stretch", NOW.timestamp() + 5, "shared")
    clock["now"] += 10
    svc.tick()
    assert transport.frames("reminder") == []
    transport.connected = {"desk-01"}
    svc.on_client_hello("desk-01")
    [frame] = transport.frames("reminder")
    assert frame["late"] is True


def test_speech_can_be_switched_off(service, monkeypatch):
    svc, transport, clock, spoken, cards = service
    monkeypatch.setenv("VOICE_REMINDERS_SPEAK", "off")
    transport.any = True
    svc.store.add_reminder("stretch", NOW.timestamp() + 5, "shared")
    clock["now"] += 10
    svc.tick()
    assert transport.frames("reminder") and spoken == []


def test_hello_sends_the_upcoming_snapshot_for_that_device(service):
    svc, transport, clock, spoken, cards = service
    svc.store.add_reminder("mine", NOW.timestamp() + 600, "nook-007")
    svc.store.add_reminder("everyone", NOW.timestamp() + 300, "shared")
    svc.store.add_reminder("not mine", NOW.timestamp() + 100, "other-device")
    transport.connected = {"nook-007"}
    svc.on_client_hello("nook-007")
    ids, frames = transport.to_devices[-1]
    assert ids == ["nook-007"]
    [snap] = [f for f in frames if f["type"] == "reminders_upcoming"]
    assert [i["text"] for i in snap["items"]] == ["everyone", "mine"]
    assert snap["tz"] == "America/New_York" and isinstance(snap["items"][0]["due_ts"], int)


def test_a_change_pushes_a_fresh_snapshot_to_affected_devices(service):
    svc, transport, clock, spoken, cards = service
    transport.connected = {"nook-007", "desk-01"}
    item = svc.store.add_reminder("mine", NOW.timestamp() + 600, "nook-007")["item"]
    svc.changed("nook-007")
    assert [ids for ids, _ in transport.to_devices] == [["nook-007"]]
    transport.to_devices.clear()
    svc.store.add_reminder("everyone", NOW.timestamp() + 300, "shared")
    svc.changed("shared")
    assert sorted(ids[0] for ids, _ in transport.to_devices) == ["desk-01", "nook-007"]
    assert item


def test_ack_done_and_snooze(service):
    svc, transport, clock, spoken, cards = service
    transport.connected = {"nook-007"}
    item = svc.store.add_reminder("check the oven", NOW.timestamp() + 5, "nook-007")["item"]
    clock["now"] += 10
    svc.tick()
    assert svc.on_ack({"type": "reminder_ack", "id": item["id"], "action": "snooze", "minutes": 5}, "nook-007")
    again = svc.store.get(item["id"])
    assert again["state"] == "pending" and not again["delivered"]
    assert again["due"] == pytest.approx(clock["now"] + 300)
    clock["now"] += 301
    svc.tick()
    assert len(transport.frames("reminder")) == 2
    assert svc.on_ack({"type": "reminder_ack", "id": item["id"], "action": "done"}, "nook-007")
    assert svc.store.get(item["id"])["state"] == "done"


@pytest.mark.parametrize("minutes,expected", [(None, 10), (0, 1), (500, 120), ("x", 10), (True, 10)])
def test_snooze_minutes_are_clamped(service, minutes, expected):
    svc, transport, clock, spoken, cards = service
    item = svc.store.add_reminder("x", NOW.timestamp() + 5, "shared")["item"]
    msg = {"type": "reminder_ack", "id": item["id"], "action": "snooze"}
    if minutes is not None:
        msg["minutes"] = minutes
    assert svc.on_ack(msg, None)
    assert svc.store.get(item["id"])["due"] == pytest.approx(clock["now"] + expected * 60)


def test_ack_outside_the_senders_scope_or_malformed_is_ignored(service):
    svc, transport, clock, spoken, cards = service
    item = svc.store.add_reminder("private", NOW.timestamp() + 5, "nook-007")["item"]
    assert not svc.on_ack({"type": "reminder_ack", "id": item["id"], "action": "done"}, "desk-01")
    assert not svc.on_ack({"type": "reminder_ack", "id": item["id"], "action": "done"}, None)
    assert not svc.on_ack({"type": "reminder_ack", "id": item["id"], "action": "explode"}, "nook-007")
    assert not svc.on_ack({"type": "reminder_ack", "id": 7, "action": "done"}, "nook-007")
    assert not svc.on_ack({"type": "reminder_ack", "id": "nope", "action": "done"}, "nook-007")
    assert svc.store.get(item["id"])["state"] == "pending"


def test_next_wake_is_the_earliest_pending_due(service):
    svc, transport, clock, spoken, cards = service
    assert svc.store.next_due() is None
    svc.store.add_reminder("b", NOW.timestamp() + 600, "shared")
    svc.store.add_reminder("a", NOW.timestamp() + 60, "shared")
    assert svc.store.next_due() == pytest.approx(NOW.timestamp() + 60)


def test_old_closed_entries_are_purged(store):
    item = store.add_reminder("old", NOW.timestamp() - 10 * 86400, "shared")["item"]
    store.add_item("old milk", "shared")
    store.mark(item["id"], state="done")
    store.check_off("old milk", {"shared"})
    import time
    store.purge(now=time.time() + 8 * 86400)
    assert store.get(item["id"]) is None and store.all_items() == []


# ── one request, start to finish (shared by the server parse and the model tools) ──

def test_handle_add_list_cancel_and_tasks(store):
    zone_now = NOW
    say = reminders.handle(reminders.Request("add", "call Dana", "at 4"), store, "shared", {"shared"}, zone_now)
    assert say.answer == "Okay, I'll remind you at 4 PM to call Dana."
    assert say.card == {"kind": "reminder", "items": [say.card["items"][0]]}
    assert reminders.handle(reminders.Request("add", "call Dana", "at 4"), store, "shared", {"shared"},
                            zone_now).answer.startswith("You already have that reminder")
    assert reminders.handle(reminders.Request("add", "call Dana", ""), store, "shared", {"shared"},
                            zone_now).answer.startswith("When should I remind you")
    assert "passed" in reminders.handle(reminders.Request("add", "x", "this morning"), store, "shared",
                                        {"shared"}, zone_now).answer
    listing = reminders.handle(reminders.Request("list"), store, "shared", {"shared"}, zone_now)
    assert listing.answer == "You have 1 reminder: at 4 PM, call Dana."
    assert reminders.handle(reminders.Request("cancel", "Dana"), store, "shared", {"shared"},
                            zone_now).answer == "Cancelled the reminder to call Dana."
    assert reminders.handle(reminders.Request("list"), store, "shared", {"shared"},
                            zone_now).answer == "You have no reminders."
    assert reminders.handle(reminders.Request("task_add", "milk, eggs"), store, "shared", {"shared"},
                            zone_now).answer == "Added milk and eggs to your list."
    assert reminders.handle(reminders.Request("task_list"), store, "shared", {"shared"},
                            zone_now).answer == "Your list has 2 items: milk, eggs."
    assert reminders.handle(reminders.Request("task_done", "milk"), store, "shared", {"shared"},
                            zone_now).answer == "Checked off milk."
    assert reminders.handle(reminders.Request("task_done", "milk"), store, "shared", {"shared"},
                            zone_now).answer == "Milk isn't on your list."


# ── review fixes (2026-12-05): matching, save failures, races, file safety, DST, list splitting ──

def test_one_shared_word_does_not_pick_the_wrong_item(store):
    store.add_reminder("call dad", at(0, 16).timestamp(), "shared")
    kind, found = store.cancel("call mom", {"shared"})
    assert kind == "ambiguous" and [r["text"] for r in found] == ["call dad"]
    assert [r["text"] for r in store.pending({"shared"})] == ["call dad"]
    store.add_item("whole milk", "shared")
    kind, found = store.check_off("oat milk", {"shared"})
    assert kind == "ambiguous"
    assert [i["text"] for i in store.items({"shared"})] == ["whole milk"]
    # Every query word inside the item still picks it.
    assert store.check_off("milk", {"shared"})[0] == "done"


def test_handle_asks_which_one_on_a_partial_match(store):
    store.add_reminder("call dad", at(0, 16).timestamp(), "shared")
    say = reminders.handle(reminders.Request("cancel", "call mom"), store, "shared", {"shared"}, NOW)
    assert say.answer == "Which one? You have reminders to call dad."


def test_a_failed_save_is_reported_and_rolled_back(store, monkeypatch):
    store.add_item("milk", "shared")
    store.add_reminder("call Dana", at(0, 16).timestamp(), "shared")

    def broken(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(store, "_save", broken)
    for req in (reminders.Request("add", "stretch", "at 5"), reminders.Request("task_add", "eggs"),
                reminders.Request("cancel", "Dana"), reminders.Request("task_done", "milk")):
        say = reminders.handle(req, store, "shared", {"shared"}, NOW)
        assert say.answer == "I couldn't save that.", req
    assert [r["text"] for r in store.pending({"shared"})] == ["call Dana"]
    assert [i["text"] for i in store.items({"shared"})] == ["milk"]
    with pytest.raises(OSError):
        store.mark(store.pending({"shared"})[0]["id"], state="done")
    assert store.pending({"shared"})[0]["state"] == "pending"


def test_fired_unacknowledged_reminders_do_not_count_toward_the_cap(store, monkeypatch):
    monkeypatch.setattr(reminders, "MAX_OPEN", 1)
    item = store.add_reminder("a", at(0, 16).timestamp(), "shared")["item"]
    store.mark(item["id"], state="fired", delivered=True)
    assert store.add_reminder("b", at(0, 17).timestamp(), "shared")["action"] == "set"


def test_cancelled_between_due_and_fire_is_not_sent(service):
    svc, transport, clock, spoken, cards = service
    transport.any = True
    item = svc.store.add_reminder("stretch", NOW.timestamp() + 5, "shared")["item"]
    clock["now"] += 10
    due = svc.store.due(clock["now"])
    svc.store.mark(item["id"], state="done")  # cancelled after the due list was read
    with svc._fire_lock:
        for entry in due:
            svc._fire(entry)
    assert transport.frames("reminder") == [] and spoken == []
    assert svc.store.get(item["id"])["state"] == "done"


def test_snooze_never_revives_a_done_reminder(service):
    svc, transport, clock, spoken, cards = service
    item = svc.store.add_reminder("x", NOW.timestamp() + 5, "shared")["item"]
    svc.store.mark(item["id"], state="done")
    assert not svc.on_ack({"type": "reminder_ack", "id": item["id"], "action": "snooze", "minutes": 5}, None)
    assert svc.store.get(item["id"])["state"] == "done"


def test_non_object_json_is_set_aside_with_a_timestamped_name(tmp_path):
    path = tmp_path / "reminders.json"
    path.write_text("[1, 2, 3]")
    s = reminders.ReminderStore(path)
    assert s.pending({"shared"}) == []
    kept = list(tmp_path.glob("reminders.json.corrupt-*"))
    assert len(kept) == 1 and kept[0].read_text() == "[1, 2, 3]"


def test_invalid_entries_are_quarantined_not_dropped(tmp_path):
    path = tmp_path / "reminders.json"
    good = {"id": "aa11bb22", "text": "ok", "due": NOW.timestamp() + 60, "scope": "shared",
            "state": "pending", "delivered": False}
    path.write_text(json.dumps({"version": 1, "reminders": [good, {"id": 5, "text": None}],
                                "items": ["junk"]}))
    s = reminders.ReminderStore(path)
    assert [r["id"] for r in s.pending({"shared"})] == ["aa11bb22"]
    s.add_item("milk", "shared")
    saved = json.loads(path.read_text())
    assert {"id": 5, "text": None} in saved["quarantine"] and "junk" in saved["quarantine"]


def test_save_fsyncs_before_replacing(tmp_path, monkeypatch):
    order = []
    real_fsync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: (order.append("fsync"), real_fsync(fd))[1])
    monkeypatch.setattr(os, "replace", lambda a, b: (order.append("replace"), real_replace(a, b))[1])
    reminders.ReminderStore(tmp_path / "r.json").add_item("milk", "shared")
    assert order and order.index("fsync") < order.index("replace")


def test_in_hours_counts_real_hours_across_a_dst_change():
    before_fallback = datetime(2026, 11, 1, 0, 30, tzinfo=NY)  # clocks go back at 2:00 that night
    due = reminders.resolve_when("in 2 hours", before_fallback)
    assert due.timestamp() - before_fallback.timestamp() == 7200
    assert due.tzinfo is not None


@pytest.mark.parametrize("text,expected", [
    ("mac and cheese", ["mac and cheese"]),
    ("salt and pepper", ["salt and pepper"]),
    ("milk and eggs", ["milk and eggs"]),
    ("milk, eggs", ["milk", "eggs"]),
    ("milk, eggs and bread", ["milk", "eggs", "bread"]),
    ("milk, eggs, and mac and cheese", ["milk", "eggs", "mac and cheese"]),
    ("some milk", ["milk"]),
])
def test_list_items_split_on_commas_only(text, expected):
    assert reminders.split_items(text) == expected
