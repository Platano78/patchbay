"""glance_cards: small dark cards for weather, calendar and reminder answers, and their routing.

Spec: docs/plans/reminders-and-glance-cards_spec.md (maintainer notes, not in the public export).
"""
from __future__ import annotations

import io
import math
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from patches import client_hello, client_media, glance_cards
from patches.test_client_hello import hello

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

NY = ZoneInfo("America/New_York")
NOW = datetime(2026, 12, 2, 15, 10, tzinfo=NY)
ROUND = {"w": 466, "h": 466, "round": True}
SQUARE = {"w": 480, "h": 480, "round": False}


def _open(jpeg: bytes) -> Image.Image:
    assert jpeg[:2] == b"\xff\xd8" and len(jpeg) <= client_media.MAX_JPEG_BYTES
    img = Image.open(io.BytesIO(jpeg))
    assert img.format == "JPEG" and img.size == (466, 466)
    return img.convert("RGB")


def _cards(screen):
    return {
        "weather_now": glance_cards.render_weather(temp=41.4, high=45.0, low=33.2, code=61, when="now",
                                                   units="fahrenheit", screen=screen),
        "weather_tomorrow": glance_cards.render_weather(temp=None, high=12.3, low=4.1, code=3, when="tomorrow",
                                                        units="celsius", screen=screen),
        "weather_tonight": glance_cards.render_weather(temp=None, high=None, low=28.0, code=71, when="tonight",
                                                       units="fahrenheit", screen=screen),
        "next_event": glance_cards.render_next_event("Team standup", NOW + timedelta(days=1, hours=-5),
                                                     NOW, screen=screen),
        "day": glance_cards.render_day("Today", [("9 AM", "Dentist"), ("12:30 PM", "Lunch with a friend"),
                                                 ("4 PM", "A very long event title that will not fit on one line")],
                                       more=2, screen=screen),
        "day_empty": glance_cards.render_day("Tomorrow", [], more=0, screen=screen),
        "reminder": glance_cards.render_reminder("check the oven", NOW + timedelta(minutes=20), NOW, screen=screen),
        "reminder_late": glance_cards.render_reminder("call Dana", NOW - timedelta(minutes=5), NOW, screen=screen,
                                                      late=True),
        "reminders": glance_cards.render_rows("Reminders", [("4 PM", "call Dana"), ("Tomorrow 9 AM", "water plants")],
                                              more=0, screen=screen),
        "list": glance_cards.render_rows("List", [("", "milk"), ("", "eggs")], more=0, screen=screen),
    }


@pytest.mark.parametrize("screen", [ROUND, SQUARE, None])
def test_every_card_is_a_466_dark_jpeg(screen):
    for name, jpeg in _cards(screen).items():
        img = _open(jpeg)
        raw = img.tobytes()
        pixels = list(zip(raw[0::3], raw[1::3], raw[2::3]))
        dark = sum(1 for r, g, b in pixels if r + g + b < 60)
        assert dark / len(pixels) > 0.7, name  # mostly black: AMOLED-friendly
        bright = sum(1 for r, g, b in pixels if r + g + b > 450)
        assert bright > 300, name  # there is readable text on it


def test_round_cards_keep_their_ink_inside_the_circle():
    for name, jpeg in _cards(ROUND).items():
        img = _open(jpeg)
        for y in range(0, 466, 2):
            for x in range(0, 466, 2):
                if math.hypot(x - 233, y - 233) > 228:
                    r, g, b = img.getpixel((x, y))
                    assert r + g + b < 90, (name, x, y)


def test_weather_glyph_follows_the_code():
    assert glance_cards.weather_kind(0) == "clear"
    assert glance_cards.weather_kind(2) == "partly"
    assert glance_cards.weather_kind(3) == "cloud"
    assert glance_cards.weather_kind(45) == "fog"
    assert glance_cards.weather_kind(63) == "rain"
    assert glance_cards.weather_kind(81) == "rain"
    assert glance_cards.weather_kind(73) == "snow"
    assert glance_cards.weather_kind(95) == "storm"
    assert glance_cards.weather_kind(None) == "cloud"


def test_temperature_text():
    assert glance_cards.degrees(41.4, "fahrenheit") == "41°"
    assert glance_cards.degrees(-0.4, "celsius") == "0°"
    assert glance_cards.degrees(12.6, "celsius") == "13°"


# ── routing: only to an origin that can show images ─────────────────────────

@pytest.fixture
def routed(monkeypatch):
    client_hello.reset_for_tests()
    sent: list[tuple[list[str], list[dict]]] = []
    broadcast: list[list[dict]] = []
    monkeypatch.setattr(client_media, "_targeted", lambda ids, msgs: sent.append((list(ids), msgs)) or True)
    monkeypatch.setattr(client_media, "_broadcast", lambda msgs: broadcast.append(msgs) or True)
    yield sent, broadcast
    client_hello.reset_for_tests()


def _jpeg():
    return glance_cards.render_reminder("x", NOW + timedelta(hours=1), NOW, screen=ROUND)


def test_card_goes_to_an_images_origin_and_mirrors_with_source_card(routed):
    sent, broadcast = routed
    client_hello.update(1, hello(device_id="nook-007", name="Nook"))
    client_hello.update(2, hello(device_id="browser-1", name="Cockpit", kind="browser", mirror=True,
                                 screen={"w": 1280, "h": 800, "round": False}))
    client_hello.note_ptt(1, "down")
    assert client_media.send_card(_jpeg(), "Reminder")
    [(ids, msgs)] = sent
    assert ids == ["nook-007", "browser-1"]
    assert msgs[0]["type"] == "image_begin" and msgs[0]["source"] == "card"
    assert msgs[0]["w"] == 466 and msgs[-1]["type"] == "image_end"
    assert broadcast == []


@pytest.mark.parametrize("fields", [{"images": False}, {"screen": None}])
def test_no_card_for_an_origin_without_images_or_screen(routed, fields):
    sent, broadcast = routed
    client_hello.update(1, hello(device_id="speaker-01", name="Speaker", **fields))
    client_hello.update(2, hello(device_id="browser-1", name="Cockpit", kind="browser"))
    client_hello.note_ptt(1, "down")
    assert not client_media.send_card(_jpeg(), "Reminder")
    assert sent == [] and broadcast == []


def test_no_card_without_a_known_origin(routed):
    sent, broadcast = routed
    assert not client_media.send_card(_jpeg(), "Reminder")
    assert sent == [] and broadcast == []


def test_card_to_named_devices_keeps_only_connected_images_clients(routed):
    sent, broadcast = routed
    client_hello.update(1, hello(device_id="nook-007", name="Nook"))
    client_hello.update(2, hello(device_id="speaker-01", name="Speaker", images=False))
    assert client_media.send_card(_jpeg(), "Reminder", device_ids=["nook-007", "speaker-01", "gone-device"])
    assert [ids for ids, _ in sent] == [["nook-007"]]


def test_a_card_never_waits_behind_or_holds_a_picture(routed):
    sent, broadcast = routed
    client_hello.update(1, hello(device_id="nook-007", name="Nook"))
    client_hello.note_ptt(1, "down")
    client_media._cards.clear()
    client_media._cards["pic"] = {"id": "pic", "source": "generated", "sent_at": __import__("time").time(),
                                  "decided": False}
    try:
        assert client_media.send_card(_jpeg(), "Reminder")
        assert len(sent) == 1
        assert all(card["source"] != "card" for card in client_media._cards.values())
    finally:
        client_media._cards.clear()


def test_screen_for_origin_reads_the_hello():
    client_hello.reset_for_tests()
    client_hello.update(1, hello(device_id="nook-007", name="Nook"))
    client_hello.note_ptt(1, "down")
    assert glance_cards.card_screen() == ROUND
    client_hello.update(1, hello(device_id="nook-007", name="Nook", images=False))
    assert glance_cards.card_screen() is None
    client_hello.reset_for_tests()
    assert glance_cards.card_screen() is None


def test_write_samples(tmp_path_factory):
    """Not an assertion: leaves the rendered cards where a person can look at them."""
    import os
    out = os.environ.get("PATCHBAY_CARD_SAMPLES")
    if not out:
        pytest.skip("set PATCHBAY_CARD_SAMPLES=<dir> to write sample cards")
    os.makedirs(out, exist_ok=True)
    for label, screen in (("round", ROUND), ("square", SQUARE)):
        for name, jpeg in _cards(screen).items():
            with open(os.path.join(out, f"{label}-{name}.jpg"), "wb") as fh:
                fh.write(jpeg)
