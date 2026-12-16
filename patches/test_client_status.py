"""Unit tests for client_status.py (per-device status reported by clients).

Run from repo root: python3 -m pytest patches/test_client_status.py -v

client_status.py is dependency-free; only the web-app-battery test needs
speech_to_speech.phone_context aliased to the real module, the same pattern
test_phone_context.py / test_voice_tools.py use.
"""

from __future__ import annotations

import sys
import types

import pytest

from patches import client_status, phone_context, client_hello


@pytest.fixture(autouse=True)
def _reset_state(monkeypatch):
    monkeypatch.delenv("VOICE_CLIENT_STATUS", raising=False)
    monkeypatch.delenv("VOICE_PHONE_CONTEXT", raising=False)
    client_status._state.clear()
    client_status._last_input = None
    client_hello.reset_for_tests()
    phone_context._state = None
    yield
    client_status._state.clear()
    client_status._last_input = None
    client_hello.reset_for_tests()
    phone_context._state = None


def _report(device="Watch", **fields):
    return {"type": "client_status", "device": device, **fields}


def test_update_stores_per_device():
    assert client_status.update(1, _report("Watch", battery_pct=63, charging=False, external_power=False))
    assert client_status.update(2, _report("Tablet", battery_pct=40, charging=True))
    assert client_status._state["Watch"]["battery_pct"] == 63
    assert client_status._state["Watch"]["client_id"] == 1
    assert client_status._state["Tablet"]["client_id"] == 2
    assert client_status._state["Tablet"]["charging"] is True


def test_describe_uses_push_to_talk_origin_over_silent_open_mic():
    client_hello.update(1, {"type": "client_hello", "v": 1, "device_id": "openmic", "name": "Open mic",
                            "kind": "browser", "screen": {"w": 800, "h": 600, "round": False},
                            "images": True, "camera": "none", "input": ["open_mic"]})
    client_hello.update(2, {"type": "client_hello", "v": 1, "device_id": "ptt123", "name": "PTT",
                            "kind": "wearable", "screen": {"w": 400, "h": 400, "round": True},
                            "images": True, "camera": "none", "input": ["ptt"]})
    client_status.update(1, _report("Open mic", battery_pct=80))
    client_status.update(2, _report("PTT", battery_pct=70))
    client_status.note_input(1)
    client_hello.note_ptt(2, "down")
    text = client_status.describe()
    assert "PTT: 70 percent; you are talking through it" in text
    assert "Open mic: 80 percent; you are talking through it" not in text


def test_update_merges_partial():
    client_status.update(1, _report(battery_pct=63, charging=False, external_power=False))
    assert client_status.update(1, _report(battery_pct=62))
    entry = client_status._state["Watch"]
    assert entry["battery_pct"] == 62
    assert entry["charging"] is False
    assert entry["external_power"] is False


@pytest.mark.parametrize(
    "bad",
    [
        {"battery_pct": True},
        {"battery_pct": 101},
        {"battery_pct": -1},
        {"battery_pct": "50"},
        {"charging": "yes"},
        {"external_power": 1},
        {"device": ""},
        {"device": "x" * 33},
        {"device": "a\nb"},
        {"device": 7},
    ],
)
def test_update_rejects_bad_fields(bad):
    data = {"type": "client_status", "device": "Watch", "battery_pct": 50}
    data.update(bad)
    if "device" in bad:
        assert client_status.update(1, data) is False
        assert not client_status._state
    else:
        # A bad optional field is dropped; the valid ones still store.
        data = {"type": "client_status", "device": "Watch", **bad}
        assert client_status.update(1, data) is False
        assert not client_status._state


def test_bad_optional_field_does_not_block_good_ones():
    assert client_status.update(1, _report(battery_pct=101, charging=True))
    entry = client_status._state["Watch"]
    assert "battery_pct" not in entry
    assert entry["charging"] is True


def test_update_needs_device():
    assert client_status.update(1, {"type": "client_status", "battery_pct": 50}) is False
    assert client_status.update(1, {"device": "   ", "battery_pct": 50}) is False
    assert client_status.update(1, "not a dict") is False
    assert client_status.update(1, {"device": "Watch"}) is False  # no valid field
    assert not client_status._state


def test_device_name_is_stripped():
    assert client_status.update(1, _report("  Watch  ", battery_pct=50))
    assert list(client_status._state) == ["Watch"]


def test_null_pct_is_unknown():
    client_status.update(1, _report(battery_pct=63))
    assert client_status.update(1, _report(battery_pct=None))
    assert client_status._state["Watch"]["battery_pct"] is None
    assert "Watch: battery level unknown" in client_status.describe()


def test_cap_eight_devices():
    for i in range(10):
        client_status.update(i, _report(f"Dev{i}", battery_pct=i))
    assert len(client_status._state) == 8
    assert "Dev0" not in client_status._state and "Dev1" not in client_status._state
    assert "Dev9" in client_status._state


def test_disconnect_then_expiry(monkeypatch):
    now = [10_000.0]
    monkeypatch.setattr(client_status.time, "time", lambda: now[0])
    client_status.update(1, _report(battery_pct=63, charging=False))
    client_status.disconnected(1)
    now[0] += 59 * 60
    text = client_status.describe()
    assert "Watch: 63 percent, on battery" in text
    assert "last heard 59 minutes ago, not connected now" in text
    now[0] += 2 * 60
    assert client_status.describe() == "None of your devices has reported a battery level."
    assert not client_status._state


def test_reconnect_clears_gone():
    client_status.update(1, _report(battery_pct=63))
    client_status.disconnected(1)
    assert client_status._state["Watch"]["gone_at"] is not None
    client_status.update(2, _report(battery_pct=62))
    assert client_status._state["Watch"]["gone_at"] is None
    assert "not connected now" not in client_status.describe()


def test_disconnect_leaves_other_clients_alone():
    client_status.update(1, _report("Watch", battery_pct=63))
    client_status.update(2, _report("Tablet", battery_pct=40))
    client_status.disconnected(1)
    assert client_status._state["Tablet"]["gone_at"] is None


def test_describe_power_states():
    client_status.update(1, _report("A", battery_pct=10, charging=True, external_power=True))
    client_status.update(2, _report("B", battery_pct=20, charging=False, external_power=True))
    client_status.update(3, _report("C", battery_pct=30, charging=False, external_power=False))
    client_status.update(4, _report("D", battery_pct=40))
    assert client_status.describe() == (
        "No phone is connected. A: 10 percent, charging. B: 20 percent, plugged in. C: 30 percent, on battery. D: 40 percent"
    )


def test_describe_marks_talking_through():
    client_status.update(1, _report("Watch", battery_pct=63, charging=False))
    client_status.update(2, _report("Tablet", battery_pct=40))
    client_status.note_input(1)
    text = client_status.describe()
    assert "Watch: 63 percent, on battery; you are talking through it" in text
    assert "Tablet: 40 percent" in text and "Tablet: 40 percent; you" not in text
    client_status.disconnected(1)
    assert "talking through it" not in client_status.describe()


def test_describe_empty():
    assert client_status.describe() == "None of your devices has reported a battery level."


def test_describe_includes_web_client_battery(monkeypatch):
    pkg = sys.modules.get("speech_to_speech") or types.ModuleType("speech_to_speech")
    monkeypatch.setitem(sys.modules, "speech_to_speech", pkg)
    monkeypatch.setitem(sys.modules, "speech_to_speech.phone_context", phone_context)
    monkeypatch.setattr(pkg, "phone_context", phone_context, raising=False)
    phone_context.update({"battery_pct": 81, "charging": True})
    assert client_status.describe() == "The device running the web app: 81 percent, charging"
    client_status.update(1, _report(battery_pct=63))
    assert client_status.describe() == "Watch: 63 percent. The device running the web app: 81 percent, charging"
    phone_context._state["ts"] -= 1801  # stale: left out
    assert client_status.describe() == "No phone is connected. Watch: 63 percent"


def test_disabled_by_env(monkeypatch):
    monkeypatch.setenv("VOICE_CLIENT_STATUS", "OFF")
    assert client_status.update(1, _report(battery_pct=63)) is False
    assert not client_status._state
    client_status._state["Watch"] = {"battery_pct": 63, "client_id": 1, "gone_at": None, "ts": 0}
    assert client_status.describe() == "None of your devices has reported a battery level."
