from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from patches import client_media


@pytest.fixture(autouse=True)
def _reset_activity(monkeypatch):
    framework_modules = {name: module for name, module in sys.modules.items()
                         if name == "speech_to_speech" or name.startswith("speech_to_speech.")}
    for name in ("_jobs", "_cards", "_deferred_pictures"):
        value = getattr(client_media, name, None)
        if hasattr(value, "clear"):
            value.clear()
    if hasattr(client_media, "_activity_worker_started"):
        client_media._activity_worker_started = False
    if hasattr(client_media, "_last_audio_sent"):
        client_media._last_audio_sent = 0.0
    monkeypatch.setattr(client_media, "_activity_worker", lambda: None, raising=False)
    monkeypatch.delenv("VOICE_ACTIVITY", raising=False)
    frames = []
    client_media.register_broadcast(lambda msgs: frames.extend(msgs) or True)
    yield frames
    client_media.register_broadcast(None)
    if hasattr(client_media, "_jobs"):
        client_media._jobs.clear()
    try:
        from patches import voice_tools
        voice_tools._DISPATCH.pop("activity_probe", None)
        getattr(voice_tools, "_DROPIN_ACTIVITY_KIND", {}).pop("activity_probe", None)
    except ImportError:
        pass
    for name in [name for name in sys.modules
                 if name == "speech_to_speech" or name.startswith("speech_to_speech.")]:
        sys.modules.pop(name, None)
    sys.modules.update(framework_modules)


def _voice_tools(monkeypatch):
    pkg = sys.modules.get("speech_to_speech")
    if pkg is None:
        pkg = types.ModuleType("speech_to_speech")
        sys.modules["speech_to_speech"] = pkg
    from patches import phone_context
    pkg.phone_context = phone_context
    monkeypatch.setitem(sys.modules, "speech_to_speech.phone_context", phone_context)
    monkeypatch.setitem(sys.modules, "speech_to_speech.client_media", client_media)
    from patches import voice_tools
    # test_places exercises tool discovery and may leave a different armed set
    # in the shared module. These unit tests dispatch their synthetic tool directly.
    monkeypatch.setattr(voice_tools, "_ARMED_NAMES", set())
    return voice_tools


def test_turn_tool_running_and_done_carry_same_turn_ids(monkeypatch, _reset_activity):
    tools = _voice_tools(monkeypatch)
    order = []
    tools._DISPATCH["activity_probe"] = (lambda value: order.append("run") or "ok", 2.0,
                                         "value", "a value", "probe", True)
    if hasattr(tools, "_DROPIN_ACTIVITY_KIND"):
        tools._DROPIN_ACTIVITY_KIND["activity_probe"] = "search"
    result = tools.execute_for_turn("activity_probe", {"value": "secret argument"}, "turn-1", 3)
    assert result == "ok" and order == ["run"]
    running, done = [frame for frame in _reset_activity if frame["type"] == "activity"]
    assert running["state"] == "running" and done["state"] == "done"
    assert running["id"] == done["id"] and running["turn_id"] == done["turn_id"] == "turn-1"
    assert running["turn_revision"] == done["turn_revision"] == 3
    assert running["kind"] == "search"
    assert "secret argument" not in str(_reset_activity)


def test_model_supplied_turn_metadata_is_ignored(monkeypatch, _reset_activity):
    tools = _voice_tools(monkeypatch)
    tools._DISPATCH["activity_probe"] = (lambda value: "ok", 2.0, "value", "a value", "probe", True)
    tools.execute("activity_probe", {"value": "x", "__turn_id": "forged", "__turn_revision": 99})
    running = next(frame for frame in _reset_activity if frame["type"] == "activity")
    assert "turn_id" not in running and "turn_revision" not in running


def test_raising_tool_ends_failed(monkeypatch, _reset_activity):
    tools = _voice_tools(monkeypatch)
    def fail(_value):
        raise RuntimeError("expected")
    tools._DISPATCH["activity_probe"] = (fail, 2.0, "value", "a value", "probe", True)
    if hasattr(tools, "_DROPIN_ACTIVITY_KIND"):
        tools._DROPIN_ACTIVITY_KIND["activity_probe"] = "tool"
    tools.execute("activity_probe", {"value": "x", "__turn_id": "turn-2"})
    assert [frame["state"] for frame in _reset_activity] == ["running", "failed"]


def test_timed_out_tool_ends_timeout(monkeypatch, _reset_activity):
    tools = _voice_tools(monkeypatch)
    tools._DISPATCH["activity_probe"] = (lambda value: "unused", 2.0,
                                         "value", "a value", "probe", True)
    monkeypatch.setattr(tools, "_run_bounded", lambda *args, **kwargs: (_ for _ in ()).throw(tools._ToolTimeout()))
    tools.execute("activity_probe", {"value": "x"})
    assert [frame["state"] for frame in _reset_activity] == ["running", "timeout"]


def test_heartbeat_is_ten_seconds_and_held_until_audio_idle(_reset_activity):
    job_id = client_media.job_begin("picture", expect_s=60)
    job = client_media._jobs[job_id]
    job["next_heartbeat"] = 100.0
    client_media._last_audio_sent = 100.0
    client_media._activity_tick(100.5)
    assert len(_reset_activity) == 1
    client_media._activity_tick(101.1)
    assert [frame["seq"] for frame in _reset_activity if frame["state"] == "running"] == [0, 1]
    assert job["next_heartbeat"] == 111.1


def test_picture_done_is_after_image_end_in_one_sequence(_reset_activity):
    from PIL import Image
    import io
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "blue").save(buf, "PNG")
    job_id = client_media.job_begin("picture", expect_s=60)
    assert client_media.send_image(buf.getvalue(), "picture", "generated", job_id=job_id)
    assert [frame["type"] for frame in _reset_activity] == ["activity", "image_begin", "image_chunk", "image_end", "activity"]
    begin = _reset_activity[1]
    assert begin["job"] == job_id
    assert _reset_activity[-1]["state"] == "done" and _reset_activity[-1]["id"] == job_id
    assert not client_media._jobs


def test_held_picture_job_stays_live_until_delayed_image_and_done_sequence(_reset_activity):
    from PIL import Image
    import io
    import time
    sequences = []
    client_media.register_broadcast(lambda msgs: sequences.append(list(msgs)) or True)
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "blue").save(buf, "PNG")
    client_media.send_image(buf.getvalue(), "nearby", "nearby")
    list_id = sequences[0][0]["id"]
    job_id = client_media.job_begin("picture", expect_s=60)
    assert client_media.send_image(buf.getvalue(), "picture", "generated", job_id=job_id)
    assert len(sequences) == 2 and job_id in client_media._jobs
    client_media.note_image_choice({"id": list_id, "choice": "toss"})
    deadline = time.time() + 2
    while len(sequences) < 3 and time.time() < deadline:
        time.sleep(0.01)
    assert len(sequences) == 3
    assert [frame["type"] for frame in sequences[2]][-2:] == ["image_end", "activity"]
    assert sequences[2][-1]["id"] == job_id and sequences[2][-1]["state"] == "done"
    assert job_id not in client_media._jobs


def test_held_picture_extends_deadline_and_terminal_precedes_no_heartbeats(_reset_activity, monkeypatch):
    from PIL import Image
    import io
    sequences = []
    client_media.register_broadcast(lambda msgs: sequences.append(list(msgs)) or True)
    monkeypatch.setattr(client_media, "_activity_worker_started", True)
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(buf, "PNG")
    client_media.send_image(buf.getvalue(), "nearby", "nearby")
    job_id = client_media.job_begin("picture", expect_s=1)
    original_deadline = client_media._jobs[job_id]["deadline"]
    assert client_media.send_image(buf.getvalue(), "picture", "generated", job_id=job_id)
    assert client_media._jobs[job_id]["deadline"] > original_deadline
    client_media.job_end(job_id, "done")
    terminal_count = len(sequences)
    client_media._activity_tick(client_media._jobs.get(job_id, {}).get("next_heartbeat", 9999999) + 30)
    assert len(sequences) == terminal_count


def test_job_watchdog_times_out_and_reconnect_snapshot_resends_live_job(_reset_activity):
    job_id = client_media.job_begin("search", expect_s=10)
    assert client_media.live_activity_snapshot()[0]["id"] == job_id
    deadline = client_media._jobs[job_id]["deadline"]
    client_media._activity_tick(deadline)
    assert _reset_activity[-1]["state"] == "timeout"
    assert client_media.live_activity_snapshot() == []


def test_activity_off_sends_no_frames(_reset_activity, monkeypatch):
    monkeypatch.setenv("VOICE_ACTIVITY", "off")
    job_id = client_media.job_begin("search", expect_s=2)
    client_media.job_end(job_id, "done")
    assert _reset_activity == []


def test_refused_cloud_nearby_call_emits_no_activity_frame(monkeypatch, _reset_activity):
    tools = _voice_tools(monkeypatch)
    monkeypatch.setattr(tools, "_ARMED_NAMES", {"nearby"})
    monkeypatch.setattr(tools, "_voice_controller", types.SimpleNamespace(
        _location_context_allowed=lambda: False
    ))

    result = tools.execute("nearby", {"what": "coffee"})

    assert result == "Nearby places are available only on a local brain."
    assert _reset_activity == []


def test_activity_frames_are_small_and_never_include_tool_arguments(_reset_activity, monkeypatch):
    tools = _voice_tools(monkeypatch)
    tools._DISPATCH["activity_probe"] = (lambda value: "done", 2.0, "value", "a value", "probe", True)
    tools.execute("activity_probe", {"value": "private arguments", "__turn_id": "turn-3"})
    import json
    assert all(len(json.dumps(frame).encode()) <= 512 for frame in _reset_activity)
    assert "private arguments" not in json.dumps(_reset_activity)


def test_protocol_contract_documents_image_job_and_nearby_source():
    contract = Path(__file__).resolve().parents[1] / "docs/contracts/ws-client-protocol.md"
    text = contract.read_text(encoding="utf-8")
    assert "optional `job`" in text
    assert "`nearby` identifies a locally rendered places list" in text
