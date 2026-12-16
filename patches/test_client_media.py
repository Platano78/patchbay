"""Tests for client_media.py: the image and camera-request wire contract
(docs/plans/media_spec.md, maintainer notes, not in the public export). Run in the framework venv (needs Pillow)."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import threading
import time

import pytest
from PIL import Image

from patches import client_media
from patches import client_hello


@pytest.fixture(autouse=True)
def _reset():
    client_media.register_broadcast(None)
    client_media.register_targeted(None)
    client_media._cards.clear()
    for _msgs, timer, _job_id, _state in client_media._deferred_pictures.values():
        if timer:
            timer.cancel()
    client_media._deferred_pictures.clear()
    client_media._late_pictures.clear()
    client_media._deferred_origins.clear()
    client_media._held_media.clear()
    client_hello.reset_for_tests()
    yield
    client_media.register_broadcast(None)
    client_media.register_targeted(None)
    client_media._cards.clear()
    for _msgs, timer, _job_id, _state in client_media._deferred_pictures.values():
        if timer:
            timer.cancel()
    client_media._deferred_pictures.clear()
    client_media._late_pictures.clear()
    client_media._deferred_origins.clear()
    client_hello.reset_for_tests()


def _png(w=1600, h=900, color=(200, 30, 30), mode="RGB"):
    img = Image.new(mode, (w, h), color)
    # some texture so JPEG size is realistic
    for x in range(0, w, 40):
        for y in range(0, h, 40):
            img.putpixel((x, y), (0, 0, 255) if mode == "RGB" else (0, 0, 255, 255))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def test_image_sequence_goes_to_origin_and_mirror_activity_stays_global(monkeypatch):
    client_hello.update(1, {"type": "client_hello", "v": 1, "device_id": "origin1", "name": "Origin",
                            "kind": "phone", "screen": {"w": 400, "h": 800, "round": False},
                            "images": True, "camera": "none", "mirror": False})
    client_hello.update(2, {"type": "client_hello", "v": 1, "device_id": "mirror1", "name": "Mirror",
                            "kind": "browser", "screen": {"w": 1000, "h": 800, "round": False},
                            "images": True, "camera": "none", "mirror": True})
    client_hello.note_ptt(1, "down")
    targeted, broadcast = [], []
    client_media.register_targeted(lambda ids, frames: targeted.append((ids, frames)) or True)
    client_media.register_broadcast(lambda frames: broadcast.append(frames) or True)
    job_id = client_media.job_begin("picture", expect_s=2)
    assert client_media.send_image(_png(50, 50), "card", "generated", job_id=job_id)
    assert targeted and targeted[0][0] == ["origin1", "mirror1"]
    assert any(frame.get("type") == "activity" for group in broadcast for frame in group)


def test_agent_receipt_source_is_valid_and_waits_for_picture_decision(monkeypatch):
    client_hello.update(1, {"type": "client_hello", "v": 1, "device_id": "origin1", "name": "Origin",
                            "kind": "phone", "screen": {"w": 400, "h": 800, "round": False},
                            "images": True, "camera": "none", "mirror": False})
    client_hello.note_ptt(1, "down")
    sent = []
    client_media.register_targeted(lambda ids, frames: sent.append((ids, frames)) or True)
    client_media.register_broadcast(lambda _frames: True)
    assert client_media.send_image(_png(100, 100), "picture", "generated")
    job = client_media.job_begin("agent", expect_s=900, scope="job")
    assert client_media.send_image(_png(100, 100), "agent result", "agent", job_id=job)
    assert len(sent) == 1
    picture_id = sent[0][1][0]["id"]
    pending = next(iter(client_media._deferred_pictures.values()))
    assert pending[1] is not None  # The undecided-picture hold always has a bounded flush timer.

    client_media.note_image_choice({"type": "image_choice", "id": picture_id, "choice": "keep"}, 1)
    deadline = time.monotonic() + 2
    while len(sent) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)

    assert len(sent) == 2
    assert sent[1][1][0]["source"] == "agent"
    assert sent[1][1][0]["job"] == job
    assert sent[1][1][-1]["type"] == "image_end"


def test_agent_receipt_flushes_after_30_seconds_without_picture_choice(monkeypatch):
    client_hello.update(1, {"type": "client_hello", "v": 1, "device_id": "origin1", "name": "Origin",
                            "kind": "phone", "screen": {"w": 400, "h": 800, "round": False},
                            "images": True, "camera": "none", "mirror": False})
    client_hello.note_ptt(1, "down")
    sent = []
    client_media.register_targeted(lambda ids, frames: sent.append((ids, frames)) or True)
    client_media.register_broadcast(lambda _frames: True)

    class FakeTimer:
        def __init__(self, delay, callback, args=()):
            self.delay = delay
            self.callback = callback
            self.args = args
            self.cancelled = False

        def start(self):
            pass

        def cancel(self):
            self.cancelled = True

        def expire(self):
            self.callback(*self.args)

    timers = []

    def make_timer(*args, **kwargs):
        timer = FakeTimer(*args, **kwargs)
        timers.append(timer)
        return timer

    monkeypatch.setattr(client_media.threading, "Timer", make_timer)
    assert client_media.send_image(_png(100, 100), "picture", "generated")
    job = client_media.job_begin("agent", expect_s=900, scope="job")
    assert client_media.send_image(_png(100, 100), "agent result", "agent", job_id=job)

    assert len(timers) == 1 and timers[0].delay == 30.0
    image_id = timers[0].args[0]
    assert image_id in client_media._deferred_pictures
    assert len(sent) == 1  # No choice has arrived; only the original picture was sent.

    timers[0].expire()

    assert image_id not in client_media._deferred_pictures
    assert len(sent) == 2
    receipt = sent[1][1]
    assert receipt[0]["source"] == "agent"
    assert receipt[0]["job"] == job
    assert receipt[-1]["type"] == "image_end"


def test_agent_receipt_is_held_for_disconnected_origin(monkeypatch):
    client_hello.update(1, {"type": "client_hello", "v": 1, "device_id": "origin1", "name": "Origin",
                            "kind": "wearable", "screen": {"w": 400, "h": 400, "round": True},
                            "images": True, "camera": "none"})
    client_hello.note_ptt(1, "down")
    job = client_media.job_begin("agent", expect_s=900, scope="job")
    client_hello.closed(1)
    sent = []
    client_media.register_targeted(lambda ids, frames: sent.append((ids, frames)) or True)
    client_media.register_broadcast(lambda frames: sent.append((None, frames)) or True)

    assert client_media.send_image(_png(100, 100), "agent result", "agent", job_id=job)

    assert "origin1" in client_media._late_pictures
    held = client_media._late_pictures["origin1"][0][0]
    assert held[0]["source"] == "agent" and held[-1]["type"] == "image_end"
    assert any(frame.get("type") == "activity" and frame.get("state") == "done"
               for _targets, frames in sent for frame in frames)


@pytest.mark.parametrize(("job_status", "expected_state"), [("timeout", "timeout"), ("failed", "failed")])
def test_agent_receipt_ends_activity_with_failure_state(monkeypatch, job_status, expected_state):
    client_hello.update(1, {"type": "client_hello", "v": 1, "device_id": "origin1", "name": "Origin",
                            "kind": "phone", "screen": {"w": 400, "h": 800, "round": False},
                            "images": True, "camera": "none", "mirror": False})
    client_hello.note_ptt(1, "down")
    sent, activity = [], []
    client_media.register_targeted(lambda ids, frames: sent.append((ids, frames)) or True)
    client_media.register_broadcast(lambda frames: activity.extend(frames) or True)
    job = client_media.job_begin("agent", expect_s=900, scope="job")

    assert client_media.send_image(_png(100, 100), "agent result", "agent", job_id=job, job_status=job_status)
    terminal = next(frame for frame in reversed(activity) if frame.get("type") == "activity")
    assert terminal["state"] == expected_state


def test_late_picture_is_held_for_device_reconnect(monkeypatch):
    client_hello.update(1, {"type": "client_hello", "v": 1, "device_id": "origin1", "name": "Origin",
                            "kind": "wearable", "screen": {"w": 400, "h": 400, "round": True},
                            "images": True, "camera": "none", "mirror": False})
    client_hello.note_ptt(1, "down")
    origin = client_hello.origin_for_turn()
    client_hello.closed(1)
    sent = []
    client_media.register_targeted(lambda ids, frames: sent.append((ids, frames)) or True)
    assert client_media._deliver_image([{"type": "image_begin", "id": "late"}], origin)
    assert "origin1" in client_media._late_pictures
    client_hello.update(2, {"type": "client_hello", "v": 1, "device_id": "origin1", "name": "Origin",
                            "kind": "wearable", "screen": {"w": 400, "h": 400, "round": True},
                            "images": True, "camera": "none"})
    client_media.client_connected("origin1", 2)
    assert sent[0][0] == ["origin1"]
    assert "origin1" not in client_media._late_pictures


def test_late_picture_does_not_follow_claimed_device_id_to_different_hello():
    client_hello.update(1, {"type": "client_hello", "v": 1, "device_id": "origin1", "name": "Origin",
                            "kind": "wearable", "screen": {"w": 400, "h": 400, "round": True},
                            "images": True, "camera": "none"})
    client_hello.note_ptt(1, "down")
    origin = client_hello.origin_for_turn()
    client_hello.closed(1)
    sent = []
    client_media.register_targeted(lambda ids, frames: sent.append((ids, frames)) or True)
    client_media._deliver_image([{"type": "image_begin", "id": "late"}], origin)
    client_hello.update(2, {"type": "client_hello", "v": 1, "device_id": "origin1", "name": "Impostor",
                            "kind": "browser", "screen": {"w": 400, "h": 400, "round": True},
                            "images": True, "camera": "none"})
    client_media.client_connected("origin1", 2)
    assert sent == []
    assert "origin1" in client_media._late_pictures


def test_late_picture_expires_after_ten_minutes(monkeypatch):
    client_media._late_pictures["origin1"] = [([{"type": "image_begin"}], 1000.0, "wearable", "Origin")]
    monkeypatch.setattr(client_media.time, "time", lambda: 1001.0)
    client_media._expire_late("origin1")
    assert "origin1" not in client_media._late_pictures


def test_camera_request_is_targeted_or_refused_for_no_camera(monkeypatch, tmp_path):
    client_hello.update(1, {"type": "client_hello", "v": 1, "device_id": "device1", "name": "No camera",
                            "kind": "wearable", "screen": {"w": 400, "h": 400, "round": True},
                            "images": True, "camera": "none"})
    client_hello.update(2, {"type": "client_hello", "v": 1, "device_id": "device2", "name": "Camera",
                            "kind": "phone", "screen": {"w": 400, "h": 800, "round": False},
                            "images": True, "camera": "own"})
    client_hello.note_ptt(1, "down")
    targeted = []
    client_media.register_targeted(lambda ids, frames: targeted.append((ids, frames)) or True)
    client_media.register_broadcast(lambda _frames: True)
    monkeypatch.setattr(client_media, "_camera_frame_path", lambda: str(tmp_path / "frame.jpg"))
    assert not client_media.request_camera_frame("look", timeout_s=0)
    assert targeted == []
    client_hello.note_ptt(2, "down")
    assert not client_media.request_camera_frame("look", timeout_s=0)
    assert targeted[0][0] == ["device2"]


def _capture():
    sent = []
    client_media.register_broadcast(lambda msgs: sent.append(list(msgs)))
    return sent


def test_send_image_contract_1600x900_png():
    sent = _capture()
    assert client_media.send_image(_png(), "a red wall", "generated") is True
    (msgs,) = sent
    begin, *chunks, end = msgs
    assert begin["type"] == "image_begin" and end["type"] == "image_end"
    assert [c["type"] for c in chunks] == ["image_chunk"] * len(chunks)
    assert len(begin["id"]) == 12 and int(begin["id"], 16) >= 0
    assert begin["mime"] == "image/jpeg" and begin["w"] == 466 and begin["h"] == 466
    assert begin["source"] == "generated" and begin["caption"] == "a red wall"
    assert begin["chunks"] == len(chunks) and [c["seq"] for c in chunks] == list(range(len(chunks)))
    assert all(len(c["data"]) <= 12000 and c["id"] == begin["id"] for c in chunks)
    assert end["id"] == begin["id"]
    jpeg = b"".join(base64.b64decode(c["data"]) for c in chunks)
    assert len(jpeg) == begin["bytes"] <= 90000
    assert hashlib.sha256(jpeg).hexdigest() == end["sha256"]
    img = Image.open(io.BytesIO(jpeg))
    assert img.format == "JPEG" and img.size == (466, 466)
    assert "progressive" not in img.info and "progression" not in img.info  # baseline
    assert img.layer[0][1:3] == (2, 2)  # Y sampled 2x2 => 4:2:0


def test_every_message_fits_32k_even_for_noisy_image():
    import random

    rnd = random.Random(1)
    noise = Image.frombytes("RGB", (800, 800), bytes(rnd.getrandbits(8) for _ in range(800 * 800 * 3)))
    buf = io.BytesIO()
    noise.save(buf, "PNG")
    sent = _capture()
    assert client_media.send_image(buf.getvalue(), "x" * 300, "search") is True
    msgs = sent[0]
    assert all(len(json.dumps(m).encode()) <= 32768 for m in msgs)
    assert len(msgs[0]["caption"]) == 80 and msgs[0]["bytes"] <= 90000 and msgs[0]["source"] == "search"


def test_center_crop_keeps_the_middle():
    img = Image.new("RGB", (900, 300), (255, 255, 255))
    for x in range(300, 600):
        for y in range(300):
            img.putpixel((x, y), (255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    out = Image.open(io.BytesIO(client_media.encode_square_jpeg(buf.getvalue())))
    r, g, b = out.getpixel((233, 233))
    assert r > 200 and g < 60 and b < 60
    r, g, b = out.getpixel((5, 5))
    assert r > 200 and g < 60  # centered crop of the red middle third fills the frame


def test_rgba_and_palette_inputs_are_converted():
    for mode in ("RGBA", "P", "L"):
        img = Image.new("RGBA", (50, 80), (10, 200, 10, 128)).convert(mode)
        buf = io.BytesIO()
        img.save(buf, "PNG")
        assert Image.open(io.BytesIO(client_media.encode_square_jpeg(buf.getvalue()))).size == (466, 466)


def test_bad_bytes_and_no_streamer_return_false_without_raising():
    assert client_media.send_image(b"not an image", "", "generated") is False  # no streamer
    sent = _capture()
    assert client_media.send_image(b"not an image", "", "generated") is False
    assert client_media.send_image(b"", "", "generated") is False
    assert sent == []


def test_send_image_is_callable_from_a_background_thread():
    sent = _capture()
    t = threading.Thread(target=client_media.send_image, args=(_png(300, 300), "t", "search"))
    t.start()
    t.join(5)
    assert len(sent) == 1


@pytest.fixture
def cam(tmp_path, monkeypatch):
    p = tmp_path / "cam.jpg"
    monkeypatch.setenv("VOICE_CAMERA_FRAME", str(p))
    return p


def test_request_camera_frame_true_when_newer_frame_arrives(cam):
    cam.write_bytes(b"old")
    os.utime(cam, (time.time() - 100, time.time() - 100))
    sent = _capture()
    threading.Timer(0.4, lambda: cam.write_bytes(b"new")).start()
    t0 = time.time()
    assert client_media.request_camera_frame("Buddy wants to look", 5) is True
    assert time.time() - t0 < 4
    (msgs,) = sent
    req = msgs[0]
    assert req["type"] == "camera_request" and len(req["id"]) == 12
    assert req["reason"] == "Buddy wants to look" and req["timeout_s"] == 5


def test_request_camera_frame_false_on_timeout_or_stale_frame(cam):
    cam.write_bytes(b"old")
    os.utime(cam, (time.time() - 100, time.time() - 100))
    _capture()
    t0 = time.time()
    assert client_media.request_camera_frame("look", 0.5) is False
    assert 0.4 < time.time() - t0 < 3


def test_request_camera_frame_false_without_streamer(cam):
    assert client_media.request_camera_frame("look", 0.2) is False


def test_send_image_false_when_streamer_could_not_schedule():
    client_media.register_broadcast(lambda msgs: False)
    assert client_media.send_image(_png(300, 300), "x", "generated") is False


def test_nearby_list_card_is_a_supported_source():
    sent = _capture()
    assert client_media.send_image(_png(300, 300), "coffee near you", "nearby") is True
    assert sent[0][0]["source"] == "nearby"


def test_picture_waits_for_a_fresh_undecided_nearby_list_until_choice():
    sent = _capture()
    assert client_media.send_image(_png(300, 300), "coffee near you", "nearby")
    list_id = sent[0][0]["id"]
    assert client_media.send_image(_png(300, 300), "picture", "generated")
    assert len(sent) == 1
    client_media.note_image_choice({"id": list_id, "choice": "toss"})
    deadline = time.time() + 2
    while len(sent) < 2 and time.time() < deadline:
        time.sleep(0.01)
    assert len(sent) == 2 and sent[1][0]["source"] == "generated"


def test_undecided_picture_holds_nearby_list_until_old_enough():
    sent = _capture()
    assert client_media.send_image(_png(300, 300), "picture", "generated")
    picture_id = sent[0][0]["id"]
    assert client_media.send_image(_png(300, 300), "coffee near you", "nearby") is False
    assert len(sent) == 1
    client_media._cards[picture_id]["sent_at"] -= 601
    assert client_media.send_image(_png(300, 300), "coffee near you", "nearby") is True
    assert len(sent) == 2 and sent[1][0]["source"] == "nearby"


def test_explicit_nearby_list_followup_can_replace_undecided_picture():
    sent = _capture()
    assert client_media.send_image(_png(300, 300), "picture", "generated")
    assert client_media.send_image(_png(300, 300), "coffee near you", "nearby", force=True)
    assert len(sent) == 2 and sent[1][0]["source"] == "nearby"


def test_camera_request_false_when_streamer_could_not_schedule(monkeypatch, tmp_path):
    monkeypatch.setenv("VOICE_CAMERA_FRAME", str(tmp_path / "c.jpg"))
    client_media.register_broadcast(lambda msgs: False)
    t0 = time.time()
    assert client_media.request_camera_frame("look", 5) is False
    assert time.time() - t0 < 1


# ---- media_ready (songs, short videos, GIFs) ----------------------------------------------------

_URL = "http://10.0.0.5:3998/api/view?lane=rig&filename=a.mp3&subfolder=&type=output&dl=1"


def _hello(client_id, device_id, kind, name="Dev"):
    assert client_hello.update(client_id, {"type": "client_hello", "v": 1, "device_id": device_id, "name": name,
                                           "kind": kind, "screen": None, "images": False, "camera": "none"})


def test_media_ready_frame_shape_and_phone_only_targeting():
    sent = []
    client_media.register_targeted(lambda ids, frames: sent.append((ids, frames)) or True)
    _hello(1, "phone01", "phone")
    _hello(2, "watch01", "wearable")
    _hello(3, "desk001", "desk_display")
    assert client_media.send_media_ready("song", _URL, "x" * 120, job="j" * 80) is True
    assert len(sent) == 1
    ids, frames = sent[0]
    assert ids == ["phone01"]  # not the wearable, not the desk display
    (frame,) = frames
    assert set(frame) == {"type", "v", "id", "job", "kind", "mime", "caption", "url"}
    assert frame["type"] == "media_ready" and frame["v"] == 1 and frame["kind"] == "song" and frame["mime"] == "audio/mpeg"
    import re
    assert re.fullmatch(r"[0-9a-f]{12}", frame["id"])
    assert frame["job"] == "j" * 64 and frame["caption"] == "x" * 80 and frame["url"] == _URL


@pytest.mark.parametrize("kind,mime", [("song", "audio/mpeg"), ("video", "video/mp4"), ("gif", "image/gif")])
def test_media_ready_mime_per_kind_and_fresh_ids(kind, mime):
    sent = []
    client_media.register_targeted(lambda ids, frames: sent.append(frames[0]) or True)
    _hello(1, "phone01", "phone")
    client_media.send_media_ready(kind, _URL, "c")
    client_media.send_media_ready(kind, _URL, "c")
    assert [f["mime"] for f in sent] == [mime, mime] and sent[0]["id"] != sent[1]["id"]


def test_media_ready_refuses_unknown_kind_and_bad_url_and_holds_nothing():
    client_media.register_targeted(lambda ids, frames: True)
    assert client_media.send_media_ready("picture", _URL, "c") is False
    assert client_media.send_media_ready("song", "", "c") is False
    assert client_media.send_media_ready("song", "http://10.0.0.5:3998/" + "a" * 1100, "c") is False
    assert client_media._held_media == []


def test_media_ready_with_no_phone_is_held_and_replayed_on_phone_hello_only():
    sent = []
    client_media.register_targeted(lambda ids, frames: sent.append((ids, frames)) or True)
    _hello(2, "watch01", "wearable")
    assert client_media.send_media_ready("gif", _URL, "cat") is True  # held, no phone connected
    assert sent == []
    held_id = client_media._held_media[0][0]["id"]
    client_media.client_connected("watch01", 2)  # a wearable hello gets nothing
    assert sent == []
    _hello(5, "phone01", "phone", "phone app")
    client_media.client_connected("phone01", 5)
    assert [(ids, [f["id"] for f in frames]) for ids, frames in sent] == [(["phone01"], [held_id])]
    client_media.client_connected("phone01", 5)  # replayed again on every hello; the app ignores a duplicate id
    assert len(sent) == 2


def test_media_ready_held_frames_expire_and_are_capped():
    sent = []
    client_media.register_targeted(lambda ids, frames: sent.append(frames[0]) or True)
    client_media.send_media_ready("song", _URL, "old")
    frame, _exp = client_media._held_media[0]
    client_media._held_media[0] = (frame, time.time() - 1)  # past its 24 h
    _hello(5, "phone01", "phone")
    client_media.client_connected("phone01", 5)
    assert sent == []
    for i in range(25):
        client_media.send_media_ready("video", _URL, "n%d" % i)
    assert len(client_media._held_media) == 20
    assert client_media._held_media[0][0]["caption"] == "n5" and client_media._held_media[-1][0]["caption"] == "n24"
    exp = client_media._held_media[-1][1] - time.time()
    assert 23.9 * 3600 < exp <= 24 * 3600


def test_media_ready_is_held_even_when_the_live_send_fails():
    client_media.register_targeted(lambda ids, frames: False)
    _hello(1, "phone01", "phone")
    assert client_media.send_media_ready("song", _URL, "c") is True
    assert len(client_media._held_media) == 1
