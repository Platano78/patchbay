"""Tests for the look drop-in's camera-request path. No network: the vision call is stubbed.

    python3 -m pytest examples/tools/test_look.py -q
"""
from __future__ import annotations

import os
import sys
import time
import types

import pytest

from examples.tools import look


@pytest.fixture
def frame(tmp_path, monkeypatch):
    p = tmp_path / "frame.jpg"
    monkeypatch.setattr(look, "_FRAME_PATH", str(p))
    monkeypatch.setattr(look, "_vision", lambda prompt, b64, response_format=None: "a red mug")
    return p


def _fake_media(monkeypatch, on_request):
    calls = []
    mod = types.ModuleType("speech_to_speech.client_media")

    def request_camera_frame(reason, timeout_s):
        calls.append((reason, timeout_s))
        return on_request()

    mod.request_camera_frame = request_camera_frame
    pkg = types.ModuleType("speech_to_speech")
    pkg.client_media = mod
    monkeypatch.setitem(sys.modules, "speech_to_speech", pkg)
    monkeypatch.setitem(sys.modules, "speech_to_speech.client_media", mod)
    return calls


def test_fresh_frame_does_not_ask_a_client(frame, monkeypatch):
    frame.write_bytes(b"jpeg")
    calls = _fake_media(monkeypatch, lambda: False)
    assert look.run("what is this") == "a red mug"
    assert calls == []


def test_no_frame_asks_then_uses_the_frame_that_arrives(frame, monkeypatch):
    monkeypatch.setenv("VOICE_ASSISTANT_NAME", "Buddy")
    monkeypatch.setattr(look, "_ASSISTANT_NAME", "Buddy")
    calls = _fake_media(monkeypatch, lambda: frame.write_bytes(b"jpeg") and True)
    assert look.run("what is this") == "a red mug"
    assert calls == [("Buddy wants to look", 20.0)]


def test_stale_frame_asks_and_still_stale_gives_calm_answer(frame, monkeypatch):
    frame.write_bytes(b"jpeg")
    old = time.time() - 600
    os.utime(frame, (old, old))
    calls = _fake_media(monkeypatch, lambda: False)
    out = look.run("what is this")
    assert len(calls) == 1 and "can't see" in out and "stale" in out


def test_no_frame_and_no_answer_is_calm(frame, monkeypatch):
    _fake_media(monkeypatch, lambda: False)
    assert "can't see" in look.run("what is this")


def test_no_client_media_module_degrades_calmly(frame, monkeypatch):
    monkeypatch.setitem(sys.modules, "speech_to_speech.client_media", None)
    assert "can't see" in look.run("what is this")
