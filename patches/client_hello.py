"""In-memory client capabilities and per-turn origin selection.

This module has no framework dependencies so client identity and routing rules
can be tested without starting the speech pipeline.
"""
from __future__ import annotations

import math
import os
import re
import struct
import threading
import time
from collections import OrderedDict, deque
from typing import Any

_lock = threading.RLock()
_clients: OrderedDict[int, dict[str, Any]] = OrderedDict()
_MAX_DEVICES = 16
_KEEP_S = 600.0
_VOICE_WINDOW_S = 20.0
_VOICE_FLOOR = 500
_PTT_RECENT_S = 10.0
_TURN_IDLE_S = 30.0
_latch: int | None = None
_last_voiced_at = 0.0
_turn_active = False
_turn_touched_at = 0.0


def _enabled() -> bool:
    return os.environ.get("VOICE_CLIENT_HELLO", "on").strip().lower() != "off"


def _clean_hello(msg: dict) -> dict[str, Any] | None:
    version = msg.get("v")
    if not isinstance(version, int) or isinstance(version, bool):
        return None
    device_id, name = msg.get("device_id"), msg.get("name")
    if not isinstance(device_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{6,40}", device_id):
        return None
    if (not isinstance(name, str) or not 1 <= len(name) <= 24
            or not re.fullmatch(r"[A-Za-z0-9 _' .-]+", name)):
        return None
    kind = msg.get("kind")
    if not isinstance(kind, str) or kind not in {"wearable", "desk_display", "phone", "browser", "other"}:
        kind = "other"
    screen = msg.get("screen")
    if screen is not None:
        if not isinstance(screen, dict):
            return None
        else:
            w, h = screen.get("w"), screen.get("h")
            if (not isinstance(w, int) or isinstance(w, bool) or not 1 <= w <= 8192
                    or not isinstance(h, int) or isinstance(h, bool) or not 1 <= h <= 8192
                    or not isinstance(screen.get("round", False), bool)):
                return None
            screen = {"w": w, "h": h, "round": screen.get("round", False)}
    camera = msg.get("camera", "none")
    if not isinstance(camera, str) or camera not in {"none", "own"}:
        camera = "none"
    relay = msg.get("relay") if isinstance(msg.get("relay"), dict) else None
    if relay:
        relay = {"by": "phone", "camera": relay.get("camera") is True,
                 "context": "on_the_go" if relay.get("context") == "on_the_go" else "unknown"}
    context = msg.get("context", "unknown")
    if not isinstance(context, str) or context not in {"home", "on_the_go", "unknown"}:
        context = "unknown"
    input_modes = msg.get("input", [])
    if not isinstance(input_modes, list):
        input_modes = []
    input_modes = [mode for mode in input_modes if isinstance(mode, str) and mode in {"ptt", "wake_word", "open_mic"}]
    if "images" in msg and not isinstance(msg["images"], bool):
        return None
    if "speaker" in msg and not isinstance(msg["speaker"], bool):
        return None
    if "mic" in msg and not isinstance(msg["mic"], bool):
        return None
    if "mirror" in msg and not isinstance(msg["mirror"], bool):
        return None
    return {
        "device_id": device_id, "name": name, "kind": kind, "screen": screen,
        "images": msg.get("images") is True, "camera": camera,
        "speaker": msg.get("speaker") is True, "mic": msg.get("mic") is True,
        "input": input_modes, "context": context, "mirror": msg.get("mirror") is True,
        "relay": relay,
    }


def _prune_locked(now: float) -> None:
    for client_id in [cid for cid, item in _clients.items()
                      if item.get("closed_at") and now - item["closed_at"] > _KEEP_S]:
        _clients.pop(client_id, None)


def update(client_id: int, msg: dict) -> bool:
    """Validate a client_hello; a valid re-send replaces this socket's fields."""
    global _latch
    if not _enabled() or not isinstance(msg, dict) or msg.get("type") != "client_hello":
        return False
    clean = _clean_hello(msg)
    if clean is None:
        return False
    with _lock:
        _prune_locked(time.time())
        # Reconnects reuse the stable device ID. Discard its older closed
        # socket record; jobs keep their own origin snapshot by device ID.
        for old_id, old in list(_clients.items()):
            if old.get("device_id") == clean["device_id"] and old.get("closed_at"):
                _clients.pop(old_id, None)
        known_devices = list(dict.fromkeys(item["device_id"] for item in _clients.values()))
        if clean["device_id"] not in known_devices and len(known_devices) >= _MAX_DEVICES:
            oldest = known_devices[0]
            for old_id, old in list(_clients.items()):
                if old.get("device_id") == oldest:
                    _clients.pop(old_id, None)
                    if _latch == old_id:
                        _latch = None
        prior = _clients.get(client_id, {})
        clean.update({k: prior[k] for k in ("ptt_down_at", "ptt_up_at", "voiced", "closed_at") if k in prior})
        clean["client_id"] = client_id
        clean["seen_at"] = time.time()
        clean.pop("closed_at", None)
        _clients[client_id] = clean
        _clients.move_to_end(client_id)
    return True


def closed(client_id: int) -> None:
    global _latch, _turn_active
    with _lock:
        item = _clients.get(client_id)
        if item is not None:
            item["closed_at"] = time.time()
        if _latch == client_id:
            _latch = None
            _turn_active = False


def note_ptt(client_id: int, state: str) -> None:
    global _latch, _turn_active, _turn_touched_at
    if state not in {"down", "up"}:
        return
    with _lock:
        now = time.monotonic()
        if state == "down":
            item = _clients.get(client_id)
            if item is not None and not item.get("closed_at"):
                item["ptt_down_at"] = now
                item.pop("ptt_up_at", None)
            _latch = client_id if item is not None and not item.get("closed_at") else None
            _turn_active = True
            _turn_touched_at = now
        else:
            item = _clients.get(client_id)
            if item is not None:
                item.pop("ptt_down_at", None)
                item["ptt_up_at"] = now
            if _turn_active:
                _turn_touched_at = now


def _rms(chunk: bytes) -> float:
    count = len(chunk) // 2
    if count == 0:
        return 0.0
    values = struct.unpack("<" + "h" * count, chunk[:count * 2])
    return math.sqrt(sum(value * value for value in values) / count)


def note_audio(client_id: int, chunk: bytes) -> bool:
    global _latch, _last_voiced_at, _turn_active, _turn_touched_at
    try:
        voiced = _rms(bytes(chunk)) >= _VOICE_FLOOR
    except (TypeError, ValueError, struct.error):
        return False
    if not voiced:
        return False
    now = time.monotonic()
    with _lock:
        item = _clients.get(client_id)
        # Speech starts a fresh origin after an utterance-sized quiet gap.
        # Unknown/legacy sockets deliberately latch None to preserve broadcast
        # routing and the unrestricted legacy tool set for that turn.
        if not _turn_active or now - _turn_touched_at >= _TURN_IDLE_S or now - _last_voiced_at >= 1.0:
            _latch = client_id if item is not None and not item.get("closed_at") else None
            _turn_active = True
        _last_voiced_at = now
        _turn_touched_at = now
        if item is not None and not item.get("closed_at"):
            samples = item.setdefault("voiced", deque())
            samples.append((now, len(chunk) / 32.0))  # 16 kHz, int16: 32 bytes/ms
            while samples and now - samples[0][0] > _VOICE_WINDOW_S:
                samples.popleft()
    return True


def _winner_locked(now: float) -> int | None:
    held = [(item.get("ptt_down_at", 0), cid) for cid, item in _clients.items()
            if item.get("ptt_down_at") is not None]
    if held:
        return max(held)[1]
    recent = [(item.get("ptt_up_at", 0), cid) for cid, item in _clients.items()
              if now - item.get("ptt_up_at", -1e9) <= _PTT_RECENT_S]
    if recent:
        return max(recent)[1]
    scores = []
    for cid, item in _clients.items():
        samples = item.get("voiced", ())
        live = [(ts, ms) for ts, ms in samples if now - ts <= _VOICE_WINDOW_S]
        if live:
            scores.append((sum(ms for _, ms in live), live[-1][0], cid))
    return max(scores)[2] if scores else None


def origin_for_turn() -> dict[str, Any] | None:
    """Return the latched hello for the current turn, or None for old clients."""
    global _latch, _turn_active
    if not _enabled():
        return None
    with _lock:
        now = time.monotonic()
        if _turn_active and now - _turn_touched_at > _TURN_IDLE_S:
            _latch = None
            _turn_active = False
        item = _clients.get(_latch) if _latch is not None else None
        return dict(item) if item is not None and not item.get("closed_at") else None


def turn_active() -> bool:
    """A turn is in flight on any client (voiced audio or a PTT press, until its reply ends or
    it goes idle for 30 s), including the silent part while the model thinks or runs a tool."""
    with _lock:
        return _turn_active and time.monotonic() - _turn_touched_at <= _TURN_IDLE_S


def client_snapshot(client_id: int) -> dict[str, Any] | None:
    """Return the current hello for a live socket, for reconnect lineage checks."""
    with _lock:
        item = _clients.get(client_id)
        return dict(item) if item is not None and not item.get("closed_at") else None


def release_turn() -> None:
    """Forget the origin after the current reply has finished."""
    global _latch, _last_voiced_at, _turn_active, _turn_touched_at
    with _lock:
        _latch = None
        _last_voiced_at = 0.0
        _turn_active = False
        _turn_touched_at = 0.0


def device_line(origin: dict[str, Any] | None, allow_context: bool, length: bool = True) -> str:
    if not origin:
        return ""
    kind = origin["kind"]
    phrases = {"wearable": "a small wearable", "desk_display": "a desk display",
               "phone": "a phone", "browser": "a web browser", "other": "a device"}
    screen = origin.get("screen")
    if screen is None:
        screen_text = "no screen, voice only"
    elif screen.get("round") and max(screen["w"], screen["h"]) <= 600:
        screen_text = "small round screen"
    elif max(screen["w"], screen["h"]) <= 600:
        screen_text = "small screen"
    elif screen["w"] / screen["h"] >= 1.6:
        screen_text = "wide screen"
    else:
        screen_text = "screen"
    pictures = "can show pictures" if origin["images"] else "can't show pictures"
    camera = origin["camera"]
    if (origin.get("relay") or {}).get("camera"):
        camera_text = "no camera of its own, but the phone's camera can look"
    elif camera == "own":
        camera_text = "has a camera"
    else:
        camera_text = "no camera"
    effective_context = (origin.get("relay") or {}).get("context") or origin.get("context")
    context_value = {"home": "at home", "on_the_go": "on the go"}.get(effective_context)
    context = f", {context_value}" if allow_context and context_value else ""
    name = str(origin.get("name") or "")
    if (not re.fullmatch(r"[A-Za-z0-9 '-]{1,24}", name)
            or re.search(r"\b(?:ignore|disregard|system|assistant|rules|instructions|prompt)\b", name, re.I)):
        name = ""
    name_text = f"“{name}”, " if name else ""
    # `length=False` when a verbosity lever governs the turn (device_persona): the lever's own
    # line sets the length, and this advice would contradict it.
    advice = (" Keep answers to one or two short sentences." if kind == "wearable" or screen is None
              else " Keep answers brief; a short list of up to five items is fine."
              if kind in {"desk_display", "phone"} else "") if length else ""
    return (f"You're talking through {name_text}{phrases[kind]}: {screen_text}, {pictures}, "
            f"{camera_text}{context}.{advice}")


def effective_context(origin: dict[str, Any] | None) -> str:
    """Where the speaking client says it is: home, on_the_go or unknown.

    A phone relay's declaration outranks the device's own."""
    if not origin:
        return "unknown"
    value = (origin.get("relay") or {}).get("context") or origin.get("context")
    return value if value in {"home", "on_the_go"} else "unknown"


def usable_phone_state(origin: dict[str, Any] | None, state: dict[str, Any] | None,
                       max_age_s: float = 1800.0) -> dict[str, Any] | None:
    """Apply the origin's context to a phone fix for "here"/"local" questions.

    home: the phone fix is ignored (the caller uses the configured home place).
    on_the_go: only a fix younger than ``max_age_s`` counts, and callers must not
    fall back to home. unknown: the fix passes through as before."""
    context = effective_context(origin)
    if context == "home":
        return None
    if context == "on_the_go" and state is not None:
        ts = state.get("ts")
        if not isinstance(ts, (int, float)) or time.time() - ts > max_age_s:
            return None
    return state


def location_note(origin: dict[str, Any] | None, allow_context: bool, phone_shared: bool) -> str:
    """One system note on where the speaking client is. No coordinates or addresses."""
    if not origin or not allow_context:
        return ""
    context = effective_context(origin)
    if context == "unknown":
        return ""
    name = str(origin.get("name") or "")
    if (not re.fullmatch(r"[A-Za-z0-9 '-]{1,24}", name)
            or re.search(r"\b(?:ignore|disregard|system|assistant|rules|instructions|prompt)\b", name, re.I)):
        name = "This device"
    if context == "home":
        return (f"{name} is at home on the home Wi-Fi. For \"here\", \"local\" and \"nearby\" "
                "questions, here means home, whatever any phone location says.")
    via = ", connected through the phone" if (origin.get("relay") or {}).get("by") == "phone" else ""
    if phone_shared:
        where = "here means the phone's location, which is shared"
    else:
        where = ("here means the phone's location, which is not shared; do not assume home. "
                 "Say you don't know where they are and ask for a place")
    return f"{name} is away from home{via}. For \"here\", \"local\" and \"nearby\" questions, {where}."


def tool_allowed(name: str, requires: tuple[str, ...] | list[str]) -> bool:
    origin = origin_for_turn()
    if origin is None:
        return True
    for required in requires:
        if required == "screen" and origin.get("screen") is None:
            return False
        if required == "images" and (not origin.get("images") or origin.get("screen") is None):
            return False
        if required == "camera" and origin.get("camera") != "own" and not (origin.get("relay") or {}).get("camera"):
            return False
    return True


def targets(kind: str, origin: dict[str, Any] | None = None) -> list[str] | None:
    """Stable device IDs for targeted delivery; None preserves legacy broadcast."""
    if kind == "activity":
        return None
    if not _enabled() or os.environ.get("VOICE_MEDIA_ROUTE", "origin").strip().lower() == "all":
        return None
    origin = origin if origin is not None else origin_for_turn()
    if origin is None:
        return None
    with _lock:
        _prune_locked(time.time())
        active = [(cid, item) for cid, item in _clients.items() if not item.get("closed_at")]
        if kind == "camera":
            if origin.get("camera") == "own" or (origin.get("relay") or {}).get("camera"):
                return [origin["device_id"]] if not origin.get("closed_at") else []
            return []
        selected = []
        origin_active = (origin.get("client_id") in _clients
                         and not _clients[origin.get("client_id")].get("closed_at"))
        if origin.get("images") and origin.get("screen") is not None and origin_active:
            selected.append(origin["device_id"])
        else:
            if not origin.get("images") or origin.get("screen") is None:
                selected.extend(item["device_id"] for _cid, item in active
                                if item.get("images") and item["device_id"] not in selected)
        selected.extend(item["device_id"] for _cid, item in active
                        if item.get("mirror") and item["device_id"] not in selected)
        return selected


def mirror_targets() -> list[str]:
    with _lock:
        _prune_locked(time.time())
        return list(dict.fromkeys(item["device_id"] for item in _clients.values()
                                  if item.get("mirror") and not item.get("closed_at")))


def image_devices() -> set[str]:
    """Device ids with a live socket whose hello says images:true and declares a screen."""
    with _lock:
        _prune_locked(time.time())
        return {item["device_id"] for item in _clients.values()
                if not item.get("closed_at") and item.get("images") and item.get("screen") is not None}


def clients_for_devices(device_ids: list[str]) -> list[int]:
    with _lock:
        return [cid for cid, item in _clients.items() if item.get("device_id") in device_ids and not item.get("closed_at")]


def known_devices() -> dict[str, dict[str, Any]]:
    """Name and connection state per device id that said hello since boot (closed sockets are
    kept for the reconnect grace, then pruned)."""
    with _lock:
        _prune_locked(time.time())
        out: dict[str, dict[str, Any]] = {}
        for item in _clients.values():
            seen = out.get(item["device_id"])
            connected = not item.get("closed_at")
            if seen is None or connected:
                out[item["device_id"]] = {"name": item.get("name") or "", "connected": connected}
        return out


def connected_kinds() -> set[str]:
    """The device kinds with a live socket now (closed sockets in their reconnect grace do not count)."""
    with _lock:
        _prune_locked(time.time())
        return {item.get("kind") for item in _clients.values() if not item.get("closed_at")}


def reset_for_tests() -> None:
    global _latch, _last_voiced_at, _turn_active, _turn_touched_at
    with _lock:
        _clients.clear()
        _latch = None
        _last_voiced_at = 0.0
        _turn_active = False
        _turn_touched_at = 0.0
