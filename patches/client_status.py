"""Per-device status reported by clients: battery level and charging state.

A client device (a wearable, a tablet, anything) may send
``{"type":"client_status", "device":"Watch", "battery_pct":63,
"charging":false, "external_power":false}`` text frames over the existing
WebSocket. :func:`update` keeps the last report per device name, merging
partial reports onto the previous one; :func:`describe` turns the lot into a
short spoken-friendly string for the ``get_device_battery`` voice tool.

The device name arrives at runtime in the frame; nothing here knows any
particular device.

Dependency-free like ``phone_context.py``: no ``speech_to_speech`` import, so
this module and its tests import standalone.

Lifetime: while a socket stays open its last report stands. After
:func:`disconnected` the entry is kept for an hour (spoken as "not connected
now") and then dropped. At most :data:`_MAX_DEVICES` devices are kept, the
oldest report dropped first.

``VOICE_CLIENT_STATUS=off`` (case-insensitive) disables the feature:
:func:`update` becomes a no-op and :func:`describe` reports nothing known.
"""

from __future__ import annotations

import logging
import os
import time
from collections import OrderedDict
from threading import Lock
from typing import Any

logger = logging.getLogger(__name__)

_MAX_DEVICES = 8
_GONE_KEEP_S = 3600.0
_WEB_CLIENT_MAX_AGE_S = 1800.0
_NONE_SENTENCE = "None of your devices has reported a battery level."
_NO_PHONE_SENTENCE = "No phone is connected."

_lock = Lock()
_state: OrderedDict[str, dict[str, Any]] = OrderedDict()
_last_input: int | None = None


def _enabled() -> bool:
    """Read VOICE_CLIENT_STATUS fresh on every call, so a runtime toggle (and
    tests) work without a module reload."""
    return os.environ.get("VOICE_CLIENT_STATUS", "").strip().lower() != "off"


def _is_number(value: Any) -> bool:
    # bool is an int subclass; exclude it so {"battery_pct": true} is refused.
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _clean_device(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    name = value.strip()
    if not 1 <= len(name) <= 32 or not name.isprintable():
        return None
    return name


def update(client_id: int, data: dict) -> bool:
    """Validate and store a status report for ``data["device"]``, merged onto
    that device's previous report. Optional fields that fail validation are
    dropped and logged. Returns False (nothing stored) for a non-dict, a
    missing or invalid device, or a report with no valid field. No-op when
    VOICE_CLIENT_STATUS=off.
    """
    if not _enabled() or not isinstance(data, dict):
        return False
    device = _clean_device(data.get("device"))
    if device is None:
        return False
    fields: dict[str, Any] = {}
    if "battery_pct" in data:
        pct = data["battery_pct"]
        if pct is None or (_is_number(pct) and 0 <= pct <= 100):
            fields["battery_pct"] = pct
        else:
            logger.debug("client_status.update: rejected battery_pct=%r", pct)
    for key in ("charging", "external_power"):
        if key in data:
            if isinstance(data[key], bool):
                fields[key] = data[key]
            else:
                logger.debug("client_status.update: rejected %s=%r", key, data[key])
    if not fields:
        return False
    with _lock:
        entry = dict(_state.get(device, {}))
        entry.update(fields)
        entry["client_id"] = client_id
        entry["ts"] = time.time()
        entry["gone_at"] = None
        _state[device] = entry
        _state.move_to_end(device)
        while len(_state) > _MAX_DEVICES:
            _state.popitem(last=False)
    return True


def note_input(client_id: int) -> None:
    """Record which client's audio or push-to-talk press came last."""
    global _last_input
    with _lock:
        _last_input = client_id


def disconnected(client_id: int) -> None:
    """Mark every device last reported by ``client_id`` as no longer connected."""
    now = time.time()
    with _lock:
        for entry in _state.values():
            if entry["client_id"] == client_id and entry["gone_at"] is None:
                entry["gone_at"] = now


def _power_suffix(entry: dict[str, Any]) -> str:
    if entry.get("charging") is True:
        return ", charging"
    if entry.get("external_power") is True:
        return ", plugged in"
    if entry.get("charging") is False or entry.get("external_power") is False:
        return ", on battery"
    return ""


def describe() -> str:
    """Spoken-friendly summary of every known device, plus the web client's
    battery when fresh. A sentence saying nothing is known when empty."""
    if not _enabled():
        return _NONE_SENTENCE
    now = time.time()
    clauses: list[str] = []
    with _lock:
        for device in [d for d, e in _state.items() if e["gone_at"] is not None and now - e["gone_at"] > _GONE_KEEP_S]:
            del _state[device]
        last_input = _last_input
        entries = [(d, dict(e)) for d, e in _state.items()]
    try:
        from . import client_hello
        origin = client_hello.origin_for_turn()
        origin_client = origin.get("client_id") if origin else None
    except Exception:
        origin_client = None
    for device, entry in entries:
        pct = entry.get("battery_pct")
        if _is_number(pct):
            text = f"{device}: {round(pct)} percent"
        else:
            text = f"{device}: battery level unknown"
        text += _power_suffix(entry)
        gone_at = entry["gone_at"]
        if gone_at is None:
            if entry["client_id"] == (origin_client if origin_client is not None else last_input):
                text += "; you are talking through it"
        else:
            text += f"; last heard {max(0, int((now - gone_at) // 60))} minutes ago, not connected now"
        clauses.append(text)
    web = _web_client_clause()
    if web:
        clauses.append(web)
    if not clauses:
        return _NONE_SENTENCE
    phone = bool(web)
    if not phone:
        try:
            from . import client_hello
            phone = "phone" in client_hello.connected_kinds()
        except Exception:
            phone = True  # cannot tell: do not claim there is none
    return (". ".join(clauses) if phone else _NO_PHONE_SENTENCE + " " + ". ".join(clauses))


def _web_client_clause() -> str | None:
    try:
        from speech_to_speech import phone_context
    except ImportError:
        return None
    snap = phone_context.snapshot()
    if not snap or not _is_number(snap.get("battery_pct")) or snap.get("age_s", 1e9) >= _WEB_CLIENT_MAX_AGE_S:
        return None
    text = f"The device running the web app: {round(snap['battery_pct'])} percent"
    if snap.get("charging") is True:
        text += ", charging"
    return text
