"""Ambient phone context: browser-supplied location/timezone/battery state.

Motivation: the model spun 14 tool rounds trying to guess the user's
location for an air-quality question. The webclient (shipped separately)
sends opt-in ``{"type":"phone_context", "lat":.., "lon":.., "accuracy":..,
"tz":.., "battery_pct":.., "charging":..}`` text frames over the existing
WebSocket; :func:`update` stores the last-known values here, keyed by
nothing but the process (single in-flight session, same as the rest of this
patch pack). :func:`location` gives tools (``get_weather``) a fallback when
the user doesn't name a place; :func:`apply_ambient` appends a one-line
ambient-context sentence to the LLM request, mirroring
``voice_rules.apply_system_rules``'s copy-don't-mutate, append-to-system-
message contract.

Dependency-light like ``voice_rules.py``/``think_filter.py``: no
``speech_to_speech`` import, so this module (and its tests) is importable
standalone. ``requests`` is imported lazily inside the reverse-geocode
helper only -- the only network call this module makes -- keeping module
import itself free of non-stdlib dependencies.

Thread-safe: the WebSocket thread writes via :func:`update`, the LLM thread
reads via :func:`location`/:func:`snapshot`/:func:`apply_ambient`. Two
independent ``threading.Lock``s: ``_lock`` guards the state dict, and
``_geocode_lock`` guards the geocode cache and its in-flight set (also touched
by the background geocode worker). They are never held at the same time.

Nothing on the LLM request path blocks on the network: :func:`apply_ambient`
resolves a place name through :func:`_place_nonblocking`, which answers from
cache or returns coarse coordinates and schedules the lookup in the
background.

``VOICE_PHONE_CONTEXT=off`` (case-insensitive) disables the whole feature:
:func:`update` becomes a no-op and every reader returns ``None``.
"""

from __future__ import annotations

import logging
import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from threading import Lock
from typing import Any, Callable

logger = logging.getLogger(__name__)

_DEFAULT_LOCATION_MAX_AGE_S = 1800.0
_GEOCODE_TIMEOUT_S = 3.0
_GEOCODE_URL = "https://nominatim.openstreetmap.org/reverse"

_lock = Lock()
_state: dict[str, Any] | None = None
_client_states: dict[Any, dict[str, Any]] = {}
_client_closed_at: dict[Any, float] = {}
_PLACES_DISCONNECT_GRACE_S = 600.0


def _prune_client_states_locked(now: float) -> None:
    """Drop sender fixes whose disconnect grace period has elapsed."""
    expired = [client_id for client_id, closed_at in _client_closed_at.items()
               if now - closed_at > _PLACES_DISCONNECT_GRACE_S]
    for client_id in expired:
        _client_closed_at.pop(client_id, None)
        _client_states.pop(client_id, None)

# Geocode state, guarded by its own lock (never `_lock`, which guards `_state`
# and is taken on the read path). Bounded because the cache key is coords
# rounded to 3 decimals (~111m), so a phone carried around a city mints new
# keys indefinitely; unbounded, this grew for the life of the process.
_GEOCODE_CACHE_MAX = 256
_geocode_lock = Lock()
_geocode_cache: OrderedDict[tuple[float, float], str] = OrderedDict()
_geocode_inflight: set[tuple[float, float]] = set()
_geocode_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="geocode")


def _enabled() -> bool:
    """Read VOICE_PHONE_CONTEXT fresh on every call (cheap; keeps a runtime
    toggle -- and tests -- working without a module reload)."""
    return os.environ.get("VOICE_PHONE_CONTEXT", "").strip().lower() != "off"


def _is_number(value: Any) -> bool:
    # bool is a subclass of int in Python -- exclude it explicitly so
    # {"lat": true} doesn't slip through a numeric-range check.
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _valid_lat(value: Any) -> bool:
    return _is_number(value) and -90 <= value <= 90


def _valid_lon(value: Any) -> bool:
    return _is_number(value) and -180 <= value <= 180


def _valid_accuracy(value: Any) -> bool:
    return _is_number(value) and value > 0


def _valid_tz(value: Any) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 64


def _valid_battery_pct(value: Any) -> bool:
    return _is_number(value) and 0 <= value <= 100


def _valid_charging(value: Any) -> bool:
    return isinstance(value, bool)


_VALIDATORS: dict[str, Callable[[Any], bool]] = {
    "lat": _valid_lat,
    "lon": _valid_lon,
    "accuracy": _valid_accuracy,
    "tz": _valid_tz,
    "battery_pct": _valid_battery_pct,
    "charging": _valid_charging,
}


def update(data: dict, client_id: Any = None) -> bool:
    """Validate and store a phone-context update, merged onto whatever was
    already known (a partial update -- e.g. battery-only -- keeps the rest
    of the last-known state). Each field is independently optional; an
    invalid individual field is dropped and logged rather than rejecting
    the whole update. Rejects (no-op, returns False) a non-dict payload or
    one where nothing valid came through. Returns whether anything was
    stored. No-op when VOICE_PHONE_CONTEXT=off.
    """
    if not _enabled():
        return False
    if not isinstance(data, dict):
        return False
    validated: dict[str, Any] = {}
    for key, validator in _VALIDATORS.items():
        if key not in data:
            continue
        value = data[key]
        if validator(value):
            validated[key] = value
        else:
            logger.debug("phone_context.update: rejected field %r=%r", key, value)
    if not validated:
        return False
    global _state
    with _lock:
        merged = dict(_state) if _state else {}
        merged.update(validated)
        merged["ts"] = time.time()
        _state = merged
        _prune_client_states_locked(merged["ts"])
        if client_id is not None:
            per_client = dict(_client_states.get(client_id) or {})
            per_client.update(validated)
            per_client["ts"] = merged["ts"]
            _client_states[client_id] = per_client
            _client_closed_at.pop(client_id, None)
    return True


def note_client_closed(client_id: Any) -> None:
    """Start the short places-only grace period for a disconnected sender."""
    if client_id is None:
        return
    with _lock:
        _prune_client_states_locked(time.time())
        if client_id in _client_states:
            _client_closed_at[client_id] = time.time()


def fix_for_places() -> tuple[float, float] | None:
    """Return the newest phone fix whose sender is connected or within the
    ten-minute disconnect grace. Legacy direct updates have the same grace
    from their update timestamp. This deliberately does not change
    :func:`location`, which remains a process-wide 30-minute ambient/weather
    value.
    """
    if not _enabled():
        return None
    state = state_for_places()
    if state is None:
        return None
    return (state["lat"], state["lon"])


def state_for_places(origin_client_id: Any = None) -> dict[str, Any] | None:
    """Return the eligible sender's full state for nearby answer wording."""
    if not _enabled():
        return None
    now = time.time()
    with _lock:
        _prune_client_states_locked(now)
        candidates = []
        for sender_id, state in _client_states.items():
            closed_at = _client_closed_at.get(sender_id)
            if closed_at is None or now - closed_at <= _PLACES_DISCONNECT_GRACE_S:
                candidates.append({**state, "client_id": sender_id})
        if _state is not None and now - _state.get("ts", now) <= _PLACES_DISCONNECT_GRACE_S and not _client_states:
            candidates.append({**_state, "client_id": "legacy"})
        elif _state is not None and _state.get("ts", 0) > max(
            (s.get("ts", 0) for s in _client_states.values()), default=0
        ):
            # Updates that omit client_id remain compatible and count for ten
            # minutes, but cannot outlive a newer client-scoped fix.
            if now - _state.get("ts", now) <= _PLACES_DISCONNECT_GRACE_S:
                candidates.append({**_state, "client_id": "legacy"})
        if not candidates:
            return None
        if origin_client_id is not None:
            own = next((item for item in candidates if item.get("client_id") == origin_client_id), None)
            if own is not None:
                return dict(own)
        state = max(candidates, key=lambda item: item.get("ts", 0))
        lat, lon = state.get("lat"), state.get("lon")
        if lat is None or lon is None:
            return None
        return dict(state)


def _get_state() -> dict[str, Any] | None:
    with _lock:
        return dict(_state) if _state is not None else None


def location(max_age_s: float = _DEFAULT_LOCATION_MAX_AGE_S) -> tuple[float, float] | None:
    """Return the last-known (lat, lon), or None if disabled, never set, or
    older than ``max_age_s``."""
    if not _enabled():
        return None
    state = _get_state()
    if state is None:
        return None
    lat, lon, ts = state.get("lat"), state.get("lon"), state.get("ts")
    if lat is None or lon is None or ts is None:
        return None
    if time.time() - ts > max_age_s:
        return None
    return (lat, lon)


def snapshot() -> dict[str, Any] | None:
    """Return a copy of the full last-known state (plus ``age_s``), or None
    if disabled or never set. For future tools/UI use."""
    if not _enabled():
        return None
    state = _get_state()
    if state is None:
        return None
    state["age_s"] = time.time() - state.get("ts", time.time())
    return state


def _place_from_geocode_payload(payload: Any) -> str | None:
    """Extract a short, spoken-friendly place name from a Nominatim jsonv2
    reverse-geocode response. None on any unexpected shape."""
    if not isinstance(payload, dict):
        return None
    address = payload.get("address") or {}
    locality = (
        address.get("city") or address.get("town") or address.get("village") or address.get("hamlet") or address.get("county")
    )
    parts = [p for p in (locality, address.get("state"), address.get("country")) if p]
    if parts:
        return ", ".join(parts[:2])
    display_name = payload.get("display_name")
    if isinstance(display_name, str) and display_name.strip():
        return display_name.split(",")[0].strip()
    return None


def _reverse_geocode(lat: float, lon: float) -> str:
    """Reverse-geocode (lat, lon) to a short place name via Nominatim,
    cached in-module keyed by coords rounded to 3 decimals. Fails soft to
    'latitude X, longitude Y' on any network/parse error -- never raises.
    """
    key = (round(lat, 3), round(lon, 3))
    fallback = f"latitude {lat:.3f}, longitude {lon:.3f}"
    db_path = os.environ.get("VOICE_PLACES_DB", "").strip()
    if db_path:
        try:
            from . import places
            place = places.locality_near(lat, lon)
            if place:
                with _geocode_lock:
                    _geocode_cache[key] = place
                    _geocode_cache.move_to_end(key)
                    while len(_geocode_cache) > _GEOCODE_CACHE_MAX:
                        _geocode_cache.popitem(last=False)
                return place
        except Exception as e:
            logger.debug("phone_context: local reverse geocode failed: %r", e)
        return fallback
    with _geocode_lock:
        if key in _geocode_cache:
            _geocode_cache.move_to_end(key)
            return _geocode_cache[key]
    if os.environ.get("VOICE_NOMINATIM_FALLBACK", "").strip().lower() != "on":
        return fallback
    place = None
    try:
        import requests

        resp = requests.get(
            _GEOCODE_URL,
            params={"format": "jsonv2", "lat": key[0], "lon": key[1]},
            headers={"User-Agent": "patchbay"},
            timeout=_GEOCODE_TIMEOUT_S,
        )
        resp.raise_for_status()
        place = _place_from_geocode_payload(resp.json())
    except Exception as e:
        logger.debug("phone_context: reverse geocode failed: %r", e)
    # Cache successes ONLY. Caching the fallback would latch a transient
    # network blip into a permanent answer for this location -- it has no TTL,
    # so that grid cell would read as bare coordinates for the life of the
    # process and never retry. The fallback string is free to recompute.
    if not place:
        return fallback
    with _geocode_lock:
        _geocode_cache[key] = place
        _geocode_cache.move_to_end(key)
        while len(_geocode_cache) > _GEOCODE_CACHE_MAX:
            _geocode_cache.popitem(last=False)
    return place


def _place_nonblocking(lat: float, lon: float) -> str:
    """Place name for (lat, lon) WITHOUT ever touching the network.

    This is what the LLM request path calls. ``apply_ambient`` runs inside
    ``_serialize`` on every single turn, so a blocking lookup here put a
    multi-second Nominatim round trip in front of the model on any cache miss
    -- which a moving phone produces constantly, since the key is coords
    rounded to ~111m.

    A miss returns coarse coordinates immediately and schedules the real
    lookup in the background, so the first mention of a new place is
    "latitude 30.267, longitude -97.743" and a later turn says "Austin,
    Texas". Never raises, never waits.
    """
    key = (round(lat, 3), round(lon, 3))
    if os.environ.get("VOICE_PLACES_DB", "").strip():
        try:
            from . import places
            local = places.locality_near(lat, lon)
            if local:
                return local
        except Exception as e:
            logger.debug("phone_context: local reverse geocode failed: %r", e)
    schedule = False
    with _geocode_lock:
        if key in _geocode_cache:
            _geocode_cache.move_to_end(key)
            return _geocode_cache[key]
        if key not in _geocode_inflight:
            _geocode_inflight.add(key)
            schedule = True

    if schedule:
        def _refresh() -> None:
            try:
                _reverse_geocode(lat, lon)
            except Exception as e:  # _reverse_geocode already fails soft; belt and braces
                logger.debug("phone_context: background geocode failed: %r", e)
            finally:
                with _geocode_lock:
                    _geocode_inflight.discard(key)

        try:
            _geocode_pool.submit(_refresh)
        except Exception as e:
            # A failed submit must not leave the key stuck in-flight, or this
            # location would never be looked up again.
            with _geocode_lock:
                _geocode_inflight.discard(key)
            logger.debug("phone_context: could not schedule geocode: %r", e)

    return f"latitude {lat:.3f}, longitude {lon:.3f}"


def _local_time_str(tz_name: str | None) -> str | None:
    """HH:MM in ``tz_name``, or None if unset/invalid (unknown zoneinfo
    key) -- ambient_line omits the time clause entirely in that case."""
    if not tz_name:
        return None
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo(tz_name)).strftime("%H:%M")
    except Exception:
        return None


def ambient_line(allow_location: bool = True) -> str | None:
    """One-line ambient context for the LLM request, or None when disabled
    or there's no fresh-enough location."""
    if not _enabled():
        return None
    state = _get_state() or {}
    time_str = _local_time_str(state.get("tz"))
    if not allow_location:
        if time_str:
            return f"The user's local time is {time_str} ({state['tz']})."
        return None
    loc = location()
    if loc is None:
        return None
    lat, lon = loc
    place = _place_nonblocking(lat, lon)
    if time_str:
        return f"The user's approximate location is {place}; their local time is {time_str} ({state['tz']})."
    return f"The user's approximate location is {place}."


def apply_ambient(messages: list[dict[str, Any]], allow_location: bool = True) -> list[dict[str, Any]]:
    """Append (or merge into) the system message a line built from
    :func:`ambient_line`. Mirrors ``voice_rules.apply_system_rules``: never
    mutates the input list/dicts, returns ``messages`` unchanged (same
    object) when there's nothing to add.

    Assumes ``messages`` is a FRESH per-request serialization (as
    ``_serialize`` guarantees) — it detects its own current line but does
    not hunt for stale ambient lines from earlier calls, so feeding it an
    already-ambient-stamped list after the location changed would keep
    both lines. Do not persist its output back into chat history."""
    line = ambient_line(allow_location)
    if not line:
        return messages

    system_index = next((i for i, m in enumerate(messages) if m.get("role") == "system"), None)

    if system_index is None:
        return [{"role": "system", "content": line}, *messages]

    system_message = messages[system_index]
    content = system_message.get("content")

    if isinstance(content, str):
        if line in content:
            return messages
        new_content: Any = content + "\n\n" + line
    elif isinstance(content, list):
        if any(isinstance(part, dict) and line in (part.get("text") or "") for part in content):
            return messages
        new_content = [*content, {"type": "text", "text": "\n\n" + line}]
    else:
        new_content = line

    new_messages = list(messages)
    new_messages[system_index] = {**system_message, "content": new_content}
    return new_messages
