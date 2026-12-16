"""Device persona tier: a persona, voice, verbosity and speaker map that apply only to the device
that set them, plus that device's own conversation thread.

Keyed by the ``device_id`` a client declares in ``client_hello``. ``BrainControl`` writes entries
(``config_set`` with ``persona_scope: "device"``) and persists them in the persona store; the
pipeline reads them per turn:

- the transcription notifier asks :func:`runtime_config_for_turn` which runtime config the turn
  runs on. A device with an entry gets a per-turn copy carrying its own ``Chat`` and its persona as
  the instructions; everyone else gets the shared config, untouched. Everything downstream (LLM
  write-back, tool outputs, follow-ups) writes through the request's config, so a device's
  character never reads, or writes into, another persona's conversation;
- the LLM serializer asks :func:`verbosity_line_for` for the per-turn length line;
- the LM output processor asks :func:`profile_for_runtime_config` for the turn's voice and speakers.

Dependency-free (stdlib only, no ``speech_to_speech`` import): the caller passes the turn's origin
(``client_hello.origin_for_turn()``) in.
Spec: docs/plans/device-persona-tier_spec.md (maintainer notes, not in the public export).
"""

from __future__ import annotations

import copy
import logging
import re
import threading
import time
from contextlib import contextmanager
from typing import Any

from . import speaker_tags

logger = logging.getLogger(__name__)

VERBOSITY_LEVELS = ("short", "middle", "unhinged")
DEFAULT_DEVICE_VERBOSITY = "middle"
MAX_SPEAKERS = speaker_tags.MAX_SPEAKERS
_VOICE_MAX = 100
_PERSONA_MAX = 8000
_DEVICE_ID_RE = re.compile(r"[A-Za-z0-9_-]{6,40}")
# At most this many device entries (and so threads). Past it, the least recently seen entry
# goes; one seen within RECENT_S goes with a WARNING, since its owner probably still uses it.
MAX_DEVICES = 16
RECENT_S = 30 * 86400

_VERBOSITY_LINES = {
    "short": "Answer in one to three sentences.",
    "middle": "Give a natural conversational answer of a few sentences.",
    "unhinged": (
        "Stay fully in character and answer as long and as wild as the character wants, "
        "but keep every fact and number exact."
    ),
}

_lock = threading.RLock()
_entries: dict[str, dict[str, Any]] = {}
_threads: dict[str, Any] = {}
_global_verbosity = ""
# Speakers of the shared persona (global or brain tier, whichever supplied the effective text).
# Set by BrainControl whenever the persona resolves; read per turn for any turn without a device
# entry. The persona's own voice on those turns is the server's current voice, so no voice here.
_shared_speakers: dict[str, str] = {}


def _control_chars(text: str, allowed: str = "") -> bool:
    return any((ord(ch) < 32 and ch not in allowed) or ord(ch) == 127 for ch in text)


def verbosity_line(level: Any) -> str:
    """The per-turn system line for ``level``; ``""`` for unset or unknown."""
    return _VERBOSITY_LINES.get(level, "") if isinstance(level, str) else ""


def valid_device_id(device_id: Any) -> bool:
    return isinstance(device_id, str) and bool(_DEVICE_ID_RE.fullmatch(device_id))


def validate_voice_id(voice: Any) -> tuple[bool, str]:
    """Shape only: a string of at most 100 characters with no control characters. ``""`` means
    "the server's current voice". Whether the backend knows the id is the caller's check."""
    if not isinstance(voice, str):
        return False, "voice must be text"
    if len(voice) > _VOICE_MAX or _control_chars(voice):
        return False, f"invalid voice id: {voice[:40]!r}"
    return True, ""


def validate_speakers(raw: Any) -> tuple[bool, str, dict[str, str]]:
    """``None``/``{}`` clear the map. Names per :func:`speaker_tags.valid_name`, unique ignoring
    case, at most :data:`MAX_SPEAKERS`; values are voice ids (``""`` = the persona voice)."""
    if raw is None:
        return True, "", {}
    if not isinstance(raw, dict):
        return False, "speakers must be an object of name -> voice id", {}
    if len(raw) > MAX_SPEAKERS:
        return False, f"at most {MAX_SPEAKERS} speakers", {}
    clean: dict[str, str] = {}
    seen: set[str] = set()
    for name, voice in raw.items():
        if not speaker_tags.valid_name(name):
            return False, f"invalid speaker name: {str(name)[:40]!r}", {}
        if name.casefold() in seen:
            return False, f"duplicate speaker name: {name}", {}
        seen.add(name.casefold())
        ok, error = validate_voice_id(voice)
        if not ok:
            return False, f"speaker {name}: {error}", {}
        clean[name] = voice
    return True, "", clean


def sanitize_entry(raw: Any) -> dict[str, Any] | None:
    """Normalise one stored entry, or None if it has no usable persona text. Bad optional fields
    fall back to their defaults instead of costing the entry (fail-safe load, like the rest of
    the persona store)."""
    if not isinstance(raw, dict):
        return None
    text = raw.get("text")
    if not isinstance(text, str) or not text or len(text) > _PERSONA_MAX or _control_chars(text, "\n\r\t"):
        return None
    voice = raw.get("voice", "")
    if not validate_voice_id(voice)[0]:
        voice = ""
    verbosity = raw.get("verbosity")
    if verbosity not in VERBOSITY_LEVELS:
        verbosity = DEFAULT_DEVICE_VERBOSITY
    ok, _, speakers = validate_speakers(raw.get("speakers"))
    clean = {"text": text, "voice": voice, "verbosity": verbosity, "speakers": speakers if ok else {}}
    seen = raw.get("seen")
    if isinstance(seen, (int, float)) and not isinstance(seen, bool) and seen > 0:
        clean["seen"] = float(seen)
    return clean


def instructions_for(entry: dict[str, Any]) -> str:
    """The device persona as the system instructions: its text, plus the speakers line when it
    declares speakers."""
    line = speaker_tags.rule_line(list((entry.get("speakers") or {}).keys()))
    return entry["text"] + ("\n\n" + line if line else "")


# ── store ────────────────────────────────────────────────────────────────


def load(devices: Any, global_verbosity: Any) -> None:
    """Replace the in-memory tier with what the persona store holds (already-parsed JSON)."""
    global _global_verbosity
    with _lock:
        _entries.clear()
        _threads.clear()
        if isinstance(devices, dict):
            for device_id, raw in devices.items():
                entry = sanitize_entry(raw) if valid_device_id(device_id) else None
                if entry is not None:
                    _entries[device_id] = entry
            while len(_entries) > MAX_DEVICES:
                _evict_locked()
        _global_verbosity = global_verbosity if global_verbosity in VERBOSITY_LEVELS else ""


def entries() -> dict[str, dict[str, Any]]:
    """A deep copy of every stored entry, for persisting and for the state payload."""
    with _lock:
        return copy.deepcopy(_entries)


def entry(device_id: Any) -> dict[str, Any] | None:
    with _lock:
        found = _entries.get(device_id) if isinstance(device_id, str) else None
        return copy.deepcopy(found) if found is not None else None


def set_entry(device_id: str, new: dict[str, Any] | None) -> bool:
    """Store (or, with None, clear) a device's entry. Returns True when the device's conversation
    thread was reset: its text or speakers changed, so the replies in it were produced by a
    different character. Clearing drops the thread entirely."""
    with _lock:
        old = _entries.get(device_id)
        if new is None:
            _entries.pop(device_id, None)
            return _threads.pop(device_id, None) is not None
        if old is None and len(_entries) >= MAX_DEVICES:
            _evict_locked()
        stored = copy.deepcopy(new)
        stored.setdefault("seen", time.time())
        _entries[device_id] = stored
        if old is None or (old.get("text"), old.get("speakers")) == (new.get("text"), new.get("speakers")):
            return False
        return reset_thread(device_id)


def _evict_locked() -> None:
    device_id = min(_entries, key=lambda d: _entries[d].get("seen", 0.0))
    seen = _entries[device_id].get("seen", 0.0)
    _entries.pop(device_id, None)
    _threads.pop(device_id, None)
    if time.time() - seen < RECENT_S:
        logger.warning("device persona: evicted %s (seen %.0f days ago) to stay within %d devices",
                       device_id, (time.time() - seen) / 86400, MAX_DEVICES)
    else:
        logger.info("device persona: evicted %s, least recently seen, to stay within %d devices",
                    device_id, MAX_DEVICES)


def chat_for_device(device_id: Any, shared_chat: Any) -> Any:
    """The chat a write for ``device_id``'s turn belongs in: its own thread while it has an entry
    (created if it has none yet), otherwise ``shared_chat``. For writes outside the turn path
    (a background agent's result, a deferred tool result)."""
    with _lock:
        if not isinstance(device_id, str) or device_id not in _entries or shared_chat is None:
            return shared_chat
        chat = _threads.get(device_id)
        if chat is None:
            chat = type(shared_chat)(getattr(shared_chat, "size", 10))
            _threads[device_id] = chat
        return chat


def reset_thread(device_id: Any) -> bool:
    """Empty a device's conversation thread in place. False when it has none."""
    with _lock:
        chat = _threads.get(device_id)
        if chat is None:
            return False
        chat.reset()
        return True


def global_verbosity() -> str:
    return _global_verbosity


def set_global_verbosity(level: str) -> None:
    """``""`` unsets it: shared turns then get no verbosity line at all."""
    global _global_verbosity
    if level not in VERBOSITY_LEVELS and level != "":
        raise ValueError(f"unknown verbosity: {level}")
    _global_verbosity = level


# ── per turn ─────────────────────────────────────────────────────────────


def _origin_entry(origin: Any) -> tuple[str | None, dict[str, Any] | None]:
    device_id = origin.get("device_id") if isinstance(origin, dict) else None
    if not isinstance(device_id, str):
        return None, None
    return device_id, _entries.get(device_id)


def runtime_config_for_turn(shared: Any, origin: Any) -> Any:
    """The runtime config this turn runs on: ``shared`` itself unless the origin device has an
    entry; then a copy of it with that device's own chat and its persona as the instructions.
    ``shared`` is never modified."""
    with _lock:
        device_id, found = _origin_entry(origin)
        if found is None:
            return shared
        found["seen"] = time.time()
        chat = chat_for_device(device_id, shared.chat)
        instructions = instructions_for(found)
    session = shared.session.model_copy(update={"instructions": instructions})
    return shared.model_copy(update={"chat": chat, "session": session})


@contextmanager
def turn_runtime_config(holder: Any, origin: Any):
    """For the transcription notifier: point ``holder.runtime_config`` at this turn's config while
    the upstream notifier appends the user message and builds the LLM request, then put the shared
    one back. ``holder.runtime_config`` None (realtime mode) is left alone."""
    shared = holder.runtime_config
    turn = runtime_config_for_turn(shared, origin) if shared is not None else None
    if turn is not None and turn is not shared:
        holder.runtime_config = turn
    try:
        yield turn
    finally:
        holder.runtime_config = shared


def profile_for_runtime_config(runtime_config: Any) -> dict[str, Any] | None:
    """The device entry a turn's runtime config belongs to (with ``device_id``), or None for the
    shared config. Matched by the chat object, so a request-scoped wrapper around the device's
    chat (``_chat``) resolves too."""
    chat = getattr(runtime_config, "chat", None)
    if chat is None:
        return None
    chat = getattr(chat, "_chat", chat)
    with _lock:
        for device_id, thread in _threads.items():
            if thread is chat and device_id in _entries:
                return {"device_id": device_id, **copy.deepcopy(_entries[device_id])}
    return None


def set_shared_speakers(speakers: Any) -> None:
    """The speakers of the shared persona now in force (``{}`` for none)."""
    global _shared_speakers
    ok, _, clean = validate_speakers(speakers)
    with _lock:
        _shared_speakers = clean if ok else {}


def shared_speakers() -> dict[str, str]:
    with _lock:
        return dict(_shared_speakers)


def speaker_profile_for_runtime_config(runtime_config: Any) -> dict[str, Any] | None:
    """The profile the LM output processor splits a reply by: the device entry for a device turn
    (even one with no speakers: the device tier takes precedence), otherwise, when the shared
    persona declares speakers, a profile of them with ``voice`` ``""`` (the persona's own voice is
    the server's current one). None when the turn has no speakers."""
    profile = profile_for_runtime_config(runtime_config)
    if profile is not None:
        return profile
    with _lock:
        if not _shared_speakers:
            return None
        return {"device_id": None, "text": "", "voice": "", "verbosity": "", "speakers": dict(_shared_speakers)}


def verbosity_line_for(runtime_config: Any) -> str:
    """The device's line on a device turn; otherwise the global line (``""`` while unset)."""
    profile = profile_for_runtime_config(runtime_config)
    return verbosity_line(profile["verbosity"] if profile else _global_verbosity)


def verbosity_in_force(origin: Any) -> bool:
    """Whether a verbosity line governs this origin's turn (so other length advice should yield)."""
    with _lock:
        _, found = _origin_entry(origin)
    return found is not None or bool(_global_verbosity)


def voice_for_origin(origin: Any) -> str | None:
    with _lock:
        _, found = _origin_entry(origin)
    return (found or {}).get("voice") or None


def reset_for_tests() -> None:
    global _global_verbosity, _shared_speakers
    with _lock:
        _entries.clear()
        _threads.clear()
        _global_verbosity = ""
        _shared_speakers = {}
