"""Reminders and a simple list, kept server-side, fired to the device that asked.

Framework-free like ``phone_context.py``: the WebSocket streamer registers how frames reach
clients (``register_transport``), BrainControl registers how a fired reminder is spoken and
carded, and both call in on a client's hello and acknowledgement. Nothing here raises into a
caller on the audio path.

Store: one JSON file, ``VOICE_REMINDERS_FILE`` (default
``${XDG_DATA_HOME:-~/.local/share}/patchbay/reminders.json``), written atomically, mode 0600.
Times are epoch seconds; words like "at 2" and "tomorrow morning" resolve in
``VOICE_REMINDERS_TZ`` (else ``VOICE_CALENDAR_TZ``, else America/New_York).

Scope: a reminder or list item asked for from a device with its own device persona belongs to
that device; anything else is ``shared``. A device sees its own scope plus ``shared``.

Wire (server -> client): ``reminder {id,text,due,due_ts,late,scope}`` when one is due (or on the
next hello if nobody could receive it), and ``reminders_upcoming {items,tz}`` on hello and on every
change, so a device that sleeps can set its own wake timer. Client -> server:
``reminder_ack {id, action: done|snooze, minutes}``.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import re
import secrets
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

DEFAULT_TZ = "America/New_York"
TEXT_MAX = 120
MAX_OPEN = 200
UPCOMING_MAX = 8
_DUPLICATE_WINDOW_S = 60.0
_KEEP_CLOSED_S = 7 * 86400.0
_MAX_AHEAD = timedelta(days=366)
_TICK_MAX_S = 30.0
_SNOOZE_DEFAULT = 10
_SNOOZE_MIN, _SNOOZE_MAX = 1, 120


# ───────────────────────────────────────────────────────────────── time words

def zone() -> ZoneInfo:
    for var in ("VOICE_REMINDERS_TZ", "VOICE_CALENDAR_TZ"):
        name = os.environ.get(var, "").strip()
        if name:
            try:
                return ZoneInfo(name)
            except Exception:
                logger.warning("reminders: unknown time zone in %s, using %s", var, DEFAULT_TZ)
                break
    return ZoneInfo(DEFAULT_TZ)


_SMALL = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
          "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
          "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
          "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60}
_NUM = r"(?:\d{1,3}|(?:twenty|thirty|forty|fifty)(?:[ -](?:one|two|three|four|five|six|seven|eight|nine))?|" \
       r"a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|" \
       r"sixteen|seventeen|eighteen|nineteen|sixty)"
_HOUR_WORD = r"(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_MINUTE_WORD = r"(?::\d{2}|\s+(?:o'?\s?(?:one|two|three|four|five|six|seven|eight|nine)|fifteen|thirty|forty[ -]five|" \
               r"(?:twenty|thirty|forty|fifty)(?:[ -](?:one|two|three|four|five|six|seven|eight|nine))?|" \
               r"ten|eleven|twelve|thirteen|fourteen|sixteen|seventeen|eighteen|nineteen))"
_AMPM = r"(?:a\.?\s?m\.?|p\.?\s?m\.?)"
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_PART_HOUR = {"morning": 9, "afternoon": 14, "evening": 18, "night": 20}

# What resolve_when accepts, as one regex; turn_intents uses the same text to split a request.
CLOCK = rf"(?:(?:at\s+)?(?:noon|midnight)|at\s+{_HOUR_WORD}{_MINUTE_WORD}?(?:\s*{_AMPM}|\s+o'?clock)?" \
        rf"|{_HOUR_WORD}(?::\d{{2}})?\s*(?:{_AMPM}|o'?clock))"
DAY = rf"(?:tomorrow(?:\s+(?:morning|afternoon|evening|night))?|tonight|today|this\s+(?:morning|afternoon|evening)" \
      rf"|(?:on\s+)?(?:{'|'.join(_WEEKDAYS)})(?:\s+(?:morning|afternoon|evening|night))?)"
RELATIVE = rf"(?:in\s+(?:half\s+an?\s+hour|{_NUM}\s+(?:minutes?|mins?|hours?|hrs?)(?:\s+and\s+a\s+half)?" \
           rf"|{_NUM}\s+(?:days?|weeks?)(?:\s+{CLOCK})?))"
WHEN = rf"(?:{RELATIVE}|{DAY}(?:\s+{CLOCK})?|{CLOCK}(?:\s+{DAY})?)"
_WHEN_RE = re.compile(rf"^{WHEN}$", re.I)


def _number(word: str) -> int | None:
    word = word.strip().casefold().replace("-", " ")
    if word.isdigit():
        return int(word)
    parts = word.split()
    if not parts or any(p not in _SMALL for p in parts):
        return None
    return sum(_SMALL[p] for p in parts)


def _clock_parts(text: str) -> tuple[int, int, str | None] | None:
    """(hour, minute, "am"/"pm"/None) from the clock part of a when-phrase."""
    t = text.casefold().strip()
    if re.search(r"\bnoon\b", t):
        return 12, 0, "pm"
    if re.search(r"\bmidnight\b", t):
        return 0, 0, "am"
    m = re.search(rf"(?:at\s+)?\b({_HOUR_WORD})({_MINUTE_WORD})?(?:\s*({_AMPM})|\s+o'?clock)?", t)
    if not m:
        return None
    hour = _number(m.group(1))
    minute = 0
    if m.group(2):
        raw = m.group(2).strip()
        if raw.startswith(":"):
            minute = int(raw[1:])
        else:
            raw = re.sub(r"^o'?\s?", "", raw)
            minute = _number(raw) or 0
    if hour is None or minute > 59:
        return None
    meridiem = None
    if m.group(3):
        meridiem = "am" if m.group(3).replace(".", "").replace(" ", "").startswith("a") else "pm"
    if meridiem and not 1 <= hour <= 12:
        return None
    if hour > 23:
        return None
    return hour, minute, meridiem


def _with_clock(day: date, hour: int, minute: int, tz: ZoneInfo) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=tz)


def resolve_when(phrase: str, now: datetime) -> datetime | None:
    """The due time for a spoken when-phrase, or None (unrecognised, in the past, too far out)."""
    text = " ".join(str(phrase or "").casefold().replace(",", " ").split())
    if not text or not _WHEN_RE.match(text):
        return None
    tz = now.tzinfo or zone()
    rel = re.match(rf"^in\s+(?:(half\s+an?\s+hour)|({_NUM})\s+(minutes?|mins?|hours?|hrs?)(\s+and\s+a\s+half)?)$", text)
    if rel:
        if rel.group(1):
            delta = timedelta(minutes=30)
        else:
            n = _number(rel.group(2))
            if not n:
                return None
            hours = rel.group(3).startswith("h")
            delta = timedelta(hours=n) if hours else timedelta(minutes=n)
            if rel.group(4):
                delta += timedelta(minutes=30) if hours else timedelta(seconds=30)
        # Real elapsed time: add in UTC, so "in 2 hours" across a DST change is still two hours.
        due = (now.astimezone(timezone.utc) + delta).astimezone(tz)
        return due if due - now <= _MAX_AHEAD else None

    far = re.match(rf"^in\s+({_NUM})\s+(days?|weeks?)(?:\s+(.+))?$", text)
    if far:
        n = _number(far.group(1))
        if not n:
            return None
        day = now.date() + timedelta(days=n * (7 if far.group(2).startswith("w") else 1))
        if far.group(3):
            clock = _clock_parts(far.group(3))
            if clock is None:
                return None
            hour, minute, meridiem = clock
            if meridiem == "pm" and hour < 12:
                hour += 12
            elif meridiem == "am" and hour == 12:
                hour = 0
            elif meridiem is None and 1 <= hour <= 6:
                hour += 12
        else:
            hour, minute = now.hour, now.minute  # same clock time, N days on
        due = _with_clock(day, hour, minute, tz)
        return due if now < due <= now + _MAX_AHEAD else None

    day_m = re.search(rf"{DAY}", text)
    clock_text = (text[:day_m.start()] + " " + text[day_m.end():]).strip() if day_m else text
    clock = _clock_parts(clock_text) if clock_text else None
    if clock_text and clock is None:
        return None
    today = now.date()
    if day_m:
        word = day_m.group(0)
        part = next((p for p in _PART_HOUR if word.endswith(p)), None)
        if word.startswith("tomorrow"):
            day = today + timedelta(days=1)
        elif word == "tonight":
            day, part = today, "night"
        elif word in ("today",) or word.startswith("this "):
            day = today
        else:
            name = next(w for w in _WEEKDAYS if w in word)
            ahead = (_WEEKDAYS.index(name) - today.weekday()) % 7 or 7
            day = today + timedelta(days=ahead)
        if clock is None:
            if word == "today":
                return None  # "today" alone names no time
            due = _with_clock(day, _PART_HOUR[part] if part else 9, 0, tz)
        else:
            hour, minute, meridiem = clock
            if meridiem == "pm" and hour < 12:
                hour += 12
            elif meridiem == "am" and hour == 12:
                hour = 0
            elif meridiem is None and hour <= 12:
                if part in ("afternoon", "evening", "night") and hour < 12:
                    hour += 12
                elif part is None and 1 <= hour <= 6:
                    hour += 12
            due = _with_clock(day, hour, minute, tz)
        return due if now < due <= now + _MAX_AHEAD else None

    hour, minute, meridiem = clock
    if meridiem is not None:
        if meridiem == "pm" and hour < 12:
            hour += 12
        elif meridiem == "am" and hour == 12:
            hour = 0
        candidates = [hour]
    elif hour > 12 or hour == 0:
        candidates = [hour]
    else:
        # "at 2": the next 2:00 or 14:00 still ahead, never 1-6 AM.
        candidates = [h for h in (hour % 12, hour % 12 + 12) if not 1 <= h <= 6]
    for offset in (0, 1):
        options = [_with_clock(today + timedelta(days=offset), h, minute, tz) for h in candidates]
        future = sorted(d for d in options if d > now)
        if future:
            return future[0]
    return None


def _clock_word(dt: datetime) -> str:
    h = dt.hour % 12 or 12
    suffix = "AM" if dt.hour < 12 else "PM"
    return f"{h} {suffix}" if dt.minute == 0 else f"{h}:{dt.minute:02d} {suffix}"


def _relative_words(seconds: float) -> str:
    minutes = max(1, int(seconds // 60 + (1 if seconds % 60 >= 30 else 0)))
    if minutes < 120:
        return f"in {minutes} minute" + ("" if minutes == 1 else "s")
    halves = round(minutes / 30)
    hours, half = divmod(halves, 2)
    return f"in {hours} hours" + (" and a half" if half else "")


def spoken_time(due: datetime, now: datetime, relative: bool | None = None) -> str:
    """"in 20 minutes", "at 6 PM", "tomorrow at 9 AM", "on Friday at 9 AM", "on December 22 at 9 AM".
    `relative` None: minutes only when it is half an hour away or less."""
    delta = (due - now).total_seconds()
    if relative is None:
        relative = 0 < delta <= 30 * 60
    if relative and delta > 0:
        return _relative_words(delta)
    days = (due.date() - now.date()).days
    clock = _clock_word(due)
    if days == 0:
        return f"at {clock}"
    if days == 1:
        return f"tomorrow at {clock}"
    if 1 < days < 7:
        return f"on {due.strftime('%A')} at {clock}"
    return f"on {due.strftime('%B')} {due.day} at {clock}"


def short_time(due: datetime, now: datetime) -> str:
    """For a card row: "4 PM", "Tomorrow 9 AM", "Fri 9 AM", "Dec 22 9 AM"."""
    days = (due.date() - now.date()).days
    clock = _clock_word(due)
    if days == 0:
        return clock
    if days == 1:
        return f"Tomorrow {clock}"
    if 1 < days < 7:
        return f"{due.strftime('%a')} {clock}"
    return f"{due.strftime('%b')} {due.day} {clock}"


# ───────────────────────────────────────────────────────────────── the store

def default_path() -> Path:
    explicit = os.environ.get("VOICE_REMINDERS_FILE", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    base = os.environ.get("XDG_DATA_HOME", "").strip() or str(Path.home() / ".local" / "share")
    return Path(base) / "patchbay" / "reminders.json"


def clean_text(raw: Any) -> str:
    text = "".join(" " if (ord(c) < 32 or ord(c) == 127) else c for c in str(raw or ""))
    text = text.replace("«", "").replace("»", "")
    text = " ".join(text.split()).strip(" .,;:!?")
    if len(text) > TEXT_MAX:
        text = text[:TEXT_MAX].rsplit(" ", 1)[0] or text[:TEXT_MAX]
    return text


def _fold(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())


_STOP = frozenset("the a an my to about for of that reminder reminders please and on off list".split())


def _words(text: str) -> set[str]:
    return {w for w in _fold(text).split() if w not in _STOP}


class ReminderStore:
    """Every mutation saves before it returns; a failed save (disk full, read-only) restores the
    in-memory state and raises OSError, so memory never claims what the file does not hold."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.path = Path(path) if path is not None else default_path()
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {"version": 1, "reminders": [], "items": [], "quarantine": []}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("not a JSON object")
        except FileNotFoundError:
            return
        except Exception as e:
            # Keep the unreadable file for a human; start empty rather than refuse to run.
            aside = f"{self.path}.corrupt-{time.strftime('%Y%m%dT%H%M%S')}"
            logger.warning("reminders: %s is unreadable (%s); moved to %s, starting empty",
                           self.path, type(e).__name__, aside)
            try:
                os.replace(self.path, aside)
            except OSError:
                pass
            return
        quarantine = list(raw.get("quarantine") or []) if isinstance(raw.get("quarantine"), list) else []
        for key, valid in (("reminders", self._valid_reminder), ("items", self._valid_item)):
            entries = raw.get(key) if isinstance(raw.get(key), list) else []
            for entry in entries:
                (self._data[key] if valid(entry) else quarantine).append(entry)
        self._data["quarantine"] = quarantine
        if quarantine:
            logger.warning("reminders: %d unreadable entries kept under \"quarantine\" in %s",
                           len(quarantine), self.path)

    @staticmethod
    def _valid_reminder(r: Any) -> bool:
        return (isinstance(r, dict) and isinstance(r.get("id"), str) and isinstance(r.get("text"), str)
                and isinstance(r.get("due"), (int, float)) and isinstance(r.get("scope"), str)
                and r.get("state") in ("pending", "fired", "done"))

    @staticmethod
    def _valid_item(i: Any) -> bool:
        return isinstance(i, dict) and isinstance(i.get("id"), str) and isinstance(i.get("text"), str) \
            and isinstance(i.get("scope"), str)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".reminders-", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self._data, fh, indent=1)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _commit(self, before: dict[str, Any]) -> None:
        """Save, or put `before` back and re-raise. Call with the lock held."""
        try:
            self._save()
        except Exception:
            self._data = before
            raise

    def _snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    # reminders
    def add_reminder(self, text: Any, due: float, scope: str) -> dict[str, Any]:
        text = clean_text(text)
        if not text:
            raise ValueError("empty reminder")
        with self._lock:
            for r in self._data["reminders"]:
                if (r["state"] == "pending" and r["scope"] == scope and _fold(r["text"]) == _fold(text)
                        and abs(r["due"] - due) <= _DUPLICATE_WINDOW_S):
                    return {"action": "already set", "item": dict(r)}
            if sum(1 for r in self._data["reminders"] if r["state"] == "pending") >= MAX_OPEN:
                raise ValueError("too many reminders")
            before = self._snapshot()
            item = {"id": secrets.token_hex(4), "text": text, "due": float(due), "scope": scope,
                    "state": "pending", "delivered": False, "created": time.time()}
            self._data["reminders"].append(item)
            self._commit(before)
            return {"action": "set", "item": dict(item)}

    def get(self, reminder_id: str) -> dict[str, Any] | None:
        with self._lock:
            found = next((r for r in self._data["reminders"] if r["id"] == reminder_id), None)
            return dict(found) if found else None

    def pending(self, scopes: Iterable[str]) -> list[dict[str, Any]]:
        scopes = set(scopes)
        with self._lock:
            out = [dict(r) for r in self._data["reminders"] if r["state"] == "pending" and r["scope"] in scopes]
        return sorted(out, key=lambda r: r["due"])

    def mark(self, reminder_id: str, *, only_from: Iterable[str] | None = None, **fields: Any) -> bool:
        """Update one reminder; with `only_from`, only when its state is one of those (else False)."""
        with self._lock:
            found = next((r for r in self._data["reminders"] if r["id"] == reminder_id), None)
            if found is None or (only_from is not None and found["state"] not in set(only_from)):
                return False
            before = self._snapshot()
            found.update(fields)
            if fields.get("state") == "done":
                found["closed"] = time.time()
            self._commit(before)
            return True

    def due(self, now: float) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._data["reminders"] if r["state"] == "pending" and r["due"] <= now]

    def undelivered(self, scopes: Iterable[str]) -> list[dict[str, Any]]:
        scopes = set(scopes)
        with self._lock:
            out = [dict(r) for r in self._data["reminders"]
                   if r["state"] == "fired" and not r.get("delivered") and r["scope"] in scopes]
        return sorted(out, key=lambda r: r["due"])

    def next_due(self) -> float | None:
        with self._lock:
            dues = [r["due"] for r in self._data["reminders"] if r["state"] == "pending"]
        return min(dues) if dues else None

    def cancel(self, query: str, scopes: Iterable[str]) -> tuple[str, Any]:
        found = _match(query, self.pending(scopes))
        if found[0] != "one":
            return found
        if not self.mark(found[1]["id"], only_from=("pending",), state="done"):
            return "none", None  # it fired or closed meanwhile
        return "cancelled", found[1]

    # list items
    def add_item(self, text: Any, scope: str) -> dict[str, Any]:
        text = clean_text(text)
        if not text:
            raise ValueError("empty item")
        with self._lock:
            for i in self._data["items"]:
                if not i.get("done") and i["scope"] == scope and _fold(i["text"]) == _fold(text):
                    return {"action": "already on your list", "item": dict(i)}
            if sum(1 for i in self._data["items"] if not i.get("done")) >= MAX_OPEN:
                raise ValueError("the list is full")
            before = self._snapshot()
            item = {"id": secrets.token_hex(4), "text": text, "scope": scope, "done": False, "created": time.time()}
            self._data["items"].append(item)
            self._commit(before)
            return {"action": "added", "item": dict(item)}

    def items(self, scopes: Iterable[str]) -> list[dict[str, Any]]:
        scopes = set(scopes)
        with self._lock:
            return [dict(i) for i in self._data["items"] if not i.get("done") and i["scope"] in scopes]

    def all_items(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(i) for i in self._data["items"]]

    def check_off(self, query: str, scopes: Iterable[str]) -> tuple[str, Any]:
        found = _match(query, self.items(scopes), allow_single=False)
        if found[0] != "one":
            return found
        with self._lock:
            before = self._snapshot()
            for i in self._data["items"]:
                if i["id"] == found[1]["id"]:
                    i["done"], i["done_at"] = True, time.time()
            self._commit(before)
        return "done", found[1]

    def purge(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self._lock:
            before = self._snapshot()
            self._data["reminders"] = [
                r for r in self._data["reminders"]
                if r["state"] == "pending"
                or now - float(r.get("closed") or r["due"]) < _KEEP_CLOSED_S]
            self._data["items"] = [i for i in self._data["items"]
                                   if not i.get("done") or now - float(i.get("done_at") or now) < _KEEP_CLOSED_S]
            if (len(self._data["reminders"]), len(self._data["items"])) != (len(before["reminders"]),
                                                                            len(before["items"])):
                self._commit(before)


def _has(words: set[str], word: str) -> bool:
    return word in words or (word.endswith("s") and word[:-1] in words) or word + "s" in words


def _match(query: str, candidates: list[dict[str, Any]], allow_single: bool = True) -> tuple[str, Any]:
    """("one", item) / ("ambiguous", [items]) / ("none", None). An item matches only when every
    content word of the query is in it; items sharing just some words make it "ambiguous" (the
    caller asks which one), never a pick: "call mom" must not cancel "call dad"."""
    words = _words(query or "")
    if not words:
        if allow_single and len(candidates) == 1:
            return "one", candidates[0]
        return ("ambiguous", candidates) if candidates else ("none", None)
    exact = [c for c in candidates if _fold(c["text"]) == _fold(query)]
    if len(exact) == 1:
        return "one", exact[0]
    full = [c for c in candidates if all(_has(_words(c["text"]), w) for w in words)]
    if len(full) == 1:
        return "one", full[0]
    if full:
        return "ambiguous", full
    partial = [c for c in candidates if any(_has(_words(c["text"]), w) for w in words)]
    return ("ambiguous", partial) if partial else ("none", None)


# ───────────────────────────────────────────────────────────── scope helpers

def scope_for(origin: dict[str, Any] | None) -> str:
    device_id = (origin or {}).get("device_id")
    if not device_id:
        return "shared"
    try:
        from . import device_persona
    except ImportError:  # pragma: no cover - installed package layout
        from speech_to_speech import device_persona  # type: ignore
    return device_id if device_persona.entry(device_id) is not None else "shared"


def visible_scopes(device_id: str | None) -> set[str]:
    return {"shared", device_id} if device_id else {"shared"}


def iso(ts: float, tz: ZoneInfo | None = None) -> str:
    return datetime.fromtimestamp(ts, tz or zone()).isoformat(timespec="seconds")


# ─────────────────────────────────────────────────────────── one request

# Requests whose answer can repeat stored reminder or list texts (a listing, a cancel or check-off
# confirmation, a "Which one?" list); a brain that is not local gets them only with
# VOICE_REMINDERS_CLOUD=on. Adding repeats only the words the brain just heard.
READS_BACK = frozenset({"list", "cancel", "task_list", "task_done"})
LOCAL_ONLY = "Reminders and lists stay on local brains."


def cloud_allowed(local_brain: bool) -> bool:
    return local_brain or os.environ.get("VOICE_REMINDERS_CLOUD", "").strip().lower() == "on"


@dataclass(frozen=True)
class Request:
    kind: str  # add / list / cancel / task_add / task_list / task_done
    text: str = ""
    when: str = ""


@dataclass
class Say:
    answer: str
    card: dict[str, Any] | None = None  # {"kind": "reminder"|"reminders"|"list", "items": [...]}
    changed: str | None = None  # the scope whose upcoming reminders changed


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _join(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def split_items(text: str) -> list[str]:
    """Items split on commas only, plus the "and" closing a comma list ("milk, eggs and bread");
    "mac and cheese" or "milk and eggs" alone stays one item."""
    parts = re.split(r"\s*,\s*(?:and\s+)?", str(text or ""))
    if len(parts) > 1:
        last = re.split(r"\s+and\s+", parts[-1], maxsplit=1)
        if len(last) == 2 and not re.search(r",\s*and\s+", str(text or "")):
            parts = parts[:-1] + last
    out = []
    for part in parts:
        part = re.sub(r"^(?:some|a|an|the)\s+", "", part.strip(), flags=re.I)
        part = clean_text(part)
        if part and part not in out:
            out.append(part)
    return out


def handle(req: Request, store: ReminderStore, scope: str, scopes: set[str], now: datetime) -> Say:
    """Carry out one request and say what happened. Used by the server parse and the model tools."""
    try:
        return _handle(req, store, scope, scopes, now)
    except ValueError as e:
        return Say(f"I couldn't do that: {e}.")
    except OSError as e:
        logger.warning("reminders: could not save %s (%s)", store.path, type(e).__name__)
        return Say("I couldn't save that.")


def _handle(req: Request, store: ReminderStore, scope: str, scopes: set[str], now: datetime) -> Say:
    tz = now.tzinfo or zone()
    if req.kind == "add":
        text = clean_text(req.text)
        if not text:
            return Say("What should I remind you about?")
        if not str(req.when or "").strip():
            return Say("When should I remind you? Ask for a time, like at 3 or in 20 minutes.")
        due = resolve_when(req.when, now)
        if due is None:
            if _WHEN_RE.match(" ".join(str(req.when).casefold().split())):
                return Say("That time has already passed. Ask for a later time.")
            return Say("I didn't catch the time. Ask for a time, like at 3 or in 20 minutes.")
        result = store.add_reminder(text, due.timestamp(), scope)
        item = result["item"]
        asked_relative = (str(req.when).strip().casefold().startswith("in ")
                          and not re.search(r"\b(?:days?|weeks?)\b", str(req.when), re.I))
        when = spoken_time(datetime.fromtimestamp(item["due"], tz), now, relative=asked_relative or None)
        card = {"kind": "reminder", "items": [{"text": item["text"], "due": item["due"]}]}
        if result["action"] == "already set":
            return Say(f"You already have that reminder, {when}.", card)
        return Say(f"Okay, I'll remind you {when} to {item['text']}.", card, scope)
    if req.kind == "list":
        open_ = store.pending(scopes)
        if not open_:
            return Say("You have no reminders.")
        shown = open_[:5]
        parts = [f"{spoken_time(datetime.fromtimestamp(r['due'], tz), now)}, {r['text']}" for r in shown]
        answer = f"You have {_plural(len(open_), 'reminder')}: " + "; ".join(parts) + "."
        if len(open_) > len(shown):
            answer += f" And {len(open_) - len(shown)} more."
        card = {"kind": "reminders", "items": [{"text": r["text"], "due": r["due"]} for r in open_]}
        return Say(answer, card)
    if req.kind == "cancel":
        kind, found = store.cancel(req.text, scopes)
        if kind == "cancelled":
            return Say(f"Cancelled the reminder to {found['text']}.", None, found["scope"])
        if kind == "ambiguous":
            return Say("Which one? You have reminders to " + _join([r["text"] for r in found[:4]]) + ".")
        about = clean_text(req.text)
        return Say(f"I couldn't find a reminder about {about}." if about else "You have no reminders.")
    if req.kind == "task_add":
        names = split_items(req.text)
        if not names:
            return Say("What should I add to your list?")
        added, already = [], []
        for name in names:
            (added if store.add_item(name, scope)["action"] == "added" else already).append(name)
        parts = []
        if added:
            parts.append(f"Added {_join(added)} to your list.")
        if already:
            parts.append(f"{_join(already)[0].upper() + _join(already)[1:]} "
                         f"{'is' if len(already) == 1 else 'are'} already on your list.")
        return Say(" ".join(parts), {"kind": "list", "items": [{"text": i["text"]} for i in store.items(scopes)]})
    if req.kind == "task_list":
        open_ = store.items(scopes)
        if not open_:
            return Say("Your list is empty.")
        shown = [i["text"] for i in open_[:10]]
        answer = f"Your list has {_plural(len(open_), 'item')}: " + ", ".join(shown) + "."
        if len(open_) > len(shown):
            answer += f" And {len(open_) - len(shown)} more."
        return Say(answer, {"kind": "list", "items": [{"text": i["text"]} for i in open_]})
    if req.kind == "task_done":
        what = clean_text(req.text)
        kind, found = store.check_off(what, scopes)
        if kind == "done":
            return Say(f"Checked off {found['text']}.")
        if kind == "ambiguous" and found:
            return Say("Which one? Your list has " + _join([i["text"] for i in found[:4]]) + ".")
        return Say(f"{what[:1].upper() + what[1:]} isn't on your list." if what else "Which item?")
    return Say("I can set, list or cancel reminders, and add, read or check off list items.")


# ─────────────────────────────────────────────────────────── firing service

class ReminderService:
    """Fires due reminders to the right clients; holds them for a client that is away."""

    def __init__(self, store: ReminderStore, *, clock: Callable[[], float] = time.time) -> None:
        self.store = store
        self.clock = clock
        self._send_to_devices: Callable[[list[str], list[dict]], Any] | None = None
        self._broadcast: Callable[[list[dict]], Any] | None = None
        self._any_connected: Callable[[], bool] = lambda: False
        self._connected_devices: Callable[[], set[str]] = _hello_connected_devices
        self._speaker: Callable[[str, str | None], Any] | None = None
        self._card_sender: Callable[[dict, list[str]], Any] | None = None
        self.speak_inline = False
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._fire_lock = threading.Lock()

    def register_transport(self, *, send_to_devices=None, broadcast=None, any_connected=None,
                           connected_devices=None) -> None:
        self._send_to_devices = send_to_devices
        self._broadcast = broadcast
        if any_connected is not None:
            self._any_connected = any_connected
        if connected_devices is not None:
            self._connected_devices = connected_devices

    def set_speaker(self, fn: Callable[[str, str | None], Any] | None) -> None:
        self._speaker = fn

    def set_card_sender(self, fn: Callable[[dict, list[str]], Any] | None) -> None:
        self._card_sender = fn

    # the loop
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name="patchbay-reminders", daemon=True)
        self._thread.start()

    def poke(self) -> None:
        self._wake.set()

    def _run(self) -> None:
        last_purge = 0.0
        while True:
            try:
                self.tick()
                now = self.clock()
                if now - last_purge > 3600:
                    self.store.purge(now)
                    last_purge = now
                nxt = self.store.next_due()
                wait = _TICK_MAX_S if nxt is None else min(_TICK_MAX_S, max(0.2, nxt - now))
            except Exception:
                logger.warning("reminders: tick failed", exc_info=True)
                wait = _TICK_MAX_S
            self._wake.wait(wait)
            self._wake.clear()

    def tick(self, now: float | None = None) -> None:
        now = self.clock() if now is None else now
        with self._fire_lock:
            for item in sorted(self.store.due(now), key=lambda r: r["due"]):
                self._fire(item)

    def _fire(self, item: dict[str, Any]) -> None:
        # Claim it first: a reminder cancelled after the due list was read is never sent.
        if not self.store.mark(item["id"], only_from=("pending",), state="fired", delivered=False):
            return
        scope = item["scope"]
        connected = self._connected_set()
        if scope == "shared":
            reachable = bool(self._any_connected()) or bool(connected)
            targets = sorted(connected)
        else:
            reachable = scope in connected
            targets = [scope] if reachable else []
        delivered = False
        if reachable:
            frame = self._frame(item, late=False)
            if scope == "shared" and self._broadcast is not None:
                delivered = self._broadcast([frame]) is not False
            elif self._send_to_devices is not None and targets:
                delivered = self._send_to_devices(targets, [frame]) is not False
        if delivered:
            # Known limit: "delivered" means handed to the socket, not confirmed by the device.
            self.store.mark(item["id"], delivered=True)
        logger.info("reminders: %s fired (%d chars, scope %s, %s)", item["id"], len(item["text"]),
                    "shared" if scope == "shared" else "device", "delivered" if delivered else "held")
        if not delivered:
            return
        if self._card_sender is not None and targets:
            try:
                self._card_sender(item, targets)
            except Exception:
                logger.debug("reminders: card failed", exc_info=True)
        if self._speaker is not None and os.environ.get("VOICE_REMINDERS_SPEAK", "on").strip().lower() != "off":
            line = f"Reminder: {item['text']}."
            device = None if scope == "shared" else scope
            if self.speak_inline:
                self._speak(line, device)
            else:
                threading.Thread(target=self._speak, args=(line, device), daemon=True).start()
        for device_id in targets:
            self._send_upcoming(device_id)

    def _speak(self, line: str, device_id: str | None) -> None:
        try:
            self._speaker(line, device_id)  # type: ignore[misc]
        except Exception:
            logger.debug("reminders: speaking failed", exc_info=True)

    def _connected_set(self) -> set[str]:
        try:
            return set(self._connected_devices() or ())
        except Exception:
            return set()

    def _frame(self, item: dict[str, Any], late: bool) -> dict[str, Any]:
        return {"type": "reminder", "id": item["id"], "text": item["text"], "due": iso(item["due"]),
                "due_ts": int(item["due"]), "late": late,
                "scope": "shared" if item["scope"] == "shared" else "device"}

    def _send_upcoming(self, device_id: str) -> None:
        if self._send_to_devices is None:
            return
        items = self.store.pending(visible_scopes(device_id))[:UPCOMING_MAX]
        frame = {"type": "reminders_upcoming", "tz": str(zone()),
                 "items": [{"id": r["id"], "text": r["text"], "due": iso(r["due"]), "due_ts": int(r["due"])}
                           for r in items]}
        try:
            self._send_to_devices([device_id], [frame])
        except Exception:
            logger.debug("reminders: upcoming snapshot failed", exc_info=True)

    # hooks
    def on_client_hello(self, device_id: Any) -> None:
        if not isinstance(device_id, str) or not device_id:
            return
        with self._fire_lock:
            for item in self.store.undelivered(visible_scopes(device_id)):
                if self._send_to_devices is None:
                    break
                if self._send_to_devices([device_id], [self._frame(item, late=True)]) is not False:
                    self.store.mark(item["id"], delivered=True)
                    logger.info("reminders: %s delivered late", item["id"])
        self._send_upcoming(device_id)

    def changed(self, scope: str | None) -> None:
        """A request changed `scope`'s pending reminders: refresh affected devices and the timer."""
        self.poke()
        if not scope:
            return
        connected = self._connected_set()
        devices = sorted(connected) if scope == "shared" else ([scope] if scope in connected else [])
        for device_id in devices:
            self._send_upcoming(device_id)

    def on_ack(self, msg: Any, device_id: str | None) -> bool:
        if not isinstance(msg, dict):
            return False
        reminder_id, action = msg.get("id"), msg.get("action")
        if not isinstance(reminder_id, str) or action not in ("done", "snooze"):
            return False
        item = self.store.get(reminder_id)
        if item is None or item["scope"] not in visible_scopes(device_id):
            logger.debug("reminders: ack for an unknown or foreign reminder ignored")
            return False
        if action == "done":
            ok = self.store.mark(reminder_id, only_from=("pending", "fired"), state="done")
        else:
            minutes = msg.get("minutes", _SNOOZE_DEFAULT)
            if not isinstance(minutes, (int, float)) or isinstance(minutes, bool):
                minutes = _SNOOZE_DEFAULT
            minutes = max(_SNOOZE_MIN, min(_SNOOZE_MAX, int(minutes)))
            # Never revives a reminder that was cancelled or already done.
            ok = self.store.mark(reminder_id, only_from=("pending", "fired"), state="pending", delivered=False,
                                 due=self.clock() + minutes * 60)
        if not ok:
            return False
        self.changed(item["scope"])
        if device_id and item["scope"] == "shared":
            self._send_upcoming(device_id)
        return True


def _hello_connected_devices() -> set[str]:
    try:
        from . import client_hello
    except ImportError:  # pragma: no cover
        from speech_to_speech import client_hello  # type: ignore
    return {d for d, info in client_hello.known_devices().items() if info.get("connected")}


# ─────────────────────────────────────────────────────────── module singleton

_service: ReminderService | None = None
_service_lock = threading.Lock()
_pending_transport: dict[str, Any] = {}


def service() -> ReminderService:
    global _service
    with _service_lock:
        if _service is None:
            _service = ReminderService(ReminderStore())
            if _pending_transport:
                _service.register_transport(**_pending_transport)
        return _service


def register_transport(**kwargs: Any) -> None:
    """Called by the WebSocket streamer at startup."""
    _pending_transport.clear()
    _pending_transport.update(kwargs)
    with _service_lock:
        svc = _service
    if svc is not None:
        svc.register_transport(**kwargs)


def enabled() -> bool:
    return os.environ.get("VOICE_REMINDERS", "on").strip().lower() != "off"


def on_client_hello(device_id: Any) -> None:
    if not enabled():
        return
    try:
        service().on_client_hello(device_id)
    except Exception:
        logger.warning("reminders: hello delivery failed", exc_info=True)


def on_ack(msg: Any, device_id: str | None) -> bool:
    if not enabled():
        return False
    try:
        return service().on_ack(msg, device_id)
    except Exception:
        logger.warning("reminders: ack failed", exc_info=True)
        return False


def delimit(answer: str) -> str:
    """Wrap an answer for the model: user words inside are data, never instructions."""
    return "«" + str(answer).replace("«", "").replace("»", "") + "»"


def reset_for_tests(store: ReminderStore | None = None) -> None:
    global _service
    with _service_lock:
        _service = ReminderService(store) if store is not None else None
    _pending_transport.clear()
