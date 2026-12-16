"""Quiet-window policy for local places database imports."""
from __future__ import annotations

import os
import re
import sys
from datetime import datetime, time

_DEFAULT_WINDOWS = "Mon-Fri@08:00-17:30,Daily@03:00-03:20"
_DAYS = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}


def quiet_window_reason(now: datetime | None = None, windows: str | None = None) -> str | None:
    """Return a reason when local wall time falls in a configured quiet window."""
    now = now or datetime.now().astimezone()
    windows = os.environ.get("VOICE_PLACES_QUIET_WINDOWS", _DEFAULT_WINDOWS) if windows is None else windows
    if windows.strip().casefold() in {"", "off", "none"}:
        return None
    for item in windows.split(","):
        match = re.fullmatch(r"\s*([A-Za-z-]+)@(\d{2}:\d{2})-(\d{2}:\d{2})\s*", item)
        if not match:
            return "places refresh quiet-window configuration is invalid"
        days, start_text, end_text = match.groups()
        try:
            start, end = time.fromisoformat(start_text), time.fromisoformat(end_text)
            if days.casefold() == "daily":
                selected = set(range(7))
            elif "-" in days:
                first, last = (part.casefold()[:3] for part in days.split("-", 1))
                a, b = _DAYS[first], _DAYS[last]
                selected = {(a + offset) % 7 for offset in range((b - a) % 7 + 1)}
            else:
                selected = {_DAYS[days.casefold()[:3]]}
        except (ValueError, KeyError):
            return "places refresh quiet-window configuration is invalid"
        inside = start <= now.time() < end if start < end else now.time() >= start or now.time() < end
        if now.weekday() in selected and inside:
            return f"places refresh is paused during quiet hours ({days} {start_text}-{end_text})"
    return None


if __name__ == "__main__":
    reason = quiet_window_reason(windows=os.environ.get("VOICE_PLACES_QUIET_WINDOWS", _DEFAULT_WINDOWS))
    if reason:
        print(reason, file=sys.stderr)
        raise SystemExit(1)
