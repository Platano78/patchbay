"""Small glanceable cards for spoken answers: weather, calendar, reminders and the list.

Each renderer returns a 466x466 baseline JPEG (the card transport's fixed size, see
``client_media``): black background for AMOLED screens, one or two very large lines, white text and
one accent colour. A round screen keeps every mark inside the inscribed circle; a square or
rectangular screen gets wider rows on the same canvas. Pillow is imported late, like the other
card renderers, so this module imports without it.
"""
from __future__ import annotations

import io
import logging
import math
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)

SIDE = 466
_C = SIDE // 2
_RADIUS = 226
_BG = (0, 0, 0)
_FG = (255, 255, 255)
_DIM = (170, 176, 186)
_ACCENT = (255, 196, 64)   # warm amber: sun, times
_COOL = (110, 180, 255)    # rain, snow, lows
_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _font(size: int, bold: bool = False):
    from PIL import ImageFont

    try:
        return ImageFont.truetype(_BOLD if bold else _FONT, size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)  # Pillow >= 10.1 bundles a scalable face
        except TypeError:
            return ImageFont.load_default()


def card_screen() -> dict[str, Any] | None:
    """The asking client's screen when it takes cards (hello `images:true` and a screen), else None."""
    try:
        from . import client_hello
    except ImportError:  # pragma: no cover
        from speech_to_speech import client_hello  # type: ignore
    origin = client_hello.origin_for_turn()
    if not origin or not origin.get("images") or origin.get("screen") is None:
        return None
    return dict(origin["screen"])


class _Canvas:
    """Draws a vertical stack of blocks, centred on the canvas. A block is a text line, a
    wrapped paragraph, or a fixed-height drawing (the weather glyph)."""

    def __init__(self, screen: dict[str, Any] | None):
        from PIL import Image, ImageDraw

        self.round = bool((screen or {}).get("round", True)) if screen is not None else True
        self.image = Image.new("RGB", (SIDE, SIDE), _BG)
        self.draw = ImageDraw.Draw(self.image)
        self.blocks: list[tuple] = []

    # building
    def line(self, text: str, size: int, *, bold: bool = False, fill=_FG, gap: int = 0,
             shrink: bool = True) -> "_Canvas":
        """One centred line; too wide, it shrinks (headline numbers) or, with shrink False, is cut
        with an ellipsis where it is drawn (titles keep a readable size)."""
        font = self._shrunk(text, size, bold) if shrink else _font(size, bold)
        self.blocks.append(("line", text, font, fill, gap))
        return self

    def para(self, text: str, size: int, *, lines: int = 2, fill=_FG, gap: int = 0) -> "_Canvas":
        font = _font(size)
        for i, part in enumerate(self._wrap(text, font, lines)):
            self.blocks.append(("line", part, font, fill, gap if i == 0 else 4))
        return self

    def drawing(self, height: int, paint, gap: int = 0) -> "_Canvas":
        self.blocks.append(("drawing", paint, height, gap))
        return self

    # measuring
    def _max_width(self) -> float:
        return 360.0 if self.round else 420.0

    def _shrunk(self, text: str, size: int, bold: bool):
        font = _font(size, bold)
        while size > 18 and self.draw.textbbox((0, 0), text, font=font)[2] > self._max_width():
            size -= 4
            font = _font(size, bold)
        return font

    def _wrap(self, text: str, font, lines: int) -> list[str]:
        words, out, current = str(text or "").split(), [], ""
        for word in words:
            trial = f"{current} {word}".strip()
            if current and self.draw.textbbox((0, 0), trial, font=font)[2] > self._max_width():
                out.append(current)
                current = word
                if len(out) == lines:
                    break
            else:
                current = trial
        if len(out) < lines and current:
            out.append(current)
        if len(out) == lines and " ".join(out) != " ".join(words):
            out[-1] = out[-1] + "…"
        return out or [""]

    def _height(self, block: tuple) -> float:
        if block[0] == "drawing":
            return block[2]
        box = self.draw.textbbox((0, 0), block[1] or "Ag", font=block[2])
        return box[3] - min(box[1], 0)

    def half_width(self, y_top: float, y_bottom: float, margin: int) -> float:
        if not self.round:
            return _C - margin
        worst = max(abs(y_top - _C), abs(y_bottom - _C))
        return max(0.0, math.sqrt(max(0.0, _RADIUS ** 2 - worst ** 2)) - margin)

    def _fit(self, text: str, font, y: float, height: float, margin: int = 18) -> str:
        limit = 2 * self.half_width(y, y + height, margin)
        candidate = text or ""
        while candidate and self.draw.textbbox((0, 0), candidate, font=font)[2] > limit:
            candidate = candidate[:-2].rstrip() + "…" if len(candidate) > 2 else ""
        return candidate

    def jpeg(self) -> bytes:
        total = sum(self._height(b) + b[-1] for b in self.blocks)
        y = max(24.0, (SIDE - total) / 2)
        for block in self.blocks:
            y += block[-1]
            height = self._height(block)
            if block[0] == "drawing":
                block[1](self.draw, _C, y + height / 2)
            else:
                _, text, font, fill, _gap = block
                line = self._fit(text, font, y, height)
                box = self.draw.textbbox((0, 0), line, font=font)
                self.draw.text((_C - (box[2] - box[0]) / 2 - box[0], y), line, font=font, fill=fill)
            y += height
        out = io.BytesIO()
        self.image.save(out, format="JPEG", quality=88, optimize=True, progressive=False, subsampling=2)
        return out.getvalue()


# ───────────────────────────────────────────────────────────────── weather

def weather_kind(code: Any) -> str:
    if not isinstance(code, (int, float)):
        return "cloud"
    code = int(code)
    if code == 0:
        return "clear"
    if code in (1, 2):
        return "partly"
    if code in (45, 48):
        return "fog"
    if code in (71, 73, 75, 77, 85, 86):
        return "snow"
    if code >= 95:
        return "storm"
    if 51 <= code <= 67 or 80 <= code <= 82:
        return "rain"
    return "cloud"


def degrees(value: float, units: str) -> str:
    n = math.floor(float(value) + 0.5)
    return f"{0 if n == 0 else n}°"


def _sun(draw, cx: float, cy: float, r: float) -> None:
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=_ACCENT)
    for i in range(8):
        a = i * math.pi / 4
        x1, y1 = cx + math.cos(a) * (r + 7), cy + math.sin(a) * (r + 7)
        x2, y2 = cx + math.cos(a) * (r + 17), cy + math.sin(a) * (r + 17)
        draw.line((x1, y1, x2, y2), fill=_ACCENT, width=5)


def _cloud(draw, cx: float, cy: float, w: float, fill=(222, 226, 232)) -> None:
    h = w * 0.42
    draw.rounded_rectangle((cx - w / 2, cy - h / 4, cx + w / 2, cy + h / 2), radius=h / 3, fill=fill)
    draw.ellipse((cx - w * 0.36, cy - h * 0.62, cx + w * 0.04, cy + h * 0.2), fill=fill)
    draw.ellipse((cx - w * 0.08, cy - h * 0.9, cx + w * 0.36, cy + h * 0.25), fill=fill)


def _glyph(draw, kind: str, cx: float, cy: float) -> None:
    if kind == "clear":
        _sun(draw, cx, cy, 26)
        return
    if kind == "partly":
        _sun(draw, cx + 22, cy - 14, 20)
        _cloud(draw, cx - 8, cy + 10, 96)
        return
    if kind == "fog":
        for i, width in enumerate((110, 90, 110, 80)):
            y = cy - 24 + i * 16
            draw.rounded_rectangle((cx - width / 2, y, cx + width / 2, y + 7), radius=3, fill=_DIM)
        return
    _cloud(draw, cx, cy - 8, 108)
    if kind == "rain":
        for dx in (-30, 0, 30):
            draw.line((cx + dx + 6, cy + 22, cx + dx - 2, cy + 40), fill=_COOL, width=6)
    elif kind == "snow":
        for dx in (-30, 0, 30):
            x, y = cx + dx, cy + 32
            for a in range(3):
                ang = a * math.pi / 3
                draw.line((x - 9 * math.cos(ang), y - 9 * math.sin(ang), x + 9 * math.cos(ang),
                           y + 9 * math.sin(ang)), fill=_FG, width=3)
    elif kind == "storm":
        draw.polygon([(cx + 4, cy + 14), (cx - 14, cy + 40), (cx, cy + 40), (cx - 8, cy + 62),
                      (cx + 18, cy + 32), (cx + 4, cy + 32), (cx + 12, cy + 14)], fill=_ACCENT)


_WHEN_WORD = {"now": "Now", "today": "Today", "tonight": "Tonight", "tomorrow": "Tomorrow"}


def render_weather(*, temp: float | None, high: float | None, low: float | None, code: Any, when: str,
                   units: str, screen: dict[str, Any] | None = None) -> bytes:
    c = _Canvas(screen)
    kind = weather_kind(code)
    c.drawing(96, lambda draw, cx, cy: _glyph(draw, kind, cx, cy))
    big = temp if when == "now" else (low if when == "tonight" else high)
    if big is None:
        big = high if high is not None else low
    c.line(degrees(big, units) if big is not None else "--", 128, bold=True, gap=4)
    if when == "tonight":
        c.line("Tonight's low", 34, fill=_ACCENT, gap=12)
    else:
        parts = []
        if high is not None and when == "now":
            parts.append(f"H {degrees(high, units)}")
        if low is not None:
            parts.append(f"L {degrees(low, units)}")
        if when != "now" and high is not None:
            parts = [f"Low {degrees(low, units)}"] if low is not None else []
        if parts:
            c.line("   ".join(parts), 40, fill=_DIM, gap=10)
        c.line(_WHEN_WORD.get(when, ""), 34, fill=_ACCENT, gap=14)
    return c.jpeg()


# ───────────────────────────────────────────────────────────────── calendar

def _clock(dt: datetime) -> str:
    h = dt.hour % 12 or 12
    suffix = "AM" if dt.hour < 12 else "PM"
    return f"{h} {suffix}" if dt.minute == 0 else f"{h}:{dt.minute:02d} {suffix}"


def _day_label(dt: datetime, now: datetime) -> str:
    days = (dt.date() - now.date()).days
    if days == 0:
        return "Today"
    if days == 1:
        return "Tomorrow"
    if 1 < days < 7:
        return dt.strftime("%A")
    return f"{dt.strftime('%b')} {dt.day}"


def render_next_event(title: str, start: datetime, now: datetime, screen: dict[str, Any] | None = None) -> bytes:
    c = _Canvas(screen)
    c.line("Next: " + _day_label(start, now), 38, fill=_ACCENT)
    c.line(_clock(start), 96, bold=True, gap=6)
    c.para(title or "Event", 40, lines=2, gap=14)
    return c.jpeg()


def render_rows(heading: str, rows: list[tuple[str, str]], more: int = 0,
                screen: dict[str, Any] | None = None, empty: str = "Nothing") -> bytes:
    """A heading and up to three rows; a row with a time shows it above its text."""
    c = _Canvas(screen)
    timed = any(left for left, _ in rows)
    limit = 3 if timed else 5
    shown = rows[:limit]
    hidden = more + max(0, len(rows) - len(shown))
    c.line(heading, 46, bold=True, fill=_ACCENT)
    if not shown:
        c.line(empty, 52, gap=26)
        return c.jpeg()
    for i, (left, right) in enumerate(shown):
        if left:
            c.line(left, 30, bold=True, fill=_ACCENT, gap=22 if i == 0 else 16)
            c.line(right, 36, gap=2, shrink=False)
        else:
            c.line(right, 42, gap=22 if i == 0 else 10, shrink=False)
    if hidden:
        c.line(f"+{hidden} more", 30, fill=_DIM, gap=16)
    return c.jpeg()


def render_day(day_word: str, events: list[tuple[str, str]], more: int = 0,
               screen: dict[str, Any] | None = None) -> bytes:
    return render_rows(day_word, events, more, screen, empty="Nothing on")


# ───────────────────────────────────────────────────────────────── reminders

def render_reminder(text: str, due: datetime, now: datetime, screen: dict[str, Any] | None = None,
                    late: bool = False) -> bytes:
    c = _Canvas(screen)
    days = (due.date() - now.date()).days
    head = "Missed reminder" if late else "Reminder"
    if days != 0:
        head += " · " + _day_label(due, now)
    c.line(head, 34, fill=_ACCENT)
    c.line(_clock(due), 96, bold=True, gap=8)
    c.para(text or "", 42, lines=2, gap=14)
    return c.jpeg()
