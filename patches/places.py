"""Local OpenStreetMap places database and nearby answer helpers.

The database is an optional sidecar selected by ``VOICE_PLACES_DB``. Queries
open it read-only, use its SQLite R-tree for a coarse radius search, and then
sort exact haversine distances. No network client is used here.
"""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

MILES_TO_KM = 1.609344
EARTH_KM = 6371.0088
_LAST_RESULTS: dict[str, tuple[float, "SearchResult"]] = {}


@dataclass(frozen=True)
class SearchResult:
    status: str
    what: str
    anchor_kind: str
    anchor_name: str | None
    anchor: tuple[float, float] | None
    accuracy: float | None
    places: tuple[dict[str, Any], ...]


def database_path() -> str | None:
    path = os.environ.get("VOICE_PLACES_DB", "").strip()
    return path if path and Path(path).is_file() else None


def database_available() -> bool:
    return database_path() is not None


def _connect(path: str | None = None) -> sqlite3.Connection:
    db = path or database_path()
    if not db:
        raise FileNotFoundError("VOICE_PLACES_DB is unset or does not exist")
    uri = Path(db).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=2.0)
    conn.row_factory = sqlite3.Row
    return conn


def locality_near(lat: float, lon: float) -> str | None:
    """Nearest small locality within 3 km, else town/city within 25 km."""
    try:
        with _connect() as conn:
            for kinds, radius_km in ((("suburb", "neighbourhood"), 3.0), (("town", "city"), 25.0)):
                rows = _locality_candidates(conn, lat, lon, radius_km, kinds)
                if rows:
                    row = min(rows, key=lambda item: _distance_km(lat, lon, item["lat"], item["lon"]))
                    return _locality_label(row)
    except (OSError, sqlite3.Error):
        return None
    return None


def locality_named(name: str) -> dict[str, Any] | None:
    needle = name.strip().casefold()
    if not needle:
        return None
    state_names = {
        "alabama":"AL","alaska":"AK","arizona":"AZ","arkansas":"AR","california":"CA","colorado":"CO",
        "connecticut":"CT","delaware":"DE","florida":"FL","georgia":"GA","hawaii":"HI","idaho":"ID",
        "illinois":"IL","indiana":"IN","iowa":"IA","kansas":"KS","kentucky":"KY","louisiana":"LA",
        "maine":"ME","maryland":"MD","massachusetts":"MA","michigan":"MI","minnesota":"MN",
        "mississippi":"MS","missouri":"MO","montana":"MT","nebraska":"NE","nevada":"NV",
        "new hampshire":"NH","new jersey":"NJ","new mexico":"NM","new york":"NY",
        "north carolina":"NC","north dakota":"ND","ohio":"OH","oklahoma":"OK","oregon":"OR",
        "pennsylvania":"PA","rhode island":"RI","south carolina":"SC","south dakota":"SD",
        "tennessee":"TN","texas":"TX","utah":"UT","vermont":"VT","virginia":"VA","washington":"WA",
        "west virginia":"WV","wisconsin":"WI","wyoming":"WY","district of columbia":"DC",
    }
    state_pattern = "|".join(sorted((re.escape(x) for x in (*state_names, *state_names.values())), key=len, reverse=True))
    match = re.fullmatch(rf"(.+?)(?:,\s*|\s+)({state_pattern})", needle, re.I)
    city, state = (match.group(1).strip(), match.group(2).strip()) if match else (needle, None)
    if state:
        state = next((full for full, abbr in state_names.items() if state == full or state == abbr.casefold()), state)
    try:
        with _connect() as conn:
            rows = conn.execute(
                "SELECT name,kind,lat,lon,population,admin1 FROM localities WHERE name_fold LIKE ? LIMIT 40",
                (city + "%",),
            ).fetchall()
    except (OSError, sqlite3.Error):
        return None
    if not rows:
        return None
    if state:
        matching = [row for row in rows if (row["admin1"] or "").casefold() == state.casefold()]
        if matching:
            return dict(max(matching, key=lambda item: (item["population"] or 0, item["kind"] in ("city", "town"))))
    row = max(rows, key=lambda item: (item["population"] or 0, item["kind"] in ("city", "town")))
    return dict(row)


def named_anchor(name: str) -> dict[str, Any] | None:
    try:
        with _connect() as conn:
            rows = conn.execute(
                """SELECT p.name,p.lat,p.lon,p.cat,p.sub,bm25(places_fts) AS rank
                   FROM places_fts JOIN places p ON p.id=places_fts.rowid
                   WHERE places_fts MATCH ? ORDER BY rank LIMIT 20""",
                ('"' + name.replace('"', '""') + '"',),
            ).fetchall()
    except (OSError, sqlite3.Error):
        return None
    if not rows:
        return None
    hit = max(rows, key=lambda row: (
        row["cat"] == "tourism" and row["sub"] in {"attraction", "museum", "viewpoint", "theme_park"},
        row["cat"] == "tourism",
        row["name"].casefold() == name.casefold(),
    ))
    return dict(hit)


def resolve_anchor(name: str) -> dict[str, Any] | None:
    """Resolve a named nearby anchor as a locality first, then a mapped place."""
    return locality_named(name) or named_anchor(name)


def _locality_label(row: Any) -> str:
    return ", ".join(str(part) for part in (row["name"], row["admin1"]) if part)


def _locality_candidates(conn: sqlite3.Connection, lat: float, lon: float,
                         radius_km: float, kinds: tuple[str, ...]) -> list[dict[str, Any]]:
    dlat = radius_km / 110.574
    dlon = radius_km / max(1.0, 111.320 * math.cos(math.radians(lat)))
    marks = ",".join("?" for _ in kinds)
    rows = conn.execute(
        f"""SELECT l.name,l.kind,l.lat,l.lon,l.population,l.admin1
            FROM localities l JOIN localities_rtree r ON r.id=l.id
            WHERE l.kind IN ({marks}) AND r.min_lat<=? AND r.max_lat>=?
              AND r.min_lon<=? AND r.max_lon>=?""",
        (*kinds, lat + dlat, lat - dlat, lon + dlon, lon - dlon),
    ).fetchall()
    return [dict(row) for row in rows if _distance_km(lat, lon, row["lat"], row["lon"]) <= radius_km]


def _distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return EARTH_KM * 2 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1 - a)))


def distance_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    return _distance_km(lat1, lon1, lat2, lon2) / MILES_TO_KM


def format_distance(miles: float, metric: bool = False) -> str:
    value = miles * MILES_TO_KM if metric else miles
    unit = "kilometers" if metric else "miles"
    if value < 0.1:
        return "around the corner"
    return f"{value:.1f} {unit}" if value < 10 else f"{round(value):.0f} {unit}"


def opening_status(value: str | None, when: datetime) -> tuple[bool | None, str | None]:
    """Parse a deliberately small opening_hours subset; unknown stays unknown."""
    if not value or not value.strip():
        return None, None
    raw = value.strip()
    if raw == "24/7":
        return True, None
    try:
        day = ("Mo", "Tu", "We", "Th", "Fr", "Sa", "Su")[when.weekday()]
        previous_day = ("Mo", "Tu", "We", "Th", "Fr", "Sa", "Su")[(when.weekday() - 1) % 7]
        minute = when.hour * 60 + when.minute
        parsed: list[tuple[set[str], str, list[tuple[int, int]]]] = []
        for clause in raw.split(";"):
            clause = clause.strip()
            if not clause or re.match(r"^PH(?:\s|$)", clause):
                continue
            bits = clause.split()
            if not bits:
                continue
            if bits[-1] == "off":
                days = _parse_days(bits[0]) if len(bits) > 1 else set(("Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"))
                parsed.append((days, "off", []))
                continue
            if len(bits) == 1:
                days, span_text = {"Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"}, bits[0]
            else:
                days, span_text = _parse_days(bits[0]), " ".join(bits[1:])
            spans = []
            for span in span_text.split(","):
                match = re.fullmatch(r"(\d{1,2}:\d{2})-(\d{1,2}:\d{2})", span.strip())
                if not match:
                    raise ValueError("unsupported hours")
                start, end = (_minute(match.group(1)), _minute(match.group(2)))
                spans.append((start, end))
            parsed.append((days, "open", spans))
        if not parsed:
            return None, None
        applies = False
        open_state: bool | None = None
        closes: str | None = None
        for days, mode, spans in parsed:
            if mode == "off":
                if day in days:
                    applies = True
                    open_state, closes = False, None
                continue
            if day in days:
                applies = True
                open_state, closes = False, None
                for start, end in spans:
                    if end > start and start <= minute < end or end <= start and minute >= start:
                        open_state = True
                        closes = _spoken_close(end)
            if previous_day in days:
                for start, end in spans:
                    if end <= start and minute < end:
                        applies = True
                        open_state, closes = True, _spoken_close(end)
        return (open_state, closes if open_state else None) if applies else (None, None)
    except (ValueError, IndexError):
        return None, None


def _parse_days(text: str) -> set[str]:
    days = ("Mo", "Tu", "We", "Th", "Fr", "Sa", "Su")
    result: set[str] = set()
    for part in text.split(","):
        if "-" in part:
            start, end = part.split("-", 1)
            i, j = days.index(start), days.index(end)
            result.update(days[i:j + 1] if i <= j else (*days[i:], *days[:j + 1]))
        elif part in days:
            result.add(part)
        else:
            raise ValueError("unsupported day")
    return result


def _minute(value: str) -> int:
    hour, minute = (int(piece) for piece in value.split(":"))
    if hour == 24 and minute == 0:
        return 1440
    if hour > 23 or minute > 59:
        raise ValueError("invalid time")
    return hour * 60 + minute


def _spoken_close(minute: int) -> str:
    if minute >= 1440:
        return "closes at midnight"
    hour24, minutes = divmod(minute, 60)
    hour12 = hour24 % 12 or 12
    return f"closes at {hour12}" if minutes == 0 else f"closes at {hour12}:{minutes:02d}"


def search(anchor: tuple[float, float], what: str | tuple[str, ...], now: float | None = None,
           tz: str | None = None, *, accuracy: float | None = None,
           anchor_kind: str = "you", anchor_name: str | None = None, metric: bool = False,
           client_id: str = "default") -> SearchResult:
    """Search expanding 1/3/10/30 mile rings, filtering only known-closed rows."""
    lat, lon = anchor
    kinds = (what,) if isinstance(what, str) else tuple(what)
    category = _what_label(kinds)
    if now is None:
        now = time.time()
    try:
        local_now = datetime.fromtimestamp(now, ZoneInfo(tz)) if tz else datetime.fromtimestamp(now).astimezone()
    except Exception:
        local_now = datetime.fromtimestamp(now).astimezone()
    try:
        with _connect() as conn:
            meta = conn.execute("SELECT bbox FROM meta LIMIT 1").fetchone()
            inside_coverage = False
            if meta and meta["bbox"]:
                bbox = json.loads(meta["bbox"])
                min_lon, min_lat, max_lon, max_lat = bbox
                inside_coverage = min_lat <= lat <= max_lat and min_lon <= lon <= max_lon
                if not inside_coverage:
                    result = SearchResult("outside", category, anchor_kind, anchor_name, anchor, accuracy, ())
                    _remember_results(client_id, result, now=now)
                    return result
            name_terms = [kind.split(":", 1)[1] for kind in kinds if kind.startswith("name:")]
            name_hit_ids: set[int] | None = None
            if name_terms:
                name_hit_ids = set()
                for term in name_terms:
                    escaped = '"' + term.replace('"', '""') + '"'
                    try:
                        matches = conn.execute("SELECT rowid FROM places_fts WHERE places_fts MATCH ?", (escaped,)).fetchall()
                    except sqlite3.Error:
                        matches = []
                    name_hit_ids.update(int(row[0]) for row in matches)
            found: dict[int, dict[str, Any]] = {}
            for miles in (1, 3, 10, 30):
                radius_km = miles * MILES_TO_KM
                dlat = radius_km / 110.574
                dlon = radius_km / max(1.0, 111.320 * math.cos(math.radians(lat)))
                rows = conn.execute(
                    """SELECT p.* FROM places p JOIN places_rtree r ON r.id=p.id
                       WHERE r.min_lat<=? AND r.max_lat>=? AND r.min_lon<=? AND r.max_lon>=?""",
                    (lat + dlat, lat - dlat, lon + dlon, lon - dlon),
                ).fetchall()
                for row in rows:
                    place = dict(row)
                    if not _matches(place, kinds, name_hit_ids):
                        continue
                    dist = distance_miles(lat, lon, place["lat"], place["lon"])
                    if dist > miles:
                        continue
                    status, closes = opening_status(place.get("hours"), local_now)
                    if status is False:
                        continue
                    place["distance_miles"] = dist
                    place["open_now"] = status
                    place["closes_at"] = closes
                    found[place["id"]] = place
                ordered = sorted(found.values(), key=lambda p: (p["distance_miles"], p["open_now"] is not True))
                if len(ordered) >= 3:
                    break
            ordered = sorted(found.values(), key=lambda p: (p["distance_miles"], p["open_now"] is not True))
            if not ordered:
                # Distinguish a gap in data from an empty category only when
                # no imported object of any kind lies within the maximum ring.
                any_rows = _count_near(conn, lat, lon, 30 * MILES_TO_KM)
                result = SearchResult("none" if (inside_coverage or any_rows) else "outside", category,
                                      anchor_kind, anchor_name, anchor, accuracy, ())
            else:
                result = SearchResult("ok", category, anchor_kind, anchor_name, anchor, accuracy,
                                      tuple(ordered[:5]))
    except (OSError, sqlite3.Error, ValueError, KeyError):
        result = SearchResult("unavailable", category, anchor_kind, anchor_name, anchor, accuracy, ())
    _remember_results(client_id, result, now=now)
    return result


def _count_near(conn: sqlite3.Connection, lat: float, lon: float, radius_km: float) -> bool:
    dlat = radius_km / 110.574
    dlon = radius_km / max(1.0, 111.320 * math.cos(math.radians(lat)))
    row = conn.execute(
        """SELECT p.lat,p.lon FROM places p JOIN places_rtree r ON r.id=p.id
           WHERE r.min_lat<=? AND r.max_lat>=? AND r.min_lon<=? AND r.max_lon>=? LIMIT 1""",
        (lat + dlat, lat - dlat, lon + dlon, lon - dlon),
    ).fetchone()
    return bool(row and _distance_km(lat, lon, row["lat"], row["lon"]) <= radius_km)


def _matches(place: dict[str, Any], kinds: tuple[str, ...], name_hit_ids: set[int] | None = None) -> bool:
    cat, sub, cuisine = (str(place.get(k) or "").casefold() for k in ("cat", "sub", "cuisine"))
    name = str(place.get("name") or "").casefold()
    cuisines = {part.strip() for part in re.split(r"[;,]", cuisine) if part.strip()}
    for kind in kinds:
        key = kind.casefold()
        if key.startswith("name:") and name_hit_ids is not None and place.get("id") in name_hit_ids:
            return True
        if key in {cat, sub}:
            return True
        if key == "restaurant" and (sub in {"restaurant", "fast_food"} or cat == "restaurant"):
            return True
        if key == "grocery" and (cat == "shop" and sub in {"supermarket", "convenience", "grocery"}):
            return True
        if key.startswith("cuisine:") and key.split(":", 1)[1] in cuisines:
            return True
    return False


def _what_label(kinds: tuple[str, ...]) -> str:
    if kinds in (("cafe",), ("cafe", "cuisine:coffee_shop")):
        return "coffee"
    if kinds == ("restaurant", "fast_food"):
        return "restaurants"
    if kinds == ("hospital", "clinic"):
        return "urgent care"
    if kinds == ("charging_station",):
        return "EV charging"
    if kinds == ("fuel",):
        return "gas stations"
    if kinds == ("grocery",):
        return "grocery stores"
    if kinds == ("atm",):
        return "ATMs"
    if kinds == ("cuisine:chinese",):
        return "Chinese restaurants"
    if kinds == ("bar", "pub"):
        return "bars"
    if len(kinds) == 1:
        return kinds[0].split(":", 1)[-1].replace("_", " ")
    return ", ".join(kinds)


def has_name_hit(anchor: tuple[float, float], name: str, radius_miles: float = 30.0) -> bool:
    """Require a local FTS match for free-form brand/name requests."""
    term = name.strip()
    if not term:
        return False
    lat, lon = anchor
    radius_km = radius_miles * MILES_TO_KM
    dlat = radius_km / 110.574
    dlon = radius_km / max(1.0, 111.320 * math.cos(math.radians(lat)))
    escaped = '"' + term.replace('"', '""') + '"'
    try:
        with _connect() as conn:
            rows = conn.execute(
                """SELECT p.lat,p.lon FROM places_fts f JOIN places p ON p.id=f.rowid
                   JOIN places_rtree r ON r.id=p.id WHERE places_fts MATCH ?
                   AND r.min_lat<=? AND r.max_lat>=? AND r.min_lon<=? AND r.max_lon>=? LIMIT 100""",
                (escaped, lat + dlat, lat - dlat, lon + dlon, lon - dlon),
            ).fetchall()
        return any(_distance_km(lat, lon, row["lat"], row["lon"]) <= radius_km for row in rows)
    except (OSError, sqlite3.Error):
        return False


def spoken_answer(result: SearchResult, *, metric: bool = False) -> str:
    if result.status == "outside":
        return "I don't have maps for where you are."
    if result.status == "unavailable":
        return "I can't search the local places map right now."
    anchor = ("Near home" if result.anchor_kind == "home" else
              f"Near {result.anchor_name}" if result.anchor_kind == "named" and result.anchor_name else
              "Roughly near you" if result.anchor_kind == "you" and result.accuracy and result.accuracy > 1000 else
              "Near you")
    if not result.places:
        return f"I couldn't find any {result.what} within 30 miles."
    pieces = []
    for place in result.places[:3]:
        item = f"{place['name']}, {format_distance(place['distance_miles'], metric)}"
        if place.get("open_now") is True:
            item += ", " + (place.get("closes_at") or "open now")
        pieces.append(item)
    conjunction = " and " if len(pieces) > 1 else ""
    body = "; ".join(pieces[:-1]) + conjunction + pieces[-1] if pieces else ""
    count_note = f"I found {len(pieces)} place{'' if len(pieces) == 1 else 's'}: " if len(pieces) < 3 else ""
    return f"{anchor}: {count_note}{body}."


def _remember_results(client_id: str, result: SearchResult, *, now: float | None = None) -> None:
    now = time.time() if now is None else now
    _LAST_RESULTS[str(client_id)] = (now, result)
    for key, (timestamp, _) in list(_LAST_RESULTS.items()):
        if now - timestamp > 600:
            _LAST_RESULTS.pop(key, None)


def last_results(client_id: str = "default", max_age_s: float = 600.0, *, now: float | None = None) -> SearchResult | None:
    saved = _LAST_RESULTS.get(str(client_id))
    if saved is None or (time.time() if now is None else now) - saved[0] > max_age_s:
        return None
    return saved[1]


def render_list_card(result: SearchResult, *, metric: bool = False) -> bytes:
    """Render the current result list as a 466x466 baseline JPEG."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (466, 466), "black")
    draw = ImageDraw.Draw(image)
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    bold_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    def face(path, size):
        # No DejaVu on the machine (slim containers, macOS): Pillow's bundled face, as glance_cards does.
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            try:
                return ImageFont.load_default(size=size)  # Pillow >= 10.1
            except TypeError:
                return ImageFont.load_default()

    title_font, row_font = face(bold_path, 29), face(font_path, 25)
    label = result.what.split(",", 1)[0].replace("_", " ").replace("cafe", "coffee").title()
    anchor = "home" if result.anchor_kind == "home" else (result.anchor_name if result.anchor_kind == "named" else "you")
    title = _fit_inside_circle(draw, f"{label} near {anchor}", title_font, 225, 42, 20)
    draw.text((233 - draw.textbbox((0, 0), title, font=title_font)[2] / 2, 42), title, font=title_font, fill="white")
    y = 108
    for index, place in enumerate(result.places[:5], 1):
        name = _fit_inside_circle(draw, f"{index}. {str(place.get('name') or 'Place')}", row_font, 233, y + 11, 21)
        distance = format_distance(place["distance_miles"], metric)
        mark = "  • Open now" if place.get("open_now") is True else ""
        detail_font = face(font_path, 18)
        detail = _fit_inside_circle(draw, f"{distance}{mark}", detail_font, 233, y + 34, 15)
        name_x = 233 - draw.textbbox((0, 0), name, font=row_font)[2] / 2
        detail_x = 233 - draw.textbbox((0, 0), detail, font=detail_font)[2] / 2
        draw.text((name_x, y), name, font=row_font, fill="white")
        draw.text((detail_x, y + 27), detail, font=detail_font, fill="white")
        y += 53
    import io
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=82, optimize=True, progressive=False, subsampling=2)
    return out.getvalue()


def _fit_inside_circle(draw: Any, text: str, font: Any, center_x: int, baseline_y: int, margin: int) -> str:
    radius = 223
    half = math.sqrt(max(0, radius * radius - (baseline_y - 233) ** 2)) - margin
    maximum = max(0, int(half * 2))
    candidate = text
    while candidate and draw.textbbox((0, 0), candidate, font=font)[2] > maximum:
        candidate = candidate[:-2].rstrip() + "…" if len(candidate) > 2 else ""
    return candidate
