#!/usr/bin/env python3
"""Build a compact, queryable places SQLite database from GeoJSONSeq."""
from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable

AMENITIES = {
    "restaurant", "fast_food", "cafe", "bar", "pub", "fuel", "charging_station",
    "pharmacy", "bank", "atm", "toilets", "post_office", "library", "cinema",
    "theatre", "hospital", "clinic", "doctors", "dentist", "veterinary", "police",
    "car_wash", "car_rental", "marketplace", "ice_cream",
}
TOURISM = {"hotel", "motel", "guest_house", "hostel", "attraction", "museum", "viewpoint",
           "zoo", "theme_park", "gallery", "camp_site"}
LEISURE = {"park", "playground", "fitness_centre", "sports_centre"}
LOCALITIES = {"city", "town", "village", "hamlet", "suburb", "neighbourhood"}
DROP_AMENITY = {"parking", "parking_space"}


def _centroid(geometry: dict[str, Any]) -> tuple[float, float] | None:
    kind, coords = geometry.get("type"), geometry.get("coordinates")
    if kind == "Point" and len(coords) >= 2:
        return float(coords[1]), float(coords[0])
    if kind == "Polygon" and coords:
        return _ring_centroid(coords[0])
    if kind == "MultiPolygon" and coords:
        rings = [p[0] for p in coords if p]
        if rings:
            return _ring_centroid(max(rings, key=lambda ring: abs(_ring_area(ring))))
    return None


def _ring_area(ring: list[list[float]]) -> float:
    return sum(ring[i][0] * ring[i + 1][1] - ring[i + 1][0] * ring[i][1]
               for i in range(len(ring) - 1)) / 2 if len(ring) >= 4 else 0.0


def _ring_centroid(ring: list[list[float]]) -> tuple[float, float] | None:
    if len(ring) < 4:
        return None
    area2 = 0.0
    cx = cy = 0.0
    for i in range(len(ring) - 1):
        x1, y1 = ring[i][:2]
        x2, y2 = ring[i + 1][:2]
        cross = x1 * y2 - x2 * y1
        area2 += cross
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross
    if abs(area2) < 1e-12:
        return sum(p[1] for p in ring[:-1]) / (len(ring) - 1), sum(p[0] for p in ring[:-1]) / (len(ring) - 1)
    return cy / (3 * area2), cx / (3 * area2)


def _identity(feature: dict[str, Any]) -> tuple[str, str]:
    props = feature.get("properties") or {}
    raw_type = str(props.get("@type") or props.get("type") or "n")
    raw_id = str(feature.get("id") or props.get("@id") or props.get("osm_id") or props.get("id") or "")
    if "/" in raw_id:
        raw_type, raw_id = raw_id.split("/", 1)
    elif raw_id and raw_id[0:1].casefold() in {"n", "w", "r", "a"} and raw_id[1:].lstrip("-").isdigit():
        raw_type, raw_id = raw_id[0], raw_id[1:]
    return raw_type[:1], raw_id


def _feature_rows(feature: dict[str, Any]) -> tuple[tuple[Any, ...] | None, tuple[Any, ...] | None]:
    props = feature.get("properties") or {}
    tags = props.get("tags") if isinstance(props.get("tags"), dict) else props
    name = str(tags.get("name") or "").strip()
    point = _centroid(feature.get("geometry") or {})
    if point is None:
        return None, None
    lat, lon = point
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None, None
    osm_type, osm_id = _identity(feature)
    osm = f"{osm_type}/{osm_id}" if osm_id else ""
    place_kind = str(tags.get("place") or "")
    locality = None
    if name and place_kind in LOCALITIES:
        population = _number(tags.get("population"))
        locality = (osm, name, place_kind, lat, lon, population, _admin1(tags))
    if not name:
        return None, locality
    category = None
    sub = ""
    for tag, allowed in (("shop", None), ("amenity", AMENITIES), ("tourism", TOURISM), ("leisure", LEISURE)):
        value = str(tags.get(tag) or "").casefold()
        if value and (allowed is None or value in allowed) and value not in DROP_AMENITY:
            category, sub = tag, value
            break
    if category is None:
        return None, locality
    street = tags.get("addr:street") or ""
    housenumber = tags.get("addr:housenumber") or ""
    city = tags.get("addr:city") or tags.get("addr:town") or tags.get("addr:village") or ""
    row = (osm, name, category, sub, tags.get("cuisine", ""), tags.get("brand", ""), lat, lon,
           tags.get("opening_hours", ""), street, housenumber, city, tags.get("phone", ""))
    return row, locality


def _number(value: Any) -> int | None:
    try:
        return int(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return None


def _admin1(tags: dict[str, Any]) -> str:
    return str(tags.get("addr:state") or tags.get("is_in:state") or tags.get("state") or "")


def _read_features(stream: Iterable[str]):
    for line in stream:
        line = line.strip()
        if line:
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid GeoJSONSeq record: {exc}") from exc


def load(input_path: str, output_path: str, pbf_date: str = "unknown") -> dict[str, int]:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    for stale in target.parent.glob(f".{target.name}.*.building"):
        try:
            if stale.is_file() and stale.stat().st_mtime < time.time() - 86400:
                stale.unlink()
        except FileNotFoundError:
            pass
    fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".building", dir=target.parent)
    os.close(fd)
    counts = {"places": 0, "localities": 0}
    identity_stats = {"eligible": 0, "missing": 0}
    min_lat, min_lon, max_lat, max_lon = 90.0, 180.0, -90.0, -180.0
    try:
        conn = sqlite3.connect(temp_name)
        try:
            conn.execute("PRAGMA journal_mode=OFF")
            conn.execute("PRAGMA synchronous=OFF")
            conn.executescript("""
                CREATE TABLE places(id INTEGER PRIMARY KEY, osm TEXT UNIQUE, name TEXT NOT NULL,
                  cat TEXT NOT NULL, sub TEXT, cuisine TEXT, brand TEXT, lat REAL NOT NULL, lon REAL NOT NULL,
                  hours TEXT, street TEXT, housenumber TEXT, city TEXT, phone TEXT);
                CREATE INDEX places_category_idx ON places(cat,sub);
                CREATE INDEX places_hours_idx ON places(hours);
                CREATE VIRTUAL TABLE places_rtree USING rtree(id,min_lat,max_lat,min_lon,max_lon);
                CREATE VIRTUAL TABLE places_fts USING fts5(name,brand,cuisine,content='places',content_rowid='id');
                CREATE TABLE localities(id INTEGER PRIMARY KEY,osm TEXT UNIQUE,name TEXT NOT NULL,
                  name_fold TEXT NOT NULL,kind TEXT NOT NULL,lat REAL NOT NULL,lon REAL NOT NULL,
                  population INTEGER,admin1 TEXT);
                CREATE VIRTUAL TABLE localities_rtree USING rtree(id,min_lat,max_lat,min_lon,max_lon);
                CREATE TABLE meta(source TEXT,pbf_date TEXT,bbox TEXT);
            """)
            with open(input_path, "r", encoding="utf-8") as src:
                for feature in _read_features(src):
                    place, locality = _feature_rows(feature)
                    identity_stats["eligible"] += 1
                    if not _identity(feature)[1]:
                        identity_stats["missing"] += 1
                    if place:
                        cur = conn.execute("""INSERT OR IGNORE INTO places
                          (osm,name,cat,sub,cuisine,brand,lat,lon,hours,street,housenumber,city,phone)
                          VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""", place)
                        if cur.rowcount:
                            row_id = cur.lastrowid
                            conn.execute("INSERT INTO places_rtree VALUES(?,?,?,?,?)",
                                         (row_id, place[6], place[6], place[7], place[7]))
                            counts["places"] += 1
                            min_lat, min_lon = min(min_lat, place[6]), min(min_lon, place[7])
                            max_lat, max_lon = max(max_lat, place[6]), max(max_lon, place[7])
                    if locality:
                        cur = conn.execute("""INSERT OR IGNORE INTO localities
                          (osm,name,name_fold,kind,lat,lon,population,admin1) VALUES(?,?,?,?,?,?,?,?)""",
                          (locality[0], locality[1], locality[1].casefold(), *locality[2:]))
                        if cur.rowcount:
                            row_id = cur.lastrowid
                            conn.execute("INSERT INTO localities_rtree VALUES(?,?,?,?,?)",
                                         (row_id, locality[3], locality[3], locality[4], locality[4]))
                            counts["localities"] += 1
            if identity_stats["eligible"] and identity_stats["missing"] / identity_stats["eligible"] > 0.01:
                raise ValueError(
                    f"{identity_stats['missing']} of {identity_stats['eligible']} GeoJSON features lack an OSM id "
                    "(more than 1%); export with osmium export --add-unique-id=type_id"
                )
            conn.execute("INSERT INTO places_fts(places_fts) VALUES('rebuild')")
            bbox = json.dumps([min_lon, min_lat, max_lon, max_lat] if counts["places"] else [])
            conn.execute("INSERT INTO meta VALUES(?,?,?)", ("OpenStreetMap", pbf_date, bbox))
            conn.commit()
        finally:
            conn.close()
        with open(temp_name, "rb") as built:
            os.fsync(built.fileno())
        os.replace(temp_name, target)
        directory_fd = os.open(target.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return counts
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="GeoJSONSeq file from osmium export")
    parser.add_argument("output", help="destination SQLite database")
    parser.add_argument("--pbf-date", default="unknown")
    args = parser.parse_args()
    try:
        counts = load(args.input, args.output, args.pbf_date)
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"places_load: {exc}", file=sys.stderr)
        return 1
    print(f"loaded {counts['places']} places and {counts['localities']} localities into {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
