from __future__ import annotations

import sqlite3
import sys
import json
import io
from datetime import datetime, timezone

import pytest


@pytest.fixture(autouse=True)
def _restore_framework_module_stubs():
    before = {name: module for name, module in sys.modules.items()
              if name == "speech_to_speech" or name.startswith("speech_to_speech.")}
    yield
    for name in [name for name in sys.modules
                 if name == "speech_to_speech" or name.startswith("speech_to_speech.")]:
        sys.modules.pop(name, None)
    sys.modules.update(before)


def _fixture_db(path):
    with sqlite3.connect(path) as db:
        db.executescript("""
          CREATE TABLE places(id INTEGER PRIMARY KEY, osm TEXT, name TEXT, cat TEXT, sub TEXT,
            cuisine TEXT, brand TEXT, lat REAL, lon REAL, hours TEXT, street TEXT,
            housenumber TEXT, city TEXT, phone TEXT);
          CREATE VIRTUAL TABLE places_rtree USING rtree(id,min_lat,max_lat,min_lon,max_lon);
          CREATE VIRTUAL TABLE places_fts USING fts5(name,brand,cuisine,content='places',content_rowid='id');
          CREATE TABLE localities(id INTEGER PRIMARY KEY,osm TEXT,name TEXT,name_fold TEXT,kind TEXT,
            lat REAL,lon REAL,population INTEGER,admin1 TEXT);
          CREATE VIRTUAL TABLE localities_rtree USING rtree(id,min_lat,max_lat,min_lon,max_lon);
          CREATE TABLE meta(source TEXT,pbf_date TEXT,bbox TEXT);
        """)
        db.execute("INSERT INTO meta VALUES('fixture','2026-12-03','[-74.2,40.5,-73.7,41.0]')")
        db.execute("INSERT INTO localities VALUES(1,'n/1','Testville','testville','town',40.7,-73.9,10000,'State')")
        db.execute("INSERT INTO localities_rtree VALUES(1,40.7,40.7,-73.9,-73.9)")
        cafes = [
            ("Closest Cafe", 40.7005, -73.9, "Mo-Su 00:00-23:59"),
            ("Second Cafe", 40.702, -73.9, "Mo-Su 00:00-23:59"),
            ("Closed Cafe", 40.703, -73.9, "Mo-Su off"),
            ("Third Cafe", 40.705, -73.9, "Mo-Su 00:00-23:59"),
            ("Fourth Cafe", 40.706, -73.9, "Mo-Su 00:00-23:59"),
        ]
        for name, lat, lon, hours in cafes:
            cur = db.execute("""INSERT INTO places(osm,name,cat,sub,cuisine,brand,lat,lon,hours,street,
                              housenumber,city,phone) VALUES('n/'||? ,?,'amenity','cafe','','',?,?,?,
                              'Main Street','1','Testville','')""", (name, name, lat, lon, hours))
            row_id = cur.lastrowid
            db.execute("INSERT INTO places_rtree VALUES(?,?,?,?,?)", (row_id, lat, lat, lon, lon))
        db.execute("INSERT INTO places_fts(places_fts) VALUES('rebuild')")


def test_near_me_turn_is_answered_by_the_server(tmp_path, monkeypatch):
    """Discriminator: the model request contains the server's local result."""
    import patches.test_stream_watchdog  # noqa: F401
    import patches.test_brain_control as brain_tests
    from patches import phone_context

    db_path = tmp_path / "places.sqlite"
    _fixture_db(db_path)
    monkeypatch.setenv("VOICE_PLACES_DB", str(db_path))
    monkeypatch.setenv("VOICE_DEFAULT_PLACE", "40.7000,-73.9000")
    monkeypatch.setenv("VOICE_PHONE_CONTEXT", "on")
    phone_context._state = None
    for name in ("_client_states", "_client_closed_at", "_geocode_cache"):
        value = getattr(phone_context, name, None)
        if hasattr(value, "clear"):
            value.clear()
    fix = {"lat": 40.7, "lon": -73.9, "accuracy": 10}
    if hasattr(phone_context, "_client_states"):
        phone_context.update(fix, client_id="turn-client")
    else:
        phone_context.update(fix)
    bc = brain_tests._make_brain_control(
        tmp_path, brains={"desk": {"available": True, "local": True}}
    )
    messages = brain_tests._serialize_turn(bc, "any coffee near me")
    note_indexes = [i for i, message in enumerate(messages)
                    if message.get("role") == "system" and "already looked this up" in str(message.get("content"))]
    user_index = next(i for i, message in enumerate(messages) if message.get("role") == "user")
    assert note_indexes and note_indexes[0] < user_index
    note = str(messages[note_indexes[0]]["content"])
    assert note.index("Closest Cafe") < note.index("Second Cafe") < note.index("Third Cafe")
    assert "Closed Cafe" not in note
    assert "miles" in note


def test_cloud_brain_gets_places_note_only_for_nearby_intents(tmp_path, monkeypatch):
    import patches.test_stream_watchdog  # noqa: F401
    import patches.test_brain_control as brain_tests

    db_path = tmp_path / "places.sqlite"
    _fixture_db(db_path)
    monkeypatch.setenv("VOICE_PLACES_DB", str(db_path))
    bc = brain_tests._make_brain_control(
        tmp_path, brains={"hosted": {"available": True, "local": False}}
    )

    assert bc._places_prompt("what is the capital of France", turn_key=1) == ""
    assert bc._places_prompt("coffee near me", turn_key=2) == "Places stay on local brains; switch brain to ask that."


def test_search_finds_nearest_open_results_and_ignores_closed(tmp_path, monkeypatch):
    from patches import places
    db_path = tmp_path / "places.sqlite"
    _fixture_db(db_path)
    monkeypatch.setenv("VOICE_PLACES_DB", str(db_path))
    result = places.search((40.7, -73.9), "cafe", now=1764781200, tz="UTC", anchor_kind="you")
    assert [place["name"] for place in result.places[:3]] == ["Closest Cafe", "Second Cafe", "Third Cafe"]
    assert places.spoken_answer(result).startswith("Near you:")
    assert "miles" in places.spoken_answer(result)


def test_category_search_uses_osm_tags_before_names(tmp_path, monkeypatch):
    from patches import places
    db_path = tmp_path / "tagged.sqlite"
    _fixture_db(db_path)
    with sqlite3.connect(db_path) as db:
        rows = [
            ("Place A", "amenity", "cafe", "coffee_shop", 40.7002, -73.9),
            ("Place B", "amenity", "restaurant", "pizza", 40.7003, -73.9),
            ("Place C", "amenity", "fuel", "", 40.7004, -73.9),
            ("Place D", "amenity", "restaurant", "sushi", 40.7005, -73.9),
            ("Place E", "amenity", "fast_food", "burger", 40.7006, -73.9),
        ]
        for name, cat, sub, cuisine, lat, lon in rows:
            cursor = db.execute("INSERT INTO places(name,cat,sub,cuisine,brand,lat,lon,hours) VALUES(?,?,?,?,?,?,?,?)",
                                (name, cat, sub, cuisine, "", lat, lon, "24/7"))
            db.execute("INSERT INTO places_rtree VALUES(?,?,?,?,?)", (cursor.lastrowid, lat, lat, lon, lon))
        db.execute("INSERT INTO places_fts(places_fts) VALUES('rebuild')")
    monkeypatch.setenv("VOICE_PLACES_DB", str(db_path))

    expected = {
        "cafe": "Place A", "cuisine:pizza": "Place B", "fuel": "Place C",
        "cuisine:sushi": "Place D", "cuisine:burger": "Place E",
    }
    for category, nearest in expected.items():
        result = places.search((40.7, -73.9), (category,), now=1764781200, tz="UTC")
        assert result.places[0]["name"] == nearest
        assert result.places[0]["distance_miles"] < 0.1


def test_empty_category_inside_coverage_is_not_outside_map(tmp_path, monkeypatch):
    from patches import places
    db_path = tmp_path / "places.sqlite"
    _fixture_db(db_path)
    monkeypatch.setenv("VOICE_PLACES_DB", str(db_path))
    result = places.search((40.71, -73.9), "charging_station", now=1764781200, tz="UTC")
    assert result.status == "none"
    assert places.spoken_answer(result) == "I couldn't find any EV charging within 30 miles."


def test_everyday_category_vocabulary_maps_to_osm_categories():
    from patches import turn_intents
    expected = {
        "coffee near me": ("cafe", "cuisine:coffee_shop"),
        "pizza near me": ("cuisine:pizza",),
        "gas station near me": ("fuel",),
        "drugstores near me": ("pharmacy",),
        "grocery stores near me": ("grocery",),
        "Chinese near me": ("cuisine:chinese",),
        "EV charging near me": ("charging_station",),
        "motels near me": ("hotel", "motel", "guest_house", "hostel"),
    }
    for query, kinds in expected.items():
        intent = turn_intents.parse_nearby(query)
        assert intent and intent.what == kinds, query


def test_real_new_jersey_golden_queries_when_database_is_available():
    import os
    from pathlib import Path
    from patches import places, turn_intents

    db = os.environ.get("VOICE_PLACES_GOLDEN_DB", "~/day-1203/places-nj.sqlite")
    db = str(Path(db).expanduser())
    if not Path(db).is_file():
        pytest.skip("New Jersey places database is not available")
    queries = {
        "coffee near me": 0.5, "pizza near me": 2, "gas station near me": 2,
        "pharmacy near me": 1, "bar near me": 1, "grocery near me": 2,
        "atm near me": 2, "park near me": 2, "sushi near me": 3,
        "burger near me": 3, "hotel near me": 3, "ev charging near me": 5,
        "tacos near me": 3, "bank near me": 2, "restaurant near me": 1,
    }
    original = os.environ.get("VOICE_PLACES_DB")
    os.environ["VOICE_PLACES_DB"] = db
    try:
        anchor = (40.7440, -74.0324)
        for utterance, max_miles in queries.items():
            intent = turn_intents.parse_nearby(utterance)
            assert intent, utterance
            result = places.search(anchor, intent.what, now=1764781200, tz="America/New_York")
            assert result.status == "ok" and result.places, (utterance, result.status)
            assert result.places[0]["distance_miles"] < max_miles, (utterance, result.places[0])
    finally:
        if original is None:
            os.environ.pop("VOICE_PLACES_DB", None)
        else:
            os.environ["VOICE_PLACES_DB"] = original


def test_server_can_answer_when_the_local_map_data_is_from(tmp_path, monkeypatch):
    import patches.test_stream_watchdog  # noqa: F401
    import patches.test_brain_control as brain_tests

    db_path = tmp_path / "places.sqlite"
    _fixture_db(db_path)
    monkeypatch.setenv("VOICE_PLACES_DB", str(db_path))
    control = brain_tests._make_brain_control(
        tmp_path, brains={"desk": {"available": True, "local": True}}
    )
    note = control._places_prompt("What date are your maps from?", turn_key=9)
    assert "2026-12-03" in note


def test_fewer_than_three_names_the_count_and_outside_area_has_no_maps(tmp_path, monkeypatch):
    from patches import places
    db_path = tmp_path / "places.sqlite"
    _fixture_db(db_path)
    monkeypatch.setenv("VOICE_PLACES_DB", str(db_path))
    result = places.search((40.7, -73.9), "cafe", now=1764781200, tz="UTC")
    short = places.SearchResult(result.status, result.what, result.anchor_kind, result.anchor_name,
                                result.anchor, result.accuracy, result.places[:2])
    assert "I found 2 places" in places.spoken_answer(short)
    outside = places.search((34.05, -118.25), "cafe", now=1764781200, tz="UTC")
    assert places.spoken_answer(outside) == "I don't have maps for where you are."


def test_state_suffix_disambiguates_locality_and_landmark_is_a_named_anchor(tmp_path, monkeypatch):
    from patches import places
    db_path = tmp_path / "places.sqlite"
    _fixture_db(db_path)
    with sqlite3.connect(db_path) as db:
        db.execute("UPDATE localities SET name='Denver', name_fold='denver', admin1='Colorado', lat=39.7, lon=-104.9 WHERE id=1")
        db.execute("INSERT INTO places(osm,name,cat,sub,cuisine,brand,lat,lon,hours) VALUES('n/999','Times Square','tourism','attraction','','',40.758,-73.985,'')")
        landmark_id = db.execute("SELECT id FROM places WHERE name='Times Square'").fetchone()[0]
        db.execute("INSERT INTO places_rtree VALUES(?,40.758,40.758,-73.985,-73.985)", (landmark_id,))
        db.execute("INSERT INTO places_fts(places_fts) VALUES('rebuild')")
    monkeypatch.setenv("VOICE_PLACES_DB", str(db_path))
    from patches.turn_intents import parse_nearby
    assert places.locality_named("Denver, Colorado")["name"] == "Denver"
    assert places.locality_named("Denver CO")["admin1"] == "Colorado"
    assert places.named_anchor("Times Square")["name"] == "Times Square"
    assert parse_nearby("pizza near Times Square", places.resolve_anchor).anchor_place == "Times Square"


def test_local_reverse_geocode_never_uses_http_when_database_answers(tmp_path, monkeypatch):
    from patches import phone_context, places
    db_path = tmp_path / "places.sqlite"
    _fixture_db(db_path)
    monkeypatch.setenv("VOICE_PLACES_DB", str(db_path))
    monkeypatch.setattr(places, "locality_near", lambda lat, lon: "Testville, State")
    monkeypatch.setitem(sys.modules, "requests", None)
    assert phone_context._reverse_geocode(40.7, -73.9) == "Testville, State"


def test_importer_builds_rtree_fts_and_localities_from_tiny_extract(tmp_path):
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "scripts"))
    from places_load import load

    source, target = tmp_path / "tiny.geojsonseq", tmp_path / "places.sqlite"
    features = [
        {"type": "Feature", "properties": {"@id": "node/1", "name": "Fixture Cafe", "amenity": "cafe",
          "cuisine": "coffee_shop", "brand": "Fixture Brand", "opening_hours": "Mo-Fr 08:00-18:00",
          "addr:street": "Main Street", "addr:housenumber": "4"},
         "geometry": {"type": "Point", "coordinates": [-73.9, 40.7]}},
        {"type": "Feature", "properties": {"@id": "node/2", "name": "Not Imported Parking", "amenity": "parking"},
         "geometry": {"type": "Point", "coordinates": [-73.9, 40.7]}},
        {"type": "Feature", "properties": {"@id": "node/3", "name": "Fixture Town", "place": "town", "population": "1200",
          "addr:state": "State"}, "geometry": {"type": "Point", "coordinates": [-73.91, 40.71]}},
        {"type": "Feature", "properties": {"@id": "way/4", "name": "Fixture Park", "leisure": "park"},
         "geometry": {"type": "Polygon", "coordinates": [[[-73.92,40.72],[-73.90,40.72],[-73.90,40.74],[-73.92,40.74],[-73.92,40.72]]]}},
    ]
    source.write_text("".join(json.dumps(feature) + "\n" for feature in features))
    assert load(str(source), str(target), "2026-12-03") == {"places": 2, "localities": 1}
    with sqlite3.connect(target) as db:
        assert db.execute("SELECT name FROM places ORDER BY name").fetchall() == [("Fixture Cafe",), ("Fixture Park",)]
        assert db.execute("SELECT pbf_date FROM meta").fetchone() == ("2026-12-03",)
        assert db.execute("SELECT count(*) FROM places_rtree").fetchone() == (2,)
        assert db.execute("SELECT count(*) FROM places_fts WHERE places_fts MATCH 'coffee'").fetchone() == (1,)
        assert db.execute("SELECT cuisine,brand,hours FROM places WHERE name='Fixture Cafe'").fetchone() == (
            "coffee_shop", "Fixture Brand", "Mo-Fr 08:00-18:00")
        indexes = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        assert {"places_category_idx", "places_hours_idx"} <= indexes


def test_importer_reads_top_level_feature_ids_and_keeps_all_rows(tmp_path):
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "scripts"))
    from places_load import load
    source, target = tmp_path / "without-property-ids.geojsonseq", tmp_path / "places.sqlite"
    features = [{"type": "Feature", "id": f"node/{i}", "properties": {"name": f"Cafe {i}", "amenity": "cafe"},
                 "geometry": {"type": "Point", "coordinates": [-73.9 + i / 10000, 40.7]}}
                for i in range(1, 6)]
    source.write_text("".join(json.dumps(feature) + "\n" for feature in features))
    assert load(str(source), str(target), "2026-12-03") == {"places": 5, "localities": 0}
    with sqlite3.connect(target) as db:
        assert db.execute("SELECT count(*) FROM places").fetchone() == (5,)


def test_importer_fails_when_more_than_one_percent_of_rows_lack_osm_id(tmp_path):
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "scripts"))
    from places_load import load
    source, target = tmp_path / "missing-ids.geojsonseq", tmp_path / "places.sqlite"
    features = [{"type": "Feature", **({"id": f"node/{i}"} if i < 5 else {}),
                 "properties": {"name": f"Cafe {i}", "amenity": "cafe"},
                 "geometry": {"type": "Point", "coordinates": [-73.9 + i / 10000, 40.7]}}
                for i in range(1, 6)]
    source.write_text("".join(json.dumps(feature) + "\n" for feature in features))
    with pytest.raises(ValueError, match="lack an OSM id"):
        load(str(source), str(target), "2026-12-03")


def test_list_card_is_a_small_baseline_466_jpeg(tmp_path, monkeypatch):
    from PIL import Image
    from patches import places
    db_path = tmp_path / "places.sqlite"
    _fixture_db(db_path)
    monkeypatch.setenv("VOICE_PLACES_DB", str(db_path))
    result = places.search((40.7, -73.9), "cafe", now=1764781200, tz="UTC")
    jpeg = places.render_list_card(result)
    image = Image.open(io.BytesIO(jpeg))
    assert len(jpeg) <= 90000
    assert image.format == "JPEG" and image.size == (466, 466)
    assert "progressive" not in image.info


def test_opening_hours_subset_handles_weekdays_and_past_midnight():
    from patches.places import opening_status
    monday_late = datetime(2026, 11, 30, 23, 0, tzinfo=timezone.utc)
    tuesday_early = datetime(2026, 12, 1, 1, 0, tzinfo=timezone.utc)
    tuesday_midday = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    assert opening_status("Mo 22:00-02:00", monday_late)[0] is True
    assert opening_status("Mo 22:00-02:00", tuesday_early)[0] is True
    assert opening_status("Mo 22:00-02:00; Tu off", tuesday_early)[0] is False
    assert opening_status("Mo-Fr 09:00-17:00", tuesday_midday)[0] is True
    assert opening_status("PH unknown syntax", tuesday_midday)[0] is None


def test_opening_hours_later_rules_and_public_holiday_clauses():
    from patches.places import opening_status
    monday_midday = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
    monday_evening = datetime(2026, 11, 30, 20, 0, tzinfo=timezone.utc)
    sunday_midday = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    assert opening_status("Mo-Su 09:00-22:00; Su off", monday_midday)[0] is True
    assert opening_status("Mo-Su 09:00-22:00; Su off", sunday_midday)[0] is False
    assert opening_status("Mo-Su 09:00-22:00; Mo off", monday_midday)[0] is False
    assert opening_status("PH off; Mo 09:00-17:00", monday_midday)[0] is True
    assert opening_status("PH; Mo 09:00-17:00", monday_midday)[0] is True
    assert opening_status("Mo 09:00-21:00", monday_evening)[1] == "closes at 9"


def test_last_results_are_scoped_to_client():
    from patches import places
    from patches.places import SearchResult
    result_a = SearchResult("ok", "coffee", "you", None, (40.0, -73.0), None, ())
    result_b = SearchResult("ok", "park", "you", None, (41.0, -73.0), None, ())
    places._remember_results("client-a", result_a, now=100.0)
    places._remember_results("client-b", result_b, now=100.0)
    assert places.last_results("client-a", now=101.0) == result_a
    assert places.last_results("client-b", now=101.0) == result_b


def test_followup_note_uses_saved_place_for_detail_and_direction():
    from patches.brain_control import BrainControl
    from patches.places import SearchResult
    result = SearchResult("ok", "coffee", "you", None, (40.0, -73.0), None,
        ({"name": "Cafe One", "lat": 40.01, "lon": -73.0, "distance_miles": 0.7,
          "street": "Main Street", "housenumber": "12", "cuisine": "coffee", "hours": "Mo-Fr 09:00-17:00"},))
    detail = BrainControl._places_followup_note(type("Follow", (), {"kind": "detail", "ordinal": 1})(), result)
    direction = BrainControl._places_followup_note(type("Follow", (), {"kind": "direction", "ordinal": 1})(), result)
    assert "Cafe One" in detail and "12 Main Street" in detail
    assert "0.7 miles" in direction and "north" in direction


def test_nearby_fallback_tool_is_off_without_database_and_armed_with_it(tmp_path, monkeypatch):
    import types
    from patches import phone_context
    pkg = sys.modules.get("speech_to_speech")
    if pkg is None:
        pkg = types.ModuleType("speech_to_speech")
        sys.modules["speech_to_speech"] = pkg
    pkg.phone_context = phone_context
    monkeypatch.setitem(sys.modules, "speech_to_speech.phone_context", phone_context)
    monkeypatch.delenv("VOICE_PLACES_DB", raising=False)
    monkeypatch.setenv("VOICE_TOOLS", "nearby")
    monkeypatch.setenv("VOICE_TOOLS_DIR", "")
    from patches import voice_tools
    monkeypatch.setattr(voice_tools, "_voice_controller", type("Brain", (), {"_location_context_allowed": lambda self: True})())
    assert "nearby" not in [tool["name"] for tool in voice_tools.get_tool_defs()]
    db_path = tmp_path / "places.sqlite"
    db_path.touch()
    monkeypatch.setenv("VOICE_PLACES_DB", str(db_path))
    assert "nearby" in [tool["name"] for tool in voice_tools.get_tool_defs()]


def test_nearby_tool_is_hidden_and_refused_for_cloud_brain(tmp_path, monkeypatch):
    from patches import voice_tools
    db = tmp_path / "places.sqlite"
    db.touch()
    monkeypatch.setenv("VOICE_PLACES_DB", str(db))
    monkeypatch.setattr(voice_tools, "_voice_controller", type("Cloud", (), {"_location_context_allowed": lambda self: False})())
    assert "nearby" not in [tool["name"] for tool in voice_tools.get_tool_defs()]
    assert "only on a local brain" in voice_tools._run_nearby("coffee")
    monkeypatch.setattr(voice_tools, "_voice_controller", type("Local", (), {"_location_context_allowed": lambda self: True})())
    assert "nearby" in [tool["name"] for tool in voice_tools.get_tool_defs()]


def test_nearby_tool_refuses_cloud_brain_when_called_directly(tmp_path, monkeypatch):
    from patches import voice_tools
    from patches import phone_context
    package = sys.modules.get("speech_to_speech")
    if package is None:
        package = __import__("types").ModuleType("speech_to_speech")
        monkeypatch.setitem(sys.modules, "speech_to_speech", package)
    package.phone_context = phone_context
    monkeypatch.setitem(sys.modules, "speech_to_speech.phone_context", phone_context)
    monkeypatch.setattr(voice_tools, "phone_context", phone_context)
    db = tmp_path / "places.sqlite"
    db.touch()
    monkeypatch.setenv("VOICE_PLACES_DB", str(db))
    monkeypatch.setattr(voice_tools, "_voice_controller", type("Cloud", (), {"_location_context_allowed": lambda self: False})())
    monkeypatch.setattr(voice_tools, "_ARMED_NAMES", set())
    assert voice_tools._run_nearby("coffee") == "Nearby places are available only on a local brain."


def test_cloud_and_memory_off_local_serialize_places_privacy_note(tmp_path, monkeypatch):
    import patches.test_stream_watchdog  # noqa: F401
    import patches.test_brain_control as brain_tests
    from patches import phone_context
    db = tmp_path / "places.sqlite"
    _fixture_db(db)
    monkeypatch.setenv("VOICE_PLACES_DB", str(db))
    monkeypatch.setenv("VOICE_MEMORY", "off")
    monkeypatch.setenv("VOICE_DEFAULT_PLACE", "40.7000,-73.9000")
    phone_context._state = None
    phone_context._client_states.clear()
    phone_context._client_closed_at.clear()
    cloud = brain_tests._make_brain_control(tmp_path, brains={"cloud": {"available": True}})
    local = brain_tests._make_brain_control(tmp_path, brains={"desk": {"available": True, "local": True}})
    cloud_messages = brain_tests._serialize_turn(cloud, "coffee near me")
    local_messages = brain_tests._serialize_turn(local, "coffee near me")
    assert "Places stay on local brains" in str(cloud_messages)
    assert "already looked this up" in str(local_messages)


def test_nearby_tool_round_reuses_search_and_card_once(tmp_path, monkeypatch):
    import patches.test_stream_watchdog  # noqa: F401
    import patches.test_brain_control as brain_tests
    from patches import phone_context, client_media, places
    db = tmp_path / "places.sqlite"
    _fixture_db(db)
    monkeypatch.setenv("VOICE_PLACES_DB", str(db))
    monkeypatch.setenv("VOICE_DEFAULT_PLACE", "40.7000,-73.9000")
    phone_context._state = None
    phone_context._client_states.clear()
    calls = []
    client_media.register_broadcast(lambda msgs: calls.append(msgs) or True)
    bc = brain_tests._make_brain_control(tmp_path, brains={"desk": {"available": True, "local": True}})
    original = places.search
    monkeypatch.setattr(places, "search", lambda *a, **k: calls.append("search") or original(*a, **k))
    bc._places_prompt("coffee near me", turn_key=1)
    bc._finish_places_turn()  # intermediate tool round must keep intent alive
    bc._places_prompt("coffee near me", turn_key=1)
    assert calls.count("search") == 1
    assert sum(isinstance(item, list) for item in calls) == 1
    card = next(item for item in calls if isinstance(item, list))
    assert card[0]["caption"] == "coffee near you" and card[0]["source"] == "nearby"
    bc._places_prompt("coffee near me", turn_key=2)
    assert calls.count("search") == 2
    client_media.register_broadcast(None)


def test_phone_context_prunes_client_grace_and_ages_legacy_state(monkeypatch):
    from patches import phone_context
    now = [1000.0]
    monkeypatch.setattr(phone_context.time, "time", lambda: now[0])
    monkeypatch.setenv("VOICE_PHONE_CONTEXT", "on")
    phone_context._state = None
    phone_context._client_states.clear()
    phone_context._client_closed_at.clear()
    for i in range(50):
        phone_context.update({"lat": 40.0, "lon": -73.0}, client_id=f"client-{i}")
        phone_context.note_client_closed(f"client-{i}")
    now[0] += phone_context._PLACES_DISCONNECT_GRACE_S + 1
    # Cleanup is driven by updates and disconnects, not by a nearby query.
    phone_context.note_client_closed("not-present")
    phone_context.update({"lat": 41.0, "lon": -72.0}, client_id="fresh")
    assert set(phone_context._client_states) == {"fresh"}
    assert not phone_context._client_closed_at
    assert phone_context.state_for_places() is not None
    phone_context.note_client_closed("fresh")
    phone_context.update({"lat": 40.0, "lon": -73.0})
    now[0] += phone_context._PLACES_DISCONNECT_GRACE_S + 1
    assert phone_context.state_for_places() is None
