from datetime import datetime, timezone
import time

import pytest

from patches import memory_extract


def test_build_messages_skips_voice_checks_and_keeps_reply_as_context():
    turns = [
        {"text": "Can you hear me?", "tools": [], "prev_reply": ""},
        {"text": "I like jazz", "tools": [], "prev_reply": "The weather is sunny."},
    ]
    messages = memory_extract.build_messages(turns, [], 1796400000, "UTC")
    prompt = "\n".join(m["content"] for m in messages)
    assert "Can you hear me?" not in prompt
    assert "I like jazz" in prompt
    assert "context only, never a source of facts" in prompt
    assert "The weather is sunny." in prompt
    assert "Return []" in prompt


def test_all_skipped_turns_make_empty_extraction_prompt():
    assert memory_extract.build_messages(
        [{"text": "Testing, can you hear me?", "tools": [], "prev_reply": ""}], [], 0, "UTC") == []
    assert memory_extract.build_messages(
        [{"text": "Check the battery", "tools": ["get_device_battery"], "prev_reply": ""}], [], 0, "UTC") == []


def test_decide_requires_verbatim_evidence_and_drops_blocked_names():
    turns = [{"text": "I like jazz", "tools": [], "prev_reply": ""}]
    candidates = [
        {"text": "The owner likes jazz", "kind": "lasting", "tier": "fact", "evidence": "I like jazz"},
        {"text": "The owner likes opera", "kind": "lasting", "tier": "fact", "evidence": "I like opera"},
        {"text": "The owner likes Sample Persona", "kind": "lasting", "tier": "fact", "evidence": "I like jazz"},
        {"text": "The AI is called Sample Persona", "kind": "lasting", "tier": "fact", "evidence": "I like jazz"},
    ]
    decisions = memory_extract.decide(candidates, turns, [], 0, "UTC", {"Sample Persona"})
    assert [d["op"] for d in decisions] == ["suggest", "drop", "drop", "drop"]
    assert decisions[1]["reason"] == "evidence not found"
    assert set(decisions[0]) == {"op", "reason", "text", "tier", "kind", "valid_until", "evidence", "replaces_id"}


def test_decide_forces_temporary_and_deduplicates_active_and_suggested():
    turns = [{"text": "I'm in Porto this week", "tools": [], "prev_reply": ""}]
    candidate = {"text": "The owner is in Porto this week", "kind": "lasting", "tier": "fact",
                 "evidence": "I'm in Porto this week"}
    result = memory_extract.decide([candidate], turns, [], 1796400000, "UTC", set())[0]
    assert result["op"] == "save" and result["kind"] == "temporary"
    rows = [{"id": 7, "text": candidate["text"], "kind": "lasting", "source": "said", "status": "suggested"}]
    result = memory_extract.decide([candidate], turns, rows, 1796400000, "UTC", set())[0]
    assert result["op"] == "drop" and result["reason"] == "already remembered"


def test_repeated_lasting_suggestion_in_a_later_session_confirms_it(monkeypatch):
    monkeypatch.setenv("VOICE_MEMORY_SESSION_GAP_S", "60")
    now = 1796400000
    text = "The owner likes home cooking"
    result = memory_extract.decide(
        [{"text": text, "kind": "lasting", "tier": "fact", "evidence": "I like home cooking"}],
        [{"text": "I like home cooking", "tools": [], "prev_reply": ""}],
        [{"id": 9, "text": text, "kind": "lasting", "source": "extract", "status": "suggested",
          "tier": "fact", "created": now - 61}], now, "UTC", set())[0]
    assert result["op"] == "save" and result["replaces_id"] == 9


def test_protected_replace_target_becomes_a_suggestion():
    text = "The owner likes the New York Knicks every season"
    turns = [{"text": "I like the New York Knicks every season", "tools": [], "prev_reply": ""}]
    result = memory_extract.decide(
        [{"text": text, "kind": "lasting", "tier": "fact", "evidence": turns[0]["text"], "replaces_id": 3}],
        turns, [{"id": 3, "text": "The owner likes the New York Knicks", "source": "panel", "status": "active",
                 "tier": "fact", "kind": "lasting"}], 1796400000, "UTC", set())[0]
    assert result["op"] == "suggest" and result["replaces_id"] == 3


def test_absolutize_dates_uses_fixed_timezone_date():
    now = datetime(2026, 12, 4, 12, tzinfo=timezone.utc).timestamp()
    assert memory_extract.absolutize_dates("going home tomorrow", now, "UTC") == "going home on Sat Dec 5, 2026"
    assert memory_extract.absolutize_dates("in Porto this week", now, "UTC") == "in Porto the week of Nov 30, 2026"


def test_superseding_suggestion_is_not_auto_confirmed_by_extraction(monkeypatch):
    monkeypatch.setenv("VOICE_MEMORY_SESSION_GAP_S", "0")
    now = time.time()
    turns = [{"text": "I live in Lisbon now", "tools": [], "prev_reply": ""}]
    candidate = {"text": "The owner lives in Lisbon", "tier": "fact", "kind": "lasting",
                 "evidence": "I live in Lisbon now", "replaces_id": None}
    rows = [{"id": 3, "text": "The owner lives in Porto", "tier": "fact", "kind": "lasting",
             "source": "said", "status": "active"},
            {"id": 4, "text": "The owner lives in Lisbon", "tier": "fact", "kind": "lasting",
             "source": "extract", "status": "suggested", "created": now - 5000, "supersedes": 3}]
    result = memory_extract.decide([candidate], turns, rows, now, "UTC", set())[0]
    assert result["reason"] != "confirmed in a later conversation"
    assert result["op"] != "save"


def test_decide_clears_lasting_expiry_and_defaults_past_temporary_expiry(monkeypatch):
    from datetime import datetime, timezone
    now = datetime(2026, 12, 4, 12, tzinfo=timezone.utc).timestamp()
    turns = [{"text": "I like hiking"}, {"text": "I'm traveling to Rome"}]
    candidates = [
        {"text": "The owner likes hiking", "kind": "lasting", "valid_until": "2026-12-31", "evidence": "I like hiking"},
        {"text": "The owner is traveling to Rome", "kind": "temporary", "valid_until": "2020-01-01", "evidence": "traveling to Rome"},
    ]
    results = memory_extract.decide(candidates, turns, [], now, "UTC", set())
    assert results[0]["valid_until"] is None
    assert results[1]["valid_until"] > now


def test_temporary_kind_wins_over_style_backstop():
    now = time.time()
    result = memory_extract.decide(
        [{"text": "The owner wants to talk to the landlord tomorrow", "tier": "fact", "kind": "temporary",
          "valid_until": None, "evidence": "talk to the landlord tomorrow"}],
        [{"text": "I'll talk to the landlord tomorrow"}], [], now, "UTC", set())[0]
    assert result["kind"] == "temporary"
    assert result["tier"] == "fact"


def test_explicit_iso_date_means_end_of_day_in_timezone():
    from datetime import datetime, timezone
    now = datetime(2026, 12, 4, 12, tzinfo=timezone.utc).timestamp()
    result = memory_extract.decide(
        [{"text": "The owner is visiting Porto", "kind": "temporary", "valid_until": "2026-12-08",
          "evidence": "visiting Porto"}],
        [{"text": "I'm visiting Porto"}], [], now, "America/New_York", set())[0]
    until = datetime.fromtimestamp(result["valid_until"], timezone.utc)
    assert until.isoformat() == "2026-12-09T05:00:00+00:00"


def test_parse_candidates_strips_reasoning_and_markdown_fences():
    assert memory_extract.parse_candidates('<think>ignore</think>```json\n[{"text":"x"}]\n```') == [{"text": "x"}]


def test_skill_mode_turn_is_not_used_to_decide_candidate():
    candidate = {"text": "The owner likes traffic jokes", "kind": "lasting", "tier": "fact",
                 "evidence": "I like traffic jokes"}
    decisions = memory_extract.decide(
        [candidate], [{"text": "I like traffic jokes", "tools": ["skill_mode"], "prev_reply": ""}], [], 0, "UTC", set())
    assert decisions[0]["op"] == "drop"


@pytest.mark.parametrize("cue", ["tonight", "tomorrow", "today", "currently", "right now", "staying at", "traveling"])
def test_temporary_cues_are_deterministic(cue):
    text = f"I am {cue} Porto"
    candidate = {"text": f"The owner is {cue} Porto", "kind": "lasting", "tier": "fact", "evidence": text}
    result = memory_extract.decide([candidate], [{"text": text, "tools": [], "prev_reply": ""}], [], 1796400000, "UTC", set())[0]
    assert result["kind"] == "temporary"


def _one(text, kind, turn, prev_reply=""):
    turns = [{"text": turn, "tools": [], "prev_reply": prev_reply}]
    cand = [{"text": text, "kind": kind, "tier": "fact", "evidence": turn}]
    return memory_extract.decide(cand, turns, [], 1796400000, "UTC", set())[0]


@pytest.mark.parametrize("turn,text", [
    ("Zorvik blandu.", "The owner's name is Zorvik."),                       # garbled speech, no owner in it
    ("Honestly a total clown.", "The owner considers themselves a clown."),  # banter aimed elsewhere
    ("huge opera fan, loves the Lakers", "The owner is a huge opera fan."),  # a read-back, no first person
])
def test_fact_needs_the_owner_speaking_about_themselves(turn, text):
    d = _one(text, "lasting", turn)
    assert d["op"] == "drop" and d["reason"] == "not about the owner"


def test_agreeing_reply_counts_as_the_owner_speaking():
    d = _one("The owner likes home cooking.", "lasting", "Yep, nothing like home cooking.", "Home food beats takeout.")
    assert d["op"] == "suggest"


def test_name_needs_a_naming_frame():
    assert _one("The owner's name is Sam.", "lasting", "I think Sam would like this.")["reason"] == "no naming frame"
    assert _one("The owner's name is Sam.", "lasting", "My name is Sam.")["op"] == "suggest"


def test_complaint_about_an_answer_is_not_a_fact():
    turn = "No, you gave me places near Boston and now you're giving me Chicago."
    d = _one("The owner is located near Boston.", "lasting", turn)
    assert d["op"] == "drop" and d["reason"] == "complaint about an answer"


def test_style_instruction_is_not_gated_by_first_person():
    d = _one("The owner wants short answers.", "style", "Short answers, please.")
    assert d["op"] == "save" and d["kind"] == "style"
