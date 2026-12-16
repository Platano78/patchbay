"""The memory save-offer: system context notes never feed it, and an offer is not repeated every turn.

Field report 2026-12-06: every reply on every home-context device ended with the same offer to remember
a fact that was suggested days earlier. The offer was a stored suggestion that nothing ever retired, not
the location note; these tests pin both halves."""
from __future__ import annotations

import time

import pytest

from patches import client_hello, memory_extract
from patches.memory_store import MemoryStore, parse_memory_intent
from patches.test_client_hello import hello

FACT = "The owner connects via Wi-Fi to the AI when at home."
ASK = "ask once"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for var in ("VOICE_MEMORY_OFFER_MAX", "VOICE_MEMORY_REOFFER_S", "VOICE_MEMORY_SESSION_GAP_S"):
        monkeypatch.delenv(var, raising=False)
    client_hello.reset_for_tests()
    yield
    client_hello.reset_for_tests()


def _origin(context, **fields):
    fields.setdefault("name", "Desk")
    assert client_hello.update(7, hello(device_id="device-1", context=context, **fields))
    client_hello.note_ptt(7, "down")
    return client_hello.origin_for_turn()


def _notes():
    out = []
    for context in ("home", "on_the_go"):
        for phone_shared in (True, False):
            out.append(client_hello.location_note(_origin(context), True, phone_shared))
    out.append(client_hello.location_note(
        _origin("home", relay={"by": "phone", "camera": False, "context": "on_the_go"}), True, True))
    notes = [n for n in out if n]
    assert len(notes) == 5
    return notes


# ── 1. a system context note is never material the memory pass mines ──────────

def test_location_note_never_reaches_the_extraction_input():
    from patches.test_stream_watchdog import _make_handler
    for note in _notes():
        seen = []

        class Chat:
            def to_transformers_chat(self):
                return [{"role": "system", "content": "Persona."},
                        {"role": "assistant", "content": "Morning."},
                        {"role": "user", "content": "What's the weather like?"}]

        handler = _make_handler(memory_prompt_provider=lambda _u: "",
                                memory_turn_observer=lambda utterance, prev_reply: seen.append((utterance, prev_reply)),
                                location_note_provider=lambda note=note: note)
        messages = handler._serialize(Chat())
        assert any(note in str(m["content"]) for m in messages), "the note must still reach the model"
        assert seen == [("What's the weather like?", "Morning.")]
        prompt = "\n".join(m["content"] for m in memory_extract.build_messages(
            [{"text": s[0], "tools": [], "prev_reply": s[1]} for s in seen], [], 1796400000, "UTC"))
        assert note not in prompt and "home Wi-Fi" not in prompt


def test_candidate_quoting_a_context_note_is_dropped():
    turns = [{"text": "What's the weather like?", "tools": [], "prev_reply": ""}]
    for note in _notes():
        candidate = {"text": FACT, "tier": "fact", "kind": "lasting", "evidence": note}
        (decision,) = memory_extract.decide([candidate], turns, [], 1796400000, "UTC", set())
        assert decision["op"] == "drop"
        # even an evidence quote cut from the note's wording is not a user turn
        candidate["evidence"] = "at home on the home Wi-Fi"
        (decision,) = memory_extract.decide([candidate], turns, [], 1796400000, "UTC", set())
        assert decision["op"] == "drop"


# ── 2. an offer that was ignored is not repeated every turn ───────────────────

def _store(tmp_path):
    store = MemoryStore(tmp_path / "offer.sqlite")
    store.add(FACT, "fact", "extract", status="suggested")
    return store


def _asks(store, marks):
    return [ASK in store.dynamic_block(user_turn_mark=m) for m in marks]


def test_ignored_offer_is_not_repeated_in_later_conversations(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_MEMORY_SESSION_GAP_S", "0.05")
    with _store(tmp_path) as store:
        first = _asks(store, [10])
        time.sleep(0.1)                       # a new conversation starts after the gap
        second = _asks(store, [20])
        assert first == [True]
        assert second == [False], "an offer made once and ignored must not come back at the next conversation"


def test_ignored_offer_survives_a_service_restart(tmp_path):
    with _store(tmp_path) as store:
        assert _asks(store, [10]) == [True]
    for turn in range(3):                      # restarts: fresh process state, same database
        with MemoryStore(tmp_path / "offer.sqlite") as store:
            assert _asks(store, [10 + turn]) == [False]


def test_offer_may_return_after_the_cooldown_but_only_up_to_the_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_MEMORY_SESSION_GAP_S", "0.05")
    monkeypatch.setenv("VOICE_MEMORY_REOFFER_S", "0.2")
    monkeypatch.setenv("VOICE_MEMORY_OFFER_MAX", "2")
    with _store(tmp_path) as store:
        seen = []
        for mark in (10, 20, 30, 40):
            time.sleep(0.25)
            seen += _asks(store, [mark])
        assert seen == [True, True, False, False]


def test_declined_offer_stays_declined(tmp_path):
    with _store(tmp_path) as store:
        assert _asks(store, [10]) == [True]
        store.resolve_ask("no", 11, "said")
        assert not store.list()["suggested"]
        again = store.add(FACT, "fact", "extract", status="suggested")      # the extractor finds it again
        assert again["action"] != "suggested"
        assert not store.list()["suggested"] and not store.list()["active"]
        assert _asks(store, [30, 31, 32]) == [False, False, False]


def test_declined_fact_can_still_be_remembered_on_request(tmp_path):
    with _store(tmp_path) as store:
        _asks(store, [10]); store.resolve_ask("no", 11, "said")
        kind, body = parse_memory_intent("Remember that I connect via Wi-Fi to the AI when at home.")
        assert kind == "remember"
        saved = store.add("The owner connects via Wi-Fi to the AI when at home.", "fact", "said")
        assert saved["action"] == "saved"
        assert [r["text"] for r in store.list()["active"]] == [FACT]


# ── 3. the memory feature itself is intact ────────────────────────────────────

def test_genuine_new_fact_is_offered_once_then_confirmed_by_yes(tmp_path):
    with MemoryStore(tmp_path / "new.sqlite") as store:
        row = store.add("The owner likes home cooking", "fact", "extract", status="suggested")
        assert row["action"] == "suggested"
        store._last_dynamic_at = time.time() + 1
        assert _asks(store, [10]) == [True]
        assert _asks(store, [11, 12, 13]) == [False, False, False]
        store._ask_pending = (row["id"], 10)
        assert store.resolve_ask("yes", 11, "said").startswith("Saved:")
        assert [r["text"] for r in store.list()["active"]] == ["The owner likes home cooking"]


def test_explicit_remember_saves_immediately(tmp_path):
    with MemoryStore(tmp_path / "said.sqlite") as store:
        assert parse_memory_intent("Remember that I take my coffee black.") == ("remember", "I take my coffee black.")
        assert store.add("The owner takes their coffee black.", "fact", "said")["action"] == "saved"
        assert len(store.list()["active"]) == 1


# ── 4. whole path: the brain's per-turn prompt on a home-context device ───────

def test_home_context_device_is_not_offered_the_same_fact_every_turn(tmp_path, monkeypatch):
    import patches.test_brain_control as bt
    monkeypatch.setenv("VOICE_MEMORY_DB", str(tmp_path / "memory.sqlite"))
    monkeypatch.setenv("VOICE_MEMORY_SESSION_GAP_S", "0.05")
    with MemoryStore() as seed:
        seed.add(FACT, "fact", "extract", status="suggested")
    from patches import brain_control
    monkeypatch.setattr(brain_control.voice_tools, "_USER_UTTERANCES", 0, raising=False)
    asked = []
    for session in range(3):                   # three devices / restarts, each saying it is home
        origin = _origin("home", name=f"Dev{session}")
        assert "home Wi-Fi" in client_hello.location_note(origin, True, True)
        bc = bt._make_brain_control(tmp_path, brains={"desk": {"available": True, "local": True}})
        time.sleep(0.1)
        for turn in range(3):
            brain_control.voice_tools._USER_UTTERANCES += 1
            asked.append(ASK in bc._memory_prompt("What's the weather?")["notes"])
    assert sum(asked) <= 1, asked


# ── 5. review fixes ───────────────────────────────────────────────────────────

def _expiring(monkeypatch):
    monkeypatch.setenv("VOICE_MEMORY_SUGGEST_DAYS", "0.000003")   # a suggestion expires after about 0.26 s
    monkeypatch.setenv("VOICE_MEMORY_SESSION_GAP_S", "0.05")
    monkeypatch.setenv("VOICE_MEMORY_REOFFER_S", "0")


def test_offer_history_follows_the_fact_not_the_row(tmp_path, monkeypatch):
    """An unanswered suggestion expires after a week and the extractor re-finds the fact under a new id."""
    _expiring(monkeypatch)
    asks = 0
    with MemoryStore(tmp_path / "cycle.sqlite") as store:
        for cycle in range(6):
            store.add(FACT, "fact", "extract", status="suggested")
            time.sleep(0.07)
            asks += ASK in store.dynamic_block(user_turn_mark=100 + cycle * 10)
            time.sleep(0.3)                                  # unanswered: the suggestion expires
        assert asks == 2
        spent = store.add(FACT, "fact", "extract", status="suggested")
        assert spent["action"] == "offered already" and not store.list()["suggested"]


def test_spent_fact_matches_by_the_stores_similarity_rule(tmp_path, monkeypatch):
    _expiring(monkeypatch)
    monkeypatch.setenv("VOICE_MEMORY_OFFER_MAX", "1")
    with MemoryStore(tmp_path / "sim.sqlite") as store:
        store.add(FACT, "fact", "extract", status="suggested")
        time.sleep(0.07)
        assert ASK in store.dynamic_block(user_turn_mark=10)
        time.sleep(0.3)
        store._sweep()
        reworded = store.add("The owner connects to the AI over Wi-Fi when at home.", "fact", "extract", status="suggested")
        assert reworded["action"] == "offered already"


@pytest.mark.parametrize("value, first_offer_made", [("0", False), ("1", True), ("inf", True), ("nan", True),
                                                      ("-3", True), ("abc", True), ("", True), ("1e400", True)])
def test_offer_cap_parsing_never_raises_and_zero_means_never(tmp_path, monkeypatch, value, first_offer_made):
    monkeypatch.setenv("VOICE_MEMORY_OFFER_MAX", value)
    monkeypatch.setenv("VOICE_MEMORY_SESSION_GAP_S", "0.05")
    monkeypatch.setenv("VOICE_MEMORY_REOFFER_S", "0")
    with _store(tmp_path) as store:
        assert (ASK in store.dynamic_block(user_turn_mark=10)) is first_offer_made
        time.sleep(0.1)
        store.dynamic_block(user_turn_mark=20)           # the second look is where a bad cap used to raise


def test_offer_instruction_rides_every_request_of_the_turn_but_counts_once(tmp_path, monkeypatch):
    """A tool round builds the prompt twice for one user turn; the spoken reply is the later request."""
    import json
    with _store(tmp_path) as store:
        first = store.dynamic_block(user_turn_mark=10)       # request that ends in a tool call
        second = store.dynamic_block(user_turn_mark=10)      # request that produces the spoken reply
        assert ASK in first and ASK in second
        states = [json.loads(r["value"]) for r in store.db.execute("SELECT value FROM meta WHERE key LIKE 'offer:%'")]
        assert [s["n"] for s in states] == [1]
        assert ASK not in store.dynamic_block(user_turn_mark=11)


def test_pending_ask_survives_a_restart(tmp_path):
    with _store(tmp_path) as store:
        assert ASK in store.dynamic_block(user_turn_mark=10)
    with MemoryStore(tmp_path / "offer.sqlite") as store:    # restart: turn marks start over
        assert store.resolve_ask("yes", 1, "said").startswith("Saved:")
        assert [r["text"] for r in store.list()["active"]] == [FACT]
    with MemoryStore(tmp_path / "offer.sqlite") as store:
        assert store.resolve_ask("yes", 1, "said") is None   # answered once; nothing left pending


def test_pending_ask_no_after_restart_declines(tmp_path):
    with _store(tmp_path) as store:
        store.dynamic_block(user_turn_mark=10)
    with MemoryStore(tmp_path / "offer.sqlite") as store:
        store.resolve_ask("no", 1, "said")
        assert not store.list()["suggested"] and not store.list()["active"]


def test_pending_ask_expires_like_the_in_memory_one(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_MEMORY_SESSION_GAP_S", "0.05")
    with _store(tmp_path) as store:
        store.dynamic_block(user_turn_mark=10)
    time.sleep(0.1)
    with MemoryStore(tmp_path / "offer.sqlite") as store:
        assert store.resolve_ask("yes", 1, "said") is None
        assert not store.list()["active"]


def test_a_declined_long_fact_blocks_a_one_word_variant_but_not_short_different_facts(tmp_path):
    """Same 0.8 similarity as the store's active-row dedupe: documented trade-off in docs/memory.md."""
    long_a = "The owner takes the morning train from Metuchen to Penn Station every weekday and then walks to the office"
    long_b = long_a.replace("Metuchen", "Edison")
    with MemoryStore(tmp_path / "dec.sqlite") as store:
        store.add(long_a, "fact", "extract", status="suggested")
        _asks(store, [10]); store.resolve_ask("no", 11, "said")
        assert store.add(long_b, "fact", "extract", status="suggested")["action"] == "declined earlier"
        store.add("The owner likes tea", "fact", "extract", status="suggested")
        _asks(store, [20]); store.resolve_ask("no", 21, "said")
        assert store.add("The owner likes coffee", "fact", "extract", status="suggested")["action"] == "suggested"
