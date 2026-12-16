"""Unit tests for voice_tools.py's knowledge lane -- QMD content retrieval,
collection filtering, the QMD+Genesis fan-out, and the Faulkner decision tool.

Run from repo root: python3 -m pytest patches/test_voice_tools.py -v

voice_tools.py's only speech_to_speech import is `from speech_to_speech import
phone_context`, so the REAL patches/phone_context module is aliased in as that
name before importing it -- same pattern as test_phone_context.py's
_install_voice_tools_stub(). No live service is contacted: every test replaces
voice_tools._mcp_call, the single choke point through which all three backends
(QMD, Agent Genesis, Faulkner-DB) are reached.

The regression these tests exist for: _run_knowledge_lookup used to return
"<title> in <file>" for the top three hits and NO document content whatsoever,
so the LLM answered the user's question from three filenames and confabulated
the rest.
"""

from __future__ import annotations

import logging
import os
os.environ["VOICE_AGENT_NAMES"] = "Scout,Hermes"


import sys
import time
import types

import pytest

from patches import client_status, phone_context
from patches.memory_store import MemoryStore


def _install_voice_tools_stub():
    pkg = sys.modules.get("speech_to_speech")
    if pkg is None:
        pkg = types.ModuleType("speech_to_speech")
        sys.modules["speech_to_speech"] = pkg
    sys.modules["speech_to_speech.phone_context"] = phone_context
    pkg.phone_context = phone_context
    sys.modules["speech_to_speech.client_status"] = client_status
    pkg.client_status = client_status


_install_voice_tools_stub()


@pytest.fixture
def _restore_framework_stubs():
    before = {name: module for name, module in sys.modules.items()
              if name == "speech_to_speech" or name.startswith("speech_to_speech.")}
    yield
    for name in [name for name in sys.modules
                 if name == "speech_to_speech" or name.startswith("speech_to_speech.")]:
        sys.modules.pop(name, None)
    sys.modules.update(before)

from patches import voice_tools as vt  # noqa: E402


def test_delegation_uses_only_the_exact_typed_turn_utterance(monkeypatch):
    monkeypatch.setattr(vt, "_USER_UTTERANCE_TEXT", {})
    monkeypatch.setattr(vt, "_USER_UTTERANCES", 0)
    vt.note_user_utterance("previous spoken request", "turn_old", 0)
    token = vt._ACTIVITY_TURN_CONTEXT.set(("turn_new", 0))
    try:
        result = vt.execute_for_turn("delegate_to_hermes", {"task": "new typed request"}, "turn_new", 0)
    finally:
        vt._ACTIVITY_TURN_CONTEXT.reset(token)
    assert "original words" in result


def test_recall_includes_all_active_core_memories_without_keyword_overlap(tmp_path):
    with MemoryStore(tmp_path / "memory.sqlite") as store:
        store.add("The owner is a big New York Knicks fan and also roots for the Mets and the New York Giants", "core", "said")
        store.add("The owner enjoys jazz", "core", "said")
        store.add("The owner has a dentist appointment Tuesday", "fact", "said")
        vt.configure_memory(store)
        answer = vt._memory_recall("You know what my favorite teams are?")
        assert "Knicks" in answer and "Mets" in answer and "Giants" in answer
        assert "enjoys jazz" in answer
    vt.configure_memory(None)


def test_memory_tool_refresh_preserves_confirm_state_and_skips_probes(monkeypatch):
    sentinel = ("confirm_action", "door")
    monkeypatch.setattr(vt, "_CONFIRM_CONFIRMED", sentinel)
    monkeypatch.setattr(vt, "_MEMORY_DB", object())
    monkeypatch.setattr(vt, "_probe", lambda *a, **k: (_ for _ in ()).throw(AssertionError("probe called")))
    monkeypatch.setattr(vt, "_probe_health", lambda *a, **k: (_ for _ in ()).throw(AssertionError("probe called")))
    current = [{"type": "function", "name": "web_search"}]
    refreshed = vt.refresh_memory_tool_defs(current)
    names = [item["name"] for item in refreshed]
    assert names == ["web_search", "remember", "forget", "recall", "undo_memory"]
    assert vt._CONFIRM_CONFIRMED == sentinel


def test_brain_switch_refreshes_nearby_tool_in_both_directions(tmp_path, monkeypatch, _restore_framework_stubs):
    import patches.test_stream_watchdog  # noqa: F401
    import patches.test_brain_control as brain_tests
    from patches import brain_control

    db_path = tmp_path / "places.sqlite"
    db_path.write_text("present")
    monkeypatch.setenv("VOICE_PLACES_DB", str(db_path))
    monkeypatch.setenv("VOICE_TOOLS", "nearby")
    monkeypatch.setattr(vt, "_probe", lambda *args, **kwargs: False)
    monkeypatch.setattr(vt, "_probe_health", lambda *args, **kwargs: False)
    monkeypatch.setattr(vt, "_MEMORY_DB", None)
    monkeypatch.setattr(brain_control, "voice_tools", vt)
    brains = {
        "desk": {"available": True, "local": True},
        "hosted": {"available": True, "local": False},
    }
    bc = brain_tests._make_brain_control(
        tmp_path, runtime_config=brain_tests._FakeRuntimeConfig(), brains=brains
    )
    vt.set_voice_controller(bc)
    bc.runtime_config.session.tools = vt.get_tool_defs()
    bc.tools_armed_names = [tool["name"] for tool in bc.runtime_config.session.tools]
    bc.tools_armed = len(bc.tools_armed_names)
    monkeypatch.setattr(bc, "_set_brain", lambda name: setattr(bc, "active_brain", name) or (True, ""))

    bc._config_set({"brain": "hosted"})
    assert "nearby" not in [tool["name"] for tool in bc.runtime_config.session.tools]
    assert "nearby" not in bc.tools_armed_names
    assert "nearby" not in vt._ARMED_NAMES

    bc._config_set({"brain": "desk"})
    assert "nearby" in [tool["name"] for tool in bc.runtime_config.session.tools]
    assert "nearby" in bc.tools_armed_names
    assert "nearby" in vt._ARMED_NAMES


# ── helpers ──────────────────────────────────────────────────────────────

def _qmd_query_result(hits):
    """Shape returned by QMD's `query` tool (structuredContent.results)."""
    return {"structuredContent": {"results": hits}}


def _qmd_get_result(text):
    """Shape returned by QMD's `get` tool -- the text lives under
    content[0].resource.text, NOT content[0].text. Verified against the live
    server; reading content[0].text yields an empty string."""
    return {"content": [{"type": "resource", "resource": {"text": text}}]}


def _hit(file, title, line=10):
    return {"file": file, "title": title, "line": line, "score": 1.0}


class _Router:
    """Stands in for _mcp_call, recording every call and replying per-tool."""

    def __init__(self, handlers):
        self.handlers = handlers
        self.calls = []

    def __call__(self, url, tool, arguments, timeout_s):
        self.calls.append({"url": url, "tool": tool, "args": arguments})
        handler = self.handlers.get(tool)
        if handler is None:
            return {}
        return handler(arguments) if callable(handler) else handler


class _FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if not (200 <= self.status_code < 300):
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class _FakeHTTP:
    """Minimal stand-in for httpx.Client covering the plain-REST backends.
    Genesis is reached with real httpx rather than _mcp_call, so it needs its
    own seam."""

    def __init__(self, post=None, get=None):
        self._post = post
        self._get = get
        self.posts = []
        self.gets = []

    def __call__(self, *args, **kwargs):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, url, json=None, **kwargs):
        self.posts.append({"url": url, "json": json})
        if callable(self._post):
            return self._post(url, json)
        if isinstance(self._post, Exception):
            raise self._post
        return _FakeResponse(self._post)

    def get(self, url, **kwargs):
        self.gets.append({"url": url})
        if isinstance(self._get, Exception):
            raise self._get
        return _FakeResponse(None, status=self._get if self._get else 200)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    """Default every test to QMD-only with no gateway configured."""
    monkeypatch.setattr(vt, "_GENESIS_ARMED", False)
    monkeypatch.setattr(vt, "_GENESIS_URL", "")
    monkeypatch.setattr(vt, "_ARMED_NAMES", set())
    monkeypatch.setattr(vt, "_KNOWLEDGE_COLLECTIONS", [], raising=False)
    monkeypatch.setattr(vt, "_KNOWLEDGE_EXCLUDE", [], raising=False)
    monkeypatch.setattr(vt, "_ALL_COLLECTIONS", None, raising=False)
    monkeypatch.setattr(vt, "_COLLECTIONS_NOTES_LOGGED", set(), raising=False)
    monkeypatch.setenv("VOICE_KNOWLEDGE_NAMES", "off")  # never read the host's real names file
    yield


def _arm_genesis(monkeypatch, post):
    """Arm the Genesis lane and route its HTTP through a fake client. `post`
    is the JSON body it should answer with, a callable, or an Exception."""
    monkeypatch.setattr(vt, "_GENESIS_ARMED", True)
    monkeypatch.setattr(vt, "_GENESIS_URL", "http://localhost:8080")
    fake = _FakeHTTP(post=post)
    monkeypatch.setattr(vt.httpx, "Client", fake)
    return fake


def _genesis_payload(*docs):
    """Shape returned by Agent Genesis POST /search -- `document` is the raw
    conversation text, already readable, so there is no second content fetch."""
    return {"results_count": len(docs), "results": [{"id": "x", "document": d} for d in docs]}


# ── the regression: real content, not titles ─────────────────────────────

def test_knowledge_lookup_returns_document_content_not_titles():
    body = (
        "The echo gate scores incoming audio against the last TTS frame and "
        "drops it when the correlation clears the threshold."
    )
    vt._mcp_call = _Router({
        "query": _qmd_query_result([_hit("knowledge-base/notes.md", "Echo gate")]),
        "get": _qmd_get_result(body),
    })

    out = vt._run_knowledge_lookup("echo gate")

    assert "scores incoming audio" in out, "document content must be returned"
    assert "correlation clears the threshold" in out
    # The old implementation returned exactly this and nothing else.
    assert out != "Echo gate in knowledge-base/notes.md"


def _doc(n, marks=None):
    """An n-line document; `marks` maps 1-based line numbers to text."""
    marks = marks or {}
    return "\n".join(marks.get(i, f"filler row {i}") for i in range(1, n + 1))


def test_excerpt_falls_back_to_the_hit_line_when_no_term_occurs():
    router = _Router({
        "query": _qmd_query_result([_hit("kb/a.md", "A", line=100)]),
        "get": _qmd_get_result(_doc(200, {100: "LINE-100-MARK", 94: "SIX-BEFORE"})),
    })
    vt._mcp_call = router

    lane = vt._qmd_lane("anything")

    get_call = next(c for c in router.calls if c["tool"] == "get")
    assert get_call["args"]["file"] == "kb/a.md"
    assert get_call["args"]["maxLines"] == vt._GET_FETCH_LINES == 4000
    # lineNumbers must be off or every line arrives prefixed "100: ".
    assert get_call["args"]["lineNumbers"] is False
    assert "SIX-BEFORE" in lane[0], "fallback keeps the old start: hit line - 6"
    assert "LINE-100-MARK" in lane[0]


def test_hit_line_near_start_of_file_clamps_to_line_one():
    vt._mcp_call = _Router({
        "query": _qmd_query_result([_hit("kb/a.md", "A", line=2)]),
        "get": _qmd_get_result("first line\nsecond line"),
    })
    assert "first line" in vt._qmd_lane("q")[0]


def test_excerpt_window_picks_the_phrase_over_qmds_line():
    # QMD's line (665) is a vector chunk about something else; the phrase
    # sits at line 1 and 3 lines of topic text follow it.
    body = _doc(700, {1: "The echo gate drops audio", 2: "echo gate threshold detail", 665: "unrelated vector chunk"})
    vt._mcp_call = _Router({
        "query": _qmd_query_result([_hit("kb/a.md", "A", line=665)]),
        "get": _qmd_get_result(body),
    })

    out = vt._qmd_lane("how does the echo gate work")[0]

    assert "echo gate drops audio" in out
    assert "unrelated vector chunk" not in out


def test_excerpt_window_picks_the_densest_window_in_a_long_document():
    marks = {3000: "echo gate once", 3500: "the echo gate", 3501: "echo gate again", 3502: "echo gate third"}
    vt._mcp_call = _Router({
        "query": _qmd_query_result([_hit("kb/a.md", "A", line=5)]),
        "get": _qmd_get_result(_doc(3600, marks)),
    })
    out = vt._qmd_lane("echo gate")[0]
    assert "echo gate third" in out and "echo gate once" not in out


def test_excerpt_start_helper():
    lines = [f"row {i}" for i in range(50)]
    lines[30] = "alpha beta here"
    assert vt._excerpt_start(lines, "alpha beta", {"alpha", "beta"}) == 30 - vt._WINDOW_LEAD
    assert vt._excerpt_start(lines, "zzz", {"zzz"}) is None
    assert vt._excerpt_start([], "x", set()) is None


def test_mcp_text_reads_resource_block_and_text_block():
    """Guards the exact shape bug that made the first implementation return
    empty excerpts: QMD's get() wraps content in a `resource` block."""
    assert vt._mcp_text(_qmd_get_result("hello")) == "hello"
    assert vt._mcp_text({"content": [{"type": "text", "text": "plain"}]}) == "plain"
    assert vt._mcp_text({}) == ""


# ── collection filtering ─────────────────────────────────────────────────

def test_query_has_no_collections_filter_by_default():
    router = _Router({
        "query": _qmd_query_result([_hit("kb/a.md", "A")]),
        "get": _qmd_get_result("body"),
    })
    vt._mcp_call = router

    vt._run_knowledge_lookup("q")

    first_query = next(c for c in router.calls if c["tool"] == "query")
    assert "collections" not in first_query["args"]
    assert vt._KNOWLEDGE_COLLECTIONS == []


def test_collections_env_override_is_honoured(monkeypatch):
    monkeypatch.setenv("VOICE_KNOWLEDGE_COLLECTIONS", " notes , specs,, ")
    assert vt._knowledge_collections_from_env() == ["notes", "specs"]
    monkeypatch.setenv("VOICE_KNOWLEDGE_COLLECTIONS", "  ")
    assert vt._knowledge_collections_from_env() == []
    monkeypatch.delenv("VOICE_KNOWLEDGE_COLLECTIONS")
    assert vt._knowledge_collections_from_env() == []

    router = _Router({"query": _qmd_query_result([_hit("kb/a.md", "A")]), "get": _qmd_get_result("body")})
    vt._mcp_call = router
    monkeypatch.setattr(vt, "_KNOWLEDGE_COLLECTIONS", ["notes", "specs"])
    vt._qmd_lane("q")
    assert next(c for c in router.calls if c["tool"] == "query")["args"]["collections"] == ["notes", "specs"]


def _status_result(*names):
    return {"structuredContent": {"collections": [{"name": n} for n in names]}}


def _exclude_router(*names, status=None):
    return _Router({
        "status": _status_result(*names) if status is None else status,
        "query": _qmd_query_result([_hit("kb/a.md", "A")]),
        "get": _qmd_get_result("body"),
    })


def _query_collections(router):
    return [c["args"].get("collections") for c in router.calls if c["tool"] == "query"]


def test_exclude_env_parsing(monkeypatch):
    monkeypatch.setenv("VOICE_KNOWLEDGE_EXCLUDE", " alpha , beta,, ")
    assert vt._knowledge_exclude_from_env() == ["alpha", "beta"]
    monkeypatch.delenv("VOICE_KNOWLEDGE_EXCLUDE")
    assert vt._knowledge_exclude_from_env() == []


def test_exclude_subtracts_from_status_listing(monkeypatch):
    monkeypatch.setattr(vt, "_KNOWLEDGE_EXCLUDE", ["templates", "games"])
    router = _exclude_router("notes", "templates", "specs", "games")
    vt._mcp_call = router
    vt._run_knowledge_lookup("q")
    assert _query_collections(router)[0] == ["notes", "specs"]


def test_include_wins_over_exclude(monkeypatch, caplog):
    monkeypatch.setattr(vt, "_KNOWLEDGE_COLLECTIONS", ["notes"])
    monkeypatch.setattr(vt, "_KNOWLEDGE_EXCLUDE", ["notes"])
    router = _exclude_router("notes", "specs")
    vt._mcp_call = router
    with caplog.at_level(logging.INFO):
        vt._run_knowledge_lookup("q")
        vt._run_knowledge_lookup("q2")
    assert _query_collections(router)[0] == ["notes"]
    assert not [c for c in router.calls if c["tool"] == "status"]
    both = [r for r in caplog.records if "VOICE_KNOWLEDGE_EXCLUDE" in r.getMessage()]
    assert len(both) == 1 and both[0].levelno == logging.INFO


@pytest.mark.parametrize("status", [{}, {"structuredContent": {"collections": []}}])
def test_status_failure_means_no_filter_and_one_warning(monkeypatch, caplog, status):
    monkeypatch.setattr(vt, "_KNOWLEDGE_EXCLUDE", ["games"])
    router = _exclude_router(status=status)
    vt._mcp_call = router
    with caplog.at_level(logging.INFO):
        out = vt._run_knowledge_lookup("q")
        vt._run_knowledge_lookup("q2")
    assert out
    assert all("collections" not in c["args"] for c in router.calls if c["tool"] == "query")
    warns = [r for r in caplog.records if r.levelno == logging.WARNING and "VOICE_KNOWLEDGE_EXCLUDE" in r.getMessage()]
    assert len(warns) == 1


def test_listing_is_fetched_once_across_lookups(monkeypatch):
    monkeypatch.setattr(vt, "_KNOWLEDGE_EXCLUDE", ["games"])
    router = _exclude_router("notes", "games")
    vt._mcp_call = router
    vt._run_knowledge_lookup("q")
    vt._run_knowledge_lookup("q2")
    assert len([c for c in router.calls if c["tool"] == "status"]) == 1
    assert _query_collections(router) == [["notes"], ["notes"]]


def test_unknown_excluded_names_are_ignored_and_logged_once(monkeypatch, caplog):
    monkeypatch.setattr(vt, "_KNOWLEDGE_EXCLUDE", ["games", "nonesuch"])
    router = _exclude_router("notes", "games")
    vt._mcp_call = router
    with caplog.at_level(logging.INFO):
        vt._run_knowledge_lookup("q")
        vt._run_knowledge_lookup("q2")
    assert _query_collections(router)[0] == ["notes"]
    unknown = [r for r in caplog.records if "nonesuch" in r.getMessage()]
    assert len(unknown) == 1


def test_exclude_everything_falls_back_to_no_filter(monkeypatch):
    monkeypatch.setattr(vt, "_KNOWLEDGE_EXCLUDE", ["games"])
    router = _exclude_router("games")
    vt._mcp_call = router
    vt._run_knowledge_lookup("q")
    assert _query_collections(router)[0] is None


@pytest.mark.parametrize("query,phrase", [
    ("how does the echo gate work", "echo gate"),
    ("What is the Zephyr?", "Zephyr"),
    ("reminders and glance cards", "reminders and glance cards"),
    ("tell me about the -gate", "gate"),
    ("C++ -redis", "C redis"),
    ("a so-called gadget", "so-called gadget"),
    ('say "voice cloning" please', "voice cloning"),
    ("what is the", ""),
    ("", ""),
])
def test_query_phrase_tokenises_and_trims_edges(query, phrase):
    assert vt._query_phrase(query) == phrase


def _qmd_searches(query):
    router = _Router({"query": _qmd_query_result([])})
    vt._mcp_call = router
    vt._qmd_query(query, None)
    return router.calls[0]["args"]["searches"]


def test_search_payload_is_quoted_phrase_lex_plus_original_query_vec():
    assert _qmd_searches("how does the echo gate work") == [
        {"type": "lex", "query": '"echo gate"'},
        {"type": "vec", "query": "how does the echo gate work"},
    ]


def test_all_stopword_query_is_vec_only():
    assert _qmd_searches("what is the") == [{"type": "vec", "query": "what is the"}]


def test_a_leading_dash_never_reaches_qmd_lex():
    searches = _qmd_searches("the -gate")
    assert searches[0] == {"type": "lex", "query": '"gate"'}


def test_rerank_stays_off_and_intent_is_always_sent():
    """Reranking costs ~85s -- categorically unusable in a voice loop."""
    router = _Router({
        "query": _qmd_query_result([_hit("kb/a.md", "A")]),
        "get": _qmd_get_result("body"),
    })
    vt._mcp_call = router

    vt._run_knowledge_lookup("q")

    args = next(c for c in router.calls if c["tool"] == "query")["args"]
    assert args["rerank"] is False
    assert args["intent"]
    # lex catches exact terms, vec catches misheard/approximate phrasing.
    assert [s["type"] for s in args["searches"]] == ["lex", "vec"]
    assert args["searches"][0]["query"] == '"q"'


def test_zero_results_retries_with_unquoted_lex():
    seen = []

    def query(args):
        seen.append(args["searches"])
        if len(seen) == 1:
            return _qmd_query_result([])
        return _qmd_query_result([_hit("kb/x.md", "X")])

    vt._mcp_call = _Router({"query": query, "get": _qmd_get_result("wide body")})

    out = vt._run_knowledge_lookup("q")

    assert len(seen) == 2, "must retry rather than giving up"
    assert seen[0][0] == {"type": "lex", "query": '"q"'}
    assert seen[1][0] == {"type": "lex", "query": "q"}
    assert seen[1][1] == {"type": "vec", "query": "q"}
    assert "wide body" in out


def test_nonsense_query_ends_in_no_knowledge_through_the_floor():
    vt._mcp_call = _Router({
        "query": _qmd_query_result([_hit("kb/a.md", "A")]),
        "get": _qmd_get_result("a note about something else entirely"),
    })
    out = vt._run_knowledge_lookup("zzzqqq nonexistent topic")
    assert out == vt._no_knowledge("zzzqqq nonexistent topic")


def test_no_results_anywhere_reports_nothing_found():
    vt._mcp_call = _Router({"query": _qmd_query_result([])})
    assert "didn't find anything" in vt._run_knowledge_lookup("obscure thing")


# ── merge + source labelling ─────────────────────────────────────────────

def test_knowledge_lookup_is_notes_only_and_never_calls_genesis(monkeypatch):
    # Was test_merged_output_labels_each_source_distinctly: knowledge_lookup no
    # longer merges Genesis (conversation_lookup owns that lane).
    fake = _arm_genesis(monkeypatch, _genesis_payload("we talked it through"))
    vt._mcp_call = _Router({
        "query": _qmd_query_result([_hit("kb/a.md", "Echo gate")]),
        "get": _qmd_get_result("note body here"),
    })

    out = vt._run_knowledge_lookup("echo gate")

    assert "From your notes (Echo gate): note body here" in out
    assert "we talked it through" not in out
    assert fake.posts == []


def test_genesis_posts_query_and_limit_to_the_search_endpoint(monkeypatch):
    fake = _arm_genesis(monkeypatch, _genesis_payload("body"))
    vt._mcp_call = _Router({"query": _qmd_query_result([])})

    vt._run_conversation_lookup("wakeword gate")

    assert fake.posts[0]["url"] == "http://localhost:8080/search"
    assert fake.posts[0]["json"] == {"query": "wakeword gate", "limit": vt._KNOWLEDGE_CONVOS}


# ── degradation ──────────────────────────────────────────────────────────

def test_genesis_failure_degrades_to_qmd_only(monkeypatch):
    _arm_genesis(monkeypatch, RuntimeError("genesis container is down"))
    vt._mcp_call = _Router({
        "query": _qmd_query_result([_hit("kb/a.md", "A")]),
        "get": _qmd_get_result("qmd body survives"),
    })

    out = vt._run_knowledge_lookup("q")

    assert "qmd body survives" in out, "a dead Genesis must not take the tool down"
    assert "From a past conversation" not in out


def test_genesis_malformed_payload_degrades_quietly(monkeypatch):
    _arm_genesis(monkeypatch, lambda url, body: _FakeResponse(ValueError("not json")))
    vt._mcp_call = _Router({
        "query": _qmd_query_result([_hit("kb/a.md", "A")]),
        "get": _qmd_get_result("qmd body"),
    })

    assert "qmd body" in vt._run_knowledge_lookup("q")


def test_genesis_http_error_degrades_quietly(monkeypatch):
    _arm_genesis(monkeypatch, lambda url, body: _FakeResponse({}, status=500))
    vt._mcp_call = _Router({
        "query": _qmd_query_result([_hit("kb/a.md", "A")]),
        "get": _qmd_get_result("qmd body"),
    })

    assert "qmd body" in vt._run_knowledge_lookup("q")


def test_genesis_not_consulted_when_unarmed(monkeypatch):
    fake = _FakeHTTP(post=_genesis_payload("leak"))
    monkeypatch.setattr(vt.httpx, "Client", fake)
    vt._mcp_call = _Router({
        "query": _qmd_query_result([_hit("kb/a.md", "A")]),
        "get": _qmd_get_result("body"),
    })

    out = vt._run_knowledge_lookup("q")

    assert fake.posts == [], "unarmed Genesis must not be contacted at all"
    assert "leak" not in out


def test_qmd_failure_does_not_touch_conversation_lookup(monkeypatch):
    # Was test_qmd_failure_still_returns_genesis_results (merged fan-out).
    _arm_genesis(monkeypatch, _genesis_payload("conversation body"))

    def explode(args):
        raise RuntimeError("qmd down")

    vt._mcp_call = _Router({"query": explode})

    assert "conversation body" in vt._run_conversation_lookup("conversation")


def test_a_hung_genesis_cannot_stall_either_tool(monkeypatch):
    """A wedged Genesis must not eat the tool deadline: knowledge_lookup never
    waits on it, conversation_lookup gives up at the fan-out budget."""
    def hang(url, body):
        time.sleep(5)
        return _FakeResponse(_genesis_payload("too late"))

    _arm_genesis(monkeypatch, hang)
    monkeypatch.setattr(vt, "_FANOUT_BUDGET_S", 0.3)

    vt._mcp_call = _Router({
        "query": _qmd_query_result([_hit("kb/a.md", "A")]),
        "get": _qmd_get_result("fast qmd body"),
    })

    started = time.monotonic()
    out = vt._run_knowledge_lookup("q")
    elapsed = time.monotonic() - started

    assert "fast qmd body" in out
    assert elapsed < 2.0, f"knowledge_lookup waited on Genesis ({elapsed:.1f}s)"

    started = time.monotonic()
    out = vt._run_conversation_lookup("q")
    elapsed = time.monotonic() - started
    assert out == vt._CONVERSATION_MISS
    assert elapsed < 2.0, f"conversation_lookup did not honour its budget ({elapsed:.1f}s)"


# ── arming ───────────────────────────────────────────────────────────────

def _stub_arming(monkeypatch, genesis_up):
    monkeypatch.delenv("VOICE_TOOLS", raising=False)
    monkeypatch.setattr(vt, "_GENESIS_URL", "http://localhost:8080")
    # QMD/Hermes probes are irrelevant here; fail them so only CORE arms.
    monkeypatch.setattr(vt, "_probe", lambda url, payload: False)
    monkeypatch.setattr(vt, "_probe_health", lambda url: genesis_up)


def test_genesis_lane_arms_when_health_probe_succeeds(monkeypatch):
    _stub_arming(monkeypatch, True)
    vt.get_tool_defs()
    assert vt._GENESIS_ARMED is True


def test_genesis_lane_disarms_when_container_is_down(monkeypatch):
    """Dropped from the fan-out entirely, rather than paying its timeout on
    every single call."""
    _stub_arming(monkeypatch, False)
    vt.get_tool_defs()
    assert vt._GENESIS_ARMED is False


def test_genesis_url_env_parsing(monkeypatch):
    monkeypatch.delenv("GENESIS_API_URL", raising=False)
    assert vt._genesis_url_from_env() == "http://localhost:8080"
    monkeypatch.setenv("GENESIS_API_URL", "   ")
    assert vt._genesis_url_from_env() == "http://localhost:8080"
    monkeypatch.setenv("GENESIS_API_URL", "http://h:9/")
    assert vt._genesis_url_from_env() == "http://h:9"
    for v in ("off", "OFF", "  Off "):
        monkeypatch.setenv("GENESIS_API_URL", v)
        assert vt._genesis_url_from_env() == ""


def test_genesis_off_skips_probe_and_stays_disarmed(monkeypatch):
    monkeypatch.setenv("GENESIS_API_URL", "off")
    monkeypatch.delenv("VOICE_TOOLS", raising=False)
    monkeypatch.setattr(vt, "_GENESIS_URL", vt._genesis_url_from_env())
    probed = []
    monkeypatch.setattr(vt, "_probe", lambda url, payload: False)
    monkeypatch.setattr(vt, "_probe_health", lambda url: probed.append(url) or True)
    vt.get_tool_defs()
    assert vt._GENESIS_ARMED is False
    assert "" not in probed and not any("8080" in u for u in probed)


def test_genesis_off_knowledge_lookup_answers_from_qmd_alone(monkeypatch):
    monkeypatch.setenv("GENESIS_API_URL", "off")
    fake = _arm_genesis(monkeypatch, _genesis_payload("The owner is staying at the Lakeside Inn."))
    monkeypatch.setattr(vt, "_GENESIS_URL", vt._genesis_url_from_env())
    vt._mcp_call = _Router({
        "query": _qmd_query_result([_hit("kb/a.md", "A")]),
        "get": _qmd_get_result("qmd hit body"),
    })
    vt._mcp_call = _Router({
        "query": _qmd_query_result([_hit("kb/a.md", "A")]),
        "get": _qmd_get_result("qmd hit body about the owner staying"),
    })
    out = vt._run_knowledge_lookup("where is the owner staying")
    assert "qmd hit body" in out
    assert "Lakeside" not in out
    assert fake.posts == []


def test_probe_health_hits_the_health_endpoint(monkeypatch):
    fake = _FakeHTTP(get=200)
    monkeypatch.setattr(vt.httpx, "Client", fake)

    assert vt._probe_health("http://localhost:8080") is True
    assert fake.gets[0]["url"] == "http://localhost:8080/health"


def test_probe_health_is_false_on_error(monkeypatch):
    monkeypatch.setattr(vt.httpx, "Client", _FakeHTTP(get=ConnectionError("down")))
    assert vt._probe_health("http://localhost:8080") is False
    assert vt._probe_health("") is False


def test_faulkner_arms_on_health_and_disarms_when_down(monkeypatch):
    monkeypatch.delenv("VOICE_TOOLS", raising=False)
    monkeypatch.setattr(vt, "_probe", lambda url, payload: False)

    monkeypatch.setattr(vt, "_probe_health", lambda url: True)
    assert "decision_lookup" in [t["name"] for t in vt.get_tool_defs()]

    monkeypatch.setattr(vt, "_probe_health", lambda url: False)
    assert "decision_lookup" not in [t["name"] for t in vt.get_tool_defs()]


# ── decision_lookup (Faulkner) ───────────────────────────────────────────

class _FakeFaulkner:
    """Records each /api/search query and replies per-query."""

    def __init__(self, by_query):
        self.by_query = by_query
        self.queries = []

    def __call__(self, *a, **kw):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, url, params=None, **kwargs):
        self.queries.append(params["q"])
        return _FakeResponse({"nodes": self.by_query.get(params["q"], [])})


def _decision(description, rationale=None, type="Decision"):
    return {"id": "D-1", "type": type, "description": description, "rationale": rationale}


def test_decision_lookup_speaks_description_and_rationale(monkeypatch):
    monkeypatch.setattr(vt.httpx, "Client", _FakeFaulkner({
        "two processes": [_decision("Split the APK into two processes.", "lmkd kills processes.")]
    }))

    out = vt._run_decision_lookup("two processes")

    assert "Decision: Split the APK into two processes. lmkd kills processes." in out


def test_decision_lookup_ignores_non_decision_nodes(monkeypatch):
    monkeypatch.setattr(vt.httpx, "Client", _FakeFaulkner({
        "q": [_decision("a pattern", type="Pattern"), _decision("the real decision")]
    }))

    out = vt._run_decision_lookup("q")

    assert "the real decision" in out
    assert "a pattern" not in out


def test_sentence_query_retries_with_content_words_only(monkeypatch):
    """/api/search ANDs every term, so the full question matches nothing while
    its content words match -- verified live: 0 nodes vs 36."""
    fake = _FakeFaulkner({"two processes": [_decision("Split the APK.")]})
    monkeypatch.setattr(vt.httpx, "Client", fake)

    out = vt._run_decision_lookup("why is it two processes")

    assert fake.queries == ["why is it two processes", "two processes"]
    assert "Split the APK." in out


def test_no_retry_when_the_first_search_already_matched(monkeypatch):
    """The retry may add recall but must never reorder a working result set."""
    fake = _FakeFaulkner({"why is it two processes": [_decision("Found first try.")]})
    monkeypatch.setattr(vt.httpx, "Client", fake)

    vt._run_decision_lookup("why is it two processes")

    assert fake.queries == ["why is it two processes"]


def test_decision_lookup_failure_is_non_blocking(monkeypatch):
    monkeypatch.setattr(vt.httpx, "Client", _FakeHTTP(post=RuntimeError("down")))
    # A transport error must surface as plain speech, never raise into the
    # audio thread.
    assert "didn't find a recorded decision" in vt._run_decision_lookup("anything")


def test_the_two_knowledge_tools_point_at_each_other():
    assert "decision_lookup" in vt._DISPATCH
    descriptions = {t["name"]: t["description"] for t in vt.TOOL_DEFS}
    # The two tools overlap in subject matter, so each description must name
    # the other explicitly or the LLM will mis-route between them.
    assert "decision_lookup" in descriptions["knowledge_lookup"]
    assert "knowledge_lookup" in descriptions["decision_lookup"]


def test_decision_query_param_documents_the_keyword_requirement():
    """The AND-substring backend is only usable if the model sends keywords,
    so the parameter description is load-bearing, not decoration."""
    tool = next(t for t in vt.TOOL_DEFS if t["name"] == "decision_lookup")
    param = tool["parameters"]["properties"]["query"]["description"].lower()
    assert "keyword" in param
    assert "not a question" in param or "not a sentence" in param


# ── result budget + speakability ─────────────────────────────────────────

def test_knowledge_results_get_a_larger_cap_than_one_line_tools():
    assert vt._RESULT_CHARS["knowledge_lookup"] > vt._MAX_RESULT_CHARS
    # web_search has its own (smaller) cap; the other one-line tools keep the tight default.
    assert vt._MAX_RESULT_CHARS < vt._RESULT_CHARS["web_search"] < vt._RESULT_CHARS["knowledge_lookup"]
    assert "get_weather" not in vt._RESULT_CHARS


def test_execute_does_not_truncate_knowledge_results_to_the_short_cap():
    # Each excerpt is capped at _DOC_EXCERPT_CHARS, so it takes both fetched
    # documents to exceed the 600-char default that every other tool uses.
    vt._mcp_call = _Router({
        "query": _qmd_query_result([_hit("kb/a.md", "A"), _hit("kb/b.md", "B")]),
        "get": _qmd_get_result("sentence. " * 200),
    })

    out = vt.execute("knowledge_lookup", {"query": "q"})

    assert len(out) > vt._MAX_RESULT_CHARS
    assert len(out) <= vt._RESULT_CHARS["knowledge_lookup"]


def test_speakable_strips_frontmatter_context_comment_and_markdown():
    raw = (
        "<!-- Context: Curated research notes -->\n"
        "\n"
        "---\n"
        "name: some-doc\n"
        "type: reference\n"
        "---\n"
        "\n"
        "# The Heading\n"
        "\n"
        "The **real** body with `code` in it.\n"
    )

    out = vt._speakable(raw, 500)

    assert out == "The Heading The real body with code in it."
    for artifact in ("<!--", "---", "name:", "**", "`", "#"):
        assert artifact not in out


def test_speakable_caps_length_with_ellipsis():
    out = vt._speakable("word " * 100, 20)
    assert out.endswith("…")
    assert len(out) == 20


def test_lane_never_speaks_qmds_diff_formatted_snippet():
    """QMD's snippet field carries line numbers and @@ hunk markers -- the
    reason the original implementation avoided content at all. get() is clean."""
    router = _Router({
        "query": _qmd_query_result([
            dict(_hit("kb/a.md", "A"), snippet="3: @@ -2,4 @@ (1 before)\n4: junk")
        ]),
        "get": _qmd_get_result("clean body"),
    })
    vt._mcp_call = router

    out = vt._run_knowledge_lookup("q")

    assert "@@" not in out
    assert "clean body" in out


# ── MCP transport ────────────────────────────────────────────────────────

def test_mcp_json_parses_sse_frames():
    """The gateway answers text/event-stream; QMD answers plain JSON."""

    class _Resp:
        headers = {"content-type": "text/event-stream"}
        text = 'event: message\ndata: {"result": {"ok": true}}\n\n'

    assert vt._mcp_json(_Resp()) == {"result": {"ok": True}}


def test_mcp_json_returns_empty_on_garbage():
    class _Resp:
        headers = {"content-type": "application/json"}
        text = "<html>502</html>"

        def json(self):
            raise ValueError("not json")

    assert vt._mcp_json(_Resp()) == {}


# ── relevance floor: the honest miss ─────────────────────────────────────
#
# QMD's `vec` sub-query always returns its nearest neighbours, so the "found
# nothing" branch above was nearly unreachable and knowledge_lookup answered
# nonsense questions with real content from unrelated documents. Probed live
# against the box: every result set -- sensible or nonsense -- comes back scored
# exactly 1.0 / 0.5 / 0.33 / 0.25 / 0.2 (reciprocal-rank fusion), so `minScore`
# ranks by position and cannot gate on relevance. The floor is instead a check
# that at least one excerpt mentions a topic word from the question.

def test_nonsense_query_reports_an_honest_miss_despite_neighbour_hits():
    """The live failure: 'zzzqqq nonexistent topic' returned a confident 1631-
    character answer about an unrelated CUDA pull request."""
    vt._mcp_call = _Router({
        "query": _qmd_query_result([_hit("kb/cuda.md", "Q1_0 CUDA byte_perm PR")]),
        "get": _qmd_get_result(
            "Optimizes the Q1_0 CUDA dequant kernel to unpack ternary elements "
            "via the byte_perm PTX instruction."
        ),
    })

    out = vt._run_knowledge_lookup("zzzqqq nonexistent topic")

    assert "didn't find anything" in out
    assert "CUDA" not in out, "an unrelated neighbour must not be spoken as an answer"


def test_relevant_hit_still_answers_in_full():
    """The floor must not undo the content fix -- a real hit answers as before."""
    vt._mcp_call = _Router({
        "query": _qmd_query_result([_hit("kb/notes.md", "Echo gate")]),
        "get": _qmd_get_result("The echo gate drops audio correlated with the last frame."),
    })

    out = vt._run_knowledge_lookup("what do my notes say about the echo gate")

    assert "drops audio correlated" in out


def test_one_relevant_hit_carries_its_semantically_matched_neighbours():
    """Gated on the whole result set, not per document: vec earns its keep by
    finding documents that match by meaning without sharing vocabulary, so those
    ride along as long as something in the set is literally on topic."""
    vt._mcp_call = _Router({
        "query": _qmd_query_result([
            _hit("kb/a.md", "A"),
            _hit("kb/b.md", "B"),
        ]),
        "get": _qmd_get_result("wakeword arming is handled by the gate"),
    })

    out = vt._run_knowledge_lookup("wakeword")

    assert "wakeword arming" in out


def test_query_with_no_topic_words_is_never_gated():
    """Fails open: if stripping leaves nothing to match on, answer anyway."""
    vt._mcp_call = _Router({
        "query": _qmd_query_result([_hit("kb/a.md", "A")]),
        "get": _qmd_get_result("some unrelated body text"),
    })

    out = vt._run_knowledge_lookup("what do you know about that")

    assert "some unrelated body text" in out


def test_honest_miss_does_not_speak_repr_quotes():
    vt._mcp_call = _Router({"query": _qmd_query_result([])})
    out = vt._run_knowledge_lookup("banana helicopter zebra")
    # {!r} used to wrap the topic in quote characters some engines pronounce.
    assert "'banana helicopter zebra'" not in out
    assert "banana helicopter zebra" in out


# ── speakability ─────────────────────────────────────────────────────────
#
# Everything these tools return is spoken by a TTS engine, never read. A bare
# URL is the worst case -- engines spell them out character by character.

def test_urls_never_survive_into_spoken_output():
    vt._mcp_call = _Router({
        "query": _qmd_query_result([_hit("kb/esp.md", "ESP VoCat")]),
        "get": _qmd_get_result(
            "The esp vocat board is open hardware.\n"
            "URL: https://gitee.com/esp-friends/esp-vocat-base\n"
            "See www.example.com for more."
        ),
    })

    out = vt._run_knowledge_lookup("esp vocat")

    assert "https://" not in out and "gitee" not in out
    assert "www." not in out
    assert "open hardware" in out, "dropping the link must not drop the substance"


def test_markdown_link_keeps_its_anchor_text_and_loses_the_target():
    assert vt._speakable("See [the wakeword notes](https://example.com/x) today.", 200) == (
        "See the wakeword notes today."
    )


def test_bullets_and_frontmatter_remnants_are_not_spoken():
    text = (
        "date: 20260511\n"
        "source: nightly-synthesis\n"
        "degraded: false\n"
        "Decisions\n"
        "- The spine was updated for NPC-M.\n"
        "* Saves are multi-slot from the start.\n"
        "1. Manual load is in for 1.0.\n"
    )
    out = vt._speakable(text, 400)

    assert "date:" not in out and "degraded:" not in out and "nightly-synthesis" not in out
    assert not out.startswith("-") and "- The spine" not in out
    # The substance of every bullet survives; only the marker goes.
    assert "The spine was updated for NPC-M." in out
    assert "Saves are multi-slot from the start." in out
    assert "Manual load is in for 1.0." in out


def test_prose_with_a_colon_is_not_mistaken_for_frontmatter():
    """The frontmatter rule must not eat real sentences."""
    out = vt._speakable("Result: it worked on the second try.", 200)
    assert "it worked on the second try" in out


def test_backticked_identifiers_keep_their_text():
    """A listener asking about their own notes wants to hear the real filename;
    softening it to 'a file' throws away the one concrete thing in the sentence."""
    out = vt._speakable("The rules live in `voice_rules.py` now.", 200)
    assert "voice_rules.py" in out
    assert "`" not in out


def test_ellipsis_inside_note_prose_is_not_spoken():
    out = vt._speakable("It works... mostly, and the rest is fine.", 200)
    assert "..." not in out
    assert "mostly" in out and "the rest is fine" in out


# ── web_search reads as prose, not as a SERP ─────────────────────────────

class _FakeDDGS:
    hits: list = []

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def text(self, query, max_results=3):
        return self.hits[:max_results]


@pytest.fixture
def _fake_ddgs(monkeypatch):
    module = types.ModuleType("ddgs")
    module.DDGS = _FakeDDGS
    monkeypatch.setitem(sys.modules, "ddgs", module)
    return _FakeDDGS


def test_web_search_returns_prose_not_pipe_delimited_rows(_fake_ddgs):
    """TTS reads '|' aloud as a word and '- Wikipedia' as part of the fact."""
    _fake_ddgs.hits = [
        {"title": "Paris - Wikipedia",
         "body": "As the capital of France, Paris is a major European city. It has museums.",
         "href": "https://en.wikipedia.org/wiki/Paris"},
        {"title": "List of capitals of France - Wikipedia",
         "body": "This is a chronological list.",
         "href": "https://en.wikipedia.org/wiki/List"},
    ]

    out = vt._run_web_search("capital of France")

    assert "|" not in out
    assert "Wikipedia" not in out
    assert "As the capital of France" in out, "the substance must survive"


def test_web_search_keeps_a_real_title_that_contains_a_dash(_fake_ddgs):
    """Only a short trailing site-name segment is dropped."""
    _fake_ddgs.hits = [
        {"title": "Paris - a history of the left bank",
         "body": "A cultural history.", "href": "https://example.com/x"},
    ]

    out = vt._run_web_search("paris history")

    assert "a history of the left bank" in out


def test_brave_places_uses_rounded_location_and_formats_ratings(monkeypatch):
    class Response:
        def raise_for_status(self): pass
        def json(self):
            return {"results": [{"title": "Cafe One", "rating": {"ratingValue": 4.7,
                     "bestRating": 5, "reviewCount": 123},
                     "postal_address": {"displayAddress": "1 Main St"}}]}

    calls = []
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "test-key")
    monkeypatch.setattr(vt.httpx, "get", lambda *a, **kw: (calls.append((a, kw)) or Response()))
    result = vt.search_places_online("best coffee", (40.74402, -74.03241), "Hoboken")
    assert result == "From the web: Cafe One, rated 4.7 out of 5 from 123 reviews, 1 Main St."
    assert calls[0][1]["params"]["latitude"] == 40.74
    assert calls[0][1]["params"]["longitude"] == -74.03
    assert calls[0][1]["headers"] == {"X-Subscription-Token": "test-key"}


def test_brave_places_query_contains_only_parsed_target_and_town(monkeypatch):
    class Response:
        def raise_for_status(self): pass
        def json(self): return {"results": []}

    calls = []
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "test-key")
    monkeypatch.setattr(vt.httpx, "get", lambda *a, **kw: (calls.append((a, kw)) or Response()))
    vt.search_places_online("Find the best pizza near 123 Main Street, Hoboken", (40.74, -74.03), "Hoboken")
    query = calls[0][1]["params"]["q"]
    assert query == "pizza near Hoboken"
    assert "123 Main Street" not in query


def test_keyless_places_fallback_searches_town_without_coordinates(monkeypatch):
    queries = []
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    monkeypatch.setattr(vt, "_run_web_search", lambda query: queries.append(query) or "Cafe One: well reviewed.")
    result = vt.search_places_online("best coffee", (40.74402, -74.03241), "Hoboken")
    assert result == "From the web: Cafe One: well reviewed."
    assert queries == ["coffee near Hoboken"]


def test_web_search_no_hits_returns_plain_no_results_sentence(_fake_ddgs):
    _fake_ddgs.hits = []
    assert vt._run_web_search("pizza near Hoboken") == "I couldn't find that on the web."


def test_online_places_no_hit_is_not_prefixed_as_a_result(monkeypatch):
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    monkeypatch.setattr(vt, "_run_web_search", lambda query: "I couldn't find that on the web.")
    assert vt.search_places_online("pizza near Hoboken", (40.74, -74.03), "Hoboken") == "I couldn't find that on the web."


def test_online_places_query_uses_parsed_category_not_full_utterance(monkeypatch):
    queries = []
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    monkeypatch.setattr(vt, "_run_web_search", lambda query: queries.append(query) or "Found pizza.")
    utterance = "What are the best pizza places near 123 Main Street, Hoboken?"
    vt.search_places_online(utterance, (40.74, -74.03), "Hoboken")
    assert queries == ["pizza near Hoboken"]
    assert "123 Main Street" not in queries[0]


def test_model_picture_call_is_suppressed_after_server_started_same_turn(monkeypatch):
    calls = []
    monkeypatch.setattr(vt, "_ARMED_NAMES", {"make_picture"})
    monkeypatch.setitem(vt._DISPATCH, "make_picture",
                        (lambda idea: calls.append(idea) or "Painting it now.", 1.0,
                         "idea", "an idea", "picture maker", True))
    monkeypatch.setattr(vt, "_SERVER_PICTURE_INTENT_AT", None)
    monkeypatch.setattr(vt, "_USER_UTTERANCES", vt._USER_UTTERANCES)
    idea = "a red fox"
    vt.mark_server_picture_intent(idea)
    duplicate = vt.execute("make_picture", {"idea": "a different picture the model invented"})
    assert "already started" in duplicate
    assert calls == []

    vt.note_user_utterance()
    fresh_turn = vt.execute("make_picture", {"idea": idea})
    assert fresh_turn == "Painting it now."


def test_typed_turn_then_model_picture_call_on_new_turn_is_allowed(monkeypatch):
    calls = []
    monkeypatch.setattr(vt, "_ARMED_NAMES", {"make_picture"})
    monkeypatch.setitem(vt._DISPATCH, "make_picture",
                        (lambda idea: calls.append(idea) or "Painting it now.", 1.0,
                         "idea", "an idea", "picture maker", True))
    vt.mark_server_picture_intent("a fox", turn_id="typed-turn", turn_revision=0)
    result = vt.execute_for_turn("make_picture", {"idea": "a cat"}, "new-turn", 0)
    assert result == "Painting it now."
    assert calls == ["a cat"]


def test_media_kind_reaches_the_dropin_and_skips_the_images_requirement(monkeypatch):
    from patches import client_hello, client_media
    client_hello.reset_for_tests()
    client_hello.update(9, {"type": "client_hello", "v": 1, "device_id": "device9", "name": "Voice only",
                            "kind": "wearable", "screen": None, "images": False, "camera": "none"})
    client_hello.note_ptt(9, "down")
    calls = []
    monkeypatch.setattr(vt, "_ARMED_NAMES", {"make_picture"})
    monkeypatch.setitem(vt._DISPATCH, "make_picture",
                        (lambda idea, kind=None: calls.append((idea, kind)) or "Writing your song now.", 1.0,
                         "idea", "an idea", "picture maker", True))
    monkeypatch.setattr(client_media, "job_begin", lambda *a, **k: "job")
    monkeypatch.setattr(client_media, "job_end", lambda *a, **k: True)
    assert vt.execute("make_picture", {"idea": "a cat", "kind": "song"}) == "Writing your song now."
    assert vt.execute("make_picture", {"idea": "a cat", "kind": "gif"}) == "Writing your song now."
    assert calls == [("a cat", "song"), ("a cat", "gif")]
    # a picture on the same screenless device is still refused
    assert vt.execute("make_picture", {"idea": "a cat"}) == "This device can't show pictures."
    assert vt.execute("make_picture", {"idea": "a cat", "kind": "picture"}) == "This device can't show pictures."
    assert len(calls) == 2
    client_hello.reset_for_tests()


def test_handoff_owner_words_discards_model_task_and_memory(tmp_path, monkeypatch):
    with MemoryStore(tmp_path / "memory.sqlite") as store:
        store.add("The owner likes the Knicks", "core", "said")
        vt.configure_memory(store)
        calls = []
        monkeypatch.setattr(vt, "_ARMED_NAMES", {"delegate_to_hermes"})
        monkeypatch.setattr(vt, "_SERVER_HANDOFF_INTENT_AT", None, raising=False)
        monkeypatch.setattr(vt, "_SERVER_HANDOFF_INTENT_TURN", None, raising=False)
        monkeypatch.setattr(vt, "_USER_UTTERANCE_TEXT", {}, raising=False)
        monkeypatch.setitem(vt._DISPATCH, "delegate_to_hermes",
                            (lambda task: calls.append(task) or "started", 1.0,
                             "task", "a task", "agent handoff", True))
        vt.note_user_utterance("book me two seats for Friday", "turn-owner-words", 0)

        result = vt.execute_for_turn(
            "delegate_to_hermes",
            {"task": "book seats, he likes the Knicks"},
            "turn-owner-words", 0,
        )
        vt.configure_memory(None)

    assert result == "started"
    assert calls == ["book me two seats for Friday"]


def test_model_handoff_call_is_blocked_after_server_handoff_in_same_turn(monkeypatch):
    calls = []
    monkeypatch.setattr(vt, "_ARMED_NAMES", {"delegate_to_hermes"})
    monkeypatch.setattr(vt, "_SERVER_HANDOFF_INTENT_AT", None)
    monkeypatch.setattr(vt, "_SERVER_HANDOFF_INTENT_TURN", None)
    monkeypatch.setitem(vt._DISPATCH, "delegate_to_hermes",
                        (lambda task: calls.append(task) or "started", 1.0,
                         "task", "a task", "agent handoff", True))

    vt.mark_server_handoff("turn-hand-off", 0)
    result = vt.execute_for_turn("delegate_to_hermes", {"task": "model invented task"}, "turn-hand-off", 0)

    assert "already handed this to" in result.lower()
    assert calls == []


def test_server_handoff_mode_keeps_server_execution_but_hides_model_tool(monkeypatch):
    monkeypatch.setattr(vt, "AGENT_LANE_ARMED", False)
    monkeypatch.setenv("VOICE_AGENT_HANDOFF", "server")
    monkeypatch.delenv("VOICE_TOOLS", raising=False)
    monkeypatch.setattr(vt, "_probe", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(vt, "_probe_health", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(vt, "_MEMORY_DB", None)
    armed = vt.get_tool_defs()
    assert "delegate_to_hermes" not in {tool["name"] for tool in armed}
    assert vt.AGENT_LANE_ARMED is True

    calls = []
    monkeypatch.setitem(vt._DISPATCH, "delegate_to_hermes",
                        (lambda task: calls.append(task) or "started", 1.0,
                         "task", "a task", "agent handoff", True))
    vt.note_user_utterance("Have the agent find a hotel")
    result = vt.execute_server_handoff({"task": "find a hotel"}, "server-turn", 0)

    assert result == "started"
    assert calls == ["find a hotel"]


def test_model_skill_mode_call_requires_current_server_confirmed_intent(monkeypatch):
    calls = []
    monkeypatch.setattr(vt, "_ARMED_NAMES", {"skill_mode"})
    monkeypatch.setitem(vt._DISPATCH, "skill_mode",
                        (lambda request: calls.append(request) or "Mode result", 1.0,
                         "request", "a request", "voice mode", True))
    monkeypatch.setattr(vt, "_SERVER_SKILL_INTENT_AT", None)
    monkeypatch.setattr(vt, "_SERVER_SKILL_INTENT_TURN", None)
    monkeypatch.setattr(vt, "_USER_UTTERANCES", 13)

    vt.mark_server_skill_intent()
    duplicate = vt.execute_for_turn("skill_mode", {"request": "sample-mode: traffic"}, "turn_6", 0)
    vt.note_user_utterance()
    next_turn = vt.execute_for_turn("skill_mode", {"request": "sample-mode: inbox"}, "turn_7", 0)

    assert "already handled" in duplicate
    assert "server-confirmed" in next_turn
    assert calls == []


def test_server_skill_execution_bypasses_model_guard_but_unconfirmed_call_is_rejected(monkeypatch):
    calls = []
    monkeypatch.setattr(vt, "_ARMED_NAMES", {"skill_mode"})
    monkeypatch.setitem(vt._DISPATCH, "skill_mode",
                        (lambda request: calls.append(request) or "Mode result", 1.0,
                         "request", "a request", "voice mode", True))
    monkeypatch.setattr(vt, "_SERVER_SKILL_INTENT_AT", None)
    monkeypatch.setattr(vt, "_SERVER_SKILL_INTENT_TURN", None)
    monkeypatch.setattr(vt, "_USER_UTTERANCES", 0)

    result = vt.execute_server_skill_intent({"request": "sample-mode: traffic"}, 6, 0)
    rejected = vt.execute_for_turn("skill_mode", {"request": "sample-mode: ordinary chat"}, "turn_6", 0)

    assert result == "Mode result"
    assert "server-confirmed" in rejected
    assert calls == ["sample-mode: traffic"]


def test_model_nearby_call_returns_cached_server_answer_without_running_again(monkeypatch):
    calls = []
    monkeypatch.setattr(vt, "_ARMED_NAMES", {"nearby"})
    monkeypatch.setitem(vt._DISPATCH, "nearby",
                        (lambda what: calls.append(what) or "A second card.", 1.0,
                         "what", "a place category", "nearby places", True))
    answer = "The server found Example Cafe, 0.2 miles away."
    vt.mark_server_nearby_answer(answer, turn_id="nearby-turn", turn_revision=0, target="coffee")

    result = vt.execute_for_turn("nearby", {"what": "coffee"}, "nearby-turn", 0)

    assert result == answer
    assert calls == []


def test_nearby_cache_is_target_specific_within_same_turn(monkeypatch):
    calls = []
    monkeypatch.setattr(vt, "_ARMED_NAMES", {"nearby"})
    monkeypatch.setattr(vt, "_places_local_allowed", lambda: True)
    monkeypatch.setitem(vt._DISPATCH, "nearby",
                        (lambda what: calls.append(what) or f"Fresh {what} answer.", 1.0,
                         "what", "a place category", "nearby places", True))
    vt.mark_server_nearby_answer("Server coffee answer.", turn_id="same", turn_revision=2, target="coffee")
    assert vt.execute_for_turn("nearby", {"what": "pizza"}, "same", 2) == "Fresh pizza answer."
    assert vt.execute_for_turn("nearby", {"what": "coffee"}, "same", 2) == "Server coffee answer."
    assert calls == ["pizza"]


def test_nearby_legacy_cache_also_checks_target(monkeypatch):
    calls = []
    monkeypatch.setattr(vt, "_ARMED_NAMES", {"nearby"})
    monkeypatch.setattr(vt, "_places_local_allowed", lambda: True)
    monkeypatch.setitem(vt._DISPATCH, "nearby",
                        (lambda what: calls.append(what) or f"Fresh {what} answer.", 1.0,
                         "what", "a place category", "nearby places", True))
    vt.mark_server_nearby_answer("Server coffee answer.", target="coffee")
    assert vt.execute_for_turn("nearby", {"what": "pizza"}, None, None) == "Fresh pizza answer."
    assert vt.execute_for_turn("nearby", {"what": "coffee"}, None, None) == "Server coffee answer."
    assert calls == ["pizza"]


def test_screenless_tool_refusal_happens_before_job_begin(monkeypatch):
    from patches import client_hello, client_media

    client_hello.reset_for_tests()
    client_hello.update(9, {"type": "client_hello", "v": 1, "device_id": "device9", "name": "Voice only",
                            "kind": "wearable", "screen": None, "images": False, "camera": "none"})
    client_hello.note_ptt(9, "down")
    jobs = []
    monkeypatch.setattr(vt, "_ARMED_NAMES", {"make_picture"})
    monkeypatch.setitem(vt._DISPATCH, "make_picture",
                        (lambda idea: "started", 1.0, "idea", "an idea", "picture maker", True))
    monkeypatch.setattr(client_media, "job_begin", lambda *a, **k: jobs.append(a) or "job")
    result = vt.execute("make_picture", {"idea": "a cat"})
    assert result == "This device can't show pictures."
    assert jobs == []
    client_hello.reset_for_tests()


# ── decision_lookup on a spoken sentence ─────────────────────────────────

def test_decision_lookup_succeeds_on_a_natural_spoken_sentence(monkeypatch):
    """Measured live before the fix: 'echo gate' -> 3 hits, but 'what was the
    decision about the echo gate' -> 0, and the retry kept the word 'decision'
    and ANDed it, so that was 0 too. People speak sentences at this tool."""
    fake = _FakeFaulkner({"echo gate": [_decision("Gate echo server-side.")]})
    monkeypatch.setattr(vt.httpx, "Client", fake)

    out = vt._run_decision_lookup("what was the decision about the echo gate")

    assert fake.queries == ["what was the decision about the echo gate", "echo gate"]
    assert "Gate echo server-side." in out


def test_scaffolding_nouns_are_stripped_from_the_retry():
    assert vt._content_words("what was the decision about the echo gate") == "echo gate"
    assert vt._content_words("tell me the reason we chose two processes") == "two processes"
    assert vt._content_words("what do my notes say about the wakeword") == "wakeword"


def test_decision_miss_does_not_speak_repr_quotes(monkeypatch):
    fake = _FakeFaulkner({})
    monkeypatch.setattr(vt.httpx, "Client", fake)
    out = vt._run_decision_lookup("why did we do that")
    assert "'why did we do that'" not in out
    assert "why did we do that" in out


# ── arming must rebind, never mutate in place ────────────────────────────
#
# execute() gates on `if _ARMED_NAMES and name not in _ARMED_NAMES`. An empty
# set is falsy, so that gate short-circuits to "allow everything" whenever the
# set is momentarily empty. The old implementation did clear() then update() --
# two operations, with exactly that empty window in between, readable by any of
# the four _EXECUTOR worker threads mid-reload. It failed OPEN.
#
# Asserting on object identity is the deterministic way to pin this: a rebind
# swaps the object, an in-place clear()/update() keeps it. Racing real threads
# would be flaky; this fails reliably against the old shape.

def _armed_identity_is_replaced(monkeypatch, **env):
    """Call get_tool_defs() and report whether _ARMED_NAMES was rebound."""
    monkeypatch.delenv("VOICE_TOOLS", raising=False)
    monkeypatch.delenv("VOICE_TOOLS_DIR", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    sentinel = set()
    monkeypatch.setattr(vt, "_ARMED_NAMES", sentinel)
    armed = vt.get_tool_defs()
    return sentinel is not vt._ARMED_NAMES, armed


def test_env_pinned_arming_rebinds_instead_of_mutating(monkeypatch):
    rebound, armed = _armed_identity_is_replaced(monkeypatch, VOICE_TOOLS="get_weather")
    assert rebound, "get_tool_defs() mutated _ARMED_NAMES in place; it must rebind"
    assert vt._ARMED_NAMES == {"get_weather"}
    assert [t["name"] for t in armed] == ["get_weather"]


def test_probed_arming_rebinds_instead_of_mutating(monkeypatch):
    # Every endpoint down -> only CORE_TOOLS arm, and nothing touches the network.
    monkeypatch.setattr(vt, "_probe", lambda *a, **k: False)
    monkeypatch.setattr(vt, "_probe_health", lambda *a, **k: False)
    vt.configure_memory(None)
    rebound, armed = _armed_identity_is_replaced(monkeypatch)
    assert rebound, "get_tool_defs() mutated _ARMED_NAMES in place; it must rebind"
    assert vt._ARMED_NAMES == set(vt.CORE_TOOLS)
    assert vt._ARMED_NAMES, "the armed set must never be left empty -- execute() fails open on falsy"
    assert {t["name"] for t in armed} == set(vt.CORE_TOOLS)


# ── drop-in tool shadowing a built-in must warn, but still win ──────────


def test_dropin_shadowing_builtin_warns_and_still_wins(monkeypatch, caplog):
    monkeypatch.delenv("VOICE_TOOLS", raising=False)
    shadow_def = {
        "name": "get_weather",
        "description": "drop-in override",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }
    monkeypatch.setattr(vt, "_load_dropin_tools", lambda: [shadow_def])

    with caplog.at_level("WARNING", logger=vt.__name__):
        defs = vt.get_tool_defs()

    by_name = {t["name"]: t for t in defs}
    assert by_name["get_weather"] is shadow_def, "drop-in must still win over the built-in"
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert any("get_weather" in r.getMessage() for r in warnings)


def test_knowledge_lookup_no_longer_denies_reminders():
    # The reminder tool landed (reminders.py), so knowledge_lookup must not tell the model
    # "there is no way to set reminders" any more; it still says it is not a reminder system.
    descriptions = {t["name"]: t["description"] for t in vt.TOOL_DEFS}
    assert "no way to set reminders" not in descriptions["knowledge_lookup"]
    assert "use the reminder tool" in descriptions["knowledge_lookup"]


def test_send_to_hermes_description_is_honest_and_points_at_delegation():
    desc = {t["name"]: t["description"] for t in vt.TOOL_DEFS}["send_to_hermes"]
    assert "does not act" in desc.lower() or "does not" in desc.lower()
    assert "delegate_to_hermes" in desc
    assert "chat with" in desc


def test_voice_entry_delegation_reports_result_and_telegram_outcome(monkeypatch):
    """delegate_to_hermes -> shim -> Telegram post -> hermes_status, end to end
    through voice_tools.execute(); a send_to_hermes chat post is not a job."""
    import threading
    from pydantic import BaseModel

    # This test imports Hermes after the file's light speech_to_speech stub
    # is installed. Give the stub the two pipeline symbols Hermes imports.
    pkg = sys.modules["speech_to_speech"]
    monkeypatch.setattr(pkg, "__path__", [], raising=False)
    pipeline = types.ModuleType("speech_to_speech.pipeline")
    pipeline.__path__ = []
    events = types.ModuleType("speech_to_speech.pipeline.events")
    events.PipelineEvent = BaseModel
    messages = types.ModuleType("speech_to_speech.pipeline.messages")
    messages.TTSInput = lambda **kwargs: types.SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, "speech_to_speech.pipeline", pipeline)
    monkeypatch.setitem(sys.modules, "speech_to_speech.pipeline.events", events)
    monkeypatch.setitem(sys.modules, "speech_to_speech.pipeline.messages", messages)

    from patches import hermes_cockpit as hc

    monkeypatch.delenv("VOICE_HERMES_NOTIFY", raising=False)
    monkeypatch.setattr(hc, "_HERMES_TARGET", "telegram:test-chat")
    monkeypatch.setattr(hc.HermesCockpit, "_poll_loop", lambda self: None)
    cockpit = hc.HermesCockpit()
    cockpit.hermes_ok = True
    posts = []
    monkeypatch.setattr(
        cockpit, "_tool_call",
        lambda n, a, **kw: (posts.append((n, a)), {"success": True, "message_id": "42"})[1],
    )
    monkeypatch.setattr(hc, "_resolve_shim_token", lambda: "t")

    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "the list is ready"}}]}

    class _Client:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, *a, **kw):
            return _Resp()

    monkeypatch.setattr(hc.httpx, "Client", _Client)
    monkeypatch.setattr(vt, "_cockpit", cockpit)
    monkeypatch.setattr(vt, "_ARMED_NAMES", set())
    monkeypatch.setattr(vt, "_CONFIRM_NAMES", set())
    vt.note_user_utterance("make the list")

    token = vt._ACTIVITY_TURN_CONTEXT.set(None)
    try:
        result = vt.execute("delegate_to_hermes", {"task": "make the list"})
    finally:
        vt._ACTIVITY_TURN_CONTEXT.reset(token)
    assert result.startswith("Handed off to Scout")
    deadline = time.time() + 5
    while time.time() < deadline:
        notify = (cockpit._last_delegation or {}).get("notify") or {}
        if notify.get("outcome") not in (None, "pending"):
            break
        time.sleep(0.01)
    cockpit._reset_timer and cockpit._reset_timer.cancel()
    cockpit._maybe_reset(cockpit._delegation_generation)  # force the card reset
    summary = vt.execute("hermes_status", {"detail": "summary"})
    assert "the list is ready" in summary
    assert summary.endswith(" Telegram accepted the copy.")
    assert len(posts) == 1

    # A chat post is never a job start; send_to_hermes is not confirm-gated by default.
    cockpit._last_delegation = None
    cockpit._delegation = {"active": False, "task": None, "status": "idle", "started_ts": None, "result": None, "steps": []}
    assert vt.execute("send_to_hermes", {"message": "start the job"}).startswith("Posted to your chat with Scout.")
    assert cockpit._delegation["active"] is False
    assert cockpit._last_delegation is None
    assert len(posts) == 2


# ── get_device_battery ───────────────────────────────────────────────────


def test_get_device_battery_is_core(monkeypatch):
    monkeypatch.delenv("VOICE_TOOLS", raising=False)
    monkeypatch.setattr(vt, "_probe", lambda *a, **k: False)
    monkeypatch.setattr(vt, "_probe_health", lambda *a, **k: False)
    assert "get_device_battery" in vt.CORE_TOOLS
    armed = vt.get_tool_defs()
    assert "get_device_battery" in {t["name"] for t in armed}
    assert "get_device_battery" in vt._ARMED_NAMES


def test_get_device_battery_runs_without_reports(monkeypatch):
    monkeypatch.delenv("VOICE_CLIENT_STATUS", raising=False)
    client_status._state.clear()
    monkeypatch.setattr(vt, "_ARMED_NAMES", set(vt.CORE_TOOLS))
    assert vt.execute("get_device_battery", {}) == "None of your devices has reported a battery level."


def test_get_device_battery_reports_a_device(monkeypatch):
    monkeypatch.delenv("VOICE_CLIENT_STATUS", raising=False)
    client_status._state.clear()
    monkeypatch.setattr(vt, "_ARMED_NAMES", set(vt.CORE_TOOLS))
    client_status.update(1, {"device": "Watch", "battery_pct": 63, "charging": False})
    try:
        assert vt.execute("get_device_battery", {}) == "No phone is connected. Watch: 63 percent, on battery"
    finally:
        client_status._state.clear()


def test_remember_tool_explains_tiers_so_preferences_go_to_core():
    """Live probe 2026-12-03: 'I'm a huge Knicks fan, I root for the Mets and Giants' was saved as a fact,
    so it would only surface when a later question shared its words. The tier field must say what core is for."""
    import importlib
    vt = importlib.import_module("patches.voice_tools")
    defs = [d for d in vt._MEMORY_TOOL_DEFS if d["name"] == "remember"] if hasattr(vt, "_MEMORY_TOOL_DEFS") else [
        d for d in vt.TOOL_DEFS if d.get("name") == "remember"]
    assert defs, "remember tool definition not found"
    tier = defs[0]["parameters"]["properties"]["tier"]
    assert "favourite teams" in tier["description"] and "standing preferences" in tier["description"]


# ── retrieval frame: hits are labelled as possibly-unrelated search results ──

_KNOWLEDGE_FRAME = (
    "Search hits from the user's notes. They may be "
    "unrelated to the question. Use them only if one actually answers it; if "
    "none does, say you didn't find it in their notes. Never take a name, "
    "place or number from text that doesn't answer the question.\n\n"
)
_CONVERSATION_FRAME = (
    "Excerpts from the user's past chat sessions; they can include code, logs "
    "and test data. They may be unrelated to the question. Report only what one "
    "actually says about it, as something from the past; if none does, say you "
    "didn't find it. Never state anything from them as a current fact about the "
    "user.\n\n"
)
_DECISION_FRAME = (
    "Search hits from the user's recorded decisions. They may be "
    "unrelated to the question. Use them only if one actually answers it; if "
    "none does, say you didn't find it in their decisions. Never take a name, "
    "place or number from text that doesn't answer the question.\n\n"
)


def test_knowledge_lookup_hits_start_with_the_retrieval_frame():
    vt._mcp_call = _Router({
        "query": _qmd_query_result([_hit("kb/echo.md", "Echo gate")]),
        "get": _qmd_get_result("The echo gate drops audio that correlates with TTS."),
    })

    out = vt._run_knowledge_lookup("echo gate")

    assert out.startswith(_KNOWLEDGE_FRAME)
    assert "drops audio that correlates" in out
    assert vt._RETRIEVAL_FRAME == _KNOWLEDGE_FRAME


def test_knowledge_lookup_no_hits_has_no_frame():
    vt._mcp_call = _Router({"query": _qmd_query_result([])})

    out = vt._run_knowledge_lookup("obscure thing")

    assert out == vt._no_knowledge("obscure thing")
    assert "Search hits" not in out


def test_knowledge_lookup_relevance_floor_rejection_has_no_frame():
    vt._mcp_call = _Router({
        "query": _qmd_query_result([_hit("kb/cuda.md", "Q1_0 CUDA byte_perm PR")]),
        "get": _qmd_get_result("Optimizes the Q1_0 CUDA dequant kernel."),
    })

    out = vt._run_knowledge_lookup("zzzqqq nonexistent topic")

    assert out == vt._no_knowledge("zzzqqq nonexistent topic")


def test_decision_lookup_hits_start_with_the_decision_frame(monkeypatch):
    monkeypatch.setattr(vt.httpx, "Client", _FakeFaulkner({
        "two processes": [_decision("Split the APK into two processes.", "lmkd kills processes.")]
    }))

    out = vt._run_decision_lookup("two processes")

    assert out.startswith(_DECISION_FRAME)
    assert "Decision: Split the APK into two processes." in out
    assert vt._DECISION_RETRIEVAL_FRAME == _DECISION_FRAME


def test_decision_lookup_miss_has_no_frame(monkeypatch):
    monkeypatch.setattr(vt.httpx, "Client", _FakeFaulkner({}))

    assert vt._run_decision_lookup("anything") == "I didn't find a recorded decision about anything."


def test_result_caps_leave_the_excerpt_budget_after_the_frame():
    assert vt._RESULT_CHARS["knowledge_lookup"] == 1800 + len(_KNOWLEDGE_FRAME)
    assert vt._RESULT_CHARS["decision_lookup"] == 1200 + len(_DECISION_FRAME)
    assert vt._RESULT_CHARS["conversation_lookup"] == 1200 + len(_CONVERSATION_FRAME)


# ── conversation_lookup (Genesis, its own tool) ──────────────────────────

def _defs(monkeypatch, genesis_up):
    _stub_arming(monkeypatch, genesis_up)
    return {t["name"]: t for t in vt.get_tool_defs()}


def test_conversation_lookup_armed_iff_genesis_probe_ok(monkeypatch):
    assert "conversation_lookup" in _defs(monkeypatch, True)
    assert "conversation_lookup" not in _defs(monkeypatch, False)


def test_conversation_lookup_never_armed_with_genesis_off(monkeypatch):
    monkeypatch.setenv("GENESIS_API_URL", "off")
    _stub_arming(monkeypatch, True)
    monkeypatch.setattr(vt, "_GENESIS_URL", vt._genesis_url_from_env())
    names = [t["name"] for t in vt.get_tool_defs()]
    assert "conversation_lookup" not in names
    assert vt._GENESIS_ARMED is False


def test_conversation_lookup_description_and_schema_pinned(monkeypatch):
    d = _defs(monkeypatch, True)["conversation_lookup"]
    assert d["description"] == (
        "Search the user's past conversations for what was said, asked or done "
        "before. Use ONLY when the user asks about the past: what you talked "
        "about, what they said or did, when something happened, 'remember "
        "when'. Not for facts about the user's life or setup now; use "
        "knowledge_lookup for those. Returns excerpts from past chat sessions; "
        "say what was said and roughly when, in 1-2 spoken sentences, and never "
        "present it as a current fact."
    )
    assert d["parameters"]["required"] == ["query"]
    assert d["parameters"]["properties"]["query"]["description"] == "What to look for in past conversations."


def test_knowledge_lookup_description_points_at_conversation_lookup(monkeypatch):
    d = next(t for t in vt.TOOL_DEFS if t["name"] == "knowledge_lookup")["description"]
    assert "and past conversations" not in d
    assert "source documents and" not in d
    assert "past conversations" not in d, "pointer is appended by get_tool_defs only when armed"


_CONV_POINTER = " For what was said or done in past conversations, use conversation_lookup."


def _kdesc(monkeypatch, genesis_up):
    _stub_arming(monkeypatch, genesis_up)
    monkeypatch.setattr(vt, "_probe", lambda url, payload: True)
    monkeypatch.setattr(vt, "_load_dropin_tools", lambda: [])
    return {t["name"]: t["description"] for t in vt.get_tool_defs()}["knowledge_lookup"]


def test_conversation_pointer_only_when_conversation_lookup_armed(monkeypatch):
    monkeypatch.setenv("VOICE_KNOWLEDGE_NAMES", "off")
    assert _CONV_POINTER in _kdesc(monkeypatch, True)
    assert "conversation_lookup" not in _kdesc(monkeypatch, False)


def _names_file(tmp_path, monkeypatch, text):
    f = tmp_path / "names.txt"
    f.write_text(text, encoding="utf-8")
    monkeypatch.setenv("VOICE_KNOWLEDGE_NAMES", str(f))
    return f


_NAMES_SENTENCE = (
    " The user's own projects, devices and services include: {}. A question about one of "
    "these is about the user's own setup: search first, never answer it from memory."
)
_HISTORY_CLAUSE = (
    " But a question about what was said or done in past conversations goes to "
    "conversation_lookup, even when it names one of these."
)


def test_knowledge_names_parsing(tmp_path, monkeypatch):
    _names_file(tmp_path, monkeypatch,
                "# comment\n\n  Garden   Bot  \nhomelab\nGARDEN BOT\nHomelab\n"
                + "x" * 41 + "\n" + "y" * 40 + "\n  # indented comment\n")
    assert vt._load_knowledge_names() == ["Garden Bot", "homelab", "y" * 40]


def test_knowledge_names_capped_at_40(tmp_path, monkeypatch, caplog):
    _names_file(tmp_path, monkeypatch, "\n".join(f"Name {i}" for i in range(55)))
    with caplog.at_level("INFO", logger=vt.__name__):
        names = vt._load_knowledge_names()
    assert names == [f"Name {i}" for i in range(40)]
    assert any("truncated" in r.getMessage() for r in caplog.records)


def test_knowledge_names_off_and_missing_leave_description_unchanged(tmp_path, monkeypatch, caplog):
    base = _kdesc(monkeypatch, True)
    monkeypatch.setenv("VOICE_KNOWLEDGE_NAMES", "OFF")
    assert _kdesc(monkeypatch, True) == base
    monkeypatch.setenv("VOICE_KNOWLEDGE_NAMES", str(tmp_path / "nope.txt"))
    with caplog.at_level("INFO", logger=vt.__name__):
        assert _kdesc(monkeypatch, True) == base
    assert any("nope.txt" in r.getMessage() for r in caplog.records)
    assert "own projects" not in base


def test_knowledge_names_default_path_is_the_sidecar(monkeypatch):
    monkeypatch.delenv("VOICE_KNOWLEDGE_NAMES", raising=False)
    assert vt._knowledge_names_path() == os.path.expanduser("~/speech-to-speech/knowledge_names.txt")
    monkeypatch.setenv("VOICE_KNOWLEDGE_NAMES", "  ")
    assert vt._knowledge_names_path() == os.path.expanduser("~/speech-to-speech/knowledge_names.txt")


def test_knowledge_names_sentence_exact_once_with_history_clause_iff_armed(tmp_path, monkeypatch):
    _names_file(tmp_path, monkeypatch, "Garden Bot\nHomelab\n")
    sentence = _NAMES_SENTENCE.format("Garden Bot, Homelab")
    armed = _kdesc(monkeypatch, True)
    assert armed.count(sentence) == 1
    assert armed.endswith(_CONV_POINTER + sentence + _HISTORY_CLAUSE)
    unarmed = _kdesc(monkeypatch, False)
    assert unarmed.endswith(sentence)
    assert "conversation_lookup" not in unarmed


def test_knowledge_names_read_at_call_time(tmp_path, monkeypatch):
    f = _names_file(tmp_path, monkeypatch, "Garden Bot\n")
    assert "Garden Bot" in _kdesc(monkeypatch, True)
    f.write_text("Atlas\n", encoding="utf-8")
    d = _kdesc(monkeypatch, True)
    assert "Atlas" in d and "Garden Bot" not in d


def test_knowledge_names_and_reminder_rewrite_coexist(tmp_path, monkeypatch):
    _names_file(tmp_path, monkeypatch, "Project Atlas\n")
    monkeypatch.setenv("VOICE_REMINDERS", "off")
    d = _kdesc(monkeypatch, True)
    assert vt._KNOWLEDGE_NO_REMINDERS in d
    assert vt._KNOWLEDGE_REMINDER_POINTER not in d
    assert _NAMES_SENTENCE.format("Project Atlas") in d


def test_knowledge_names_apply_under_voice_tools_pin(tmp_path, monkeypatch):
    _names_file(tmp_path, monkeypatch, "Project Atlas\n")
    monkeypatch.setenv("VOICE_TOOLS", "knowledge_lookup")
    monkeypatch.setattr(vt, "_load_dropin_tools", lambda: [])
    d = {t["name"]: t["description"] for t in vt.get_tool_defs()}["knowledge_lookup"]
    assert d.endswith(_NAMES_SENTENCE.format("Project Atlas"))
    assert "conversation_lookup" not in d


def test_conversation_lookup_hits_carry_frame_and_are_registered(monkeypatch):
    _arm_genesis(monkeypatch, _genesis_payload("we benchmarked the wakeword gate last week"))
    out = vt._run_conversation_lookup("wakeword gate")
    assert out.startswith(_CONVERSATION_FRAME)
    assert "benchmarked the wakeword gate" in out
    assert vt._DISPATCH["conversation_lookup"][0] is vt._run_conversation_lookup
    assert vt._BUILTIN_ACTIVITY_KIND["conversation_lookup"] == "memory"


def test_conversation_lookup_miss_text_is_exact(monkeypatch):
    _arm_genesis(monkeypatch, _genesis_payload())
    assert vt._run_conversation_lookup("wakeword gate") == "I didn't find that in your past conversations."


def test_conversation_lookup_relevance_floor_rejects_unrelated_hits(monkeypatch):
    _arm_genesis(monkeypatch, _genesis_payload("The owner is staying at the Lakeside Inn."))
    assert vt._run_conversation_lookup("wakeword gate") == vt._CONVERSATION_MISS


def test_conversation_lookup_unarmed_never_contacts_genesis(monkeypatch):
    fake = _FakeHTTP(post=_genesis_payload("leak"))
    monkeypatch.setattr(vt.httpx, "Client", fake)
    assert vt._run_conversation_lookup("leak") == vt._CONVERSATION_MISS
    assert fake.posts == []


# --- history questions routed to conversation_lookup -------------------------

def _history_route(monkeypatch, words, armed, turn=("hist-turn", 0)):
    calls = {"knowledge": [], "conversation": []}
    monkeypatch.setattr(vt, "_ARMED_NAMES", set(armed))
    monkeypatch.setattr(vt, "_USER_UTTERANCE_TEXT", {})
    monkeypatch.setattr(vt, "_USER_UTTERANCES", 0)
    for key, label in (("knowledge_lookup", "knowledge"), ("conversation_lookup", "conversation")):
        monkeypatch.setitem(vt._DISPATCH, key,
                            (lambda q, _l=label: calls[_l].append(q) or f"{_l} result", 1.0,
                             "query", "something to look up", f"{label} lookup", True))
    if words is not None:
        vt.note_user_utterance(words, turn[0], turn[1])
    return calls


def test_history_words_reroute_knowledge_lookup_to_conversation(monkeypatch, caplog):
    calls = _history_route(monkeypatch, "Did we ever talk about Hermes?",
                           {"knowledge_lookup", "conversation_lookup"})
    with caplog.at_level("INFO", logger=vt.logger.name):
        out = vt.execute_for_turn("knowledge_lookup", {"query": "Hermes"}, "hist-turn", 0)
    assert out == "conversation result"
    assert calls == {"knowledge": [], "conversation": ["Hermes"]}
    assert "history question -> conversation_lookup (model asked knowledge_lookup)" in caplog.text
    assert "voice_tools.execute: conversation_lookup" in caplog.text


def test_history_reroute_labels_the_activity_as_conversation_lookup(monkeypatch):
    calls = _history_route(monkeypatch, "What did we talk about last week?",
                           {"knowledge_lookup", "conversation_lookup"})
    began = []
    import types
    fake = types.SimpleNamespace(job_begin=lambda kind, **kw: began.append(kind) or "j",
                                 job_end=lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "speech_to_speech.client_media", fake)
    monkeypatch.setattr(sys.modules["speech_to_speech"], "client_media", fake, raising=False)
    monkeypatch.setitem(vt._BUILTIN_ACTIVITY_KIND, "conversation_lookup", "memory-conv")
    monkeypatch.setitem(vt._BUILTIN_ACTIVITY_KIND, "knowledge_lookup", "memory-know")
    vt.execute_for_turn("knowledge_lookup", {"query": "last week"}, "hist-turn", 0)
    assert began == ["memory-conv"]
    assert calls["knowledge"] == []


@pytest.mark.parametrize("words,armed", [
    ("Did we ever talk about Hermes?", {"knowledge_lookup"}),                      # not armed
    ("What is Hermes?", {"knowledge_lookup", "conversation_lookup"}),              # not history
    ("Remember that we talked about the echo gate last week",
     {"knowledge_lookup", "conversation_lookup"}),                                  # memory save
    (None, {"knowledge_lookup", "conversation_lookup"}),                            # no owner words
])
def test_history_reroute_does_not_fire(monkeypatch, words, armed):
    calls = _history_route(monkeypatch, words, armed)
    out = vt.execute_for_turn("knowledge_lookup", {"query": "Hermes"}, "hist-turn", 0)
    assert out == "knowledge result"
    assert calls == {"knowledge": ["Hermes"], "conversation": []}


def test_server_guard_for_media_does_not_invite_paraphrase(monkeypatch):
    monkeypatch.setattr(vt, "_ARMED_NAMES", {"make_picture"})
    monkeypatch.setitem(vt._DISPATCH, "make_picture",
                        (lambda idea, kind=None: "ran", 1.0, "idea", "an idea", "picture maker", True))
    vt.mark_server_picture_intent("a frog", kind="gif")
    out = vt.execute("make_picture", {"idea": "a frog"})  # even a call that omits kind
    assert out == ("The server already handled this request. Do not start it again and do not describe it; "
                   "the server's line is what to say.")
    vt.mark_server_picture_intent("a fox")
    assert "already started this picture job" in vt.execute("make_picture", {"idea": "a fox"})  # picture wording kept


@pytest.mark.parametrize("utterance,kind", [
    ("make me a gif of a frog jumping", "gif"),
    ("Make me a picture of a red fox", "picture"),
])
def test_server_caught_ask_blocks_the_models_same_turn_make_picture_call(
        tmp_path, monkeypatch, _restore_framework_stubs, utterance, kind):
    """Real call path. The server catch gets turn_key = the count of user messages in the chat history (an int);
    the model's tool call arrives with the VAD turn id ("turn_N") and revision. Those are independent counters,
    so the guard must not depend on them agreeing (live 2026-12-14 22:31: the duplicate ran and got "still making")."""
    import patches.test_stream_watchdog  # noqa: F401
    import patches.test_brain_control as brain_tests
    from patches import brain_control

    monkeypatch.setattr(brain_control, "voice_tools", vt)
    control = brain_tests._make_brain_control(tmp_path)
    control.tools_armed_names = ["make_picture"]
    runs = []
    monkeypatch.setattr(vt, "_ARMED_NAMES", {"make_picture"})
    monkeypatch.setitem(vt._DISPATCH, "make_picture",
                        (lambda idea, kind=None: runs.append((idea, kind)) or "Making it now.", 1.0,
                         "idea", "an idea", "picture maker", True))
    monkeypatch.setattr(vt, "_SERVER_PICTURE_INTENT_AT", None)
    monkeypatch.setattr(vt, "_SERVER_PICTURE_INTENT_TURN", None)
    monkeypatch.setattr(vt, "_USER_UTTERANCES", vt._USER_UTTERANCES)
    vt.note_user_utterance(utterance, turn_id="turn_7", turn_revision=0)  # the pipeline's transcription seam
    control._places_prompt(utterance, turn_key=4)  # 4th user message in the chat history
    assert len(runs) == 1
    # lm_output_processor: execute_for_turn(name, args, lm_output.turn_id, lm_output.turn_revision)
    dup = vt.execute_for_turn("make_picture", {"idea": "a frog", "kind": kind}, "turn_7", 0)
    assert len(runs) == 1, dup
    # a media catch stores the server's own run result, which the refused duplicate returns verbatim
    assert dup == "Making it now." if kind == "gif" else "already started this picture job" in dup
    vt.note_user_utterance("another", turn_id="turn_8", turn_revision=0)  # the next utterance is a fresh turn
    vt.execute_for_turn("make_picture", {"idea": "a frog", "kind": kind}, "turn_8", 0)
    assert len(runs) == 2


def test_refused_duplicate_returns_the_servers_own_note_and_handled_tools_follow_the_utterance_count(monkeypatch):
    note = "Say the text between the « » marks now, exactly as written, and say nothing else. «I'm still making your video.»"
    monkeypatch.setattr(vt, "_ARMED_NAMES", {"make_picture"})
    monkeypatch.setitem(vt._DISPATCH, "make_picture",
                        (lambda idea, kind=None: "ran", 1.0, "idea", "an idea", "picture maker", True))
    monkeypatch.setattr(vt, "_SERVER_PICTURE_INTENT_AT", None)
    monkeypatch.setattr(vt, "_USER_UTTERANCES", vt._USER_UTTERANCES)
    assert vt.server_handled_tools() == set()
    vt.mark_server_picture_intent("a frog", kind="video", result=note)
    assert vt.server_handled_tools() == {"make_picture"}
    assert vt.execute("make_picture", {"idea": "a frog", "kind": "picture"}) == note
    vt.mark_server_picture_intent("a fox")  # a picture catch stores no result: the picture guard text stays
    assert "already started this picture job" in vt.execute("make_picture", {"idea": "a fox"})
    vt.note_user_utterance("next")
    assert vt.server_handled_tools() == set()


def test_server_confirm_passes_the_gate_once_for_exactly_that_tool_and_arg(monkeypatch):
    calls = []
    monkeypatch.setattr(vt, "_ARMED_NAMES", {"delegate_to_hermes", "confirm_action"})
    monkeypatch.setattr(vt, "_CONFIRM_NAMES", {"delegate_to_hermes"})
    monkeypatch.setattr(vt, "_CONFIRM_REFUSED", None)
    monkeypatch.setattr(vt, "_CONFIRM_CONFIRMED", None)
    monkeypatch.setitem(vt._DISPATCH, "delegate_to_hermes",
                        (lambda task: calls.append(task) or "Handed off.", 1.0, "task", "a task", "agent handoff", True))
    assert vt.needs_confirm("delegate_to_hermes") and not vt.needs_confirm("web_search")
    vt.server_confirm("delegate_to_hermes", "find a hotel")
    assert vt.execute_server_handoff({"task": "find a museum"}, None, 0).startswith("That needs your explicit go-ahead")
    vt.server_confirm("delegate_to_hermes", "find a hotel")
    assert vt.execute_server_handoff({"task": "find a hotel"}, None, 0) == "Handed off."
    assert vt.execute_server_handoff({"task": "find a hotel"}, None, 0).startswith("That needs your explicit go-ahead")
    assert calls == ["find a hotel"]
    monkeypatch.setattr(vt, "_CONFIRM_NAMES", set())
    assert not vt.needs_confirm("delegate_to_hermes")
