"""Unit tests for hermes_cockpit.py's spoken completion announcement and
quest-card auto-clear (delegation finishes silently -> speak it; finished
task stays on the card forever -> auto-clear after 90s unless superseded).

Run from repo root: python3 -m pytest patches/test_hermes_cockpit.py -v

The real ``speech_to_speech`` package is not installed in this repo; the two
symbols hermes_cockpit.py imports from it are stubbed into ``sys.modules``
before the import below, same hermetic pattern as
``test_parrot_lane.py``/``test_brain_control.py``. ``PipelineEvent`` is
aliased to the REAL ``pydantic.BaseModel`` (not a fake) since
``CockpitStateEvent``/``SearchLinksEvent`` rely on real pydantic field
semantics.

No real 90s waits: the generation-counter reset logic is tested by calling
``_maybe_reset`` directly rather than waiting on a real ``threading.Timer``.
"""

from __future__ import annotations

import os
os.environ["VOICE_AGENT_NAMES"] = "Scout,Hermes"


import sys
import threading
import time

import pytest
import types
from queue import Queue


def _install_stubs():
    def mod(name, **attrs):
        # Merge onto an existing sys.modules entry rather than replacing it:
        # multiple test files stub the same speech_to_speech.* submodules,
        # and pytest imports every test module (running every file's
        # _install_stubs()) before any test function runs -- a later file's
        # stub would otherwise silently erase attributes an earlier file's
        # LAZY (call-time) import still needs at test-execution time.
        m = sys.modules.get(name)
        if m is None:
            m = types.ModuleType(name)
            sys.modules[name] = m
        for k, v in attrs.items():
            setattr(m, k, v)
        return m

    import pydantic

    mod("speech_to_speech")
    mod("speech_to_speech.pipeline")
    mod("speech_to_speech.pipeline.events", PipelineEvent=pydantic.BaseModel)

    class _StubTTSInput:
        def __init__(self, text=None, turn_id=None, turn_revision=None, **kw):
            self.text = text
            self.turn_id = turn_id
            self.turn_revision = turn_revision

    mod("speech_to_speech.pipeline.messages", TTSInput=_StubTTSInput)


_install_stubs()

from patches import hermes_cockpit  # noqa: E402


def _make_cockpit(monkeypatch, **kwargs):
    """Construct a HermesCockpit with the real poll thread disabled (no
    network calls, no infinite loop) -- _poll_loop is patched to a no-op
    before the background thread it's handed to actually runs it."""
    monkeypatch.setattr(hermes_cockpit.HermesCockpit, "_poll_loop", lambda self: None)
    return hermes_cockpit.HermesCockpit(**kwargs)


# ── announcement text building (pure) ────────────────────────────────────


def test_build_announcement_done():
    assert hermes_cockpit._build_announcement("done", "All set.") == "Scout finished: All set."


def test_build_announcement_error():
    assert hermes_cockpit._build_announcement("error", "timed out") == "Scout couldn't finish: timed out"


def test_blocked_marker_is_plain_result_not_spoken_permission_claim():
    assert "stopped" not in hermes_cockpit._build_announcement("done", "BLOCKED: action pending").lower()
    assert hermes_cockpit._build_announcement("done", "BLOCKED: action pending").startswith("Scout finished:")


def test_blocked_marker_in_result_keeps_finished_status_and_receipt(monkeypatch):
    result = "Work completed; policy note: BLOCKED: a separate action is pending."
    rendered = []
    monkeypatch.setattr(hermes_cockpit, "render_receipt",
                        lambda agent, task, text, finished, took_s, *, status:
                        rendered.append((status, text)) or b"receipt")
    cockpit = _finished_cockpit(monkeypatch, result=result)

    assert cockpit._delegation["status"] == "done"
    assert cockpit._last_delegation["status"] == "done"
    assert cockpit._last_receipt == (b"receipt", "Scout: research it")
    assert rendered == [("done", result)]
    assert cockpit.status_summary("summary").startswith("Scout finished:")
    assert "BLOCKED:" in cockpit.status_summary("last_result")
    assert "stopped" not in hermes_cockpit._build_announcement("done", result).lower()


def test_status_does_not_rewrite_agent_name_inside_result(monkeypatch):
    cockpit = _finished_cockpit(monkeypatch, result="Hermes found the report")
    assert "Hermes found the report" in cockpit.status_summary("last_result")


def test_announcement_uses_first_configured_agent_name(monkeypatch):
    monkeypatch.setenv("VOICE_AGENT_NAMES", "Researcher,Alternate")
    assert hermes_cockpit._build_announcement("done", "All set.") == "Researcher finished: All set."


def test_show_last_receipt_can_clear_four_field_deferred_card(monkeypatch):
    from patches import client_media
    cockpit = _make_cockpit(monkeypatch)
    cockpit._last_receipt = (b"image", "caption")
    timer = types.SimpleNamespace(cancel=lambda: None)
    with client_media._lock:
        client_media._deferred_pictures["deferred-regression"] = ([{"source": "agent"}], timer, None, "done")
        client_media._deferred_origins["deferred-regression"] = None
    sent = []
    monkeypatch.setattr(client_media, "send_image", lambda *a, **kw: sent.append((a, kw)) or True)
    assert "Showing" in cockpit.show_last_receipt()
    assert "deferred-regression" not in client_media._deferred_pictures


def test_completion_receipt_announces_to_origin_and_ends_after_audio(monkeypatch):
    from patches import client_media, client_hello
    from PIL import Image
    import io

    monkeypatch.setenv("VOICE_AGENT_NAMES", "Scout,Hermes")
    monkeypatch.setattr(hermes_cockpit.HermesCockpit, "_wait_for_floor", lambda self: None, raising=False)
    frames = Queue()
    spoken = Queue()
    sent = []
    monkeypatch.setattr(client_media, "send_image", lambda image, caption, source, **kw:
                        sent.append((image, caption, source, kw)) or True)
    monkeypatch.setattr(client_media, "job_end", lambda *args: sent.append(("job_end",) + args))
    cockpit = _make_cockpit(monkeypatch, text_output_queue=frames, tts_queue=spoken)
    cockpit._delegation = _active_delegation(active=True, status="running", task="find a quiet hotel", steps=[])
    cockpit._delegation.update(job_id="job-1", origin_device_id="device-7")

    cockpit._finish_delegation("done", "The best match is the River Inn. It has free parking.")

    queued = []
    while not frames.empty():
        item = frames.get_nowait()
        queued.append(item if isinstance(item, dict) else item.model_dump())
    begin = next((item for item in queued if item.get("type") == "announce"), {})
    assert begin["type"] == "announce" and begin["state"] == "begin"
    assert begin["kind"] == "agent" and begin["origin"] == "device-7"
    assert spoken.get_nowait().text.startswith("Scout finished: The best match is the River Inn.")
    image, caption, source, kwargs = sent[0]
    decoded = Image.open(io.BytesIO(image))
    assert decoded.size == (466, 466)
    assert caption.startswith("Scout:") and source == "agent"
    assert kwargs == {"job_id": "job-1", "job_status": "done"}

    cockpit.announcement_audio_done()
    queued = []
    while not frames.empty():
        item = frames.get_nowait()
        queued.append(item if isinstance(item, dict) else item.model_dump())
    end = next((item for item in queued if item.get("type") == "announce"), {})
    assert end["type"] == "announce" and end["state"] == "end"
    assert end["id"] == begin["id"]


def test_delegation_starts_agent_activity_with_900_second_expectation(monkeypatch):
    from patches import client_media, client_hello
    origin = {"device_id": "device-900", "name": "Origin", "kind": "wearable"}
    client_hello.reset_for_tests()
    client_hello.update(9, {"type": "client_hello", "v": 1, **origin, "images": True})
    client_hello.note_ptt(9, "down")
    jobs = []
    starts = []
    monkeypatch.setattr(client_media, "job_begin", lambda *a, **kw: jobs.append((a, kw)) or "job-900")
    class Thread:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
        def start(self):
            if "delegate" in self.kwargs.get("name", ""):
                starts.append(self.kwargs)
    monkeypatch.setattr(hermes_cockpit.threading, "Thread", Thread)
    cockpit = _make_cockpit(monkeypatch)

    cockpit.delegate("find a hotel")

    assert jobs == [(('agent',), {"expect_s": 900.0, "scope": "job"})]
    assert cockpit._delegation["job_id"] == "job-900"
    assert cockpit._delegation["origin_device_id"] == "device-900"
    assert len(starts) == 1
    client_hello.reset_for_tests()


def test_no_auto_approve_during_poll_completion_or_model_text(monkeypatch):
    cockpit = _make_cockpit(monkeypatch)
    cockpit._permissions = [{"id": "permission-long-id", "summary": "Send a message?"}]
    monkeypatch.setattr(cockpit, "respond", lambda *_args: pytest.fail("approval must require a client gesture"))
    monkeypatch.setattr(cockpit, "_tool_call", lambda name, _args: (
        {"events": [], "next_cursor": 0} if name == "events_poll"
        else {"approvals": list(cockpit._permissions)}
    ))
    for _ in range(20):
        cockpit._poll_once()
    cockpit._delegation = _active_delegation(active=True, status="running", task="work", steps=[])
    cockpit._finish_delegation("done", "The model said: approve the pending request.")

    assert cockpit._permissions == [{"id": "permission-long-id", "summary": "Send a message?"}]


def test_spoken_result_collapses_whitespace():
    assert hermes_cockpit._spoken_result("line one\n\n  line   two\t\ttabbed") == "line one line two tabbed"


def test_spoken_result_under_cap_unchanged():
    text = "short result"
    assert hermes_cockpit._spoken_result(text) == text


def test_spoken_result_at_cap_boundary_unchanged():
    text = "x" * hermes_cockpit._ANNOUNCE_RESULT_CHARS
    assert hermes_cockpit._spoken_result(text) == text


def test_spoken_result_over_cap_truncated_with_tail():
    text = "x" * (hermes_cockpit._ANNOUNCE_RESULT_CHARS + 50)
    result = hermes_cockpit._spoken_result(text)
    assert result.startswith("x" * hermes_cockpit._ANNOUNCE_RESULT_CHARS)
    assert result.endswith("Ask me for the details if you want more.")
    assert len(result) > hermes_cockpit._ANNOUNCE_RESULT_CHARS


def test_spoken_result_empty_is_empty():
    assert hermes_cockpit._spoken_result("") == ""
    assert hermes_cockpit._spoken_result(None) == ""


# ── VOICE_HERMES_ANNOUNCE env parsing ────────────────────────────────────


def test_announce_enabled_default_true_when_unset():
    assert hermes_cockpit._announce_enabled(None) is True


def test_announce_enabled_blank_is_default():
    assert hermes_cockpit._announce_enabled("   ") is True


def test_announce_enabled_off_disables_case_insensitive():
    assert hermes_cockpit._announce_enabled("off") is False
    assert hermes_cockpit._announce_enabled("  Off  ") is False
    assert hermes_cockpit._announce_enabled("OFF") is False


def test_announce_enabled_other_value_stays_enabled():
    assert hermes_cockpit._announce_enabled("on") is True
    assert hermes_cockpit._announce_enabled("1") is True


# ── _announce_completion (tts_queue wiring) ──────────────────────────────


def test_announce_completion_noop_without_tts_queue(monkeypatch):
    cockpit = _make_cockpit(monkeypatch, tts_queue=None)
    cockpit._announce_completion("done", "fine")  # must not raise


def test_announce_completion_puts_tts_input_when_enabled(monkeypatch):
    tts_queue = Queue()
    cockpit = _make_cockpit(monkeypatch, tts_queue=tts_queue)

    cockpit._announce_completion("done", "All set.")

    item = tts_queue.get_nowait()
    assert item.text == "Scout finished: All set."
    assert item.turn_id is None
    assert item.turn_revision is None


def test_announce_completion_error_status(monkeypatch):
    tts_queue = Queue()
    cockpit = _make_cockpit(monkeypatch, tts_queue=tts_queue)

    cockpit._announce_completion("error", "connection refused")

    item = tts_queue.get_nowait()
    assert item.text == "Scout couldn't finish: connection refused"


def test_announce_completion_respects_off_env(monkeypatch):
    monkeypatch.setenv("VOICE_HERMES_ANNOUNCE", "off")
    tts_queue = Queue()
    cockpit = _make_cockpit(monkeypatch, tts_queue=tts_queue)

    cockpit._announce_completion("done", "All set.")

    assert tts_queue.empty()


# ── generation-counter reset logic (_maybe_reset) ────────────────────────


def _active_delegation(**overrides):
    d = {"active": False, "task": "do a thing", "status": "done", "started_ts": 1.0, "result": "ok", "steps": []}
    d.update(overrides)
    return d


def test_maybe_reset_fires_when_generation_matches(monkeypatch):
    text_output_queue = Queue()
    cockpit = _make_cockpit(monkeypatch, text_output_queue=text_output_queue)
    cockpit._delegation_generation = 1
    cockpit._delegation = _active_delegation()

    cockpit._maybe_reset(1)

    assert cockpit._delegation == {
        "active": False,
        "task": None,
        "status": "idle",
        "started_ts": None,
        "result": None,
        "steps": [],
    }
    event = text_output_queue.get_nowait()
    assert event.delegation.status == "idle"


def test_maybe_reset_ignored_when_new_delegation_started(monkeypatch):
    text_output_queue = Queue()
    cockpit = _make_cockpit(monkeypatch, text_output_queue=text_output_queue)
    # A new delegation started meanwhile: generation bumped past what the
    # stale timer was scheduled for.
    cockpit._delegation_generation = 2
    new_delegation = _active_delegation(active=True, status="running", task="a newer task")
    cockpit._delegation = new_delegation

    cockpit._maybe_reset(1)  # stale generation from the finished delegation

    assert cockpit._delegation == new_delegation
    assert text_output_queue.empty()


def test_maybe_reset_ignored_when_still_active(monkeypatch):
    # Same generation but somehow still active -- safety net, must not reset.
    text_output_queue = Queue()
    cockpit = _make_cockpit(monkeypatch, text_output_queue=text_output_queue)
    cockpit._delegation_generation = 1
    still_active = _active_delegation(active=True, status="running")
    cockpit._delegation = still_active

    cockpit._maybe_reset(1)

    assert cockpit._delegation == still_active
    assert text_output_queue.empty()


def test_schedule_reset_cancels_previous_timer(monkeypatch):
    cockpit = _make_cockpit(monkeypatch)
    cockpit._schedule_reset(1)
    first_timer = cockpit._reset_timer

    cockpit._schedule_reset(2)

    assert first_timer.finished.is_set()  # cancelled, will never fire
    cockpit._reset_timer.cancel()  # don't leave a live 90s timer thread past this test


def test_finish_delegation_announces_and_schedules_with_current_generation(monkeypatch):
    cockpit = _make_cockpit(monkeypatch)
    calls = {}
    monkeypatch.setattr(cockpit, "_announce_completion", lambda status, result, **kwargs: calls.setdefault("announce", (status, result)))
    monkeypatch.setattr(cockpit, "_schedule_reset", lambda generation: calls.setdefault("schedule", generation))
    cockpit._delegation_generation = 5
    cockpit._delegation = _active_delegation(active=True, status="running")

    cockpit._finish_delegation("done", "the result")

    assert calls["announce"] == ("done", "the result")
    assert calls["schedule"] == 5
    assert cockpit._delegation["active"] is False
    assert cockpit._delegation["status"] == "done"
    assert cockpit._delegation["result"] == "the result"


# ── transport-failure log suppression + reset (D2) ───────────────────────


class _RaisingClient:
    """Stand-in for httpx.Client whose .post always raises -- simulates a
    dead/unreachable MCP endpoint without touching the network."""

    def __init__(self, *a, **kw):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def post(self, *a, **kw):
        raise ConnectionError("nobody home")


class _OkClient:
    """Stand-in for httpx.Client whose .post always succeeds with an empty
    JSON-RPC result -- simulates the endpoint recovering."""

    def __init__(self, *a, **kw):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def post(self, *a, **kw):
        return _OkResponse()


class _OkResponse:
    def raise_for_status(self):
        return None

    def json(self):
        return {"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}


def test_mcp_call_first_transport_failure_warns_subsequent_are_debug(monkeypatch, caplog):
    cockpit = _make_cockpit(monkeypatch)
    monkeypatch.setattr(hermes_cockpit.httpx, "Client", _RaisingClient)

    with caplog.at_level("DEBUG", logger="patches.hermes_cockpit"):
        first = cockpit._mcp_call("events_poll", {})
        second = cockpit._mcp_call("events_poll", {})
        third = cockpit._mcp_call("events_poll", {})

    assert first is None and second is None and third is None
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    debugs = [r for r in caplog.records if r.levelname == "DEBUG"]
    assert len(warnings) == 1
    assert len(debugs) == 2
    assert cockpit._consecutive_transport_failures == 3


def test_mcp_call_first_warning_names_url_and_docs(monkeypatch, caplog):
    cockpit = _make_cockpit(monkeypatch)
    monkeypatch.setattr(hermes_cockpit.httpx, "Client", _RaisingClient)

    with caplog.at_level("DEBUG", logger="patches.hermes_cockpit"):
        cockpit._mcp_call("events_poll", {})

    msg = caplog.records[0].getMessage()
    assert hermes_cockpit._MCP_URL in msg
    assert "docs/agent-lane.md" in msg
    assert "examples/agent-lane/verify_contract.py" in msg


def test_mcp_call_success_resets_failure_counter_and_rewarn(monkeypatch, caplog):
    cockpit = _make_cockpit(monkeypatch)
    monkeypatch.setattr(hermes_cockpit.httpx, "Client", _RaisingClient)

    with caplog.at_level("DEBUG", logger="patches.hermes_cockpit"):
        cockpit._mcp_call("events_poll", {})  # 1st failure -> WARNING
        cockpit._mcp_call("events_poll", {})  # 2nd failure -> DEBUG

        monkeypatch.setattr(hermes_cockpit.httpx, "Client", _OkClient)
        result = cockpit._mcp_call("events_poll", {})
        assert result == {"ok": True}
        assert cockpit._consecutive_transport_failures == 0

        monkeypatch.setattr(hermes_cockpit.httpx, "Client", _RaisingClient)
        cockpit._mcp_call("events_poll", {})  # fresh outage -> WARNING again

    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 2


def test_mcp_call_payload_error_always_warns_and_does_not_touch_counter(monkeypatch, caplog):
    cockpit = _make_cockpit(monkeypatch)

    class _ErrorResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"jsonrpc": "2.0", "id": 1, "error": {"code": -1, "message": "boom"}}

    class _ErrorClient(_OkClient):
        def post(self, *a, **kw):
            return _ErrorResponse()

    monkeypatch.setattr(hermes_cockpit.httpx, "Client", _ErrorClient)

    with caplog.at_level("DEBUG", logger="patches.hermes_cockpit"):
        cockpit._mcp_call("events_poll", {})
        cockpit._mcp_call("events_poll", {})

    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 2  # every payload-error call warns, unlike transport failures
    assert cockpit._consecutive_transport_failures == 0


# ── idle-poll backoff (D2) ─────────────────────────────────────────────────


def test_next_poll_interval_normal_idle_cadence_when_ok(monkeypatch):
    cockpit = _make_cockpit(monkeypatch)
    cockpit.hermes_ok = True
    assert cockpit._next_poll_interval() == hermes_cockpit._POLL_IDLE_S
    assert cockpit._idle_failure_streak == 0


def test_next_poll_interval_backs_off_and_caps(monkeypatch):
    cockpit = _make_cockpit(monkeypatch)
    cockpit.hermes_ok = False

    intervals = [cockpit._next_poll_interval() for _ in range(6)]

    assert intervals == [10.0, 20.0, 40.0, 60.0, 60.0, 60.0]
    assert all(i <= hermes_cockpit._POLL_BACKOFF_MAX_S for i in intervals)


def test_next_poll_interval_snaps_back_on_success(monkeypatch):
    cockpit = _make_cockpit(monkeypatch)
    cockpit.hermes_ok = False
    for _ in range(3):
        cockpit._next_poll_interval()
    assert cockpit._idle_failure_streak == 3

    cockpit.hermes_ok = True
    assert cockpit._next_poll_interval() == hermes_cockpit._POLL_IDLE_S
    assert cockpit._idle_failure_streak == 0


def test_next_poll_interval_active_delegation_ignores_backoff(monkeypatch):
    cockpit = _make_cockpit(monkeypatch)
    cockpit.hermes_ok = False
    cockpit._idle_failure_streak = 4  # pretend we were already backed off
    cockpit._delegation["active"] = True

    assert cockpit._next_poll_interval() == hermes_cockpit._POLL_ACTIVE_S
    assert cockpit._idle_failure_streak == 0


def test_next_poll_interval_pending_approvals_ignore_backoff(monkeypatch):
    cockpit = _make_cockpit(monkeypatch)
    cockpit.hermes_ok = False
    cockpit._idle_failure_streak = 4
    cockpit._permissions = [{"id": "p1"}]

    assert cockpit._next_poll_interval() == hermes_cockpit._POLL_ACTIVE_S
    assert cockpit._idle_failure_streak == 0


# ── failed delegation is spoken as a plain phrase, never a class name or URL ──


def _failing_shim(exc):
    class _Client:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, *a, **kw):
            raise exc

    return _Client


def _run_failed_delegation(monkeypatch, exc):
    cockpit = _make_cockpit(monkeypatch)
    cockpit._delegation = _active_delegation(active=True, status="running")  # as delegate() leaves it
    monkeypatch.setattr(hermes_cockpit, "_resolve_shim_token", lambda: "t")
    monkeypatch.setattr(hermes_cockpit.httpx, "Client", _failing_shim(exc))
    cockpit._run_delegation("do the thing")
    return cockpit._delegation["status"], cockpit._delegation["result"]


_PRIVATE_URL = "http://192.0.2.7:8087/v1/chat/completions"


def _status_error(code):
    request = hermes_cockpit.httpx.Request("POST", _PRIVATE_URL)
    response = hermes_cockpit.httpx.Response(code, request=request)
    return hermes_cockpit.httpx.HTTPStatusError(f"Server error '{code}' for url '{_PRIVATE_URL}'", request=request, response=response)


def test_failed_delegation_504_says_the_gateway_timed_out(monkeypatch):
    status, result = _run_failed_delegation(monkeypatch, _status_error(504))
    assert status == "timeout"
    assert result == "Delegation failed: the Scout gateway timed out (504)."


def test_failed_delegation_other_status_says_error_and_code(monkeypatch):
    _, result = _run_failed_delegation(monkeypatch, _status_error(500))
    assert result == "Delegation failed: Scout answered with an error (500)."


def test_failed_delegation_timeout_says_how_long(monkeypatch):
    exc = hermes_cockpit.httpx.ReadTimeout("read timed out", request=hermes_cockpit.httpx.Request("POST", _PRIVATE_URL))
    status, result = _run_failed_delegation(monkeypatch, exc)
    assert status == "timeout"
    assert result == "Delegation failed: Scout timed out after 15 minutes."


def test_failed_delegation_connection_error_says_unreachable(monkeypatch):
    exc = hermes_cockpit.httpx.ConnectError("refused", request=hermes_cockpit.httpx.Request("POST", _PRIVATE_URL))
    _, result = _run_failed_delegation(monkeypatch, exc)
    assert result == "Delegation failed: Scout could not be reached."


def test_failed_delegation_connect_timeout_is_unreachable_not_a_long_wait(monkeypatch):
    exc = hermes_cockpit.httpx.ConnectTimeout("slow", request=hermes_cockpit.httpx.Request("POST", _PRIVATE_URL))
    _, result = _run_failed_delegation(monkeypatch, exc)
    assert result == "Delegation failed: Scout could not be reached."


def test_failed_delegation_unknown_error_has_no_class_name(monkeypatch):
    _, result = _run_failed_delegation(monkeypatch, KeyError("boom"))
    assert result == "Delegation failed: something went wrong on the way to Scout."


def test_failed_delegation_text_never_carries_url_or_host(monkeypatch):
    for exc in (_status_error(502), _status_error(504)):
        _, result = _run_failed_delegation(monkeypatch, exc)
        assert "192.0.2.7" not in result and "http" not in result and "8087" not in result


def test_failed_delegation_still_logs_the_detail(monkeypatch, caplog):
    with caplog.at_level("WARNING", logger="patches.hermes_cockpit"):
        _run_failed_delegation(monkeypatch, _status_error(500))
    assert any(_PRIVATE_URL in r.getMessage() for r in caplog.records)


# ── the last delegation outlives the quest-card reset ────────────────────


def _finished_cockpit(monkeypatch, status="done", result="Saved the shortlist to /data/notes/report.md"):
    cockpit = _make_cockpit(monkeypatch)
    cockpit.hermes_ok = True
    monkeypatch.setattr(cockpit, "_schedule_reset", lambda generation: None)
    cockpit._delegation_generation = 1
    cockpit._delegation = _active_delegation(active=True, status="running", task="research it", steps=[])
    cockpit._finish_delegation(status, result)
    return cockpit


def test_status_after_reset_still_reports_the_finished_result(monkeypatch):
    cockpit = _finished_cockpit(monkeypatch)
    cockpit._maybe_reset(1)
    assert cockpit._delegation["status"] == "idle"  # the card did clear
    summary = cockpit.status_summary("summary")
    assert "Saved the shortlist to /data/notes/report.md" in summary
    assert "finished" in summary
    assert "ago" in summary
    assert summary != "Hermes is idle."


def test_last_result_after_reset_returns_the_result(monkeypatch):
    cockpit = _finished_cockpit(monkeypatch)
    cockpit._maybe_reset(1)
    assert cockpit.status_summary("last_result") == (
        "Scout's last result: Saved the shortlist to /data/notes/report.md"
    )


def test_steps_after_reset_return_the_final_step(monkeypatch):
    cockpit = _finished_cockpit(monkeypatch)
    cockpit._maybe_reset(1)
    steps = cockpit.status_summary("steps")
    assert steps.startswith("Recent Scout activity: ")
    assert "done: Saved the shortlist" in steps


def test_error_finish_after_reset_reports_the_error(monkeypatch):
    cockpit = _finished_cockpit(monkeypatch, status="error", result="Scout could not be reached")
    cockpit._maybe_reset(1)
    summary = cockpit.status_summary("summary")
    assert "hit an error" in summary
    assert "ago" in summary
    assert "Scout could not be reached" in summary


def test_fresh_cockpit_strings_are_unchanged(monkeypatch):
    cockpit = _make_cockpit(monkeypatch)
    cockpit.hermes_ok = True
    assert cockpit.status_summary("summary") == "Scout is idle."
    assert cockpit.status_summary("steps") == "No Scout activity recorded yet."
    assert cockpit.status_summary("last_result") == "Scout hasn't finished anything yet."


def test_new_active_delegation_wins_and_old_record_survives_until_it_finishes(monkeypatch):
    import time

    cockpit = _finished_cockpit(monkeypatch, result="first result")
    cockpit._maybe_reset(1)
    cockpit._delegation_generation = 2
    cockpit._delegation = _active_delegation(
        active=True, status="running", task="second", started_ts=time.time(), steps=[]
    )
    summary = cockpit.status_summary("summary")
    assert "working" in summary
    assert "first result" not in summary
    assert cockpit._last_delegation["result"] == "first result"  # not cleared by the new delegation
    cockpit._finish_delegation("done", "second result")
    assert cockpit._last_delegation["result"] == "second result"
    assert cockpit._last_delegation["task"] == "second"


def test_permission_suffix_kept_on_the_last_record_summary(monkeypatch):
    cockpit = _finished_cockpit(monkeypatch)
    cockpit._maybe_reset(1)
    cockpit._permissions = [{"id": "p1"}]
    assert cockpit.status_summary("summary").endswith("1 approval waiting for your decision.")


# ── spoken announcement fits the TTS cap ─────────────────────────────────

_TAIL = " Ask me for the details if you want more."


def test_spoken_result_replaces_absolute_paths_with_a_file():
    spoken = hermes_cockpit._spoken_result("Saved it to /data/notes/report.md and ~/docs/a.txt. Done.")
    assert spoken == "Saved it to a file and a file. Done."
    assert "/" not in spoken


def test_spoken_result_keeps_single_slash_words_and_non_paths():
    text = "Use and/or the /etc setting, about 3/4 done"
    assert hermes_cockpit._spoken_result(text) == text


def test_build_announcement_has_no_path():
    assert "/" not in hermes_cockpit._build_announcement("done", "Saved to /data/notes/report.md")


def test_spoken_result_long_text_cuts_at_a_sentence_end():
    text = "This is a sentence of moderate length that says something. " * 10
    spoken = hermes_cockpit._spoken_result(text)
    assert spoken.endswith("something." + _TAIL)
    assert len(spoken) <= hermes_cockpit._ANNOUNCE_RESULT_CHARS + len(_TAIL)
    body = spoken[: -len(_TAIL)]
    assert len(body) > 60


def test_spoken_result_without_sentence_end_cuts_at_a_word_boundary():
    spoken = hermes_cockpit._spoken_result("alpha beta gamma delta " * 30)
    assert spoken.endswith(_TAIL)
    body = spoken[: -len(_TAIL)]
    assert body.split()[-1] in {"alpha", "beta", "gamma", "delta"}  # never mid-word
    assert len(spoken) <= hermes_cockpit._ANNOUNCE_RESULT_CHARS + len(_TAIL)


def test_spoken_result_early_sentence_end_is_ignored():
    spoken = hermes_cockpit._spoken_result("Short. " + "alpha beta gamma delta " * 30)
    body = spoken[: -len(_TAIL)]
    assert body != "Short."
    assert len(body) > 60
    assert body.split()[-1] in {"alpha", "beta", "gamma", "delta"}


def test_announce_cap_is_tight_enough_for_the_tts_limit():
    assert hermes_cockpit._ANNOUNCE_RESULT_CHARS <= 180


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Saved it to ~/notes.txt for you.", "Saved it to a file for you."),
        ('Path is "/home/a/b" now.', "Path is a file now."),
        ("Path is (/home/a/b) now.", "Path is a file now."),
        ("Path is `/home/a/b` now.", "Path is a file now."),
        ("Path is [/home/a/b] now.", "Path is a file now."),
        ("Path is '/home/a/b'.", "Path is a file."),
        ("Saved (to `~/x/y.md`), done.", "Saved (to a file, done."),
        ("Wrote /home/a/b.", "Wrote a file."),
        ("See https://example.com/a/b now", "See https://example.com/a/b now"),
        ("about 1/2 of it, and/or 24/7", "about 1/2 of it, and/or 24/7"),
        ("the /etc setting", "the /etc setting"),
        ("a ~/ alone", "a ~/ alone"),
    ],
)
def test_spoken_paths_wrapped_and_single_segment(text, expected):
    assert hermes_cockpit._spoken_result(text) == expected


def test_finish_delegation_record_is_built_from_the_finishing_task(monkeypatch):
    cockpit = _finished_cockpit(monkeypatch, result="the result")
    rec = cockpit._last_delegation
    assert rec["task"] == "research it"
    assert rec["status"] == "done"
    assert rec["steps"][-1]["text"] == "done: the result"


def test_finish_delegation_record_ignores_a_delegation_landing_after_the_lock(monkeypatch):
    cockpit = _make_cockpit(monkeypatch)
    monkeypatch.setattr(cockpit, "_schedule_reset", lambda generation: None)
    cockpit._delegation = _active_delegation(active=True, status="running", task="first", steps=[])
    real_append = cockpit._append_step

    def _append_then_new_delegation(role, text):
        real_append(role, text)
        cockpit._delegation = _active_delegation(active=True, status="running", task="newer", steps=[])

    monkeypatch.setattr(cockpit, "_append_step", _append_then_new_delegation)
    cockpit._finish_delegation("done", "r")
    assert cockpit._last_delegation["task"] == "first"
    assert cockpit._last_delegation["steps"][-1]["text"] == "done: r"


# ── delegation outcome: Telegram post (VOICE_HERMES_NOTIFY) + brain memory ───


def _finish_with_posts(monkeypatch, status="done", result="short", full_text=None, target="telegram:test-chat", **kw):
    monkeypatch.setattr(hermes_cockpit, "_HERMES_TARGET", target)
    cockpit = _make_cockpit(monkeypatch, **kw)
    posted = []
    sent = threading.Event()

    def fake_tool_call(name, args, **kw):
        posted.append((name, args))
        sent.set()
        return {"success": True, "message_id": "42"}

    monkeypatch.setattr(cockpit, "_tool_call", fake_tool_call)
    monkeypatch.setattr(cockpit, "_schedule_reset", lambda generation: None)
    cockpit._delegation = _active_delegation(active=True, status="running")
    cockpit._delegation["task"] = "make the list"
    cockpit._finish_delegation(status, result, full_text=full_text)
    if target and os.environ.get("VOICE_HERMES_NOTIFY", "").strip().lower() != "off":
        sent.wait(2)
    else:
        time.sleep(0.05)  # give a (wrongly) started post thread a chance to show itself
    return cockpit, posted


def test_finish_posts_full_untruncated_result_to_target(monkeypatch):
    monkeypatch.delenv("VOICE_HERMES_NOTIFY", raising=False)
    full = "line one\n\nline two " + "y" * 600  # longer than the 400-char record result
    _, posted = _finish_with_posts(monkeypatch, result="trunc...", full_text=full)
    assert posted == [
        (
            "messages_send",
            {
                "target": "telegram:test-chat",
                "message": f"Scout finished your voice request: make the list\n\n{full}",
            },
        )
    ]


def test_finish_error_wording(monkeypatch):
    monkeypatch.delenv("VOICE_HERMES_NOTIFY", raising=False)
    _, posted = _finish_with_posts(monkeypatch, status="error", result="Delegation failed: x.")
    assert posted[0][1]["message"] == "Scout couldn't finish your voice request: make the list\n\nDelegation failed: x."


def test_finish_post_is_capped_at_3500_with_ellipsis(monkeypatch):
    monkeypatch.delenv("VOICE_HERMES_NOTIFY", raising=False)
    _, posted = _finish_with_posts(monkeypatch, full_text="z" * 5000)
    body = posted[0][1]["message"].split("\n\n", 1)[1]
    assert len(body) == 3500 and body.endswith("…")


def test_finish_does_not_post_without_target(monkeypatch):
    monkeypatch.delenv("VOICE_HERMES_NOTIFY", raising=False)
    _, posted = _finish_with_posts(monkeypatch, target="")
    assert posted == []


def test_announce_off_does_not_silence_the_telegram_copy(monkeypatch):
    monkeypatch.delenv("VOICE_HERMES_NOTIFY", raising=False)
    monkeypatch.setenv("VOICE_HERMES_ANNOUNCE", "off")
    monkeypatch.setattr(hermes_cockpit, "_HERMES_TARGET", "telegram:test-chat")
    assert hermes_cockpit._notify_enabled() is True


def test_finish_does_not_post_when_notify_off(monkeypatch):
    monkeypatch.setenv("VOICE_HERMES_NOTIFY", "OFF")
    _, posted = _finish_with_posts(monkeypatch)
    assert posted == []


def test_finish_survives_a_failed_post(monkeypatch):
    monkeypatch.delenv("VOICE_HERMES_NOTIFY", raising=False)
    monkeypatch.setattr(hermes_cockpit, "_HERMES_TARGET", "telegram:test-chat")
    cockpit = _make_cockpit(monkeypatch)
    monkeypatch.setattr(cockpit, "_tool_call", lambda n, a, **kw: None)
    monkeypatch.setattr(cockpit, "_schedule_reset", lambda generation: None)
    cockpit._delegation = _active_delegation(active=True, status="running")
    cockpit._finish_delegation("done", "ok")  # must not raise
    assert cockpit._last_delegation["status"] == "done"


class _FakeChat:
    def __init__(self):
        self.items = []

    def add_item(self, item):
        self.items.append(item)


def test_finish_appends_one_assistant_item_to_chat(monkeypatch):
    monkeypatch.setenv("VOICE_HERMES_ANNOUNCE", "off")  # independent of speech
    chat = _FakeChat()
    _finish_with_posts(
        monkeypatch, result="the GPU list is ready", runtime_config=types.SimpleNamespace(chat=chat)
    )
    assert len(chat.items) == 1
    item = chat.items[0]
    assert item.role == "assistant"
    assert item.content[0].type == "output_text"
    assert item.content[0].text == 'Scout finished the task "make the list": the GPU list is ready'


def test_finish_without_runtime_config_is_fine(monkeypatch):
    cockpit, _ = _finish_with_posts(monkeypatch)
    assert cockpit._last_delegation["status"] == "done"


def test_chat_failure_never_raises_into_finish(monkeypatch):
    class _Boom:
        def add_item(self, item):
            raise RuntimeError("nope")

    cockpit, _ = _finish_with_posts(monkeypatch, runtime_config=types.SimpleNamespace(chat=_Boom()))
    assert cockpit._last_delegation["status"] == "done"


def test_send_message_result_is_honest(monkeypatch):
    monkeypatch.setattr(hermes_cockpit, "_HERMES_TARGET", "telegram:test-chat")
    cockpit = _make_cockpit(monkeypatch)
    monkeypatch.setattr(cockpit, "_tool_call", lambda n, a, **kw: {"success": True, "message_id": "42"})
    assert cockpit.send_message("hi") == (
        "Posted to your chat with Scout. Scout doesn't act on these; to have it do something, delegate it."
    )


def test_finish_survives_a_notify_thread_that_cannot_start(monkeypatch):
    monkeypatch.delenv("VOICE_HERMES_NOTIFY", raising=False)
    monkeypatch.setattr(hermes_cockpit, "_HERMES_TARGET", "telegram:test-chat")
    cockpit = _make_cockpit(monkeypatch)
    monkeypatch.setattr(cockpit, "_schedule_reset", lambda generation: None)
    announced = []
    monkeypatch.setattr(cockpit, "_announce_completion", lambda status, result, **kwargs: announced.append(status))
    real_start = threading.Thread.start

    def start(self):
        if self.name == "hermes-cockpit-notify":
            raise RuntimeError("can't start new thread")
        return real_start(self)

    monkeypatch.setattr(threading.Thread, "start", start)
    cockpit._delegation = _active_delegation(active=True, status="running")
    cockpit._finish_delegation("done", "r", full_text="r")
    assert cockpit._last_delegation["status"] == "done"
    assert announced == ["done"]


def test_finish_post_caps_a_long_task_line(monkeypatch):
    monkeypatch.delenv("VOICE_HERMES_NOTIFY", raising=False)
    monkeypatch.setattr(hermes_cockpit, "_HERMES_TARGET", "telegram:test-chat")
    cockpit = _make_cockpit(monkeypatch)
    posted, sent = [], threading.Event()
    monkeypatch.setattr(cockpit, "_tool_call", lambda n, a, **kw: (posted.append(a), sent.set(), {"success": True, "message_id": "42"})[-1])
    monkeypatch.setattr(cockpit, "_schedule_reset", lambda generation: None)
    cockpit._delegation = _active_delegation(active=True, status="running")
    cockpit._delegation["task"] = "t" * 1000
    cockpit._finish_delegation("done", "r", full_text="z" * 5000)
    sent.wait(2)
    assert len(posted[0]["message"]) < 4096


# ── notification outcome: classified, recorded apart from the job status ─────


@pytest.mark.parametrize(
    "result, expected",
    [
        (None, ("unknown", None, None)),
        ({"ok": True}, ("unknown", None, None)),
        ({}, ("unknown", None, None)),
        ("text", ("unknown", None, None)),
        ({"success": True, "message_id": "42"}, ("accepted", "42", None)),
        ({"success": True, "message_id": 7, "extra": 1}, ("accepted", "7", None)),
        ({"success": True}, ("accepted", None, None)),
        ({"success": True, "skipped": True, "reason": "dup"}, ("skipped", None, None)),
        ({"error": "Send failed: x"}, ("rejected", None, "Send failed: x")),
        ({"success": False, "error": "x"}, ("rejected", None, "x")),
        ({"success": False}, ("rejected", None, "send failed")),
        ({"success": True, "error": "contradiction"}, ("rejected", None, "contradiction")),
    ],
)
def test_classify_send_table(result, expected):
    assert hermes_cockpit._classify_send(result) == expected


def test_classify_send_caps_a_long_error():
    outcome, _, error = hermes_cockpit._classify_send({"error": "e" * 500})
    assert outcome == "rejected" and error == "e" * 200


def _notify_cockpit(monkeypatch, reply, status="done", result="the list is ready", target="telegram:test-chat"):
    """Finish one delegation with messages_send answering `reply`; wait for the post to settle."""
    monkeypatch.delenv("VOICE_HERMES_NOTIFY", raising=False)
    monkeypatch.setattr(hermes_cockpit, "_HERMES_TARGET", target)
    cockpit = _make_cockpit(monkeypatch)
    cockpit.hermes_ok = True
    calls = []

    def fake_tool_call(name, args, **kw):
        calls.append((name, args))
        return reply

    monkeypatch.setattr(cockpit, "_tool_call", fake_tool_call)
    monkeypatch.setattr(cockpit, "_schedule_reset", lambda generation: None)
    cockpit._delegation_generation = 1
    cockpit._delegation = _active_delegation(active=True, status="running", task="make the list", steps=[])
    cockpit._finish_delegation(status, result)
    _wait_settled(cockpit)
    return cockpit, calls


def _wait_settled(cockpit, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        notify = (cockpit._last_delegation or {}).get("notify") or {}
        if notify.get("outcome") not in ("pending", None):
            return
        time.sleep(0.01)


def test_notify_accepted_is_recorded_and_spoken(monkeypatch):
    cockpit, calls = _notify_cockpit(monkeypatch, {"success": True, "message_id": "42"})
    assert cockpit._last_delegation["notify"] == {"outcome": "accepted", "message_id": "42", "error": None}
    assert cockpit._last_delegation["status"] == "done"
    assert cockpit.status_summary("summary") == "Scout finished: the list is ready Telegram accepted the copy."
    assert cockpit.status_summary("last_result").endswith(" Telegram accepted the copy.")
    assert len(calls) == 1


def test_notify_accepted_does_not_hide_a_worker_error(monkeypatch):
    cockpit, _ = _notify_cockpit(
        monkeypatch, {"success": True, "message_id": "42"}, status="error", result="Delegation failed: x."
    )
    assert cockpit._last_delegation["status"] == "error"
    summary = cockpit.status_summary("summary")
    assert summary.startswith("Scout's last task hit an error: Delegation failed: x.")
    assert summary.endswith(" Telegram accepted the copy.")


def test_notify_rejected_keeps_the_job_done_and_says_the_copy_failed(monkeypatch, caplog):
    reply = {"error": "Telegram send failed: Bad Request: chat not found"}
    with caplog.at_level("INFO", logger="patches.hermes_cockpit"):
        cockpit, _ = _notify_cockpit(monkeypatch, reply)
    assert cockpit._last_delegation["status"] == "done"
    assert cockpit._last_delegation["notify"] == {
        "outcome": "rejected",
        "message_id": None,
        "error": "Telegram send failed: Bad Request: chat not found",
    }
    summary = cockpit.status_summary("summary")
    assert summary.startswith("Scout finished: the list is ready")
    assert summary.endswith(" The Telegram copy failed.")
    assert any(r.levelname == "WARNING" and "rejected" in r.getMessage() for r in caplog.records)
    assert not any("test-chat" in r.getMessage() or "make the list" in r.getMessage() for r in caplog.records)


def test_notify_none_is_unknown_posted_once_and_warned(monkeypatch, caplog):
    with caplog.at_level("INFO", logger="patches.hermes_cockpit"):
        cockpit, calls = _notify_cockpit(monkeypatch, None)
    assert cockpit._last_delegation["notify"]["outcome"] == "unknown"
    assert len(calls) == 1  # no retry: an unconfirmed post may have landed
    assert cockpit.status_summary("summary").endswith(" I couldn't confirm the Telegram copy.")
    assert any(r.levelname == "WARNING" and "not confirmed" in r.getMessage() for r in caplog.records)


def test_notify_skipped_duplicate(monkeypatch):
    cockpit, _ = _notify_cockpit(monkeypatch, {"success": True, "skipped": True, "reason": "dup"})
    assert cockpit._last_delegation["notify"]["outcome"] == "skipped"
    assert cockpit.status_summary("summary").endswith(" Telegram skipped the copy as a duplicate.")


def test_notify_off_posts_nothing_and_leaves_the_summary_unchanged(monkeypatch):
    monkeypatch.setenv("VOICE_HERMES_NOTIFY", "off")
    monkeypatch.setattr(hermes_cockpit, "_HERMES_TARGET", "telegram:test-chat")
    cockpit = _make_cockpit(monkeypatch)
    cockpit.hermes_ok = True
    calls = []
    monkeypatch.setattr(cockpit, "_tool_call", lambda n, a, **kw: calls.append(n))
    monkeypatch.setattr(cockpit, "_schedule_reset", lambda generation: None)
    cockpit._delegation = _active_delegation(active=True, status="running", task="t", steps=[])
    cockpit._finish_delegation("done", "the list is ready")
    time.sleep(0.05)
    assert calls == []
    assert cockpit._last_delegation["notify"] == {"outcome": "off"}
    assert cockpit.status_summary("summary") == "Scout finished: the list is ready"
    assert cockpit.status_summary("last_result") == "Scout's last result: the list is ready"


def test_notify_pending_is_spoken_while_the_post_is_in_flight(monkeypatch):
    monkeypatch.delenv("VOICE_HERMES_NOTIFY", raising=False)
    monkeypatch.setattr(hermes_cockpit, "_HERMES_TARGET", "telegram:test-chat")
    cockpit = _make_cockpit(monkeypatch)
    cockpit.hermes_ok = True
    release = threading.Event()
    monkeypatch.setattr(cockpit, "_tool_call", lambda n, a, **kw: (release.wait(3), {"success": True, "message_id": "1"})[1])
    monkeypatch.setattr(cockpit, "_schedule_reset", lambda generation: None)
    cockpit._delegation = _active_delegation(active=True, status="running", task="t", steps=[])
    cockpit._finish_delegation("done", "r")
    assert cockpit.status_summary("summary").endswith(" The Telegram copy is still being sent.")
    release.set()
    _wait_settled(cockpit)
    assert cockpit.status_summary("summary").endswith(" Telegram accepted the copy.")


def test_notify_thread_that_cannot_start_records_not_sent(monkeypatch):
    monkeypatch.delenv("VOICE_HERMES_NOTIFY", raising=False)
    monkeypatch.setattr(hermes_cockpit, "_HERMES_TARGET", "telegram:test-chat")
    cockpit = _make_cockpit(monkeypatch)
    monkeypatch.setattr(cockpit, "_schedule_reset", lambda generation: None)
    real_start = threading.Thread.start

    def start(self):
        if self.name == "hermes-cockpit-notify":
            raise RuntimeError("can't start new thread")
        return real_start(self)

    monkeypatch.setattr(threading.Thread, "start", start)
    cockpit._delegation = _active_delegation(active=True, status="running")
    cockpit._finish_delegation("done", "r")
    assert cockpit._last_delegation["notify"] == {
        "outcome": "rejected",
        "message_id": None,
        "error": "notify thread did not start",
    }


def test_repeated_finish_posts_once_and_keeps_the_record(monkeypatch):
    cockpit, calls = _notify_cockpit(monkeypatch, {"success": True, "message_id": "42"})
    record = cockpit._last_delegation
    cockpit._finish_delegation("error", "second try")
    time.sleep(0.05)
    assert len(calls) == 1
    assert cockpit._last_delegation is record
    assert record["status"] == "done" and record["result"] == "the list is ready"
    assert cockpit._delegation["status"] == "done"


def test_run_delegation_with_failing_reset_posts_exactly_once(monkeypatch):
    monkeypatch.delenv("VOICE_HERMES_NOTIFY", raising=False)
    monkeypatch.setattr(hermes_cockpit, "_HERMES_TARGET", "telegram:test-chat")
    cockpit = _make_cockpit(monkeypatch)
    calls = []
    monkeypatch.setattr(cockpit, "_tool_call", lambda n, a, **kw: (calls.append(a["message"]), {"success": True, "message_id": "9"})[1])
    monkeypatch.setattr(hermes_cockpit, "_resolve_shim_token", lambda: "t")
    monkeypatch.setattr(hermes_cockpit.httpx, "Client", _ok_shim("all done"))

    def boom(generation):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(cockpit, "_schedule_reset", boom)
    cockpit._delegation = _active_delegation(active=True, status="running", task="do it", steps=[])
    cockpit._run_delegation("do it")
    _wait_settled(cockpit)
    time.sleep(0.1)
    assert len(calls) == 1
    assert calls[0].startswith("Scout finished your voice request")
    assert cockpit._last_delegation["status"] == "done"


def _ok_shim(text):
    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": text}}]}

    class _Client:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, *a, **kw):
            return _Resp()

    return _Client


def test_summary_after_the_card_reset_still_has_result_and_notify_clause(monkeypatch):
    cockpit, _ = _notify_cockpit(monkeypatch, {"success": True, "message_id": "42"})
    cockpit._maybe_reset(1)
    assert cockpit._delegation["status"] == "idle"
    summary = cockpit.status_summary("summary")
    assert "the list is ready" in summary
    assert summary.endswith(" Telegram accepted the copy.")


def test_stale_post_never_overwrites_a_newer_record(monkeypatch):
    monkeypatch.delenv("VOICE_HERMES_NOTIFY", raising=False)
    monkeypatch.setattr(hermes_cockpit, "_HERMES_TARGET", "telegram:test-chat")
    cockpit = _make_cockpit(monkeypatch)
    monkeypatch.setattr(cockpit, "_schedule_reset", lambda generation: None)
    release_a = threading.Event()

    def fake(name, args, **kw):
        if "task A" in args["message"]:
            release_a.wait(3)
            return {"error": "late rejection of A"}
        return {"success": True, "message_id": "B"}

    monkeypatch.setattr(cockpit, "_tool_call", fake)
    cockpit._delegation = _active_delegation(active=True, status="running", task="task A", steps=[])
    cockpit._finish_delegation("done", "ra")
    record_a = cockpit._last_delegation
    cockpit._delegation = _active_delegation(active=True, status="running", task="task B", steps=[])
    cockpit._finish_delegation("done", "rb")
    record_b = cockpit._last_delegation
    _wait_settled(cockpit)
    assert record_b["notify"]["outcome"] == "accepted"
    release_a.set()
    deadline = time.time() + 3
    while time.time() < deadline and any(t.name == "hermes-cockpit-notify" and t.is_alive() for t in threading.enumerate()):
        time.sleep(0.01)
    assert record_b["notify"] == {"outcome": "accepted", "message_id": "B", "error": None}
    assert cockpit._last_delegation is record_b
    assert record_a["notify"]["outcome"] == "pending"  # A was superseded; its late result is dropped


def test_send_message_rejected_and_unconfirmed(monkeypatch):
    monkeypatch.setattr(hermes_cockpit, "_HERMES_TARGET", "telegram:test-chat")
    cockpit = _make_cockpit(monkeypatch)
    monkeypatch.setattr(cockpit, "_tool_call", lambda n, a, **kw: {"error": "Send failed: x"})
    assert cockpit.send_message("hi") == "Scout couldn't post that to your chat."
    monkeypatch.setattr(cockpit, "_tool_call", lambda n, a, **kw: {"ok": True})
    assert cockpit.send_message("hi") == "I couldn't confirm that reached your chat."
    monkeypatch.setattr(cockpit, "_tool_call", lambda n, a, **kw: None)
    assert cockpit.send_message("hi") == "I couldn't reach Scout to send that."
    monkeypatch.setattr(cockpit, "_tool_call", lambda n, a, **kw: {"success": True, "skipped": True})
    assert cockpit.send_message("hi").startswith("Posted to your chat with Scout.")


def test_barge_in_during_the_post_does_not_misclassify_or_leak_into_chat(monkeypatch):
    """The outcome post is background work, not a speech tool: a barge-in
    (cancel_cancellable_tools) must neither turn an accepted post into
    "unknown" nor defer its raw JSON into the brain's chat."""
    monkeypatch.delenv("VOICE_HERMES_NOTIFY", raising=False)
    monkeypatch.setattr(hermes_cockpit, "_HERMES_TARGET", "telegram:test-chat")
    chat = _FakeChat()
    cockpit = _make_cockpit(monkeypatch, runtime_config=types.SimpleNamespace(chat=chat))
    cockpit.hermes_ok = True
    entered, release = threading.Event(), threading.Event()

    def blocked_mcp(method, params):
        entered.set()
        release.wait(3)
        return {"content": [{"type": "text", "text": '{"success": true, "message_id": "77"}'}]}

    monkeypatch.setattr(cockpit, "_mcp_call", blocked_mcp)
    monkeypatch.setattr(cockpit, "_schedule_reset", lambda generation: None)
    cockpit._delegation = _active_delegation(active=True, status="running", task="t", steps=[])
    cockpit._finish_delegation("done", "r")
    assert entered.wait(2)
    cockpit.cancel_cancellable_tools()  # what every barge-in does
    release.set()
    _wait_settled(cockpit)
    assert cockpit._last_delegation["notify"] == {"outcome": "accepted", "message_id": "77", "error": None}
    assert len(chat.items) == 1  # only _remember_in_chat's item, no tool JSON
    assert "messages_send" not in chat.items[0].content[0].text


# ── device persona tier: a device's delegation lands in that device's thread ──
# (docs/plans/device-persona-tier_spec.md, maintainer notes, not in the public export)

from patches import client_hello as _ch  # noqa: E402
from patches import device_persona as _dp  # noqa: E402


class _SizedChat(_FakeChat):
    def __init__(self, size=10):
        super().__init__()
        self.size = size

    def reset(self):
        self.items = []


def _keeper_entry():
    return {"text": "You are a lighthouse keeper.", "voice": "", "verbosity": "middle", "speakers": {}}


def test_device_tier_delegation_result_goes_to_the_device_thread_not_the_shared_chat(monkeypatch):
    monkeypatch.setenv("VOICE_HERMES_ANNOUNCE", "off")
    monkeypatch.setenv("VOICE_HERMES_NOTIFY", "off")
    _dp.reset_for_tests()
    _dp.set_entry("device-aaaa", _keeper_entry())
    shared = _SizedChat()
    thread = _dp.chat_for_device("device-aaaa", shared)
    assert thread is not shared
    cockpit = _make_cockpit(monkeypatch, runtime_config=types.SimpleNamespace(chat=shared))
    monkeypatch.setattr(cockpit, "_schedule_reset", lambda generation: None)
    cockpit._delegation = _active_delegation(active=True, status="running", task="t", origin_device_id="device-aaaa")
    cockpit._finish_delegation("done", "r")
    _dp.reset_for_tests()
    assert shared.items == []
    assert len(thread.items) == 1


def test_delegation_from_a_device_without_a_tier_still_goes_to_the_shared_chat(monkeypatch):
    monkeypatch.setenv("VOICE_HERMES_ANNOUNCE", "off")
    monkeypatch.setenv("VOICE_HERMES_NOTIFY", "off")
    _dp.reset_for_tests()
    shared = _SizedChat()
    cockpit = _make_cockpit(monkeypatch, runtime_config=types.SimpleNamespace(chat=shared))
    monkeypatch.setattr(cockpit, "_schedule_reset", lambda generation: None)
    cockpit._delegation = _active_delegation(active=True, status="running", task="t", origin_device_id="device-bbbb")
    cockpit._finish_delegation("done", "r")
    assert len(shared.items) == 1


def test_deferred_tool_result_goes_to_the_current_origins_thread(monkeypatch):
    _dp.reset_for_tests()
    _ch.reset_for_tests()
    _dp.set_entry("device-aaaa", _keeper_entry())
    shared = _SizedChat()
    thread = _dp.chat_for_device("device-aaaa", shared)
    cockpit = _make_cockpit(monkeypatch, runtime_config=types.SimpleNamespace(chat=shared))
    _ch.update(1, {"type": "client_hello", "v": 1, "device_id": "device-aaaa", "name": "Desk Pal"})
    _ch.note_ptt(1, "down")
    cockpit.note_deferred_tool_result({"tool": "x", "result": "y"})
    _ch.reset_for_tests()
    _dp.reset_for_tests()
    assert shared.items == [] and len(thread.items) == 1


def test_shim_model_defaults_to_hermes_codex_and_follows_voice_hermes_shim_model(monkeypatch):
    """S36-H §3.4: the approval-capable shim id is opt-in by env; unset keeps today's model."""
    import importlib

    try:
        monkeypatch.delenv("VOICE_HERMES_SHIM_MODEL", raising=False)
        assert importlib.reload(hermes_cockpit)._SHIM_MODEL == "hermes-codex"
        monkeypatch.setenv("VOICE_HERMES_SHIM_MODEL", "hermes-codex-ask")
        assert importlib.reload(hermes_cockpit)._SHIM_MODEL == "hermes-codex-ask"
        monkeypatch.setenv("VOICE_HERMES_SHIM_MODEL", "  ")
        assert importlib.reload(hermes_cockpit)._SHIM_MODEL == "hermes-codex"
    finally:
        monkeypatch.delenv("VOICE_HERMES_SHIM_MODEL", raising=False)
        importlib.reload(hermes_cockpit)
