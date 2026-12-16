"""Reference-server approval round trips for the agent prompt snapshot."""
from __future__ import annotations

import os
os.environ["VOICE_AGENT_NAMES"] = "Scout,Hermes"


import importlib.util
import json
import sys
import threading
import time
import types
from pathlib import Path
from queue import Queue

import pytest


def _install_stubs():
    import pydantic
    for name in ("speech_to_speech", "speech_to_speech.pipeline"):
        module = sys.modules.get(name) or types.ModuleType(name)
        sys.modules[name] = module
    events = sys.modules.get("speech_to_speech.pipeline.events") or types.ModuleType("speech_to_speech.pipeline.events")
    events.PipelineEvent = pydantic.BaseModel
    sys.modules["speech_to_speech.pipeline.events"] = events
    messages = sys.modules.get("speech_to_speech.pipeline.messages") or types.ModuleType("speech_to_speech.pipeline.messages")
    messages.TTSInput = lambda **kw: types.SimpleNamespace(**kw)
    sys.modules["speech_to_speech.pipeline.messages"] = messages


_install_stubs()
from patches import hermes_cockpit  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("approval_reference_server", ROOT / "examples/agent-lane/reference_server.py")
reference_server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference_server)


@pytest.fixture
def approval_lane(monkeypatch):
    state, shim, mcp = reference_server.create_servers(
        host="127.0.0.1", shim_port=0, mcp_port=0,
        approval_during_task="Send the email?", approval_timeout_s=0.2,
    )
    threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in (shim, mcp)]
    for thread in threads:
        thread.start()
    monkeypatch.setattr(hermes_cockpit, "_SHIM_URL", f"http://127.0.0.1:{shim.server_address[1]}/v1/chat/completions")
    monkeypatch.setattr(hermes_cockpit, "_MCP_URL", f"http://127.0.0.1:{mcp.server_address[1]}/mcp")
    monkeypatch.setattr(hermes_cockpit, "_resolve_shim_token", lambda: "test-token")
    monkeypatch.setattr(hermes_cockpit.HermesCockpit, "_poll_loop", lambda self: None)
    cockpit = hermes_cockpit.HermesCockpit(text_output_queue=Queue())
    yield state, cockpit
    shim.shutdown()
    mcp.shutdown()


def test_approval_roundtrip_uses_short_id_and_snapshot(approval_lane, monkeypatch):
    state, cockpit = approval_lane
    frames = []
    cockpit.text_output_queue = type("Q", (), {"put": lambda _self, frame: frames.append(frame)})()
    cockpit.delegate("Send the email")

    deadline = time.monotonic() + 2
    while not state.approvals and time.monotonic() < deadline:
        time.sleep(0.01)
    assert state.approvals
    cockpit._poll_once()
    frame = next(item for item in frames if isinstance(item, dict) and item.get("type") == "agent_prompts")
    prompt = frame["items"][0]
    assert len(prompt["id"]) == 12 and prompt["summary"] == "Send the email?"

    assert cockpit.respond(prompt["id"], approve=True)[0]
    cockpit._poll_once()
    empty = [item for item in frames if isinstance(item, dict) and item.get("type") == "agent_prompts"][-1]
    assert empty["items"] == []
    assert state.responded[-1]["decision"] == "allow-once"
    deadline = time.monotonic() + 2
    while cockpit._delegation.get("active") and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "approved" in cockpit._last_delegation["result"]


def test_expired_approval_does_not_call_respond(approval_lane):
    state, cockpit = approval_lane
    cockpit.delegate("Send the email")
    deadline = time.monotonic() + 2
    while cockpit._delegation.get("active") and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "expired" in cockpit._last_delegation["result"]
    assert state.responded == []


def test_prompt_ids_refill_as_earlier_approvals_clear_and_frame_stays_bounded(approval_lane, caplog):
    _state, cockpit = approval_lane
    cockpit._permissions = [
        {"id": f"permission-{i}", "summary": "x" * 900, "created_at": i}
        for i in range(6)
    ]
    frame = cockpit.agent_prompts_frame()
    assert len(frame["items"]) == 4
    assert len(json.dumps(frame, ensure_ascii=False).encode()) <= 1024
    assert all(item["summary"] for item in frame["items"])
    first_id = frame["items"][0]["id"]
    cockpit._tool_call = lambda *_args, **_kwargs: {"result": "ok"}
    assert cockpit.respond(first_id, approve=True)[0]
    next_frame = cockpit.agent_prompts_frame()
    assert len(next_frame["items"]) == 4
    assert {item["id"] for item in next_frame["items"]} - {item["id"] for item in frame["items"]}
    assert "snapshot exceeded" not in caplog.text
    assert cockpit.respond("permission-5", approve=True) == (False, "unknown permission id")
