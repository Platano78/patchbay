"""Fallback brain + spoken failure notice in chat_completions_language_model.py.

These run the REAL upstream ``BaseOpenAICompatibleHandler`` through its real
``process()`` path with a fake OpenAI client, so they need the framework's venv
(skipped where ``speech_to_speech`` is not installed). Each scenario runs in a
fresh interpreter because other test files stub ``speech_to_speech`` into
``sys.modules`` for the whole pytest process.

Run from repo root (framework venv): python -m pytest patches/test_brain_fallback.py -v
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
NOTICE = "My main brain isn't answering, so this is the backup."
FAILURE = "My brain isn't answering right now. Try again in a few minutes."


def _drive(spec: dict) -> dict:
    """Runs inside the subprocess. spec: active (list of behaviours, one per
    request), fallback (list | None = no fallback configured), turns."""
    import logging
    from queue import Queue
    from threading import Event
    from types import SimpleNamespace

    import httpx
    import openai
    from openai.types.chat import ChatCompletionChunk
    from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta

    from speech_to_speech.api.openai_realtime.runtime_config import RuntimeConfig
    from speech_to_speech.LLM.chat import make_user_message
    from speech_to_speech.pipeline.messages import GenerateResponseRequest
    from patches import chat_completions_language_model as ccm

    ccm.ChatCompletionsApiModelHandler.warmup = lambda self: None
    req = httpx.Request("POST", "http://brain.invalid/v1/chat/completions")

    def chunk(text):
        return ChatCompletionChunk(
            id="c",
            created=0,
            model="m",
            object="chat.completion.chunk",
            choices=[Choice(index=0, delta=ChoiceDelta(content=text))],
        )

    def status_error(cls, code):
        return cls("boom", response=httpx.Response(code, request=req), body=None)

    def read_timeout():
        err = openai.APITimeoutError(request=req)
        err.__cause__ = httpx.ReadTimeout("slow", request=req)
        return err

    def midstream():
        yield chunk("Partial words")
        raise openai.APIConnectionError(request=req)

    def behave(b):
        if b == "conn":
            raise openai.APIConnectionError(request=req)
        if b == "503":
            raise status_error(openai.InternalServerError, 503)
        if b == "400":
            raise status_error(openai.BadRequestError, 400)
        if b == "readtimeout":
            raise read_timeout()
        if b == "midstream":
            return midstream()
        return iter([chunk(b)])

    class Fake:
        def __init__(self, behaviours):
            self.behaviours = list(behaviours)
            self.calls = 0
            self.models = []
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kw):
            self.models.append(kw.get("model"))
            b = self.behaviours[min(self.calls, len(self.behaviours) - 1)]
            self.calls += 1
            return behave(b)

    active = Fake(spec["active"])
    fb = Fake(spec["fallback"]) if spec.get("fallback") is not None else None

    records = []

    class Cap(logging.Handler):
        def emit(self, record):
            if record.levelno >= logging.WARNING:
                records.append(record.getMessage())

    logging.getLogger().addHandler(Cap())

    handler = ccm.ChatCompletionsApiModelHandler(
        Event(),
        Queue(),
        Queue(),
        setup_kwargs=dict(model_name="main-model", base_url="http://brain.invalid/v1", api_key="k"),
    )
    handler.client = active
    provider_calls = []
    if fb is not None:

        def provider():
            provider_calls.append(1)
            return dict(
                client=fb, model_name="fb-model", extra_body=None, label="the backup", name="backup", active="main"
            )

        handler.fallback_provider = provider

    rc = RuntimeConfig()
    rc.session.instructions = "Be brief."
    turns = []
    for i in range(spec.get("turns", 1)):
        rc.chat.add_item(make_user_message(f"hello {i}"))
        out = list(
            handler.process(
                GenerateResponseRequest(runtime_config=rc, language_code="en", turn_id=f"t{i}", turn_revision=0)
            )
        )
        texts = [o.text for o in out if getattr(o, "text", None)]
        errors = [o.error for o in out if getattr(o, "error", None)]
        turns.append({"texts": texts, "errors": errors})
    return {
        "turns": turns,
        "active_calls": active.calls,
        "fb_calls": fb.calls if fb else 0,
        "fb_models": fb.models if fb else [],
        "provider_calls": len(provider_calls),
        "history": json.dumps(rc.chat.to_transformers_chat()),
        "warnings": records,
    }


def _run(spec: dict) -> dict:
    code = (
        "import json,sys; sys.path.insert(0, %r); from patches.test_brain_fallback import _drive; "
        "print('RESULT' + json.dumps(_drive(json.loads(sys.argv[1]))))" % str(ROOT)
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, json.dumps(spec)], capture_output=True, text=True, timeout=120, cwd=str(ROOT)
    )
    if "ModuleNotFoundError: No module named 'speech_to_speech" in proc.stderr:
        pytest.skip("framework venv (speech_to_speech) not importable here")
    assert proc.returncode == 0, proc.stderr[-3000:]
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT")][-1]
    return json.loads(line[len("RESULT") :])


def test_connection_refused_falls_back_and_says_so_first():
    r = _run({"active": ["conn"], "fallback": ["Backup answer."]})
    assert r["turns"][0]["texts"] == [NOTICE, "Backup answer."]
    assert r["turns"][0]["errors"] == []
    assert (r["active_calls"], r["fb_calls"]) == (1, 1)
    assert r["fb_models"] == ["fb-model"]
    assert any("main" in w and "backup" in w and "fallback" in w.lower() for w in r["warnings"])


def test_503_loading_model_falls_back():
    r = _run({"active": ["503"], "fallback": ["Backup answer."]})
    assert r["turns"][0]["texts"] == [NOTICE, "Backup answer."]
    assert r["fb_calls"] == 1
    assert any("503" in w for w in r["warnings"])


def test_400_does_not_fall_back_and_failure_is_spoken():
    r = _run({"active": ["400"], "fallback": ["Backup answer."]})
    assert r["fb_calls"] == 0 and r["provider_calls"] == 0
    assert r["turns"][0]["texts"] == [FAILURE]


def test_read_timeout_does_not_fall_back():
    r = _run({"active": ["readtimeout"], "fallback": ["Backup answer."]})
    assert r["fb_calls"] == 0
    assert r["turns"][0]["texts"] == [FAILURE]


def test_failure_after_output_started_does_not_fall_back():
    r = _run({"active": ["midstream"], "fallback": ["Backup answer."]})
    assert r["fb_calls"] == 0
    assert FAILURE in r["turns"][0]["texts"]


def test_no_fallback_configured_speaks_the_failure_not_silence():
    r = _run({"active": ["conn"], "fallback": None})
    assert r["turns"][0]["texts"] == [FAILURE]
    assert r["turns"][0]["errors"], "the response still ends with its error"


def test_fallback_also_failing_speaks_the_failure_and_warns():
    r = _run({"active": ["conn"], "fallback": ["503"]})
    assert (r["active_calls"], r["fb_calls"]) == (1, 1)
    assert r["turns"][0]["texts"] == [FAILURE]
    assert any("no brain answered" in w for w in r["warnings"])


def test_next_request_tries_the_active_brain_first_again():
    r = _run({"active": ["conn", "Main is back."], "fallback": ["Backup answer."], "turns": 2})
    assert r["turns"][0]["texts"] == [NOTICE, "Backup answer."]
    assert r["turns"][1]["texts"] == ["Main is back."]
    assert (r["active_calls"], r["fb_calls"]) == (2, 1)


def test_notice_and_failure_never_enter_chat_history():
    r = _run({"active": ["conn", "503"], "fallback": ["Backup answer.", "503"], "turns": 2})
    assert "Backup answer." in r["history"]
    assert "isn't answering" not in r["history"]
