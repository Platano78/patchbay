"""Unit tests for lm_output_processor.py's per-turn tool-call cap and
filler cadence (runaway tool-chain guard).

Run from repo root: python3 -m pytest patches/test_lm_output_processor.py -v

The real ``speech_to_speech`` package is not installed in this repo, so the
symbols lm_output_processor.py imports from it are stubbed into
``sys.modules`` before the import below -- same hermetic pattern as
``test_brain_control.py``/``test_parrot_lane.py``. ``openai`` IS a real,
installed dependency, so ``RealtimeConversationItemFunctionCallOutput`` is
imported for real rather than stubbed -- tests assert against its actual
``.output`` attribute.
"""

from __future__ import annotations

import itertools
import sys
import types
from queue import Queue
from typing import Generic, TypeVar

_id_counter = itertools.count(1)

# ── Stub the speech_to_speech surface lm_output_processor.py imports ───

_I = TypeVar("_I")
_O = TypeVar("_O")


class _StubBaseHandler(Generic[_I, _O]):
    """Minimal stand-in mirroring BaseHandler's constructor contract:
    ``setup(*setup_args, **setup_kwargs)`` is called from __init__, same as
    the real class."""

    def __init__(self, stop_event=None, queue_in=None, queue_out=None, setup_args=(), setup_kwargs=None):
        self.stop_event = stop_event
        self.queue_in = queue_in
        self.queue_out = queue_out
        self.setup(*(setup_args or ()), **(setup_kwargs or {}))

    def setup(self, *args, **kwargs):
        pass


class _Msg:
    def __init__(self, **kw):
        self.__dict__.update(kw)


# process() does isinstance() checks to dispatch between TokenUsage,
# EndOfResponse, and LLMResponseChunk -- these must be genuinely distinct
# classes, not all aliased to the same _Msg, or the first isinstance check
# swallows every message type.
class _TokenUsage(_Msg):
    pass


class _EndOfResponse(_Msg):
    pass


class _LLMResponseChunk(_Msg):
    pass


class _GenerateResponseRequest(_Msg):
    pass


class _TTSInput(_Msg):
    pass


class _TurnStatsRecorder:
    """No-op stand-in for the module-level turn_stats singleton -- these
    tests only need the calls not to raise."""

    def on_llm_chunk(self, speech_stopped_at_s):
        pass

    def on_tts_input(self):
        pass

    def note_followup_pending(self):
        pass

    def end_of_response(self):
        pass

    def set_route(self, route):
        pass


def _install_stubs():
    def mod(name, **attrs):
        # Merge onto an existing sys.modules entry rather than replacing it:
        # multiple test files stub the same speech_to_speech.* submodules,
        # and pytest imports every test module before any test function
        # runs -- a later file's stub would otherwise silently erase
        # attributes an earlier file's LAZY (call-time) import still needs.
        m = sys.modules.get(name)
        if m is None:
            m = types.ModuleType(name)
            sys.modules[name] = m
        for k, v in attrs.items():
            setattr(m, k, v)
        return m

    pkg = mod("speech_to_speech")
    vt = mod("speech_to_speech.voice_tools", execute=lambda name, kwargs: "", VISUAL_TOOLS=frozenset({"show_face"}))
    pkg.voice_tools = vt
    mod("speech_to_speech.baseHandler", BaseHandler=_StubBaseHandler)
    mod("speech_to_speech.pipeline")
    mod(
        "speech_to_speech.pipeline.events",
        AssistantTextEvent=_Msg,
        ResponseFailedEvent=_Msg,
        TokenUsageEvent=_Msg,
    )
    mod("speech_to_speech.pipeline.cancel_scope", CancelScope=type("_CancelScope", (), {}))
    mod("speech_to_speech.pipeline.handler_types", LLMOut=object, TTSIn=object)
    mod(
        "speech_to_speech.pipeline.messages",
        EndOfResponse=_EndOfResponse,
        GenerateResponseRequest=_GenerateResponseRequest,
        LLMResponseChunk=_LLMResponseChunk,
        TokenUsage=_TokenUsage,
        TTSInput=_TTSInput,
    )
    mod("speech_to_speech.pipeline.queue_types", TextEventItem=object, TextPromptItem=object)
    mod("speech_to_speech.pipeline.speculative_turns", SpeculativeTurnTracker=object)
    mod("speech_to_speech.turn_stats", turn_stats=_TurnStatsRecorder())
    # Stand-in for LLM/chat.py's make_user_message (the real framework is not installed here).
    mod("speech_to_speech.LLM")
    mod("speech_to_speech.LLM.chat", make_user_message=lambda text: _Msg(role="user", content=[_Msg(text=text)]))
    mod("speech_to_speech.utils")
    # _generate_id must hand back a DISTINCT id per call: the id is an
    # identity key during chat compaction, so a stub that returns a constant
    # would let an id-collision bug through. test_stream_watchdog.py stubs
    # this same attribute with a constant-per-prefix lambda -- passing our
    # own here unconditionally overwrites it whichever file is imported
    # first, and lm_output_processor binds it by value at import (below),
    # so a later re-stub by that file cannot reach us.
    mod(
        "speech_to_speech.utils.utils",
        response_wants_audio=lambda response: True,
        _generate_id=lambda prefix: f"{prefix}_{next(_id_counter)}",
    )
    # Aliased to the REAL module (not stubbed), same pattern as
    # test_stream_watchdog.py's phone_context/think_filter aliasing:
    # voice_affect.py is dependency-free, so exercising the real
    # extraction/env-gate logic costs nothing and the tests below need it.
    from patches import voice_affect as real_voice_affect
    from patches import promise_guard as real_promise_guard

    sys.modules["speech_to_speech.voice_affect"] = real_voice_affect
    sys.modules["speech_to_speech.promise_guard"] = real_promise_guard


_install_stubs()

from patches import lm_output_processor  # noqa: E402

# ── fakes ────────────────────────────────────────────────────────────────


class _FakeToolCall:
    def __init__(self, name, call_id, arguments="{}"):
        self.name = name
        self.call_id = call_id
        self.arguments = arguments


class _FakeChat:
    """Stands in for LLM/chat.py's Chat.

    ``buffer`` mirrors the real ``_append_tool_output_locked``, which does a
    bare ``self.buffer.append(output_item)`` -- notably WITHOUT routing through
    ``add_item()``, so nothing upstream backfills a missing ``id``. That
    asymmetry is what ``test_buffer_items_all_satisfy_compaction_invariant``
    pins down: whatever we construct is exactly what the compactor later sees.
    """

    def __init__(self):
        self.tool_outputs: list[tuple[str, object]] = []
        self.buffer: list[object] = []

    def add_item(self, item):
        self.buffer.append(item)

    def copy(self):
        clone = _FakeChat()
        clone.buffer = list(self.buffer)
        return clone

    def to_transformers_chat(self):
        return [
            {
                "role": item.role,
                "content": [
                    {"type": getattr(part, "type", "input_text"), "text": getattr(part, "text", "")}
                    for part in getattr(item, "content", [])
                ],
            }
            for item in self.buffer
        ]

    def append_tool_output(self, call_id, output_obj):
        self.tool_outputs.append((call_id, output_obj))
        self.buffer.append(output_obj)


class _FakeRuntimeConfig:
    def __init__(self):
        self.chat = _FakeChat()


def _make_processor(**setup_kwargs) -> lm_output_processor.LMOutputProcessor:
    return lm_output_processor.LMOutputProcessor(
        None,
        queue_in=Queue(),
        queue_out=Queue(),
        setup_kwargs=setup_kwargs,
    )


def _chunk(*, tools, runtime_config, turn_id="turn-1", turn_revision=0, text=""):
    return lm_output_processor.LLMResponseChunk(
        text=text,
        tools=tools,
        runtime_config=runtime_config,
        turn_id=turn_id,
        turn_revision=turn_revision,
        cancel_generation=False,
        language_code=None,
        response=None,
        speech_stopped_at_s=None,
    )


def _run_round(proc, rc, n, *, num_calls=1, turn_id="turn-1"):
    tool_calls = [_FakeToolCall("weather", f"call_r{n}_{i}") for i in range(num_calls)]
    chunk = _chunk(tools=tool_calls, runtime_config=rc, turn_id=turn_id)
    list(proc.process(chunk))
    return tool_calls


# ── VOICE_TOOL_CALL_CAP env parsing (pure) ─────────────────────────────


def test_parse_tool_call_cap_default_when_unset(monkeypatch):
    monkeypatch.delenv("VOICE_TOOL_CALL_CAP", raising=False)
    assert lm_output_processor._parse_tool_call_cap() == 8


def test_parse_tool_call_cap_blank_is_default(monkeypatch):
    monkeypatch.setenv("VOICE_TOOL_CALL_CAP", "   ")
    assert lm_output_processor._parse_tool_call_cap() == 8


def test_parse_tool_call_cap_zero_disables(monkeypatch):
    monkeypatch.setenv("VOICE_TOOL_CALL_CAP", "0")
    assert lm_output_processor._parse_tool_call_cap() is None


def test_parse_tool_call_cap_off_disables_case_insensitive(monkeypatch):
    monkeypatch.setenv("VOICE_TOOL_CALL_CAP", "Off")
    assert lm_output_processor._parse_tool_call_cap() is None


def test_parse_tool_call_cap_malformed_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("VOICE_TOOL_CALL_CAP", "banana")
    assert lm_output_processor._parse_tool_call_cap() == 8


def test_parse_tool_call_cap_negative_disables(monkeypatch):
    monkeypatch.setenv("VOICE_TOOL_CALL_CAP", "-1")
    assert lm_output_processor._parse_tool_call_cap() is None


def test_parse_tool_call_cap_custom_value(monkeypatch):
    monkeypatch.setenv("VOICE_TOOL_CALL_CAP", "3")
    assert lm_output_processor._parse_tool_call_cap() == 3


# ── VOICE_TOOL_FILLER_EVERY env parsing (pure) ─────────────────────────


def test_parse_filler_every_default_when_unset(monkeypatch):
    monkeypatch.delenv("VOICE_TOOL_FILLER_EVERY", raising=False)
    assert lm_output_processor._parse_tool_filler_every() == 3


def test_parse_filler_every_malformed_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("VOICE_TOOL_FILLER_EVERY", "nope")
    assert lm_output_processor._parse_tool_filler_every() == 3


def test_parse_filler_every_one_is_every_round(monkeypatch):
    monkeypatch.setenv("VOICE_TOOL_FILLER_EVERY", "1")
    assert lm_output_processor._parse_tool_filler_every() == 1


def test_parse_filler_every_less_than_one_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("VOICE_TOOL_FILLER_EVERY", "0")
    assert lm_output_processor._parse_tool_filler_every() == 3


# ── _next_tool_round: per-turn counter + reset on turn_id change ───────


def test_next_tool_round_increments_within_a_turn():
    proc = _make_processor()
    assert proc._next_tool_round("turn-a") == 1
    assert proc._next_tool_round("turn-a") == 2
    assert proc._next_tool_round("turn-a") == 3


def test_next_tool_round_resets_on_turn_id_change():
    proc = _make_processor()
    proc._next_tool_round("turn-a")
    proc._next_tool_round("turn-a")
    assert proc._next_tool_round("turn-b") == 1


def test_next_tool_round_none_turn_id_shares_one_key():
    proc = _make_processor()
    assert proc._next_tool_round(None) == 1
    assert proc._next_tool_round(None) == 2
    assert proc._next_tool_round("turn-a") == 1  # switching away from None resets
    assert proc._next_tool_round(None) == 1  # switching back to None resets again


# ── cap boundary behaviour, executed through process() end-to-end ──────


def test_cap_boundary_full_sequence(monkeypatch):
    calls = []

    def fake_execute(name, kwargs):
        calls.append((name, kwargs))
        return "ok"

    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", fake_execute)
    tpq = Queue()
    proc = _make_processor(text_prompt_queue=tpq)
    rc = _FakeRuntimeConfig()

    # rounds 1..8 (== default cap) execute normally
    for n in range(1, 9):
        _run_round(proc, rc, n)
    assert len(calls) == 8
    assert tpq.qsize() == 8
    assert all(output_obj.output == "ok" for _, output_obj in rc.chat.tool_outputs)

    # round 9 (cap+1): refused -- every call_id gets the synthetic output,
    # execute is NOT called, follow-up is still pushed
    tool_calls_9 = _run_round(proc, rc, 9, num_calls=2)
    assert len(calls) == 8  # unchanged
    assert tpq.qsize() == 9
    synth_9 = dict(rc.chat.tool_outputs[-2:])
    for tc in tool_calls_9:
        assert synth_9[tc.call_id].output == lm_output_processor._SYNTHETIC_CAP_OUTPUT

    # round 10 (cap+2): still refused, follow-up still pushed
    _run_round(proc, rc, 10)
    assert len(calls) == 8
    assert tpq.qsize() == 10
    assert rc.chat.tool_outputs[-1][1].output == lm_output_processor._SYNTHETIC_CAP_OUTPUT

    # round 11 (cap+3): refused, output still recorded for every call_id,
    # but the follow-up is NOT pushed -- the chain ends here
    tool_calls_11 = _run_round(proc, rc, 11, num_calls=3)
    assert len(calls) == 8
    assert tpq.qsize() == 10  # unchanged from round 10
    synth_11 = dict(rc.chat.tool_outputs[-3:])
    for tc in tool_calls_11:
        assert synth_11[tc.call_id].output == lm_output_processor._SYNTHETIC_CAP_OUTPUT


def test_cap_boundary_custom_cap_value(monkeypatch):
    # Same shape as the default-cap test but with a small custom cap, to
    # make sure the cap isn't hardcoded to 8 anywhere.
    monkeypatch.setenv("VOICE_TOOL_CALL_CAP", "2")
    calls = []
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: calls.append(1) or "ok")
    tpq = Queue()
    proc = _make_processor(text_prompt_queue=tpq)
    rc = _FakeRuntimeConfig()

    _run_round(proc, rc, 1)
    _run_round(proc, rc, 2)
    assert len(calls) == 2
    assert tpq.qsize() == 2

    # round 3 (cap+1): refused, follow-up still pushed
    _run_round(proc, rc, 3)
    assert len(calls) == 2
    assert tpq.qsize() == 3
    assert rc.chat.tool_outputs[-1][1].output == lm_output_processor._SYNTHETIC_CAP_OUTPUT

    # round 4 (cap+2): refused, follow-up still pushed
    _run_round(proc, rc, 4)
    assert tpq.qsize() == 4

    # round 5 (cap+3): refused, follow-up NOT pushed -- chain ends
    _run_round(proc, rc, 5)
    assert len(calls) == 2
    assert tpq.qsize() == 4
    assert rc.chat.tool_outputs[-1][1].output == lm_output_processor._SYNTHETIC_CAP_OUTPUT


# ── cap disable ("0" / "off") ────────────────────────────────────────────


def test_cap_disabled_via_zero_never_refuses(monkeypatch):
    monkeypatch.setenv("VOICE_TOOL_CALL_CAP", "0")
    calls = []
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: calls.append(1) or "ok")
    tpq = Queue()
    proc = _make_processor(text_prompt_queue=tpq)
    rc = _FakeRuntimeConfig()

    for n in range(1, 21):  # well past the default cap of 8
        _run_round(proc, rc, n)

    assert len(calls) == 20
    assert tpq.qsize() == 20
    assert all(output_obj.output == "ok" for _, output_obj in rc.chat.tool_outputs)


def test_cap_disabled_via_off_never_refuses(monkeypatch):
    monkeypatch.setenv("VOICE_TOOL_CALL_CAP", "off")
    calls = []
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: calls.append(1) or "ok")
    tpq = Queue()
    proc = _make_processor(text_prompt_queue=tpq)
    rc = _FakeRuntimeConfig()

    for n in range(1, 21):
        _run_round(proc, rc, n)

    assert len(calls) == 20
    assert all(output_obj.output == "ok" for _, output_obj in rc.chat.tool_outputs)


# ── counter reset via process(), not just the raw helper ───────────────


def test_process_resets_round_counter_when_turn_id_changes(monkeypatch):
    # A custom cap of 1 makes it easy to see the reset: round 1 of a NEW
    # turn must still be treated as round 1 (within cap), not round 2 of
    # the previous turn's counter (which would be refused).
    monkeypatch.setenv("VOICE_TOOL_CALL_CAP", "1")
    calls = []
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: calls.append(1) or "ok")
    proc = _make_processor()
    rc_a = _FakeRuntimeConfig()
    rc_b = _FakeRuntimeConfig()

    _run_round(proc, rc_a, 1, turn_id="turn-a")
    assert len(calls) == 1
    assert rc_a.chat.tool_outputs[-1][1].output == "ok"

    # New turn: round 1 again, still within cap=1, must execute (not refuse).
    _run_round(proc, rc_b, 1, turn_id="turn-b")
    assert len(calls) == 2
    assert rc_b.chat.tool_outputs[-1][1].output == "ok"


# ── filler cadence ───────────────────────────────────────────────────────


def test_filler_cadence_default_every_third_round(monkeypatch):
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    picks = []
    monkeypatch.setattr(lm_output_processor, "_pick_filler", lambda: picks.append(1) or "filler text")
    proc = _make_processor()
    rc = _FakeRuntimeConfig()

    for n in range(1, 8):
        _run_round(proc, rc, n)

    assert len(picks) == 3  # rounds 1, 4, 7


def test_filler_cadence_every_round_when_set_to_one(monkeypatch):
    monkeypatch.setenv("VOICE_TOOL_FILLER_EVERY", "1")
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    picks = []
    monkeypatch.setattr(lm_output_processor, "_pick_filler", lambda: picks.append(1) or "filler text")
    proc = _make_processor()
    rc = _FakeRuntimeConfig()

    for n in range(1, 8):
        _run_round(proc, rc, n)

    assert len(picks) == 7  # every round


def test_filler_cadence_malformed_env_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("VOICE_TOOL_FILLER_EVERY", "not-a-number")
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    picks = []
    monkeypatch.setattr(lm_output_processor, "_pick_filler", lambda: picks.append(1) or "filler text")
    proc = _make_processor()
    rc = _FakeRuntimeConfig()

    for n in range(1, 8):
        _run_round(proc, rc, n)

    assert len(picks) == 3  # falls back to default cadence of 3


def test_filler_cadence_applies_even_when_rounds_are_refused(monkeypatch):
    # Cadence gating uses the same round counter as the cap, so a refused
    # round (past the cap) still participates in the cadence count.
    monkeypatch.setenv("VOICE_TOOL_CALL_CAP", "2")
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    picks = []
    monkeypatch.setattr(lm_output_processor, "_pick_filler", lambda: picks.append(1) or "filler text")
    proc = _make_processor(text_prompt_queue=Queue())
    rc = _FakeRuntimeConfig()

    for n in range(1, 5):  # rounds 1,2 execute; 3,4 refused (cap+1, cap+2)
        _run_round(proc, rc, n)

    assert len(picks) == 2  # rounds 1 and 4 (default cadence of 3)


# ── no filler when the model already spoke this tool round ───────────────
#
# The base class flushes pre-tool text as its own chunks BEFORE the
# tool-carrying chunk (whose text is empty), so "already spoke" has to span
# chunks; a tool chunk carrying its own text is handled too.


def _filler_picks(monkeypatch, every="1"):
    monkeypatch.setenv("VOICE_TOOL_FILLER_EVERY", every)
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    picks = []
    monkeypatch.setattr(lm_output_processor, "_pick_filler", lambda: picks.append(1) or "filler text")
    return picks


def _tool_chunk(rc, n, turn_id="turn-1", text=""):
    return _chunk(tools=[_FakeToolCall("weather", f"call_{turn_id}_{n}")], runtime_config=rc, turn_id=turn_id, text=text)


def _say_chunk(rc, text, turn_id="turn-1"):
    return _chunk(tools=[], runtime_config=rc, turn_id=turn_id, text=text)


def test_no_filler_when_text_arrives_in_the_same_chunk_as_the_tools(monkeypatch):
    picks = _filler_picks(monkeypatch)
    proc = _make_processor()
    rc = _FakeRuntimeConfig()

    outputs = list(proc.process(_tool_chunk(rc, 1, text="Let me check.")))

    assert picks == []
    assert [o.text for o in outputs] == ["Let me check."]


def test_no_filler_when_text_arrived_in_an_earlier_chunk_of_the_round(monkeypatch):
    picks = _filler_picks(monkeypatch)
    proc = _make_processor()
    rc = _FakeRuntimeConfig()

    spoken = list(proc.process(_say_chunk(rc, "Let me check.")))
    outputs = list(proc.process(_tool_chunk(rc, 1)))

    assert [o.text for o in spoken] == ["Let me check."]
    assert picks == []
    assert outputs == []


def test_filler_still_plays_when_the_model_said_nothing(monkeypatch):
    picks = _filler_picks(monkeypatch)
    proc = _make_processor()
    rc = _FakeRuntimeConfig()

    outputs = list(proc.process(_tool_chunk(rc, 1)))

    assert picks == [1]
    assert [o.text for o in outputs] == ["filler text"]


def test_whitespace_only_text_does_not_count_as_spoken(monkeypatch):
    picks = _filler_picks(monkeypatch)
    proc = _make_processor()
    rc = _FakeRuntimeConfig()

    list(proc.process(_say_chunk(rc, "   ")))
    list(proc.process(_tool_chunk(rc, 1)))

    assert picks == [1]


def test_whitespace_only_text_on_the_tool_chunk_does_not_suppress_the_filler(monkeypatch):
    picks = _filler_picks(monkeypatch)
    proc = _make_processor()
    rc = _FakeRuntimeConfig()

    list(proc.process(_tool_chunk(rc, 1, text="   ")))

    assert picks == [1]


def test_text_from_a_previous_round_does_not_suppress_the_next_rounds_filler(monkeypatch):
    picks = _filler_picks(monkeypatch)
    proc = _make_processor()
    rc = _FakeRuntimeConfig()

    list(proc.process(_say_chunk(rc, "Let me check.")))
    list(proc.process(_tool_chunk(rc, 1)))  # round 1: model spoke -> no filler
    assert picks == []
    list(proc.process(_tool_chunk(rc, 2)))  # round 2: silent -> filler

    assert picks == [1]


def test_a_new_turn_does_not_inherit_the_previous_turns_speech(monkeypatch):
    picks = _filler_picks(monkeypatch)
    proc = _make_processor()
    rc = _FakeRuntimeConfig()

    list(proc.process(_say_chunk(rc, "Sure thing.", turn_id="turn-a")))
    list(proc.process(_tool_chunk(rc, 1, turn_id="turn-b")))

    assert picks == [1]


def test_suppressed_round_still_counts_toward_filler_cadence(monkeypatch):
    # Cadence 3: rounds 1, 4 are filler rounds. Round 1 is suppressed because
    # the model spoke; round 4 (silent) must still play one.
    picks = _filler_picks(monkeypatch, every="3")
    proc = _make_processor()
    rc = _FakeRuntimeConfig()

    list(proc.process(_say_chunk(rc, "Let me check.")))
    for n in range(1, 5):
        list(proc.process(_tool_chunk(rc, n)))

    assert picks == [1]


# ── visual-tool / no-audio filler gates untouched on cadence-selected rounds


def test_filler_not_consulted_for_all_visual_tools_on_cadence_round(monkeypatch):
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    picks = []
    monkeypatch.setattr(lm_output_processor, "_pick_filler", lambda: picks.append(1) or "filler text")
    proc = _make_processor()
    rc = _FakeRuntimeConfig()

    chunk = _chunk(tools=[_FakeToolCall("show_face", "call_1")], runtime_config=rc, turn_id="turn-1")
    list(proc.process(chunk))  # round 1, would normally play a filler

    assert picks == []


def test_filler_not_consulted_when_response_does_not_want_audio(monkeypatch):
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    monkeypatch.setattr(lm_output_processor, "response_wants_audio", lambda response: False)
    picks = []
    monkeypatch.setattr(lm_output_processor, "_pick_filler", lambda: picks.append(1) or "filler text")
    proc = _make_processor()
    rc = _FakeRuntimeConfig()

    chunk = _chunk(tools=[_FakeToolCall("weather", "call_1")], runtime_config=rc, turn_id="turn-1")
    list(proc.process(chunk))  # round 1

    assert picks == []


# ── tool-output item ids (chat-compaction invariant) ────────────────────
#
# Every item that lands in the chat buffer must carry a non-empty id.
# Compaction asserts exactly that (chat.py's _to_responses_api_chat_locked:
# ``assert item.id is not None and item.id != ""``) and an id-less item
# there raises mid-_generate, poisoning chat state for the life of the
# process -- the assistant goes permanently silent, no crash, until restart.
# append_tool_output() bypasses add_item(), which is the only thing that
# backfills ids, so these two construction sites have to supply their own.


def _assert_compaction_invariant(chat):
    """Replicate the assert compaction runs over the buffer."""
    assert chat.buffer, "expected at least one buffered item to check"
    for item in chat.buffer:
        item_id = getattr(item, "id", None)
        assert item_id is not None and item_id != "", f"item.id is {item_id!r}"


def test_real_result_tool_output_has_non_empty_id(monkeypatch):
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    proc = _make_processor()
    rc = _FakeRuntimeConfig()

    _run_round(proc, rc, 1)

    assert len(rc.chat.tool_outputs) == 1
    output_obj = rc.chat.tool_outputs[0][1]
    assert output_obj.output == "ok"  # the real-result path, not the synthetic one
    assert output_obj.id


def test_synthetic_cap_tool_output_has_non_empty_id(monkeypatch):
    monkeypatch.setenv("VOICE_TOOL_CALL_CAP", "1")
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    proc = _make_processor()
    rc = _FakeRuntimeConfig()

    _run_round(proc, rc, 1)  # within cap
    _run_round(proc, rc, 2)  # cap+1 -> synthetic refusal

    output_obj = rc.chat.tool_outputs[-1][1]
    assert output_obj.output == lm_output_processor._SYNTHETIC_CAP_OUTPUT
    assert output_obj.id


def test_tool_output_ids_are_unique_across_calls(monkeypatch):
    # A constant id would satisfy "non-empty" while still corrupting
    # compaction: ids are identity keys (marker_ids/drop_ids), so a
    # collision makes the compactor drop the wrong items.
    monkeypatch.setenv("VOICE_TOOL_CALL_CAP", "2")
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    proc = _make_processor()
    rc = _FakeRuntimeConfig()

    _run_round(proc, rc, 1, num_calls=3)  # real-result path, 3 calls
    _run_round(proc, rc, 2, num_calls=2)  # real-result path, 2 calls
    _run_round(proc, rc, 3, num_calls=3)  # cap+1 -> synthetic path, 3 calls

    ids = [output_obj.id for _, output_obj in rc.chat.tool_outputs]
    assert len(ids) == 8
    assert len(set(ids)) == len(ids), f"duplicate tool-output ids: {ids}"


def test_buffer_items_all_satisfy_compaction_invariant(monkeypatch):
    """Regression test for the permanent-silence bug.

    Drives real tool calls through process() across both the executed and
    the over-cap synthetic paths, then asserts the buffer satisfies the same
    invariant compaction asserts. Fails against the pre-fix code, where
    neither construction site passed an id.
    """
    monkeypatch.setenv("VOICE_TOOL_CALL_CAP", "3")
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    proc = _make_processor()
    rc = _FakeRuntimeConfig()

    for n in range(1, 6):  # rounds 1-3 execute, 4-5 go over cap
        _run_round(proc, rc, n, num_calls=2)

    assert len(rc.chat.buffer) == 10
    _assert_compaction_invariant(rc.chat)


# ── unparseable tool-call arguments are refused, not executed on {} ─────


def test_unparseable_arguments_are_refused_not_executed(monkeypatch, caplog):
    calls = []
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: calls.append(1) or "ok")
    tpq = Queue()
    proc = _make_processor(text_prompt_queue=tpq)
    rc = _FakeRuntimeConfig()
    tool_call = _FakeToolCall("weather", "call-1", arguments='{"location": "Denver"')  # truncated, unparseable
    chunk = _chunk(tools=[tool_call], runtime_config=rc)

    with caplog.at_level("WARNING", logger=lm_output_processor.__name__):
        list(proc.process(chunk))

    assert calls == []  # execute() must NOT run
    assert len(rc.chat.tool_outputs) == 1
    output_obj = rc.chat.tool_outputs[0][1]
    assert output_obj.output == lm_output_processor._SYNTHETIC_UNPARSEABLE_ARGS_OUTPUT
    assert output_obj.id
    assert tpq.qsize() == 1  # refused call still counts as resolved -> follow-up pushed
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert any("weather" in r.getMessage() for r in warnings)


def test_empty_arguments_still_execute_with_empty_dict(monkeypatch):
    # Regression guard: no-arg tools (e.g. hermes_status) send None/"" and
    # must keep resolving to {} and executing normally.
    calls = []

    def fake_execute(name, kwargs):
        calls.append((name, kwargs))
        return "ok"

    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", fake_execute)
    tpq = Queue()
    proc = _make_processor(text_prompt_queue=tpq)
    rc = _FakeRuntimeConfig()
    tool_call = _FakeToolCall("hermes_status", "call-1", arguments=None)
    chunk = _chunk(tools=[tool_call], runtime_config=rc)

    list(proc.process(chunk))

    assert calls == [("hermes_status", {})]
    assert rc.chat.tool_outputs[0][1].output == "ok"
    assert tpq.qsize() == 1


def test_valid_arguments_execute_unchanged(monkeypatch):
    calls = []

    def fake_execute(name, kwargs):
        calls.append((name, kwargs))
        return "sunny"

    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", fake_execute)
    proc = _make_processor()
    rc = _FakeRuntimeConfig()
    tool_call = _FakeToolCall("weather", "call-1", arguments='{"location": "Denver"}')
    chunk = _chunk(tools=[tool_call], runtime_config=rc)

    list(proc.process(chunk))

    assert calls == [("weather", {"location": "Denver"})]
    assert rc.chat.tool_outputs[0][1].output == "sunny"


# ── per-turn affect: extraction, stripping, carry-over ──────────────────
#
# voice_affect.py is aliased to the REAL module in this file's stubs (see
# _install_stubs above), so `lm_output_processor.voice_affect.ENABLED` is
# toggled directly via monkeypatch rather than through the env var --
# VOICE_AFFECT is read once at that real module's import time, long before
# any test runs.


def test_affect_disabled_by_default_leaves_text_and_events_untouched(monkeypatch):
    # Most important test in this set: the default (VOICE_AFFECT unset) must
    # be byte-identical to pre-affect behaviour -- no stripping, no marker
    # extraction, affect always None on the yielded TTSInput.
    assert lm_output_processor.voice_affect.ENABLED is False  # sanity: real default
    tq = Queue()
    proc = _make_processor(text_output_queue=tq)
    raw_text = "[affect: this is funny. Amused] Well that's a surprise."
    chunk = _chunk(tools=[], runtime_config=None, text=raw_text)

    outputs = list(proc.process(chunk))

    assert len(outputs) == 1
    assert outputs[0].text == raw_text  # marker NOT stripped
    assert getattr(outputs[0], "affect", None) is None
    event = tq.get_nowait()
    assert event.text == raw_text  # marker reaches the transcript queue untouched


def test_affect_enabled_strips_marker_from_text_and_event(monkeypatch):
    monkeypatch.setattr(lm_output_processor.voice_affect, "ENABLED", True)
    tq = Queue()
    proc = _make_processor(text_output_queue=tq)
    chunk = _chunk(tools=[], runtime_config=None, text="[affect: this is funny. Amused] Well that's a surprise.")

    outputs = list(proc.process(chunk))

    assert len(outputs) == 1
    assert outputs[0].text == "Well that's a surprise."
    assert outputs[0].affect == "this is funny. Amused"
    event = tq.get_nowait()
    assert event.text == "Well that's a surprise."  # marker never reaches text_output_queue either


def test_affect_marker_only_chunk_yields_no_tts_input_when_enabled(monkeypatch):
    monkeypatch.setattr(lm_output_processor.voice_affect, "ENABLED", True)
    proc = _make_processor()
    chunk = _chunk(tools=[], runtime_config=None, text="[affect: just a note]")

    outputs = list(proc.process(chunk))

    assert outputs == []  # empty after stripping -> no TTSInput emitted


def test_affect_carries_over_to_a_chunk_with_no_marker(monkeypatch):
    monkeypatch.setattr(lm_output_processor.voice_affect, "ENABLED", True)
    proc = _make_processor()
    chunk1 = _chunk(tools=[], runtime_config=None, text="[affect: amused] first part.", turn_id="turn-1")
    chunk2 = _chunk(tools=[], runtime_config=None, text="second part, no marker.", turn_id="turn-1")

    out1 = list(proc.process(chunk1))
    out2 = list(proc.process(chunk2))

    assert out1[0].affect == "amused"
    assert out2[0].affect == "amused"  # inherited
    assert out2[0].text == "second part, no marker."


def test_affect_resets_on_new_turn_id(monkeypatch):
    monkeypatch.setattr(lm_output_processor.voice_affect, "ENABLED", True)
    proc = _make_processor()
    chunk1 = _chunk(tools=[], runtime_config=None, text="[affect: amused] first turn.", turn_id="turn-1")
    chunk2 = _chunk(tools=[], runtime_config=None, text="new turn, no marker.", turn_id="turn-2")

    list(proc.process(chunk1))
    out2 = list(proc.process(chunk2))

    assert out2[0].affect is None


def test_affect_second_marker_in_same_turn_updates_it(monkeypatch):
    monkeypatch.setattr(lm_output_processor.voice_affect, "ENABLED", True)
    proc = _make_processor()
    chunk1 = _chunk(tools=[], runtime_config=None, text="[affect: amused] first part.", turn_id="turn-1")
    chunk2 = _chunk(tools=[], runtime_config=None, text="[affect: serious] second part.", turn_id="turn-1")

    list(proc.process(chunk1))
    out2 = list(proc.process(chunk2))

    assert out2[0].affect == "serious"


def test_tool_filler_never_carries_affect(monkeypatch):
    monkeypatch.setattr(lm_output_processor.voice_affect, "ENABLED", True)
    monkeypatch.setenv("VOICE_TOOL_FILLER_EVERY", "1")
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    proc = _make_processor()
    rc = _FakeRuntimeConfig()
    # Round 1 carries the model's own affect-tagged text (so it needs no
    # filler); round 2 is silent, gets the filler, and the turn's affect is
    # still on file from round 1.
    list(
        proc.process(
            _chunk(
                tools=[_FakeToolCall("weather", "call-1")],
                runtime_config=rc,
                turn_id="turn-1",
                text="[affect: curious] let me check that.",
            )
        )
    )

    outputs = list(proc.process(_chunk(tools=[_FakeToolCall("weather", "call-2")], runtime_config=rc, turn_id="turn-1")))

    filler_outputs = [o for o in outputs if o.text != "let me check that."]
    assert filler_outputs, "expected a filler TTSInput in the output"
    for filler in filler_outputs:
        assert getattr(filler, "affect", None) is None


def test_affect_marker_split_across_chunks_never_leaks_fragment_to_assistant_text_event(monkeypatch):
    # Correction 3 regression guard, exercised through the real process()
    # path (not just the tracker directly): a marker containing a full stop
    # arrives as two separate LLMResponseChunks (the LM layer sentence-splits
    # before extraction ever runs) -- neither fragment may reach
    # AssistantTextEvent or a TTSInput.
    monkeypatch.setattr(lm_output_processor.voice_affect, "ENABLED", True)
    tq = Queue()
    proc = _make_processor(text_output_queue=tq)
    chunk1 = _chunk(tools=[], runtime_config=None, text="[affect: this is a funny mix-up.", turn_id="turn-1")
    chunk2 = _chunk(
        tools=[],
        runtime_config=None,
        text="Light, warm, amused] Oh no, your poor keyboard is now a swimming pool!",
        turn_id="turn-1",
    )

    out1 = list(proc.process(chunk1))
    out2 = list(proc.process(chunk2))

    assert out1 == []  # nothing to speak yet -- the whole chunk was the dangling opener
    event1 = tq.get_nowait()
    assert event1.text == ""
    assert "[affect" not in event1.text and "]" not in event1.text

    assert len(out2) == 1
    assert "[affect" not in out2[0].text and "]" not in out2[0].text
    assert out2[0].text == "Oh no, your poor keyboard is now a swimming pool!"
    assert out2[0].affect is not None and "amused" in out2[0].affect
    event2 = tq.get_nowait()
    assert "[affect" not in event2.text and "]" not in event2.text


# ── barge-in cancel: chunks of a cancelled generation never reach the TTS ──


class _Scope:
    """CancelScope's contract here: is_stale(gen) is `gen != current generation`."""

    def __init__(self, generation=1):
        self.generation = generation

    def is_stale(self, gen):
        return gen != self.generation


def _text_chunk(generation, text="Hello there."):
    return lm_output_processor.LLMResponseChunk(
        text=text,
        tools=[],
        runtime_config=_FakeRuntimeConfig(),
        turn_id="turn-1",
        turn_revision=0,
        cancel_generation=generation,
        language_code=None,
        response=None,
        speech_stopped_at_s=None,
    )


def _eor(generation):
    return lm_output_processor.EndOfResponse(turn_id="turn-1", turn_revision=0, cancel_generation=generation, error=None)


def test_stale_chunk_is_dropped_before_text_or_tts():
    out_q = Queue()
    proc = _make_processor(cancel_scope=_Scope(generation=1), text_output_queue=out_q)

    assert list(proc.process(_text_chunk(generation=0))) == []
    assert out_q.empty()  # the client transcript does not get the cancelled reply's text either


def test_current_generation_chunk_still_reaches_the_tts():
    out_q = Queue()
    proc = _make_processor(cancel_scope=_Scope(generation=1), text_output_queue=out_q)

    produced = list(proc.process(_text_chunk(generation=1)))

    assert [p.text for p in produced] == ["Hello there."]
    assert not out_q.empty()


def test_stale_end_of_response_is_dropped_so_it_cannot_reopen_the_mic():
    proc = _make_processor(cancel_scope=_Scope(generation=1))

    assert list(proc.process(_eor(generation=0))) == []
    assert len(list(proc.process(_eor(generation=1)))) == 1


def test_cancelled_promise_generation_does_not_queue_followup():
    prompts = Queue()
    proc = _make_processor(cancel_scope=_Scope(generation=1), text_prompt_queue=prompts)
    chunk = _text_chunk(generation=1, text="I'll check that for you.")

    list(proc.process(chunk))
    assert list(proc.process(_eor(generation=0))) == []

    assert prompts.empty()


def test_chunks_without_a_generation_are_never_stale():
    """Parrot-lane and cockpit injections carry cancel_generation=None."""
    proc = _make_processor(cancel_scope=_Scope(generation=5))

    assert len(list(proc.process(_text_chunk(generation=None)))) == 1
    assert len(list(proc.process(_eor(generation=None)))) == 1


def test_without_a_cancel_scope_nothing_is_dropped():
    """VOICE_BARGE_CANCEL=off: the processor is wired with no scope and behaves as before."""
    proc = _make_processor()

    assert len(list(proc.process(_text_chunk(generation=0)))) == 1
    assert len(list(proc.process(_eor(generation=0)))) == 1


# ── empty follow-up guard ────────────────────────────────────────────────
#
# A generation that follows a tool round and ends with no speakable text and no
# further tool calls would leave dead air. The processor speaks one short line.


def _eor_for(turn_id="turn-1", error=None):
    return lm_output_processor.EndOfResponse(turn_id=turn_id, turn_revision=0, cancel_generation=None, error=error)


def _drive(proc, *messages):
    """Feed messages in order; return the flat list of everything yielded."""
    out = []
    for m in messages:
        out.extend(proc.process(m))
    return out


def _followup_proc(monkeypatch):
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    monkeypatch.setattr(lm_output_processor, "_pick_filler", lambda: None)
    return _make_processor(text_prompt_queue=Queue()), _FakeRuntimeConfig()


def _fallbacks(outputs):
    return [o for o in outputs if getattr(o, "text", None) == lm_output_processor._EMPTY_FOLLOWUP_LINE]


def test_empty_followup_after_tool_round_speaks_fallback_once(monkeypatch, caplog):
    proc, rc = _followup_proc(monkeypatch)
    with caplog.at_level("WARNING", logger=lm_output_processor.logger.name):
        out = _drive(proc, _tool_chunk(rc, 1), _eor_for(), _eor_for())  # tool gen ends; follow-up is empty
    assert len(_fallbacks(out)) == 1
    warns = [r.getMessage() for r in caplog.records if "empty follow-up" in r.getMessage()]
    assert len(warns) == 1 and "turn-1" in warns[0] and "weather" in warns[0]
    # the fallback precedes the EndOfResponse that closes the follow-up
    assert out.index(_fallbacks(out)[0]) < max(i for i, o in enumerate(out) if isinstance(o, _EndOfResponse))
    # and it does not repeat on a later, unrelated generation
    assert _fallbacks(_drive(proc, _eor_for())) == []


def test_whitespace_only_followup_counts_as_empty(monkeypatch):
    proc, rc = _followup_proc(monkeypatch)
    out = _drive(proc, _tool_chunk(rc, 1), _eor_for(), _say_chunk(rc, "  "), _eor_for())
    assert len(_fallbacks(out)) == 1


def test_text_followup_after_tool_round_has_no_fallback(monkeypatch):
    proc, rc = _followup_proc(monkeypatch)
    out = _drive(proc, _tool_chunk(rc, 1), _eor_for(), _say_chunk(rc, "It is sunny."), _eor_for())
    assert _fallbacks(out) == []


def test_followup_that_only_calls_tools_has_no_fallback_until_the_chain_ends(monkeypatch):
    proc, rc = _followup_proc(monkeypatch)
    out = _drive(proc, _tool_chunk(rc, 1), _eor_for(), _tool_chunk(rc, 2), _eor_for())
    assert _fallbacks(out) == []
    # the chain's final generation is empty -> now it fires
    assert len(_fallbacks(_drive(proc, _eor_for()))) == 1


def test_text_only_turn_has_no_fallback(monkeypatch):
    proc, rc = _followup_proc(monkeypatch)
    out = _drive(proc, _say_chunk(rc, "Hello."), _eor_for())
    assert _fallbacks(out) == []
    assert _fallbacks(_drive(proc, _eor_for())) == []  # empty text-only generation: still nothing


def test_no_fallback_when_response_does_not_want_audio(monkeypatch):
    proc, rc = _followup_proc(monkeypatch)
    monkeypatch.setattr(lm_output_processor, "response_wants_audio", lambda response: False)
    out = _drive(proc, _tool_chunk(rc, 1), _eor_for(), _eor_for())
    assert _fallbacks(out) == []


# ── empty-follow-up guard: revision bump + transcript ───────────────────

class _Spec:
    def __init__(self, rev=0):
        self.rev = rev

    def is_latest_after_reopen_grace(self, tid, rev):
        return rev == self.rev


def test_dropped_stale_revision_eor_clears_the_guard(monkeypatch):
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    monkeypatch.setattr(lm_output_processor, "_pick_filler", lambda: None)
    spec = _Spec(0)
    proc = _make_processor(speculative_turns=spec, text_prompt_queue=Queue())
    rc = _FakeRuntimeConfig()
    out = _drive(proc, _tool_chunk(rc, 1), _eor_for())
    spec.rev = 1  # same turn_id, newer revision: the rev-0 follow-up is dropped
    out += _drive(proc, _eor_for())
    out += _drive(proc, lm_output_processor.EndOfResponse(turn_id="turn-1", turn_revision=1, cancel_generation=None, error=None))
    assert _fallbacks(out) == [], "a silent regeneration at a newer revision is not a follow-up"


def test_awaiting_state_is_keyed_on_turn_revision(monkeypatch):
    proc, rc = _followup_proc(monkeypatch)
    _drive(proc, _tool_chunk(rc, 1), _eor_for())
    other_rev = lm_output_processor.EndOfResponse(turn_id="turn-1", turn_revision=7, cancel_generation=None, error=None)
    assert _fallbacks(_drive(proc, other_rev)) == []


def test_fallback_reaches_the_cockpit_transcript_but_not_chat_history(monkeypatch):
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    monkeypatch.setattr(lm_output_processor, "_pick_filler", lambda: None)
    out_q = Queue()
    proc = _make_processor(text_prompt_queue=Queue(), text_output_queue=out_q)
    rc = _FakeRuntimeConfig()
    _drive(proc, _tool_chunk(rc, 1), _eor_for(), _eor_for())
    events = []
    while not out_q.empty():
        events.append(out_q.get())
    texts = [getattr(e, "text", None) for e in events]
    assert texts.count(lm_output_processor._EMPTY_FOLLOWUP_LINE) == 1
    assert len(rc.chat.buffer) == 1  # only the tool output; the fallback line is not history


# ── pre-rendered fillers + turn filler pool (filler_clips.py) ────────────


def _filler_env(monkeypatch, tmp_path, voice="ryan", phrase="Let me check."):
    from patches import filler_clips as fc

    monkeypatch.setenv("VOICE_FILLER_DIR", str(tmp_path))
    p = fc.clip_path(voice, phrase, tmp_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\x01\x00" * 800)
    sink: Queue = Queue()
    monkeypatch.setattr(fc.FILLERS, "_sink", sink)
    monkeypatch.setattr(fc.FILLERS, "_voice_getter", lambda: voice)
    monkeypatch.setattr(fc.FILLERS, "_last_turn_filler_at", float("-inf"))
    return fc, sink


def _tts_texts(proc, rc):
    return [o.text for o in proc.process(_chunk(tools=[_FakeToolCall("weather", "c1")], runtime_config=rc)) if hasattr(o, "text") and o.text]


def test_tool_filler_uses_the_cached_clip_when_one_exists(monkeypatch, tmp_path):
    fc, sink = _filler_env(monkeypatch, tmp_path)
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    monkeypatch.setattr(lm_output_processor, "_pick_filler", lambda: "Let me check.")
    rc = _FakeRuntimeConfig()
    texts = _tts_texts(_make_processor(), rc)
    assert texts == []  # no TTSInput: the clip is the filler
    assert isinstance(sink.get_nowait(), fc.FillerClip) and sink.empty()
    # history holds the tool output only, same as the TTS path: the filler is never recorded
    assert [c for c, _ in rc.chat.tool_outputs] == ["c1"]


def test_tool_filler_falls_back_to_tts_without_a_clip(monkeypatch, tmp_path):
    fc, sink = _filler_env(monkeypatch, tmp_path)
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    monkeypatch.setattr(lm_output_processor, "_pick_filler", lambda: "Looking that up.")  # not rendered
    assert _tts_texts(_make_processor(), _FakeRuntimeConfig()) == ["Looking that up."]
    assert sink.empty()


def test_tool_filler_falls_back_to_tts_in_another_voice(monkeypatch, tmp_path):
    fc, sink = _filler_env(monkeypatch, tmp_path)
    monkeypatch.setattr(fc.FILLERS, "_voice_getter", lambda: "the-butler")
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    monkeypatch.setattr(lm_output_processor, "_pick_filler", lambda: "Let me check.")
    assert _tts_texts(_make_processor(), _FakeRuntimeConfig()) == ["Let me check."]


def test_tool_filler_stands_down_after_a_turn_filler(monkeypatch, tmp_path):
    fc, sink = _filler_env(monkeypatch, tmp_path)
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    picks = []
    monkeypatch.setattr(lm_output_processor, "_pick_filler", lambda: picks.append(1) or "Let me check.")
    fc.FILLERS._last_turn_filler_at = fc.FILLERS._clock()  # the turn filler just played
    assert _tts_texts(_make_processor(), _FakeRuntimeConfig()) == []
    assert picks == [] and sink.empty()


def test_tool_filler_with_no_cache_dir_is_todays_behaviour(monkeypatch, tmp_path):
    from patches import filler_clips as fc

    monkeypatch.setenv("VOICE_FILLER_DIR", str(tmp_path / "missing"))
    monkeypatch.setattr(fc.FILLERS, "_sink", Queue())
    monkeypatch.setattr(fc.FILLERS, "_voice_getter", lambda: "ryan")
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    monkeypatch.setattr(lm_output_processor, "_pick_filler", lambda: "One sec.")
    assert _tts_texts(_make_processor(), _FakeRuntimeConfig()) == ["One sec."]


def test_turn_pool_defaults_to_the_tool_pool(monkeypatch):
    monkeypatch.delenv("VOICE_TURN_FILLERS", raising=False)
    monkeypatch.setattr(lm_output_processor, "_TOOL_FILLERS", ("A.", "B."))
    assert lm_output_processor._parse_turn_fillers() == ("A.", "B.")


def test_turn_pool_env_overrides_and_off(monkeypatch):
    monkeypatch.setattr(lm_output_processor, "_TOOL_FILLERS", ("A.", "B."))
    monkeypatch.setenv("VOICE_TURN_FILLERS", "Mm.|Okay.")
    assert lm_output_processor._parse_turn_fillers() == ("Mm.", "Okay.")
    monkeypatch.setenv("VOICE_TURN_FILLERS", "off")
    assert lm_output_processor._parse_turn_fillers() == ()
    monkeypatch.setenv("VOICE_TURN_FILLERS", " | ")
    assert lm_output_processor._parse_turn_fillers() == ("A.", "B.")


def test_turn_picker_never_repeats_back_to_back_and_shares_state_with_tool_picker(monkeypatch):
    monkeypatch.setattr(lm_output_processor, "_TOOL_FILLERS", ("A.", "B."))
    monkeypatch.setattr(lm_output_processor, "_TURN_FILLERS", ("A.", "B."))
    monkeypatch.setattr(lm_output_processor, "_last_tool_filler", None)
    picks = []
    for i in range(40):
        picks.append(lm_output_processor._pick_turn_filler() if i % 2 else lm_output_processor._pick_filler())
    assert all(a != b for a, b in zip(picks, picks[1:]))


def test_turn_filler_picker_is_registered_with_filler_clips():
    from patches import filler_clips as fc

    assert fc.FILLERS._picker is lm_output_processor._pick_turn_filler


# ── duplicate-call guard: an identical call within one turn runs once ───


def _call_round(proc, rc, calls, turn_id="turn-1", prefix="c"):
    """One tool-carrying chunk made of (name, arguments-json) pairs."""
    tool_calls = [_FakeToolCall(name, f"{prefix}{next(_id_counter)}", args) for name, args in calls]
    list(proc.process(_chunk(tools=tool_calls, runtime_config=rc, turn_id=turn_id)))
    return tool_calls


def _outputs_by_call(rc):
    return {cid: obj.output for cid, obj in rc.chat.tool_outputs}


def test_same_call_three_times_executes_once_and_refuses_the_rest(monkeypatch):
    executed = []
    monkeypatch.setattr(
        lm_output_processor.voice_tools, "execute", lambda name, kwargs: executed.append((name, kwargs)) or "result"
    )
    tpq = Queue()
    proc = _make_processor(text_prompt_queue=tpq)
    rc = _FakeRuntimeConfig()
    args = '{"query": "weather in paris"}'

    sent = [_call_round(proc, rc, [("web_search", args)])[0] for _ in range(3)]

    assert executed == [("web_search", {"query": "weather in paris"})]
    out = _outputs_by_call(rc)
    assert out[sent[0].call_id] == "result"
    assert out[sent[1].call_id] == lm_output_processor._SYNTHETIC_DUPLICATE_CALL_OUTPUT
    assert out[sent[2].call_id] == lm_output_processor._SYNTHETIC_DUPLICATE_CALL_OUTPUT
    assert tpq.qsize() == 3  # every round still gets a follow-up so the model can answer


def test_duplicate_inside_one_chunk_is_caught(monkeypatch):
    executed = []
    monkeypatch.setattr(
        lm_output_processor.voice_tools, "execute", lambda name, kwargs: executed.append(name) or "result"
    )
    proc = _make_processor(text_prompt_queue=Queue())
    rc = _FakeRuntimeConfig()
    _call_round(proc, rc, [("web_search", '{"query": "a"}'), ("web_search", '{"query": "a"}')])
    assert executed == ["web_search"]


def test_different_arguments_or_tools_still_execute(monkeypatch):
    executed = []
    monkeypatch.setattr(
        lm_output_processor.voice_tools, "execute", lambda name, kwargs: executed.append((name, kwargs)) or "ok"
    )
    proc = _make_processor(text_prompt_queue=Queue())
    rc = _FakeRuntimeConfig()
    _call_round(proc, rc, [("web_search", '{"query": "a"}')])
    _call_round(proc, rc, [("web_search", '{"query": "b"}')])
    _call_round(proc, rc, [("get_weather", '{"query": "a"}')])
    assert len(executed) == 3


def test_string_arguments_compare_case_and_whitespace_insensitively(monkeypatch):
    executed = []
    monkeypatch.setattr(
        lm_output_processor.voice_tools, "execute", lambda name, kwargs: executed.append(kwargs) or "ok"
    )
    proc = _make_processor(text_prompt_queue=Queue())
    rc = _FakeRuntimeConfig()
    _call_round(proc, rc, [("web_search", '{"query": "Weather in  Paris"}')])
    _call_round(proc, rc, [("web_search", '{"query": " weather in paris "}')])
    assert len(executed) == 1


def test_non_string_arguments_stay_exact(monkeypatch):
    executed = []
    monkeypatch.setattr(
        lm_output_processor.voice_tools, "execute", lambda name, kwargs: executed.append(kwargs) or "ok"
    )
    proc = _make_processor(text_prompt_queue=Queue())
    rc = _FakeRuntimeConfig()
    _call_round(proc, rc, [("set_level", '{"n": 1}')])
    _call_round(proc, rc, [("set_level", '{"n": 2}')])
    assert len(executed) == 2


def test_unguarded_tools_are_never_deduplicated(monkeypatch):
    # Only read-only lookups are guarded; a state-changing or zero-argument
    # tool legitimately repeats (restore -> design -> restore).
    executed = []
    monkeypatch.setattr(
        lm_output_processor.voice_tools, "execute", lambda name, kwargs: executed.append(name) or "ok"
    )
    proc = _make_processor(text_prompt_queue=Queue())
    rc = _FakeRuntimeConfig()
    for name in ("restore_voice", "restore_voice", "save_voice", "save_voice", "send_to_hermes", "send_to_hermes"):
        _call_round(proc, rc, [(name, "{}")])
    assert executed.count("restore_voice") == 2
    assert executed.count("save_voice") == 2
    assert executed.count("send_to_hermes") == 2


def test_guarded_set_is_the_read_only_lookups():
    assert lm_output_processor._REPEAT_GUARDED_TOOLS == frozenset({"web_search", "get_weather", "sports_scores"})


def test_bookkeeping_is_per_turn(monkeypatch):
    executed = []
    monkeypatch.setattr(
        lm_output_processor.voice_tools, "execute", lambda name, kwargs: executed.append(name) or "ok"
    )
    proc = _make_processor(text_prompt_queue=Queue())
    rc = _FakeRuntimeConfig()
    _call_round(proc, rc, [("web_search", '{"query": "a"}')], turn_id="turn-1")
    _call_round(proc, rc, [("web_search", '{"query": "a"}')], turn_id="turn-2")
    assert len(executed) == 2


def test_duplicate_still_counts_toward_the_round_cap(monkeypatch):
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, kwargs: "ok")
    tpq = Queue()
    proc = _make_processor(text_prompt_queue=tpq)
    rc = _FakeRuntimeConfig()
    for _ in range(9):
        _call_round(proc, rc, [("web_search", '{"query": "a"}')])
    assert _outputs_by_call(rc) and rc.chat.tool_outputs[-1][1].output == lm_output_processor._SYNTHETIC_CAP_OUTPUT


def test_call_that_raised_may_be_retried(monkeypatch):
    attempts = []

    def flaky(name, kwargs):
        attempts.append(name)
        if len(attempts) == 1:
            raise TimeoutError("search timed out")
        return "result"

    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", flaky)
    proc = _make_processor(text_prompt_queue=Queue())
    rc = _FakeRuntimeConfig()
    _call_round(proc, rc, [("web_search", '{"query": "a"}')])
    second = _call_round(proc, rc, [("web_search", '{"query": "a"}')])[0]
    assert len(attempts) == 2
    assert _outputs_by_call(rc)[second.call_id] == "result"


# ── VOICE_AFFECT_TAGS: tags reach TTS, never clients ────────────────────


def test_tags_on_client_text_lacks_tag_and_tts_keeps_it(monkeypatch):
    monkeypatch.setattr(lm_output_processor.voice_affect, "ENABLED", True)
    monkeypatch.setattr(lm_output_processor.voice_affect, "TAGS", ("sigh",))
    tq = Queue()
    proc = _make_processor(text_output_queue=tq)
    chunk = _chunk(tools=[], runtime_config=None, text="[affect: bad news - sad and sorry, slow] [sigh] I'm sorry.")

    outputs = list(proc.process(chunk))

    assert outputs[0].text == "[sigh] I'm sorry."
    assert outputs[0].affect == "bad news - sad and sorry, slow"  # tag never touches the note
    assert tq.get_nowait().text == "I'm sorry."


def test_tags_off_client_and_tts_text_are_both_todays_text(monkeypatch):
    monkeypatch.setattr(lm_output_processor.voice_affect, "ENABLED", True)
    assert lm_output_processor.voice_affect.TAGS == ()
    tq = Queue()
    proc = _make_processor(text_output_queue=tq)
    chunk = _chunk(tools=[], runtime_config=None, text="[affect: x - y] [sigh] I'm sorry.")

    outputs = list(proc.process(chunk))

    assert outputs[0].text == "[sigh] I'm sorry."
    assert tq.get_nowait().text == "[sigh] I'm sorry."
    assert outputs[0].affect == "x - y"


def test_tags_with_affect_off_leave_client_text_alone(monkeypatch):
    monkeypatch.setattr(lm_output_processor.voice_affect, "TAGS", ("sigh",))
    tq = Queue()
    proc = _make_processor(text_output_queue=tq)
    list(proc.process(_chunk(tools=[], runtime_config=None, text="[sigh] hi")))
    assert tq.get_nowait().text == "[sigh] hi"


# ── Affect log: one INFO line per turn naming the note the brain chose ──


def _affect_log(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("Voice affect")]


def test_affect_log_names_the_note_once_per_turn(monkeypatch, caplog):
    monkeypatch.setattr(lm_output_processor.voice_affect, "ENABLED", True)
    monkeypatch.setattr(lm_output_processor.voice_affect, "TAGS", ("sigh",))
    proc = _make_processor()
    with caplog.at_level("INFO", logger=lm_output_processor.logger.name):
        list(proc.process(_chunk(tools=[], runtime_config=None, text="[affect: bad news - sad, slow] [sigh] I'm sorry.")))
        list(proc.process(_chunk(tools=[], runtime_config=None, text="It will be okay.")))
        list(proc.process(_chunk(tools=[], runtime_config=None, turn_id="turn-2", text="Hello.")))
    assert _affect_log(caplog) == [
        "Voice affect (turn=turn-1): bad news - sad, slow | tags: sigh",
        "Voice affect (turn=turn-2): none",
    ]


def test_affect_log_silent_when_affect_is_off(monkeypatch, caplog):
    proc = _make_processor()
    with caplog.at_level("INFO", logger=lm_output_processor.logger.name):
        list(proc.process(_chunk(tools=[], runtime_config=None, text="Hello.")))
    assert _affect_log(caplog) == []


def test_stub_llm_promise_is_followed_up_once_in_same_turn():
    """Exercise the output processor -> prompt queue -> stub LLM -> processor path."""
    prompts = Queue()
    client_events = Queue()
    proc = _make_processor(text_prompt_queue=prompts, text_output_queue=client_events)
    rc = _FakeRuntimeConfig()

    class StubLLM:
        calls = 0

        def generate(self, request):
            self.calls += 1
            if self.calls == 1:
                reply = "You're right, that was stale, let me get a better one for the fans."
            else:
                reply = "The joke is: Why did the bicycle fall over? It was two-tired."
            request.runtime_config.chat.add_item(_Msg(role="assistant", content=[_Msg(text=reply)]))
            chunk = _chunk(tools=[], runtime_config=request.runtime_config, text=reply)
            chunk.cancel_generation = None
            return (
                chunk,
                lm_output_processor.EndOfResponse(
                    turn_id=request.turn_id,
                    turn_revision=request.turn_revision,
                    cancel_generation=None,
                    error=None,
                ),
            )

    llm = StubLLM()
    first_request = lm_output_processor.GenerateResponseRequest(
        runtime_config=rc, turn_id="turn-1", turn_revision=0, speech_stopped_at_s=None
    )
    client_text = []
    spoken_text = []
    for item in llm.generate(first_request):
        spoken_text.extend(output.text for output in proc.process(item) if getattr(output, "text", None))
        if isinstance(item, lm_output_processor.LLMResponseChunk):
            client_text.append(client_events.get_nowait().text)

    followup_request = prompts.get_nowait()
    assert followup_request.turn_id == "turn-1"
    assert rc.chat.buffer[0].role == "assistant"
    assert all("Do it now" not in part.text for item in rc.chat.buffer for part in getattr(item, "content", []))
    followup_messages = followup_request.runtime_config.chat.to_transformers_chat()
    assert "Do it now" in followup_messages[-1]["content"]
    for item in llm.generate(followup_request):
        spoken_text.extend(output.text for output in proc.process(item) if getattr(output, "text", None))
        if isinstance(item, lm_output_processor.LLMResponseChunk):
            client_text.append(client_events.get_nowait().text)

    assert client_text == [
        "You're right, that was stale, let me get a better one for the fans.",
        "The joke is: Why did the bicycle fall over? It was two-tired.",
    ]
    assert spoken_text == client_text
    assert llm.calls == 2
    assert prompts.empty()
    assert len(rc.chat.buffer) == 2
    assert all(item.role == "assistant" for item in rc.chat.buffer)


def test_promise_followup_enqueues_with_validating_pydantic_runtime_config(caplog):
    """The real RuntimeConfig is pydantic v2 (validate_assignment, chat: Chat).

    Upstream ``speech_to_speech`` is not importable here, so this is a faithful
    replica of its ``runtime_config.py`` model config. ``_FakeRuntimeConfig`` is a
    plain class and never validates, which hid a live ``failed to enqueue promise
    follow-up`` (the duck-typed proxy was rejected as "not an instance of Chat").
    """
    from pydantic import BaseModel, ConfigDict

    class _PydanticRuntimeConfig(BaseModel):
        model_config = ConfigDict(validate_assignment=True, arbitrary_types_allowed=True)
        chat: _FakeChat

    prompts = Queue()
    proc = _make_processor(text_prompt_queue=prompts)
    rc = _PydanticRuntimeConfig(chat=_FakeChat())
    original_chat = rc.chat
    chunk = _chunk(tools=[], runtime_config=rc, text="Let me get a better one for the fans.")
    chunk.cancel_generation = None
    with caplog.at_level("INFO", logger=lm_output_processor.logger.name):
        list(proc.process(chunk))
        list(proc.process(lm_output_processor.EndOfResponse(
            turn_id="turn-1", turn_revision=0, cancel_generation=None, error=None
        )))

    assert not [r for r in caplog.records if "failed to enqueue promise follow-up" in r.getMessage()]
    request = prompts.get_nowait()
    assert isinstance(request.runtime_config.chat, lm_output_processor._RequestScopedChat)
    assert "Do it now" in request.runtime_config.chat.to_transformers_chat()[-1]["content"]
    assert rc.chat is original_chat
    assert not isinstance(rc.chat, lm_output_processor._RequestScopedChat)

    # The live handler builds its request from chat.copy(), not to_transformers_chat().
    clone = request.runtime_config.chat.copy()
    assert clone.buffer[-1].role == "user"
    assert "Do it now" in clone.buffer[-1].content[0].text
    assert not any("Do it now" in getattr(p, "text", "") for i in original_chat.buffer for p in getattr(i, "content", []))


def test_dropped_promise_followup_does_not_write_nudge_to_chat_history():
    prompts = Queue()
    proc = _make_processor(text_prompt_queue=prompts)
    rc = _FakeRuntimeConfig()
    chunk = _chunk(tools=[], runtime_config=rc, text="Let me get a better one for the fans.")
    chunk.cancel_generation = None
    list(proc.process(chunk))
    list(proc.process(lm_output_processor.EndOfResponse(
        turn_id="turn-1", turn_revision=0, cancel_generation=None, error=None
    )))

    request = prompts.get_nowait()
    assert "Do it now" in request.runtime_config.chat.to_transformers_chat()[-1]["content"]
    assert rc.chat.buffer == []


def test_failed_first_generation_does_not_queue_promise_followup():
    prompts = Queue()
    proc = _make_processor(text_prompt_queue=prompts)
    rc = _FakeRuntimeConfig()
    chunk = _chunk(tools=[], runtime_config=rc, text="Let me get a better one for the fans.")
    chunk.cancel_generation = None
    list(proc.process(chunk))
    list(proc.process(lm_output_processor.EndOfResponse(
        turn_id="turn-1", turn_revision=0, cancel_generation=None, error="generation failed"
    )))

    assert prompts.empty()


def test_promise_followup_is_not_added_after_a_tool_call(monkeypatch):
    prompts = Queue()
    proc = _make_processor(text_prompt_queue=prompts)
    rc = _FakeRuntimeConfig()
    monkeypatch.setattr(lm_output_processor.voice_tools, "execute", lambda name, args: "tool result")

    chunk = _chunk(
        tools=[_FakeToolCall("weather", "call-1")],
        runtime_config=rc,
        text="I'll check that for you.",
    )
    list(proc.process(chunk))
    list(proc.process(lm_output_processor.EndOfResponse(
        turn_id="turn-1", turn_revision=0, cancel_generation=None, error=None
    )))

    assert prompts.qsize() == 1  # exactly the ordinary tool-result follow-up
    assert rc.chat.tool_outputs[0][1].output == "tool result"
    assert all(getattr(item, "role", None) != "user" for item in rc.chat.buffer)


def test_promise_followup_is_not_added_when_the_server_already_handled_the_request(monkeypatch):
    """F3 2026-12-14 23:28: the server answered «I'm still making your video.», the guard read that as an
    unkept promise and a follow-up generation said "Here is your frog jumping into a pond!"."""
    prompts = Queue()
    proc = _make_processor(text_prompt_queue=prompts)
    rc = _FakeRuntimeConfig()
    monkeypatch.setattr(lm_output_processor.voice_tools, "server_handled_tools", lambda: {"make_picture"}, raising=False)

    chunk = _chunk(tools=[], runtime_config=rc, text="I'm still making your video.")
    chunk.cancel_generation = None
    list(proc.process(chunk))
    list(proc.process(lm_output_processor.EndOfResponse(
        turn_id="turn-1", turn_revision=0, cancel_generation=None, error=None
    )))

    assert prompts.empty()


def test_promise_followup_is_not_added_on_a_direct_speak_confirm_turn(monkeypatch):
    prompts = Queue()
    proc = _make_processor(text_prompt_queue=prompts)
    rc = _FakeRuntimeConfig()
    monkeypatch.setattr(lm_output_processor.voice_tools, "server_handled_tools",
                        lambda: {"delegate_to_hermes", "send_to_hermes", "confirm_action"}, raising=False)
    chunk = _chunk(tools=[], runtime_config=rc, text="I'll have Atlas do that now.")
    chunk.cancel_generation = None
    list(proc.process(chunk))
    list(proc.process(lm_output_processor.EndOfResponse(
        turn_id="turn-1", turn_revision=0, cancel_generation=None, error=None
    )))
    assert prompts.empty()


def test_promise_followup_is_capped_at_one_even_if_followup_also_promises():
    prompts = Queue()
    proc = _make_processor(text_prompt_queue=prompts)
    rc = _FakeRuntimeConfig()

    def response(text):
        chunk = _chunk(tools=[], runtime_config=rc, text=text)
        chunk.cancel_generation = None
        return chunk

    list(proc.process(response("I'll check that for you.")))
    list(proc.process(lm_output_processor.EndOfResponse(
        turn_id="turn-1", turn_revision=0, cancel_generation=None, error=None
    )))
    followup = prompts.get_nowait()
    assert followup.turn_id == "turn-1"

    list(proc.process(response("Let me find the right joke.")))
    list(proc.process(lm_output_processor.EndOfResponse(
        turn_id="turn-1", turn_revision=0, cancel_generation=None, error=None
    )))

    assert prompts.empty()


# ── device persona: per-speaker segments, voices and cues ────────────────
# (docs/plans/device-persona-tier_spec.md §3, maintainer notes, not in the public export)

import pytest  # noqa: E402

from patches import device_persona as _dp  # noqa: E402


class _SizedChat(_FakeChat):
    def __init__(self, size=10):
        super().__init__()
        self.size = size

    def reset(self):
        self.buffer = []


class _Session:
    def __init__(self, instructions="Shared."):
        self.instructions = instructions
        self.tools = []

    def model_copy(self, update=None):
        s = _Session(self.instructions)
        for k, v in (update or {}).items():
            setattr(s, k, v)
        return s


class _SharedRC:
    def __init__(self, chat=None, session=None):
        self.chat = chat or _SizedChat()
        self.session = session or _Session()

    def model_copy(self, update=None):
        return _SharedRC(update.get("chat", self.chat), update.get("session", self.session))


def _device_rc(voice="voice-a", speakers=None):
    _dp.reset_for_tests()
    _dp.set_entry("device-aaaa", {"text": "You are a lighthouse keeper.", "voice": voice, "verbosity": "middle",
                                  "speakers": speakers or {}})
    return _dp.runtime_config_for_turn(_SharedRC(), {"device_id": "device-aaaa"})


@pytest.fixture
def _clean_device_tier():
    _dp.reset_for_tests()
    yield
    _dp.reset_for_tests()


def _spoken_inputs(outputs):
    return [o for o in outputs if isinstance(o, lm_output_processor.TTSInput)]


def test_speaker_tags_become_one_tts_input_per_segment_with_voice_and_cue(_clean_device_tier):
    rc = _device_rc(speakers={"Alpha": "", "Bravo": "voice-b"})
    tq = Queue()
    proc = _make_processor(text_output_queue=tq)

    outputs = list(proc.process(_chunk(tools=[], runtime_config=rc, text="[Alpha] Battery is 82. [Bravo] On it!")))

    got = [(o.text, o.voice, o.speaker, o.speaker_cue) for o in _spoken_inputs(outputs)]
    assert got == [("Battery is 82.", "voice-a", "Alpha", True), ("On it!", "voice-b", "Bravo", True)]
    assert tq.get_nowait().text == "Battery is 82. On it!"  # clients never see a tag


def test_speaker_carries_across_chunks_and_cues_only_on_change(_clean_device_tier):
    rc = _device_rc(speakers={"Bravo": "voice-b", "Charlie": "voice-c"})
    proc = _make_processor()
    out = []
    for text in ("[Bravo] One.", "Two.", "[Charlie] Three."):
        out += _spoken_inputs(list(proc.process(_chunk(tools=[], runtime_config=rc, text=text))))
    assert [(o.speaker, o.voice, o.speaker_cue) for o in out] == [
        ("Bravo", "voice-b", True), ("Bravo", "voice-b", False), ("Charlie", "voice-c", True)]


def test_split_tag_is_held_and_unclosed_opener_released_as_words_at_end_of_response(_clean_device_tier):
    rc = _device_rc(speakers={"Bravo": "voice-b"})
    tq = Queue()
    proc = _make_processor(text_output_queue=tq)
    out = list(proc.process(_chunk(tools=[], runtime_config=rc, text="Okay. [Br")))
    out += list(proc.process(_chunk(tools=[], runtime_config=rc, text="avo] Go! [Brav")))
    out += list(proc.process(lm_output_processor.EndOfResponse(turn_id="turn-1", turn_revision=0,
                                                               cancel_generation=None, error=None)))
    spoken = [(o.text, o.speaker) for o in _spoken_inputs(out)]
    # A held opener that never closed was not a tag: its words are spoken, the bracket never.
    assert spoken == [("Okay.", None), ("Go!", "Bravo"), ("Brav", "Bravo")]
    assert isinstance(out[-1], lm_output_processor.EndOfResponse)
    texts = []
    while not tq.empty():
        texts.append(getattr(tq.get_nowait(), "text", ""))
    assert all("[" not in t and "]" not in t for t in texts)


def test_device_turn_without_speakers_uses_device_voice_and_leaves_brackets_alone(_clean_device_tier):
    rc = _device_rc(voice="voice-a")
    proc = _make_processor()
    out = _spoken_inputs(list(proc.process(_chunk(tools=[], runtime_config=rc, text="Hello [there]."))))
    assert [(o.text, o.voice, o.speaker, o.speaker_cue) for o in out] == [("Hello [there].", "voice-a", None, False)]


def test_shared_turn_is_unchanged_by_the_device_tier(_clean_device_tier):
    _device_rc(speakers={"Bravo": "voice-b"})  # another device has speakers; this turn is shared
    shared = _SharedRC()
    tq = Queue()
    proc = _make_processor(text_output_queue=tq)
    out = _spoken_inputs(list(proc.process(_chunk(tools=[], runtime_config=shared, text="[Bravo] hi."))))
    assert [(o.text, o.voice, o.speaker, o.speaker_cue) for o in out] == [("[Bravo] hi.", None, None, False)]
    assert tq.get_nowait().text == "[Bravo] hi."


def test_speaker_tracker_is_keyed_by_turn_revision(_clean_device_tier):
    # A revised turn (same turn_id, new revision) is a new reply: a tag held open by the
    # superseded revision must not glue onto it.
    rc = _device_rc(speakers={"Bravo": "voice-b"})
    proc = _make_processor()
    list(proc.process(_chunk(tools=[], runtime_config=rc, text="Hi. [Bra", turn_revision=0)))
    out = _spoken_inputs(list(proc.process(_chunk(tools=[], runtime_config=rc, text="[Bravo] Go.", turn_revision=1))))
    assert [(o.text, o.speaker, o.speaker_cue) for o in out] == [("Go.", "Bravo", True)]


def test_clearing_the_device_persona_mid_reply_keeps_stripping_tags(_clean_device_tier):
    rc = _device_rc(speakers={"Bravo": "voice-b"})
    tq = Queue()
    proc = _make_processor(text_output_queue=tq)
    list(proc.process(_chunk(tools=[], runtime_config=rc, text="[Bravo] One.")))
    _dp.set_entry("device-aaaa", None)  # the owner clears the persona while the reply streams
    out = _spoken_inputs(list(proc.process(_chunk(tools=[], runtime_config=rc, text="[Bravo] Two."))))
    assert [(o.text, o.speaker, o.voice) for o in out] == [("Two.", "Bravo", "voice-b")]
    texts = []
    while not tq.empty():
        texts.append(tq.get_nowait().text)
    assert all("[" not in t for t in texts)


def test_promise_followup_nudge_offers_an_honest_way_out():
    """G9 2026-12-15 00:13-00:17: the old nudge ("deliver what you just said") made the model repeat the
    promise when no tool fit (a mangled agent name); it must be allowed to say it did not do it and ask."""
    prompts = Queue()
    proc = _make_processor(text_prompt_queue=prompts)
    rc = _FakeRuntimeConfig()
    chunk = _chunk(tools=[], runtime_config=rc, text="I'm on it, I will make sure that probe file gets into place.")
    chunk.cancel_generation = None
    list(proc.process(chunk))
    list(proc.process(lm_output_processor.EndOfResponse(
        turn_id="turn-1", turn_revision=0, cancel_generation=None, error=None
    )))
    nudge = prompts.get_nowait().runtime_config.chat.to_transformers_chat()[-1]["content"]
    assert "Do it now" in nudge
    assert "have not done it" in nudge and "ask what they meant" in nudge
    assert "do not promise it again" in nudge.casefold()
