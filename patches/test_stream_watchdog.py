"""Unit tests for the stream watchdog + client-side token cap added to
``chat_completions_language_model.py``.

Run from repo root: python3 -m pytest patches/test_stream_watchdog.py -v

The real ``speech_to_speech`` package is not installed in this repo, so the
handful of symbols the module under test imports from it are stubbed into
``sys.modules`` before the import below -- same hermetic pattern as
``test_brain_control.py`` / ``test_parrot_lane.py``. ``speech_to_speech.think_filter``
is aliased to the REAL ``patches.think_filter`` module (not a stub) since
``_iter_stream_events`` uses it for real filtering work that these tests
exercise. ``openai`` and ``httpx`` are real, installed third-party packages
and are imported unstubbed.

``_iter_stream_events`` and ``_request`` are driven directly on a bare
instance built via ``object.__new__`` (no ``__init__``/base-class
construction), with only the attributes each method touches set by hand --
this still runs the real, unbound methods (including their calls to
``self._tool_calls_from_accum``, resolved via the class), not a
reimplementation of them.
"""

from __future__ import annotations

import sys
import types

import pytest

# ── Stub the speech_to_speech surface chat_completions_language_model.py imports ──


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

    class _KwObj:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class AssistantMessage(_KwObj):
        pass

    class TextDelta(_KwObj):
        pass

    class ToolCall(_KwObj):
        pass

    class Usage(_KwObj):
        pass

    class ProviderEvent:
        pass

    class _StubBase:
        """The slice of BaseOpenAICompatibleHandler the barge-in code leans on:
        the stale check (same body as upstream's) and two generator seams."""

        def _generation_is_stale(self, gen):
            scope = getattr(self, "cancel_scope", None)
            return gen is not None and scope is not None and scope.is_stale(gen)

        def _generate(self, active_chat, original_chat, turn, optional_kwargs):
            self.gen_seen_by_base = self._turn_gen
            return iter(())

        def _consume_streaming(self, events, state, turn):
            yield from events

        def _consume_nonstreaming(self, events, state, turn):
            yield from events

    mod("speech_to_speech")
    mod("speech_to_speech.LLM")
    mod(
        "speech_to_speech.LLM.base_openai_compatible_language_model",
        AssistantMessage=AssistantMessage,
        BaseOpenAICompatibleHandler=_StubBase,
        ProviderEvent=ProviderEvent,
        TextDelta=TextDelta,
        ToolCall=ToolCall,
        Usage=Usage,
    )
    mod("speech_to_speech.LLM.chat", Chat=object)
    mod("speech_to_speech.LLM.compaction_prompt", CompactGenerateFn=object)
    # Aliased to the REAL modules (not stubbed), same pattern as
    # test_phone_context.py / test_brain_control.py: these are shared
    # sys.modules entries across test files in the same pytest run, so
    # overwriting an attribute here would corrupt another file's module.
    from patches import phone_context as real_phone_context
    from patches import think_filter as real_think_filter
    from patches import voice_rules as real_voice_rules
    from patches import voice_affect as real_voice_affect

    sys.modules["speech_to_speech.phone_context"] = real_phone_context
    sys.modules["speech_to_speech.think_filter"] = real_think_filter
    sys.modules["speech_to_speech.voice_affect"] = real_voice_affect
    mod("speech_to_speech.utils")
    mod(
        "speech_to_speech.utils.utils",
        _generate_id=lambda prefix: f"{prefix}_1",
        is_out_of_band=lambda response: bool(getattr(response, "out_of_band", False)),
    )
    sys.modules["speech_to_speech.voice_rules"] = real_voice_rules


_install_stubs()

from datetime import datetime  # noqa: E402

import httpx  # noqa: E402

from patches import chat_completions_language_model as ccm  # noqa: E402
from patches.chat_completions_language_model import (  # noqa: E402
    ChatCompletionsApiModelHandler,
    _parse_max_tokens,
    _parse_stream_max_s,
)


def _make_handler(**attrs):
    """A bare instance of the real handler class, skipping __init__/base
    construction, with only the attributes the method under test touches."""
    obj = object.__new__(ChatCompletionsApiModelHandler)
    obj.compactor = None  # setup() always sets it; bare instances skip setup()
    for k, v in attrs.items():
        setattr(obj, k, v)
    return obj


def _fake_chunk(text=None):
    if text is None:
        return types.SimpleNamespace(usage=None, choices=[])
    delta = types.SimpleNamespace(content=text, tool_calls=None)
    choice = types.SimpleNamespace(delta=delta)
    return types.SimpleNamespace(usage=None, choices=[choice])


def test_serialize_appends_memory_after_persona_and_observes_user_utterance():
    seen = []

    class _Chat:
        def to_transformers_chat(self):
            return [
                {"role": "system", "content": "Resolved persona."},
                {"role": "user", "content": "I love the Mets."},
            ]

    handler = _make_handler(
        memory_prompt_provider=lambda utterance: f"Memory for owner. Query: {utterance}",
        memory_turn_observer=seen.append,
    )
    messages = handler._serialize(_Chat())
    system = next(message["content"] for message in messages if message["role"] == "system")
    assert system.index("Resolved persona.") < system.index("Memory for owner.")
    assert "Query: I love the Mets." in system
    assert seen == ["I love the Mets."]


def test_memory_notes_do_not_change_system_prefix_when_retrieved_facts_change():
    class Chat:
        def __init__(self, utterance): self.utterance = utterance
        def to_transformers_chat(self):
            return [{"role": "user", "content": self.utterance}]

    handler = _make_handler(memory_prompt_provider=lambda query: {
        "core": "Stable owner memory.", "notes": f"Possibly relevant: {query}"})
    first = handler._serialize(Chat("Knicks"))
    second = handler._serialize(Chat("weather"))
    first_system = next(m["content"] for m in first if m["role"] == "system")
    second_system = next(m["content"] for m in second if m["role"] == "system")
    assert first_system == second_system
    assert "Stable owner memory." in first_system
    assert any("Knicks" in m.get("content", "") for m in first)
    assert any("weather" in m.get("content", "") for m in second)
    assert next(i for i, m in enumerate(first) if "Knicks" in m.get("content", "")) < next(
        i for i, m in enumerate(first) if m.get("role") == "user")


def test_memory_announcement_survives_tool_round_serializations():
    class Chat:
        def __init__(self, messages): self.messages = messages
        def to_transformers_chat(self): return list(self.messages)

    handler = _make_handler(memory_prompt_provider=lambda _: {
        "core": "Stable owner memory.", "notes": "You saved these since you last spoke: Mets."})
    user = {"role": "user", "content": "What about my team?"}
    first = handler._serialize(Chat([user]))
    tool_round = handler._serialize(Chat([user, {"role": "assistant", "tool_calls": [{"id": "x"}]},
                                         {"role": "tool", "tool_call_id": "x", "content": "done"}]))
    assert any("You saved these" in m.get("content", "") for m in first)
    assert any("You saved these" in m.get("content", "") for m in tool_round)
    fallback, _ = ccm._fallback_memory_safe_input(
        first, {}, True, handler._last_memory_prompt, handler._last_memory_notes)
    assert any("You saved these" in m.get("content", "") for m in fallback)


def test_device_line_is_before_user_and_never_reaches_memory_observer():
    seen = []

    class Chat:
        def to_transformers_chat(self):
            return [{"role": "system", "content": "Persona."},
                    {"role": "user", "content": "What can you see?"}]

    handler = _make_handler(
        memory_prompt_provider=lambda _utterance: "",
        memory_turn_observer=seen.append,
        device_line_provider=lambda: "You're talking through Sample, a small wearable: no camera.",
    )
    messages = handler._serialize(Chat())
    line_index = next(i for i, m in enumerate(messages) if "talking through Sample" in m.get("content", ""))
    user_index = next(i for i, m in enumerate(messages) if m.get("role") == "user")
    assert line_index < user_index
    assert seen == ["What can you see?"]
    assert all("talking through Sample" not in item for item in seen)


def test_cloud_fallback_strips_only_device_context_word():
    line = "You're talking through Sample, a small wearable: small screen, no camera, at home. Keep answers short."
    messages = [{"role": "system", "content": f"Persona.\n\n{line}"}, {"role": "user", "content": "Hi"}]
    cloud, _ = ccm._fallback_memory_safe_input(messages, {}, False, "", "", line)
    assert "at home" not in cloud[0]["content"]
    assert "talking through Sample" in cloud[0]["content"]


def test_line_only_keeps_full_tool_list_but_execution_gate_remains(monkeypatch):
    from patches import client_hello

    handler = _make_handler(tool_filter=lambda name: name != "look")
    monkeypatch.setenv("VOICE_DEVICE_TOOLS", "line-only")
    tools = [{"type": "function", "function": {"name": "look"}},
             {"type": "function", "function": {"name": "set_mood"}}]
    assert [x["function"]["name"] for x in handler._build_optional_kwargs(tools, None)["tools"]] == ["look", "set_mood"]
    client_hello.reset_for_tests()


def test_hello_tool_filter_hides_capabilities_and_preserves_old_client_list(monkeypatch):
    from patches import client_hello, voice_tools

    monkeypatch.setitem(voice_tools._DROPIN_REQUIRES, "look", ("camera",))
    handler = _make_handler(tool_filter=lambda name: client_hello.tool_allowed(
        name, voice_tools.requirements_for(name)))
    tools = [{"type": "function", "name": name} for name in ("make_picture", "look", "set_mood", "web_search")]
    old_client = handler._build_optional_kwargs(tools, None)["tools"]
    assert len(old_client) == 4
    client_hello.update(1, {"type": "client_hello", "v": 1, "device_id": "screen1", "name": "Voice only",
                            "kind": "wearable", "screen": None, "images": False, "camera": "none"})
    client_hello.note_ptt(1, "down")
    names = [tool["function"]["name"] for tool in handler._build_optional_kwargs(tools, None)["tools"]]
    assert names == ["web_search"]
    client_hello.reset_for_tests()
    client_hello.update(1, {"type": "client_hello", "v": 1, "device_id": "device1", "name": "Screenless",
                            "kind": "wearable", "screen": None, "images": False, "camera": "none"})
    client_hello.note_ptt(1, "down")
    assert not client_hello.tool_allowed("look", ("camera",))
    client_hello.reset_for_tests()


def test_cloud_fallback_drops_local_memory_prompt_and_tools():
    block = "Persistent memory about the owner."
    messages = [
        {"role": "system", "content": f"Persona.\n\n{block}\nRules."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "mem-1", "type": "function", "function": {"name": "remember", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "mem-1", "content": "Saved: owner likes Mets"},
        {"role": "assistant", "content": "Got it, I'll remember you like the Mets."},
        {"role": "user", "content": "What should we watch?"},
    ]
    kwargs = {"tools": [
        {"type": "function", "function": {"name": "remember"}},
        {"type": "function", "function": {"name": "web_search"}},
    ]}
    clean_messages, clean_kwargs = ccm._fallback_memory_safe_input(messages, kwargs, False, block)
    assert block not in clean_messages[0]["content"]
    assert [tool["function"]["name"] for tool in clean_kwargs["tools"]] == ["web_search"]
    assert len(clean_messages) == 2
    assert clean_messages[-1]["role"] == "user"
    local_messages, local_kwargs = ccm._fallback_memory_safe_input(messages, kwargs, True, block)
    assert local_messages is messages
    assert local_kwargs is kwargs


class _FakeCompletions:
    def __init__(self):
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return "fake-response"


class _FakeClient:
    def __init__(self):
        self.chat = types.SimpleNamespace(completions=_FakeCompletions())


# ── VOICE_STREAM_MAX_S parsing ──────────────────────────────────────────────


def test_stream_max_s_default_when_unset(monkeypatch):
    monkeypatch.delenv("VOICE_STREAM_MAX_S", raising=False)
    assert _parse_stream_max_s() == 120.0


def test_stream_max_s_off_disables(monkeypatch):
    monkeypatch.setenv("VOICE_STREAM_MAX_S", "off")
    assert _parse_stream_max_s() is None


def test_stream_max_s_off_case_insensitive(monkeypatch):
    monkeypatch.setenv("VOICE_STREAM_MAX_S", "OFF")
    assert _parse_stream_max_s() is None


def test_stream_max_s_zero_disables(monkeypatch):
    monkeypatch.setenv("VOICE_STREAM_MAX_S", "0")
    assert _parse_stream_max_s() is None


def test_stream_max_s_negative_disables(monkeypatch):
    monkeypatch.setenv("VOICE_STREAM_MAX_S", "-5")
    assert _parse_stream_max_s() is None


def test_stream_max_s_malformed_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("VOICE_STREAM_MAX_S", "not-a-number")
    assert _parse_stream_max_s() == 120.0


def test_stream_max_s_blank_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("VOICE_STREAM_MAX_S", "   ")
    assert _parse_stream_max_s() == 120.0


def test_stream_max_s_custom_value(monkeypatch):
    monkeypatch.setenv("VOICE_STREAM_MAX_S", "45.5")
    assert _parse_stream_max_s() == 45.5


# ── VOICE_MAX_TOKENS parsing ────────────────────────────────────────────────


def test_max_tokens_default_when_unset(monkeypatch):
    monkeypatch.delenv("VOICE_MAX_TOKENS", raising=False)
    assert _parse_max_tokens() == 1024


def test_max_tokens_off_disables(monkeypatch):
    monkeypatch.setenv("VOICE_MAX_TOKENS", "off")
    assert _parse_max_tokens() is None


def test_max_tokens_off_case_insensitive(monkeypatch):
    monkeypatch.setenv("VOICE_MAX_TOKENS", "Off")
    assert _parse_max_tokens() is None


def test_max_tokens_zero_disables(monkeypatch):
    monkeypatch.setenv("VOICE_MAX_TOKENS", "0")
    assert _parse_max_tokens() is None


def test_max_tokens_negative_disables(monkeypatch):
    monkeypatch.setenv("VOICE_MAX_TOKENS", "-1")
    assert _parse_max_tokens() is None


def test_max_tokens_malformed_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("VOICE_MAX_TOKENS", "lots")
    assert _parse_max_tokens() == 1024


def test_max_tokens_blank_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("VOICE_MAX_TOKENS", "")
    assert _parse_max_tokens() == 1024


def test_max_tokens_custom_value(monkeypatch):
    monkeypatch.setenv("VOICE_MAX_TOKENS", "256")
    assert _parse_max_tokens() == 256


# ── _iter_stream_events: total-duration watchdog ────────────────────────────


def test_watchdog_raises_readtimeout_once_deadline_exceeded(monkeypatch):
    monkeypatch.setenv("VOICE_STREAM_MAX_S", "60")
    # First call computes the deadline (1000 + 60 = 1060); the next two
    # per-chunk checks (1001, 1002) stay under it; the third (1200) is well
    # past it and must trip the watchdog on that chunk's arrival.
    times = iter([1000.0, 1001.0, 1002.0, 1200.0])
    monkeypatch.setattr(ccm.time, "monotonic", lambda: next(times))

    handler = _make_handler()
    chunks = [_fake_chunk("a"), _fake_chunk("b"), _fake_chunk("c")]

    with pytest.raises(httpx.ReadTimeout, match="60s total-duration watchdog"):
        list(handler._iter_stream_events(iter(chunks)))


def test_watchdog_does_not_raise_under_limit(monkeypatch):
    monkeypatch.setenv("VOICE_STREAM_MAX_S", "60")
    # Deadline = 1000 + 60 = 1060; every subsequent check stays under it.
    times = iter([1000.0, 1001.0, 1002.0, 1003.0])
    monkeypatch.setattr(ccm.time, "monotonic", lambda: next(times))

    handler = _make_handler()
    chunks = [_fake_chunk("hello "), _fake_chunk("world")]

    events = list(handler._iter_stream_events(iter(chunks)))

    text_deltas = [e for e in events if type(e).__name__ == "TextDelta"]
    assert "".join(e.text for e in text_deltas) == "hello world"


def test_watchdog_disabled_never_raises(monkeypatch):
    monkeypatch.setenv("VOICE_STREAM_MAX_S", "off")
    # Wildly increasing times would trip an enabled watchdog immediately;
    # disabled, the deadline is None and the check is skipped outright.
    times = iter([1000.0, 5000.0, 9000.0, 50000.0])
    monkeypatch.setattr(ccm.time, "monotonic", lambda: next(times))

    handler = _make_handler()
    chunks = [_fake_chunk("still "), _fake_chunk("here")]

    events = list(handler._iter_stream_events(iter(chunks)))

    text_deltas = [e for e in events if type(e).__name__ == "TextDelta"]
    assert "".join(e.text for e in text_deltas) == "still here"


# ── _request: client-side token cap ─────────────────────────────────────────


def _handler_for_request(stream=False):
    return _make_handler(
        stream=stream,
        client=_FakeClient(),
        model_name="test-model",
        _extra_body={},
        request_timeout=30,
    )


def test_request_passes_max_tokens_when_enabled_default(monkeypatch):
    monkeypatch.delenv("VOICE_MAX_TOKENS", raising=False)
    handler = _handler_for_request()

    handler._request([{"role": "user", "content": "hi"}], {})

    kwargs = handler.client.chat.completions.calls[0]
    assert kwargs["max_tokens"] == 1024


def test_request_passes_max_tokens_when_enabled_custom(monkeypatch):
    monkeypatch.setenv("VOICE_MAX_TOKENS", "256")
    handler = _handler_for_request()

    handler._request([{"role": "user", "content": "hi"}], {})

    kwargs = handler.client.chat.completions.calls[0]
    assert kwargs["max_tokens"] == 256


def test_request_omits_max_tokens_when_disabled(monkeypatch):
    monkeypatch.setenv("VOICE_MAX_TOKENS", "off")
    handler = _handler_for_request()

    handler._request([{"role": "user", "content": "hi"}], {})

    kwargs = handler.client.chat.completions.calls[0]
    assert "max_tokens" not in kwargs


def test_request_streaming_still_gets_max_tokens_and_stream_options(monkeypatch):
    monkeypatch.setenv("VOICE_MAX_TOKENS", "512")
    handler = _handler_for_request(stream=True)

    handler._request([{"role": "user", "content": "hi"}], {})

    kwargs = handler.client.chat.completions.calls[0]
    assert kwargs["max_tokens"] == 512
    assert kwargs["stream_options"] == {"include_usage": True}


# ── barge-in cancel (websocket mode): stop reading, remember what was said ──


class _Scope:
    """CancelScope's contract here: is_stale(gen) is `gen != current generation`."""

    def __init__(self, generation=1):
        self.generation = generation

    def is_stale(self, gen):
        return gen != self.generation

    def cancel(self):
        self.generation += 1


class _FakeChat:
    SOFT_LIMIT = 3

    def __init__(self):
        self.items = []
        self.trim_compactors = []

    def add_item(self, item):
        self.items.append(item)

    def trim_if_needed(self, compactor=None):
        self.trim_compactors.append(compactor)
        del self.items[: max(0, len(self.items) - self.SOFT_LIMIT)]


def _turn(chat, gen=1, out_of_band=False):
    return types.SimpleNamespace(
        gen=gen,
        response=types.SimpleNamespace(out_of_band=out_of_band),
        runtime_config=types.SimpleNamespace(chat=chat),
    )


def test_stream_stops_reading_the_moment_the_generation_is_stale():
    scope = _Scope(generation=1)
    handler = _make_handler(cancel_scope=scope, _turn_gen=1)
    consumed = []

    def stream():
        for i in range(100):
            consumed.append(i)
            if i == 2:
                scope.cancel()  # the user barges in while the model is mid-reply
            yield _fake_chunk("word ")

    events = list(handler._iter_stream_events(stream()))

    assert consumed == [0, 1, 2]  # the chunk that arrived with the cancel is the last one read
    assert not any(isinstance(e, ccm.AssistantMessage) for e in events)  # no end-of-stream write-back


def test_stream_stops_even_when_no_event_would_be_yielded():
    """A trickle of empty-delta chunks never reaches the base class's per-event stale check."""
    scope = _Scope(generation=2)
    handler = _make_handler(cancel_scope=scope, _turn_gen=1)  # this turn started under generation 1
    consumed = []

    def trickle():
        for i in range(1000):
            consumed.append(i)
            yield _fake_chunk(None)

    assert list(handler._iter_stream_events(trickle())) == []
    assert consumed == [0]


def test_stream_runs_to_the_end_when_nothing_cancelled():
    handler = _make_handler(cancel_scope=_Scope(generation=1), _turn_gen=1)

    events = list(handler._iter_stream_events(iter([_fake_chunk("hello "), _fake_chunk("there")])))

    assert any(isinstance(e, ccm.AssistantMessage) for e in events)


def test_stream_ignores_cancel_state_without_a_scope():
    """VOICE_BARGE_CANCEL=off: no scope wired, so a stale-looking generation changes nothing."""
    handler = _make_handler(cancel_scope=None, _turn_gen=0)

    events = list(handler._iter_stream_events(iter([_fake_chunk("hello "), _fake_chunk("there")])))

    assert any(isinstance(e, ccm.AssistantMessage) for e in events)


def test_generate_hands_the_turn_generation_to_the_stream_reader():
    handler = _make_handler(cancel_scope=_Scope())

    list(handler._generate(None, None, _turn(_FakeChat(), gen=7), {}))

    assert handler.gen_seen_by_base == 7


def test_cancelled_reply_text_so_far_goes_into_history():
    scope = _Scope(generation=2)  # cancelled: the turn began under generation 1
    handler = _make_handler(cancel_scope=scope)
    chat = _FakeChat()
    state = types.SimpleNamespace(clean_text="  Once upon a time there was a dragon who ")

    list(handler._consume_streaming(iter(()), state, _turn(chat, gen=1)))

    assert len(chat.items) == 1
    item = chat.items[0]
    assert item.role == "assistant"
    assert item.content[0].text == "Once upon a time there was a dragon who"


def test_history_note_is_written_even_if_the_consumer_abandons_the_stream():
    scope = _Scope(generation=2)
    handler = _make_handler(cancel_scope=scope)
    chat = _FakeChat()
    state = types.SimpleNamespace(clean_text="partial answer")

    gen = handler._consume_streaming(iter([1, 2, 3]), state, _turn(chat, gen=1))
    next(gen)
    gen.close()

    assert [i.content[0].text for i in chat.items] == ["partial answer"]


def test_finished_reply_is_not_recorded_by_the_cancel_path():
    handler = _make_handler(cancel_scope=_Scope(generation=1))
    chat = _FakeChat()

    list(handler._consume_streaming(iter(()), types.SimpleNamespace(clean_text="all of it"), _turn(chat, gen=1)))

    assert chat.items == []  # the base class writes completed replies back itself


def test_cancelled_reply_with_no_text_or_out_of_band_leaves_history_alone():
    handler = _make_handler(cancel_scope=_Scope(generation=2))
    chat = _FakeChat()

    list(handler._consume_streaming(iter(()), types.SimpleNamespace(clean_text="   "), _turn(chat, gen=1)))
    list(handler._consume_streaming(iter(()), types.SimpleNamespace(clean_text="words"), _turn(chat, gen=1, out_of_band=True)))

    assert chat.items == []


def test_no_scope_means_history_is_never_touched():
    handler = _make_handler(cancel_scope=None)
    chat = _FakeChat()

    list(handler._consume_streaming(iter(()), types.SimpleNamespace(clean_text="words"), _turn(chat, gen=0)))

    assert chat.items == []


def test_cancelled_reply_write_trims_history_over_the_soft_limit():
    """Chat.add_item leaves the soft size limit to the caller, as the base write-back does."""
    marker = object()
    handler = _make_handler(cancel_scope=_Scope(generation=2), compactor=marker)
    chat = _FakeChat()
    chat.items = ["u1", "a1", "u2"]  # at the limit before the write
    state = types.SimpleNamespace(clean_text="the cancelled reply")

    list(handler._consume_streaming(iter(()), state, _turn(chat, gen=1)))

    assert len(chat.items) == _FakeChat.SOFT_LIMIT  # 4 after the write, trimmed back
    assert chat.items[-1].content[0].text == "the cancelled reply"
    assert chat.trim_compactors == [marker]


# ── _serialize: the date anchor reaches the outgoing request ───────────────


class _ClockedDatetime(datetime):
    current = datetime(2026, 10, 24, 9, 0)

    @classmethod
    def now(cls, tz=None):
        return cls.current


class _SerializeChat:
    def to_transformers_chat(self):
        return [{"role": "system", "content": "Persona."}, {"role": "user", "content": "what year is it"}]


def test_serialize_puts_date_line_in_the_outgoing_system_message(monkeypatch):
    from patches import voice_rules

    monkeypatch.setattr(voice_rules, "datetime", _ClockedDatetime)
    # `enabled` is bound at def time: patch the default, not the DATE_ANCHOR global.
    monkeypatch.setattr(voice_rules.apply_date_anchor, "__defaults__", (None, True))
    handler = _handler_for_request()

    api_input = handler._serialize(_SerializeChat())
    handler._request(api_input, {})

    sent = handler.client.chat.completions.calls[0]["messages"]
    assert sent[0]["role"] == "system"
    assert sent[0]["content"].startswith("Persona.")
    assert "Today's date is Saturday, October 24, 2026." in sent[0]["content"]
    assert voice_rules.DEFAULT_RULES in sent[0]["content"]


def test_serialize_recomputes_the_date_every_request(monkeypatch):
    from patches import voice_rules

    monkeypatch.setattr(voice_rules, "datetime", _ClockedDatetime)
    monkeypatch.setattr(voice_rules.apply_date_anchor, "__defaults__", (None, True))
    handler = _handler_for_request()
    chat = _SerializeChat()

    monkeypatch.setattr(_ClockedDatetime, "current", datetime(2026, 10, 24, 23, 59))
    first = handler._serialize(chat)[0]["content"]
    monkeypatch.setattr(_ClockedDatetime, "current", datetime(2026, 10, 25, 0, 1))
    second = handler._serialize(chat)[0]["content"]

    assert "Saturday, October 24, 2026" in first
    assert "Sunday, October 25, 2026" in second
    assert "October 24" not in second


def test_memory_observer_gets_previous_assistant_reply_as_context():
    """S38 §2.1(b): a two-argument observer also receives the reply before the owner's turn."""
    seen = []

    class Chat:
        def to_transformers_chat(self):
            return [{"role": "system", "content": "Persona."},
                    {"role": "user", "content": "Find a hotel."},
                    {"role": "assistant", "content": "The Lakeside Inn is two miles north."},
                    {"role": "user", "content": "I'm staying at that hotel right now."}]

    handler = _make_handler(memory_prompt_provider=lambda _u: "",
                            memory_turn_observer=lambda utterance, prev_reply: seen.append((utterance, prev_reply)))
    handler._serialize(Chat())
    assert seen == [("I'm staying at that hotel right now.", "The Lakeside Inn is two miles north.")]


# ── verbosity lever: one per-turn system line (device tier or global) ────
# (docs/plans/device-persona-tier_spec.md §2, maintainer notes, not in the public export)

from patches import device_persona as _dp  # noqa: E402


class _VChat:
    def __init__(self, size=10):
        self.size = size

    def reset(self):
        pass

    def to_transformers_chat(self):
        return [{"role": "system", "content": "Persona."}, {"role": "user", "content": "Tell me about volcanoes."}]


class _VSession:
    instructions = "Persona."

    def model_copy(self, update=None):
        s = _VSession()
        s.instructions = (update or {}).get("instructions", self.instructions)
        return s


class _VRC:
    def __init__(self, chat=None, session=None):
        self.chat = chat or _VChat()
        self.session = session or _VSession()

    def model_copy(self, update=None):
        return _VRC(update.get("chat", self.chat), update.get("session", self.session))


def _lines(messages, line):
    return [i for i, m in enumerate(messages) if m.get("content") == line]


def test_shared_turn_with_global_verbosity_unset_gets_no_line():
    _dp.reset_for_tests()
    shared = _VRC()
    handler = _make_handler(_turn_runtime_config=shared)
    messages = handler._serialize(shared.chat)
    for level in _dp.VERBOSITY_LEVELS:
        assert not _lines(messages, _dp.verbosity_line(level))


def test_device_turn_gets_its_verbosity_line_right_before_the_user_message():
    _dp.reset_for_tests()
    _dp.set_global_verbosity("short")
    _dp.set_entry("device-aaaa", {"text": "Keeper.", "voice": "", "verbosity": "unhinged", "speakers": {}})
    rc = _dp.runtime_config_for_turn(_VRC(), {"device_id": "device-aaaa"})
    handler = _make_handler(_turn_runtime_config=rc)
    messages = handler._serialize(rc.chat)
    at = _lines(messages, _dp.verbosity_line("unhinged"))
    user = max(i for i, m in enumerate(messages) if m.get("role") == "user")
    assert at and at[0] < user and messages[at[0]]["role"] == "system"
    assert not _lines(messages, _dp.verbosity_line("short"))
    _dp.reset_for_tests()


def test_shared_turn_gets_the_global_line_once_set():
    _dp.reset_for_tests()
    _dp.set_global_verbosity("short")
    shared = _VRC()
    handler = _make_handler(_turn_runtime_config=shared)
    assert len(_lines(handler._serialize(shared.chat), _dp.verbosity_line("short"))) == 1
    _dp.reset_for_tests()


def test_generate_records_the_turn_runtime_config_for_the_serializer():
    rc = _VRC()
    handler = _make_handler(cancel_scope=None)
    turn = types.SimpleNamespace(gen=None, runtime_config=rc, turn_id="t", turn_revision=0)
    list(handler._generate(rc.chat, rc.chat, turn, {}))
    assert handler._turn_runtime_config is rc


# ── skill_reply_observer: the spoken text of each completion reaches a voice mode ──


@pytest.mark.parametrize("method", ["_consume_streaming", "_consume_nonstreaming"])
def test_reply_text_reaches_the_skill_reply_observer_after_either_consume_path(method):
    seen = []
    handler = _make_handler(_fallback_notice=None, skill_reply_observer=seen.append)
    state = types.SimpleNamespace(clean_text="Why did the cat sit on the mat?")
    turn = types.SimpleNamespace(gen=None, response=None, runtime_config=None, turn_id=1, turn_revision=0)
    assert list(getattr(handler, method)(iter(()), state, turn)) == []
    assert seen == ["Why did the cat sit on the mat?"]


def test_a_failing_skill_reply_observer_never_touches_the_turn_and_no_observer_is_fine():
    def boom(text):
        raise RuntimeError("observer broke")

    state = types.SimpleNamespace(clean_text="hello")
    turn = types.SimpleNamespace(gen=None, response=None, runtime_config=None, turn_id=1, turn_revision=0)
    done = []
    handler = _make_handler(_fallback_notice=None, skill_reply_observer=boom,
                            memory_turn_finish_callback=lambda: done.append(1))
    assert list(handler._consume_streaming(iter(("x",)), state, turn)) == ["x"]
    assert done == [1]  # the rest of the turn's cleanup still ran
    plain = _make_handler(_fallback_notice=None)
    assert list(plain._consume_nonstreaming(iter(("y",)), state, turn)) == ["y"]


# ── VOICE_SKILLS_CHECK_REPEAT: a listed voice mode's reply is read whole, checked, redone on a repeat ──


class _ScriptedCompletions:
    """Each create() returns the next scripted stream (a list of chunks); records the messages sent."""

    def __init__(self, drafts):
        self.drafts = list(drafts)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return _ClosableStream(self.drafts.pop(0))


class _ClosableStream:
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    def __iter__(self):
        return iter(self.chunks)

    def close(self):
        self.closed = True


def _tool_chunk():
    fn = types.SimpleNamespace(name="get_weather", arguments="{}")
    tc = types.SimpleNamespace(index=0, id="c1", function=fn)
    delta = types.SimpleNamespace(content=None, tool_calls=[tc])
    return types.SimpleNamespace(usage=None, choices=[types.SimpleNamespace(delta=delta)])


def _draft(*pieces):
    return [_fake_chunk(p) for p in pieces]


def _repeat_handler(drafts, check, mode="roast"):
    comp = _ScriptedCompletions(drafts)
    handler = _make_handler(
        stream=True, client=types.SimpleNamespace(chat=types.SimpleNamespace(completions=comp)),
        model_name="m", _extra_body={}, request_timeout=30,
        skill_repeat_plan=lambda: (mode, check),
    )
    return handler, comp


def _spoken(handler, response):
    return "".join(e.text for e in handler._iter_stream_events(response) if hasattr(e, "text") and type(e).__name__ == "TextDelta")


_OLD = "He looks like he was assembled from leftover parts"


def _check_against_old(draft):
    return (_OLD, 1.0) if _OLD.lower() in draft.lower() else (None, 0.0)


def test_a_repeating_draft_is_redone_with_a_hint_and_only_the_fresh_one_is_spoken(monkeypatch):
    handler, comp = _repeat_handler([
        _draft("Dave? ", _OLD, " and then put on sale."),
        _draft("Dave brings a spreadsheet to a fistfight."),
    ], _check_against_old)
    out = handler._request([{"role": "user", "content": "roast Dave"}], {})
    assert _spoken(handler, out) == "Dave brings a spreadsheet to a fistfight."
    assert len(comp.calls) == 2
    hint = comp.calls[1]["messages"][-1]
    assert hint["role"] == "user"
    assert hint["content"] == ("Your draft repeated something you already said: «" + _OLD + "». "
                               "Write a different one with a new angle.")
    assert comp.calls[1]["messages"][:-1] == comp.calls[0]["messages"]


def test_all_three_drafts_repeating_ships_the_one_with_least_overlap():
    scores = iter([0.9, 0.3, 0.6])
    drafts = [_draft("one " + _OLD), _draft("two " + _OLD), _draft("three " + _OLD)]
    handler, comp = _repeat_handler(drafts, lambda d: (_OLD, next(scores)))
    out = handler._request([{"role": "user", "content": "x"}], {})
    assert _spoken(handler, out) == "two " + _OLD
    assert len(comp.calls) == 3  # first try + 2 retries, no more


def test_a_clean_first_draft_is_one_request_and_a_tool_call_is_never_held():
    handler, comp = _repeat_handler([_draft("Fresh words only here.")], _check_against_old)
    assert _spoken(handler, handler._request([], {})) == "Fresh words only here."
    assert len(comp.calls) == 1
    asked = []
    handler, comp = _repeat_handler([_draft(_OLD) + [_tool_chunk()]], lambda d: asked.append(d) or (_OLD, 1.0))
    out = handler._request([], {})
    assert asked == [] and len(comp.calls) == 1
    kinds = [type(e).__name__ for e in handler._iter_stream_events(out)]
    assert "ToolCall" in kinds


def test_an_error_in_the_check_ships_the_draft_as_it_is():
    def boom(draft):
        raise RuntimeError("check broke")

    handler, comp = _repeat_handler([_draft("Some draft text here.")], boom)
    assert _spoken(handler, handler._request([], {})) == "Some draft text here."
    # a failing retry request ships the repeating draft rather than losing the turn
    handler, comp = _repeat_handler([_draft(_OLD)], _check_against_old)  # second create() has nothing scripted
    assert _spoken(handler, handler._request([], {})) == _OLD


def test_no_plan_means_streaming_untouched_and_the_stream_object_itself_is_returned():
    handler, comp = _repeat_handler([_draft("x")], _check_against_old)
    handler.skill_repeat_plan = lambda: None
    out = handler._request([], {})
    assert isinstance(out, _ClosableStream) and not out.closed  # not read, not wrapped
    handler.skill_repeat_plan = lambda: 1 / 0  # a broken plan: stream as usual
    handler.client.chat.completions.drafts.append(_draft("y"))
    assert isinstance(handler._request([], {}), _ClosableStream)


def test_the_hold_obeys_the_stream_watchdog(monkeypatch):
    monkeypatch.setenv("VOICE_STREAM_MAX_S", "5")
    ticks = []
    monkeypatch.setattr(ccm.time, "monotonic", lambda: 0.0 if len(ticks) < 2 and not ticks.append(1) else 100.0)
    handler, comp = _repeat_handler([_draft("a draft", " goes on"), _draft("never")], _check_against_old)
    with pytest.raises(httpx.ReadTimeout):  # first draft past the deadline: the same ReadTimeout path as streaming
        handler._request([], {})


def test_one_info_line_per_held_turn(caplog):
    import logging
    caplog.set_level(logging.INFO, logger=ccm.logger.name)
    handler, comp = _repeat_handler([_draft(_OLD), _draft("Fresh enough words here.")], _check_against_old)
    handler._request([], {})
    lines = [r.getMessage() for r in caplog.records if "held reply" in r.getMessage()]
    assert len(lines) == 1
    assert lines[0].startswith("voice mode roast: held reply, drafts=2 repeat=yes ms=")


def test_after_a_server_catch_the_outgoing_request_has_no_make_picture_tool(tmp_path, monkeypatch):
    """Real path: BrainControl's catch runs and marks make_picture, then the handler builds the request.
    The model must not be offered the tool on that turn (it spoke its own false promise, live 2026-12-14 23:08)."""
    import patches.test_brain_control as brain_tests
    from patches import brain_control, voice_tools as vt

    keep = {n: m for n, m in sys.modules.items() if n == "speech_to_speech" or n.startswith("speech_to_speech.")}
    try:
        monkeypatch.setattr(sys.modules["speech_to_speech"], "voice_tools", vt, raising=False)
        monkeypatch.setattr(brain_control, "voice_tools", vt)
        control = brain_tests._make_brain_control(tmp_path)
        control.tools_armed_names = ["make_picture"]
        monkeypatch.setattr(vt, "_ARMED_NAMES", {"make_picture"})
        monkeypatch.setitem(vt._DISPATCH, "make_picture",
                            (lambda idea, kind=None: "«I'm still making your video.»", 1.0,
                             "idea", "an idea", "picture maker", True))
        monkeypatch.setattr(vt, "_SERVER_PICTURE_INTENT_AT", None)
        monkeypatch.setattr(vt, "_USER_UTTERANCES", vt._USER_UTTERANCES)
        tools = [{"type": "function", "function": {"name": "make_picture"}},
                 {"type": "function", "function": {"name": "web_search"}}]
        named = {"type": "function", "function": {"name": "make_picture"}}

        def names_sent(choice=None):
            handler = _handler_for_request()
            kwargs = {"tools": list(tools)}
            if choice is not None:
                kwargs["tool_choice"] = choice
            handler._request([{"role": "user", "content": "hi"}], kwargs)
            sent = handler.client.chat.completions.calls[0]
            return [t["function"]["name"] for t in sent.get("tools", [])], sent.get("tool_choice")

        vt.note_user_utterance("make me a gift of a frog", turn_id="turn_3", turn_revision=0)
        assert names_sent() == (["make_picture", "web_search"], None)  # nothing handled yet
        control._places_prompt("make me a gift of a frog jumping into a pond", turn_key=2)
        assert names_sent() == (["web_search"], None)
        assert names_sent(named) == (["web_search"], "none")
        vt.note_user_utterance("thanks", turn_id="turn_4", turn_revision=0)  # next utterance: offered again
        assert names_sent()[0] == ["make_picture", "web_search"]
    finally:
        for n in [n for n in sys.modules if n == "speech_to_speech" or n.startswith("speech_to_speech.")]:
            sys.modules.pop(n, None)
        sys.modules.update(keep)


def test_only_tool_handled_means_no_tools_key_at_all():
    handler = _handler_for_request()
    from patches import voice_tools as vt

    keep = sys.modules["speech_to_speech"].__dict__.get("voice_tools")
    sys.modules["speech_to_speech"].voice_tools = types.SimpleNamespace(server_handled_tools=lambda: {"make_picture"})
    try:
        handler._request([{"role": "user", "content": "hi"}], {
            "tools": [{"type": "function", "function": {"name": "make_picture"}}], "tool_choice": "auto"})
    finally:
        sys.modules["speech_to_speech"].voice_tools = keep
    sent = handler.client.chat.completions.calls[0]
    assert "tools" not in sent and "tool_choice" not in sent


def test_direct_chunk_opens_the_turn_labels_the_route_and_does_not_restart_it(monkeypatch):
    """Same bookkeeping as parrot_lane.emit_synthetic_reply: route=server survives LMOutputProcessor's chunk."""
    seen = []
    fake = types.SimpleNamespace(on_llm_chunk=lambda s: seen.append(("chunk", s)), set_route=lambda r: seen.append(("route", r)))
    monkeypatch.setitem(sys.modules, "speech_to_speech.turn_stats", types.SimpleNamespace(turn_stats=fake))
    handler = _make_handler()
    first = types.SimpleNamespace(speech_stopped_at_s=12.5, text="a")
    second = types.SimpleNamespace(speech_stopped_at_s=12.5, text="b")
    handler._mark_direct_chunk(first)
    handler._mark_direct_chunk(second)
    assert seen == [("chunk", 12.5), ("route", "server")]
    assert first.speech_stopped_at_s is None and second.speech_stopped_at_s is None


def test_direct_response_has_both_stream_and_non_stream_shapes():
    handler = _make_handler(stream=True)
    chunks = list(handler._direct_response("Okay."))
    assert chunks[0].choices[0].delta.content == "Okay." and chunks[0].usage is None
    handler = _make_handler(stream=False)
    assert handler._direct_response("Okay.").choices[0].message.content == "Okay."
