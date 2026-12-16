# Modified from huggingface/speech-to-speech (Apache-2.0; see LICENSES/Apache-2.0.txt).
# This file has been changed from the upstream original by the Patchbay patch pack.
from __future__ import annotations

import inspect
import json
import logging
import os
import time
import types
from collections.abc import Iterator
from typing import Any, cast

import httpx
import openai
from openai import Stream
from openai.types.chat import (
    ChatCompletionChunk,
    ChatCompletionContentPartImageParam,
    ChatCompletionContentPartParam,
    ChatCompletionContentPartTextParam,
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionToolChoiceOptionParam,
    ChatCompletionToolParam,
)
from openai.types.chat.chat_completion_content_part_image_param import ImageURL
from openai.types.chat.chat_completion_named_tool_choice_param import Function as NamedToolChoiceFunction
from openai.types.realtime.realtime_conversation_item_assistant_message import (
    Content as AssistantContent,
    RealtimeConversationItemAssistantMessage,
)
from openai.types.responses import ResponseFunctionToolCall
from openai.types.shared_params import FunctionDefinition

from speech_to_speech.LLM.base_openai_compatible_language_model import (
    AssistantMessage,
    BaseOpenAICompatibleHandler,
    ProviderEvent,
    TextDelta,
    ToolCall,
    Usage,
)
from speech_to_speech.LLM.chat import Chat
from speech_to_speech.LLM.compaction_prompt import CompactGenerateFn
from speech_to_speech import device_persona
from speech_to_speech.phone_context import apply_ambient
from speech_to_speech.think_filter import ThinkTagFilter
from speech_to_speech.utils.utils import _generate_id, is_out_of_band
from speech_to_speech.voice_affect import apply_affect_rule
from speech_to_speech.voice_rules import apply_date_anchor, apply_system_rules

logger = logging.getLogger(__name__)

# Runaway-generation guards: neither the client nor llama-server otherwise
# bounds how long a stream can run or how many tokens it can emit, and
# httpx's own per-read timeout resets on every byte -- a slow trickle of
# chunks (bare SSE comments or empty-delta chunks every few seconds) defeats
# it indefinitely. These two knobs bound the pathology directly.
_DEFAULT_STREAM_MAX_S = 120.0
_DEFAULT_MAX_TOKENS = 1024


def _parse_stream_max_s() -> float | None:
    """Parse VOICE_STREAM_MAX_S: the max wall-clock duration (seconds) a
    single streamed response may run before the total-duration watchdog
    aborts it. Unset or blank falls back to the default (120.0). The
    special value "0" or "off" (case-insensitive) disables the watchdog
    entirely (returns None), as does any non-positive value. Malformed
    values fall back to the default. Never raises.
    """
    raw = os.environ.get("VOICE_STREAM_MAX_S")
    if raw is None:
        return _DEFAULT_STREAM_MAX_S
    stripped = raw.strip()
    if not stripped:
        return _DEFAULT_STREAM_MAX_S
    if stripped.lower() == "off":
        return None
    try:
        value = float(stripped)
    except ValueError:
        return _DEFAULT_STREAM_MAX_S
    return value if value > 0 else None


def _parse_max_tokens() -> int | None:
    """Parse VOICE_MAX_TOKENS: a client-side cap on completion tokens per
    request, passed through as ``max_tokens``. Unset or blank falls back to
    the default (1024) -- several minutes of spoken audio, far beyond any
    legitimate voice turn, so it cannot collide with the anti-truncation
    invariant in voice_rules.py; it bounds pathological runaway generations,
    not honest answers. The special value "0" or "off" (case-insensitive)
    disables the cap entirely (returns None), as does any non-positive
    integer. Malformed values fall back to the default. Never raises.
    """
    raw = os.environ.get("VOICE_MAX_TOKENS")
    if raw is None:
        return _DEFAULT_MAX_TOKENS
    stripped = raw.strip()
    if not stripped:
        return _DEFAULT_MAX_TOKENS
    if stripped.lower() == "off":
        return None
    try:
        value = int(stripped)
    except ValueError:
        return _DEFAULT_MAX_TOKENS
    return value if value > 0 else None


class _ReplayStream:
    """Chunks already read from a stream, handed back to the stream consumer as if they were arriving."""

    def __init__(self, chunks: list[Any]) -> None:
        self._chunks = chunks

    def __iter__(self) -> Iterator[Any]:
        return iter(self._chunks)

    def close(self) -> None:
        pass


_FAILURE_SENTENCE = "My brain isn't answering right now. Try again in a few minutes."


def _fallback_eligible(exc: BaseException) -> bool:
    """True when a request failed BEFORE any output in a way another brain can
    fix: connection refused / connect error / connect timeout, or an HTTP 5xx
    (a 503 "Loading model" included). Never a 4xx (a bad request fails on any
    brain) and never a read timeout (the brain is up and thinking)."""
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code >= 500
    if isinstance(exc, openai.APITimeoutError):
        return isinstance(exc.__cause__, httpx.ConnectTimeout)
    if isinstance(exc, openai.APIConnectionError):
        return True
    return isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout))


def _to_chat_tools(req_tools: Any) -> list[ChatCompletionToolParam] | None:
    """Convert Responses-API function tools to Chat-Completions tool format.

    Responses tools are flat ``{type:"function", name, description, parameters}``;
    Chat Completions nests them under a ``function`` key. Items already in the
    nested form (or non-function tools) are passed through untouched.
    """
    if not req_tools:
        return None
    chat_tools: list[ChatCompletionToolParam] = []
    for t in req_tools:
        d = t if isinstance(t, dict) else t.model_dump(exclude_none=True)
        if d.get("type") == "function" and "function" not in d:
            fn = FunctionDefinition(name=d["name"])
            if d.get("description") is not None:
                fn["description"] = d["description"]
            if d.get("parameters") is not None:
                fn["parameters"] = d["parameters"]
            chat_tools.append(ChatCompletionToolParam(type="function", function=fn))
        else:
            chat_tools.append(cast("ChatCompletionToolParam", d))
    return chat_tools


def _to_chat_tool_choice(tool_choice: Any) -> ChatCompletionToolChoiceOptionParam:
    """Convert a Responses-API tool_choice to Chat-Completions form.

    The string forms ("auto"/"required"/"none") are identical across both APIs;
    only the forced-function object differs (flat ``name`` vs nested ``function``).
    """
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function" and "name" in tool_choice:
        return ChatCompletionNamedToolChoiceParam(
            type="function", function=NamedToolChoiceFunction(name=tool_choice["name"])
        )
    if tool_choice is not None and not isinstance(tool_choice, (str, dict)):
        d = tool_choice.model_dump(exclude_none=True)
        if d.get("type") == "function" and "name" in d:
            return ChatCompletionNamedToolChoiceParam(type="function", function=NamedToolChoiceFunction(name=d["name"]))
        return cast("ChatCompletionToolChoiceOptionParam", d)
    return cast("ChatCompletionToolChoiceOptionParam", tool_choice)


def _fallback_memory_safe_input(api_input: list[dict[str, Any]], optional_kwargs: dict[str, Any], local: bool,
                               memory_prompt: str, memory_notes: str = "", device_line: str = "",
                               location_note: str = "") -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Remove Patchbay memory prompt/tools before a request reaches a cloud fallback."""
    if local:
        return api_input, optional_kwargs
    memory_names = {"remember", "forget", "recall", "undo_memory"}
    memory_call_ids: set[str] = set()
    messages = []
    skip_memory_followup = False
    for raw in api_input:
        message = dict(raw)
        if message.get("role") == "user":
            skip_memory_followup = False
        if message.get("role") == "assistant" and message.get("tool_calls"):
            kept = []
            had_memory_call = False
            for call in message["tool_calls"]:
                name = (call.get("function") or {}).get("name")
                if name in memory_names:
                    had_memory_call = True
                    if call.get("id") is not None: memory_call_ids.add(str(call["id"]))
                else:
                    kept.append(call)
            message["tool_calls"] = kept
            if had_memory_call: message["content"] = None
            if not kept and not message.get("content"):
                continue
        if message.get("role") == "tool" and str(message.get("tool_call_id", "")) in memory_call_ids:
            skip_memory_followup = True
            continue
        if message.get("role") == "assistant" and skip_memory_followup:
            continue
        messages.append(message)
    if memory_prompt:
        for message in messages:
            if message.get("role") == "system" and isinstance(message.get("content"), str):
                if memory_prompt in message["content"]:
                    message["content"] = message["content"].replace(memory_prompt, "", 1).strip()
    if memory_notes:
        messages = [message for message in messages if not (
            message.get("role") == "system" and memory_notes in str(message.get("content") or "")
        )]
    if location_note:
        messages = [message for message in messages if not (
            message.get("role") == "system" and message.get("content") == location_note
        )]
    if device_line:
        cloud_line = device_line.replace(", at home.", ".").replace(", on the go.", ".")
        for message in messages:
            if message.get("role") == "system" and isinstance(message.get("content"), str):
                message["content"] = message["content"].replace(device_line, cloud_line)
    kwargs = dict(optional_kwargs)
    tools = kwargs.get("tools")
    if isinstance(tools, list):
        kwargs["tools"] = [tool for tool in tools
                           if (tool.get("function") or {}).get("name") not in memory_names]
    choice = kwargs.get("tool_choice")
    if isinstance(choice, dict) and (choice.get("function") or {}).get("name") in memory_names:
        kwargs["tool_choice"] = "none"
    return messages, kwargs


def _drop_server_handled_tools(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Tools the server already ran for this utterance are not offered to the model, so it cannot promise the
    work again in prose; a tool_choice naming one becomes "none" (the memory_names filter's pattern)."""
    try:
        from speech_to_speech import voice_tools

        names = set(voice_tools.server_handled_tools())
    except Exception:
        return kwargs
    tools = kwargs.get("tools")
    if not names or not isinstance(tools, list):
        return kwargs
    out = dict(kwargs)
    out["tools"] = [tool for tool in tools if (tool.get("function") or {}).get("name") not in names]
    choice = out.get("tool_choice")
    if isinstance(choice, dict) and (choice.get("function") or {}).get("name") in names:
        out["tool_choice"] = "none"
    if not out["tools"]:  # an empty tools array is refused by servers
        out.pop("tools")
        out.pop("tool_choice", None)
    return out


class ChatCompletionsApiModelHandler(BaseOpenAICompatibleHandler):
    """LLM handler that talks to an OpenAI-compatible ``/v1/chat/completions`` server.

    Functionally mirrors :class:`ResponsesApiModelHandler` but uses the mature
    Chat Completions streaming tool-call protocol (``choices[].delta.tool_calls``)
    instead of ``/v1/responses``. This is the robust path for vLLM + Qwen tool
    calling. The conversation is serialised with :meth:`Chat.to_transformers_chat`,
    which already emits OpenAI chat messages including ``tool_calls``/``tool`` roles.
    """

    def warmup(self) -> None:
        logger.info(f"Warming up {self.__class__.__name__}")
        start = time.time()
        self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": "You are a helpful assistant"},
                {"role": "user", "content": "Hello"},
            ],
            extra_body=self._extra_body,
            timeout=self.request_timeout,
        )
        end = time.time()
        logger.info(f"{self.__class__.__name__}:  warmed up! time: {(end - start):.3f} s")

    def _build_compaction_generate_fn(self) -> CompactGenerateFn:
        """Return a generate fn that calls Chat Completions for compaction."""
        client = self.client
        model_name = self.model_name
        timeout = self.request_timeout
        extra_body = self._extra_body

        def generate(system: str, user: str) -> str:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                extra_body=extra_body,
                timeout=timeout,
            )
            return response.choices[0].message.content or ""

        return generate

    @staticmethod
    def _to_chat_content_part(part: dict[str, Any]) -> ChatCompletionContentPartParam:
        """Convert one transformers content part to Chat-Completions shape.

        ``to_transformers_chat`` keeps Realtime-style parts (``input_text`` /
        ``input_image`` with a bare-string ``image_url``). The Chat Completions
        HTTP API instead wants ``{type:"text", text}`` and
        ``{type:"image_url", image_url:{url, detail}}``. Unknown parts pass through.
        """
        ptype = part.get("type")
        if ptype == "input_text":
            return ChatCompletionContentPartTextParam(type="text", text=part.get("text") or "")
        if ptype == "input_image":
            raw_url: Any = part.get("image_url")
            if isinstance(raw_url, dict):
                image_url = cast("ImageURL", raw_url)
            else:
                image_url = ImageURL(url=raw_url)
                detail = part.get("detail")
                if detail is not None:
                    image_url["detail"] = detail
            return ChatCompletionContentPartImageParam(type="image_url", image_url=image_url)
        return cast("ChatCompletionContentPartParam", part)

    @classmethod
    def _chat_messages(cls, chat: Chat) -> list[dict[str, Any]]:
        """Serialise the chat for the Chat Completions API.

        ``Chat.to_transformers_chat`` targets HuggingFace ``apply_chat_template``,
        so two shapes need fixing up for the OpenAI Chat Completions HTTP API:
        tool-call ``arguments`` must be a JSON *string* (not a parsed object), and
        multimodal ``content`` parts must use the Chat Completions ``text`` /
        ``image_url`` shape rather than the Realtime ``input_text`` /
        ``input_image`` shape.
        """
        messages = chat.to_transformers_chat()
        for message in messages:
            for tool_call in message.get("tool_calls") or []:
                fn = tool_call.get("function")
                if fn is not None and not isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.dumps(fn.get("arguments") or {}, ensure_ascii=False)
            content = message.get("content")
            if isinstance(content, list):
                message["content"] = [cls._to_chat_content_part(p) for p in content]
            if message.get("role") == "tool":
                message.pop("name", None)
        return messages

    # ── base hooks ──────────────────────────────────────────────────────────--

    def _serialize(self, active_chat: Chat) -> list[dict[str, Any]]:
        messages = self._chat_messages(active_chat)
        self._last_memory_prompt = ""
        self._last_memory_notes = ""
        utterance = ""
        prev_reply = ""
        user_seen = False
        for item in reversed(messages):
            content = item.get("content")
            text = content if isinstance(content, str) else " ".join(
                str(part.get("text", "")) for part in (content or []) if isinstance(part, dict)
            )
            if not user_seen and item.get("role") == "user":
                utterance, user_seen = text, True
            elif user_seen and item.get("role") == "assistant" and text.strip():
                prev_reply = text
                break
            elif user_seen and item.get("role") == "user":
                break
        provider = getattr(self, "memory_prompt_provider", None)
        if callable(provider):
            block = provider(utterance)
            observer = getattr(self, "memory_turn_observer", None)
            if utterance and callable(observer):
                try:
                    takes_reply = len(inspect.signature(observer).parameters) >= 2
                except (TypeError, ValueError):
                    takes_reply = False
                observer(utterance, prev_reply) if takes_reply else observer(utterance)
            if isinstance(block, dict):
                core = str(block.get("core") or "")
                notes = str(block.get("notes") or "")
            else:
                core, notes = str(block or ""), ""
            if core:
                self._last_memory_prompt = core
                system_index = next((i for i, item in enumerate(messages) if item.get("role") == "system"), None)
                if system_index is None:
                    messages.insert(0, {"role": "system", "content": core})
                else:
                    messages[system_index]["content"] = (messages[system_index].get("content") or "") + "\n\n" + core
            if notes:
                self._last_memory_notes = notes
                user_index = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"), len(messages))
                messages.insert(user_index, {"role": "system", "content": notes})
        self._direct_text = None
        intent_provider = getattr(self, "turn_intent_provider", None)
        if callable(intent_provider):
            turn_key = sum(1 for item in messages if item.get("role") == "user")
            raw_note = intent_provider(utterance, turn_key)
            if getattr(raw_note, "direct_reply", False) and str(raw_note).strip():
                # A server-owned fixed line (brain_control.DirectReply): _request answers with exactly
                # this text and never calls the model.
                self._direct_text = str(raw_note)
                intent_note = ""
            else:
                intent_note = str(raw_note or "")
            if intent_note:
                user_index = next((i for i in range(len(messages) - 1, -1, -1)
                                   if messages[i].get("role") == "user"), len(messages))
                messages.insert(user_index, {"role": "system", "content": intent_note})
        device_provider = getattr(self, "device_line_provider", None)
        device_line = str(device_provider() or "") if callable(device_provider) else ""
        self._last_device_line = device_line
        if device_line:
            user_index = next((i for i in range(len(messages) - 1, -1, -1)
                               if messages[i].get("role") == "user"), len(messages))
            messages.insert(user_index, {"role": "system", "content": device_line})
        # The verbosity lever (device_persona): the device's level on a device-persona turn, else
        # the global level; nothing at all while the global level is unset.
        verbosity = device_persona.verbosity_line_for(getattr(self, "_turn_runtime_config", None))
        if verbosity:
            user_index = next((i for i in range(len(messages) - 1, -1, -1)
                               if messages[i].get("role") == "user"), len(messages))
            messages.insert(user_index, {"role": "system", "content": verbosity})
        note_provider = getattr(self, "location_note_provider", None)
        location_note = str(note_provider() or "") if callable(note_provider) else ""
        self._last_location_note = location_note
        if location_note:
            user_index = next((i for i in range(len(messages) - 1, -1, -1)
                               if messages[i].get("role") == "user"), len(messages))
            messages.insert(user_index, {"role": "system", "content": location_note})
        location_provider = getattr(self, "location_context_allowed", None)
        allow_location = bool(location_provider()) if callable(location_provider) else False
        prepared = apply_date_anchor(apply_system_rules(messages))
        # Older installed speech-to-speech builds expose a one-argument
        # apply_ambient. Keep location gated there; this patch's implementation
        # also preserves local time when location is disallowed.
        try:
            prepared = apply_ambient(prepared, allow_location)
        except TypeError:
            if allow_location:
                prepared = apply_ambient(prepared)
        return apply_affect_rule(prepared)

    def _build_optional_kwargs(self, req_tools: Any, req_tool_choice: Any) -> dict[str, Any]:
        optional_kwargs: dict[str, Any] = {}
        filter_provider = getattr(self, "tool_filter", None)
        line_only = os.environ.get("VOICE_DEVICE_TOOLS", "").strip().lower() == "line-only"
        if not line_only and callable(filter_provider) and isinstance(req_tools, (list, tuple)):
            kept = []
            for tool in req_tools:
                raw = tool.model_dump(exclude_none=True) if hasattr(tool, "model_dump") else tool
                name = (raw.get("function") or {}).get("name") if isinstance(raw, dict) else None
                if name is None and isinstance(raw, dict):
                    name = raw.get("name")
                if name is None or filter_provider(name):
                    kept.append(tool)
            req_tools = kept
        chat_tools = _to_chat_tools(req_tools)
        if chat_tools is not None:
            optional_kwargs["tools"] = chat_tools
        if req_tool_choice is not None:
            optional_kwargs["tool_choice"] = _to_chat_tool_choice(req_tool_choice)
        return optional_kwargs

    # Set by BrainControl: a callable returning the fallback brain (see
    # BrainControl.fallback_target) or None. Unset = no fallback (public default).
    fallback_provider: Any = None
    # Set by _request when the fallback answered; spoken once, before the answer,
    # by the _consume_* overrides. Deliberately never touches `state`, so it is
    # not written into chat history.
    _fallback_notice: str | None = None

    def _create(
        self,
        client: Any,
        model_name: str,
        extra_body: Any,
        api_input: list[dict[str, Any]],
        optional_kwargs: dict[str, Any],
    ) -> Any:
        create_kwargs: dict[str, Any] = _drop_server_handled_tools(dict(optional_kwargs))
        if self.stream:
            create_kwargs["stream_options"] = {"include_usage": True}
        max_tokens = _parse_max_tokens()
        if max_tokens is not None:
            create_kwargs["max_tokens"] = max_tokens
        return client.chat.completions.create(
            model=model_name,
            messages=api_input,  # type: ignore[arg-type]  # runtime dicts match the Chat Completions message shape
            stream=self.stream,
            extra_body=extra_body,
            timeout=self.request_timeout,
            **create_kwargs,
        )

    # Set by BrainControl: a callable returning None (stream as usual) or (mode id, check) for a server-run
    # voice mode in VOICE_SKILLS_CHECK_REPEAT; see _request.
    skill_repeat_plan: Any = None
    _REPEAT_RETRIES = 2

    # Set by _serialize when the turn's whole reply is a server-owned line (DirectReply); consumed by _request.
    _direct_text: str | None = None
    # True from the moment _request answered directly until the turn's _generate ends.
    _direct_active: bool = False

    def _direct_response(self, text: str) -> Any:
        """The one API response of a direct-speak turn, shaped like the real one so the normal event
        parsing, chat-history write-back and TTS path run unchanged. No request is made."""
        if self.stream:
            delta = types.SimpleNamespace(content=text, tool_calls=None, refusal=None)
            chunk = types.SimpleNamespace(usage=None, choices=[types.SimpleNamespace(delta=delta, finish_reason="stop")])
            return iter([chunk])
        message = types.SimpleNamespace(content=text, refusal=None, tool_calls=None)
        return types.SimpleNamespace(usage=None, choices=[types.SimpleNamespace(message=message)])

    def _mark_direct_chunk(self, out: Any) -> None:
        """Same turn bookkeeping as parrot_lane.emit_synthetic_reply: open the turn, label its route "server",
        and stop the chunk from restarting the turn (which would reset the route)."""
        if not self._direct_marked:
            self._direct_marked = True
            try:
                from speech_to_speech.turn_stats import turn_stats

                turn_stats.on_llm_chunk(out.speech_stopped_at_s)
                turn_stats.set_route("server")
            except Exception:
                logger.debug("direct reply: turn_stats unavailable", exc_info=True)
        out.speech_stopped_at_s = None

    _direct_marked: bool = False

    def _request(self, api_input: list[dict[str, Any]], optional_kwargs: dict[str, Any]) -> Any:
        direct, self._direct_text = self._direct_text, None
        if direct is not None:
            logger.info("LLM skipped: the server speaks this turn's reply itself (%d chars)", len(direct))
            self._direct_active = True
            return self._direct_response(direct)
        plan = None
        provider = self.skill_repeat_plan
        if self.stream and callable(provider):
            try:
                plan = provider()
            except Exception:
                logger.warning("repeat-check plan failed; streaming as usual", exc_info=True)
        if plan is None:
            return self._request_once(api_input, optional_kwargs)
        return self._request_checked(api_input, optional_kwargs, plan[0], plan[1])

    @staticmethod
    def _draft_of(chunks: list[Any]) -> tuple[str, bool]:
        """(spoken text, has a tool call) of a collected stream."""
        think_filter = ThinkTagFilter()
        text = ""
        tools = False
        for chunk in chunks:
            if not getattr(chunk, "choices", None):
                continue
            delta = chunk.choices[0].delta
            if delta.tool_calls:
                tools = True
            piece = delta.content or getattr(delta, "refusal", None)
            if piece:
                text += think_filter.feed(piece)
        return text + think_filter.flush(), tools

    def _collect(self, api_response: Any, deadline: float | None, stream_max_s: float | None, first: bool) -> list[Any] | None:
        """Read a whole stream. None = the deadline passed (first draft: raises the same ReadTimeout the
        watchdog does); a barge-in stops early and returns what was read."""
        chunks: list[Any] = []
        turn_gen = getattr(self, "_turn_gen", None)
        try:
            for chunk in api_response:
                if self._generation_is_stale(turn_gen):
                    return chunks
                if deadline is not None and time.monotonic() > deadline:
                    if first:
                        raise httpx.ReadTimeout(f"stream exceeded {stream_max_s:.0f}s total-duration watchdog")
                    return None
                chunks.append(chunk)
        finally:
            if hasattr(api_response, "close"):
                try:
                    api_response.close()
                except Exception:
                    pass
        return chunks

    def _request_checked(self, api_input: list[dict[str, Any]], optional_kwargs: dict[str, Any], mode: str, check: Any) -> Any:
        """A voice mode that must not repeat itself: read the whole reply, check it against what the mode said
        before, ask again (up to _REPEAT_RETRIES times) when it repeats, then hand the chosen reply to the normal
        stream consumer as a replayed stream (so affect, tags, TTS and write-back are untouched). Anything
        unexpected ships the draft as it is; a tool-call completion is never held."""
        started = time.monotonic()
        stream_max_s = _parse_stream_max_s()
        deadline = started + stream_max_s if stream_max_s is not None else None
        chunks = self._collect(self._request_once(api_input, optional_kwargs), deadline, stream_max_s, True)
        best, best_score, found, drafts = chunks, None, False, 1  # found: any draft repeated
        try:
            messages = list(api_input)
            while True:
                text, tools = self._draft_of(chunks)
                if tools or not text.strip():
                    if best_score is None:
                        best = chunks
                    break
                sentence, score = check(text)
                if sentence is None:
                    best = chunks
                    break
                found = True
                if best_score is None or score < best_score:
                    best, best_score = chunks, score
                if drafts > self._REPEAT_RETRIES or (deadline is not None and time.monotonic() > deadline):
                    break
                messages = messages + [{"role": "user", "content": (
                    f"Your draft repeated something you already said: «{sentence}». "
                    "Write a different one with a new angle.")}]
                new = self._collect(self._request_once(messages, optional_kwargs), deadline, stream_max_s, False)
                drafts += 1
                if not new:
                    break
                chunks = new
        except Exception:
            logger.warning("voice mode %s: repeat check failed; shipping the draft as it is", mode, exc_info=True)
        logger.info("voice mode %s: held reply, drafts=%d repeat=%s ms=%d", mode, drafts, "yes" if found else "no",
                    int((time.monotonic() - started) * 1000))
        return _ReplayStream(best if best is not None else chunks)

    def _request_once(self, api_input: list[dict[str, Any]], optional_kwargs: dict[str, Any]) -> Any:
        try:
            return self._create(self.client, self.model_name, self._extra_body, api_input, optional_kwargs)
        except Exception as exc:
            if not _fallback_eligible(exc):
                raise
            target = self._fallback_target()
            if target is None:
                raise
            reason = getattr(exc, "status_code", None) or type(exc).__name__
            logger.warning(
                "LLM request to brain %s failed before any output (%s); retrying once on fallback brain %s",
                target.get("active"),
                reason,
                target.get("name"),
            )
            try:
                fallback_input, fallback_kwargs = _fallback_memory_safe_input(
                    api_input, optional_kwargs, bool(target.get("local", False)),
                    getattr(self, "_last_memory_prompt", ""), getattr(self, "_last_memory_notes", ""),
                    getattr(self, "_last_device_line", ""),
                    getattr(self, "_last_location_note", ""),
                )
                response = self._create(
                    target["client"], target["model_name"], target.get("extra_body"), fallback_input, fallback_kwargs
                )
            except Exception as fb_exc:
                logger.warning(
                    "Fallback brain %s also failed (%s: %s); no brain answered",
                    target.get("name"),
                    type(fb_exc).__name__,
                    getattr(fb_exc, "status_code", ""),
                )
                raise exc
            self._fallback_notice = f"My main brain isn't answering, so this is {target.get('label') or 'a backup'}."
            return response

    def _fallback_target(self) -> dict[str, Any] | None:
        provider = self.fallback_provider
        if provider is None:
            return None
        try:
            return provider()
        except Exception as e:
            logger.warning("fallback brain lookup failed: %s", e)
            return None

    def _say_fallback_notice(self, turn: Any) -> Iterator[Any]:
        notice, self._fallback_notice = self._fallback_notice, None
        if notice and not self._generation_is_stale(turn.gen) and self._turn_output_allowed(
            turn.turn_id, turn.turn_revision
        ):
            yield self._chunk(turn, text=notice)

    def _generate(self, active_chat: Chat, original_chat: Chat, turn: Any, optional_kwargs: dict[str, Any]) -> Iterator[Any]:
        # Remember the generation this turn started under, so the stream reader below
        # can stop on a barge-in cancel even while no event is being yielded (a trickle
        # of empty-delta chunks never reaches the base class's per-event stale check).
        self._turn_gen = turn.gen
        # Which runtime config this turn runs on (a device persona has its own): the serializer
        # reads the turn's verbosity line from it.
        self._turn_runtime_config = getattr(turn, "runtime_config", None)
        self._fallback_notice = None
        self._direct_active = False
        self._direct_marked = False
        spoke = False
        for out in super()._generate(active_chat, original_chat, turn, optional_kwargs):
            if self._direct_active and hasattr(out, "speech_stopped_at_s"):
                self._mark_direct_chunk(out)
            if getattr(out, "text", None):
                spoke = True
            elif getattr(out, "error", None) and not spoke:
                # The base class ends a failed generation with an error and no
                # text, which the user experiences as silence. Say so instead,
                # through the normal reply path. It is yielded, not recorded, so
                # the model's history never contains an apology for the outage.
                if not self._generation_is_stale(turn.gen) and self._turn_output_allowed(
                    turn.turn_id, turn.turn_revision
                ):
                    yield self._chunk(turn, text=_FAILURE_SENTENCE)
            yield out

    def _consume_streaming(self, events: Iterator[ProviderEvent], state: Any, turn: Any) -> Iterator[Any]:
        try:
            yield from self._say_fallback_notice(turn)
            yield from super()._consume_streaming(events, state, turn)
        finally:
            self._record_cancelled_reply(state, turn)
            self._observe_reply(state)
            self._finish_memory_turn()

    def _consume_nonstreaming(self, events: Iterator[ProviderEvent], state: Any, turn: Any) -> Iterator[Any]:
        try:
            yield from self._say_fallback_notice(turn)
            yield from super()._consume_nonstreaming(events, state, turn)
        finally:
            self._observe_reply(state)
            self._finish_memory_turn()

    def _observe_reply(self, state: Any) -> None:
        """Give the spoken text of this completion to ``skill_reply_observer`` (voice modes remember
        what they said). Never lets an observer error touch the turn."""
        observer = getattr(self, "skill_reply_observer", None)
        if callable(observer):
            try:
                observer(str(getattr(state, "clean_text", "") or ""))
            except Exception:
                logger.warning("skill reply observer failed", exc_info=True)

    def _finish_memory_turn(self) -> None:
        callback = getattr(self, "memory_turn_finish_callback", None)
        if callable(callback):
            callback()
        intent_callback = getattr(self, "turn_intent_finish_callback", None)
        if callable(intent_callback):
            intent_callback()

    def _record_cancelled_reply(self, state: Any, turn: Any) -> None:
        """A reply cut off by a barge-in never reaches the base class's write-back, so
        the model would forget what it was saying. Record what was generated so far
        (not what was heard: the client's playback position is not mapped onto text)."""
        if not self._generation_is_stale(turn.gen) or is_out_of_band(turn.response):
            return
        text = state.clean_text.strip()
        if not text:
            return
        turn.runtime_config.chat.add_item(
            RealtimeConversationItemAssistantMessage(
                type="message", role="assistant", content=[AssistantContent(type="output_text", text=text)]
            )
        )
        # add_item does not enforce the soft size limit; the caller does, as the base
        # class's own write-back does.
        turn.runtime_config.chat.trim_if_needed(self.compactor)
        logger.info("barge-in: kept %d chars of the cancelled reply in history", len(text))

    def _iter_stream_events(self, api_response: Stream[ChatCompletionChunk]) -> Iterator[ProviderEvent]:
        # Accumulate streamed tool-call deltas, keyed by their stream index, and the
        # raw assistant text, then emit assistant message + tool calls + usage once
        # the stream is exhausted.
        tool_accum: dict[int, dict[str, str]] = {}
        usage: Usage | None = None
        raw_text = ""
        think_filter = ThinkTagFilter()
        # Total-duration watchdog: httpx's per-read timeout resets on ANY byte
        # arrival, so it still covers a fully-silent stall but never fires
        # against a slow trickle of chunks (bare SSE comments or empty-delta
        # chunks arriving every few seconds defeat it indefinitely, proven
        # on-box). This check covers that trickle case instead, firing within
        # one inter-chunk gap after the deadline. `deadline` stays None (and
        # the check is skipped) when the watchdog is disabled.
        stream_max_s = _parse_stream_max_s()
        deadline = time.monotonic() + stream_max_s if stream_max_s is not None else None
        turn_gen = getattr(self, "_turn_gen", None)
        for chunk in api_response:
            if self._generation_is_stale(turn_gen):
                logger.info("LLM stream abandoned (barge-in)")
                return
            if deadline is not None and time.monotonic() > deadline:
                # Reuse httpx.ReadTimeout deliberately: the base class's
                # existing `except httpx.ReadTimeout` around stream
                # consumption already turns it into a spoken apology, a
                # clean turn end, and `api_response.close()` in a finally --
                # that recovery path is exactly what a wedged stream needs.
                raise httpx.ReadTimeout(f"stream exceeded {stream_max_s:.0f}s total-duration watchdog")
            # Usage-only trailing chunk (choices == []) when include_usage is set.
            if chunk.usage is not None:
                usage = Usage(
                    input_tokens=chunk.usage.prompt_tokens or 0, output_tokens=chunk.usage.completion_tokens or 0
                )
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.tool_calls:
                for tc in delta.tool_calls:
                    entry = tool_accum.setdefault(tc.index, {"name": "", "args": "", "id": ""})
                    if tc.id:
                        entry["id"] = tc.id
                    if tc.function is not None:
                        if tc.function.name:
                            entry["name"] = tc.function.name
                        if tc.function.arguments:
                            entry["args"] += tc.function.arguments
            # A refusal streams as `delta.refusal` with `delta.content` None;
            # surface it as assistant text so it is spoken and stored.
            text_piece = delta.content or getattr(delta, "refusal", None)
            if text_piece:
                filtered_piece = think_filter.feed(text_piece)
                if filtered_piece:
                    raw_text += filtered_piece
                    yield TextDelta(text=filtered_piece)

        remnant = think_filter.flush()
        if remnant:
            raw_text += remnant
            yield TextDelta(text=remnant)
        if raw_text.strip():
            yield AssistantMessage(content=[AssistantContent(type="output_text", text=raw_text)])
        yield from self._tool_calls_from_accum(tool_accum)
        if usage is not None:
            yield usage

    def _iter_response_events(self, api_response: Any) -> Iterator[ProviderEvent]:
        usage = api_response.usage
        if usage:
            yield Usage(input_tokens=usage.prompt_tokens or 0, output_tokens=usage.completion_tokens or 0)
        # A valid-but-empty response (e.g. content filter) returns no choices;
        # complete cleanly with no assistant text rather than raising IndexError.
        message = api_response.choices[0].message if api_response.choices else None
        if message is None:
            return
        # A refusal arrives as `message.refusal` with `message.content` None; treat
        # it as assistant text so it is spoken and stored.
        raw_content = message.content or getattr(message, "refusal", None)
        if raw_content:
            think_filter = ThinkTagFilter()
            raw_content = think_filter.feed(raw_content) + think_filter.flush()
        if raw_content:
            yield AssistantMessage(content=[AssistantContent(type="output_text", text=raw_content)])
            yield TextDelta(text=raw_content)
        tool_accum: dict[int, dict[str, str]] = {}
        for tc in message.tool_calls or []:
            tool_accum[len(tool_accum)] = {
                "name": tc.function.name or "",
                "args": tc.function.arguments or "",
                "id": tc.id or "",
            }
        yield from self._tool_calls_from_accum(tool_accum)

    @staticmethod
    def _tool_calls_from_accum(tool_accum: dict[int, dict[str, str]]) -> Iterator[ToolCall]:
        """Turn accumulated tool-call deltas into ToolCall events.

        IDs are regenerated (mirroring the Responses handler) so the rest of the
        pipeline pairs each call_id with its function_call_output consistently.
        """
        for index in sorted(tool_accum):
            entry = tool_accum[index]
            if not entry["name"]:
                continue
            yield ToolCall(
                item=ResponseFunctionToolCall(
                    type="function_call",
                    name=entry["name"],
                    arguments=entry["args"] or "{}",
                    call_id=_generate_id("call"),
                    id=_generate_id("fc"),
                    status="completed",
                )
            )

    def on_session_end(self) -> None:
        logger.debug("Chat Completions API language model session state reset")
