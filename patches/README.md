# Persona / brain-selector patch pack

In-UI persona + brain-selector panel for the voice agent.

Built against `github.com/huggingface/speech-to-speech` main, pinned at
commit `1e63f7e9343e491809d0d60e64f7ea551dbe845a` (2026-07-01). The pipeline
runs the `chat-completions` LLM backend
(`speech_to_speech/LLM/chat_completions_language_model.py::ChatCompletionsApiModelHandler`,
subclass of `LLM/base_openai_compatible_language_model.py::BaseOpenAICompatibleHandler`
shared by both OpenAI-style handlers) instead of `responses-api`.

## Install

`setup.sh` (repo root) does all of this; see `SETUP.md` for the runbook.

- Clones the framework into `$INSTALL_DIR` (default
  `$HOME/speech-to-speech-main`), checks out the pinned commit above, and
  creates a venv at `$INSTALL_DIR/.venv` with the system `python3`.
- Installs CPU-only `torch`/`torchaudio` from
  `https://download.pytorch.org/whl/cpu` first (unpinned — whatever is
  current there), so the framework's own dependency resolve doesn't pull the
  CUDA build.
- Installs the framework editable, with the `kokoro` extra on Python below
  3.13 (kokoro doesn't support newer Pythons; setup prints a skip line
  there) and the `pocket` and `websocket` extras on every version.
  `nano-parakeet` (STT) is a base dependency.
- Runs `patches/apply.sh` to copy this pack into the install, and copies
  `brains.json.example` to `brains.json` if there isn't one.

## Files

- `brain_discovery.py` — `speech_to_speech/brain_discovery.py`. Probes the
  usual local model-server ports (Ollama, LM Studio, llama.cpp, vLLM/LocalAI,
  KoboldCpp, Jan) and reports what answered. Loopback-only unless the CLI is
  given `--host HOST` (repeatable) or `--cidr BLOCK` (private space only, a
  `/24` at most, refused rather than truncated); `BRAIN_DISCOVERY_URLS` still
  names full base URLs and `--host`/`--cidr` beat it. `discover()` called with
  no arguments never leaves loopback — that's the contract `brain_control.py`
  and the cockpit's scan button depend on. Dependency-light on purpose — stdlib + httpx only, no
  `speech_to_speech.*` imports of its own — so `python3 patches/brain_discovery.py`
  runs standalone before any pipeline exists (see `setup.sh` and README's
  "Finding your local model server"). `brain_control.py` imports FROM this
  module (`_extract_model_ids`, `MAX_PROBED_MODEL_IDS`), never the reverse —
  that's what keeps the CLI standalone. Also reachable live via
  `{"discover_brains": true}` over `config_set` (`brain_control.py`'s
  `_config_set`), surfaced in the settings panel as "Scan for local models",
  which returns results and a snippet only: `brains.json` is read at
  construction, so a pasted entry needs a pipeline restart.

- `brain_lanes.py` — named lane TYPES for `brains.json` entries: a
  `brains.json` entry is a config blob (`base_url`, `model`, `api_key_file`,
  `api_key_var`, `available`) that assumes the reader already knows where
  their model lives and which model id to use. An entry's optional `type`
  field (e.g. `"openrouter"`) inherits that lane's documented `base_url` and
  key-variable convention via `resolve_entry` — purely additive: an entry
  with no `type`, or an unrecognized one, behaves exactly as it did before
  this module existed. CLI:
  `python3 patches/brain_lanes.py` (list the lane types),
  `python3 patches/brain_lanes.py show <type>` (fields, key console URL, and
  a paste-ready entry — plus live model ids for a lane whose `/models` needs
  no key, e.g. OpenRouter/NIM), and
  `python3 patches/brain_lanes.py check` (validate and probe every entry in a
  real `brains.json`, resolving each key the same way the running pipeline
  does). Dependency-light on purpose, same contract as `brain_discovery.py`:
  stdlib + httpx only, no `speech_to_speech.*` imports, so it runs standalone
  before a pipeline exists — but unlike `brain_discovery.py`, `httpx` is
  imported *lazily* here, because `SETUP.md` points a stranger at this module
  at step 0, before `./setup.sh` has built a venv; listing lane types and
  `show`'s fields/entry work with nothing installed, only the live `/models`
  calls need the network. The import direction is one-way — `brain_control.py`
  imports FROM `brain_lanes.py` (`get_lane`, `resolve_entry`, `resolve_api_key`,
  `missing_key_error`), never the reverse — that's what keeps this CLI
  standalone. It prints; it never writes `brains.json`, like
  `brain_discovery.py`: the file is yours, and a tool that edits it
  behind their back is a tool they cannot trust with their API keys.

- `brain_control.py` — `speech_to_speech/brain_control.py`. Defines
  `BrainControl`, which handles `config_get`/`config_set` control messages:
  swapping the LLM backend (`client`/`model_name`/`_extra_body` — now on
  `BaseOpenAICompatibleHandler`, shared by both OpenAI-style handlers) live,
  updating the persona (`runtime_config.session.instructions`), and resetting
  chat history. Loads brain definitions from the path in `BRAINS_JSON`
  (default `$HOME/speech-to-speech/brains.json`; the shipped runbook and unit set `BRAINS_JSON` to the
  repo's `brains.json`). `_extra_body` is recomputed via
  `BaseOpenAICompatibleHandler._build_extra_body(base_url,
  True, None)` (mirrors the base class's own `setup()` rule instead of
  reimplementing it) and a brain's API key can come from a literal `api_key`
  or be read lazily from `api_key_file` (env-style `VAR=value` lines) +
  `api_key_var` — used, for example, by a self-hosted shim's bearer token
  (`HERMES_SHIM_TOKEN` is one such lane, shipped as an example; any brain can
  use the same `api_key_file`/`api_key_var` pair). The token is never
  logged; `_resolve_model`'s `GET {base_url}/models` sends it as
  `Authorization: Bearer <key>` when present.

  **Persona persistence (tiered).** Personas set from the settings panel are
  written to `$HOME/speech-to-speech/persona.json` (override with
  `VOICE_PERSONA_FILE`) — outside the package, in the default sidecar directory (`brains.json` sits there only when `BRAINS_JSON` is unset) with the
  `voices/` sidecar, so a `pip install --upgrade` can't erase it.

  The effective persona is resolved per brain, most specific tier first:

  1. **per-brain override** — what the user typed for *this* brain
  2. **per-brain preset** — a shipped, brain-tuned persona (`BRAIN_PRESETS`),
     applied only to a brain the user explicitly put in preset mode
  3. **global persona** — what the user typed once, for every brain
  4. **shipped default** — the CLI `--init_chat_prompt` value

  Presets are offered, never imposed: a brain the user never configured
  resolves to their global persona, because auto-preferring a preset would
  silently override words the user wrote. Preset mode stores the *choice*, not
  a copy of the text, so an improved preset reaches the users who selected it.
  Resolution re-runs on every brain switch, and a changed effective persona
  resets chat history (the earlier turns were produced under a different system
  prompt). `BRAIN_PRESETS` has entries for `coder`, `local`, `frontier` and
  `hermes` -- each states what that lane is *for* (its role in the cockpit),
  never a claim about what a model behind it can or can't do, since the model
  running any given lane varies per deployment. An unrecognized or unkeyed
  brain with no recognised name and no `type` has no preset and simply inherits
  global → default; an entry with a `type` resolves a preset by lane kind
  after the name lookup.

  On-disk shape (`version: 2`; the file is written as `version: 3` once device settings or a verbosity are stored):

  ```json
  {"version": 2, "global": "…",
   "brains": {"coder": {"mode": "custom", "text": "…"},
              "frontier": {"mode": "preset"}}}
  ```

  Clearing is defined at every level: clearing a per-brain override removes
  that brain's entry and falls back to global → default; clearing the global
  falls back to the shipped default; when no tier holds anything the file is
  deleted. Writes are atomic (temp file + `os.replace`). The load is fail-safe:
  a missing, empty, unreadable or corrupt file logs a warning and yields an
  empty store rather than raising — this runs at pipeline startup, so it must
  never take the assistant down — and a single malformed brain entry is dropped
  without costing the user the other tiers. The older `version: 1` global-only
  shape (`{"version": 1, "persona": "…"}`) still loads, as the global persona.
  Submitted personas are bounded at `PERSONA_MAX_CHARS` (8000) and rejected if
  they contain control characters other than newline/tab/CR.

  Control protocol: `config_set` takes `persona` plus an optional
  `persona_scope` (`"global"`, the default, or `"brain"`) and, for brain scope,
  `persona_mode` (`"custom"`, `"preset"`, `"inherit"`). `config_state` and
  `config_ack` carry a `persona_tiers` block telling the panel which tier is in
  force and what the other tiers hold.

  Note `voice_rules.py` mitigates the qwen-class answer-length collapse
  globally, for every brain, though the problem is really specific to the
  `local` router's loaded model. Per-brain personas make that a candidate for
  narrowing later — **not** done here: `voice_rules.py` is load-bearing and a
  persona is user-editable, so a pipeline invariant must not be moved into one.

  **Per-brain model selector.** A brain's endpoint can serve many models (an
  NVIDIA NIM endpoint serves hundreds; a llama.cpp router a handful), but
  `brains.json`'s `model` field is fixed at edit time. Overrides set from the
  panel are written to `$HOME/speech-to-speech/model_overrides.json` (override
  with `VOICE_MODEL_OVERRIDES_FILE`; default location is next to the persona
  file) — same sidecar shape/atomicity/fail-safe-load contract as the persona
  store: `{"version": 1, "brains": {"frontier": "deepseek-ai/deepseek-v3.2"}}`,
  atomic writes, and a missing/corrupt file or a malformed per-brain entry
  never takes the pipeline down. An override value must be non-empty, at most
  `MODEL_OVERRIDE_MAX_CHARS` (200) characters, free of control characters, and
  not the literal `"auto"` — `"auto"` is how a brain says "resolve whatever
  the endpoint reports as loaded," so an override that read `"auto"` would be
  indistinguishable from no override at all; clearing the override is the way
  back to it.

  `_effective_model(name, entry)` resolves the override-if-set, else the
  entry's configured `model` (default `"auto"`) — this is what `_set_brain`
  and the background reachability sweep both probe, so a probe now reflects
  the override, not just brains.json. A brain entry MAY also carry a curated
  `"models": ["id", ...]` array; `config_state`'s per-brain block reports it
  (curated wins) or, absent that, whatever model ids the last successful
  `/models` probe saw (parsed defensively out of the SAME response
  `_resolve_model` already fetches — no second request — capped at 500 ids),
  plus the current `model_override` ("" when none).

  Control protocol: `config_set` takes `brain_model: {"brain": "<name>",
  "model": "<id>"}`; an empty `model` clears the override, an unknown `brain`
  acks an error. Setting the override for the ACTIVE brain re-runs the switch
  (`_set_brain`) so the new effective model is probed for real BEFORE the
  override is persisted — a failed probe rolls the candidate back and leaves
  the on-disk store untouched, same probe-before-persist discipline as a
  normal brain switch — and a successful change resets chat history (the
  turns so far were produced by a different model). Setting the override for
  a brain that ISN'T active persists it unprobed; it probes honestly the next
  time that brain is switched to. Either way, a successful change broadcasts
  a fresh `config_state` to every connected screen (the requester itself
  resyncs via its own follow-up `config_get`, same as every other config_set
  branch) — same reasoning as the voice-clone/voice-delete broadcasts below.

- `websocket_streamer.py` — `speech_to_speech/connections/websocket_streamer.py`.
  Adds a `control_callback` constructor kwarg and a text-frame branch in
  `_handle_client`'s message loop: JSON text frames with
  `type in ("config_get", "config_set")` are dispatched to the callback via
  `asyncio.to_thread` (keeps network I/O off the audio loop) and the reply is
  sent back to the requesting client only. Binary (audio) frame handling is
  unchanged. Unmodified on main — diffed byte-for-byte before reapplying,
  zero drift.

- `s2s_pipeline.py` — `speech_to_speech/s2s_pipeline.py`. In `build_pipeline`,
  the `RuntimeConfig` built for the transcription notifier is hoisted into a
  local variable (`runtime_config`) so it can be reused, and
  `websocket_streamer_ref` is captured when `mode == "websocket"` (main
  doesn't track this itself). After the pipeline handlers are built, for
  websocket mode with either OpenAI-style LLM backend
  (`llm_backend in ("responses-api", "chat-completions")` — main already
  guards `_lm_vars` selection the same way), the handler instance is located
  by `isinstance(h, BaseOpenAICompatibleHandler)` (was
  `isinstance(h, ResponsesApiModelHandler)`) and a `BrainControl` is wired
  onto `websocket_streamer.control_callback`. `LMOutputProcessor`'s
  `setup_kwargs` now also passes `text_prompt_queue` (the queue feeding the
  LLM handler) so it can push a follow-up generation request after a tool
  call resolves.

- `voice_tools.py` (new) — `speech_to_speech/voice_tools.py`. Defines
  `TOOL_DEFS` (weather / web search / QMD knowledge-base lookup, as
  Realtime-style function tool dicts) and `execute(name, kwargs) -> str`,
  which dispatches to the matching implementation under a hard per-tool
  timeout and always returns a short, TTS-safe plain-text string (never
  raises, never returns raw JSON). `BrainControl.__init__` arms these onto
  `runtime_config.session.tools`. Args are extracted by name (`kwargs.get`),
  not positionally, with a clean spoken refusal on a missing/empty required
  arg; failures are logged with the exception repr (`logger.warning`) and the
  spoken string differentiates timeout ("... timed out.") from other failures
  ("... failed."). `knowledge_lookup` sends QMD both a `lex` and a `vec`
  sub-query in one `searches` call — `lex` alone misses approximate/misheard
  queries (STT can turn "pi harness" into "pie harness"); QMD itself
  merges/ranks/dedupes both sub-queries into one result list server-side, so
  no client-side merge step is needed.

- `lm_output_processor.py` — `speech_to_speech/LLM/lm_output_processor.py`.
  `process()` gained a `_run_tool_calls` step: when an `LLMResponseChunk`
  carries `tools`, each call is executed via `voice_tools.execute`, its
  output is recorded with `chat.append_tool_output`, and (if at least one
  call resolved) a follow-up `GenerateResponseRequest` is pushed onto
  `text_prompt_queue` so the model can speak the result. Only the native
  OpenAI-style `tool_calls` channel is live for this deployment's
  `chat-completions` LLM backend (`BaseOpenAICompatibleHandler` /
  `ChatCompletionsApiModelHandler`) — the tag-based `<code>func()</code>`
  prompting in `LLM/language_model.py` belongs exclusively to the
  `transformers`/`mlx-lm` backend class hierarchy and is never invoked here,
  so there is no double-channel risk to guard against. Because a tool-call
  turn's `content` is empty on the native channel, `process()` also yields a
  short filler `TTSInput` (only when `response_wants_audio`) immediately
  before `_run_tool_calls` blocks the thread on the executor — otherwise the
  user hears silence for the tool's timeout budget. The filler is picked
  from a rotating pool (`_pick_filler`, default seven phrases such as "Let
  me check." and "One sec.") that avoids repeating the previous phrase
  back-to-back; the pool is overridable via the `VOICE_TOOL_FILLERS` env var
  (pipe-`|`-separated phrases, since a phrase may itself contain a comma),
  and the special value `off` disables the filler entirely.
  `VOICE_TOOL_FILLERS` phrases can be pre-rendered per persona voice
  (`examples/render_fillers.py` -> `filler_clips.py`'s cache): a picked phrase
  with a clip for the TTS handler's current voice goes straight onto the audio
  queue, otherwise it is spoken through the TTS exactly as above. The same
  module adds the turn-end filler (`VOICE_TURN_FILLER=on`, pool
  `VOICE_TURN_FILLERS`, default the tool pool, picked by the same `_pick_filler`
  logic): `vad_handler.py` starts a timer at each user turn end; at
  `VOICE_TURN_FILLER_DELAY_MS` (600) it plays one clip if the turn was
  transcribed and no reply audio has been enqueued. Wire view of such a turn:
  `speech_started`, `speech_stopped`, `transcription_completed` JSON frames,
  then the filler as plain binary audio frames, then the reply's `assistant_text`
  frames and audio. A tool filler has no frame of its own either (it follows the
  tool chunk's empty-text `assistant_text` with `tools`). A client opts out of the
  turn filler only with `?turn_filler=0` on its websocket URL.

- `turn_classifier.py` (new) — `speech_to_speech/turn_classifier.py`. Client for
  the speech server's `smart-turn` model (`POST /v1/tasks/run`), 250 ms timeout,
  fail-open. `VOICE_SMART_TURN=off|shadow|act`, `VOICE_SMART_TURN_THRESHOLD`,
  `VOICE_SMART_TURN_HOLD_MS`. Also holds the PTT marker `websocket_streamer.py`
  sets so push-to-talk turns are never classified.

- `filler_clips.py` (new) — `speech_to_speech/filler_clips.py`. Clip cache and
  turn-filler timer described above. Stdlib only.

- `vad_handler.py` (new to the pack) — `speech_to_speech/VAD/vad_handler.py`.
  Upstream's file at the pinned commit `1e63f7e`, plus: the Smart Turn gate
  (`_smart_turn_hold` / `_smart_turn_expire` / `_smart_turn_merge`: in `act` an
  unfinished-sounding turn is held, not emitted, and either continues if speech
  resumes or ends when the hold runs out), the `smart_turn_base_url` setup
  argument (passed by `s2s_pipeline.py` from the remote transcription base
  url), and the filler timer hooks (`filler_clips.on_turn_end()` before each
  final turn, `filler_clips.cancel()` on confirmed speech start). This is a
  whole-file override of upstream `VAD/vad_handler.py` at pin `1e63f7e`: it must
  be re-diffed against upstream on any pin bump.

- `wakeword_gate.py` (new) — `speech_to_speech/wakeword_gate.py`. Defines
  `WakewordGate`, an optional join-deaf gate (the pattern is borrowed from
  <https://github.com/ShayneP/local-voice-ai>).
  Env-driven, off by default: `VOICE_WAKE_WORD=1` (truthy: `1`/`true`/`yes`/`on`)
  arms it; `VOICE_WAKE_WORD_MODEL` (default `hey_jarvis`, any openWakeWord
  pretrained model name or a path to a custom `.onnx`) selects the model;
  `VOICE_WAKE_WORD_THRESHOLD` (default `0.5`) sets the score gate; scores at
  or above `0.25` that don't cross it log a "near miss" at INFO (visible at
  the live log level) so a real attempt that fell short still leaves journal
  evidence — anything above `0.05` still also logs at DEBUG for finer
  calibration. While
  armed and not yet awake, `websocket_streamer.py`'s binary branch routes
  mic audio through `WakewordGate.feed()` instead of `input_queue` — the
  pipeline stays deaf until the wake phrase scores above threshold, then
  wakes once for the rest of that session (`WakewordGate.reset()` re-arms it
  on the next session, called next to the `SESSION_END` put on last-client
  disconnect). A model that cannot load when the gate is enabled (at boot,
  on the panel toggle, or on a model pick) turns the gate off and reports why
  through `unavailable_reason`; a pick that cannot load changes nothing. Only
  a scoring failure after a successful load fails open (logged once, treated
  as a permanent wake; the state is kept across new sessions until the pipeline
  restarts), so a broken detector never bricks the assistant. The wake word is
  not a microphone privacy control. The module
  itself never imports `openwakeword` at module scope (lazy import inside
  `_load_model`), so it stays importable/testable with the dependency
  absent. Failing open is only for a detector that breaks: if
  `openwakeword` isn't installed at all (`WakewordGate.available` is
  false), the gate stays disabled instead — `VOICE_WAKE_WORD=1` is ignored
  with one warning at boot, `config_set {wake_word: true}` is refused with
  `WakewordGate.UNAVAILABLE_REASON`, and `config_state.wake_word` carries
  `available: false` plus that `unavailable_reason`, which the panel shows
  next to a greyed-out toggle.

  Deploy prerequisite (only if the wake word is actually used; the pre-trained
  models are CC BY-NC-SA 4.0, non-commercial, so check that licence first):
  `pip install openwakeword onnxruntime` into `$INSTALL_DIR/.venv`, then
  on openwakeword >=0.5 (what pip picks on Python 3.10/3.11) a one-time model download:
  `$INSTALL_DIR/.venv/bin/python3 -c "import openwakeword.utils; openwakeword.utils.download_models()"`.
  On Python 3.12+ pip falls back to 0.4.x, which bundles the pretrained onnx
  models and has no download function (the call raises `AttributeError`; skip
  it); a bare model name like `hey_jarvis` is resolved to the bundled file.
  The model is loaded when the gate is enabled; if that fails the gate turns
  itself off and `unavailable_reason` names the model and the fix, rather than
  failing open behind a toggle that reads as on. Read this before installing:
  openWakeWord's code is Apache-2.0, but its pre-trained models, `hey_jarvis`
  included, are CC BY-NC-SA 4.0 — non-commercial use only (on Python 3.12+ the
  installed wheel already bundles them). The loader selects the ONNX models, so
  prefer ONNX custom models. Client-side,
  the webclient shows a `zzz — say "<phrase>" to wake` status while asleep
  and a status-bar flip + short two-tone chime on `wakeword_state: awake`.

  Runtime control (settings panel, added after the initial deploy):
  `VOICE_WAKE_WORD`/`VOICE_WAKE_WORD_MODEL` are boot defaults only — the
  settings panel's "Wake word" block (checkbox + phrase dropdown, hidden
  entirely when `config_state.wake_word` is `null`, i.e. no websocket
  streamer wired) lets a session flip the gate on/off and pick a different
  pretrained phrase without a restart. The checkbox sends
  `config_set {wake_word: bool}`; `true` also calls `WakewordGate.rearm()`
  so a previously fail-open detector gets one fresh load attempt. The
  dropdown sends `config_set {wake_word_model: name}`, validated by
  `WakewordGate.set_model()` against `available_models()` (or an existing
  `.onnx`/`.tflite` path) before swapping and re-arming. Either change
  broadcasts a fresh `wakeword_state` (now also emitted with `state: "off"`
  when disabled) to every connected client, so a toggle from one device is
  reflected on all of them. `WakewordGate.available_models()` lists
  openWakeWord's `resources/models` directory (same layout on 0.4.x and
  >=0.5), strips the `_vX.Y`/extension suffix, and excludes the non-wake-phrase
  files (`melspectrogram`, `embedding_model`, `silero_vad`, `timer`,
  `weather`) — this is the custom-model seam: drop a trained `.onnx` into
  that directory and it auto-appears in the dropdown next time the panel
  refreshes, no code change needed.

- `think_filter.py` (new) — `speech_to_speech/think_filter.py`. Defines
  `ThinkTagFilter`, a dependency-free (stdlib only) stateful streaming
  suppressor for literal `<think>...</think>` reasoning spans. Some local
  reasoning models (e.g. `reasoning-qwen36-27b-mtp` behind llama.cpp) emit
  their reasoning as `<think>...</think>` in the regular chat-completions
  `content` field even with `chat_template_kwargs.enable_thinking=false` —
  probed live: `content` was `"<think>\n\n</think>\n\nHi there friend"`.
  Without filtering, this reasoning text is spoken by TTS. `feed(text)`
  streams a chunk through and returns the safe-to-emit portion (a tag can
  straddle a chunk boundary, so a partial-tag prefix is buffered across
  calls); `flush()` is called once at stream end and returns any buffered
  prefix that turned out to be innocent text (an unclosed `<think>` is
  suppressed instead, since it was reasoning that never finished). Also
  swallows the leading newline run right after a closed think span so TTS
  doesn't see a leading blank chunk. No `speech_to_speech` import, so it (and
  `test_think_filter.py`) is importable/testable standalone.

- `chat_completions_language_model.py` (new) —
  `speech_to_speech/LLM/chat_completions_language_model.py`. Wires
  `ThinkTagFilter` into `ChatCompletionsApiModelHandler`: `_iter_stream_events`
  runs one filter instance per streamed response, feeding each delta's raw
  text through it and only accumulating the *filtered* piece into `raw_text`
  (the flush remnant is folded in the same way) before yielding a
  `TextDelta` — so `raw_text`, which becomes the `AssistantMessage` written
  back to conversation history, never contains a think span either; the
  model would otherwise re-read its own suppressed reasoning as context on
  every later turn, and an all-thinking response would silently store
  thinking while speaking nothing. The existing `if raw_text.strip():`
  guard then naturally skips emitting an `AssistantMessage` at all for a
  response that was 100% reasoning. `_iter_response_events` (non-streaming)
  runs the whole response's text through a one-shot `feed()` + `flush()`
  before yielding it, so both the `AssistantMessage` and `TextDelta` there
  are filtered identically. `_serialize` also wraps its return through
  `voice_rules.apply_system_rules` then `phone_context.apply_ambient` (both
  below) — the only other change to this file.

- `voice_rules.py` (new) — `speech_to_speech/voice_rules.py`. Pipeline
  invariant, not a persona setting: probed regression is qwen3.6 in no-think
  mode collapsing answer length as chat history grows (27 completion tokens
  for a 400-word ask vs 415 with a system-prompt line telling it to answer
  completely). The fix was first tried as a runtime persona edit, which is
  the wrong layer — a persona author has no way to know they need an
  anti-truncation instruction, and every persona (and every brain swap)
  would otherwise have to carry it individually. `apply_system_rules()`
  instead appends (or inserts) a short system-level instruction onto the
  serialised message list at request-assembly time in
  `ChatCompletionsApiModelHandler._serialize`, invisible to the persona
  editor and applied to every brain. `VOICE_SYSTEM_RULES` overrides the
  built-in `DEFAULT_RULES` text; the special value `off` (case-insensitive)
  disables it entirely; unset/blank falls back to `DEFAULT_RULES`. Never
  mutates the `Chat`-owned message list/dicts (copies before modifying);
  idempotent (skips re-appending if the rules text is already present in
  the system content) and dependency-free (stdlib only, no
  `speech_to_speech` import), like `think_filter.py`.

- `device_persona.py` (new) — `speech_to_speech/device_persona.py`. The
  device persona tier: a persona, voice, answer length (`short`/`middle`/
  `unhinged`) and optional speaker map that apply only to the device that set
  them (`config_set` with `persona_scope: "device"`, keyed by the sender's
  `client_hello` device id, persisted in the persona store). A device with an
  entry runs its turns on its own runtime config: its own conversation thread
  and its persona as the instructions; every other client keeps the shared
  config untouched. Also holds the global answer-length lever (`config_set
  {verbosity}`, unset by default: no line, unchanged requests). Stdlib only;
  the caller passes the turn origin in. Protocol:
  `docs/contracts/ws-client-protocol.md` *Device persona tier*.

- `reminders.py` (new) — `speech_to_speech/reminders.py`. Reminders and a
  simple list kept server-side in one JSON file (`VOICE_REMINDERS_FILE`),
  scoped to the asking device when it has a device persona, else shared. A
  daemon thread fires due reminders as `reminder` frames to that device (held
  and sent `late` on its next hello when it is away), speaks them when the floor
  is quiet, and sends `reminders_upcoming` so a sleeping device can set its own
  wake timer; `reminder_ack` closes or snoozes one. Also the time-word resolver
  ("at 2", "in 20 minutes", "tomorrow morning"). Stdlib only. Protocol:
  `docs/contracts/ws-client-protocol.md` *Reminders*.

- `glance_cards.py` (new) — `speech_to_speech/glance_cards.py`. Renders the
  small dark answer cards (weather, calendar, reminders, the list) as 466x466
  JPEGs with Pillow, laid out inside the circle for a round screen.
  `client_media.send_card` delivers them as `image_begin` with `source: "card"`.

- `speaker_tags.py` (new) — `speech_to_speech/speaker_tags.py`. For a device
  persona with several speakers: splits the streamed reply on `[Name]` tags
  into per-speaker segments (each spoken in that speaker's voice by
  `RemoteSpeechTTSHandler`, preceded on the wire by a `speaker` frame) and
  guarantees no bracket is ever spoken or shown, whatever shape the model
  writes the tag in or however the stream splits it. Stdlib only.

- `voice_affect.py` (new) — `speech_to_speech/voice_affect.py`. Per-turn
  affect instruct seam The brain prefixes each
  reply with a short delivery note, `[affect: what this moment is - how it
  should sound]`; `TurnAffectTracker.feed()` strips the marker before the
  text reaches the client transcript or the TTS, and the note rides the
  `TTSInput` message (as `AffectTTSInput.affect`, a subclass defined in
  `lm_output_processor.py`) to `RemoteSpeechTTSHandler`, which sends it as
  the OpenAI `/v1/audio/speech` `instructions` field for that one request.
  Identity stays frozen by the backend's voice preset; only delivery is
  conditioned — "freeze identity, condition delivery".
  `VOICE_AFFECT` gates it and is **off by default**: unset/blank/`0`/`off`
  disables it entirely (byte-identical behaviour to not having it), `1`/`on`
  injects the note rule, `words` additionally asks the brain to write the
  reply in the register its own note names. Anything else fails closed to
  `off`.
  `VOICE_AFFECT_CUE=full` (default `short`) asks the brain to write the
  "how it should sound" half as emotion, pace, pitch, energy and emphasis
  (the form VoxCPM2 was trained on; the length limit becomes twenty-five
  words). `VOICE_AFFECT_TAGS` (default empty = off; needs `VOICE_AFFECT` on) is
  a comma-separated list of inline sound tags without brackets, e.g.
  `laughing,sigh,breath`; the brain may put at most one in a reply, and
  `voice_affect.strip_tags()` removes them from the text sent to clients so
  only the TTS receives them. Invalid names are dropped with a warning.
  Both leave the rule text and the client text byte-identical when unset.
  An operator-set `instructions` (via `--remote_speech_instructions` or a
  live `config_set {speech_style: ...}`) always WINS over the per-turn
  affect — `speech_style` is surfaced in the cockpit panel and silently
  overriding it every turn would make the panel lie. A backend declaring
  `accepts_instructions: false` still receives nothing, as before.
  `--remote_speech_style_channel prefix` (default `instructions`) is for servers
  whose style control lives in the text, such as VoxCPM2 on audio.cpp, which
  ignores `instructions`: the style is sent as `(style)` at the start of the
  input instead (per-turn note: the part after its last ` - `; operator value:
  whole; parentheses stripped), and `accepts_instructions` is not consulted.
  `--remote_speech_extra_body '<json>'` merges a JSON object verbatim into the
  request (e.g. `{"options": {"guidance_scale": 3.0}}`); `model`, `input`,
  `voice`, `response_format`, `stream_format` and `instructions` are refused.
  The extracted note is sanitised before it can reach the wire (control
  characters collapsed, capped at 120 chars on a word boundary).
  ⚠ The marker is extracted at the `LLMResponseChunk` boundary, but the LM
  layer sentence-splits with nltk *before* that — a note containing a full
  stop straddles two chunks at `--stream_batch_sentences 1`, and both halves
  would be spoken aloud. Hence two defences: the rule text forbids a full
  stop inside the brackets, and `feed()` holds back an unclosed `[affect:`
  opener across chunks, mirroring `think_filter.py`'s straddle handling
  (dropping a still-open fragment at turn end rather than speaking it, and
  releasing it verbatim past 200 chars so ordinary user text is never
  swallowed).
  Measured 2026-09-13 on the live brain and TTS: marker compliance 85/85,
  the word "affect" never leaked into a reply (0/24), 70 real brain turns
  replay clean. With the spoken text held identical (n=20/arm), the instruct
  buys **+12% duration** and a register shift — it is a DELIVERY channel,
  not an event generator.
  Dependency-free (stdlib only, no `speech_to_speech` import), like
  `voice_rules.py`/`think_filter.py`.

- `client_status.py` (new) — `speech_to_speech/client_status.py`. Per-device
  status reported by clients: `{"type":"client_status","device":..,
  "battery_pct":..,"charging":..,"external_power":..}` text frames, kept
  per device name (at most 8, oldest dropped) and merged onto the previous
  report. `note_input(client_id)` records whose audio or push-to-talk came
  last; `disconnected(client_id)` marks that client's devices gone (kept an
  hour, spoken as "not connected now"). `describe()` feeds the always-armed
  `get_device_battery` voice tool, and appends the web app's battery from
  `phone_context` when it is under 30 minutes old. Dependency-free.
  `VOICE_CLIENT_STATUS=off` disables it. Wired into
  `websocket_streamer.py` (frame, input notes, disconnect).

- `phone_context.py` (new) — `speech_to_speech/phone_context.py`. Ambient
  phone context: the webclient (shipped separately) sends opt-in
  `{"type":"phone_context", "lat":.., "lon":.., "accuracy":.., "tz":..,
  "battery_pct":.., "charging":..}` text frames over the existing
  WebSocket. Motivation: the model spun 14 tool rounds trying to guess the
  user's location for an air-quality question — this makes location
  ambient instead. `update(data)` validates each field independently
  (type/range checks; an invalid field is dropped, not fatal to the rest of
  the payload) and merges it onto a module-level last-known-state dict
  under a `threading.Lock` (the WebSocket thread writes, the LLM thread
  reads). `location(max_age_s=1800)` returns `(lat, lon)` or `None` if
  stale/unset; `snapshot()` returns a copy for future tools/UI;
  `ambient_line()` builds "The user's approximate location is {place};
  their local time is {HH:MM} ({tz})." — `{place}` is reverse-geocoded via
  Nominatim (`requests`, imported lazily inside the geocode helper only, so
  the module itself stays dependency-free like `voice_rules.py`), cached
  in-module by coords rounded to 3 decimals, and fails soft to "latitude
  X, longitude Y" on any network error; the time clause is omitted
  entirely if `tz` is unset or not a valid zoneinfo key. `apply_ambient()`
  mirrors `voice_rules.apply_system_rules`'s copy-don't-mutate,
  append-to-system-message contract and is wired into
  `ChatCompletionsApiModelHandler._serialize` right after
  `apply_system_rules`. `VOICE_PHONE_CONTEXT=off` (case-insensitive)
  disables the whole feature: `update()` becomes a no-op and every reader
  returns `None`, even for state stored before the toggle flipped.
  `websocket_streamer.py` routes `type == "phone_context"` frames straight
  to `update()` via `asyncio.to_thread` (fire-and-forget, no reply frame).
  `voice_tools.py`'s `get_weather` tool gained an optional `place`: an
  omitted/empty place now falls back to `phone_context.location()` and
  skips geocoding (goes straight to the forecast call); if neither a place
  nor a stored location is available, the runner returns the same "I need
  a place name for the weather." wording `execute()`'s generic
  missing-required-arg path used to produce, since `get_weather`'s
  dispatch-table entry is no longer `required` (that auto-refusal would
  otherwise fire before the runner's fallback ever runs).

- `transcript_buffer.py` (new) — `speech_to_speech/transcript_buffer.py`.
  Server-side history replay: a browser that reconnects (phone screen lock,
  backgrounded tab, reload) used to see an empty history rail even though
  another connected screen had the whole conversation (see "One
  conversation, many screens" in the top-level README). `TranscriptBuffer`
  mirrors the webclient's own `transcription_completed` /
  `assistant_text` pairing logic one event behind, keeping the last N
  completed turns (`{"user", "assistant", "ts"}`) in a
  `collections.deque(maxlen=N)` — held in server memory only, cleared on
  restart. `websocket_streamer.py`'s `_send_loop` feeds it every broadcast
  text payload right before the fan-out; `_handle_client` sends the buffer's
  `history_replay` frame to a newly-joined client only (not broadcast) right
  after it's added to `self.clients`, best-effort. Both run in the
  streamer's single asyncio event loop thread, so no lock is needed.
  `VOICE_HISTORY_REPLAY=off` (case-insensitive) disables the feature
  entirely; `VOICE_HISTORY_REPLAY_TURNS` sets N (default 50, matching the
  webclient's own `HISTORY_CAP`). On the client, `webclient/index.html`
  applies a `history_replay` frame only when `conversationHistory` is
  empty (fresh load / lost JS state) — a WS reconnect without a page
  reload already has the turns in memory, so this avoids duplicating them.
  Dependency-light like `voice_rules.py`/`phone_context.py` (no
  `speech_to_speech` import), importable/testable standalone.

- `backchannel.py` (new) — `speech_to_speech/backchannel.py`. Lexical
  acknowledgement classifier: a short reply over a speaking assistant is
  tiled from acknowledgement phrases (`yeah`, `mm hm`, `i see`, etc.). Only
  meaningful while the assistant is speaking; when silent, `"yeah"` is an
  answer, not an acknowledgement. Reimplemented from the idea in
  `speakrail/speakrail` (Apache-2.0) — the phrase list is changed materially
  and the module carries no third-party code, so `NOTICE` is untouched.
  Dependency-free (`re` + `__future__` only, no `speech_to_speech` import),
  importable/testable standalone like `voice_rules.py`. Not imported by
  anything yet; the barge-in decision will use it.

- `floor_state.py` (new) — `speech_to_speech/floor_state.py`. Who holds the
  floor right now: per-client playback state (fed by the client's
  `playback` start/end/cut frames), the user's speech state (the VAD's
  `speech_started` / `speech_stopped` events) and the time audio was last
  sent. `mutual_quiet_s()` is how long neither side has been talking. Stdlib
  only, thread-safe, injectable clock; observe-only. `websocket_streamer.py`
  owns one instance (`floor_state`). With `VOICE_OVERLAP_OBSERVE=1` (and the
  echo gate on `observe`/`on`), mic frames from a client that reports it is
  playing a reply are scored by the echo gate under `phase=playback` and
  never queued; every `playback` start also stamps a `TURN_HEARD` line
  (`turn_stats.mark_heard`). `examples/echo_gate_report.py` tabulates the
  playback-phase calibration lines per window.

## Why there is no shared helper module

Modules in this pack do import each other, usually by their installed
name — `from speech_to_speech import brain_lanes`, `from
speech_to_speech.think_filter import ThinkTagFilter` — with some relative
sibling imports (for example `from .agent_names import ...`), and never from `patches`. `patches/test_apply_pack.py` enforces that every such
sibling import names a module `apply.sh` actually ships, and that no shipped
module imports the `patches` package. What there deliberately is not is a
`_utils.py` / `_env.py` for the small things several of them do alike.
Three reasons, in order of how expensive it is to learn them the hard way:

1. **The pack does not deploy to one place.** `apply.sh` copies these files
   into seven different packages — `$PKG/`, `$PKG/connections/`, `$PKG/LLM/`,
   `$PKG/TTS/`, `$PKG/STT/`, `$PKG/VAD/` and `$PKG/arguments_classes/`. No relative import spans those.
   The only import that would is `from speech_to_speech import ...`, which
   brings us to:
2. **Several modules are deliberately dependency-light** — no
   `speech_to_speech` import at all, so the module and its tests can be
   imported standalone (the tests do exactly that, via `from patches import
   ...`). A shared module reachable only through the framework package would
   trade that away for a few saved lines.
3. **`apply.sh` deploys via an explicit `cp` list.** A new file that isn't
   added to it is silently omitted at deploy, and the first thing that imports
   it crashes the service on restart. That is not hypothetical: it happened to
   `voice_clone.py` and was fixed in `d6d840f`.

So the duplication is a decision, not an oversight. The clearest case is the
fail-open numeric env parser, which exists three times over:

| | signature | why it differs |
|---|---|---|
| `echo_gate._env_number` | `(name, default, cast)` | parses ints as well as floats, so the caller passes the cast |
| `brain_control._env_seconds` | `(name, default) -> float` | only ever reads seconds |
| `wakeword_gate._env_number` | `(name, default) -> float` | only ever reads a threshold |

Note that the first and third share a *name* but not a *signature* — they are
independent copies, not one function in two places, and nothing keeps them in
lockstep. **What they share is a contract, and that is what to keep
consistent:** an unparseable value logs a warning naming the variable and the
default it fell back to, and then carries on. It never raises. Every one of these is read where a raise would be
fatal — `EchoGate()` and `WakewordGate()` are both constructed unguarded in
`WebSocketStreamer.__init__`, so a typo in a hand-edited systemd drop-in must
not be able to stop the assistant from booting. Where a value can be parsed
later instead, do that (`_WSS_PORT_RAW` stays a string until it is inside the
TLS try-block).

The HTTP clients are deliberately not consolidated: the `httpx` call sites are one-liners whose timeouts are chosen per
site — 5.0 s for an optional agent-delegate MCP call (`hermes_cockpit.py`), 2.0 s for a QMD
query and 1.5 s for a health probe (`voice_tools.py`), 3.0 s for a brain
reachability probe (`brain_control.py`), and a streamed completion that
enforces its own total-duration watchdog instead (`VOICE_STREAM_MAX_S` in
`chat_completions_language_model.py`). There is no shared behaviour underneath
them, so a common client would add a fourth deploy path to save nothing.

## Files OUTSIDE the package (survive reinstall — not part of this pack)

- `$HOME/speech-to-speech/brains.json` — brain registry (label,
  base_url, model, availability, notes, optional `type` (a `brain_lanes.py`
  lane key that fills in `base_url`/`api_key_var`/`model` defaults for that
  provider), optional `api_key`/`api_key_file`+`api_key_var`).

  `available` is configured intent — the user turned this lane on in the
  registry — and `_config_set`/the panel never mutate it. `reachable` (`true`
  / `false`, or `null` before anything has ever checked) is the orthogonal,
  observed half: the last time a probe actually hit the endpoint, did it
  answer. It updates on every switch attempt (success or failure) and on a
  debounced background sweep (`VOICE_BRAIN_PROBE_DEBOUNCE_S`, default 20s)
  kicked off whenever the panel opens (`config_get`) — the sweep runs on its
  own thread so opening the panel never waits on the network. An unreachable
  brain stays selectable in the UI, just dimmed with the last probe error:
  the entry may be stale, or a real endpoint may have come back up, so the
  panel never blocks a click on it.
- `<patchbay-repo>/webclient/index.html` — settings panel UI
  (gear button, brain radio list, persona textarea, reset-chat button). No
  protocol change was needed when switching LLM backends — the ws control-message shape is
  identical on both backends.

## Remote access / HTTPS (mic requires a secure context)

Browsers only allow `getUserMedia` (microphone access) on a "secure context" —
`https://` or `http://localhost`. Loading the cockpit over plain `http://` from
another device on your LAN (by IP or hostname) will silently fail to get mic
permission. Both halves of the stack — the static webclient and the pipeline's
WebSocket — need to run over TLS to fix this.

1. **Get a certificate the devices trust.** Browsers match the address you
   type against the certificate's *Subject Alternative Name* (SAN), not its
   CN, so the cert must list the exact LAN IP or hostname you will open.
   Either use a certificate from a reverse proxy you already run (step 5),
   or [mkcert](https://github.com/FiloSottile/mkcert), which writes the SAN
   for you and creates a local CA:

   ```bash
   mkcert -install
   mkcert <lan-ip-or-hostname>   # e.g. mkcert 192.0.2.50
   ```

   This produces a `<name>.pem` (cert) and `<name>-key.pem` (key) in the
   current directory. Install mkcert's CA (`mkcert -CAROOT` shows where it
   is) on each phone or tablet that will connect — without that, the device
   sees an untrusted certificate.

   A self-signed `openssl` cert also works for a desktop browser, as long as
   it carries a SAN:

   ```bash
   openssl req -x509 -newkey rsa:2048 -nodes -days 365 \
     -keyout key.pem -out cert.pem -subj "/CN=<lan-ip-or-hostname>" \
     -addext "subjectAltName=IP:<lan-ip>"   # or DNS:<hostname>
   ```

   Clicking through a certificate warning is not a reliable way to get a
   secure context: browsers won't offer PWA install behind one (README
   *Install as an app*), the WebSocket on the second port needs its own
   click-through, and phones are the least forgiving. Prefer a trusted cert.

   Keep the key outside `webclient/` — `serve.py` serves every file in that
   directory.

2. **Serve the webclient over HTTPS** using the cert pair, bound beyond
   loopback so other devices can reach it (`serve.py` defaults to
   `127.0.0.1`; read README *Who can connect* first):

   ```bash
   python3 webclient/serve.py --host 0.0.0.0 --certfile cert.pem --keyfile key.pem
   ```

3. **Point the pipeline's WebSocket at the same cert pair** via env vars
   before starting the `speech-to-speech` service (which must also be
   started with `--ws_host 0.0.0.0` or a LAN address — the TLS listener
   binds the same host as the plain one):

   ```bash
   export VOICE_WS_CERTFILE=/path/to/cert.pem
   export VOICE_WS_KEYFILE=/path/to/key.pem
   # export VOICE_WSS_PORT=8443   # optional, this is the default
   ```

   When both are set, `websocket_streamer.py` starts a second, TLS-wrapped
   listener on `VOICE_WSS_PORT` alongside the existing plain-`ws` listener
   (which keeps running unchanged for `localhost`/http use) — the same cert
   pair from step 1 works for both the webclient and the WebSocket. If the
   cert fails to load, the service logs the error and continues serving
   plain `ws` only; a bad cert never takes down the voice pipeline.

4. **Make sure the client dials the port the server is listening on.** This
   is the one step that used to be silently missing, and it is the trap worth
   reading twice: **`VOICE_WSS_PORT` is server-side configuration the browser
   cannot see.** If the two disagree, the page loads fine, the mic permission
   prompt succeeds, and the socket simply never connects.

   With no configuration, the webclient derives the socket URL from its own
   address: `wss://<page-host>:8443` when the page is HTTPS, and
   `ws://<page-host>:8765` when it is HTTP. Those match the pipeline's
   defaults, so if you left `VOICE_WSS_PORT` alone there is nothing to do.

   If your socket is anywhere else — a different port, a different host, or
   behind a reverse proxy — tell the client explicitly. Two equivalent ways:

   - **Settings panel → "Server socket URL"**, e.g.
     `wss://192.0.2.50:9443`. Stored in that browser's `localStorage`;
     "Use default" clears it and returns to the derived URL.
   - **`?ws=` query parameter**, e.g.
     `https://192.0.2.50:8771/?ws=wss://192.0.2.50:9443`. Treat
     `?ws=` links as trusted configuration: it is persisted, so later visits keep
     using it, and it changes where this browser sends microphone audio, shared media
     and enabled phone context. Check the destination before opening a link.

   A failed connection now names the URL it tried and the likely cause, both
   in the diagnostics log and next to that settings field. **There is
   deliberately no fallback from `wss://` to `ws://`**: an HTTPS page is
   forbidden by the browser's mixed-content rules from opening a plain `ws://`
   socket, so a fallback could only ever fail more slowly and with a worse
   error message.

5. **A reverse proxy is a fine alternative to native TLS.** If something
   already terminates TLS in front of the box — Tailscale Serve, Caddy,
   nginx — you can skip `VOICE_WS_CERTFILE`/`VOICE_WS_KEYFILE` entirely and
   have the proxy forward a public port to the plain listener on
   `localhost:8765`. The same rule applies: whatever port the proxy publishes
   is the port the client must dial, so either publish `8443` (the client's
   default for HTTPS pages) or set the socket URL as in step 4. For example,
   this pair serves the page at the root and the socket on the default port,
   with no certs configured on the pipeline at all:

   ```bash
   tailscale serve --bg --https 443 http://localhost:8770
   tailscale serve --bg --https 8443 http://localhost:8765
   ```

   **Pick one or the other on a given port — they collide.** If a proxy is
   already publishing `8443` and you also set `VOICE_WS_CERTFILE`/
   `VOICE_WS_KEYFILE`, the native listener cannot bind and you get exactly one
   line in the journal before the service carries on without it:

   ```
   ERROR - WebSocket TLS listener failed to start ([Errno 98] error while
   attempting to bind on address ('0.0.0.0', 8443): address already in use);
   continuing plain-only
   ```

   That is deliberate — a port clash must not take the voice pipeline down —
   but it is quiet, and the symptom shows up somewhere else entirely: pages
   reached *through* the proxy keep working (the proxy is still serving
   `8443`), while a device that reaches the box by an address the proxy does
   not answer on — its LAN IP, typically — dials `wss://<lan-ip>:8443` and
   finds nothing. Same page, same browser, different address, opposite result.
   If you want both, move the native listener with `VOICE_WSS_PORT` and tell
   the client where it went (step 4). **Check for this line after any change
   to TLS configuration**; nothing else reports it.

6. **`localhost` needs none of this** — plain `http`/`ws` on `localhost` is
   already a secure context, so the mic works there with no cert setup at
   all.

## Re-applying

```bash
bash <patchbay-repo>/patches/apply.sh
sudo systemctl restart patchbay
systemctl is-active patchbay     # prints: active
```

(With the user units from `SETUP.md` step 6, use `systemctl --user` instead
of `sudo systemctl` here and below.)

`apply.sh` locates the current `speech_to_speech` package directory via the
active venv's Python (`import speech_to_speech; ... __file__`) — since
`$INSTALL_DIR` is an editable install, this resolves
straight to the repo's `src/speech_to_speech`, so a `pip install` of new deps
never wipes these edits (only a `git checkout` of the files `apply.sh`
manages would).
Safe to re-run any number of times.

**A plain run deploys.** Because that resolution lands on the live source
tree, there is no separate staging step — `apply.sh` with no arguments writes
straight into the running install. Two flags exist so you never have to find
that out the hard way:

```bash
bash patches/apply.sh --dry-run              # preview; writes nothing

# write somewhere else entirely -- every package subdirectory must exist first
stage=$(mktemp -d)
mkdir -p "$stage"/{connections,LLM,TTS,STT,VAD,arguments_classes}
bash patches/apply.sh --dest "$stage"
```

`--dry-run` prints one line per file marked `new`, `unchanged`, or
`OVERWRITE`, so you can see exactly what a real run would clobber before it
does. `--dest DIR` (or `DEST=DIR`) skips the venv resolution altogether and
writes to `DIR` — use it to stage a candidate pack anywhere that isn't
production. The two compose; `--dry-run --dest DIR` previews against an
arbitrary tree.

Both a real run and a dry run pre-flight the whole file list first — every
source file and every destination subdirectory — and abort having copied
**nothing** if any are missing. Without that, a missing file aborts partway
through and leaves a half-applied tree that looks fine until the next
restart.

## Rollback

The patch pack is version-controlled, so rolling back is a checkout plus a re-apply.
`apply.sh` overwrites the upstream files it manages, so re-running it from an older
checkout restores that older state:

```bash
cd <patchbay-repo>
git checkout <previous-tag-or-commit>   # whatever you deployed last
bash patches/apply.sh
sudo systemctl restart patchbay
```

Re-applying an older pack leaves behind any file the newer pack added (and
`PATCH_VERSION`); those are new files, not upstream ones, and are harmless until
something imports them. To go further and return the framework's own files to
pristine upstream, discard the overlay in the install tree (`$INSTALL_DIR` is an
editable checkout, so this is a plain revert). This does not delete the new,
untracked files `apply.sh` added; for a fully pristine tree, make a fresh
checkout with `setup.sh` into a new `INSTALL_DIR` and keep the existing one
until the new one works.

This throws away every uncommitted change under `src/speech_to_speech`, including
edits you made yourself, not only what `apply.sh` copied in. First run
`git -C "$INSTALL_DIR" status --short src/speech_to_speech`: if it lists changes you
did not get from `apply.sh`, stop and back them up (or ask the user) before going on.

```bash
cd "$INSTALL_DIR"                       # default ~/speech-to-speech-main
git checkout -- src/speech_to_speech
sudo systemctl restart patchbay
```

`apply.sh` already saves the files it is about to overwrite, as
`/tmp/pipeline-backup-<stamp>.tar.gz`, and prints the exact restore command. That
archive holds paths relative to the package directory, so restore it with the
`-C` destination `apply.sh` printed (the `src/speech_to_speech` directory), not
`$INSTALL_DIR`.

Before a risky deploy you can also snapshot the whole trees, under a different
name so the two kinds of archive are not confused:

```bash
tar czf /tmp/install-root-backup-$(date +%Y%m%d-%H%M%S).tar.gz -C "$INSTALL_DIR" src/speech_to_speech
tar czf /tmp/webclient-backup-$(date +%Y%m%d-%H%M%S).tar.gz -C <patchbay-repo> webclient
```

To restore those snapshots, extract each back over the same tree and restart:

```bash
tar xzf /tmp/install-root-backup-<stamp>.tar.gz -C "$INSTALL_DIR"
sudo systemctl restart patchbay

tar xzf /tmp/webclient-backup-<stamp>.tar.gz -C <patchbay-repo>
sudo systemctl restart voice-webclient    # only if you serve it as a unit
```

Note that `brains.json`, `persona.json`, `model_overrides.json` and `voices/` live in the
sidecar directory (see above) and are deliberately untouched by any of this — a rollback
never discards your configuration or your cloned voices.
