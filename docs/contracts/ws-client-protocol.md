# WebSocket client protocol

What a non-browser client must speak to act as a voice client for this agent. Everything —
VAD, STT, LLM, tools, persona, wake word, TTS — runs server-side; a client is a microphone,
a speaker, and a socket.

Authority for this document is `patches/websocket_streamer.py`. `webclient/index.html` is the
reference implementation, but most of it is cockpit UI; the audio path is a small subset.

## Transport

One WebSocket carries **both** binary and text frames. Default `ws://HOST:8765`.

- **Binary frames** are audio, in both directions. Nothing else is ever binary.
- **Text frames** are JSON objects with a `type` discriminator. The field is `type`, not
  `event_type`.

There is **no application-level login**. The socket is usable as soon as it opens. Clients may
send an optional `client_hello` before audio to declare stable device identity and capabilities;
servers that do not know this frame ignore it. The network is the entire perimeter. Do not expose
this port outside a trusted network.

The WebSocket **upgrade itself can be refused with HTTP 403** before the socket opens: a `Host`
header that is not allowed gets body `host not allowed`, an `Origin` header that is not allowed
gets body `origin not allowed`. Check both when a client cannot connect.

Origin-based restriction (`VOICE_WS_ORIGINS`) exists but is a browser defence — it keys off the
`Origin` header. A native client sends none, and is covered by the `-` allowlist entry. If an
operator has set `VOICE_WS_ORIGINS` without including `-`, native clients are rejected — this is
the first thing to check when a non-browser client cannot connect but the browser can. The Host
allowlist (the DNS-rebinding guard; see README *Who can connect*) is separate and applies to
every request.

## Turn-taking belongs to the server

The server ends a turn when **its own VAD** sees `min_silence_ms` of quiet. The VAD has no concept
of a client-side control — a push-to-talk button, a tap-to-stop, anything — so a client that holds
the floor must say so with the `ptt` message (below). Without it, the server ends a turn mid-hold
whenever the speaker pauses for `min_silence_ms` (300 ms on the reference deployment; the upstream
default of 64 ms is shorter than an ordinary pause between words).

**`ptt` hold.** Send `{"type":"ptt","state":"down"}` when the user presses and
`{"type":"ptt","state":"up"}` when they release. While a connection's hold is `down`, silence does
not end the turn: the server withholds the pauses from the VAD, so speech before and after a pause
is one turn. On `up` the server ends the turn at once by feeding the VAD silence, the same path
silence takes. A hold the client never releases is dropped when the socket closes, and in any case
after 120 s, after which the VAD behaves normally. A hold with no speech in it produces no turn,
as before. Servers with `VOICE_PTT_HOLD=0`, and older servers, ignore the frames, so sending them is
always safe. A client that never sends `ptt` (wake word, open mic, native clients) gets exactly the
old behaviour: the VAD alone ends turns.

Still true: a client may end a turn deliberately by **sending silence** — the VAD counts samples,
not wall-clock time, so writing `min_silence_ms` worth of zero bytes closes the turn at the moment
the user chose. The webclient sends `up` first and then about one second of zeros, so it works
against servers without the hold.

## Audio

Both directions use the same format. There is no header, no container, no negotiation, for
every client except one that has negotiated full duplex (see below) — and that uplink is optional:

| | |
|---|---|
| Encoding | signed 16-bit PCM, little-endian |
| Channels | 1 (mono) |
| Sample rate | 16000 Hz |

**Uplink** (client → server): write raw PCM into binary frames at whatever cadence suits the
capture buffer. The server keeps a per-client remainder buffer and re-chunks the stream into
512-sample (1024-byte) VAD frames, so **frame boundaries need not align to anything** and no
samples are dropped across frames.

**Downlink** (server → client): TTS audio, same format. The server buffers to at least 3200
bytes (100 ms) before sending, then flushes whatever remains when its queue drains — so chunk
sizes are uneven and a client must treat the stream as continuous, not as one-message-one-
utterance. Play gaplessly by scheduling each chunk after the previous one ends.

### Half-duplex is the default

Full duplex is an optional mode available only when the server was started with `VOICE_TYGER_URL`
(see `services/tyger/README.md`). A client enables it with `{"type":"duplex","on":true}`; the
server answers `{"type":"duplex_state","state":"live"}` (or `"degraded"` when the sidecar is
unreachable and retries). While `live`, the client keeps capturing during playback and prefixes
every uplink binary frame with a 12-byte little-endian header, `<4sii`: the ASCII tag `TYG1`, the
id of the reply being played (0 when none) and the sample offset within that reply. The client
also reports `{"type":"playback","state":"start"|"end"|"cut"}` as its speaker starts, finishes or
is cut off. Legacy and ordinary push-to-talk clients never negotiate this and keep sending raw PCM
with the half-duplex discipline below.

A client that keeps its microphone open while playing assistant audio will feed that audio back
and the agent will answer itself. The reference client is half-duplex: capture is suppressed
while playback is in flight. Implement the same discipline.

The server has an optional acoustic echo gate (`patches/echo_gate.py`, `VOICE_ECHO_GATE`), off and
inert when unset — but a deployment may set it, so its state is not something a client can assume
either way. Do not rely on it. A native client with a speaker and mic in the same handset should
attach the platform's own echo canceller (on Android, `AcousticEchoCanceler` with a
`VOICE_COMMUNICATION` capture source) rather than suppressing playback while capturing: muting the
output starves any canceller of the reference signal it subtracts, which makes echo harder to
cancel, not easier.

### Session is shared, not per-connection

Every connected client feeds the same input queue, and TTS reply audio is broadcast to *all* of
them. When a valid `client_hello` identifies the origin of a turn, image cards are sent to that
device and clients that opted into mirroring. With no known origin, cards keep their legacy
broadcast behavior. Connecting does not open a private session — a phone joining while a browser
tab is open shares one conversation with it. A client must not assume reply audio answers only
the audio it sent.

Turn origin is selected from the client whose voiced audio or PTT press starts the turn. The
origin is released when the reply finishes or that socket closes, and expires after 30 seconds
without voiced audio or PTT activity. A turn started by a client without a valid hello has no device origin and
uses legacy broadcast/tool behavior. Reconnect-held image cards require the reconnecting hello
to repeat the original device ID, kind, and name. These fields are client claims rather than
authentication: LAN clients remain trusted to make honest claims, as before.

| Frame | Known origin | No known origin |
|---|---|---|
| `image_begin` / `image_chunk` / `image_end` | Origin if it has a screen and `images:true`, plus every `mirror:true` client. If the origin cannot show cards, send to connected clients that can. If the origin is temporarily disconnected, hold its card by `device_id` for up to 10 minutes; mirrors still receive it immediately. | Broadcast to every connected client, preserving legacy behavior. |
| `camera_request` | Send to the origin socket only when its effective camera is `own` or a phone relay reports `camera:true`; otherwise send nothing. | Broadcast to every connected client. |
| `image_begin` with `source: "card"` | Origin if it has a screen and `images:true`, plus every `mirror:true` client; otherwise nothing. | Not sent. |
| `reminder`, `reminders_upcoming` | Routed by the reminder's owner, not the turn: see *Reminders*. | Same. |
| `activity` | Broadcast to every connected client. | Broadcast to every connected client. |
| Reply audio | Broadcast to every connected client. | Broadcast to every connected client. |

`VOICE_MEDIA_ROUTE=all` restores card broadcasts. `VOICE_CLIENT_HELLO=off` ignores hello frames
and restores legacy routing and the unfiltered tool list.

## Reminders

The server keeps reminders and a simple list ("remind me at 2 to call Dana", "add milk to my
list"). A reminder asked for from a device that has its own device persona belongs to that device;
otherwise it is shared by every client. When one falls due:

- **Device reminder:** if that device has a socket open, it gets a `reminder` frame. If not, the
  reminder is held and sent with `late: true` right after the device's next valid `client_hello`.
- **Shared reminder:** broadcast to every connected client; with nobody connected, held for the
  first device that says hello.
- At the next free moment (no turn in flight on any client, nobody talking, nothing playing) the
  server also speaks `Reminder: <text>.` in the device persona's voice (shared: the current voice).
  It never interrupts; after ten busy minutes it stays silent. Reply audio is shared, so every
  connected client plays it.
  `VOICE_REMINDERS_SPEAK=off` disables the spoken line; the frame is always sent.
- A device with `images:true` also gets a reminder card (*Answer cards*).

**A device that sleeps.** The server cannot wake a device whose socket is closed. Every valid
`client_hello`, and every change, sends that device `reminders_upcoming`; keep its `due_ts` values,
set a local timer or RTC alarm for the soonest, and on waking alert locally and reconnect: the
server then sends the `reminder` frame (with `late: true` if it fell due while you were away). Use
the frame's `id` to avoid alerting twice.

**Acknowledging.** Send `reminder_ack {id, action: "done"}` once the user has seen it, or
`{id, action: "snooze", minutes: 10}`. Snooze works on a reminder that is still open (pending or
fired); one that was cancelled or marked done stays closed. A reminder that is never acknowledged
stays fired and is not re-sent; it is dropped after seven days.

**Known limit.** "Delivered" means the frame was handed to the device's open socket, not that the
device received it. A socket that dies in that instant loses the frame; the device still has the
reminder in its last `reminders_upcoming` and should alert from that.

## Answer cards

When the server itself answers a weather question, a calendar question (today, tomorrow, next) or a
reminder or list request, it also sends the asking client a small card: `image_begin` /
`image_chunk` / `image_end` with `source: "card"`, a 466x466 baseline JPEG like every other card.
The spoken answer does not change. Cards go only to the turn's origin when its hello says
`images:true` and declares a `screen`, plus `mirror:true` clients; a turn without a known origin
gets none. The layout follows the origin's `screen.round`: a round screen keeps everything inside
the inscribed circle. Cards are black with large white text, meant to be glanced at and replaced
by the next one; no `image_choice` answer is expected.

## Wake word

When the wake-word gate is enabled, incoming audio is scored for the wake phrase and **never
reaches the pipeline** until it fires, except when the detector itself fails while scoring: the gate then opens without a wake phrase, also for later connections, until the pipeline restarts. The wake word is not a microphone privacy control. A client streams continuously either way; the gate is
transparent.

Detection typically fires mid-utterance, and the remainder of that same breath flows through
normally on the next binary frame — so "hey jarvis, what's the weather" works as one breath.

State arrives as `wakeword_state` frames (below). A client that ignores them still works; it
just won't show the user whether the agent is listening.

## Client → server text frames

Only `config_get` is needed for a minimal client. The rest are optional capabilities.

| `type` | Payload | Purpose |
|---|---|---|
| `config_get` | — | Request a `config_state` snapshot. Send once on connect. |
| `client_hello` | `v`, `device_id`, `name`, `kind`, `screen`, `images`, `camera`, `speaker`, `mic`, `input`, `context`, `mirror`, optional `relay` | Optional device declaration sent on open before audio. `device_id` is stable (6-40 ASCII letters, digits, `_` or `-`); `name` is 1-24 letters, digits, spaces, `-`, `_`, apostrophe or period. `kind` is `wearable`, `desk_display`, `phone`, `browser` or `other`; unknown kinds become `other`. `screen` is `{w,h,round}` (dimensions 1-8192) or `null`; `images` and `camera` (`none` or `own`) describe client abilities. `input` contains `ptt`, `wake_word` or `open_mic`; `context` is `home`, `on_the_go` or `unknown`; `mirror` defaults false. A phone relay may amend it with `relay:{by:"phone",camera:boolean,context:"on_the_go"}`. On a local brain the declared `context` steers "here"/"local" questions: `home` uses the configured home place for weather and nearby (a phone fix is ignored), `on_the_go` uses a phone fix under 30 minutes old and otherwise asks for a place, `unknown` keeps the phone-then-home order. A valid repeat replaces the socket's prior declaration. Server kill switch: `VOICE_CLIENT_HELLO=off`. |
| `config_set` | one of the keys below | Change agent configuration. |
| `phone_context` | `lat`, `lon`, `accuracy`, `tz`, `battery_pct`, `charging` | Ambient device context, so tools can answer "what's the weather" without asking where you are. Opt-in. Server-side kill switch: `VOICE_PHONE_CONTEXT=off`. The server keeps ambient/weather freshness for 30 minutes; nearby places use this sender's fix only while connected and for a 10-minute disconnect grace. |
| `client_status` | `device` (string, 1-32 printable chars, required), `battery_pct` (0-100 or null), `charging` (bool), `external_power` (bool); all but `device` optional and merged onto the last report | This device's own state, kept per device name. Send it on connect and again whenever a field changes; while the socket stays open the last report stands. Answers "how is my battery" through the `get_device_battery` tool. Ignored by servers that do not know it. Kill switch `VOICE_CLIENT_STATUS=off`. |
| `camera_frame` | `data`: base64 JPEG | Latest camera frame for the `look` tool. Rate-limited server-side to 1/s, capped at 2 MB. |
| `screen_frame` | `data`: base64 JPEG | Same, for screen share. |
| `playback` | `state`: `start`, `end` or `cut`; `delay_ms` (`start` only) | Optional, metadata only, no audio. Tells the server when this client's speaker is actually playing a reply: `start` when the first chunk of a reply is scheduled (`delay_ms` = how far in the future it will sound), `end` once the last chunk has played out, `cut` when playback was stopped early (barge-in). Gives the server a heard-latency figure (`TURN_HEARD` in its log) and, with `VOICE_OVERLAP_OBSERVE`, brackets the window in which this client's mic frames are measured instead of queued. Frames are ordered with the audio on the same socket, so a mic frame sent after `end`/`cut` is never read as playing-phase. Servers that do not know it ignore it. The stall-fill clips and the wake chime never send it. |
| `ptt` | `state`: `down` or `up` | Push-to-talk hold. `down` on press, `up` on release (before any tail silence). While `down`, the server's silence rule cannot end the turn; `up` ends it. See "Turn-taking belongs to the server". Per connection; dropped on socket close or after 120 s. Ignored by servers without the feature. |
| `barge_in` | — | Send when the user takes the floor while a reply is playing or still being produced (a push-to-talk press does), **before** you flush your own playback and before the first mic frame. The server cancels the reply in flight — the LLM stream, the speech synthesis and the queued audio — re-opens the microphone, and answers with `audio_stop`. Nothing in flight: the server changes nothing and still answers `audio_stop`. From the moment you send it, **drop every binary frame you receive until `audio_stop` arrives**: frames are ordered on the socket, so everything before it is the cancelled reply and everything after it is new audio. Send it, and start dropping, only when the last `config_state` carried `barge_cancel: true`; otherwise behave as if the frame did not exist. Also release the drop after about 1.5 s in case an `audio_stop` is lost. |
| `reminder_ack` | `id` (the reminder's id), `action`: `done` or `snooze`, `minutes` (snooze only, 1-120, default 10) | Acknowledges a `reminder` frame: `done` closes it, `snooze` fires it again that many minutes from now. Only reminders this device can see (its own, or shared ones) are accepted; anything else is ignored. The sender gets a fresh `reminders_upcoming`. See *Reminders*. Ignored by servers without reminders. |
| `voice_clone_begin` / `voice_clone_chunk` / `voice_clone_end` | see `webclient/index.html` | Custom voice upload. Skip unless you need it. |

`config_set` keys, as handled by `_config_set` in `patches/brain_control.py`:

| Key | Value | Effect |
|---|---|---|
| `brain` | brain name from `brains.json` | switch the active brain (probed first); resets chat if it changed |
| `brain_model` | `{"brain": name, "model": id}` | per-brain model override; empty `model` clears it |
| `voice` | voice name | switch TTS voice (with `persona_scope: "device"`: this device's voice only, see below) |
| `voice_audition` | bool, with `voice` | `false` suppresses the spoken sample after a switch |
| `speech_style` | string | delivery instructions for a `remote-speech` TTS; an error on backends without that handle |
| `voice_delete` | custom voice name | delete a cloned voice |
| `persona` | text | persona text for the scope below |
| `persona_scope` | `"global"` (default), `"brain"` or `"device"` | which tier `persona` and `speakers` write; `"device"` also scopes `voice` and `verbosity` in the same frame (see *Device persona tier*) |
| `persona_mode` | `"custom"`, `"preset"` or `"inherit"` | with brain scope: which tier the active brain uses; with device scope only `"custom"` or `"inherit"` (clears the device entry) |
| `verbosity` | `"short"`, `"middle"`, `"unhinged"`, or `""` | without device scope: the global length lever for every turn that has no device tier (`""`, the default, adds nothing); with device scope: this device's level |
| `speakers` | object, name → voice id | the voices of a persona that speaks with several, for the tier `persona_scope` names (global, brain or device; see *Speakers*) |
| `wake_word` | bool | enable/disable the wake-word gate; `true` is refused when no detector is installed |
| `wake_word_model` | model name or `.onnx`/`.tflite` path | pick the wake phrase |
| `parrot` | bool | arm/disarm parrot mode (every turn spoken back verbatim, no LLM) |
| `discover_brains` | `true` | loopback scan for model servers; the ack carries `discovered_brains` |
| `reset_chat` | `true` | drop the chat history |
| `reload_tools` | `true` | re-probe and re-arm voice tools, including `VOICE_TOOLS_DIR` drop-ins |
| `permission_respond` | `{"id": ..., "approve": bool}` | answer an agent-lane approval request; handled on its own, other keys in the same frame are ignored |

Several keys may share one frame. `permission_respond` is checked first and, if present, is the
only key handled. Otherwise keys are applied in the order above; the first one that fails ends
processing with `ok: false`, and keys applied before it stay applied.

**Who hears about a change.** The requester always gets the `config_ack` (a full snapshot on
success; a `permission_respond` answer is the exception: its ack carries only `ok` and a
`permission_respond` object, so keep your existing state when you receive it). Other connected clients only learn of a change the server *broadcasts*:

- `brain_model`, `parrot`, `voice_delete`, and a finished voice clone broadcast a fresh
  `config_state` to every client.
- `wake_word` and `wake_word_model` broadcast a `wakeword_state` frame to every client.
- `brain`, `voice`, `speech_style`, `persona*`, `verbosity`, `speakers`, `reset_chat`, `reload_tools`,
  `discover_brains` and `permission_respond` answer the requester only. Another screen sees
  those on its next `config_get`.
- A `config_get` also starts a background reachability probe of the configured brains, which
  broadcasts a `config_state` if a brain's reachability changed, and (when the agent lane is
  wired) pushes a fresh `cockpit_state` to every client.

### Other client frames

| Frame | Fields | Effect |
|---|---|---|
| `capabilities_request` | `v: 1` | The server answers this socket only with `{"type":"capabilities","v":1,"agent_name":...,"entries":[...]}`: a fixed catalogue of example phrases, not a live list of what is installed. |
| `image_choice` | the card `id` and the choice | The server only logs it. |
| `places_refresh` | — | Start a local-map update; answered with a `config_ack` and later `config_state` changes. Refused if no local map is configured. |
| `memory_list`, `memory_add`, `memory_edit`, `memory_confirm`, `memory_dismiss`, `memory_set_kind`, `memory_forget`, `memory_restore`, `memory_undo`, `memory_set_enabled` | per frame (`text`, `tier`, `enabled`, ...) | The Memory panel's operations; answered with a `config_ack` whose `memory_result` holds the outcome. Any connected client can use them. |

Server image frames: `image_begin`, then `image_chunk` (`id`, `seq`, `data` base64), then
`image_end` (`id`, `sha256` of the JPEG).

### Device persona tier

`config_set` with `persona_scope: "device"` writes a persona that applies **only to the device that
sent it**: the device named by that socket's last valid `client_hello` (the server takes the id from
the hello, not from the frame; without a hello the frame is refused). Other clients keep the
brain/global chain and see no change apart from the read-only `device_personas` list.

- `persona` (non-empty text) creates or replaces the device's persona; `persona: ""` or
  `persona_mode: "inherit"` removes the whole entry (voice, verbosity and speakers with it).
- `voice`: a voice id the TTS backend knows, or `""` for the server's current voice. It never
  changes the global voice. Needs a TTS backend that takes a voice per request (`remote-speech`);
  others refuse a non-empty value.
- `verbosity`: `short` (one to three sentences), `middle` (default: a few conversational
  sentences) or `unhinged` (fully in character, as long as the character wants, facts intact).
- `speakers`: see below; `{}` or `null` clears.
- At most 16 devices hold an entry; a new one replaces the least recently used (logged).
- A frame that changes only `voice`/`verbosity`/`speakers` needs an existing entry.
- All fields are checked first; on any error nothing is applied (`ok: false`).

While a device has an entry, its turns run on **their own conversation thread**: the character
never sees another persona's replies and its replies never enter the shared conversation. Changing
the persona text or the speakers, or `reset_chat` from that device, empties the thread; clearing the
entry drops it and the device's next turn is back on the shared conversation. The transcript
(`history_replay`, `assistant_text`) still shows every turn to every screen. Entries survive a
restart; threads do not.

Older servers apply `voice` globally before refusing the unknown scope: send device scope only when
the answer to its own `config_get` carried `device_tier`. Broadcast `config_state` frames carry no `device_tier`: a client that merges a broadcast into its state keeps the device view from its last own `config_get`/`config_ack`.

### Speakers

A persona may declare up to six speakers (name: 1-24 letters, digits, spaces, `'`, `.` or `-`;
value: a voice id, or `""` for the persona's own voice). The model is then asked to begin each
speaker's part with `[Name]`. A declared name in brackets (ASCII, full-width or CJK, or full-width
parentheses) at the start of a sentence or line switches the speaker; the server removes it from
all text and speech. Any other bracketed word stays as words without the brackets, and no bracket
is ever spoken. Each part is spoken in its speaker's voice (untagged text: the persona's voice), and
the server sends a `speaker` frame immediately before the audio of each part whose speaker differs
from the previous one, and before the first part of every reply. Speaker voices need a TTS backend
that takes a voice per request (`remote-speech`): on any other, `speakers` with a non-empty voice is
refused with `ok: false`, and tags are still removed while one voice speaks. Every voice the model
will address needs a declared name, the persona's main voice included.

**Tiers.** `speakers` works with every `persona_scope`: `"global"` (also when no scope is sent),
`"brain"` (the active brain) and `"device"`, validated by the same rules. Speakers belong to the
text of the tier they are stored on:

- a global or brain `persona` write without `speakers` clears that tier's speakers (new text, new cast); a device-scope write keeps the device's existing speakers and verbosity unless you send them (`speakers: {}` clears the cast);
- a write of `speakers` alone (no `persona`, no `persona_mode`) attaches them to the text the tier
  already has, and is refused with `ok: false` when it has none; `speakers: {}` or `null` clears;
- the effective speakers are those of the tier that supplied the effective persona text (brain
  custom, brain preset, global, in that order). A device with its own persona keeps precedence for
  its own turns: only its speakers apply, and none when it declares none.

A change of the effective speakers (names or voices), like a change of persona text, empties the
chat it applies to (`chat_reset: true`). Shared turns (no device entry) are split by the shared
persona's speakers exactly as device turns are; the persona's own voice there is the server's
current voice. The `persona` field of `config_state`/`config_ack` stays the text as written: the
server appends its own speaker instruction to what the model sees, never to what a client reads
back or saves.

`persona_tiers` reports speakers per tier, additively: `global_speakers` (the global tier's),
`brain_speakers` (the active brain's entry), and `speakers` (the effective ones for the shared
chain, `{}` when none). The requester's own device speakers are in `device_tier.speakers`.

**Warnings.** A `config_set` that writes a persona or speakers (any scope, device included) is
checked for text that tends to break multi-voice replies. The check never blocks the write: `ok`
stays `true` and the `config_ack` carries `warnings`, a list of plain-English sentences, present
only when there is at least one. It flags (a) a declared name followed by a narration verb ("Ada
says...", "Bo wants to..."), which gets the name spoken aloud instead of the voice switching; (b) a
`[Word]` in the text that is neither a declared name nor a sound tag; (c) a declared speaker the
text never mentions. Show them next to the text; there is nothing to acknowledge.

## Server → client text frames

**A client must ignore unknown `type` values.** New event types are added over time and older
clients are expected to keep working; the reference client logs and drops them.

| `type` | Fields | Meaning |
|---|---|---|
| `transcription_completed` | `transcript` | The user's turn, as recognised. Marks turn commit. |
| `partial_transcription` | `delta`, optional `turn_id`, `turn_revision` | The whole transcript so far for the turn, despite the name. **Replace** the live text, don't append. Drop a partial whose turn is older than the newest seen, whose `turn_revision` is older than the newest seen for the same turn, or whose turn is already final. |
| `assistant_text` | `text`, `tools` | The reply. **A tool-calling turn emits an empty-`text` frame carrying `tools` first**, then a second frame with the real answer — don't render the first as an empty reply. |
| `activity` | `id`, `scope` (`turn`/`job`), `state` (`running`/`done`/`failed`/`timeout`/`cancelled`), optional `kind`, `turn_id`, `turn_revision`, `expect_s`, `progress`, `seq` | Generic progress/lifecycle signal for tool work and background jobs. `id` is 12 lowercase hex characters; running signals repeat as heartbeats with increasing `seq`. Turn activity is scoped to its turn; job activity can outlive a turn and is re-sent on reconnect while live. Agent hand-offs use `kind: "agent"` and `expect_s: 900`. For image jobs, the end signal follows the matching `image_end`. Older clients should drop this unknown event type. No tool arguments are included. |
| `announce` | `id`, `state` (`begin`/`end`), `kind`, optional `origin`, `text` on begin | Marks a short spoken agent completion line. `origin` is the requesting device id, or `null`; the cockpit displays the begin text in its transcript. Older clients should drop it. |
| `agent_prompts` | `agent`, `items[]` with `id`, `summary`, `age_s` | Snapshot of up to four open agent approvals. Each `id` is a 12-character transport id; answer with `config_set.permission_respond` using that id. Empty `items` clears the list. This frame never approves anything by itself. |
| `image_begin` | `id`, `mime`, `w`, `h`, `bytes`, `chunks`, `caption`, `source`, optional `job` | Begins an image card. `job` is the 12-character activity job id when this image belongs to background work; clients can associate its `image_end` with that job. `source` may be `generated`, `search`, `nearby`, `agent` or `card`; `nearby` identifies a locally rendered places list, `agent` an agent result receipt and `card` a glanceable answer card (see *Answer cards*). |
| `reminder` | `id` (8 hex), `text`, `due` (ISO 8601 with offset), `due_ts` (epoch seconds), `late` (bool), `scope` (`device` or `shared`) | A reminder is due. `late: true` means it fell due while no client could receive it and is delivered at this device's hello. Alert the user, then answer with `reminder_ack`. See *Reminders*. Older clients ignore it. |
| `reminders_upcoming` | `items[]` with `id`, `text`, `due`, `due_ts`; `tz` | The next (at most 8) pending reminders this device can see, soonest first. Sent after every valid `client_hello` and whenever they change. A device that sleeps can set a local timer from `due_ts`. Older clients ignore it. |
| `wakeword_state` | `state` (`awake`/`asleep`/`off`), `phrase`, `score` | Wake-gate state. |
| `config_state` | full config snapshot | Answer to `config_get`; also broadcast on some changes (above). Its `barge_cancel` boolean is `true` only when the server cancels a reply on `barge_in` (`VOICE_BARGE_CANCEL` not `off`); send `barge_in` only when the last snapshot said so, and treat an absent key as `false`. Its `overlap_observe` boolean is `true` only when the server runs the overlap-observe instrument (`VOICE_OVERLAP_OBSERVE` with the echo gate scoring): an open-mic client may then also stream mic frames while a reply plays (a client that does not stays correct, it simply feeds the server less). It also carries `verbosity` (the global lever, `""` when unset), `verbosity_levels`, `device_tier` (only in a reply to this client, never in a broadcast: this requester's own entry, `device_id`, `active`, `persona`, `voice`, `verbosity`, `speakers`; its presence in the answer to `config_get` means the server supports device scope; in that answer `persona_tiers.resolved_from` is `"device"` when `active`, while broadcasts always report the shared chain), and `device_personas` (a read-only summary of every stored device entry: `device_id`, `name`, `connected`, `voice`, `verbosity`, speaker names, persona length in `chars`). Its `wake_word` block (or `null` when the server has no gate) carries `enabled`, `state`, `phrase`, `model`, `models`, and `available`; when `available` is `false` — no detector installed — it also carries `unavailable_reason`, a sentence to show the user, and `config_set {wake_word: true}` will be refused. |
| `config_ack` | `ok`, `error`, plus a full snapshot on success (not for `permission_respond`: `ok` and a `permission_respond` object only) | Answer to `config_set`. On `ok`, treat as `config_state`. May carry `chat_reset: true` — the server dropped its history (for a device with its own persona: that device's thread), so mirror that. May carry `warnings` (a list of strings) after a persona or speakers write: advice on the text, never a failure (see *Speakers*). |
| `speaker` | `name` (string or `null`) | Who speaks the reply audio that follows, for a persona (device or shared) with several speakers. Ordered with the binary audio: everything after it, until the next `speaker`, is that speaker. `null` = the persona's own voice. Broadcast with the audio. Older clients ignore it. |
| `history_replay` | `entries[]` with `ts`, `user`, `assistant` | Prior turns, sent on connect. Apply only to empty local state; a reconnect without a client restart already has them. |
| `audio_stop` | — | Stop playing and discard anything scheduled or buffered: the reply in flight was cancelled. Broadcast to every client when any client (or a server-side detector) interrupts a reply, so a second screen goes quiet too; also the answer to your own `barge_in`, in which case it is the marker after which binary frames are new audio again. |
| `token_usage` | `input_tokens`, `output_tokens` | Diagnostics. |
| `cockpit_state`, `search_links` | — | Cockpit UI panels. Ignorable. |
| `voice_clone_progress` / `voice_clone_result` | — | Voice upload progress. Ignorable. |

Other types (`speech_started`, `speech_stopped`, …) exist and are safely ignorable.

## Minimal voice client

1. Open the socket; set binary mode to raw bytes.
2. Send `{"type":"config_get"}`.
3. Stream 16 kHz mono int16 PCM up while capturing.
4. Play received binary frames gaplessly as 16 kHz mono int16 PCM.
5. Suppress capture while playing.
6. Optionally render `transcription_completed` and `assistant_text`; ignore everything else.

Steps 1–5 are a working voice agent. Everything beyond is cockpit surface.
