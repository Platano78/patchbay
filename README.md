# Patchbay

Patchbay — a local voice instrument. Talk to your own models on your own
hardware.

![The Patchbay cockpit: an analog-instrument faceplate with a level gauge,
talk key, control deck, transcript tape and a silkscreened command legend](docs/screenshot-instrument.png)

*A freshly installed instance — no brain configured, no deck provider, nothing
connected yet. The deck fills in from whatever state provider you point it at
(Home Assistant is the one implementation shipped today), and the legend plate
lists whichever tools your pipeline actually armed at startup.*

A self-hostable local voice-agent cockpit: the Hugging Face
[`speech-to-speech`](https://github.com/huggingface/speech-to-speech) framework
paired with a static web cockpit (`webclient/`) that includes a character pane
(a generic player for characters you install yourself, with a **Character**
selector; with none installed it shows a level ring) — the choice is
user-owned and persisted, independent of the active theme — a
brain/persona selector panel, and a settings UI for switching LLM backends
live over the WebSocket control channel. The persona panel ships with a
library of ten built-in personas (offered starting points, never
auto-applied) alongside your own saved ones — pick one, tweak the text if you
like, then hit Apply.

This repo is a **skeleton**: the custom cockpit UI and the patch pack that
wires persona/brain switching into `speech-to-speech` are here, but the
framework itself is fetched at install time and your model endpoints are
yours. No characters ship with it: the character player draws whatever engine
and files you install (see `webclient/characters/README.md`).

## Who this is for

People who self-host: you already run (or can reach) an OpenAI-compatible
chat-completions model server — llama.cpp, Ollama, vLLM, LM Studio, or a
hosted API — and want to talk to it by voice from a browser. It runs on
Linux; speech-to-text and text-to-speech run on the CPU, so no GPU is
needed on this side. It is not a hosted product: there are no accounts and
no authentication, and it is meant to run on your own machine or network.
Start with [SETUP.md](SETUP.md); agents acting for you start with
[AGENTS.md](AGENTS.md). One persona spoken by several voices:
[docs/multi-voice-personas.md](docs/multi-voice-personas.md).

## Architecture

```
 browser (webclient/index.html)
        │  WebSocket  ws://<host>:8765
        ▼
 speech-to-speech pipeline (patched)
   ├─ STT   — parakeet-tdt (default; remote-transcription opt-in, see *STT backends*)
   ├─ LLM   — OpenAI-compatible chat-completions endpoint ("brain")
   └─ TTS   — pocket (the runbook's choice, selected with `--tts pocket`; remote-speech opt-in, see *TTS backends*)
        ▲
        │  HTTP :8770 (static files, /models, /ha/* when configured)
 webclient/serve.py
```

- The browser cockpit connects to the pipeline over a single WebSocket
  (`ws://<hostname>:8765`) for audio in/out plus JSON control messages
  (`config_get`/`config_set` — brain selection, persona text, chat reset).
- `webclient/serve.py` (stdlib only; Home Assistant live push optionally needs `websockets`) serves, on `:8770`: the cockpit's own
  static files; `/models` and `/v1/models`, a small JSON status reporting
  whether something is listening on TCP port 8765 (the pipeline's default
  WebSocket port; fixed, it does not follow `--ws_port`; Linux only, read from
  `/proc/net/tcp`). It answers 200 when listening and 503 when not; and — only when both
  `HA_URL` and `HA_TOKEN` are set in its environment — the Home Assistant
  deck routes `/ha/states`, `/ha/stream` and `/ha/intent` (see *Optional
  integrations*). It binds `127.0.0.1` unless you pass `--host`.
- The LLM ("brain") is any OpenAI-compatible `chat-completions` endpoint —
  local (llama.cpp, vLLM, Ollama, etc.) or hosted. `patches/brain_control.py`
  lets you register several brains in `brains.json` and hot-swap between them
  from the cockpit UI without restarting the service. A brain entry can carry
  a `"type"` (`openai-compatible`, `openrouter`, `nvidia-nim`, `anthropic`,
  `agent`) that supplies its `base_url` and `api_key_var` for you — see
  *Hosted brains* below.
- A brain's endpoint can serve more than one model — an NVIDIA NIM endpoint
  serves hundreds, a llama.cpp router a handful — so `brains.json`'s `model`
  field is only the *configured default*. Add a `"models": ["id", ...]` array
  to a brain entry to curate the list the settings panel offers for it; if you
  don't, the panel falls back to whatever the last live `/v1/models` probe of
  that endpoint reported. Either way, picking a model from the panel writes a
  per-brain override (persisted to a sidecar file, see `VOICE_MODEL_OVERRIDES_FILE`
  below) that beats the configured default until you clear it — it never edits
  `brains.json` itself.
- A brain entry may also carry `"chat_template_kwargs": {"flag": value, ...}`
  — extra chat-template flags your model understands (for example a
  conversational-mode switch). They are merged over the defaults Patchbay
  sends (`enable_thinking: false`, plus `reasoning_effort` if the entry sets
  one), your keys winning. On a hosted lane, or the official OpenAI
  endpoint, nothing is sent by default, so only your keys go out (plus
  `enable_thinking: false` and the effort if the entry also sets a valid
  `reasoning_effort`).
  Anything that is not an object with string keys is logged and ignored. A
  template flag that adds its own brevity instruction overlaps
  `VOICE_SYSTEM_RULES`; set `VOICE_SYSTEM_RULES=off` if you want only the
  model's.
- A brain entry may carry `"fallback": true` (optionally with a short
  `"label"` that is spoken). If a request to the active brain fails before it
  produces any output (connection refused, connect timeout, or an HTTP 5xx
  such as a 503 "Loading model"), that one request is retried on the fallback
  brain, and you hear "My main brain isn't answering, so this is <label>."
  before the answer. The next request tries the active brain first again. A
  4xx, a read timeout, or a failure after output started does not fall back.
  With no fallback configured, or if it fails too, the turn says "My brain
  isn't answering right now. Try again in a few minutes." instead of going
  silent. Neither sentence is written into the conversation history. At most
  one entry is honoured (the first, with a warning); the active brain is never
  its own fallback; `VOICE_FALLBACK_BRAIN` (below) overrides the flag. The
  retried request is a copy of the original, not a fresh one. A fallback marked
  `"local": true` receives it complete (memory, location and memory tools
  included); for any other fallback memory and memory tools are removed, but
  your town or approximate coordinates (the ambient location line) and local
  time can still be in it. Mark as `fallback` only a brain you would trust with
  the conversation (see *Phone context* below).

### Long-term memory

Memory is a shared SQLite store for standing preferences and other facts. It is
injected into the system message only when the active `brains.json` entry has
`"local": true`; hosted or unmarked entries receive no memory. Add that flag
only to endpoints you control locally. The cockpit's Memory panel can view,
edit, forget, restore and undo entries. Voice memory tools are offered only on
an enabled local brain. Set `VOICE_MEMORY=off` to disable memory, or
`VOICE_MEMORY_EXTRACT=off` to disable idle extraction while keeping saved
memory available. The default database is `${XDG_DATA_HOME:-~/.local/share}/patchbay/memory.sqlite`;
`VOICE_MEMORY_DB` changes its path. Nothing is automatically deleted: forgetting
marks an entry inactive so Undo can restore it.

### Finding your local model server

Not sure what to put in `brains.json`? `patches/brain_discovery.py` checks
whether something is already listening on the usual local model-server ports
(Ollama, LM Studio, llama.cpp `llama-server`, vLLM/LocalAI, KoboldCpp, Jan)
and prints what it finds, including a ready-to-paste `brains.json` entry.
`setup.sh` runs it automatically right after copying `brains.json.example`;
run it again any time with:

```bash
~/speech-to-speech-main/.venv/bin/python3 patches/brain_discovery.py
```

It's **loopback-only by default** — probing your LAN unprompted isn't this
tool's job. Every run says which target set it scanned on its first line, so
a result can't be mistaken for more coverage than it had.

If your model server runs on another box, ask for it explicitly (the script
imports `httpx`, so run it with the framework venv's python, as below, not the
system `python3`; with a custom `INSTALL_DIR`, use `$INSTALL_DIR/.venv/bin/python3`):

```bash
# one or more named hosts (repeat --host)
~/speech-to-speech-main/.venv/bin/python3 patches/brain_discovery.py --host 'host-a.example' --host 'host-b.example'

# or a whole private block, same known port list
~/speech-to-speech-main/.venv/bin/python3 patches/brain_discovery.py --cidr "$PRIVATE_LAN_CIDR"
```

Replace the example host names or set `PRIVATE_LAN_CIDR` to the private subnet you intend to scan.

`--cidr` takes **private address space only** and at most a `/24` (256
addresses); anything wider or public is refused outright rather than
half-scanned. `--host` is unrestricted — you named it. Both are bounded: at
most 64 probes in flight, `--timeout` seconds each (default 1s), so a full
`/24` is a few tens of seconds, and the tool prints its own worst-case
estimate before it starts.

For a port this tool doesn't know about, `BRAIN_DISCOVERY_URLS`
(comma-separated full base URLs) still names endpoints directly; it replaces
the default port list rather than adding to it, and `--host`/`--cidr` win
over it when both are set.

It only finds servers that are already running — it starts nothing, and it
never writes `brains.json` for you (the printed snippet is yours to paste
in). Also reachable live, once the pipeline is up: the settings panel's
"Scan for local models" button under **Brain** lists what it found and shows a
snippet to copy. It does not register anything: add the snippet to `brains.json`,
restart the pipeline, then switch brains. The button scans loopback only (unless
the pipeline's environment sets `BRAIN_DISCOVERY_URLS`); the LAN modes are the
CLI's.

### Hosted brains

Prefer to rent a model instead of running one? A `brains.json` entry can
carry a `"type"` field — `openai-compatible` (the default, for your own
server), `openrouter`, `nvidia-nim`, or `anthropic` — and the type supplies
that provider's `base_url`, `api_key_var`, and (where it has one) a default
model, so you don't have to look them up yourself. `python3
patches/brain_lanes.py show <type>` prints the required fields, where to get
a key, and a paste-ready entry; for example:

```
$ python3 patches/brain_lanes.py show openrouter
OpenRouter
  type        openrouter   (kind: hosted)
  base_url    https://openrouter.ai/api/v1   -- supplied by the type; you may omit it
  API key     REQUIRED, as OPENROUTER_API_KEY
              get one at https://openrouter.ai/keys
              put it in a mode-0600 file as `VAR=value`, then point
              api_key_file at that file -- an absolute path or
              `~/...`, both work
  model       no default: this provider's ids drift, so pick a live one
              "auto" is NOT safe on this lane: it exposes no loaded-model
              status, so "auto" means "whatever is first in the catalogue"
  ...
```

Three hosted providers ship types today:

| Provider | `type` | Key console | Free tier |
|---|---|---|---|
| OpenRouter | `openrouter` | <https://openrouter.ai/keys> | `:free`-suffixed model ids |
| NVIDIA NIM | `nvidia-nim` | <https://build.nvidia.com/settings/api-keys> | free credits on signup, no card |
| Anthropic (OpenAI-compat) | `anthropic` | <https://platform.claude.com/settings/keys> | none |

The key itself goes in a file named by `api_key_file` (absolute path or
`~/...`), one `VAR=value` line per key (`#` comments and blanks ignored,
mode `0600`), with `api_key_var` naming which line to read.

`"model": "auto"` is **not safe** on any hosted lane — unlike a self-hosted
server, none of these three expose a loaded-model status, so `"auto"` just
means "whatever is first in the provider's catalogue". Pick a real model id
(`brain_lanes.py show <type>` always prints configuration guidance; for OpenRouter
and NVIDIA NIM, whose catalogues need no key, it also lists live ids from `/v1/models`
when `httpx` is installed and the network is up, so run it with the framework venv's python.
For Anthropic, list models with your own key.)

Anthropic's own docs call its OpenAI-compatible layer "not considered a
long-term or production-ready solution … primarily intended to test and
compare model capabilities" — it works, but treat it as a way in, not a
destination.

### One conversation, many screens

Connected browsers share the active brain, the reply audio and the live events: one
conversation, one brain, one voice. (A device that has its own persona can have its own
conversation thread and voice; that is personalization, not privacy isolation.) Start a conversation at the desk, continue it
from the phone — that continuity is deliberate. Events are broadcast live to
whoever is connected at that moment; a device that reconnects (screen lock,
backgrounded tab, reload) also gets the last N completed turns replayed into
its history rail, so it doesn't come back to an empty one. That replay buffer
lives in server memory only (cleared on restart) — see `patches/README.md`
for the `VOICE_HISTORY_REPLAY`/`VOICE_HISTORY_REPLAY_TURNS` env vars.

### Who can connect

Worth knowing before you expose the socket: **"every connected browser is a
window onto the same session" has no membership check.** Anything that can
reach the WebSocket port becomes a full screen — it receives the live audio and
transcript of every conversation, and it can rewrite the persona, switch the
active brain, change the model, and reset the chat.

The first run in [SETUP.md](SETUP.md) binds both processes to `127.0.0.1`
(the pipeline's `--ws_host` default is patched to `127.0.0.1`, and
`serve.py` already defaults to it), so only this machine can connect. The
systemd templates bind `0.0.0.0` — every interface, including your LAN — and
so does any command you change to `--ws_host 0.0.0.0` / `--host 0.0.0.0` for
LAN or phone access. Once you do, two things follow:

- **A VPN is not a boundary while you bind `0.0.0.0`.** Tailscale (or similar)
  adds a path; it does not remove the LAN one. Bind `127.0.0.1` or your
  tailnet address if you want the VPN to actually be the perimeter.
- **A VPN does not stop a hostile web page either.** WebSockets are exempt from
  the browser's same-origin policy, so any page you happen to visit — on a
  device already inside the perimeter — can open a socket to your assistant.
  That is cross-site WebSocket hijacking, and it originates *inside* the
  network, from your own browser. Device-level VPN auth cannot see it.

The control for that second one is `VOICE_WS_ORIGINS`, an allowlist of page
origins permitted to open the socket. It costs nothing at runtime and there is
no token to distribute:

```bash
# only pages served from your own cockpit may open the socket
export VOICE_WS_ORIGINS="https://box.tail1234.ts.net,-"
```

The `-` entry means "also allow clients that send no `Origin` header at all",
which is every non-browser client — scripts, health probes, `websocat`. Leave
it out and you will lock those out.

**Unset (the default) is not "no restriction", since v2.0.0.** It
accepts (a) clients that send no `Origin` header at all — every
non-browser client, same as the `-` entry above — and (b) pages whose Origin
hostname matches the Host header the connection came in on, i.e. the same box
the socket itself is reachable on (any port, a LAN IP, `localhost`, or a
tailnet name). Anything else is rejected, and the rejection is logged once per
connection naming `VOICE_WS_ORIGINS`. This is a behavior change from versions
before v2.0.0, where unset meant no restriction at all — if your setup relies on a
page served from a genuinely different host opening this socket, set
`VOICE_WS_ORIGINS` explicitly (above) to keep that working. Setting the env var to a non-empty list — including just `-` — fully overrides this default
and keeps the exact allowlist semantics described above. An empty, blank or commas-only value counts as
unset: the same-host default stays on.

**DNS rebinding is stopped by a separate Host-header check** — in both
processes (the pipeline's socket and `serve.py`), including with
`VOICE_WS_ORIGINS` set. The check blocks rebinding through hostnames you
have *not* allowed: any name you name in `VOICE_WS_ORIGINS` or
`VOICE_ALLOWED_HOSTS` is trusted, and `VOICE_ALLOWED_HOSTS=*` turns the
check off.
Origin checks cannot see that attack (a rebinding page sends a matching Origin *and* Host, both
naming the attacker), so the one reliable signal is checked: a request whose
Host is not on the allowlist gets `403 host not allowed`, logged once per
distinct `Host` header value. Without any configuration the allowlist
accepts: IP
addresses, `localhost` (and `*.localhost`), this machine's own names — its
hostname, FQDN, `<hostname>.local`, and its Tailscale MagicDNS name when
Tailscale is installed — and every hostname named in `VOICE_WS_ORIGINS`. A
different name you legitimately reach the box under goes in
`VOICE_ALLOWED_HOSTS` (below). See [SECURITY.md](SECURITY.md).

If you want genuinely separate conversations per device, don't look for a
toggle — run a **second pipeline instance** on another port (`--ws_port 8766`
plus a second systemd unit) and point the other device at it. That separates live audio and chat history only: both instances still share the same memory, reminders, persona, voice choice and clone files unless you run them under different OS accounts or set distinct `VOICE_MEMORY_DB`, `VOICE_REMINDERS_FILE`, `VOICE_PERSONA_FILE`, `VOICE_MODEL_OVERRIDES_FILE`, `VOICE_CHOICE_FILE` and `VOICE_CLONE_DIR` (and separate TLS ports). Both instances
can share the same LLM endpoint, which is stateless per request; the cost is a
second copy of STT+TTS on CPU. Per-client sessions inside one instance would
require restructuring the upstream framework's single-conversation design and
is not planned.

## Setup

Self-hosting this requires Linux, an OpenAI-compatible chat-completions LLM
endpoint (local or remote), Python with its `venv` module (tested on 3.10,
3.12 and 3.14), `git`, `curl`, and about 6 GB of disk for the framework,
its venv and the downloaded model weights. STT (`parakeet-tdt`) and TTS
(`pocket`, which the runbook selects with `--tts pocket`) both run CPU-only — a GPU only helps the LLM you
point it at. SETUP.md step 0 estimates the standard install's downloads with their sizes and
licences; the optional features in step 6 add more.

**Full step-by-step runbook: [SETUP.md](SETUP.md).** It's written to be
followed exactly — one command per step, an expected output to check
against, and a fallback for when it doesn't match — including `./setup.sh
--check` to verify an existing install, configuring `brains.json`, a
no-microphone check that a whole turn works (`examples/smoke_turn.py`), the
`patches/README.md` reference for what the patch pack changes, and
`systemd/*.template` for running both processes as services (system units
with sudo, or user units without).

## Bundled assets & what you supply

**Bundled:** no characters, no 3D heads. The character player
(`webclient/characters/`) is generic and draws characters from an engine you
install under `webclient/characters/local/` (git-ignored); until then the pane
shows a level ring. The format is in `webclient/characters/README.md`.

**You supply:** the engine and character files (optional), and your own theme
reference images if you use the theming tools under `webclient/themes/`.

## Optional integrations

A separate, optional GPU service for turn-taking (a sidecar with its own venv; needs a CUDA or ROCm GPU with 4 GB free) lives in [`services/tyger/`](services/tyger/README.md).

The patch pack reads a few env vars for optional local-service integrations.
All are optional with localhost defaults — ignore them if you don't run those
services; the core voice agent (LLM brain + STT + TTS) works without any of
them.

| Env var | Default | Purpose |
|---|---|---|
| `BRAINS_JSON` | `~/speech-to-speech/brains.json` | path to your brain registry |
| `VOICE_MEMORY_DB` | `${XDG_DATA_HOME:-~/.local/share}/patchbay/memory.sqlite` | SQLite file for shared long-term memory |
| `VOICE_MEMORY` | `on` | set to `off` to disable memory storage, injection, tools and panel operations |
| `VOICE_MEMORY_EXTRACT` | `on` | set to `off` to disable background idle extraction |
| `VOICE_MEMORY_EXTRACT_IDLE_S` | `120` | seconds of quiet before background extraction runs |
| `VOICE_MEMORY_OFFER_WINDOW_S` | `300` | a suggested memory is offered in conversation ("want me to remember that ...?") only this many seconds after it was suggested; older ones wait in the Memory panel. `0` = never offer in conversation |
| `VOICE_FALLBACK_BRAIN` | unset | name of the brains.json brain to retry on when the active brain fails before any output, overriding a `"fallback": true` entry; `off` disables the fallback. See the `"fallback"` note in the brain section |
| `HERMES_SHIM_URL` | `http://localhost:8087/v1/chat/completions` | optional Hermes "shim" brain endpoint — see *Agent lane (optional)* below |
| `VOICE_HERMES_SHIM_MODEL` | `hermes-codex` | model id sent to the Hermes shim for delegated jobs; set it to the id of an approval-capable shim model if yours serves one |
| `HERMES_SHIM_TOKEN_FILE` | `~/.hermes/shim.env` | optional Hermes shim token file |
| `HERMES_MCP_URL` | `http://localhost:8088/mcp` | optional Hermes MCP endpoint (cockpit brain) |
| `HERMES_TARGET` | *(unset — required for `send_to_hermes`)* | your own chat with Hermes, `platform:chat_id` per Hermes `channels_list`. `send_to_hermes` posts a note there (Hermes does not act on it), and a finished or failed delegation is reported there with Hermes's full answer (`VOICE_HERMES_NOTIFY=off` to stop). `hermes_status` says whether Telegram accepted that copy, and `send_to_hermes` says when Hermes rejected the post; "accepted" means the API took it, not that it was read |
| `VOICE_AGENT_NAMES` | `Hermes` | comma-separated configured agent names and recogniser spellings; first entry is used in spoken lines, receipts, and approval snapshots; all entries are accepted by the server-side hand-off parser |
| `VOICE_AGENT_HANDOFF` | `both` | `both` enables server parsing and the model tool; `server` hides the model's delegation tool and uses the server parse; `model` disables server parsing |
| `QMD_MCP_URL` | `http://localhost:8070/mcp` | optional QMD knowledge endpoint (voice tools) |
| `VOICE_TOOLS` | *(unset)* | pin the armed voice-tool set to a comma-separated list at startup/reload (a brain switch can still add memory and `nearby` tools) |
| `VOICE_TOOLS_DIR` | *(unset)* | directory of drop-in local voice tools (one `.py` per tool) |
| `IMAGE_SERVER_URL` | *(unset: `make_picture` not offered)* | base URL of an image server speaking Black Wire Forge's HTTP API (`examples/tools/make_picture.py`) |
| `IMAGE_SERVER_LANES` | `rig,pcreate` | ordered lanes `make_picture` tries; the first one reporting `up` is used, nothing is ever started or switched |
| `IMAGE_SERVER_MODE` | `flux3` | image mode id; `flux3` lets the server's prompt writer expand a short spoken idea |
| `IMAGE_SERVER_PUBLIC_URL` | *(unset: `IMAGE_SERVER_URL` is used when it is already a private or tailnet IPv4 address)* | base URL the phone can reach, e.g. `http://10.0.0.5:3998`; `make_picture` can also make songs, short videos and GIFs, and the phone downloads the finished file from here. Must be `http://` plus a private (10/8, 172.16/12, 192.168/16) or tailnet (100.64/10) IPv4 literal; the phone app also requires port `3998`. With no usable base those requests answer that they aren't set up |
| `SONG_WRITER_URL` | *(unset: songs are instrumental)* | full chat-completions URL (e.g. `http://localhost:8080/v1/chat/completions`) used once per song to write lyrics; any failure falls back to an instrumental |
| `SONG_WRITER_MODEL` | *(unset: field omitted)* | model id sent to `SONG_WRITER_URL` |
| `BRAVE_SEARCH_API_KEY` | *(unset: online place search and `image_search` use are unavailable)* | Brave Search API key for nearby place search and `examples/tools/image_search.py` |
| `VOICE_SKILLS_DIR` | *(unset: `skill_mode` not offered)* | directory of `<name>/SKILL.md` voice guides that `examples/tools/skill_mode.py` turns into voice modes |
| `VOICE_SKILLS_PRIVATE_DIR` | *(unset: only `VOICE_SKILLS_DIR`)* | a second skills directory, same layout, for guides that must stay out of the shared tree; a private skill id replaces a shared one of the same id. `skill_mode.py` and the intent allowlist both read it |
| `VOICE_SKILL_EXTRAS` | `skill_extras/` beside `skill_mode.py` | private additions per skill id: `<id>.md`, `.pre.md`, `.last.md`, `.sub.json`, and `<id>.bank.jsonl`, a retrieval bank (one JSON object per line: `id`, `text`, `styles`, `form`, `credit`) of which three unseen-in-30-days entries are appended to the mode's prompt |
| `VOICE_SKILLS_NO_RECENT` | *(empty: every mode gets its recent list)* | comma list of voice-mode ids that get no "RECENT - DO NOT REPEAT" block (fact modes, where an earlier answer must not steer a repeat question); they still record what was said |
| `VOICE_SKILLS_RECENT_ANY_TARGET` | *(empty: the recent list is per target)* | comma list of voice-mode ids whose "RECENT - DO NOT REPEAT" block lists the last 5 replies across every target of the mode (for modes where the target means nothing, such as jokes); `VOICE_SKILLS_NO_RECENT` wins over it |
| `VOICE_SKILLS_CHECK_REPEAT` | *(empty: replies stream as usual)* | comma list of server-run voice-mode ids (e.g. `joke,roast`) whose reply is read whole before it is spoken, checked against that mode's recent replies (a sentence 75% similar, or a 7-word run in common) and redone up to twice with a "you repeated X" hint; the least-overlapping draft ships if all three repeat. Costs one full wait (plus a redo on a repeat) on those modes only; a tool-call turn or any error in the check speaks the draft as it is |
| `VOICE_SKILLS_STATE` | `state/` beside `skill_mode.py` | where the per-skill recent list and the bank's shown-ids record are kept |
| `VOICE_ASSISTANT_NAME` | `Your assistant` | name shown in the "wants to look" camera request that `look.py` sends |
| `VOICE_MODEL_OVERRIDES_FILE` | next to your persona file, `model_overrides.json` | where per-brain model overrides set from the panel are stored |
| `VOICE_CHOICE_FILE` | next to your persona file, `voice_choice.json` | where the voice picked from the panel is stored, so it survives a restart |
| `VOICE_CLONE_DIR` | `~/speech-to-speech/voices` | where custom (cloned) voice states are stored |
| `VOICE_AUDITION_TEXT` | `Hi, I'm {name}. This is how I sound.` | sample spoken after a voice switch; `off` disables |
| `VOICE_PHONE_CONTEXT` | *(unset)* | set to `off` to disable phone context server-side, even if a client has it toggled on |
| `VOICE_CLIENT_HELLO` | `on` | set to `off` to ignore optional client capability declarations and keep legacy routing |
| `VOICE_MEDIA_ROUTE` | `origin` | `all` broadcasts cards to every connected client; `origin` routes cards to the asking device and mirror clients |
| `VOICE_DEVICE_TOOLS` | *(unset)* | `line-only` keeps the full tool list for prompt-cache speed while enforcing device capability refusals when a tool is called |
| `VOICE_PLACES_DB` | *(unset — nearby places off)* | read-only SQLite places database built by the included `places_import.sh` command; enables local reverse geocoding and nearby-place answers |
| `VOICE_PLACES_REGION` | `us` | Geofabrik extract slug used by the cockpit's **Update maps** action |
| `VOICE_PLACES_IMPORT_SCRIPT` | *(auto-detected)* | path to an alternate map importer when the default cannot be located |
| `VOICE_NOMINATIM_FALLBACK` | *(off)* | set to `on` to allow Nominatim reverse geocoding only when `VOICE_PLACES_DB` is unset; coordinates are rounded to three decimals before sending |
| `VOICE_DEFAULT_PLACE` | *(unset)* | place name or `lat,lon` used as the home anchor for nearby places when no eligible phone fix exists; coordinates should be rounded to about 100 m |
| `VOICE_CALENDAR_ICS_FILE` | *(unset: `calendar_agenda` not offered)* | path to a mode-`0600` file of secret ICS feed URLs, one per line (optional `label \| url`); enables the read-only calendar. See [docs/calendar.md](docs/calendar.md) |
| `VOICE_CALENDAR_TZ` | `America/New_York` | time zone for "today" and for floating-time events |
| `VOICE_CALENDAR_CLOUD` | *(unset)* | set to `on` to let a cloud brain read calendar answers; otherwise calendar answers go only to brains marked `"local": true` |
| `VOICE_REMINDERS` | `on` | set to `off` to turn reminders and the list off (no parsing, no firing, and the two tools say so) |
| `VOICE_REMINDERS_FILE` | `${XDG_DATA_HOME:-~/.local/share}/patchbay/reminders.json` | where reminders and list items are kept (mode `0600`) |
| `VOICE_REMINDERS_TZ` | `VOICE_CALENDAR_TZ`, else `America/New_York` | time zone for "at 2", "tomorrow morning" and the times spoken back |
| `VOICE_REMINDERS_CLOUD` | *(unset)* | set to `on` to let a cloud brain list, cancel or check off (anything that repeats stored texts); adding works on any brain |
| `VOICE_REMINDERS_SPEAK` | `on` | `off`: a due reminder is sent to the device but not spoken |
| `VOICE_DISTANCE_UNITS` | `miles` | distance units for nearby results: `miles` or `km`/`metric` |
| `GENESIS_API_URL` | `http://localhost:8080` | optional Agent-Genesis endpoint; arms a `conversation_lookup` tool (past conversations). Probed at startup — if nothing answers, the tool is silently dropped. `off` disables it (no probe) |
| `FAULKNER_API_URL` | `http://localhost:8086` | optional Faulkner-DB endpoint backing `decision_lookup`. Same probe-or-drop behaviour |
| `HA_URL` / `HA_TOKEN` | *(unset — deck off)* | read by **`webclient/serve.py`**, not the pipeline: when both are set (HA's base URL, e.g. `http://homeassistant.local:8123`, and a long-lived access token), `serve.py` holds a connection to Home Assistant (live push needs the `websockets` package in the interpreter that runs `serve.py`; without it, it polls every ten seconds) and serves the cockpit's control deck at `/ha/states`, `/ha/stream` and `/ha/intent`; with either unset those routes don't exist. The token is sent to Home Assistant by `serve.py` and is withheld from browser clients. Only a fixed list of domains and services is forwarded (lights, switches, fans, covers, climate, scenes, **locks — including unlock**, and `homeassistant` on/off/toggle). `/ha/intent` only accepts a `Content-Type: application/json` POST (else `415`) whose `Origin`, if the browser sent one, has the same hostname as the `Host` it was sent to (else `403`). There is still no authentication: anyone who can reach `serve.py` can operate those devices, so with HA configured keep `serve.py` on `127.0.0.1` or put your own authentication in front of it (see [SECURITY.md](SECURITY.md)). The `home_assistant` example tool reads the same two variables in the *pipeline's* environment |

### Agent lane (optional)

**Bring your own agent.** This is a plain, documented contract — an
OpenAI-compatible chat-completions endpoint plus four MCP tools
(`events_poll`, `permissions_list_open`, `permissions_respond`,
`messages_send`) — that any background agent can implement, not a
maintainer-only service. Wire up your own agent to the same shapes and it
plugs into the cockpit's delegate/status/approve lane. See
[`docs/agent-lane.md`](docs/agent-lane.md) for the full spec,
[`examples/agent-lane/`](examples/agent-lane/) for a runnable reference
server to develop and test against, and
[`examples/agent-lane/verify_contract.py`](examples/agent-lane/verify_contract.py)
to check a server against the contract. **It is write-capable** (it submits a test task and sends a test message): run it against the reference server, or against yours only with permission and a designated test target, passing the required token with `--token`. It uses the model `hermes-codex` regardless of `VOICE_HERMES_SHIM_MODEL`, so an auth or model mismatch can fail it for a deployment that works. It is stdlib-only, so you can run it before you have a pipeline installed at all.

Hermes is the maintainer's own implementation of this contract — **a
separate, self-hosted agent service**, not part of Patchbay, not bundled,
and not required. It's the backing service for the three `*_hermes` voice
tools below. Most self-hosters will never set this up, and that's the
normal case, not a missing feature: when nothing answers at
`HERMES_MCP_URL`, the Hermes tools simply stay unarmed and the rest of the
voice agent works exactly the same. Arming is decided by that MCP probe
alone — a missing or unreachable shim (`HERMES_SHIM_URL`) or token file
does not disarm anything: `delegate_to_hermes` still hands the task off,
and the delegation then ends in an error on the cockpit's delegation card
(spoken too, unless `VOICE_HERMES_ANNOUNCE=off`). If you do run something
that speaks the same shim/MCP surface — Hermes or your own — point the
`HERMES_*` env vars above at it; those names stay as shipped API regardless
of what implements the other end.

### Behaviour & safety knobs

These are not integrations — they bound or tune what the pipeline already
does. All have working defaults; you only need them if you want to change
the behaviour described.

| Env var | Default | Purpose |
|---|---|---|
| `VOICE_STREAM_MAX_S` | `120.0` | hard ceiling on a single LLM streaming response, in seconds. Exists because an HTTP read timeout does not bound *total* duration — a model trickling one token at a time can hold the thread open indefinitely without ever tripping a read timeout. `off` disables |
| `VOICE_MAX_TOKENS` | `1024` | `max_tokens` sent with every LLM request. A spoken answer never needs more, and it bounds a runaway generation. `off` disables |
| `VOICE_TOOL_CALL_CAP` | `8` | maximum tool-call **rounds** in one turn (one model response may hold several calls; each response counts once) before it is cut off, so a tool loop cannot run forever; `0`/`off` disables. Separately, a call identical to an earlier one in the same turn (same tool, same arguments ignoring case and spacing) is not run again: the model is told so and answers from what it has (only `web_search`, `get_weather` and `sports_scores` are guarded this way; every other tool may repeat) |
| `VOICE_DEFAULT_PLACE` | *(unset)* | a place name (`Springfield`) or `lat,lon` (`40.0,-75.0`) used as the home fallback for `get_weather` and nearby places when no eligible phone fix exists. Nearby coordinates should be rounded to about 100 m. Unset: the assistant asks for a place. Read on every call. With coordinates, no place name is sent to Open-Meteo |
| `VOICE_WEATHER_UNITS` | *(unset)* | `fahrenheit` or `celsius`: the unit `get_weather` speaks for every place, overriding the default rule (Fahrenheit and mph for the US and the other countries that use them, Celsius and km/h elsewhere). A unit the user asks for in the call still wins. Read on every call. With no country (coordinates, a phone location) and this unset, Celsius |
| `VOICE_TOOL_FILLER_EVERY` | `3` | how often a spoken filler ("Let me check.") plays during a tool chain — every Nth round, so rounds 1, 4, 7… A long chain doesn't chatter |
| `VOICE_ECHO_GATE` | *(unset — off)* | server-side echo/speech discrimination, so the assistant does not hear itself. `on` gates, `observe` scores and logs without ever dropping audio, `off`/unset disables. Start with `observe` and read the logs before enabling; `journalctl -u patchbay -o cat | python3 examples/echo_gate_report.py` summarises those logs and says whether any echo was ever measured |
| `VOICE_BARGE_CANCEL` | *(on)* | when a push-to-talk press lands on a reply, the browser tells the server (`barge_in`) and the server stops producing it: the LLM stream, the speech synthesis and the queued audio are cancelled, so the old reply never resumes after the new question. What the model had already said is kept in its chat history. `off` restores the earlier behaviour, where only the browser's own playback stopped |
| `VOICE_PTT_HOLD` | *(on)* | the browser tells the server when push-to-talk is held (`ptt` `down`/`up`); while held, the server withholds pauses from its silence rule so a pause mid-thought does not end the turn, and `up` ends it. Dropped after 120 s or when the socket closes. Clients that never send `ptt` are unaffected. `0` ignores the frames, restoring silence-only turn ends |
| `VOICE_OVERLAP_OBSERVE` | *(unset — off)* | a measurement instrument, not a feature: set to `1` (needs `VOICE_ECHO_GATE=observe` or `on`, otherwise it logs a warning and stays inert) and an open-mic client **streams the microphone to the server during replies** (the same data path the wake-word gate already receives while asleep). The server scores those frames with the echo gate, labelled `phase=playback`, and never sends them to the pipeline, so nothing changes in how the assistant listens or answers. Read the result with `examples/echo_gate_report.py`, which then also prints a per-playback-window table. Remove it after the collection session. Push-to-talk is unaffected |
| `VOICE_HERMES_ANNOUNCE` | *(on)* | speak a short notice when a Hermes delegation completes. `off` disables |
| `VOICE_HERMES_NOTIFY` | *(on)* | with `HERMES_TARGET` set, post the full result of a finished or failed Hermes delegation to that chat. `off` disables. (A finished delegation is always written into the assistant's own conversation so it can tell you the result.) |
| `VOICE_AGENT_NAMES` | `Hermes` | comma-separated configured names and recogniser spellings for the background agent; first entry is spoken and shown on cards |
| `VOICE_AGENT_HANDOFF` | `both` | `both`, `server`, or `model`: choose between explicit server parsing, the model delegation tool, or both |
| `VOICE_PARROT` | *(unset)* | sets the **startup** state of **parrot mode**, a diagnostic: every turn is spoken back to you verbatim with no LLM involved, so you can hear whether the whole audio path — synthesis, streaming, playback, avatar — actually works. Not a conversational mode; the assistant will only ever repeat you. Set to `1` to start armed; leave unset to start disarmed. Toggle it live from the settings panel's Connection section afterwards — no restart needed, so you never have to kill the conversation you're diagnosing. Short-circuits a turn before the LLM sees it; turn it off again to restore normal conversation |
| `VOICE_CAMERA_FRAME` | `/dev/shm/voice_camera_frame.jpg` | where a client-pushed camera frame is written for the vision tool to read |
| `VOICE_SCREEN_FRAME` | `/dev/shm/voice_screen_frame.jpg` | same, for a shared screen frame |
| `VOICE_WS_ORIGINS` | *(unset — no-Origin clients + same-Host origins only)* | comma-separated allowlist of page origins permitted to open the WebSocket, fully overriding the default. The entry `-` also admits clients that send no `Origin` header (scripts, health probes). See *Who can connect* above — this is the control for cross-site WebSocket hijacking, which a VPN cannot stop |
| `VOICE_ALLOWED_HOSTS` | *(unset — IP addresses, `localhost`, this machine's own names incl. its Tailscale name, and `VOICE_WS_ORIGINS` hostnames are allowed)* | comma-separated list of extra hostnames accepted in the `Host` header of both the pipeline's WebSocket and the cockpit's HTTP server — the DNS-rebinding guard. Hostnames named in `VOICE_WS_ORIGINS` or listed here are trusted; the single value `*` turns the check off entirely (any Host accepted). See *Who can connect* above |
| `VOICE_SYSTEM_RULES` | *(built-in text)* | overrides the pipeline-level system instruction appended to every request for every brain. It is a pipeline invariant, not a persona — it exists because some models collapse answer length as history grows. The default also tells the model not to invent names, places, numbers or facts, and to say so when a tool returned no answer. `off` disables |
| `VOICE_DATE_ANCHOR` | *(on)* | appends `Today's date is <Weekday>, <Month> <D>, <YYYY>.` (the pipeline host's local date, no clock time, recomputed every request) to the system message, so the model does not guess its training-era year. `off` disables |
| `VOICE_AFFECT` | *(unset — off)* | per-turn delivery conditioning. The brain prefixes each reply with a short note — `[affect: what this moment is - how it should sound]` — which is stripped before the text is spoken or shown, and sent to the TTS server as that one request's `instructions` field. `on` enables the note; `words` additionally asks the brain to write the reply in the register its own note names. Needs a TTS backend that accepts `instructions` (a `remote-speech` server that does not declare `accepts_instructions: false`); an operator-set speech style always takes precedence over it. Off by default and byte-identical to absent when off. Measured effect is delivery — pacing and register — not laughter or other paralinguistic events |
| `VOICE_AFFECT_CUE` | `short` | `full` asks the brain to write the "how it should sound" half of the affect note as emotion, pace, pitch, energy and emphasis (for example `sad and sorry, slow pace, low pitch, very low energy, soft`), the form VoxCPM2 was trained on, and allows up to twenty-five words. `short` leaves the rule exactly as before. Only matters when `VOICE_AFFECT` is on |
| `VOICE_AFFECT_TAGS` | *(unset — off)* | comma-separated inline sound tags, written without brackets (for example `laughing,sigh,breath`), that the brain may put in its spoken words, at most one per reply and only where a person would really make that sound. **Only works with a TTS engine that understands inline `[tag]` sounds (VoxCPM2); any other engine will read the tag out loud.** The on-screen transcript hides the tags; only the speech engine receives them. Only active when `VOICE_AFFECT` is on; invalid names are dropped with a warning |
| `VOICE_VOCAB_FILE` | `~/speech-to-speech/vocab.txt` | vocabulary for the post-transcription **vocab snap** (next section). Missing file = feature off; `off` disables even if the file exists |
| `VOICE_KNOWLEDGE_NAMES` | `~/speech-to-speech/knowledge_names.txt` | names of your own projects, devices and services, added to the notes-search tool's description (next section). Missing file = feature off; `off` disables even if the file exists |
| `VOICE_KNOWLEDGE_EXCLUDE` | *(unset — nothing excluded)* | comma-separated QMD collection names the notes search skips (for example an archive of unrelated templates), so they cannot take result slots. The search then covers every other collection, **including ones added later**. The collection list is read from QMD once, at the first notes search after the pipeline starts, so restart the pipeline to pick up new collections. If QMD returns no listing, the search covers all collections (one warning in the log) and never fails; names that match no collection are ignored (logged once). `VOICE_KNOWLEDGE_COLLECTIONS` (an include list) wins when both are set. Unset = all collections |
| `VOICE_PERSONA_FILE` | `~/speech-to-speech/persona.json` | where personas set from the panel are stored (config sidecar, survives a framework reinstall) |
| `VOICE_TOOL_FILLERS` | *(seven built-ins)* | pipe-separated (`\|`) list of spoken fillers, since a phrase may contain a comma. `off` disables. If `examples/render_fillers.py` has rendered a phrase in the active voice, the clip plays instantly; otherwise the phrase is spoken through the TTS as before |
| `VOICE_TURN_FILLER` | `off` | `on` plays one short filler from the same pool when a turn has ended and no reply audio has started `VOICE_TURN_FILLER_DELAY_MS` later. Only for turns that were transcribed (an unanswered or blank turn gets none), only from a pre-rendered clip in the active voice (no clip, no filler), never after reply audio started, never on top of a tool filler (and a tool filler skips if a turn filler just played), cancelled by new speech or a barge-in. Not recorded anywhere: audio only. A client that cannot tolerate a clip before the reply connects with `?turn_filler=0` on its websocket URL and is skipped |
| `VOICE_TURN_FILLER_DELAY_MS` | `600` | the wait above |
| `VOICE_TURN_FILLERS` | *(the tool pool)* | pool for the turn filler, same format as `VOICE_TOOL_FILLERS` (`Mm.\|One sec.\|Okay.\|Let me see.` suits a turn that is not a tool call) |
| `VOICE_DESIGN_TOOLS` | `on` | With the remote speech backend and a voicegate-style server (`/v1/voices/design`, `/v1/voices/clone`): arms the LLM tools `design_voice` ("talk like a grumpy lighthouse keeper" switches to a freshly designed voice for the rest of the conversation), `save_voice` ("keep this voice, call it Keeper") and `restore_voice` ("go back to your normal voice"), renders the new voice's fillers in the background, and routes the panel's voice-clone recording to the server (the result is a `designed:<id>` voice, listed and deletable under custom voices). `off` removes all of it; the local pocket clone path is never affected. Implementation: `patches/voice_design.py` |
| `VOICE_FILLER_DIR` | `~/.cache/patchbay/fillers` | clip cache, `<dir>/<voice>/<phrase-slug>.pcm` (raw s16le mono at the pipeline output rate). Filled by `examples/render_fillers.py` |
| `VOICE_SMART_TURN` | `off` | end-of-turn classifier on the speech server (`smart-turn`, same host as `--remote_transcription_base_url`). `act`: when the silence rule ends an open-mic turn, ask the classifier first; if the turn sounds unfinished, keep listening up to `VOICE_SMART_TURN_HOLD_MS` and, if speech resumes, treat it as the same turn. `shadow`: only log `SMART_TURN_SHADOW complete=… p=… latency_ms=… turn_s=…`, never change anything. Costs up to 250 ms per open-mic turn end in `act`; any error or timeout behaves as if off. Push-to-talk turns are never classified |
| `VOICE_SMART_TURN_THRESHOLD` | `0.5` | probability above which the server calls a turn complete |
| `VOICE_SMART_TURN_HOLD_MS` | `1200` | how long `act` keeps listening after an unfinished-sounding turn before ending it anyway |
| `VOICE_WAKE_WORD` | *(unset — off)* | boot default for the join-deaf wake-word gate. The settings panel can toggle it live without a restart. Needs `openwakeword` + `onnxruntime` in the pipeline's venv (SETUP.md step 6 — its pre-trained models, `hey_jarvis` included, are CC BY-NC-SA 4.0, non-commercial); without them the setting is ignored with a warning and the panel's toggle is greyed out with the reason |
| `VOICE_WAKE_WORD_MODEL` | `hey_jarvis` | openWakeWord model name, or a path to a custom `.onnx`. Drop a trained model into openWakeWord's models directory and it appears in the panel's dropdown |
| `VOICE_WAKE_WORD_THRESHOLD` | `0.5` | detection score gate. Near-misses at or above `0.25` log at INFO so a real attempt that fell short still leaves evidence to calibrate against |
| `VOICE_WS_CERTFILE` / `VOICE_WS_KEYFILE` | *(unset)* | when both are set, the pipeline starts a second TLS listener alongside the plain one. See *Remote access / HTTPS* in `patches/README.md` — and note the client must dial the port the server listens on |
| `VOICE_WSS_PORT` | `8443` | port for that TLS listener. This is server-side config the browser cannot see; if you change it, tell the client too (settings panel or `?ws=`) |

Secret-bearing vars (`HA_TOKEN` and friends) should not be set as
`Environment=` lines in a systemd unit — unit files are world-readable via
`systemctl cat`. Put them in a mode-0600 env file and load it with
`EnvironmentFile=` (see the commented block in
`systemd/patchbay.service.template`); the vars reach the process
identically either way.

### Smart Turn and fillers (speech-server features)

Both need the `remote-transcription` / `remote-speech` backends on a speech server that serves `smart-turn` and the persona voices, and both are inert without their env var. Pre-render the clips once per voice, with the same environment as the service (so it renders the phrases the service would pick):

```sh
~/speech-to-speech-main/.venv/bin/python3 examples/render_fillers.py --base-url http://HOST:PORT --dry-run   # voices x phrases, writes nothing
~/speech-to-speech-main/.venv/bin/python3 examples/render_fillers.py --base-url http://HOST:PORT             # all voices; --voice ryan to limit
```

`--rate` must equal the pipeline output rate (the TTS handler's `remote_speech_sample_rate`, 16000 unless you set it) and `--source-rate` the rate the server returns (48000 for voxcpm2). Its defaults (`--model voxcpm2`, 48000 Hz) differ from the pipeline's own (`tts-1`, 24000 Hz): match `--model`, `--source-rate` and `--rate` to the backend that is running. Without `--voice` it expects the server's voice list to be `{"voices": ["name", ...]}`; if your server lists voice objects, pass `--voice` explicitly. Existing clips are skipped; `--force` re-renders. Turn fillers also need `VOICE_TURN_FILLER=on`, and Smart Turn `VOICE_SMART_TURN=act` (or `shadow` to only log what it would decide).

## Vocabulary snap (optional)

Speech recognisers mangle names they have never seen: "VoxCPM" comes back as "Vox EPM". If you
give the pipeline a list of the terms you use, it repairs those in the final transcript before the
assistant reads it, and the cockpit transcript shows the corrected text.

Create `~/speech-to-speech/vocab.txt` (or point `VOICE_VOCAB_FILE` at another path): one entry per
line, in the spelling you want, `#` starts a comment line. A line may also list **aliases**, the
known ways the recogniser mishears the term, separated by `|`:

```
# project names
Patchbay
Parakeet-TDT
VoxCPM | vox epm
fork-pi | fork pie | fork pi
```

It is **off until that file exists**, and edits are picked up without a restart. Aliases are matched
exactly (ignoring case, spaces and punctuation) and always rewritten to the first spelling (an alias may be at most three spoken words). Without
an alias, a span of one to three spoken words is rewritten only when it is a close match for a term,
or equals it once case, spaces and punctuation are ignored (so "patch bay" becomes "Patchbay"). It is
deliberately conservative:

- terms shorter than four letters are ignored;
- spans containing ordinary common English words are not fuzzy-matched;
- a fuzzy match is refused when one string contains the other, so "Qwen 3" or "Heralds" never become
  "Qwen" or "Herald" (list a real mishearing of that shape as an alias);
- a lowercase single word that equals a term apart from case ("crate", "herald") is left as spoken;
- anything ambiguous is left as spoken.

Each rewrite is logged at INFO as `vocab snap: 'Vox EPM' -> 'VoxCPM'`.

## Your own names (optional)

A small model answers "What is Project Atlas?" from general knowledge unless it is told that Atlas is
yours. List the names of your own projects, devices and services in `~/speech-to-speech/knowledge_names.txt`
(or point `VOICE_KNOWLEDGE_NAMES` at another path) and the brain searches your notes for them first.
One name per line, `#` starts a comment line; names over 40 characters are dropped, duplicates
(ignoring case) are merged, and only the first 40 are used:

```
Garden Bot
Homelab
Project Atlas
```

Restart the pipeline to apply edits. It is **off until the file exists**. One limit: a question about
past conversations that names a listed item can be sent to the notes search instead of the conversation search.

## Voice tools

The voice agent's LLM can call a small set of server-side tools (defined in
`patches/voice_tools.py`). Their spoken results are kept short and TTS-friendly.

| Tool | What it does | Backing service |
|---|---|---|
| `get_weather` | Weather for a place: now (plus today's high and low), today, tonight or tomorrow, in Fahrenheit or Celsius | Open-Meteo (public web API) |
| `sports_scores` | Final and live scores and start times for one league (NBA, NFL, MLB, NHL, WNBA, MLS, college football and men's basketball, Premier League), optionally one team and a day | ESPN public scoreboard JSON |
| `web_search` | Search the public web; results also appear as clickable links on screen | DuckDuckGo (`ddgs`) |
| `knowledge_lookup` | Search your own notes, projects, and research | QMD MCP (`QMD_MCP_URL`) |
| `conversation_lookup` *(optional)* | Search past conversations for what was said or done before | Agent Genesis (`GENESIS_API_URL`); history-worded questions ("did we ever talk about X") are routed here even when the model picks `knowledge_lookup` |
| `decision_lookup` *(optional)* | Look up a recorded design decision and its rationale ("why did we…") | Faulkner-DB (`FAULKNER_API_URL`) |
| `reminder` | Set, list or cancel reminders ("in 20 minutes", "at 2", "tomorrow morning"); the device that asked is alerted when one is due | none: kept on the server (`VOICE_REMINDERS_FILE`) |
| `todo_list` | Add to, read, or check off a simple shopping/to-do list | none: kept on the server |
| `get_device_battery` | Battery level and charging state of the user's connected devices (clients that send a `client_status` frame, plus the web app's own battery) | none — reports what clients sent |
| `set_mood` | Set the interface mood — only when the user asks for an expression or mood change | none — client-side visual only |
| `delegate_to_hermes` *(optional)* | Hand off a long-running / multi-step task to Hermes | Hermes shim (`HERMES_SHIM_URL`) |
| `hermes_status` *(optional)* | Report Hermes' status (summary, last result, recent steps, or pending approvals) | Hermes MCP (`HERMES_MCP_URL`) |
| `send_to_hermes` *(optional)* | Post a note into your own chat with Hermes (Hermes does not act on it; use `delegate_to_hermes` for anything it should do) | Hermes MCP (`messages_send` → `HERMES_TARGET`) |
| `confirm_action` *(only with `VOICE_CONFIRM_TOOLS`)* | Lets the model retry a consequential tool once the user has said yes — see *Confirming consequential actions* below | none |

Hermes is a separate, self-hosted service (see *Agent lane (optional)*
above) — most installs never run it, and these three tools simply stay
unarmed until something answers at `HERMES_MCP_URL`.

**Approving a Hermes request is deliberately not a voice tool.** Hermes asks
for approval precisely because an action needs a human, so the approval lives
in the cockpit's hold-to-approve gate — which names the specific request and
takes a deliberate gesture — and not in anything the model can call. A tool
would have been reachable from any text the model attended to, including the
body of a web-search result or a knowledge-base document, and no tool
description defends against a document that says "approve the pending
request".

Arming is **availability-probed once at pipeline start**: the weather, search,
mood, reminder and list tools are always armed; `knowledge_lookup` is armed only if the QMD MCP
endpoint answers a probe, `conversation_lookup` only if Agent Genesis answers its health probe, and `decision_lookup` only if Faulkner-DB does; the three Hermes tools are armed only if the Hermes MCP
endpoint answers a probe. This keeps a self-hoster without those services from
arming dead tools the LLM would call and then narrate as failures. Set
`VOICE_TOOLS=<comma-list>` to pin the set explicitly (no probing — only listed
names that exist are kept at startup and on an explicit tools reload; a later brain
switch can still add the memory and `nearby` tools, and server-side spoken-command
handling such as calendar and reminders is separate: use `VOICE_MEMORY=off`,
`VOICE_REMINDERS=off` and leave calendar and places unconfigured to turn those off).
Probing happens at startup only, so **restart the
pipeline to re-arm** after bringing a service up or down. The settings UI's
"N armed" count shows the result. `web_search` results also surface as a
clickable **Links card** in the cockpit.

When a tool times out or fails, the model is told so and instructed not to
guess or retry; the web-search and weather results carry a "Checked at" time.
If the reply after a tool call comes back empty, the agent says a short
"Sorry, I didn't get an answer for that." instead of going silent. Each executed
tool logs one INFO line: name, milliseconds and the first 200 characters of the result (for calendar, reminder and list tools only the result's length, not the text). Treat other tool logs as potentially sensitive. With the `remote-speech` backend every synthesis request also logs its full spoken text at INFO, which can include calendar titles, reminders and remembered facts: restrict log access and retention, or suppress INFO logging for sensitive conversations.

### Add your own tools

Set `VOICE_TOOLS_DIR=/path/to/dir` to drop in extra tools without editing repo
files — one `.py` per tool exposing a `TOOL_DEF` dict and a `run()` callable
(see `examples/tools/` for eight ready-to-copy tools: clock, model-server status,
service health, GPU status, news headlines, camera vision (needs a multimodal
endpoint), Home Assistant control, and a read-only web page reader that refuses
non-public addresses — edit each file's EDIT-ME constants for your own
endpoints). This **executes your Python on your
box**, so treat the directory with the same trust as editing config. Drop-ins
arm unconditionally when the directory is set (unless `VOICE_TOOLS` pins the
list); a broken file is skipped with a logged warning rather than crashing the
pipeline.

A drop-in may also set module-level constants to override the defaults:
`TIMEOUT_S` (seconds before the call is abandoned), `ARG_KEY` / `ARG_LABEL`
(which parameter carries the argument, and how to name it when asking for it),
`TOOL_LABEL` (how the tool is named aloud), `REQUIRED` (whether a missing
argument is refused), `RESULT_CHARS` (how much of the result reaches the model —
the default suits a one-line spoken answer, raise it for a tool returning a
document excerpt), `TIME_SENSITIVE = True` (default `False`: a successful result
gets ` (Checked at 3:42 PM today.)` appended, so a stale answer left in the
conversation is recognisable later — set it for tools about "now", like scores
or traffic), and `CONSEQUENTIAL = True` (the tool is refused until the
user confirms it; see below). No restart needed to pick up changes — the settings panel's
"Reload tools" button re-probes and re-arms live (also
`{"type":"config_set", "reload_tools":true}` over the WS).

### Pictures, camera requests and voice modes

Three more drop-ins in `examples/tools/` send pictures to every connected client or change how
the assistant answers. A tool that needs a missing setting is not offered (the loader logs a one-line
skip warning).

- `make_picture.py` generates an image on an image server (see `IMAGE_SERVER_*` above). It answers at
  once ("Painting it now...") and a background thread delivers the picture when it is ready, so the
  voice reply never waits. If no configured lane is up it says the picture lanes are offline.
- `image_search.py` shows a web image for "show me a picture of ...", using the Brave image search API.
  It takes the first result that downloads as an image of at most 5 MB, refuses non-public addresses,
  and delivers it the same way.
- `skill_mode.py` turns a folder of markdown guides into voice modes ("roast me", "what would X do about Y").
  The tool's description lists each skill with its trigger phrases; the guide text (capped at 4000
  characters, chat-platform parts removed) goes back to the model with an instruction to answer in that
  style, spoken. The dispatcher passes one argument, so the skill name or a trigger phrase rides inside
  the request.
- `look.py` now asks the connected clients for a camera frame when it has no fresh one, and waits up to 20 s.

Under the hood `patches/client_media.py` does the wire work. `send_image(bytes, caption, source)` center-crops
to a square, resizes to 466x466, encodes a baseline JPEG of at most 90000 bytes (needs Pillow, which the
framework venv ships) and sends `image_begin`, `image_chunk` (base64, at most 12000 characters each) and
`image_end` to the requesting screen and its mirrors (to every client when the origin is unknown or `VOICE_MEDIA_ROUTE=all`), one image at a time; the browser mirrors cards by default. `request_camera_frame(reason, timeout_s)` targets the originating device when it can supply a camera and broadcasts `camera_request` otherwise, and waits for `$VOICE_CAMERA_FRAME` to be rewritten; a client answers with the existing
`camera_frame` message, optionally carrying the request's `request_id`. Every message stays under 32768
bytes. Clients that do not know these message types ignore them. Keep and Toss happen on the client;
a client may report them with `image_choice`, which the server only logs.

### Confirming consequential actions

Some tools do something you would not want done on a misheard word — spend
money, send a message, delete something. Set `VOICE_CONFIRM_TOOLS` to a
pipe-separated list of tool names (or mark a drop-in `CONSEQUENTIAL = True`) and
those tools are **refused on the first call**: the agent is told to explain what
will happen and ask you outright. Only after you agree, and the agent calls
`confirm_action` naming that tool, does a retry go through. `confirm_action` is
refused until you have spoken again after the refusal, so the model cannot
refuse, confirm and retry inside one turn. The server checks only that another
final transcript arrived, not what it said: the model has to read your reply as
a yes, so this is a guard against a misheard word, not proof of consent. (The
server-parsed hand-off to an agent is stricter: when it is set to ask first, it
checks that your very next reply, within 90 seconds, is a yes or a no.)

The gate covers calls through the tool dispatcher only. Server-parsed reminder
and memory commands act directly, so do not rely on `VOICE_CONFIRM_TOOLS` for
those. The authorisation is deliberately narrow, but it binds only the tool name
and its primary argument; other parameters of a multi-parameter tool are not
compared on the retry. It is tied to the refused primary argument, so approving one message does not approve a different one, and it
is **used once** — an immediate repeat is refused again. Nothing is confirmed
that was not refused first, and `confirm_action` itself is never gated.

**No built-in tool is gated by default.** With `VOICE_CONFIRM_TOOLS` unset, no
tool requires confirmation unless a drop-in you installed declares
`CONSEQUENTIAL = True` (that opts it in automatically); with neither,
`confirm_action` is not even offered to the model, so this costs nothing until
you ask for it. `VOICE_CONFIRM_TOOLS=off` disables the
mechanism outright, including for drop-ins that declare themselves consequential.

## STT backends

`parakeet-tdt` is the default and runs on the pipeline host — nothing here
changes if you never touch `--stt`.

`remote-transcription` is an **opt-in** backend for any server implementing
OpenAI's `POST /v1/audio/transcriptions` protocol (a Whisper-API server, ...),
so the speech-to-text model can live on another machine and the pipeline host
only makes HTTP calls. The client sends no API key, so the server must accept
unauthenticated requests (or sit behind a trusted proxy that adds the
credential); a key-checking hosted service does not work directly. Give the
server root without `/v1`: the client appends `/v1/audio/transcriptions`. Point
`--remote_transcription_base_url` at such a server and pass
`--stt remote-transcription`:

```bash
~/speech-to-speech-main/.venv/bin/speech-to-speech \
  --mode websocket --ws_host 127.0.0.1 --ws_port 8765 \
  --stt remote-transcription \
  --remote_transcription_base_url http://<your-stt-server>:<port> \
  --remote_transcription_model <model-id-your-server-expects> \
  --tts pocket --pocket_tts_device cpu \
  --llm_backend chat-completions \
  --responses_api_base_url <your-base-url> \
  --responses_api_api_key dummy \
  --model_name <your-model-name> \
  --responses_api_stream
```

| Flag | Default | Meaning |
|---|---|---|
| `--remote_transcription_base_url` | *(unset)* | required with this backend; startup is refused without it |
| `--remote_transcription_model` | `whisper-1` | the `model` form field |
| `--remote_transcription_language` | *(unset)* | the `language` form field; unset lets the server decide |
| `--remote_transcription_progressive_timeout_s` | `1.0` | per-operation (connect/read) timeout for a live partial request, not a total deadline; a partial already in flight can delay a following final by up to this long |
| `--remote_transcription_final_timeout_s` | `15.0` | per-operation (connect/read) timeout for the final request, not a total deadline (a server that trickles bytes can hold the call longer) |
| `--remote_transcription_progressive_window_s` | `15.0` | a live partial uploads only the last N seconds of the utterance |

Audio goes up as a 16 kHz mono PCM16 WAV in a multipart upload; the reply is
read as JSON (`text`, and `language` if the server returns one). Live partials
re-send the audio so far on the same endpoint (at most one in flight; a
partial that arrives while one is running, or after the final started, is
skipped) and follow `--enable_live_transcription` (on by default).

**There is no local fallback.** If the server is down, slow or returns an
error, that turn's transcript is empty and an error is logged — the pipeline
does not load a local model behind your back. A failed health check at startup
(`GET <base_url>/health`) only logs a warning, so the pipeline still boots when
the STT server comes up later.

## TTS backends

`pocket` is the recommended CPU backend (every runbook command passes `--tts pocket`; the
framework's own default for `--tts` is `qwen3`) and requires nothing beyond what SETUP.md
step 0 already lists.

`remote-speech` is an **opt-in** backend for any server implementing OpenAI's
`POST /v1/audio/speech` protocol — defined by that protocol, not by any
particular piece of hardware. The client sends no API key, so the server must accept
unauthenticated requests (or sit behind a trusted proxy that adds the credential); a
hosted, key-checking service such as OpenAI's does not work directly. Give the server
root without `/v1`: the client appends `/v1/audio/speech`. Point
`--remote_speech_base_url` at such a server and pass `--tts remote-speech`;
`pocket` stays installed underneath it as an **automatic, never-silent
fallback** — an unreachable, erroring, empty, truncated, or too-slow remote
response falls through to `pocket` transparently rather than going mute. By
default `pocket`'s weights aren't loaded until the first such failover, at a
measured **~2.1s** cost on that one utterance; pass
`--remote_speech_fallback_preload` to preload them at startup instead, if
that first-fallback latency matters more to you than the extra idle memory.

SETUP.md step 4's command with only the TTS flags changed (`setup.sh`
already installed the `pocket` extra the fallback needs):

```bash
BRAINS_JSON=$PWD/brains.json \
~/speech-to-speech-main/.venv/bin/speech-to-speech \
  --mode websocket --ws_host 127.0.0.1 --ws_port 8765 \
  --stt parakeet-tdt --parakeet_tdt_device cpu \
  --tts remote-speech \
  --remote_speech_base_url http://<your-tts-server>:<port> \
  --pocket_tts_voice jean --pocket_tts_device cpu \
  --llm_backend chat-completions \
  --responses_api_base_url <your-base-url> \
  --responses_api_api_key dummy \
  --model_name <your-model-name> \
  --responses_api_stream
```

**Servers that don't match the OpenAI defaults.** Three optional flags, all
inert unless set: `--remote_speech_source_sample_rate <hz>` (the rate of the PCM
the server returns; default 24000), `--remote_speech_stream_format <value>`
(sent as `stream_format`, whitespace trimmed; some servers only stream incrementally when
it is set), and `--remote_speech_runon_chars_per_s <n>` (run-on guard, off at 0:
audio longer than `2 + len(text)/n` seconds is cut where it stands once audio has
started playing, with no `pocket` replay and no circuit-breaker failure; if
nothing has played yet, it falls back to `pocket` like any failed synthesis).

There is no total-duration cap: a healthy stream of any length plays to the end
(`--remote_speech_max_duration_s` is accepted but ignored). A stalled stream ends
instead -- no audio for `--remote_speech_read_timeout_s`, or audio more than
`--remote_speech_stall_lag_s` (default 10) behind real time -- cleanly once audio has
played (no `pocket` replay), or via `pocket` if nothing has played yet.

| Flag | What it does |
|---|---|
| `--remote_speech_style_channel {instructions,prefix}` | How the per-turn delivery style (and `--remote_speech_instructions`) reaches the server. `instructions` (default) sends the OpenAI `instructions` field. `prefix` is for servers whose style control lives in the text (VoxCPM2 on audio.cpp ignores `instructions`): the style is sent as a parenthesised description at the start of the input, `(warm, slow)Hello.`. From a per-turn note only the part after the last ` - ` is used; an operator value is used whole. Anything else is a startup error. |
| `--remote_speech_extra_body '<json>'` | A JSON object merged verbatim into every request body, e.g. `'{"options": {"guidance_scale": 3.0, "num_inference_steps": 10}}'`. `model`, `input`, `voice`, `response_format`, `stream_format` and `instructions` are refused at startup. Empty (default): nothing added. |

**The expression/prosody handle.** `remote-speech`'s `instructions` field is
the reason this backend exists: unlike `pocket` (good default prosody, no
expression control) or `kokoro` (flat), a server implementing this protocol
can be told *how* to say something, not just *what*. Set the startup value
with `--remote_speech_instructions "..."`. While the pipeline is running, the
same handle is live-settable — no restart — as `speech_style` over the
WebSocket control channel:

```json
{"type": "config_set", "speech_style": "cheerful and upbeat, like a game show host"}
```

`config_get` reports the current value back. It is **empty by default**, and
an empty value means the field is left out of the request entirely rather than
sent blank — an empty `instructions` string is a verified silent failure mode
(HTTP 200, zero bytes of audio) on at least one such server. Nothing is sent
unless you ask for it, so the delivery you get is whatever the model does with
the text itself. `config_set {speech_style: ...}` against `pocket` or `kokoro`
returns a clear error naming the active backend instead of silently doing
nothing, since neither has this handle.

### What your TTS server can tell the cockpit

The cockpit does not assume anything about which TTS backend you run — it
*asks*. On `GET /v1/audio/voices` it reads three things, all optional:

```json
{
  "voices": [{"name": "jean", "kind": "speaker"}],
  "can_clone": false,
  "accepts_instructions": false
}
```

| field | default if absent | what it controls |
|---|---|---|
| `voices` | *(empty — the voice picker hides)* | the names in the cockpit's voice dropdown |
| `can_clone` | `false` | whether the **Advanced — custom voice** panel is shown |
| `accepts_instructions` | `true` | whether `instructions` is transmitted at all |

The reply must be a JSON object. `voices` is parsed liberally: either
objects like those above or plain names, `{"voices": ["jean", "alba"]}` (a
top-level bare array is ignored).

Serving none of this is fine — the endpoint is optional and a server that
doesn't answer simply gets the defaults above. But a server that *does* answer
gets a cockpit whose dropdown matches reality, which matters more than it
sounds: some servers answer an unknown voice with `200 OK` and zero bytes
rather than an error, so a stale dropdown produces silence instead of a
message you can act on.

## Custom voices (voice cloning)

The settings panel's **Advanced — custom voice** section lets you add your own
voices to the dropdown: record 10–30 seconds of speech in the browser, or
upload a clip (`.wav`, `.aiff`, `.flac`, `.ogg`, `.mp3` — not `.webm`/`.m4a`;
convert those first). With the default pocket-tts voice the sample stays on your
machine. If you use a remote speech server with voice design enabled
(`VOICE_DESIGN_TOOLS`, on by default for that backend), the recording is sent to
that server instead, and the cloning panel is shown whatever `can_clone` says:
check its retention policy and get the speaker's consent first, or set
`VOICE_DESIGN_TOOLS=off`. For pocket-tts, the server builds a voice state from it once
(a few seconds of CPU), stores it under `VOICE_CLONE_DIR`
(default `~/speech-to-speech/voices/`, safe across framework reinstalls), and
the voice appears in the dropdown on every connected client. Switching voices
speaks a short audition sample so you hear the result immediately
(`VOICE_AUDITION_TEXT`, set to `off` to disable). The browser stops recording at 30 seconds;
uploads are limited to 25 MiB and 120 seconds of decoded audio, and pocket-tts
truncates a sample to its first 30 seconds (a remote server applies its own limits). Clean audio matters: background noise, echo,
and compression artifacts become part of the cloned voice, so record somewhere
quiet (Kyutai recommends cleaning the sample first — e.g. Adobe's free
[Enhance Speech](https://podcast.adobe.com/en/enhance)).

**One-time setup** — pocket-tts ships its clone-capable weights behind a
Hugging Face terms gate. Until you complete this, the cockpit shows a
friendly error instead of building voices (already-built custom voices keep
working regardless):

1. Accept the terms at <https://huggingface.co/kyutai/pocket-tts>
   (any HF account; approval is automatic).
2. On the box that runs the pipeline, log that account in as the service
   user: `~/speech-to-speech-main/.venv/bin/hf auth login` (or place a token at `~/.cache/huggingface/token`).
3. Restart the pipeline service — it re-downloads the model weights with
   cloning enabled (~220 MB, one time).

`soundfile` must be installed in the pipeline's venv for non-WAV uploads and
recording normalization: `~/speech-to-speech-main/.venv/bin/pip install soundfile`.

**Consent notice**: pocket-tts's license prohibits "voice impersonation or
cloning without explicit and lawful consent." Clone only voices you have the
right to clone — your own, or a consenting speaker's.

**Persistence.** Whichever voice you pick in the panel — built-in or
cloned — is remembered across restarts, so it survives a service restart
without editing the unit file's `--pocket_tts_voice`/`--remote_speech_base_url`
argv. It's stored next to your persona file as `voice_choice.json`
(override the location with `VOICE_CHOICE_FILE`). To reset, delete that file
or just pick another voice from the panel.

## Phone context (optional)

The settings panel has a **Phone context** toggle, **off by default**: "Share
location & phone state". When you turn it on, the browser streams your
approximate location (via the W3C Geolocation API), timezone, and battery
level/charging state to your own voice server over the same WebSocket the
rest of the cockpit already uses — no new endpoint. This lets tools like
`get_weather` and the LLM's sense of "now"/"here" work without you naming a
place every time.

**Where your location goes from there — read this before turning it on:**

- **Local map lookups are offline.** When `VOICE_PLACES_DB` is set, reverse
  geocoding and nearby searches use that local database and make no map
  service request. Without the database, Nominatim is disabled unless
  `VOICE_NOMINATIM_FALLBACK=on`; that fallback sends coordinates rounded to
  three decimals. Ratings, reviews and lookups the local map cannot answer
  may go to an online search (see *Nearby places* below: Brave receives
  coordinates rounded to two decimals; the web-search fallback can receive the
  query and the town name).
- **Open-Meteo**, when `get_weather` runs without a named place: phone
  coordinates are rounded to two decimals (about 1 km) before they are sent to
  `https://api.open-meteo.com/v1/forecast`. A configured home location is sent
  at the precision you configured it.
- **The active brain.** The ambient town line and nearby results are added
  only for a brain marked `"local": true` in `brains.json`; a brain without
  that flag still receives your local time and timezone. Nearby uses a phone
  fix only while its sending client is connected and for ten minutes after
  disconnect; ambient context and weather use the 30-minute rule below.
- **A fallback brain can see more.** If a request fails over to a fallback
  brain (the `"fallback"` note in the brain section), the fallback receives a copy of
  the original request. A fallback marked `"local": true` gets all of it. For other
  fallbacks the filter removes memory and memory tools, but your town or
  approximate coordinates, calendar answers, reminder text, nearby results and the conversation itself
  are still in that copy. Use a trusted local fallback for private
  conversations, or set `VOICE_FALLBACK_BRAIN=off`.
- **Switching brains does not wipe device threads.** Changing brains resets the shared
  chat, but a device with its own persona keeps its separate conversation, including
  anything private already spoken or returned by tools. Reset each such device's thread
  before switching to an untrusted endpoint, or restart the pipeline. The local-only
  rules govern new lookups, not what a thread already holds.
- **The `"local": true` flag is trusted, not checked.** Town, calendar,
  reminders and nearby results key off the registry entry marked active, which
  is not necessarily the endpoint on the pipeline's command line. Keep the
  entry the pipeline starts on in step with its `--responses_api_base_url`
  and `--model_name`.

Set `VOICE_PHONE_CONTEXT=off` on the server and this pipeline ignores phone-context updates; the browser still sends them (to whatever socket it is pointed at) until you switch sharing off in the settings panel.

Location updates are throttled client-side (moved >100m or 5+ minutes since
the last send). Ambient context and weather expire 30 minutes after the last accepted
phone-context update; battery and timezone updates count as updates and can
extend that interval. Nearby places use the connected-client rule above. Denying
the browser's location permission prompt turns the toggle back off. Set
`VOICE_PHONE_CONTEXT=off` on the server to disable the feature entirely,
regardless of what any client has toggled.

Any browser works — a phone gives GPS-grade accuracy, a desktop typically
falls back to coarser IP/network-based geolocation, which is still useful for
timezone/weather purposes.

## Nearby places: how it works and trade-offs

Nearby lookups use the local OpenStreetMap database first. They usually return
in about 0.1 seconds and keep the phone's location on your own server; category tags and opening
hours make the nearest open cafe, pharmacy, fuel stop, or park precise. The
map has no ratings or reviews and may miss small or newly opened businesses.
Its extract date appears in the cockpit, where **Update maps** starts an
atomic refresh. Google Maps offline areas cannot be reused by Patchbay.

When the local map has no match, or you ask for the best rated places or
reviews, Patchbay can use Brave Place Search if `BRAVE_SEARCH_API_KEY` is set.
It sends coordinates rounded to two decimals (about 1 km) and can return
ratings, review counts, and current place details; API use may incur cost under
your Brave plan. Without a key, Patchbay falls back to its existing DuckDuckGo
web search using your question and the town name from the local map, never coordinates. Web
results are less structured and may be less reliable for nearby businesses.
Answers from either online source begin **“From the web:”**.

## Picture generation: how it works and trade-offs

An explicit request to make, draw, paint, or generate an image starts the
optional `make_picture` tool on the configured image server. The voice reply
confirms the job while it runs, and the finished image appears in the cockpit
and connected clients. Generation needs a separately configured image service
and its compute capacity; speed and cost depend on that service. The server
receives the picture prompt. **“Show me a picture of …”** uses the separate
image search tool instead of generating a new image.

## Reminders and lists: how it works and trade-offs

Say "remind me at 2 to call Dana", "remind me in 20 minutes to check the oven", "remind me
tomorrow morning to …", "what are my reminders", "cancel the oven reminder", or for the list "add
milk to my list", "what's on my list", "check off milk". The server recognises these phrasings
itself and carries them out before the model answers, so a small model that skips tool calls still
sets the reminder; the model only says the result. Anything phrased differently goes to the model,
which has the `reminder` and `todo_list` tools. A request with no time ("remind me to call Dana")
is not saved: the assistant asks when.

Reminders are stored on the server and survive restarts. Asked from a device that has its own
device persona, a reminder belongs to that device and fires there; otherwise it is shared and goes
to every connected client. When one is due the device gets a `reminder` message (a watch or desk
display shows it), a card if it has a screen, and, when nobody is talking, the assistant says
"Reminder: …" in that device's voice. A device that is offline gets it as soon as it reconnects,
marked as missed. A device that sleeps can wake itself: the server sends each device its upcoming
reminders so it can set its own alarm (see `docs/contracts/ws-client-protocol.md`).

Trade-offs: times are understood in one time zone (`VOICE_REMINDERS_TZ`); "at 2" means the next
2:00 that is not between 1 and 6 AM; there are no repeating reminders and one list, not several
named ones. Items are split on commas ("milk, eggs and bread" is three), so "mac and cheese" stays
one item, and so does "milk and eggs" said without a pause. A cancel or check-off acts only when
every word you said is in one reminder or item; otherwise the assistant asks which one. The spoken
alert waits until no one is talking and no answer is in progress (it never interrupts), and plays
on every connected client, because reply audio is shared. Anything that would read reminder or list
texts back (listing, cancelling, checking off) is refused on a cloud brain unless
`VOICE_REMINDERS_CLOUD=on`; adding works everywhere.

## Answer cards: how it works and trade-offs

When the server answers the weather where you are, your calendar (today, tomorrow, next) or a
reminder or list request, a client with a screen also gets a small card: the temperature with high,
low and a condition symbol; the next event's time and title; the reminder's time and text. Cards are
drawn on the server (Pillow), black with large text so they read at a glance on a small round
AMOLED, and sized for the client's declared screen (round screens keep everything inside the
circle). Only the client that asked gets one, and only if its hello says it can show images; mirror
clients get a copy. The spoken answer is the same with or without a card. A weather tool that
replaces the built-in `get_weather` produces no card.

## Install as an app

The web client (`webclient/`) is an installable Progressive Web App
(`manifest.json` + `sw.js`) — installing it gives you an icon that launches
straight to the cockpit, no browser chrome, on whatever device you install it
on. This is the same install flow every PWA uses; nothing here is specific to
this project.

**A service worker only registers in a secure context**, so this needs one of:
- `https://` — your own reverse proxy in front of `serve.py`, or `serve.py
  --certfile ... --keyfile ...` directly (see `serve.py --help`).
- `http://localhost` / `http://127.0.0.1` — works with no certificate at all,
  which is why this is the easiest way to try it on the same machine the
  server runs on.

A plain `http://` address on another device's LAN hostname is **not** a
secure context, so install won't be offered there — this is a browser
restriction, not something this app can opt out of. If you want to install
on a phone or tablet over your LAN, put a reverse proxy with a trusted
certificate in front of it, or use a self-signed cert and install its CA on
the device first (browsers won't offer install behind an untrusted cert
warning either).

**Per platform:**
- **Chrome/Edge (desktop):** an install icon appears in the address bar, or
  use the menu → "Install Patchbay…" / "Cast, save, and share" → "Install page
  as app".
- **Chrome (Android):** menu → "Add to Home screen" / "Install app".
- **Safari (iOS/iPadOS):** Share sheet → "Add to Home Screen". iOS doesn't
  fire the same install-prompt event Chrome does, so there's no in-app
  install button here — this is the only path on iOS, and it's what the
  `apple-mobile-web-app-*` meta tags and touch icon in `index.html` are for.
- **Fire OS / Silk (e.g. Echo Show):** **cannot install a PWA.** Fire OS's
  Silk browser has no PWA install support at all — the install control in
  the settings panel simply never appears there, same as on any browser that
  doesn't support it. Getting an installable icon on an Echo Show needs a
  native APK wrapping a WebView (or a TWA-style shell) pointed at your
  cockpit's URL; that's outside what a PWA manifest can do.

Once installed, an update control appears in the **service panel** (the gear
icon) when the browser finds a newer service worker (`sw.js`) waiting — click it to
reload onto the new version. A change to `index.html` alone shows up on the next
successful online navigation or reload. The service worker itself
(`webclient/sw.js`) never caches dynamic state (brain/config/HA endpoints) and
serves the shell network-first, so an offline load only ever shows the last
version you actually had open, never something stale served in place of a
live connection.

## Tests

Run the suite in the framework's venv — the patch modules import its
packages (`httpx`, `numpy`, `openai`, `pydantic`), so the system `python3`
cannot collect them. `pytest-timeout` fails any single test that runs past
300 s (set in `pytest.ini`) instead of letting a hung test run forever. From the repo root:

```bash
~/speech-to-speech-main/.venv/bin/pip install pytest pytest-timeout
~/speech-to-speech-main/.venv/bin/python3 -m pytest patches/ examples/ webclient/ -q
```

If you installed somewhere other than the default `~/speech-to-speech-main`
(a custom `INSTALL_DIR`), use that install's `.venv/bin/` in every command
here, and `export INSTALL_DIR=<that path>` first so `patches/test_apply_pack.py`
finds the install (without it, one test skips). Add `-rs` to see each skip's reason.

`webclient/test_webclient.py` drives the real `index.html` in a headless
Chromium with a fake microphone, against a stub control websocket, to cover
client behaviour no unit test can reach — the wake-word mic handoff, the
permission gate, the settings dialog's focus trap. It needs a browser, also
in the venv:

```bash
~/speech-to-speech-main/.venv/bin/pip install playwright websockets
~/speech-to-speech-main/.venv/bin/python3 -m playwright install chromium
```

On a minimal image (for example a slim Docker image) the second command
fails with `libatomic.so.1: cannot open shared object file`: Playwright's own
driver needs that library, so run `sudo apt install libatomic1` before it.
Chromium also needs system libraries; install them with
`sudo ~/speech-to-speech-main/.venv/bin/python3 -m playwright install-deps chromium`.

The browser tests (`webclient/test_webclient.py`) skip (rather than fail)
when `playwright`, `websockets` or Pillow is not installed in the venv, and
when Chromium fails to launch for any reason
(no `playwright install chromium`, or its system libraries missing), so a
missing library can look like a skip. If Playwright's own driver cannot start
(the `libatomic.so.1` case above), every browser test shows as an error instead.
A skipped suite still passes on a machine that
only runs the pipeline, but then the client is untested, so check the skip
count in the pytest summary before trusting a green run.
Some skips are expected even with everything installed. Measured on two
clean hosts (Python 3.12 and 3.14) with the browser suite installed, about 25
skips fall in these groups, each saying why in the `-rs` summary: the echo-gate
tests that need benchmark recordings (not shipped; the largest group); two voice-design
tests that need a live speech server (`VOICE_DESIGN_LIVE_URL`, and
`VOICE_DESIGN_LIVE_WAV` for the second); one VAD-case test that needs the real
`speech_to_speech` package rather than the suite's stub; one wake-word test
that needs `openwakeword` (it runs, and must pass, once `openwakeword` is
installed); four that need the maintainer's release tooling (not shipped); and
one that needs `node` (it runs when `node` is on `PATH`). The exact count moves
with those conditions, so read the reasons rather than matching the number.
Both of the browser suite's servers bind ephemeral ports on localhost, so it is safe to run on the same box as a live agent.

## Attribution & acknowledgments

This project borrows ideas as well as code, and gladly says so:

- [`speakrail/speakrail`](https://github.com/speakrail/speakrail) (Apache-2.0) — the lexical backchannel test (a short reply over the assistant tiled entirely from acknowledgement phrases), reimplemented in `patches/backchannel.py`; the duck-then-decide barge-in design it pairs with.
- [`huggingface/speech-to-speech`](https://github.com/huggingface/speech-to-speech) (Apache-2.0) — the STT/LLM/TTS pipeline this cockpit drives.
- [`met4citizen/TalkingHead`](https://github.com/met4citizen/TalkingHead) + HeadAudio by Mika Suominen (MIT) — earlier releases shipped a 3D head built on them; it has been replaced by the character player.

Patchbay's own code is MIT (`LICENSE`). Six files in `patches/` replace and modify framework source files and remain Apache-2.0 (`LICENSES/Apache-2.0.txt`, marked as modified in their headers). See `NOTICE` for attribution.
