# Security

## Supported versions

Only the latest release gets fixes.

## Reporting a vulnerability

Report privately through GitHub: this repository's **Security** tab →
**Report a vulnerability**. Please don't open a public issue for it.

## What you are running

Patchbay has **no authentication anywhere**. It is built for one person's own
machine or trusted network, and the network is the whole perimeter. This is
what that means in practice.

### What listens

| Port | Process | What it is | Bound to |
|---|---|---|---|
| 8765 | pipeline | the WebSocket: audio in and out, transcripts, and every control message | `--ws_host`. SETUP.md's first run passes `127.0.0.1`; the systemd template passes `0.0.0.0`; if you omit the flag, the patched default is `127.0.0.1` — `0.0.0.0` only when you pass it explicitly |
| 8443 | pipeline | optional TLS copy of the same WebSocket, only when `VOICE_WS_CERTFILE` and `VOICE_WS_KEYFILE` are both set (`VOICE_WSS_PORT` moves it) | same host as 8765 |
| 8797 | `services/tyger/run.sh` | optional turn-taking sidecar (only if you install it): `/health` and the `/v1/floor` WebSocket, unauthenticated | `--host`, default `127.0.0.1` |
| 8770 | `webclient/serve.py` | HTTP (or HTTPS with `--certfile`/`--keyfile`): the cockpit's files, `/models` + `/v1/models` (reports whether 8765 is listening), and `/ha/states`, `/ha/stream`, `/ha/intent` only when `HA_URL` and `HA_TOKEN` are set | `--host`, default `127.0.0.1`; the systemd template passes `0.0.0.0` |

Anything that can reach 8765 is a full participant in the one shared session:
it hears the live audio and transcripts, receives the recent conversation
history (the last 50 turns by default) when it connects, and it can rewrite the
persona, switch the brain and model, reset the chat, list, edit, forget and
restore the stored memory, start a map download, upload or delete cloned
voices, toggle the wake word, re-import drop-in tools, and answer an agent-lane
approval request (`permission_respond`). Treat every connected client as a
trusted operator.

`serve.py` serves every file under `webclient/`. Don't keep private keys or
anything else private in that directory (including `webclient/certs/`, which
is gitignored but not hidden from the server).

### Origin checks are not authentication

`VOICE_WS_ORIGINS` (and the same-host rule used when it is unset or empty) filters
which **browser pages** may open the WebSocket. It stops a web page on
another site from connecting through your browser. A non-browser client
sends no `Origin` at all; the default admits it, as does any allowlist that
includes `-`. It is not a login.

The same-host rule compares the `Origin`'s hostname with the `Host` header's
hostname — which alone could not stop DNS rebinding (a hostile hostname that
resolves to your machine produces a page whose `Origin` and `Host` match).
That case is covered by a separate **Host-header allowlist**, enforced on
both the pipeline's WebSocket and `serve.py`, in every configuration
including `VOICE_WS_ORIGINS` set: a rebinding request always carries the
attacker's hostname, so any Host that is not an IP literal, `localhost`
(or `*.localhost`), one of this machine's own names — hostname, FQDN,
`<hostname>.local`, and its Tailscale MagicDNS name when installed — a
hostname named in `VOICE_WS_ORIGINS`, or an entry of `VOICE_ALLOWED_HOSTS`,
is answered with `403`. Its remaining limit: a hostname you allow yourself
(`VOICE_ALLOWED_HOSTS`, or one named in `VOICE_WS_ORIGINS`) is trusted as
fully as a same-machine page can be, and `VOICE_ALLOWED_HOSTS=*` disables
the check altogether.

### The Home Assistant deck

With `HA_URL` and `HA_TOKEN` set, `serve.py` forwards write requests from
`/ha/intent` to Home Assistant, for a fixed list of domains and services
that includes `lock.unlock`. The token stays inside `serve.py`. A write must
be a `Content-Type: application/json` POST (else `415`), and if it carries an
`Origin`, that Origin's hostname must match the `Host` header (else `403`).
That blocks a cross-site form or `text/plain` POST from a page you visit,
and the Host allowlist (above) now stops a rebinding page from reaching this
route at all. It does not stop anything that can reach port 8770 directly —
`curl` sends no `Origin`. With Home Assistant
configured, keep `serve.py` on `127.0.0.1`, or put real authentication in
front of it.

### Other things that follow from the design

- **Drop-in tools are code.** `VOICE_TOOLS_DIR` names a directory whose
  `.py` files the pipeline imports and runs. Treat that directory like your
  shell profile.
- **Camera and screen frames are written to disk.** When a client shares its
  camera or screen, the latest frame is written to
  `/dev/shm/voice_camera_frame.jpg` / `/dev/shm/voice_screen_frame.jpg`
  (`VOICE_CAMERA_FRAME`, `VOICE_SCREEN_FRAME`) with the process's default
  file permissions — world-readable under the usual `022` umask — and stays
  there until it is overwritten or the machine reboots.
- **Phone context has explicit egress paths.** If a browser turns on *Phone
  context*, it sends its location, timezone and battery state to the voice
  server. Nearby lookup uses `VOICE_PLACES_DB` locally. Nominatim is disabled
  by default; setting `VOICE_NOMINATIM_FALLBACK=on` allows rounded (three
  decimal) coordinates to be sent only when the local database is unset.
  `get_weather` sends coordinates rounded to two decimals to Open-Meteo.
  The ambient town line and nearby results go only to brains marked
  `"local": true`; a brain without that flag still receives your local time
  and timezone. Ratings and lookups the local map cannot answer can go to
  Brave (coordinates rounded to two decimals) or a web search (query and town).
  Calendar and reminder privacy checks apply to fresh lookups; a cached answer can
  survive a brain switch and be reused on the new endpoint if the same words are
  repeated at the same turn number, so restart the pipeline before switching to an
  untrusted provider.
  Switching brains resets only the shared chat; device-persona threads keep
  earlier replies, so reset them or restart before switching to an untrusted
  endpoint.
  The flag is read from the active registry entry and is not checked against
  the endpoint the pipeline was started with, so keep the two in step.
  A fallback marked `"local": true` receives the complete original request. For
  other fallbacks, memory and memory tools are removed, but your town or
  approximate coordinates (the ambient location line), calendar answers, reminder text, nearby results
  and conversation history are not. Use only trusted fallbacks, or set
  `VOICE_FALLBACK_BRAIN=off`. `VOICE_PHONE_CONTEXT=off` disables phone context
  server-side.
- **A device id is a claim, not an identity.** A client's `client_hello`
  `device_id` is whatever it says. Any client that can reach the socket can
  send another device's id and then read or change that device's persona
  tier (`persona_scope: "device"`), the same as it can change the global
  persona today. The device tier separates characters; it does not protect
  one client from another.
- **Voice cloning needs consent.** pocket-tts's licence prohibits voice
  impersonation or cloning without explicit and lawful consent. Clone only
  voices you have the right to. With a remote speech server and voice design
  enabled, an uploaded recording is sent to that server rather than processed
  locally; set `VOICE_DESIGN_TOOLS=off` to prevent that.
- **Memory extraction can race with a brain switch.** The background extraction request carries stored memories and is sent through whatever client is current when it runs, so a switch from a trusted to an untrusted endpoint at that moment can send it there. If you switch between such endpoints, start the pipeline with `VOICE_MEMORY_EXTRACT=off` or use separate processes.
- **Memory is an unencrypted SQLite file.** It lives under
  `${XDG_DATA_HOME:-~/.local/share}/patchbay/` and Patchbay does not set
  file or directory permissions on it. Keep that directory private and run
  the service with a restrictive umask; local storage is not access control,
  and any connected client can read and edit it from the Memory panel.
- **Logs can hold private text.** With `remote-speech`, each synthesis request logs the complete spoken input at INFO, including answers the tool logger deliberately omits (calendar, reminders, lists). Restrict log access and retention.
- **API keys** belong in the mode-`0600` files `brains.json` points at
  (`api_key_file`), and secret env vars in a systemd `EnvironmentFile=`, not
  in `Environment=` lines (unit files are readable by any local user via
  `systemctl cat`). `brains.json` is gitignored; keep it that way.
- **Calendar feed URLs are bearer secrets.** A private ICS link lets whoever
  holds it read the whole calendar, no login. Keep them in the mode-`0600`
  file `VOICE_CALENDAR_ICS_FILE` names (it is refused if group- or
  world-readable), never in `Environment=` lines, a repo or a chat. The
  calendar tool is read-only, speaks only titles and times (never location or
  description), keeps URLs out of logs and errors, and caches the last copy
  under `~/.cache/patchbay/calendar/` (mode `0700`/`0600`). Event titles go
  only to the active brain when it is marked `"local": true` (unless
  `VOICE_CALENDAR_CLOUD=on`); a fallback brain still sees them if the request
  fails over. If a
  link leaks, regenerate it in your calendar app. See [docs/calendar.md](docs/calendar.md).

## Exposing it beyond this machine

Bind `0.0.0.0` (or a LAN/VPN address) only when you mean every device that
can reach that address to have everything above. README's *Who can connect*
covers the WebSocket side; `patches/README.md` *Remote access / HTTPS*
covers TLS. If you need real access control, put a reverse proxy with
authentication in front of both ports and keep the processes themselves on
`127.0.0.1`.
