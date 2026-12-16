# Patchbay setup runbook

Executable steps for a human, an agentic model, or an agent (e.g. Hermes).
Each step is one exact command, its expected output, and what to do if the
output doesn't match. Run the steps in order; do not skip ahead.

The path below runs everything on **one machine**, bound to `127.0.0.1`, and
you open the cockpit at `http://localhost:8770` on that same machine. Reaching
it from a phone or another computer is a later, explicit step (step 6, *Remote
access over HTTPS*) — read README's *Who can connect* before you do it.

## 0. What you need

- Linux, with `python3` (tested on 3.10, 3.12 and 3.14) including its `venv`
  module, `git`, and `curl`.
- About **6 GB free disk**, measured on a fresh install (Python 3.12): the
  framework's venv ~2.6 GB (torch alone ~770 MB), pip's download cache in
  `~/.cache/pip` ~0.85 GB, and ~2.7 GB of model weights fetched on the first
  pipeline start. The table below itemises it.
- A microphone and a browser (Chrome/Edge/Firefox — any recent build) on the
  same machine. Not needed to verify the install: step 4 has a no-microphone
  check.
- An **OpenAI-compatible chat-completions LLM endpoint**, reachable from this
  box — local (llama.cpp, vLLM, Ollama, an LLM router) or remote. It does not
  matter which; you supply the URL in step 3.
- No GPU is required. STT (`parakeet-tdt`) and TTS (`pocket`, selected with `--tts pocket`)
  both run CPU-only; a GPU only helps the LLM, which is a separate process
  you are pointing at, not something this repo runs for you. `setup.sh`
  installs the CPU build of torch; if you want a CUDA build anyway, swap it
  in after setup finishes (`pip install torch torchaudio --index-url
  https://download.pytorch.org/whl/cuXXX` in the venv).

Verify the prerequisites:

```bash
python3 --version && python3 -c 'import venv, ensurepip' && git --version && curl --version | head -1
```

Expected output: three lines — `Python 3.x.y`, `git version x.y.z`, and
`curl x.y.z (...)` — and no traceback. (`python3 -m venv --help` is not a
substitute check: on Debian/Ubuntu it succeeds even when the package that
lets venv actually create environments is missing.)

What if it didn't: a `ModuleNotFoundError: No module named 'ensurepip'`, or
`git`/`curl` not found. On Debian/Ubuntu:

```bash
sudo apt install python3-venv git curl
```

**Don't have an LLM endpoint yet?** One local path is
[Ollama](https://ollama.com): install it, pull a small model (e.g. `ollama
pull llama3.2` — not tested by us; Llama 3.2 is under Meta's Llama 3.2
Community License), and it serves an OpenAI-compatible API at
`http://localhost:11434/v1` — check it with the same `curl .../models`
command step 3 teaches. If you'd rather rent a model than run one, a hosted
provider works too — see `python3 patches/brain_lanes.py show openrouter`
(or `show nvidia-nim`, `show anthropic`) for what each needs and a
paste-ready `brains.json` entry. Either way, step 3 is where it plugs in.

### What gets downloaded, and under which licence

Decide here, before step 1. Nothing below is redistributed by this repo;
each is fetched from its own source onto your machine. (Patchbay's own code is
MIT. The six files in `patches/` that replace framework files stay under the
framework's Apache-2.0 and are marked as modified; see `NOTICE`.)

| What | Approx. size | Licence | Where it lands | When |
|---|---|---|---|---|
| `huggingface/speech-to-speech` framework, pinned commit | ~8 MB checkout | Apache-2.0 | `~/speech-to-speech-main` | `./setup.sh` |
| torch + torchaudio, CPU wheels | ~770 MB installed (196 MB torch wheel) | BSD-3-Clause | the venv | `./setup.sh` |
| The framework's other Python dependencies | rest of the ~2.6 GB venv | various (per package) | the venv, plus `~/.cache/pip` | `./setup.sh` |
| `nvidia/parakeet-tdt-0.6b-v3` (speech-to-text) | 2.4 GB | CC-BY-4.0 | `~/.cache/huggingface/hub` | first pipeline start |
| `kyutai/pocket-tts-without-voice-cloning` (text-to-speech) | ~221 MB | CC-BY-4.0 | `~/.cache/huggingface/hub` | first pipeline start |
| `snakers4/silero-vad` (voice activity detection) — this is the model **and its repository code**: the pipeline runs `torch.hub.load("snakers4/silero-vad", ..., trust_repo=True)` on a branch, not a pinned revision, so the code that runs is whatever that repository holds when the cache is first filled | ~36 MB | MIT | `~/.cache/torch/hub` | first pipeline start |
| NLTK `punkt_tab` + `averaged_perceptron_tagger_eng` data | ~22 MB | per NLTK data package (not checked by us) | `~/nltk_data` | first pipeline start |

Optional, only if you turn the feature on:

| What | Licence | When |
|---|---|---|
| `kyutai/pocket-tts` (clone-capable TTS weights, gated — accept terms on Hugging Face) | CC-BY-4.0 | *Custom voice cloning*, step 6 |
| `openwakeword` + `onnxruntime` packages | Apache-2.0 (openWakeWord code) | *Wake word*, step 6 |
| openWakeWord pre-trained models, including `hey_jarvis` | **CC BY-NC-SA 4.0 — non-commercial** | *Wake word*, step 6 |

On Python 3.10–3.12, `setup.sh` also installs the framework's optional
`kokoro` TTS extra (not used unless you pass `--tts kokoro`); on 3.13 and
newer it skips it (step 1).

## 1. Clone and install

```bash
git clone <this-repo-url> patchbay
cd patchbay
./setup.sh
# optional: INSTALL_DIR=/custom/path ./setup.sh
```

This clones `huggingface/speech-to-speech` pinned at the commit the patch
pack was built against into `~/speech-to-speech-main`, creates a venv there,
installs CPU torch, the framework, and its `pocket`/`websocket` extras (plus
`kokoro` on Python below 3.13) and the `icalendar` and `recurring-ical-events`
packages (used only by the optional calendar tool, but installed unconditionally,
so a failure there stops setup), applies the cockpit's patch pack on top, and
copies `brains.json.example` to `brains.json` if you don't have one yet.

Expected output: the last line printed is exactly `SETUP OK`.

Custom location: `export INSTALL_DIR=/absolute/path` before `./setup.sh`, keep it
exported, and read `~/speech-to-speech-main` as `$INSTALL_DIR` in every later
command (the `.venv/bin/...` paths in steps 3-6 and the service units). `apply.sh`
also honours a `DEST` environment variable, so keep that unset unless you mean it.

What if it didn't say that: the script uses `set -euo pipefail`, so it
stopped at the first failing command and printed that command's own error
above. Its own sentences, and what they mean:

- `python3 cannot create virtual environments on this system (the venv module is missing). On Debian/Ubuntu: sudo apt install python3-venv   then re-run ./setup.sh`
  — step 0's prerequisite. Nothing was created yet; install it and re-run.
- `git is not installed. On Debian/Ubuntu: sudo apt install git   then re-run ./setup.sh`
  — same.
- `INSTALL_DIR already exists: <path>` followed by `Remove it or set
  INSTALL_DIR to a fresh path, then re-run.` — an earlier attempt got past
  the clone. `setup.sh` never installs over an existing directory: remove it
  (`rm -rf ~/speech-to-speech-main`, if it is the one from that attempt) or
  run `INSTALL_DIR=/fresh/path ./setup.sh`.
- `Skipping the optional kokoro TTS extra: it does not support Python 3.14 yet (pocket, the default TTS, is unaffected).`
  (with your Python version) — **not an error**; setup continues.
- A `pip install` failure (network, or a missing build toolchain for a
  native extension) — read the pip error, fix it (e.g. `sudo apt install
  build-essential python3-dev` on Debian/Ubuntu), remove the partial
  `INSTALL_DIR` as above, and re-run.

## 2. Verify the install

```bash
./setup.sh --check
```

If you set `INSTALL_DIR` in step 1, pass the same value here:
`INSTALL_DIR=/custom/path ./setup.sh --check`.

Expected output: four lines, and the command exits `0`:

```
CHECK venv: PASS venv found at <install-dir>/.venv
CHECK package-import: PASS speech_to_speech's patched entry points import cleanly from the venv
CHECK patches-applied: PASS all patch files present and unchanged (idempotent re-run confirmed)
CHECK playwright (optional): FAIL not installed in the venv (<install-dir>/.venv, where the tests run) — webclient browser tests will skip, rest of the suite still runs
```

The three required checks must say `PASS`. The `playwright` line is
optional: on a fresh install it says `FAIL`, which only means the browser
test suite would skip (README *Tests* installs it); it never affects the
exit code.

What if a required check FAILs (exit code non-zero): the FAIL line names the
reason and the fix inline — `run ./setup.sh first, or set INSTALL_DIR to
where it lives` for a missing venv, `run: bash patches/apply.sh` for a patch
pack that is missing or out of date. Before running that on an install you have
modified, use the same `INSTALL_DIR` and `bash patches/apply.sh --dry-run` first:
a real run overwrites the listed `OVERWRITE` files, including edits of your own.
A `package-import` FAIL is not necessarily a missing patch (the check hides the
underlying error): run `.venv/bin/python3 -c "import
speech_to_speech.brain_control, speech_to_speech.connections.websocket_streamer"`
from the install directory to see the traceback. This command is read-only: it never
installs, clones, or writes anything, so loop on it freely.

## 3. Configure the brain

```bash
test -e brains.json || cp brains.json.example brains.json
```

`setup.sh` already made this copy in step 1 if `brains.json` didn't exist;
the `test -e` guard means this command never overwrites one you have
edited. `brains.json` is gitignored — it can name your API key files, so
never commit it.

**Not sure what to put in it?** `setup.sh` also ran a loopback-only scan for
a local model server already running on your box and printed what it found.
Missed it, or want to check again later:

```bash
~/speech-to-speech-main/.venv/bin/python3 patches/brain_discovery.py
```

It checks the usual local ports (Ollama, LM Studio, llama.cpp, vLLM/LocalAI,
KoboldCpp, Jan) and prints a ready-to-paste `brains.json` entry for anything
that answers — it never writes `brains.json` for you. Every run names the
target set it scanned on its first line.

Model server on a different box? The scan won't see it by default — say so
explicitly:

```bash
~/speech-to-speech-main/.venv/bin/python3 patches/brain_discovery.py \
  --host 10.0.0.20
# or sweep a private block (a /24 at most):
~/speech-to-speech-main/.venv/bin/python3 patches/brain_discovery.py \
  --cidr 10.0.0.0/24
```

See README's "Finding your local model server" for what it probes, the
guards on `--cidr`, and `BRAIN_DISCOVERY_URLS` for a port it doesn't know.

Edit `brains.json`: make the entry you want the pipeline to start on the
**first** entry whose `available` is `true`, set its `base_url` to your LLM
endpoint's `/v1` base and `model` to the explicit model id it serves, and use
the same URL and model id in step 4's command line (the pipeline starts on its
command line; the registry's first available entry is only what the panel
shows as active, and it decides what counts as "local" for the privacy
rules below). Only `local` ships `available: true` by default (Ollama's default
address); `local-alt` and `frontier` ship `available: false` — leave them
that way unless you're using them. `local-alt` needs a real port for whatever
you run there (see its `note`); `frontier` needs an `api_key_file` you likely
don't have yet — safe to ignore both for a first run.

The example marks the two local lanes with `"local": true`. Keep that field
only on endpoints running under your control, and remove it from any endpoint
outside your trust boundary (a hosted provider, a shared server): Patchbay's shared long-term
memory is injected and its voice tools are enabled only for the active brain
with this explicit flag. Unmarked and hosted brains do not receive memory.
The cockpit's Memory panel provides reversible edits and an Undo action.

`frontier`'s `api_key_file` points at a plain env-style file: one `VAR=value`
line per key, `#` comments and blank lines ignored, `~` expands to your home
directory, and it should be mode `0600` (it holds a secret). `api_key_var`
names which line in that file to read. `python3 patches/brain_lanes.py show
<type>` (e.g. `openrouter`, `nvidia-nim`, `anthropic`) prints exactly which
var each hosted provider expects and where to get a key.

Verify the endpoint answers before starting the pipeline:

```bash
curl -sf <your-base-url>/models
```

A hosted endpoint that needs an API key rejects that plain request, so send
the key too (put it in `$KEY` first; do not paste it into a file you commit):

```bash
curl -sf -H "Authorization: Bearer $KEY" <your-base-url>/models
```

If you already wrote a `brains.json`, `brain_lanes.py check` does this for
every entry, including the ones marked `available: false` (it reads each
entry's key itself, and an unfinished example entry such as `frontier` with its
placeholder key file reports a failure and makes the command exit 1; delete
the entries you do not use, or judge the line for your own entry): it validates each entry and
probes its `/models`. Without `--brains-json` it reads `$BRAINS_JSON`, else
`~/speech-to-speech/brains.json`, not the file in this repo, so name the file:

```bash
~/speech-to-speech-main/.venv/bin/python3 patches/brain_lanes.py check --brains-json brains.json
```

 Some providers list their models without a
key, so for those a green probe does not prove your key works; the command says
so and prints a one-token chat request that does. Run it with the framework's venv Python (it needs `httpx`).

Expected output: JSON with a top-level `"data"` array listing at least one
model id — e.g. `{"object":"list","data":[{"id":"your-model-name",...}]}`.

What if it didn't: `curl` prints nothing and exits non-zero, or the JSON has
no `data` array. The endpoint is unreachable, wrong URL/port, or not
OpenAI-compatible at `/models`. Fix the URL/port or start the LLM server
before continuing — the pipeline calls this endpoint while it starts and
exits if it can't reach it.

## 4. First run (foreground)

Start the pipeline, pointing it at the endpoint you just verified
(`<your-base-url>` and `<your-model-name>` from step 3):

```bash
BRAINS_JSON=$PWD/brains.json \
~/speech-to-speech-main/.venv/bin/speech-to-speech \
  --mode websocket --ws_host 127.0.0.1 --ws_port 8765 \
  --stt parakeet-tdt --parakeet_tdt_device cpu \
  --tts pocket --pocket_tts_voice jean --pocket_tts_device cpu \
  --llm_backend chat-completions \
  --responses_api_base_url <your-base-url> \
  --responses_api_api_key dummy \
  --model_name <your-model-name> \
  --responses_api_stream
```

`--responses_api_api_key dummy` is for endpoints that accept any key (a local
server). For a hosted endpoint that checks the key, the pipeline's own
start-up request (the warm-up) would be rejected with `dummy`, and the registry's
`api_key_file` is only used later, when you switch brains from the panel. Leave
that flag out and give the pipeline the real key in its environment instead:
`export OPENAI_API_KEY=...` (read from a mode-0600 file, not typed into a
shared shell history) before the command, or `EnvironmentFile=` in a service.
(That is how the OpenAI client library finds a key when none is passed; this
route has not been run against a hosted provider here.)

Watch the log for the port-bind line. The first start downloads ~2.7 GB of
model weights, so expect 2-5 minutes with nothing cached; don't restart the
pipeline meanwhile (`ss -ltn '( sport = :8765 )'` shows a listener once it is
up):

```
WebSocket server ready, waiting for connections...
```

What if it didn't appear: an exception was printed instead — read it.

- `openai.APIConnectionError: Connection error.` at the end of a traceback —
  the LLM endpoint is unreachable. The pipeline sends the model a warm-up
  request while it starts and exits when that fails. Recheck step 3's
  `curl` against the exact `--responses_api_base_url` you passed.
- An import error or missing module — re-run `./setup.sh --check` in another
  terminal; `package-import` or `patches-applied` FAILing means the venv is
  incomplete.

`BrainControl: no brains.json at <path> -- brain switching is off.` in the
log is a warning, not a failure: the pipeline still serves the brain on its
command line; point `BRAINS_JSON` at the file to get the panel's brain
switcher.

### Check it answers, without a microphone

With the pipeline running (after the `WebSocket server ready` line), in a
second terminal. It needs no arguments:

```bash
~/speech-to-speech-main/.venv/bin/python3 examples/smoke_turn.py
```

It synthesizes "What is the capital of France?" with pocket-tts, streams it
to `ws://127.0.0.1:8765` exactly as the cockpit streams a microphone, and
waits up to 120 s. Progress notes go to stderr; the expected result is:

```
heard: What is the capital of France?
answer: The capital of France is Paris.
reply audio: 74752 bytes
SMOKE OK
```

The answer's wording and the byte count depend on your model; `SMOKE OK`
and exit code `0` are the pass condition, and they prove the transport: a
non-empty transcript, answer text and reply audio all arrived. They do not check
that the transcript matches the question or that the answer says Paris, so read
those two lines yourself, with no other client talking at the same time. Otherwise it prints one sentence
naming what did not arrive — no connection, no transcript, no answer from
the brain, no reply audio, or a connection that dropped mid-turn — and exits
`1`. It changes no configuration,
but the session is shared: an open cockpit hears this turn too. `--ws URL`
and `--text "..."` override the defaults.

### Open the cockpit

In another terminal, serve the cockpit:

```bash
python3 webclient/serve.py --port 8770
```

Expected output: `Serving <path> on http://127.0.0.1:8770`.

Open `http://localhost:8770` in a browser on the same machine. A one-time
**FIRST CALIBRATION** overlay appears with a status lamp under "CONNECT TO
INSTRUMENT SERVER":

- `NOT TESTED` (lamp off) — before the page has tried to connect.
- `TESTING LINK` (amber, pulsing) — connection attempt in progress.
- `LINK OK` (green) — the WebSocket handshake with `:8765` succeeded. This is
  the pass condition for this step.
- `FAULT` (red) — the browser could not open the WebSocket. This is about
  the socket (URL, port, TLS, or an Origin the pipeline rejected), **not**
  the LLM; see step 5.

**Using the cockpit from another device** (phone, tablet, another computer)
needs HTTPS, because browsers
only allow the microphone on `https://` or `http://localhost`. Read README's
*Who can connect* first, then step 6's *Remote access over HTTPS*. With a
reverse proxy, keep both processes on loopback and expose only the authenticated
HTTPS/WSS proxy. With direct LAN TLS, bind the processes to the intended LAN
address (`--ws_host`, `--host`) and restrict who can reach the extra plaintext
`ws` listener, which keeps running next to the TLS one.

## 5. Talk to it

Hold the push-to-talk button, speak, release. Expected: a live transcript of
your speech appears, then a spoken reply plays back within a couple of
seconds.

Likely first-run failures, each with its own check:

**No mic permission prompt, or the status reads `mic denied`.** Browsers
only allow `getUserMedia` on a secure context (`https://` or
`http://localhost`), and `mic denied` also appears when you (or a browser
setting) refused the permission prompt. Loading the cockpit by LAN IP or
hostname over plain `http://` will fail to get mic permission.

```bash
curl -s http://localhost:8770 -o /dev/null -w '%{http_code}\n'
```

Expected: `200`, and you are viewing the page via `localhost` (not a LAN
IP/hostname) unless you've set up HTTPS — see step 6.

**Calibration lamp shows FAULT, or the status reads `can't reach ws://…`.**
The browser could not open the WebSocket. Check, in order: the pipeline is
still running and its log showed `WebSocket server ready`; the page is
dialling the port the pipeline listens on (the settings panel's "Server
socket URL" field shows the URL and why it failed); an `https://` page needs
a `wss://` socket; and the pipeline log for `WebSocket connection rejected:
Origin ... doesn't match Host ...`, which means the page was served from a
different host than the socket (see README *Who can connect*,
`VOICE_WS_ORIGINS`).

**LINK OK, your transcript appears, but no answer comes back.** The brain
isn't answering. Read the pipeline's terminal log for the error, and check
the endpoint still answers:

```bash
curl -sf <your-base-url>/models
```

Expected: same JSON shape as step 3. If it fails now but passed in step 3,
the LLM server stopped — restart it, then reopen the settings panel (gear
icon) to re-probe.

**Transcript and answer appear but no audio plays back.** TTS failed to load
or produce audio.

```bash
~/speech-to-speech-main/.venv/bin/python3 -c "import pocket_tts"
```

Expected: no output, exit code `0`. A traceback means the `pocket` extra
didn't install — re-run `./setup.sh --check`, and check the pipeline's own
terminal log for a TTS exception near startup.

## 6. Optional

Each of these is independent; skip any you don't need.

### Refresh nearby places maps

**First import (before any refresh).** The local map does not exist until you
build it once. The import downloads an OpenStreetMap extract from Geofabrik, so
decide the region first: `us` is the whole United States (a multi-gigabyte
download, plus several times that in temporary space under
`~/.cache/patchbay-places`), while a US state slug such as `vermont` is far
smaller. It needs `curl`, `md5sum`, `flock`, `python3` and `osmium` (Debian/Ubuntu:
`sudo apt install osmium-tool`), and it refuses to start in the quiet windows
described below. Ask the user before a large download. Then:

```bash
export VOICE_PLACES_DB="$HOME/.local/share/patchbay/places.sqlite"
export VOICE_PLACES_REGION=vermont        # or us, or another Geofabrik US state slug
bash scripts/places_import.sh "$VOICE_PLACES_REGION"
```

Without `VOICE_PLACES_DB` the script writes `./data/places.sqlite` in the
current directory. Set the same `VOICE_PLACES_DB` (and region) in the pipeline's
environment, and in the timer's service below. The data is OpenStreetMap data,
© OpenStreetMap contributors, available under the Open Database Licence
(ODbL): <https://www.openstreetmap.org/copyright>.

When `VOICE_PLACES_DB` points to a local map, the cockpit settings panel shows
its extract date and an **Update maps** button. An update builds a new SQLite
file beside the current one and replaces it only after a successful import;
the running service opens the new database on its next lookup.

For an automatic monthly refresh, copy the example user units into
`~/.config/systemd/user/`, then adjust the service's `WorkingDirectory`,
`VOICE_PLACES_DB`, and script path to match this checkout:

```bash
mkdir -p ~/.config/systemd/user
cp examples/patchbay-places-refresh.{service,timer} ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now patchbay-places-refresh.timer
systemctl --user list-timers patchbay-places-refresh.timer
```

The timer runs on the first Saturday of each month at 22:30 local time. It is
not persistent, so a missed firing is skipped instead of replayed at boot.
The service has a two-hour start limit, so this slot finishes by 00:30, ahead
of the default 03:00 quiet window. The service runs with `Nice=10`, idle I/O,
and batch CPU scheduling. Cockpit imports use `nice -n 10 ionice -c3` too.

Imports refuse to start during quiet windows. The default is Monday-Friday
08:00-17:30 and every day 03:00-03:20, using the machine's local clock. Set
`VOICE_PLACES_QUIET_WINDOWS` in the service or cockpit environment to replace
the list, for example `Daily@22:00-07:00`; use `off` to disable it. Entries
are comma-separated `Daily@HH:MM-HH:MM`, weekday names, or day ranges such as
`Mon-Fri@08:00-17:30`. Curl requests have a 30-minute cap and abort after 60
seconds below 1 KiB/s; set `VOICE_PLACES_CURL_MAX_TIME`,
`VOICE_PLACES_CURL_SPEED_LIMIT`, and `VOICE_PLACES_CURL_SPEED_TIME` to change
those limits.

The service uses `VOICE_PLACES_REGION` only when started through the cockpit;
set the region in the unit's `ExecStart` argument for the scheduled run (the
example unit passes `us`; change it to match your first import).

### Run as systemd services

Install these only if you want the pipeline to start by itself; the foreground
run in step 4 is a complete setup. `systemctl enable --now` below starts both
services immediately and again at every boot.

**Before you install:** stop the foreground pipeline and `serve.py` from steps
4-5 (the units use the same ports, so a still-running foreground process makes
the service fail to bind), and check that you are not about to overwrite a unit
you customised: for system units run `systemctl cat patchbay voice-webclient`;
for user units run `systemctl --user cat patchbay voice-webclient` and check
that `~/.config/systemd/user/patchbay.service` and `voice-webclient.service`
do not exist. Stop if either exists until its owner approves replacing it (the
commands below overwrite those files). After rendering, read the `ExecStart=` lines of the
files you wrote and confirm the bind address is the one you want **before**
`enable --now`; then repeat the smoke check from step 4.

Keeps the pipeline and webclient running across reboots and crashes. Both
templates bind **every interface** (`--ws_host 0.0.0.0` in the pipeline
unit, `--host 0.0.0.0` in the webclient unit), because a service is
usually there so other devices can reach it. If it is for this machine
only, add these two lines to both `sed` commands below:

```bash
  -e "/^ExecStart=/s|--ws_host 0.0.0.0|--ws_host 127.0.0.1|" \
  -e "/^ExecStart=/s|--host 0.0.0.0|--host 127.0.0.1|" \
```

The pipeline unit also passes `--speculative_reopen_ms=-1
--unanswered_reopen_ms=-1`, which the foreground command in step 4 does
not. They turn off the framework's speculative turn reopening: by default a
turn that ended on a pause stays reopenable for 1 s (7 s while the
assistant hasn't answered yet), so speech that resumes inside that window is
merged back into the same turn. At `-1` no turn is ever reopened — every
end of speech is final, and speech after it starts a new turn.

**System units (needs sudo):**

```bash
sed \
  -e "s|\${RUN_USER}|$(whoami)|g" \
  -e "s|\${HOME_DIR}|$HOME|g" \
  -e "s|\${VENV_DIR}|$HOME/speech-to-speech-main/.venv|g" \
  -e "s|\${WORKING_DIR}|$PWD|g" \
  -e "s|\${WS_PORT}|8765|g" \
  -e "s|\${STT_BACKEND}|parakeet-tdt|g" \
  -e "s|\${TTS_BACKEND}|pocket|g" \
  -e "s|\${TTS_VOICE}|jean|g" \
  -e "s|\${LLM_BASE_URL}|<your-base-url>|g" \
  -e "s|\${LLM_MODEL_NAME}|<your-model-name>|g" \
  systemd/patchbay.service.template | sudo tee /etc/systemd/system/patchbay.service

sed \
  -e "s|\${RUN_USER}|$(whoami)|g" \
  -e "s|\${HOME_DIR}|$HOME|g" \
  -e "s|\${WEBCLIENT_DIR}|$PWD/webclient|g" \
  -e "s|\${HTTP_PORT}|8770|g" \
  systemd/voice-webclient.service.template | sudo tee /etc/systemd/system/voice-webclient.service

```

Read both `ExecStart=` lines in `/etc/systemd/system/` first; only when the bind
address is what you want, activate:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now patchbay voice-webclient
```

For a hosted endpoint that checks the key, the rendered pipeline unit still
carries `--responses_api_api_key dummy`, which that endpoint rejects. Before
activating, remove it and enable the commented `EnvironmentFile=` line, pointing
at a mode-0600 file that holds `OPENAI_API_KEY=...`:

```bash
sudo sed -i -e 's| --responses_api_api_key dummy||' -e 's|^# EnvironmentFile=|EnvironmentFile=|' /etc/systemd/system/patchbay.service
# user units: the same sed without sudo, on ~/.config/systemd/user/patchbay.service
```

Check both changes in the file before enabling either service.

Verify: `systemctl is-active patchbay voice-webclient` prints `active`
twice.

**User units (no sudo):** the same templates, rendered into your own
systemd user directory. A user unit must not carry `User=`, and it hangs
off `default.target` instead of `multi-user.target`:

```bash
mkdir -p ~/.config/systemd/user

sed \
  -e "/^User=/d" \
  -e "s|^WantedBy=multi-user.target|WantedBy=default.target|" \
  -e "s|\${RUN_USER}|$(whoami)|g" \
  -e "s|\${HOME_DIR}|$HOME|g" \
  -e "s|\${VENV_DIR}|$HOME/speech-to-speech-main/.venv|g" \
  -e "s|\${WORKING_DIR}|$PWD|g" \
  -e "s|\${WS_PORT}|8765|g" \
  -e "s|\${STT_BACKEND}|parakeet-tdt|g" \
  -e "s|\${TTS_BACKEND}|pocket|g" \
  -e "s|\${TTS_VOICE}|jean|g" \
  -e "s|\${LLM_BASE_URL}|<your-base-url>|g" \
  -e "s|\${LLM_MODEL_NAME}|<your-model-name>|g" \
  systemd/patchbay.service.template > ~/.config/systemd/user/patchbay.service

sed \
  -e "/^User=/d" \
  -e "s|^WantedBy=multi-user.target|WantedBy=default.target|" \
  -e "s|\${RUN_USER}|$(whoami)|g" \
  -e "s|\${HOME_DIR}|$HOME|g" \
  -e "s|\${WEBCLIENT_DIR}|$PWD/webclient|g" \
  -e "s|\${HTTP_PORT}|8770|g" \
  systemd/voice-webclient.service.template > ~/.config/systemd/user/voice-webclient.service

grep -H '^User=\|^WantedBy=\|\${' ~/.config/systemd/user/patchbay.service ~/.config/systemd/user/voice-webclient.service

```

The grep above only catches substitution problems. Print the bind addresses
separately and require `127.0.0.1` in both unless the user explicitly approved
network access (for system units read `/etc/systemd/system/` instead):

```bash
grep -H '^ExecStart=' ~/.config/systemd/user/patchbay.service ~/.config/systemd/user/voice-webclient.service
```

Only when both show the address you want, activate them:

```bash
systemctl --user daemon-reload
systemctl --user enable --now patchbay voice-webclient
loginctl enable-linger "$USER"
```

The first `grep` must print only the two `WantedBy=default.target` lines — any
`User=` line or leftover `${...}` means a substitution missed. Without
`loginctl enable-linger`, your user services stop when you log out and
don't start at boot. Verify: `systemctl --user is-active patchbay
voice-webclient` prints `active` twice; logs are in `journalctl --user -u
patchbay`.

The rest of this repo's docs say `sudo systemctl ...`; with user units,
read that as `systemctl --user ...`.

### Wake word

Hands-free "hey jarvis" activation instead of push-to-talk. **Licence first:**
openWakeWord's code is Apache-2.0, but its **pre-trained models, including
`hey_jarvis`, are CC BY-NC-SA 4.0 — non-commercial use only**, and on some Python
versions the wheel itself carries them (see below). Install nothing until that
suits your use. Then install the detector into the venv and restart the pipeline:

```bash
~/speech-to-speech-main/.venv/bin/pip install openwakeword onnxruntime
```

Which openwakeword you get depends on the Python version (checked with
`pip download` on Linux x86_64, 2026-11): on Python 3.10 and 3.11 pip installs
0.6.0, whose models are *not* in the wheel, so run the one-time download once:

```bash
~/speech-to-speech-main/.venv/bin/python3 -c "import openwakeword.utils; openwakeword.utils.download_models()"
```

On Python 3.12 and newer, 0.5 and later need `tflite-runtime`, which has no
wheel there, so pip falls back to 0.4.0. That version bundles the models
(`hey_jarvis` and three others) inside the wheel: there is no download step,
and the download command above fails with `AttributeError` — skip it.
`~/speech-to-speech-main/.venv/bin/pip list | grep -i openwakeword` shows which one you have.

Turn it on from the settings panel's "Wake word" checkbox, or set
`VOICE_WAKE_WORD=1` in the unit's `Environment=` (or export it before a
foreground run) to start with it on. Verify: after the restart, the
checkbox is enabled. The pipeline loads the model when the gate is switched
on, not on the first audio: if it cannot load (a wrong `VOICE_WAKE_WORD_MODEL`,
a missing download), the gate stays off, the checkbox is greyed out with the
reason, and the log has one `wake word stays off: ...` warning naming the model.
Without openwakeword installed the checkbox stays greyed out too and the panel
shows why:

```
openwakeword is not installed in the pipeline's venv (pip install openwakeword onnxruntime, then restart the pipeline)
```

— and `VOICE_WAKE_WORD=1` is ignored with a `VOICE_WAKE_WORD=1 ignored, wake
word stays off: ...` warning in the pipeline log.

### Phone context

Location/timezone/battery ambient info: opt-in per browser via the settings
panel's "Phone context" toggle — no server config needed. Before turning it
on: the browser sends its coordinates, accuracy, timezone and battery state to
your voice server. With a local map (`VOICE_PLACES_DB`) the place name is looked
up offline; without one, the server shows bare coordinates unless you set
`VOICE_NOMINATIM_FALLBACK=on`, which sends coordinates rounded to three decimals
to OpenStreetMap's Nominatim. Open-Meteo receives coordinates rounded to two
decimals when you ask for the weather without naming a place. A brain marked
`"local": true` may receive the place name or rounded coordinates; a brain
without that flag still receives your local time and timezone, and a fallback
brain can receive more (README *Phone context*, SECURITY.md).

Verify: after the browser's location prompt, the toggle stays on and the
line under it reads `sharing location & phone state` (denying the prompt
turns the toggle back off and shows `location permission denied`). Then
ask "What's the weather?" without naming a place: the answer is for your
location (without phone context the weather tool has no location and
returns `I need a place name for the weather.`). The pipeline writes no log line when a location arrives.

### Custom voice cloning

Accept the terms at <https://huggingface.co/kyutai/pocket-tts>, then run
`~/speech-to-speech-main/.venv/bin/hf auth login` as the service user, then
restart the pipeline. Verify: the
settings panel's "Advanced - custom voice" section stops showing a
terms-gate error and lets you record/upload a sample. Clone only voices you
have the right to (README *Custom voices*).

### Remote access over HTTPS

Mic access from a non-localhost device: see `patches/README.md` "Remote
access / HTTPS" — it is a full runbook of its own (certificate,
`VOICE_WS_CERTFILE`/`VOICE_WS_KEYFILE`, matching client port). Both
processes must also be bound beyond loopback (step 4) only for direct TLS; a
reverse proxy forwarding to loopback does not need that. Verify per that doc's
own steps.

### Optional integrations

`HERMES_*`, `QMD_*`, `GENESIS_*`, `FAULKNER_*` env vars: the service each one
names (for the agent lane, its MCP endpoint) is probed at pipeline startup, and
again when tools are reloaded from the panel, and its tools are left out if nothing answers — the core
voice agent (LLM brain + STT + TTS) works with none of them set. Only set
these if you're running the corresponding service; see `README.md`'s
*Optional integrations* table for what each does. The systemd unit template
from this step already sets `BRAINS_JSON` for you, so you don't need to add
it yourself.

**Agent lane** (background-agent delegation, `HERMES_*` above): this is a
plain, documented contract — an OpenAI-compatible chat-completions endpoint
plus four MCP tools — that *any* background agent can implement, not a
maintainer-only service. See [`docs/agent-lane.md`](docs/agent-lane.md) for
the full spec and run
[`examples/agent-lane/verify_contract.py`](examples/agent-lane/verify_contract.py)
(stdlib-only) to check a server matches the contract before wiring it into a
running pipeline. That checker is write-capable (it submits a test task and
sends a test message), so run it against the bundled reference server or a
server and test chat you are cleared to use, not a production agent.
