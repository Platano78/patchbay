# Character player

`player.mjs` draws characters for the cockpit. It is generic: it knows two kinds of frame,
**raster** (an indexed pixel grid) and **vector** (strokes), and nothing about any particular
character. Characters come from an *engine* (a small WebAssembly module) plus *character files*
you install next to it. None ship with Patchbay.

With no manifest, no engine, or an engine it cannot use, the player shows a placeholder (a
ring on black whose radius follows the audio level and whose colour follows the phase) and
never throws into the page. `player.current()` is `null` in that mode.

## In the cockpit

`index.html` puts the player in the Monitor pane (`#avatarPane`; the ids keep their old names for
CSS stability) and feeds it from the page's own state: the phase from the status line, the PTT and
open-mic state and the "processing" shimmer, and the reply-playing state; the level from the mic
(listening) or from an `AnalyserNode` beside the playback path (speaking, never in its way);
`speaker` frames from the server, applied at the AudioContext time the next reply chunk is
scheduled to start, and reset to the persona's own voice when the reply ends or is cut. A tap on
the canvas goes to `tap()`. The pane's collapse chevron stops the player (and a pane collapsed at
load never fetches it). A theme whose entry says `"stage": "character"` makes the pane a
full-screen stage while expanded (`themes/THEME-SPEC.md`, "Character stage"); the chevron
then collapses it back to the normal layout. Settings > Faceplate > **Character** picks `Auto (follows persona)` or a
manifest character, saved as `localStorage["va-character"]`. Auto reads the persona text from the
server's config frames: this device's own persona when the server reports one for this device,
otherwise the active persona.

## Where characters are read from

`<base>/manifest.json`, with `<base>` chosen in this order: `opts.base`, the `?characters=`
query parameter, `localStorage["va-characters-base"]`, then `./characters/local/`
(git-ignored; `serve.py` serves it). Relative values resolve against the page.
**Same origin only:** a base (or an engine/file path in the manifest) that points at another
origin is rejected and the placeholder shows. The player checks the configured URLs, not the
final address of a response, so serve character files directly from trusted locations, without
redirects.

```json
{"v": 1, "engine": "engine.wasm", "default": "<id>",
 "characters": [
   {"id": "<id>", "name": "<display>", "kind": 1, "file": "<file>", "accent": "#RRGGBB",
    "match": ["<lowercase substring of a persona text>"]}
 ]}
```

`kind` is passed to `ce_open`. `file` is relative to the manifest. Unknown keys are ignored.

A character may carry side files: `"extra": {"<name>": "<file>"}`. Before `ce_open` the player
fetches each file (relative to the manifest like `file`, same origin only) and hands it over with
`ce_add_file(name, data, len)`. If the engine has no `ce_add_file` export, `extra` is ignored. A
failed fetch, a cross-origin path or a negative `ce_add_file` return means that character does not
open: the failure is logged and the player falls back as for any failed open (`choose` resolves
`null`).

A character may also carry an optional `persona`, which makes the screen speak as it:

```json
"persona": {"text": "You are Test Bot.", "voice": "<voice id>", "speakers": {"Name": "<voice id>"}}
```

`text` is required (non-empty); `voice` and `speakers` may be absent. Picking that character in
Settings > Faceplate > **Character** sends it to the server as this device's own persona
(`config_set` with `persona_scope: "device"`; see `docs/contracts/ws-client-protocol.md`, *Device
persona tier* and *Speakers*). The global and brain personas are never touched, and no verbosity
is sent (the server default applies). A pick without a `persona`, or **Auto**, removes this
device's entry (`persona_mode: "inherit"`). Changing the text or the speakers empties the device's
conversation thread, so the cockpit sends only when the server's `device_tier` for this client does
not already hold exactly that text, voice and speakers (each request at most once per connection),
and not at all until a reply on the socket has carried a `device_tier` (an older server would
apply `voice` globally). A line under the select says `speaking as <name>`, `picture only`,
`follows persona`, or the server's error if it refused.
The service worker never caches `characters/local/`, so a fresh install shows on reload.

## API

```js
import { createCharacterPlayer } from "./characters/player.mjs";
const p = createCharacterPlayer(mountEl, { base, audioCtx, round });
```

| call | meaning |
|---|---|
| `setPhase(name)` | `idle 0, listening 1, thinking 2, speaking 3, complete 5, connecting 9, link_lost 10, failed 11` (the engine's phase numbers) |
| `setLevelDb(db)` | played level (speaking) or mic level (listening), dBFS |
| `setSpeaker(name \| null, atCtxTime?)` | `null` = the persona's own voice. With `atCtxTime` (AudioContext seconds) and `opts.audioCtx` (an AudioContext, or a function returning one or null, read at each check; use the function when the context is created later, e.g. after a user gesture), the change applies when `audioCtx.currentTime` reaches it, because speaker frames arrive ahead of the audio they label. Without a time it applies at once. |
| `tap(x01, y01)` | a touch at a normalised point |
| `setPersonaText(text)` | with `choose("auto")`: the first character whose `match` string occurs in the lowercased text, else `manifest.default`, else the first character |
| `choose(id \| "auto")` | resolves to the shown id, or `null` (placeholder). The engine instance is built on first use, one per character |
| `characters()` | `[{id, name}]` |
| `current()` | `{id, name, kind: "raster" \| "vector"}` or `null` |
| `start()` / `stop()` | the animation loop; it also pauses while the document is hidden |
| `destroy()` | stops, removes the canvas, drops the instances |
| `hash()` | the last `ce_step` return value (raster); `0` for vector and the placeholder |
| `readManifest(opts)` (module export) | resolves `[{id, name}]` for the base without loading the engine (`[]` if none) |
| `ready` | promise: manifest read and first character chosen |

`opts.round` masks the canvas to a circle. The canvas is square, black, and sized to the mount
(`ResizeObserver`, device-pixel-ratio aware).

## Engine ABI (version 1)

wasm32, no `_start`, exported `memory`. No imports (any `env` function import is satisfied with
a no-op). Exports:

| export | meaning |
|---|---|
| `ce_abi() -> i32` | must be 1 |
| `ce_alloc(n) -> ptr` | allocate in the engine's memory (the player copies files in) |
| `ce_open(kind, file_ptr, len, stem_ptr) -> i32` | 0 ok, <0 error |
| `ce_add_file(name_ptr, data_ptr, len) -> i32` | optional: store a named side file for the next `ce_open` (0 ok, <0 error); the player copies the NUL-terminated name and the bytes in with `ce_alloc` |
| `ce_error() -> ptr` | NUL-terminated last error (logged on failure) |
| `ce_seed(u32)`, `ce_phase(i32)`, `ce_level_db_q8(i32)` | state in; level is dBFS * 8 (the board unit) |
| `ce_speaker(ptr)` | NUL-terminated name, or 0 |
| `ce_tap(f32, f32)` | touch |
| `ce_step(dt_ms) -> u32` | advance and draw; frame hash for raster, 0 for vector |
| `ce_kind_out() -> i32` | 1 raster, 2 vector |
| `ce_frame()`, `ce_frame_w()`, `ce_frame_h()` | raster: u8 index grid |
| `ce_pal()`, `ce_pal_n()` | raster: u16 RGB565 palette; index 0 is black |
| `ce_vec()`, `ce_vec_n()` | vector: f32 stream, length in floats |
| `ce_snap(seed, ms) -> u32` | deterministic hash (not used by the player) |

Vector stream, 466 x 466 space, records back to back: `[type, n, r, g, b, a, width, glow]` then
the payload. Type 1 polyline: `n` (x, y) pairs. Type 2 arc: `cx, cy, radius, a0_deg, a1_deg`
(`n` = 0; 0..360 is a full ring). Type 3 dot: `cx, cy, radius`. `r,g,b` 0..255, `a` 0..1,
`width` px, `glow` 0..1 (a blurred under-stroke; 0 = none). An unknown record type ends the
stream for that frame.

## Tests and the fixture

`test-fixture/` holds a tiny engine written to this ABI (a square that grows with the level and
changes colour with the phase; a ring and a polyline for the vector kind; kind 9 opens only after
`ce_add_file` was given a `side` file, see `side.fx`), prebuilt as
`fixture.wasm` (and `fixture-badabi.wasm`, which reports ABI 2, and `fixture-noextra.wasm`, which has no
`ce_add_file`), a manifest, and `harness.html`.
`../test_character_player.py` drives them in a real Chromium; running the tests needs no compiler.

Rebuild the fixture (clang with the wasm32 target, no libc needed):

```
cd webclient/characters/test-fixture
clang --target=wasm32 -nostdlib -O2 -Wl,--no-entry -Wl,--export-dynamic -o fixture.wasm fixture.c
clang --target=wasm32 -nostdlib -O2 -Wl,--no-entry -Wl,--export-dynamic -DABI=2 -o fixture-badabi.wasm fixture.c
clang --target=wasm32 -nostdlib -O2 -Wl,--no-entry -Wl,--export-dynamic -DNO_ADD_FILE -o fixture-noextra.wasm fixture.c
```
