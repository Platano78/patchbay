// Generic character player. Draws whatever a character engine (WebAssembly,
// ABI in README.md) produces: indexed raster frames or vector strokes. It knows
// nothing about any particular character. With no usable engine it shows a
// level ring instead, and it never throws into the page.
//
//   const p = createCharacterPlayer(mountEl, { base, audioCtx, round });
//   p.setPhase("listening"); p.setLevelDb(-30); p.start();

const PHASES = {
  idle: 0, listening: 1, thinking: 2, speaking: 3, complete: 5,
  connecting: 9, link_lost: 10, failed: 11,
};
const DEFAULT_BASE = "./characters/local/";
const FALLBACK_ACCENT = "#ff9e3d";
const VEC_SPACE = 466;
const LEVEL_FLOOR_DB = -60; // placeholder ring: radius is 0 here, full at 0 dBFS

const warn = (...a) => { try { console.warn("[characters]", ...a); } catch (_) { /* no console */ } };

/** Resolve a base to an absolute same-origin URL ending in "/", or null. */
export function resolveBase(opts = {}) {
  let raw = opts.base;
  try {
    if (!raw) raw = new URLSearchParams(location.search).get("characters");
    if (!raw) raw = localStorage.getItem("va-characters-base");
  } catch (_) { /* storage blocked */ }
  if (!raw) raw = DEFAULT_BASE;
  return sameOrigin(raw, location.href, true);
}

/** `ref` resolved against `from`, or null when it leaves this page's origin. */
function sameOrigin(ref, from, dir) {
  try {
    const u = new URL(ref, from);
    if (u.origin !== location.origin) { warn("rejected cross-origin URL:", String(ref)); return null; }
    if (dir && !u.pathname.endsWith("/")) u.pathname += "/";
    return u.href;
  } catch (_) { return null; }
}

/** The character list a base advertises, without loading its engine: [{id, name}], [] on any problem. */
export async function readManifest(opts = {}) {
  try {
    const base = resolveBase(opts);
    if (!base) return [];
    const res = await fetch(base + "manifest.json", { cache: "no-cache" });
    if (!res.ok) return [];
    const m = await res.json();
    if (!m || m.v !== 1 || !Array.isArray(m.characters)) return [];
    return m.characters.filter((c) => c && typeof c.id === "string").map((c) => {
      const out = { id: c.id, name: c.name || c.id };
      const persona = cleanPersona(c.persona);
      if (persona) out.persona = persona;
      return out;
    });
  } catch (_) { return []; }
}

/** A manifest character's optional `persona` ({text, voice?, speakers?}) in a safe shape, or null. */
function cleanPersona(p) {
  if (!p || typeof p !== "object" || typeof p.text !== "string" || !p.text.trim()) return null;
  const out = { text: p.text, voice: typeof p.voice === "string" ? p.voice : "", speakers: {} };
  if (p.speakers && typeof p.speakers === "object" && !Array.isArray(p.speakers)) {
    for (const [k, v] of Object.entries(p.speakers)) if (typeof v === "string") out.speakers[k] = v;
  }
  return out;
}

const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);

export function createCharacterPlayer(mount, opts = {}) {
  const doc = mount.ownerDocument;
  const canvas = doc.createElement("canvas");
  canvas.style.cssText = "display:block;margin:auto;background:#000;";
  if (opts.round) canvas.style.borderRadius = "50%";
  mount.appendChild(canvas);
  const g = canvas.getContext("2d");
  // opts.audioCtx: an AudioContext, or a function returning one (or null), read at each check, so a
  // page can hand over a context that does not exist yet without creating it early.
  const clock = () => (typeof opts.audioCtx === "function" ? opts.audioCtx() : opts.audioCtx) || null;

  const base = resolveBase(opts);
  let manifest = null;      // validated manifest, or null
  let engineUrl = null;
  let modulePromise = null; // compiled engine, shared by all instances
  const instances = new Map(); // id -> instance
  let cur = null;           // active instance
  let want = "auto";
  let personaText = "";
  let phase = "idle";
  let levelDb = -90;
  let pending = [];         // speaker changes waiting for the audio clock
  let speakerName = null;
  let started = false, destroyed = false, raf = 0, last = 0;
  let lastHash = 0, side = 0, dpr = 1;
  let chooseSeq = 0;
  const off = doc.createElement("canvas"); // raster staging at grid size

  // ---- engine instances -------------------------------------------------
  const cstr = (inst, str) => {
    const bytes = new TextEncoder().encode(str);
    const p = inst.x.ce_alloc(bytes.length + 1);
    if (!p) throw new Error("ce_alloc failed");
    const v = new Uint8Array(inst.x.memory.buffer, p, bytes.length + 1);
    v.set(bytes); v[bytes.length] = 0;
    return p;
  };
  const errText = (inst) => {
    try {
      const p = inst.x.ce_error();
      const mem = new Uint8Array(inst.x.memory.buffer);
      let e = p; while (mem[e]) e++;
      return new TextDecoder().decode(mem.subarray(p, e));
    } catch (_) { return "?"; }
  };

  function compileEngine() {
    if (!modulePromise) {
      modulePromise = (async () => {
        const res = await fetch(engineUrl, { cache: "no-cache" });
        if (!res.ok) throw new Error("engine " + res.status);
        const mod = await WebAssembly.compile(await res.arrayBuffer());
        // Empty imports expected; any env function the engine declares gets a no-op.
        const imports = {};
        for (const im of WebAssembly.Module.imports(mod)) {
          if (im.kind !== "function") throw new Error("engine imports a non-function: " + im.module + "." + im.name);
          (imports[im.module] ||= {})[im.name] = () => 0;
        }
        return { mod, imports };
      })();
    }
    return modulePromise;
  }

  async function build(ch) {
    const { mod, imports } = await compileEngine();
    const x = (await WebAssembly.instantiate(mod, imports)).exports;
    if (typeof x.ce_abi !== "function" || x.ce_abi() !== 1) throw new Error("ce_abi() is not 1");
    const inst = { id: ch.id, name: ch.name || ch.id, x, kind: "raster", scratch: 0 };
    const fileUrl = sameOrigin(ch.file, manifestUrl(), false);
    if (!fileUrl) throw new Error("character file outside this origin");
    const res = await fetch(fileUrl, { cache: "no-cache" });
    if (!res.ok) throw new Error("file " + res.status);
    const bytes = new Uint8Array(await res.arrayBuffer());
    const fp = x.ce_alloc(bytes.length || 1);
    if (!fp) throw new Error("ce_alloc failed");
    new Uint8Array(x.memory.buffer, fp, bytes.length).set(bytes); // view made after the alloc: memory may have grown
    // Side files: fetched (same-origin, relative to the manifest like `file`) and handed to the engine
    // before ce_open. An engine without ce_add_file skips this; any failure fails this character.
    if (typeof x.ce_add_file === "function" && ch.extra && typeof ch.extra === "object" && !Array.isArray(ch.extra)) {
      for (const [name, ref] of Object.entries(ch.extra)) {
        const url = typeof ref === "string" ? sameOrigin(ref, manifestUrl(), false) : null;
        if (!url) throw new Error("extra " + name + " is not a same-origin file path");
        const r = await fetch(url, { cache: "no-cache" });
        if (!r.ok) throw new Error("extra " + name + " " + r.status);
        const data = new Uint8Array(await r.arrayBuffer());
        const np = cstr(inst, name);
        const dp = x.ce_alloc(data.length || 1);
        if (!dp) throw new Error("ce_alloc failed");
        new Uint8Array(x.memory.buffer, dp, data.length).set(data);
        const arc = x.ce_add_file(np, dp, data.length);
        if (arc < 0) throw new Error("ce_add_file " + name + " " + arc + ": " + errText(inst));
      }
    }
    const stem = String(ch.file).split("/").pop().replace(/\.[^.]*$/, "");
    const rc = x.ce_open(ch.kind | 0, fp, bytes.length, cstr(inst, stem));
    if (rc < 0) throw new Error("ce_open " + rc + ": " + errText(inst));
    inst.scratch = x.ce_alloc(64);
    if (x.ce_seed) x.ce_seed((Math.random() * 4294967296) >>> 0);
    inst.kind = x.ce_kind_out() === 2 ? "vector" : "raster";
    return inst;
  }

  const manifestUrl = () => base + "manifest.json";

  function applyState(inst) {
    const x = inst.x;
    x.ce_phase(PHASES[phase]);
    x.ce_level_db_q8(Math.round(levelDb * 8));
    applySpeaker(inst);
  }

  function applySpeaker(inst) {
    const x = inst.x;
    if (speakerName == null || !inst.scratch) { x.ce_speaker(0); return; }
    const bytes = new TextEncoder().encode(speakerName).subarray(0, 63);
    const v = new Uint8Array(x.memory.buffer, inst.scratch, 64);
    v.fill(0); v.set(bytes);
    x.ce_speaker(inst.scratch);
  }

  function pick(id) {
    const list = manifest ? manifest.characters : [];
    if (id !== "auto") return list.find((c) => c.id === id) || null;
    const text = personaText.toLowerCase();
    for (const c of list) {
      const ms = Array.isArray(c.match) ? c.match : c.match ? [c.match] : [];
      if (ms.some((m) => typeof m === "string" && m && text.includes(m.toLowerCase()))) return c;
    }
    return list.find((c) => c.id === manifest.default) || list[0] || null;
  }

  async function choose(id) {
    want = id == null ? "auto" : String(id);
    const seq = ++chooseSeq;
    try {
      await manifestReady;
      const ch = pick(want);
      if (!ch || destroyed || seq !== chooseSeq) return cur ? cur.id : null;
      let inst = instances.get(ch.id);
      if (!inst) {
        try { inst = await build(ch); instances.set(ch.id, inst); }
        catch (e) { warn("character", ch.id, "unavailable:", e && e.message ? e.message : e); inst = null; }
        if (destroyed || seq !== chooseSeq) return cur ? cur.id : null;
      }
      cur = inst;
      if (cur) applyState(cur);
      lastHash = 0;
      paint(0, false);
    } catch (e) { warn("choose failed:", e && e.message ? e.message : e); cur = null; }
    return cur ? cur.id : null;
  }

  const manifestReady = (async () => {
    try {
      if (!base) return;
      const res = await fetch(manifestUrl(), { cache: "no-cache" });
      if (!res.ok) throw new Error("manifest " + res.status);
      const m = await res.json();
      if (!m || m.v !== 1 || !Array.isArray(m.characters) || typeof m.engine !== "string") throw new Error("manifest has the wrong shape");
      engineUrl = sameOrigin(m.engine, manifestUrl(), false);
      if (!engineUrl) throw new Error("engine outside this origin");
      manifest = { default: m.default, characters: m.characters.filter((c) => c && typeof c.id === "string") };
    } catch (e) { warn("no character manifest:", e && e.message ? e.message : e); manifest = null; }
  })();
  const first = manifestReady.then(() => choose(want)).then(() => undefined);

  // ---- drawing ----------------------------------------------------------
  function resize() {
    dpr = Math.max(1, (doc.defaultView && doc.defaultView.devicePixelRatio) || 1);
    const w = mount.clientWidth, h = mount.clientHeight;
    side = Math.floor(h > 0 && w > 0 ? Math.min(w, h) : w || h || 0);
    canvas.style.width = canvas.style.height = side + "px";
    canvas.width = canvas.height = Math.max(1, Math.round(side * dpr));
    paint(0, false);
  }

  function accent() {
    try {
      const v = getComputedStyle(mount).getPropertyValue("--accent").trim();
      if (v) return v;
    } catch (_) { /* detached */ }
    return FALLBACK_ACCENT;
  }

  function drawPlaceholder(now) {
    const n = canvas.width, c = n / 2;
    const lvl = clamp01((levelDb - LEVEL_FLOOR_DB) / -LEVEL_FLOOR_DB);
    let col = accent(), alpha = 1, w = Math.max(2, n * 0.025);
    if (phase === "link_lost" || phase === "failed") { col = "#c0392b"; alpha = 0.45; }
    else if (phase === "thinking") alpha = 0.55 + 0.45 * Math.sin(now / 250);
    else if (phase === "idle" || phase === "complete") alpha = 0.7;
    g.fillStyle = "#000"; g.fillRect(0, 0, n, n);
    g.globalAlpha = clamp01(alpha); g.strokeStyle = col; g.lineWidth = w;
    g.beginPath(); g.arc(c, c, n * (0.08 + 0.34 * lvl), 0, Math.PI * 2); g.stroke();
    g.globalAlpha = 1;
  }

  const rgb565 = (v) => {
    const r = (v >> 11) & 31, gg = (v >> 5) & 63, b = v & 31;
    return (255 << 24) | (((b << 3) | (b >> 2)) << 16) | (((gg << 2) | (gg >> 4)) << 8) | ((r << 3) | (r >> 2));
  };

  function blitRaster(inst) {
    const x = inst.x, w = x.ce_frame_w(), h = x.ce_frame_h();
    if (!(w > 0 && h > 0)) return;
    const mem = x.memory.buffer;
    const idx = new Uint8Array(mem, x.ce_frame(), w * h);
    const palN = Math.min(256, x.ce_pal_n());
    const pal = new Uint16Array(mem, x.ce_pal(), palN);
    const lut = new Uint32Array(256).fill(0xff000000); // unknown index and index 0: black
    for (let i = 1; i < palN; i++) lut[i] = rgb565(pal[i]);
    if (off.width !== w || off.height !== h) { off.width = w; off.height = h; }
    const og = off.getContext("2d");
    const img = og.createImageData(w, h);
    const out = new Uint32Array(img.data.buffer);
    for (let i = 0; i < out.length; i++) out[i] = lut[idx[i]];
    og.putImageData(img, 0, 0);
    g.imageSmoothingEnabled = false;
    g.drawImage(off, 0, 0, canvas.width, canvas.height);
  }

  function strokeVector(inst) {
    const x = inst.x, n = x.ce_vec_n() | 0;
    const v = new Float32Array(x.memory.buffer, x.ce_vec(), Math.max(0, n));
    const k = canvas.width / VEC_SPACE;
    g.save();
    g.lineCap = g.lineJoin = "round";
    for (let i = 0; i + 8 <= n;) {
      const type = v[i], cnt = v[i + 1] | 0;
      const col = `rgba(${v[i + 2] | 0},${v[i + 3] | 0},${v[i + 4] | 0},${clamp01(v[i + 5])})`;
      const width = v[i + 6] * k, glow = clamp01(v[i + 7]);
      const p = i + 8;
      const len = type === 1 ? cnt * 2 : type === 2 ? 5 : type === 3 ? 3 : -1;
      if (len < 0 || p + len > n) break; // unknown record: its size is unknowable, stop
      g.beginPath();
      if (type === 1) {
        if (cnt > 0) { g.moveTo(v[p] * k, v[p + 1] * k); for (let j = 1; j < cnt; j++) g.lineTo(v[p + 2 * j] * k, v[p + 2 * j + 1] * k); }
      } else if (type === 2) {
        const a0 = (v[p + 3] * Math.PI) / 180, a1 = (v[p + 4] * Math.PI) / 180;
        g.arc(v[p] * k, v[p + 1] * k, Math.max(0, v[p + 2] * k), a0, a1);
      } else {
        g.arc(v[p] * k, v[p + 1] * k, Math.max(0, v[p + 2] * k), 0, Math.PI * 2);
      }
      if (type === 3) { g.fillStyle = col; g.fill(); }
      else {
        g.strokeStyle = col;
        if (glow > 0) { // neon: a fat blurred under-stroke, then the crisp line
          g.shadowColor = col; g.shadowBlur = glow * 24 * k;
          g.lineWidth = width * (1 + glow); g.globalAlpha = 0.6 * clamp01(v[i + 5]); g.stroke();
          g.shadowBlur = 0; g.globalAlpha = 1;
        }
        g.lineWidth = width; g.stroke();
      }
      i = p + len;
    }
    g.restore();
  }

  function paint(dt, step, now = 0) {
    try {
      if (destroyed || !side) return;
      if (!cur) { drawPlaceholder(now); return; }
      if (step) lastHash = cur.x.ce_step(Math.max(0, Math.round(dt))) >>> 0;
      g.fillStyle = "#000"; g.fillRect(0, 0, canvas.width, canvas.height);
      if (cur.kind === "vector") strokeVector(cur); else blitRaster(cur);
    } catch (e) {
      warn("draw failed, falling back to the placeholder:", e && e.message ? e.message : e);
      cur = null;
    }
  }

  function dueSpeakers() {
    const ac = clock();
    if (!pending.length || !ac) return;
    const t = ac.currentTime;
    let changed = false;
    while (pending.length && pending[0].t <= t) { speakerName = pending.shift().name; changed = true; }
    if (changed && cur) applySpeaker(cur);
  }

  function frame(ts) {
    raf = 0;
    if (!started || destroyed) return;
    raf = requestAnimationFrame(frame);
    if (doc.hidden) { last = 0; return; }
    const dt = last ? Math.min(100, ts - last) : 0;
    last = ts;
    dueSpeakers();
    paint(dt, true, ts);
  }

  const ro = typeof ResizeObserver === "function" ? new ResizeObserver(resize) : null;
  if (ro) ro.observe(mount);
  resize();

  // ---- API --------------------------------------------------------------
  const safe = (fn) => (...a) => { try { return fn(...a); } catch (e) { warn(e && e.message ? e.message : e); return undefined; } };

  const api = {
    /** Resolves once the manifest has been read and the first character chosen (or the placeholder is on). */
    ready: first,
    setPhase: safe((name) => {
      if (!(name in PHASES)) { warn("unknown phase:", name); return; }
      phase = name;
      if (cur) cur.x.ce_phase(PHASES[name]);
      if (!started) paint(0, false);
    }),
    setLevelDb: safe((db) => {
      levelDb = Number.isFinite(db) ? db : -90;
      if (cur) cur.x.ce_level_db_q8(Math.round(levelDb * 8));
      if (!started) paint(0, false);
    }),
    /** Switch the speaking head; `atCtxTime` (AudioContext seconds) defers it until the audio clock reaches it. */
    setSpeaker: safe((name, atCtxTime) => {
      const nm = name == null || name === "" ? null : String(name);
      const ac = clock();
      if (ac && Number.isFinite(atCtxTime) && atCtxTime > ac.currentTime) { pending.push({ t: atCtxTime, name: nm }); return; }
      pending = [];
      speakerName = nm;
      if (cur) applySpeaker(cur);
    }),
    tap: safe((x01, y01) => { if (cur) cur.x.ce_tap(+x01, +y01); }),
    setPersonaText: safe((text) => {
      personaText = String(text == null ? "" : text);
      if (want === "auto") choose("auto");
    }),
    choose: (id) => choose(id).catch(() => null),
    characters: () => (manifest ? manifest.characters.map((c) => ({ id: c.id, name: c.name || c.id })) : []),
    current: () => (cur ? { id: cur.id, name: cur.name, kind: cur.kind } : null),
    start: safe(() => {
      if (started || destroyed) return;
      started = true; last = 0; raf = requestAnimationFrame(frame);
    }),
    stop: safe(() => { started = false; if (raf) cancelAnimationFrame(raf); raf = 0; }),
    destroy: safe(() => {
      api.stop(); destroyed = true;
      if (ro) ro.disconnect();
      instances.clear(); cur = null;
      canvas.remove();
    }),
    /** Last ce_step return value (raster kinds); 0 for vector or the placeholder. */
    hash: () => lastHash,
  };
  return api;
}
