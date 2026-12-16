/*
 * Test fixture engine: a tiny, freestanding implementation of the character
 * engine ABI (see ../README.md). Draws a square, not a character.
 *
 *   ce_open kind 1 -> raster: 233x233 index grid, a filled square whose palette
 *                     index is phase+1 and whose side grows with the level; the
 *                     speaker shifts it sideways; while speaking a 3x3 marker
 *                     moves along the top edge (so frames change over time).
 *   ce_open kind 3 -> vector: a ring and a polyline in 466-space.
 *   ce_open kind 9 -> raster like kind 1, but succeeds only if ce_add_file was
 *                     given a file named "side" of exactly 5 bytes starting
 *                     with 'S' before it; it then also draws a 20x20 block in
 *                     the top-left corner (so the frame differs).
 *   ce_alloc       -> grows memory by a page per call, ce_step after a phase change
 *                     too: any typed-array view held across an engine call goes stale.
 *   ce_level_db_q8 -> dBFS x 8 (the board's unit); ce_dbg_level() returns the last value.
 *   ce_add_file    -> records the name and length of each side file (absent in
 *                     the -DNO_ADD_FILE build, an engine without the export).
 *
 * A file is accepted when its first byte is 'F' (anything else is the "open
 * error" case the player must survive).
 *
 * Build (see ../README.md):
 *   clang --target=wasm32 -nostdlib -O2 -Wl,--no-entry -Wl,--export-dynamic \
 *         -o fixture.wasm fixture.c
 *   clang ... -DABI=2 -o fixture-badabi.wasm fixture.c   # ce_abi() != 1
 *   clang ... -DNO_ADD_FILE -o fixture-noextra.wasm fixture.c  # no ce_add_file
 */
#ifndef ABI
#define ABI 1
#endif
#define EXPORT(n) __attribute__((export_name(n)))
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;

#define W 233
static u8 frame[W * W];
static u16 pal[16];
static float vec[64];
static int vec_n, kind_out = 1, phase, level_db_q8 = -90 * 8, shift, ticks;
static char heap[4096];
static u32 heap_used;
static const char *err = "";
static int side_ok, kind9, grow_pending;

static int level(void) { /* 0..60 */
  int l = level_db_q8 / 8 + 60;
  return l < 0 ? 0 : l > 60 ? 60 : l;
}

EXPORT("ce_abi") int ce_abi(void) { return ABI; }
EXPORT("ce_alloc") void *ce_alloc(u32 n) {
  u32 at = (heap_used + 7u) & ~7u;
  if (at + n > sizeof heap) return 0;
  heap_used = at + n;
  __builtin_wasm_memory_grow(0, 1); /* memory.buffer is detached on every allocation, as with a malloc-backed engine */
  return heap + at;
}
EXPORT("ce_error") const char *ce_error(void) { return err; }
EXPORT("ce_open") int ce_open(int kind, const u8 *file, u32 len, const char *stem) {
  (void)stem;
  if (len < 1 || file[0] != 'F') { err = "fixture: file must start with F"; return -1; }
  kind9 = 0;
  if (kind == 9) {
    if (!side_ok) { err = "fixture: kind 9 needs the side file"; return -3; }
    kind_out = 1; kind9 = 1;
  } else if (kind == 1) kind_out = 1;
  else if (kind == 3) kind_out = 2;
  else { err = "fixture: unsupported kind"; return -2; }
  for (int i = 1; i < 16; i++)
    pal[i] = (u16)((((i * 2 + 3) & 31) << 11) | (((i * 5 + 7) & 63) << 5) | ((i * 11 + 9) & 31));
  return 0;
}
#ifndef NO_ADD_FILE
EXPORT("ce_add_file") int ce_add_file(const char *name, const u8 *data, int len) {
  if (!name || !data || len < 0) return -1;
  if (name[0] == 's' && name[1] == 'i' && name[2] == 'd' && name[3] == 'e' && !name[4]) {
    if (len != 5 || data[0] != 'S') return -2;
    side_ok = 1;
  }
  return 0;
}
#endif
EXPORT("ce_seed") void ce_seed(u32 s) { (void)s; }
EXPORT("ce_phase") void ce_phase(int p) { if (p != phase) grow_pending = 1; phase = p; }
EXPORT("ce_dbg_level") int ce_dbg_level(void) { return level_db_q8; } /* last ce_level_db_q8 argument */
EXPORT("ce_level_db_q8") void ce_level_db_q8(int q) { level_db_q8 = q; }
EXPORT("ce_speaker") void ce_speaker(const char *name) {
  int sum = 0;
  if (name) { for (; *name; name++) sum += (u8)*name; shift = 10 * (1 + sum % 4); }
  else shift = 0;
}
EXPORT("ce_tap") void ce_tap(float x, float y) { (void)x; (void)y; }
EXPORT("ce_kind_out") int ce_kind_out(void) { return kind_out; }
EXPORT("ce_frame") u8 *ce_frame(void) { return frame; }
EXPORT("ce_frame_w") int ce_frame_w(void) { return W; }
EXPORT("ce_frame_h") int ce_frame_h(void) { return W; }
EXPORT("ce_pal") u16 *ce_pal(void) { return pal; }
EXPORT("ce_pal_n") int ce_pal_n(void) { return 16; }
EXPORT("ce_vec") float *ce_vec(void) { return vec; }
EXPORT("ce_vec_n") int ce_vec_n(void) { return vec_n; }

static u32 fnv(const u8 *p, u32 n, u32 h) {
  while (n--) { h ^= *p++; h *= 16777619u; }
  return h;
}
EXPORT("ce_snap") u32 ce_snap(u32 seed, u32 ms) {
  u32 a[2] = { seed, ms };
  return fnv((const u8 *)a, sizeof a, 2166136261u);
}

static void put(float v) { vec[vec_n++] = v; }
static void head(float type, float n, float r, float g, float b, float width, float glow) {
  put(type); put(n); put(r); put(g); put(b); put(1.0f); put(width); put(glow);
}

EXPORT("ce_step") u32 ce_step(int dt_ms) {
  (void)dt_ms;
  if (grow_pending) { grow_pending = 0; __builtin_wasm_memory_grow(0, 1); } /* a phase change also moves memory.buffer */
  int l = level();
  if (kind_out == 2) {
    vec_n = 0;
    head(2, 0, 80.0f + phase * 12, 220, 255.0f - phase * 10, 6, 0.8f);
    put(233); put(233); put(100.0f + l * 2); put(0); put(360);
    head(1, 4, 255, 200, 80, 4, 0);
    put(150); put(233); put(200); put(300.0f - l); put(266); put(300.0f - l); put(316); put(233);
    return 0;
  }
  for (u32 i = 0; i < W * W; i++) frame[i] = 0;
  int side = 24 + l * 3, x0 = W / 2 - side / 2 + shift, y0 = W / 2 - side / 2;
  u8 idx = (u8)((phase < 0 || phase > 14 ? 0 : phase) + 1);
  for (int y = y0; y < y0 + side; y++)
    for (int x = x0; x < x0 + side; x++)
      if (x >= 0 && x < W && y >= 0 && y < W) frame[y * W + x] = idx;
  if (kind9)
    for (int y = 0; y < 20; y++)
      for (int x = 0; x < 20; x++) frame[(y + 10) * W + x + 10] = 8;
  if (phase == 3) {
    ticks += 1;
    int mx = (ticks * 4) % (W - 3);
    for (int y = 0; y < 3; y++)
      for (int x = 0; x < 3; x++) frame[y * W + mx + x] = 15;
  }
  return fnv(frame, sizeof frame, 2166136261u);
}
