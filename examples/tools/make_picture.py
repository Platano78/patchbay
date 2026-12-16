"""Voice tool drop-in: "make me a picture of ..." on an image server, shown on every client.

Talks to an image server that speaks Black Wire Forge's HTTP API (GET /api/lanes,
GET /api/engines, POST /api/generate, GET /api/jobs, GET /api/view). The tool answers AT ONCE
with a short line to speak; a background thread waits for the picture and hands it to
client_media.send_image(), which shows it on every connected client (Keep / Toss there).
The voice reply never waits on the picture. On any failure the thread logs and stays quiet.

Config (environment only):
  IMAGE_SERVER_URL    base URL of the image server. Unset = the tool is not offered.
  IMAGE_SERVER_LANES  ordered, comma-separated lanes to try (default "rig,pcreate"); the first
                      lane that reports `up` is used. This tool never starts or switches anything.
  IMAGE_SERVER_MODE   image mode id (default "flux3": the server's prompt writer expands a short
                      spoken idea into a full scene caption).

Songs, short videos and GIFs (kind = song | video | gif) use the same server and lane list but only
a lane that is up AND able for that mode; they never start anything, answer "busy" when the lane has
work, and make one at a time. The finished file is announced to the phone with a `media_ready` frame
(client_media.send_media_ready) that carries a URL the phone fetches from the server directly:
  IMAGE_SERVER_PUBLIC_URL  base URL the phone can reach (http, private or tailnet IPv4 literal). Unset =
                           IMAGE_SERVER_URL is used when it is such an address; otherwise these kinds say
                           they are not set up.
  SONG_WRITER_URL     full chat-completions URL used once to write song lyrics. Unset = instrumental songs.
  SONG_WRITER_MODEL   model id sent to it.
"""
from __future__ import annotations

import json
import logging
import os
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

logger = logging.getLogger(__name__)

_URL = os.environ.get("IMAGE_SERVER_URL", "").strip().rstrip("/")
_LANES = [x.strip() for x in os.environ.get("IMAGE_SERVER_LANES", "rig,pcreate").split(",") if x.strip()]
_MODE = os.environ.get("IMAGE_SERVER_MODE", "flux3").strip() or "flux3"
_SIDE = 1024
_HTTP_S = 8.0
_POLL_S = 2.0
_MAX_WAIT_S = 180.0

_PUBLIC_URL = os.environ.get("IMAGE_SERVER_PUBLIC_URL", "").strip().rstrip("/")
_WRITER_URL = os.environ.get("SONG_WRITER_URL", "").strip()
_WRITER_MODEL = os.environ.get("SONG_WRITER_MODEL", "").strip()
_MEDIA_POLL_S = 3.0
_WRITER_TIMEOUT_S = 30.0
_KINDS = ("picture", "song", "video", "gif")
# kind -> (forge cap, forge mode, longest wait in seconds)
_MEDIA_MODES = {"song": ("audio", "song", 600.0), "video": ("video", "ltx", 900.0), "gif": ("video", "ltx_gif", 600.0)}
_SONG_SECONDS = 60

TIMEOUT_S = 8.0
ARG_KEY = "idea"
ARG_LABEL = "what the picture should show"
TOOL_LABEL = "picture maker"
ACTIVITY_KIND = "picture"
REQUIRED = True

# voice_tools skips a module whose TOOL_DEF is not a dict, so with no server configured the tool is not offered.
TOOL_DEF = (
    {
        "type": "function",
        "name": "make_picture",
        "description": (
            "Generate a picture and show it on the user's screens, where they can keep or toss it. Use when "
            "they ask you to make, draw, paint or generate an image of something. Pass their idea briefly "
            "and as they said it. Always call it for a picture request; it returns at once and the picture "
            "appears on its own later, so never just say you will make one. It also makes songs, short "
            "videos and GIFs: set kind to song, video or gif (default picture); those land on the user's phone."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "idea": {"type": "string", "description": "What the picture should show, e.g. 'a corgi astronaut'."},
                "kind": {"type": "string", "enum": list(_KINDS), "description": "What to make; picture unless they asked for a song, video or GIF."},
            },
            "required": ["idea"],
        },
    }
    if _URL
    else None
)

_OFFLINE = "The picture lanes are offline right now."
_STARTED = "Painting it now, it'll show up in about a minute."
_MEDIA_OFF = "The forge is off right now, try later."
_MEDIA_CANT = "The forge can't make that right now."
_MEDIA_BUSY = "The forge is busy right now, try later."
_MEDIA_NOT_SET_UP = "Songs, videos and GIFs aren't set up here."
_MEDIA_STARTED = {
    "song": "Writing your song now, it'll be on your phone in a few minutes.",
    "video": "Making your video now, it'll be on your phone in a few minutes.",
    "gif": "Making your GIF now, it'll be on your phone in a few minutes.",
}


def _media():
    try:
        from speech_to_speech import client_media

        return client_media
    except ImportError:
        return None


def _http(method, path, body=None, timeout=_HTTP_S):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(_URL + path, data=data, method=method, headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout).read()


def _get_json(path, timeout=_HTTP_S):
    return json.loads(_http("GET", path, timeout=timeout))


def _first_up_lane():
    lanes = _get_json("/api/lanes", timeout=3.0).get("lanes", [])
    state = {l.get("id"): l for l in lanes if isinstance(l, dict)}
    for name in _LANES:
        lane = state.get(name)
        if lane and lane.get("up") and (lane.get("able") or {}).get(_MODE, True):
            return name
    return None


def _defaults_for(lane, cap, mode_id):
    engines = _get_json("/api/engines?lane=" + urllib.parse.quote(lane))
    for mode in (engines.get(cap) or {}).get("modes", []):
        if mode.get("id") == mode_id:
            return {f["id"]: f["default"] for f in mode.get("fields", []) if "default" in f}
    raise RuntimeError("%s mode %r not offered on lane %s" % (cap, mode_id, lane))


def _mode_defaults(lane):
    return _defaults_for(lane, "image", _MODE)


def _find_job(job_id):
    for job in _get_json("/api/jobs?limit=100").get("jobs", []):
        if job.get("id") == job_id:  # exact id, never "the latest"
            return job
    return None


def generate(idea, lane, side=_SIDE, max_wait_s=_MAX_WAIT_S, poll_s=_POLL_S):
    """Submit, wait, download. Returns image bytes. Raises on any failure."""
    values = _mode_defaults(lane)
    values.update({"prompt": idea, "width": side, "height": side, "seed": random.randint(0, 2**31 - 1)})
    body = {"lane": lane, "kind": "image", "mode": _MODE, **values}
    reply = json.loads(_http("POST", "/api/generate", body))
    job_id = reply.get("id") or reply.get("job_id") or ((reply.get("job") or {}).get("id"))
    if not isinstance(job_id, str) or not job_id:
        raise RuntimeError("generate refused: %s" % str(reply)[:200])
    deadline = time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        job = _find_job(job_id)
        status = (job or {}).get("status")
        if status == "done":
            outs = [o for o in job.get("outputs", []) if o.get("media", "image") == "image"]
            if not outs:
                raise RuntimeError("job %s finished with no picture" % job_id)
            o = outs[0]
            q = urllib.parse.urlencode(
                {"lane": lane, "filename": o.get("filename", ""), "subfolder": o.get("subfolder", ""), "type": o.get("type", "output")}
            )
            return _http("GET", "/api/view?" + q, timeout=30.0)
        if status in ("failed", "error", "cancelled", "interrupted"):
            raise RuntimeError("job %s ended %s" % (job_id, status))
        time.sleep(poll_s)
    raise RuntimeError("job %s not done after %ss" % (job_id, max_wait_s))


def _background(idea, lane, job_id=None):
    media = _media()
    try:
        raw = generate(idea, lane)
        if media is None:
            logger.warning("make_picture: client_media unavailable; picture dropped")
            return
        if not media.send_image(raw, idea[:80], source="generated", job_id=job_id) and job_id:
            media.job_end(job_id, "failed")
    except Exception as e:  # noqa: BLE001 - stay quiet, the voice turn is long over
        logger.warning("make_picture: generation failed: %r", e)
        if media is not None and job_id:
            media.job_end(job_id, "failed")


# --- songs, short videos, GIFs -------------------------------------------------------------------

_media_lock = threading.Lock()
_media_busy = None  # the kind being made right now, or None


def _say(line):
    """A media line for the model to speak word for word (the « » delimiter pattern the server notes use)."""
    line = str(line).replace("«", "").replace("»", "")
    return ("Say the text between the « » marks now, exactly as written, without reading the marks, "
            "and say nothing else about this request. «" + line + "»")


def _release_media():
    global _media_busy
    with _media_lock:
        _media_busy = None


def _octets_private(host):
    """True for a dotted-decimal IPv4 literal in 10/8, 172.16/12, 192.168/16 or 100.64/10 (the phone app's rule)."""
    m = re.fullmatch(r"(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})", host)
    if not m or any(not re.fullmatch(r"0|[1-9]\d{0,2}", g) or int(g) > 255 for g in m.groups()):
        return False
    a, b = int(m.group(1)), int(m.group(2))
    return a == 10 or (a == 172 and 16 <= b <= 31) or (a == 192 and b == 168) or (a == 100 and 64 <= b <= 127)


def _usable_base(base):
    m = re.fullmatch(r"http://([0-9.]+)(?::\d{1,5})?", base or "")
    return bool(m and _octets_private(m.group(1)))


def _public_base():
    """The base URL the phone can reach, or None (and a log line naming the env to set)."""
    if _PUBLIC_URL:
        if _usable_base(_PUBLIC_URL):
            return _PUBLIC_URL
        logger.warning("make_picture: IMAGE_SERVER_PUBLIC_URL must be http://<private or tailnet IPv4>[:port]")
        return None
    if _usable_base(_URL):
        return _URL
    logger.warning("make_picture: set IMAGE_SERVER_PUBLIC_URL (IMAGE_SERVER_URL is not an address the phone can reach)")
    return None


def _count(value):
    if isinstance(value, (list, tuple)):
        return len(value)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _media_lane(mode_id):
    """-> (lane, None) or (None, the line to speak). A lane must be up AND able for the mode, and idle."""
    try:
        lanes = _get_json("/api/lanes", timeout=3.0).get("lanes", [])
    except Exception as e:  # noqa: BLE001
        logger.warning("make_picture: lane check failed: %r", e)
        return None, _MEDIA_OFF
    state = {l.get("id"): l for l in lanes if isinstance(l, dict)}
    up = [state[n] for n in _LANES if state.get(n) and state[n].get("up")]
    if not up:
        return None, _MEDIA_OFF
    for lane in up:
        if (lane.get("able") or {}).get(mode_id) is True:
            if _count(lane.get("running")) + _count(lane.get("pending")) > 0:
                return None, _MEDIA_BUSY
            return lane["id"], None
    return None, _MEDIA_CANT


# Copied from black-wire-forge engines/audio.py (SONG_VOICE_WORDS, _VOICE_RE, _SECTION_RE, _DIRECTION_RE) so the
# lyrics pass the forge's song_check; keep in step by hand, the forge is not imported.
_SONG_VOICE_WORDS = (
    "vocal", "vocals", "vocalist", "vocalists", "voice", "voices", "singer", "singers",
    "singing", "sung", "sings", "sing", "rap", "rapper", "rapping", "raps", "choir",
    "choral", "chorale", "duet", "falsetto", "crooner", "crooning", "soprano", "alto",
    "tenor", "baritone", "a cappella", "acapella", "spoken word", "harmonies",
)
_VOICE_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in _SONG_VOICE_WORDS) + r")\b", re.IGNORECASE)
_SECTION_RE = re.compile(r"^\s*\[[^\]\n]+\]\s*$")
_DIRECTION_RE = re.compile(r"^\s*(?:\([^()\n]*\)|\([\w'-]+\)\s+\S.*)\s*$")

_SONG_PROMPT = (
    "You write a short song from a request. Reply in EXACTLY this format, no markdown, no commentary:\n"
    "TAGS: <comma-separated style, mood, instrumentation and a VOICE, e.g. clear female vocals>\n"
    "LYRICS:\n[Verse]\n<4 short lines>\n[Chorus]\n<4 short lines>\n"
    "Rules: exactly one [Verse] and one [Chorus]; no lines in parentheses; no stage directions."
)


def _sections_with_words(lyrics):
    count, has_words = 0, False
    for line in lyrics.splitlines():
        if _SECTION_RE.match(line):
            count += has_words
            has_words = False
        elif line.strip():
            has_words = True
    return count + has_words


def _clean_song(reply, idea):
    """Writer reply -> (tags, lyrics) that pass the forge's song_check; instrumental when it cannot."""
    instrumental = (idea + ", instrumental", "")
    text = str(reply or "")
    m = re.search(r"^[ \t]*TAGS:[ \t]*(.+)$", text, re.I | re.M)
    parts = re.split(r"^\s*LYRICS:\s*$", text, maxsplit=1, flags=re.I | re.M)
    if not m or len(parts) < 2:
        return instrumental
    tags = m.group(1).strip().strip("*").strip()
    lines = [l.rstrip() for l in parts[1].splitlines() if not _DIRECTION_RE.match(l) and not l.strip().startswith("```")]
    lyrics = "\n".join(lines).strip()
    if not tags or _sections_with_words(lyrics) < 2:
        return instrumental
    if not _VOICE_RE.search(tags):
        tags += ", clear vocals"
    return tags, lyrics


def _song_fields(idea):
    if "instrumental" in idea.casefold() or not _WRITER_URL:
        return idea + ", instrumental", ""
    try:
        body = {"messages": [{"role": "system", "content": _SONG_PROMPT}, {"role": "user", "content": idea}],
                "max_tokens": 400, "temperature": 0.8, "stream": False}
        if _WRITER_MODEL:
            body["model"] = _WRITER_MODEL
        req = urllib.request.Request(_WRITER_URL, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        reply = json.loads(urllib.request.urlopen(req, timeout=_WRITER_TIMEOUT_S).read())
        return _clean_song(reply["choices"][0]["message"]["content"], idea)
    except Exception as e:  # noqa: BLE001
        logger.warning("make_picture: song writer failed, making it instrumental: %r", e)
        return idea + ", instrumental", ""


def _pick_output(kind, outputs):
    for o in outputs or []:
        name = str(o.get("filename", "")).lower()
        if (kind == "song" and o.get("media") == "audio") or (kind == "video" and o.get("media") == "video") \
                or (kind == "gif" and name.endswith(".gif")):
            return o
    return None


def generate_media(kind, idea, lane, poll_s=None):
    """Submit, wait, pick. Returns (forge job id, output dict). Raises on any failure."""
    cap, mode_id, max_wait_s = _MEDIA_MODES[kind]
    poll_s = _MEDIA_POLL_S if poll_s is None else poll_s
    values = _defaults_for(lane, cap, mode_id)
    seed = random.randint(0, 2**31 - 1)
    if kind == "song":
        tags, lyrics = _song_fields(idea)
        values.update({"tags": tags, "lyrics": lyrics, "duration": _SONG_SECONDS, "seed": seed})
    else:
        values.update({"prompt": idea, "seed": seed})
    reply = json.loads(_http("POST", "/api/generate", {"lane": lane, "kind": cap, "mode": mode_id, **values}))
    job_id = reply.get("id") or reply.get("job_id") or ((reply.get("job") or {}).get("id"))
    if not isinstance(job_id, str) or not job_id:
        raise RuntimeError("generate refused: %s" % str(reply)[:200])
    deadline = time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        job = _find_job(job_id)
        status = (job or {}).get("status")
        if status == "done":
            out = _pick_output(kind, job.get("outputs"))
            if out is None:
                raise RuntimeError("job %s finished with no %s file" % (job_id, kind))
            return job_id, out
        if status in ("failed", "error", "cancelled", "interrupted"):
            raise RuntimeError("job %s ended %s" % (job_id, status))
        time.sleep(poll_s)
    raise RuntimeError("job %s not done after %ss" % (job_id, max_wait_s))


def _view_url(base, lane, out):
    q = urllib.parse.urlencode({"lane": lane, "filename": out.get("filename", ""), "subfolder": out.get("subfolder", ""),
                                "type": out.get("type", "output"), "dl": 1})
    return base + "/api/view?" + q


def _media_background(kind, idea, lane, base, job_id=None):
    media = _media()
    ok = False
    try:
        forge_job, out = generate_media(kind, idea, lane)
        if media is None:
            logger.warning("make_picture: client_media unavailable; %s dropped", kind)
        else:
            ok = bool(media.send_media_ready(kind, _view_url(base, lane, out), idea[:80], job=forge_job))
    except Exception as e:  # noqa: BLE001 - stay quiet, the voice turn is long over
        logger.warning("make_picture: %s generation failed: %r", kind, e)
    finally:
        if media is not None and job_id:
            media.job_end(job_id, "done" if ok else "failed")
        _release_media()


def _run_media(kind, idea):
    global _media_busy
    base = _public_base()
    if base is None:
        return _say(_MEDIA_NOT_SET_UP)
    with _media_lock:
        if _media_busy:
            return _say("I'm still making your %s." % _media_busy)
        _media_busy = kind
    started = False
    try:
        lane, line = _media_lane(_MEDIA_MODES[kind][1])
        if lane is None:
            return _say(line)
        media = _media()
        job_id = media.job_begin(kind, expect_s=_MEDIA_MODES[kind][2]) if media is not None else None
        threading.Thread(target=_media_background, args=(kind, idea, lane, base, job_id), name="make_" + kind, daemon=True).start()
        started = True
        return _say(_MEDIA_STARTED[kind])
    finally:
        if not started:
            _release_media()


def run(idea=None, kind=None):
    kind = str(kind or "picture").strip().casefold()
    if kind not in _MEDIA_MODES:
        kind = "picture"
    idea = (idea or "").strip()
    if not idea:
        return "What should the picture show?" if kind == "picture" else _say("What should the %s be about?" % kind)
    if not _URL:
        return _OFFLINE
    if kind != "picture":
        return _run_media(kind, idea)
    try:
        lane = _first_up_lane()
    except Exception as e:  # noqa: BLE001
        logger.warning("make_picture: lane check failed: %r", e)
        lane = None
    if lane is None:
        return _OFFLINE
    media = _media()
    job_id = media.job_begin("picture", expect_s=_MAX_WAIT_S) if media is not None else None
    threading.Thread(target=_background, args=(idea, lane, job_id), name="make_picture", daemon=True).start()
    return _STARTED
