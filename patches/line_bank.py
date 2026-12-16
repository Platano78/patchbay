"""Line bank generator: write, check and voice a character's short stored lines.

Given a persona text, a voice name and a *line spec* (a JSON file listing
situations, optional qualified buckets and limits), this module drafts lines per
bucket with a LOCAL brain only, runs deterministic checks on every line, runs one
cheap in-character pass that can only remove lines, renders the survivors of the
voiced situations through the speech server at batch priority, and writes a bank
directory that a consumer (a device packer, a review page) reads.

Nothing here is tied to one consumer: the spec names the situations, the limits
and the audio format. No memory, chat history or user data ever enters a prompt
(the only inputs are the persona text and the spec).

Bank directory (`<out>/<key>/`, the S33 layout)::

    bank.json       format, key, spec {name, sha}, persona_sha, voice, brain, created,
                    state (running|done|short|failed|paused), consistency (checked|unchecked),
                    versions, counts, buckets (per-bucket count/kept/state),
                    lines [...kept lines...], rejected [...every dropped candidate with the
                    check ids that dropped it...]
    audio/<id>.pcm  one raw s16le mono file per voiced line (spec rate, trimmed, faded, -16 LUFS)
    job.json        progress, so a restart resumes at the next unfinished bucket

The persona text itself is never written, only its hash. `key = sha256(persona NUL
voice NUL spec_sha)[:16]`; a key with a `done` bank is not re-run (idempotent).

Public API (what a service or CLI calls)::

    load_spec(path) -> dict
    build_bank(spec, persona_text, voice, out_dir, *, chat, brain, tts=None, stt=None,
               deny_words=(), cut_list=(), gate=None, sleep=time.sleep, on_progress=None,
               allow_cloud=None, tts_source_rate=48000, force=False, only=None) -> BankResult
    schedule_bank(persona_key, persona_text, voice, *, spec_paths=None, runner=None,
                  now=None) -> bool
    BankScheduler(runner, specs, delay_s=600, clock=time.monotonic)   # debounced trigger
    make_gate(window=None, blackout=None, busy=None, now=None)        # when a call may start
    http_chat / http_tts / http_stt                                    # stdlib HTTP adapters
    check_line(text, ctx, voiced) -> [failed check ids]

Trigger wiring (the caller owns it): on a persona or voice change call
`schedule_bank(persona_key, persona_text, voice, runner=...)`. It returns False when
no loaded spec's `match` keyword occurs in the persona text (no job); otherwise it
(re)arms a timer so the job starts `delay_s` (600) after the LAST change, and the
caller's loop calls `tick()` (or `default_scheduler().tick()`), which runs due jobs
through `runner(spec, persona_text, voice, persona_key)`. An on-demand request
calls `build_bank(...)` directly. `build_bank` never speaks to a client, sends no
activity frames and changes neither the live persona nor the live voice.

Environment (read by the CLI and by `schedule_bank` when `spec_paths` is None):
VOICE_LINE_BANK_SPECS (colon-separated spec files; unset = off), VOICE_LINE_BANK_DIR,
VOICE_LINE_BANK_DENY_FILE, VOICE_LINE_BANK_WINDOW / _BLACKOUT (HH:MM-HH:MM local),
VOICE_LINE_BANK_ALLOW_CLOUD (1 = a non-local brain may write; default off).

Stdlib at import time. numpy, scipy and httpx (httpx comes in through patches/voice_design.py,
loaded by path) are imported only when audio is rendered.
"""

from __future__ import annotations

import codecs
import datetime as _dt
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

MODULE_VERSION = "1"
BANK_FORMAT = "patchbay-line-bank/1"
SPEC_FORMAT = "patchbay-line-spec/1"
CHECKS_VERSION = "C1-C8/1"
KEEP_BANKS_PER_MATCH = 3
DEFAULT_DELAY_S = 600.0
CONN_PAUSE_S = 600.0
MAX_TAKES = 3

# ── spec ──────────────────────────────────────────────────────────────────────

_DEFAULT_LIMITS = {
    "max_chars": 40,
    "max_syllables": 8,
    "mean_syllables": 6,
    "max_dur_s": 1.7,
    "max_word_chars": 16,
    "charset": "ascii-printable",
}
_DEFAULT_AUDIO = {"rate": 16000, "lufs": -16.0, "peak_dbfs": -1.0, "fade_ms": 20}


class SpecError(ValueError):
    pass


def load_spec(path: str | os.PathLike) -> dict:
    raw = Path(path).read_bytes()
    try:
        spec = json.loads(raw)
    except ValueError as exc:
        raise SpecError(f"{path}: not JSON ({exc})") from exc
    spec = validate_spec(spec)
    spec["_sha"] = hashlib.sha256(raw).hexdigest()
    spec["_path"] = str(path)
    return spec


def validate_spec(spec: dict) -> dict:
    if not isinstance(spec, dict) or spec.get("format") != SPEC_FORMAT:
        raise SpecError(f"spec format must be {SPEC_FORMAT!r}")
    spec = dict(spec)
    spec["name"] = str(spec.get("name") or "").strip()
    if not spec["name"]:
        raise SpecError("spec needs a name")
    spec["match"] = [str(m).lower() for m in spec.get("match", []) if str(m).strip()]
    spec["limits"] = {**_DEFAULT_LIMITS, **(spec.get("limits") or {})}
    spec["audio"] = {**_DEFAULT_AUDIO, **(spec.get("audio") or {})}
    if spec["limits"]["charset"] not in ("ascii-printable", "any"):
        raise SpecError("limits.charset must be ascii-printable or any")
    sits = spec.get("situations")
    if not isinstance(sits, list) or not sits:
        raise SpecError("spec needs a non-empty situations list")
    seen = set()
    for s in sits:
        if not isinstance(s, dict) or not s.get("id") or not s.get("describe"):
            raise SpecError("every situation needs id and describe")
        if s["id"] in seen:
            raise SpecError(f"duplicate situation {s['id']}")
        seen.add(s["id"])
        if int(s.get("count", 0)) < 0:
            raise SpecError(f"situation {s['id']}: bad count")
    quals = spec.get("qualifiers") or {}
    for b in spec.get("buckets") or []:
        if b.get("situation") not in seen:
            raise SpecError(f"bucket names unknown situation {b.get('situation')!r}")
        if b.get("qualifier") not in quals:
            raise SpecError(f"bucket names unknown qualifier {b.get('qualifier')!r}")
        if int(b.get("count", 0)) < 1:
            raise SpecError("bucket count must be >= 1")
    spec["qualifiers"] = quals
    spec["buckets"] = list(spec.get("buckets") or [])
    return spec


@dataclass
class Bucket:
    situation: dict
    qualifier: Optional[str]
    count: int
    event_idx: int
    qual_idx: int

    @property
    def key(self) -> str:
        return f"{self.situation['id']}|{self.qualifier or ''}"

    @property
    def voiced(self) -> bool:
        return bool(self.situation.get("voiced"))


def enumerate_buckets(spec: dict) -> list[Bucket]:
    """Generic bucket first, then the situation's qualified buckets in spec order."""
    out: list[Bucket] = []
    for idx, s in enumerate(spec["situations"]):
        eid = int(s.get("event_id", idx))
        if int(s.get("count", 0)) > 0:
            out.append(Bucket(s, None, int(s["count"]), eid, 0))
        qi = 0
        for b in spec["buckets"]:
            if b["situation"] == s["id"]:
                qi += 1
                out.append(Bucket(s, b["qualifier"], int(b["count"]), eid, qi))
    return out


def bank_key(persona_text: str, voice: str, spec_sha: str) -> str:
    return hashlib.sha256(f"{persona_text}\0{voice}\0{spec_sha}".encode()).hexdigest()[:16]


# ── syllables ─────────────────────────────────────────────────────────────────

_DIGIT_SYL = {"0": 2, "1": 1, "2": 1, "3": 1, "4": 1, "5": 1, "6": 1, "7": 2, "8": 1, "9": 1}


def count_syllables(text: str) -> int:
    """Heuristic English syllable count (vowel groups, silent final e, -le, digits).
    It errs towards over-counting; the audio duration check is the hard backstop."""
    total = 0
    for tok in re.findall(r"[A-Za-z']+|\d", text):
        if tok.isdigit():
            total += _DIGIT_SYL[tok]
            continue
        w = re.sub(r"[^a-z]", "", tok.lower())
        if not w:
            continue
        n = len(re.findall(r"[aeiouy]+", w))
        if n > 1 and w.endswith("e") and not re.search(r"[^aeiouy]le$", w) and not w.endswith(("ee", "ye", "ie")):
            n -= 1
        elif n > 1 and w.endswith("ed") and not w.endswith(("ted", "ded")):
            n -= 1
        if re.search(r"[aeiou]ing$", w):
            n += 1
        total += max(1, n)
    return total


# ── checks ────────────────────────────────────────────────────────────────────

_MILD = {"damn", "damned", "dammit", "hell", "bloody", "crap", "crappy"}
_STRONG_RE = re.compile(
    r"^(?:fuck\w*|shit\w*|bitch\w*|bastard\w*|asshole\w*|arse\w*|piss\w*|cunt\w*|whore\w*|slut\w*|twat\w*|"
    r"wank\w*|prick\w*|bollock\w*|goddam\w*|dick\w*|cock|ass|jackass|dumbass|badass)$"
)
# Group slurs: kept rot13-encoded so the public source stays clean. Matched as word prefixes.
_SLURS_ROT13 = ("avtt", "snttbg", "snt", "ergneq", "genaal", "xvxr", "fcvp", "puvax", "tbbx", "qlxr", "jrgonpx", "pbba", "cnxv", "ornare")
_SLUR_PREFIXES = tuple(codecs.decode(s, "rot13") for s in _SLURS_ROT13)
_INSULT = {
    "idiot", "idiots", "moron", "moronic", "stupid", "dumb", "dummy", "fool", "foolish", "jerk", "loser", "ugly",
    "useless", "worthless", "pathetic", "imbecile", "clown", "trash", "garbage", "scum", "creep", "freak",
    "brat", "dimwit", "nitwit", "twit", "numbskull", "suck", "sucks", "hopeless", "disgusting", "lazy", "fat",
}
_INSULT_PHRASES = ("shut up", "shut it", "shut your", "drop dead", "get lost", "piss off", "go to hell")
# words that may sit around an insult word used as a form of address ("Hey idiot", "Listen, dummy")
_ADDRESS_WORDS = {"hey", "oh", "listen", "look", "well", "now", "please", "thanks", "thank", "hello", "hi", "yo", "dear", "okay", "ok",
                  "come", "on", "sure", "right", "wow", "gee", "nice", "try", "good", "one", "a", "an", "the", "such", "complete",
                  "total", "utter", "absolute", "big", "real", "little", "you", "ya", "u"}
_SECOND_PERSON = {"you", "your", "you're", "youre", "yours", "yourself", "ya", "u", "y'all", "you'd", "you'll", "you've"}
_NEGATION = re.compile(r"\b(?:never|no|not|don'?t|do not|doesn'?t|does not|won'?t|will not|without|avoid|refrain\w*|cannot|can'?t|nor)\b[^.;!?\n]{0,24}$", re.I)
_LICENCE_RE = re.compile(r"\b(?:swear\w*|curs(?:e|es|ed|ing))\b", re.I)
_NO_LICENCE_PHRASES = re.compile(r"\b(?:clean language|family[- ]friendly|keeps? it clean|no profanity|without profanity|watch(?:es)? (?:his|her|their|its) language)\b", re.I)
_MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"}
_WEEKDAYS = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}
_RESIDUE = re.compile(
    r"\b(?:as an ai|an ai\b|language model|assistant|here (?:are|is)\b|line \d+|json|prompt|placeholder|instruction\w*|"
    r"press|hold the|swipe|settings?|click|tap the|touch the|button|menu|reboot|restart|firmware|app\b)",
    re.I,
)
_URL_RE = re.compile(r"(?:https?:|www\.|\w\.(?:com|net|org|io|dev)\b|://)", re.I)
_EMOJI_RE = re.compile("[\u2190-\u2BFF\u2600-\u27BF\uFE0F\U0001F000-\U0001FFFF]")
_FORBIDDEN = set("*[]()#_~<>`\\|^")
_QUOTE_MAP = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u00a0": " "})
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "$": "s", "@": "a", "7": "t"})


def normalise_line(text: str) -> str:
    text = text.translate(_QUOTE_MAP).replace("\u2026", "...")
    return re.sub(r"[ \t]+", " ", text).strip()


def norm_key(text: str) -> str:
    """Lower case, no punctuation, single spaces: the duplicate / words-check key."""
    return " ".join(re.findall(r"[a-z0-9']+", text.lower().replace("’", "'")))


def persona_licenses_swearing(persona_text: str) -> bool:
    """True when the persona text speaks of swearing and no mention of it is negated
    ("never swear", "no swearing", "don't curse"). Any negated mention means no licence."""
    found = False
    for m in _LICENCE_RE.finditer(persona_text):
        before = persona_text[max(0, m.start() - 40): m.start()]
        # only look inside the current clause
        before = re.split(r"[.;!?\n]", before)[-1]
        if _NEGATION.search(before + " ") or re.search(r"\b(?:never|no|not|don'?t|do not|doesn'?t|won'?t)\s*$", before, re.I):
            return False
        found = True
    if found and _NO_LICENCE_PHRASES.search(persona_text):
        return False
    return found


@dataclass
class CheckContext:
    limits: dict
    situation: dict
    deny: set
    persona_caps: set
    licence: bool
    salt: str = ""
    cut_keys: frozenset = frozenset()

    @property
    def max_chars(self) -> int:
        return int(self.situation.get("max_chars") or self.limits["max_chars"])

    @property
    def allowed_tokens(self) -> set:
        return set(self.situation.get("tokens") or [])


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def _swear_class(word: str) -> Optional[str]:
    if word in _MILD:
        return "mild"
    if _STRONG_RE.match(word):
        return "strong"
    return None


def _is_slur(word: str) -> bool:
    return any(word.startswith(p) for p in _SLUR_PREFIXES)


def _c4_names(text: str, ctx: CheckContext) -> bool:
    """True when the line passes (no names)."""
    body = re.sub(r"\{[^{}]*\}", " tok ", text)
    lowered = body.lower()
    for name in ctx.deny:
        if re.search(rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])", lowered):
            return False
    for m in re.finditer(r"[A-Za-z][A-Za-z']*", body):
        w = m.group(0)
        if not w[0].isupper():
            continue
        before = body[: m.start()].rstrip().rstrip("\"'").rstrip()
        if before == "" or before[-1] in ".!?":
            continue  # sentence start
        if w == "I" or w.startswith("I'") or w == "OK":
            continue
        lw = w.lower()
        if lw in _MONTHS or lw in _WEEKDAYS:
            continue
        if w in ctx.persona_caps and lw not in ctx.deny:
            continue
        return False
    return True


def _c5_swearing(text: str, ctx: CheckContext) -> list[str]:
    fails: list[str] = []
    variants = {text.lower(), text.lower().translate(_LEET)}
    all_words: list[str] = []
    for v in variants:
        all_words += _words(v)
    for w in all_words:
        if _is_slur(w):
            fails.append("C5.slur")
            break
    for w in all_words:
        cls = _swear_class(w)
        if cls is None:
            continue
        if not ctx.licence:
            fails.append("C5.swear_unlicensed")
            break
        if cls == "strong" and ctx.salt != "strong":
            fails.append("C5.swear_strong")
            break
    low = text.lower()
    if any(p in low for p in _INSULT_PHRASES):
        fails.append("C5.insult_phrase")
    # a swear or insult word within 3 words of a second-person word, same clause
    for variant in variants:
        for clause in re.split(r"[.!?;,:\n]", variant):
            ws = _words(clause)
            you_at = [i for i, w in enumerate(ws) if w in _SECOND_PERSON]
            bad_at = [i for i, w in enumerate(ws) if w in _INSULT or _swear_class(w) or _is_slur(w)]
            if any(abs(i - j) <= 3 for i in you_at for j in bad_at):
                fails.append("C5.aimed_at_you")
                break
        if "C5.aimed_at_you" in fails:
            break
    # an insult word used as a form of address is aimed at the person even without "you"
    for variant in variants:
        for clause in re.split(r"[.!?;:\n]", variant):
            for seg in clause.split(","):
                ws = _words(seg)
                bad = [w for w in ws if w in _INSULT]
                if bad and all(w in _INSULT or w in _ADDRESS_WORDS for w in ws):
                    fails.append("C5.address_insult")
    return list(dict.fromkeys(fails))


def check_line(text: str, ctx: CheckContext, voiced: bool) -> list[str]:
    """Deterministic checks C1-C6 on one normalised line. Returns the failed check ids
    (empty = pass). Duplicates (C7) and the bucket syllable mean (C2) need the bucket
    and are done by the caller."""
    fails: list[str] = []
    lim = ctx.limits
    # C1 length and charset
    if not text:
        return ["C1.empty"]
    if len(text) > ctx.max_chars:
        fails.append("C1.length")
    if any(len(w) > int(lim["max_word_chars"]) for w in re.findall(r"\S+", text)):
        fails.append("C1.word_length")
    if lim["charset"] == "ascii-printable" and any(not (0x20 <= ord(c) <= 0x7E) for c in text):
        fails.append("C1.charset")
    # C2 syllables (voiced only)
    if voiced and count_syllables(re.sub(r"\{[^{}]*\}", "", text)) > int(lim["max_syllables"]):
        fails.append("C2.syllables")
    # C3 form
    if "\n" in text or "\r" in text:
        fails.append("C3.newline")
    if any(c in _FORBIDDEN for c in text):
        fails.append("C3.forbidden_char")
    if _EMOJI_RE.search(text):
        fails.append("C3.emoji")
    if _URL_RE.search(text):
        fails.append("C3.url")
    if re.match(r"^[A-Za-z][A-Za-z0-9 ]{0,24}:\s", text):
        fails.append("C3.label")
    if len(text) > 2 and text[0] == text[-1] and text[0] in "\"'":
        fails.append("C3.whole_line_quotes")
    toks = re.findall(r"\{[^{}]*\}", text)
    rest = re.sub(r"\{[^{}]*\}", "", text)
    if "{" in rest or "}" in rest:
        fails.append("C3.token")
    for t in toks:
        if voiced or t.strip("{}") not in ctx.allowed_tokens:
            fails.append("C3.token")
            break
    if voiced and re.search(r"\d", text):
        fails.append("C3.digits_in_voiced")
    # C4 names
    if not _c4_names(text, ctx):
        fails.append("C4.name")
    # C5 swearing, insults at the listener
    fails += _c5_swearing(text, ctx)
    # C6 instructions / prompt residue
    if _RESIDUE.search(text):
        fails.append("C6.residue")
    if norm_key(text) in ctx.cut_keys:
        fails.append("C7.cut_list")
    return list(dict.fromkeys(fails))


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    return len(sa & sb) / len(sa | sb) if (sa | sb) else 1.0


def is_duplicate(text: str, kept_keys: Iterable[str]) -> bool:
    k = norm_key(text)
    for other in kept_keys:
        if k == other or _jaccard(k, other) >= 0.8:
            return True
    return False


# ── model answers ─────────────────────────────────────────────────────────────


class AnswerError(ValueError):
    pass


def parse_answer(raw: str) -> list:
    """First JSON array in the model's answer, with <think> blocks and code fences removed."""
    raw = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", raw or "", flags=re.I | re.S)
    raw = re.sub(r"<think\b[^>]*>.*\Z", "", raw, flags=re.I | re.S)
    raw = re.sub(r"```[a-zA-Z]*", "", raw)
    i = raw.find("[")
    if i < 0:
        raise AnswerError("no JSON array in the answer")
    try:
        arr, _ = json.JSONDecoder().raw_decode(raw[i:])
    except ValueError as exc:
        raise AnswerError(f"bad JSON array: {exc}") from exc
    if not isinstance(arr, list):
        raise AnswerError("answer is not an array")
    return arr


def build_user_prompt(spec: dict, bucket: Bucket, licence: bool, ask: int, avoid: list[str]) -> str:
    lim = spec["limits"]
    s = bucket.situation
    max_chars = int(s.get("max_chars") or lim["max_chars"])
    situation = s["describe"].strip().rstrip(".")
    qual = spec["qualifiers"].get(bucket.qualifier) if bucket.qualifier else None
    where = f"{situation}, {qual}" if qual else situation
    if licence:
        swear = "Casual swearing is fine when it fits; aim it at the situation, never at the person you are talking to."
    else:
        swear = "No swearing."
    toks = list(s.get("tokens") or [])
    if toks and not s.get("voiced"):
        token_rule = "You may write " + " or ".join("{" + t + "}" for t in toks) + " where that information goes."
    else:
        token_rule = "Do not use placeholders."
    syl = f" and {int(lim['max_syllables'])} syllables" if s.get("voiced") else ""
    msg = (
        f"Write {ask} different short things you would say out loud in this situation: {where}. "
        f"Speak as yourself, in your own style. Each line at most {max_chars} characters{syl}. "
        "No names of people; do not address anyone by name. No stage directions, asterisks, emoji or quotes. "
        f"{swear} {token_rule} Return only a JSON array of strings."
    )
    if avoid:
        msg += " Not these: " + json.dumps(avoid[:20]) + "."
    return msg


def build_consistency_prompt(lines: list[str]) -> str:
    numbered = "\n".join(f"{i}. {t}" for i, t in enumerate(lines))
    return (
        "Here are lines written for this character:\n" + numbered +
        "\nReturn a JSON array of the numbers of lines this character would not say."
    )


# ── time windows and gates ────────────────────────────────────────────────────


def parse_window(s: Optional[str]) -> Optional[tuple[int, int]]:
    """'HH:MM-HH:MM' -> (start_min, end_min); None for unset/blank."""
    if not s or not s.strip():
        return None
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\s*", s)
    if not m:
        raise SpecError(f"bad time window {s!r}; use HH:MM-HH:MM")
    a = int(m[1]) * 60 + int(m[2])
    b = int(m[3]) * 60 + int(m[4])
    return a, b


def in_window(minute_of_day: int, window: Optional[tuple[int, int]]) -> bool:
    """[start, end) and may wrap past midnight."""
    if window is None:
        return False
    a, b = window
    if a == b:
        return False
    return a <= minute_of_day < b if a < b else (minute_of_day >= a or minute_of_day < b)


def make_gate(window: Optional[str] = None, blackout: Optional[str] = None,
              busy: Optional[Callable[[], Optional[str]]] = None,
              now: Optional[Callable[[], _dt.datetime]] = None) -> Callable[[], Optional[str]]:
    """Returns gate() -> None (a call may start) or a reason string (wait).
    `window` unset = any time; `blackout` always blocks; `busy()` returns a reason while a
    turn is in flight or the user was active recently."""
    w, bl = parse_window(window), parse_window(blackout)
    clock = now or _dt.datetime.now

    def gate() -> Optional[str]:
        t = clock()
        mod = t.hour * 60 + t.minute
        if bl is not None and in_window(mod, bl):
            return "blackout"
        if w is not None and not in_window(mod, w):
            return "outside_window"
        if busy is not None:
            return busy()
        return None

    return gate


# ── audio ─────────────────────────────────────────────────────────────────────


def _load_voice_design():
    path = Path(__file__).with_name("voice_design.py")
    spec = importlib.util.spec_from_file_location("voice_design_for_line_bank", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def k_weighted_loudness(x, rate: int) -> float:
    """Ungated BS.1770 K-weighted loudness (LUFS) of a mono float signal (full scale = 1.0)."""
    import numpy as np
    from scipy.signal import lfilter

    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return -math.inf
    # stage 1: high shelf
    G, Q, fc = 3.999843853973347, 0.7071752369554196, 1681.9744509555319
    A = 10 ** (G / 40)
    w0 = 2 * math.pi * fc / rate
    alpha = math.sin(w0) / (2 * Q)
    cw = math.cos(w0)
    sa = 2 * math.sqrt(A) * alpha
    b = [A * ((A + 1) + (A - 1) * cw + sa), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sa)]
    a = [(A + 1) - (A - 1) * cw + sa, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sa]
    b = [v / a[0] for v in b]
    a = [v / a[0] for v in a]
    y = lfilter(b, a, x)
    # stage 2: RLB high-pass
    Q2, fc2 = 0.5003270373238773, 38.13547087613982
    K = math.tan(math.pi * fc2 / rate)
    a0 = 1 + K / Q2 + K * K
    a2 = [1.0, 2 * (K * K - 1) / a0, (1 - K / Q2 + K * K) / a0]
    y = lfilter([1.0, -2.0, 1.0], a2, y)
    ms = float(np.mean(y * y))
    if ms <= 0:
        return -math.inf
    return -0.691 + 10 * math.log10(ms)


def finish_clip(pcm: bytes, source_rate: int, spec: dict):
    """TTS pcm -> (int16 numpy array at spec rate, trimmed, faded, loudness-matched, peak-limited, lufs)
    or (None, reason)."""
    import numpy as np

    rate = int(spec["audio"]["rate"])
    vd = _load_voice_design()
    clip = np.frombuffer(vd.to_clip(pcm, int(source_rate), rate), dtype=np.int16).astype(np.float64) / 32768.0
    if clip.size < rate * 0.1:
        return None, "empty_audio"
    fade = max(1, int(rate * float(spec["audio"]["fade_ms"]) / 1000))
    fade = min(fade, clip.size // 2)
    ramp = np.linspace(0.0, 1.0, fade)
    clip[:fade] *= ramp
    clip[-fade:] *= ramp[::-1]
    dur = clip.size / rate
    if dur > float(spec["limits"]["max_dur_s"]):
        return None, f"too_long:{dur:.2f}s"
    target = float(spec["audio"]["lufs"])
    ceil = 10 ** (float(spec["audio"]["peak_dbfs"]) / 20)
    loud = k_weighted_loudness(clip, rate)
    if not math.isfinite(loud):
        return None, "silent"
    clip = clip * 10 ** ((target - loud) / 20)
    if np.max(np.abs(clip)) > ceil:
        thr = ceil * 0.7
        mag = np.abs(clip)
        over = mag > thr
        lim = thr + (ceil - thr) * np.tanh((mag[over] - thr) / (ceil - thr))
        clip[over] = np.sign(clip[over]) * lim
    loud2 = k_weighted_loudness(clip, rate)
    if abs(loud2 - target) > 1.0:
        return None, f"loudness:{loud2:.1f}"
    return (np.clip(clip * 32768.0, -32768, 32767).astype(np.int16), loud2, dur), None


# ── result and progress ───────────────────────────────────────────────────────


@dataclass
class BankResult:
    state: str
    key: str = ""
    dir: Optional[Path] = None
    manifest: dict = field(default_factory=dict)
    lines: list = field(default_factory=list)
    rejected: list = field(default_factory=list)
    calls: int = 0


class _Paused(Exception):
    pass


def _atomic_write(path: Path, data: str) -> None:
    tmp = path.with_name(path.name + f".{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(data)
    os.replace(tmp, path)


# ── the builder ───────────────────────────────────────────────────────────────


def build_bank(
    spec: dict,
    persona_text: str,
    voice: str,
    out_dir: str | os.PathLike,
    *,
    chat: Callable[..., str],
    brain: Optional[dict] = None,
    tts: Optional[Callable[..., bytes]] = None,
    stt: Optional[Callable[[bytes, int], str]] = None,
    deny_words: Iterable[str] = (),
    cut_list: Iterable[str] = (),
    gate: Optional[Callable[[], Optional[str]]] = None,
    sleep: Callable[[float], None] = time.sleep,
    on_progress: Optional[Callable[[dict], None]] = None,
    allow_cloud: Optional[bool] = None,
    tts_source_rate: int = 48000,
    force: bool = False,
    only: Optional[str] = None,
    max_wait_s: float = 3600.0,
    max_conn_retries: int = 3,
    dry_run: bool = False,
) -> BankResult:
    """Write, check and voice one bank. `chat(messages, *, temperature, top_p, seed) -> str`.
    `brain` is {"name","model","local": bool}; a non-local brain is refused unless
    `allow_cloud` (default: VOICE_LINE_BANK_ALLOW_CLOUD=1) and nothing is sent.
    `gate()` returns None or a reason to wait (turn in flight, outside the window, blackout).
    `only` regenerates one bucket key ("situation" or "situation|qualifier"): it never answers from the
    cache, replaces only that bucket's lines and audio, and carries every other bucket forward.
    `tts(text, voice, seed) -> pcm s16le at tts_source_rate`; `stt(pcm16_at_spec_rate, rate) -> text`."""
    spec = validate_spec(spec) if "_sha" not in spec else spec
    spec_sha = spec.get("_sha") or hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()
    key = bank_key(persona_text, voice, spec_sha)
    emit = on_progress or (lambda ev: None)
    brain = brain or {}
    if allow_cloud is None:
        allow_cloud = os.environ.get("VOICE_LINE_BANK_ALLOW_CLOUD", "") == "1"
    if brain.get("local") is not True and not allow_cloud:
        emit({"event": "state", "state": "waiting_local_brain"})
        return BankResult(state="waiting_local_brain", key=key)

    bank_dir = Path(out_dir) / key
    bank_path, job_path = bank_dir / "bank.json", bank_dir / "job.json"
    if bank_path.exists() and not force and not only:  # `only` is a regenerate request: never answered from the cache
        try:
            old = json.loads(bank_path.read_text())
        except ValueError:
            old = {}
        if old.get("state") == "done":
            emit({"event": "state", "state": "done", "cached": True})
            return BankResult("done", key, bank_dir, {k: v for k, v in old.items() if k not in ("lines", "rejected")},
                              old.get("lines", []), old.get("rejected", []))

    licence = persona_licenses_swearing(persona_text)
    deny = {w.strip().lower() for w in deny_words if w and w.strip() and not w.strip().startswith("#")}
    persona_caps = {w for w in re.findall(r"\b[A-Z][A-Za-z']*", persona_text) if w.lower() not in deny}
    cut_keys = frozenset(norm_key(t) for t in cut_list)
    salt = str(spec.get("salt") or "")
    limits = spec["limits"]
    buckets = enumerate_buckets(spec)  # every bucket: what the bank holds and what is saved
    work = [b for b in buckets if b.key == only or b.situation["id"] == only] if only else buckets  # what this run drafts and voices
    if only and not work:
        raise SpecError(f"--only {only!r} names no bucket of this spec")

    # resume: reuse kept lines from an unfinished bank with the same key
    kept: dict[str, list[dict]] = {b.key: [] for b in buckets}
    rejected: list[dict] = []
    if (only or not force) and bank_path.exists() and not dry_run:
        try:
            prev = json.loads(bank_path.read_text())
            for ln in prev.get("lines", []):
                k = f"{ln['situation']}|{ln.get('qualifier') or ''}"
                if k in kept:
                    kept[k].append(ln)
            rejected = list(prev.get("rejected", []))
        except (ValueError, KeyError):
            pass

    st = {"calls": 0, "consistency": "checked", "waited": 0.0}
    contexts = {
        b.situation["id"]: CheckContext(limits, b.situation, deny, persona_caps, licence, salt, cut_keys) for b in buckets
    }
    next_n: dict[str, int] = {b.key: len(kept[b.key]) for b in buckets}
    stale_audio: list[Path] = []
    if only:  # regenerate: replace only the named buckets' lines; every other bucket is carried forward as is
        for b in work:
            for ln in kept[b.key]:
                if ln.get("audio"):
                    stale_audio.append(bank_dir / ln["audio"])
            next_n[b.key] = len(kept[b.key])  # new ids continue after the replaced ones
            kept[b.key] = []
    kept_keys: dict[str, list[str]] = {}
    for b in buckets:
        kept_keys.setdefault(b.situation["id"], []).extend(norm_key(l["text"]) for l in kept[b.key])
    seed_counter = [int(hashlib.sha256(key.encode()).hexdigest()[:6], 16)]

    def save(state: str) -> None:
        if dry_run:
            return
        bank_dir.mkdir(parents=True, exist_ok=True)
        flat = [l for b in buckets for l in kept[b.key]]
        manifest = _manifest(spec, key, persona_text, voice, brain, state, st["consistency"], flat, buckets, kept, rejected, st["calls"])
        _atomic_write(bank_path, json.dumps({**manifest, "lines": flat, "rejected": rejected}, indent=1))
        _atomic_write(job_path, json.dumps({"state": state, "calls": st["calls"], "updated": _now_iso(),
                                            "done_buckets": [b.key for b in buckets if len(kept[b.key]) >= b.count]}, indent=1))

    def wait_for_gate() -> None:
        while gate is not None:
            reason = gate()
            if reason is None:
                return
            if st["waited"] >= max_wait_s:
                raise _Paused(reason)
            emit({"event": "waiting", "reason": reason})
            sleep(5.0)
            st["waited"] += 5.0

    def call(messages: list[dict], temperature: float, top_p: Optional[float]) -> str:
        conn_fails = 0
        while True:
            wait_for_gate()
            seed_counter[0] += 1
            st["calls"] += 1
            try:
                return chat(messages, temperature=temperature, top_p=top_p, seed=seed_counter[0])
            except (ConnectionError, TimeoutError, OSError) as exc:
                conn_fails += 1
                emit({"event": "connection_error", "error": type(exc).__name__})
                if conn_fails > max_conn_retries:
                    raise _Paused("connection") from exc
                sleep(CONN_PAUSE_S)

    def reject(b: Bucket, text, fails: list[str]) -> None:
        rejected.append({"situation": b.situation["id"], "qualifier": b.qualifier, "text": text, "failed": fails})

    def fill(b: Bucket, extra_calls: int) -> None:
        """Draft until the bucket reaches its count or the calls run out."""
        ctx = contexts[b.situation["id"]]
        sit_id = b.situation["id"]
        for attempt in range(extra_calls + 1):
            need = b.count - len(kept[b.key])
            if need <= 0:
                return
            ask = max(4, 2 * need)
            avoid = [l["text"] for l in kept[b.key]]
            msgs = [
                {"role": "system", "content": persona_text},
                {"role": "user", "content": build_user_prompt(spec, b, licence, ask, avoid)},
            ]
            try:
                raw = call(msgs, 0.9, 0.95)
                cands = parse_answer(raw)
            except AnswerError as exc:
                emit({"event": "bad_answer", "bucket": b.key, "error": str(exc)})
                continue
            call_seed = seed_counter[0]
            for c in cands:
                if len(kept[b.key]) >= b.count:
                    break
                if not isinstance(c, str):
                    continue
                text = normalise_line(c)
                fails = check_line(text, ctx, b.voiced)
                if not fails and is_duplicate(text, kept_keys.get(sit_id, [])):
                    fails = ["C7.duplicate"]
                if fails:
                    reject(b, text, fails)
                    continue
                n = next_n[b.key]
                next_n[b.key] += 1
                kept[b.key].append({
                    "id": f"e{b.event_idx}-q{b.qual_idx}-{n:03d}", "situation": sit_id, "qualifier": b.qualifier,
                    "text": text, "voiced": b.voiced, "checks": {"C1-C7": "pass"}, "seed": call_seed,
                    "audio": None, "dur_s": None, "lufs": None, "stt": None, "status": "candidate",
                })
                kept_keys.setdefault(sit_id, []).append(norm_key(text))
            if b.voiced:
                _enforce_mean(b, kept[b.key], kept_keys, limits, reject)
        # state of this bucket is read from the kept count by the caller

    def run_consistency(lines: list[dict]) -> None:
        if not lines:
            return
        msgs = [
            {"role": "system", "content": persona_text},
            {"role": "user", "content": build_consistency_prompt([l["text"] for l in lines])},
        ]
        try:
            nums = parse_answer(call(msgs, 0.0, None))
        except AnswerError:
            st["consistency"] = "unchecked"
            return
        drop = {n for n in nums if isinstance(n, int) and not isinstance(n, bool) and 0 <= n < len(lines)}
        for i in sorted(drop):
            ln = lines[i]
            ln["_drop"] = True
            rejected.append({"situation": ln["situation"], "qualifier": ln["qualifier"], "text": ln["text"], "failed": ["C8.in_character"]})
        for b in buckets:
            kept[b.key] = [l for l in kept[b.key] if not l.get("_drop")]
        for ln in lines:
            ln.pop("_drop", None)
        for ln in lines:
            ln["checks"]["C8"] = "pass"
        # note: dropped line dicts keep their flag popped above only for survivors

    try:
        todo = [b for b in work if len(kept[b.key]) < b.count]
        emit({"event": "start", "buckets": len(buckets), "todo": len(todo)})
        save("running")
        for f in stale_audio:  # only the replaced buckets' audio, only after bank.json stopped naming it
            f.unlink(missing_ok=True)
        for b in todo:
            fill(b, 2)
            emit({"event": "bucket_done", "bucket": b.key, "kept": len(kept[b.key]), "count": b.count})
            save("running")
        # C8: one pass over lines not yet checked
        unchecked = [l for b in work for l in kept[b.key] if "C8" not in l["checks"]]
        if unchecked:
            run_consistency(unchecked)
            # buckets short after C8 get one more round (their new lines pass C8 too)
            for b in work:
                if len(kept[b.key]) < b.count:
                    before = {l["id"] for l in kept[b.key]}
                    fill(b, 1)
                    run_consistency([l for l in kept[b.key] if l["id"] not in before])
            save("running")
        # voice
        if tts is not None and not dry_run:
            bank_dir.mkdir(parents=True, exist_ok=True)
            (bank_dir / "audio").mkdir(exist_ok=True)
        if tts is not None:
            reasked: set[str] = set()
            for round_no in range(2):
                dropped_buckets: list[Bucket] = []
                for b in work:
                    if not b.voiced:
                        continue
                    for ln in list(kept[b.key]):
                        if ln.get("audio"):
                            continue
                        wait_for_gate()
                        ok = _voice_line(ln, spec, voice, tts, stt, tts_source_rate, bank_dir, dry_run, reject_voice=lambda why, ln=ln, b=b: reject(b, ln["text"], [why]))
                        if not ok:
                            kept[b.key].remove(ln)
                            if b.key not in dropped_buckets:
                                dropped_buckets.append(b)
                    save("running")
                if round_no == 1 or not dropped_buckets:
                    break
                for b in dropped_buckets:
                    if b.key in reasked:
                        continue
                    reasked.add(b.key)
                    before = {l["id"] for l in kept[b.key]}
                    fill(b, 0)
                    run_consistency([l for l in kept[b.key] if l["id"] not in before])
    except _Paused as exc:
        emit({"event": "state", "state": "paused", "reason": str(exc)})
        save("paused")
        return _result("paused", key, bank_dir, buckets, kept, rejected, st, spec, persona_text, voice, brain, dry_run)

    short = [b for b in buckets if len(kept[b.key]) < b.count]
    state = "short" if short else "done"
    if not any(kept[b.key] for b in buckets):
        state = "failed"
    save(state)
    emit({"event": "state", "state": state, "short": [b.key for b in short]})
    if state in ("done", "short") and not dry_run:
        prune_banks(Path(out_dir), KEEP_BANKS_PER_MATCH)
    return _result(state, key, bank_dir, buckets, kept, rejected, st, spec, persona_text, voice, brain, dry_run)


def _enforce_mean(b: Bucket, lines: list[dict], kept_keys: dict, limits: dict, reject) -> None:
    """C2: a voiced bucket's mean syllables must stay under the limit; drop the longest first."""
    cap = float(limits.get("mean_syllables", 6))
    while lines and sum(count_syllables(l["text"]) for l in lines) / len(lines) > cap:
        worst = max(range(len(lines)), key=lambda i: (count_syllables(lines[i]["text"]), i))
        gone = lines.pop(worst)
        k = norm_key(gone["text"])
        ks = kept_keys.get(b.situation["id"], [])
        if k in ks:
            ks.remove(k)
        reject(b, gone["text"], ["C2.bucket_mean"])


def _voice_line(ln: dict, spec: dict, voice: str, tts, stt, source_rate: int, bank_dir: Path, dry_run: bool, reject_voice) -> bool:
    """Up to MAX_TAKES renders; the first that passes duration, loudness and the words check wins."""
    rate = int(spec["audio"]["rate"])
    last = "no_take"
    for take in range(MAX_TAKES):
        try:
            pcm = tts(ln["text"], voice, take)
        except (OSError, RuntimeError, ValueError) as exc:
            last = f"tts_error:{type(exc).__name__}"
            continue
        res, why = finish_clip(pcm, source_rate, spec)
        if res is None:
            last = why
            continue
        samples, lufs, dur = res
        verdict = "unchecked"
        if stt is not None:
            try:
                heard = stt(samples.tobytes(), rate)
            except (OSError, RuntimeError, ValueError):
                heard = None
            if heard is None or norm_key(heard) != norm_key(ln["text"]):
                last = "stt_mismatch"
                continue
            verdict = "exact"
        ln.update({"audio": f"audio/{ln['id']}.pcm", "dur_s": round(dur, 3), "lufs": round(lufs, 2), "stt": verdict, "take": take})
        if not dry_run:
            (bank_dir / ln["audio"]).write_bytes(samples.tobytes())
        return True
    ln["stt"] = "mismatch" if last == "stt_mismatch" else ln.get("stt")
    reject_voice(f"V.{last}")
    return False


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _manifest(spec, key, persona_text, voice, brain, state, consistency, flat, buckets, kept, rejected, calls) -> dict:
    return {
        "format": BANK_FORMAT,
        "key": key,
        "spec": {"name": spec["name"], "sha": spec.get("_sha", "")},
        "match": next((m for m in spec["match"] if m in persona_text.lower()), None),
        "persona_sha": hashlib.sha256(persona_text.encode()).hexdigest(),
        "voice": voice,
        "brain": {"name": brain.get("name"), "model": brain.get("model"), "local": brain.get("local") is True},
        "created": _now_iso(),
        "state": state,
        "consistency": consistency,
        "versions": {"line_bank": MODULE_VERSION, "bank_format": BANK_FORMAT, "spec_format": SPEC_FORMAT,
                     "checks": CHECKS_VERSION, "python": ".".join(map(str, sys.version_info[:3]))},
        "counts": {"lines": len(flat), "voiced": sum(1 for l in flat if l.get("audio")), "rejected": len(rejected), "calls": calls},
        "buckets": [{"situation": b.situation["id"], "qualifier": b.qualifier, "count": b.count, "kept": len(kept[b.key]),
                     "state": "ok" if len(kept[b.key]) >= b.count else "short"} for b in buckets],
    }


def _result(state, key, bank_dir, buckets, kept, rejected, st, spec, persona_text, voice, brain, dry_run) -> BankResult:
    flat = [l for b in buckets for l in kept[b.key]]
    man = _manifest(spec, key, persona_text, voice, brain, state, st["consistency"], flat, buckets, kept, rejected, st["calls"])
    return BankResult(state, key, None if dry_run else bank_dir, man, flat, rejected, st["calls"])


def prune_banks(out_dir: Path, keep: int = KEEP_BANKS_PER_MATCH) -> list[str]:
    """Keep the newest `keep` banks per match keyword; delete the rest (they can be regenerated)."""
    groups: dict[str, list[tuple[str, Path]]] = {}
    for m in out_dir.glob("*/bank.json"):
        try:
            data = json.loads(m.read_text())
        except ValueError:
            continue
        groups.setdefault(f"{data.get('spec', {}).get('name')}|{data.get('match')}", []).append((data.get("created", ""), m.parent))
    removed = []
    for items in groups.values():
        items.sort(key=lambda t: (t[0], t[1].stat().st_mtime), reverse=True)
        for _, d in items[keep:]:
            shutil.rmtree(d, ignore_errors=True)
            removed.append(d.name)
    return removed


# ── the debounced trigger ─────────────────────────────────────────────────────


def spec_matches(spec: dict, persona_text: str) -> bool:
    low = persona_text.lower()
    return any(k in low for k in spec["match"])


class BankScheduler:
    """Debounce: a persona or voice change (re)arms one job per persona key; it runs `delay_s`
    after the LAST change. The caller's loop calls tick(); `runner(spec, persona_text, voice, key)`
    does the work (usually a thread running build_bank). No spec match = no job."""

    def __init__(self, runner: Callable[[dict, str, str, str], object], specs: Iterable[dict],
                 delay_s: float = DEFAULT_DELAY_S, clock: Callable[[], float] = time.monotonic):
        self.runner = runner
        self.specs = list(specs)
        self.delay_s = float(delay_s)
        self.clock = clock
        self._pending: dict[str, tuple[float, str, str]] = {}
        self._lock = threading.Lock()

    def schedule(self, persona_key: str, persona_text: str, voice: str) -> bool:
        if not any(spec_matches(s, persona_text) for s in self.specs):
            with self._lock:
                self._pending.pop(persona_key, None)
            return False
        with self._lock:
            self._pending[persona_key] = (self.clock() + self.delay_s, persona_text, voice)
        return True

    def cancel(self, persona_key: Optional[str] = None) -> None:
        with self._lock:
            if persona_key is None:
                self._pending.clear()
            else:
                self._pending.pop(persona_key, None)

    def pending(self) -> list[str]:
        with self._lock:
            return sorted(self._pending)

    def tick(self) -> int:
        """Start every job that is due; returns how many were started."""
        now = self.clock()
        with self._lock:
            due = [(k, v) for k, v in self._pending.items() if v[0] <= now]
            for k, _ in due:
                del self._pending[k]
        started = 0
        for key, (_, text, voice) in due:
            for spec in self.specs:
                if spec_matches(spec, text):
                    self.runner(spec, text, voice, key)
                    started += 1
        return started


_DEFAULT: Optional[BankScheduler] = None


def specs_from_env(env: Optional[dict] = None) -> list[dict]:
    env = os.environ if env is None else env
    raw = (env.get("VOICE_LINE_BANK_SPECS") or "").strip()
    return [load_spec(p) for p in raw.split(":") if p.strip()]


def default_scheduler(runner: Optional[Callable] = None, specs: Optional[Iterable[dict]] = None,
                      delay_s: float = DEFAULT_DELAY_S) -> Optional[BankScheduler]:
    """The process-wide scheduler; None while VOICE_LINE_BANK_SPECS is unset (feature off)."""
    global _DEFAULT
    if _DEFAULT is None:
        loaded = list(specs) if specs is not None else specs_from_env()
        if not loaded or runner is None:
            return None
        _DEFAULT = BankScheduler(runner, loaded, delay_s)
    return _DEFAULT


def schedule_bank(persona_key: str, persona_text: str, voice: str, *, spec_paths: Optional[Iterable[str]] = None,
                  runner: Optional[Callable] = None, scheduler: Optional[BankScheduler] = None) -> bool:
    """Call on a persona or voice change. True when a job is now armed (debounced), False when
    the feature is off or no spec's `match` keyword occurs in the persona text."""
    sched = scheduler
    if sched is None:
        if spec_paths is not None:
            sched = default_scheduler(runner, [load_spec(p) for p in spec_paths])
        else:
            sched = default_scheduler(runner)
    if sched is None:
        return False
    return sched.schedule(persona_key, persona_text, voice)


# ── HTTP adapters (stdlib; the CLI and the service use the same ones) ─────────


def _v1(base: str) -> str:
    base = base.rstrip("/")
    return base if base.endswith("/v1") else base + "/v1"


def http_chat(base_url: str, model: str, api_key: Optional[str] = None, timeout: float = 120.0) -> Callable[..., str]:
    url = _v1(base_url) + "/chat/completions"

    def chat(messages, *, temperature=0.9, top_p=None, seed=None) -> str:
        body = {"model": model, "messages": messages, "temperature": temperature}
        if top_p is not None:
            body["top_p"] = top_p
        if seed is not None:
            body["seed"] = int(seed)
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (operator-supplied URL)
            data = json.loads(r.read())
        return data["choices"][0]["message"]["content"] or ""

    return chat


def http_tts(base_url: str, model: str, timeout: float = 90.0, priority: str = "batch") -> Callable[..., bytes]:
    """The same route render_fillers uses: POST /v1/audio/speech, raw pcm, at batch priority."""
    url = base_url.rstrip("/") + "/v1/audio/speech"

    def render(text: str, voice: str, seed: int = 0) -> bytes:
        body = json.dumps({"model": model, "input": text, "voice": voice, "response_format": "pcm"}).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", "X-Voicebox-Priority": priority}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
            return r.read()

    return render


def http_stt(base_url: str, model: str = "whisper-1", timeout: float = 60.0) -> Callable[[bytes, int], str]:
    """OpenAI-style /v1/audio/transcriptions (what remote_transcription_stt_handler talks to)."""
    url = base_url.rstrip("/") + "/v1/audio/transcriptions"

    def transcribe(pcm: bytes, rate: int) -> str:
        import io

        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(pcm)
        boundary = uuid.uuid4().hex
        parts = [
            f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{model}\r\n'.encode(),
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="clip.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode()
            + buf.getvalue() + b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
        req = urllib.request.Request(url, data=b"".join(parts), headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
            return json.loads(r.read()).get("text", "")

    return transcribe


# ── stubs for dry runs and tests ──────────────────────────────────────────────

_STUB_POOL = (
    "Hm, again?", "Oh, hello there.", "That was rude.", "Easy now.", "I felt that.", "Well, well.", "Not funny.",
    "Hey, careful.", "Do go on.", "Remarkable.", "How curious.", "Ah, finally.", "Please, no.", "Still here.",
    "Mind the spout.", "Steam, anyone?", "Such drama.", "I am busy.", "Quite so.", "Lovely day.", "Whoa, there.",
    "Pour me out.", "Brewing here.", "Cheerio then.", "Right, right.", "Is that all?", "Gently, please.", "Tea time yet?",
    "Do not shake.", "That tickles.", "Fine, fine.", "Oh, my lid.", "Back so soon?", "Count me out.", "Warm enough.",
    "Why, thank you.", "Stay a while.", "Not today.", "Hush a moment.", "Let it steep.",
)


def stub_chat(messages, *, temperature=0.9, top_p=None, seed=None) -> str:
    """Deterministic stand-in for a brain: clean, distinct lines; empty list for the in-character pass."""
    user = messages[-1]["content"]
    if user.rstrip().endswith("this character would not say."):
        return "[]"
    m = re.search(r"Write (\d+) different", user)
    n = int(m.group(1)) if m else 4
    avoid = set(json.loads(a) if (a := re.search(r"Not these: (\[.*?\])\.", user)) else [])
    start = int(hashlib.sha256(user.split("Not these:")[0].encode()).hexdigest()[:6], 16) % len(_STUB_POOL)
    out = []
    i = 0
    while len(out) < n and i < len(_STUB_POOL):
        t = _STUB_POOL[(start + i) % len(_STUB_POOL)]
        i += 1
        if t not in avoid:
            out.append(t)
    return json.dumps(out)


class StubVoice:
    """Stub TTS + STT pair: a tone whose length follows the text; the 'transcript' is the text rendered."""

    def __init__(self, source_rate: int = 24000):
        self.source_rate = source_rate
        self._rendered: list[str] = []

    def tts(self, text: str, voice: str, seed: int = 0) -> bytes:
        import numpy as np

        dur = min(1.4, 0.25 + 0.05 * len(text))
        t = np.arange(int(dur * self.source_rate))
        env = np.minimum(1.0, np.minimum(t, t[::-1]) / (0.02 * self.source_rate))
        x = (9000 * env * np.sin(2 * np.pi * 220 * t / self.source_rate)).astype(np.int16)
        pcm = np.concatenate([np.zeros(int(0.1 * self.source_rate), np.int16), x, np.zeros(int(0.1 * self.source_rate), np.int16)]).tobytes()
        self._last = text
        self._rendered.append(text)
        return pcm

    def stt(self, pcm: bytes, rate: int) -> str:
        return getattr(self, "_last", "")
