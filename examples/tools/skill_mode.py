"""Voice tool drop-in: turn a folder of markdown "skill" guides into voice modes.

VOICE_SKILLS_DIR points at a directory of `<name>/SKILL.md` (or `<name>.md`). Each guide may start
with a YAML-ish frontmatter block (`name:`, `description:`, `triggers: ["phrase", ...]`,
`requires_tools: [...]`). Spoken voice-mode requests are selected by the server's explicit intent
allowlist; guide triggers and descriptions do not select a mode.

`run(request)` resolves an explicit mode id (or accepts `skill=` from a dispatcher) and returns the
guide text plus an instruction to answer in that style, spoken aloud. Chat-platform parts of a guide
(GIF or Telegram/Signal formatting) are cut. A guide is never cut mid-way: over VOICE_SKILLS_MAX_CHARS
(default 12000) only its "Examples" section is dropped. Also appended, in this order:
  - every other `*.md` beside SKILL.md in the skill folder (its own "# " heading is kept, else the
    file name becomes the heading);
  - `<VOICE_SKILL_EXTRAS>/<id>.md` when present (private additions; default `skill_extras/` beside this file);
  - a "RECENT - DO NOT REPEAT" list for the same skill and target (state in VOICE_SKILLS_STATE,
    default `state/` beside this file; the last 10 entries per target). A drop-in cannot see what the
    model said, so by default an entry is only the fact that the target was asked for before;
    `record_output(skill, request, text)` attaches the reply text (cut to 300 characters) when a caller can supply it;
    the server does for a mode it started itself.
Optional private files beside `<id>.md`: `<id>.pre.md` goes before the guide, `<id>.last.md` last (before the
request; both may use `{request}`), `<id>.sub.json` = [[regex, replacement], ...] applied to the guide.
Skills that need tools a voice session does not have (`requires_tools` other than web_search,
fetch_url, calculator) are not listed. A skill whose tools are all of those three is "search-backed":
the question is searched on the web in the same turn and the results ride with the guide.
VOICE_SKILLS_NO_RECENT (comma list of mode ids, default empty) keeps the RECENT list off those modes (fact
modes, where an earlier answer must not steer a repeat question); they still record what was said.
VOICE_SKILLS_RECENT_ANY_TARGET (comma list of mode ids, default empty) makes those modes' RECENT list span every
target of the mode, newest 5 by time (for a mode where the target means nothing, such as jokes); NO_RECENT wins.
VOICE_SKILLS_SKIP (comma list) and a `"skip": [...]` list in the intents file remove modes that make
no sense by voice.

VOICE_SKILLS_PRIVATE_DIR is an optional second skills folder with the same layout (private guides that
must not live in the shared tree). When both folders hold the same skill id the private one wins. Unset =
only VOICE_SKILLS_DIR, exactly as before.

A skill can have a retrieval bank, `<VOICE_SKILL_EXTRAS>/<id>.bank.jsonl`, one JSON object per line:
`{"id", "text", "styles": [...], "form": <name or null>, "credit": <name or null>}`. At run time the
request is read for style words and for a name that appears in the bank's `form`/`credit` fields, a
filter picks candidates, ids shown in the last 30 days for that skill are left out, three are chosen at
random (topped up from looser filters when the filter leaves fewer) and appended under a "JOKE BANK"
header; their ids are recorded in the state file. The header says either to RETELL one of them or, when
the request names a topic no bank joke covers or by chance (VOICE_SKILL_BANK_RIFF, 0-1, default 0.5), to
write a NEW joke in the same manner (RIFF). "clean" or "kid" in the request excludes the `dirty`
and `dark` styles; otherwise nothing is excluded. Bad lines in a bank file are skipped.

Unset VOICE_SKILLS_DIR and VOICE_SKILLS_PRIVATE_DIR (or empty folders) = the tool is not offered.

The drop-in dispatcher passes one string argument, so the skill choice rides inside `request`
(name first, or a trigger phrase). `run` also accepts `skill=` for a dispatcher that forwards it.
"""
from __future__ import annotations

import json
import logging
import os
import random
import re
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

_DIR = os.environ.get("VOICE_SKILLS_DIR", "").strip()
_PRIVATE_DIR = os.environ.get("VOICE_SKILLS_PRIVATE_DIR", "").strip()
_HERE = Path(__file__).resolve().parent


def _int_env(name, default):
    try:
        return max(1, int(os.environ.get(name, "").strip() or default))
    except ValueError:
        return default


_MAX_CHARS = _int_env("VOICE_SKILLS_MAX_CHARS", 12000)
_SEARCH_TOOLS = frozenset({"web_search", "fetch_url", "calculator"})
_RECENT_KEEP = 10
_RECENT_TARGETS = 40
_RECENT_TEXT_CHARS = 300
_RECENT_SHOWN = 5  # texts listed in the block; 10 entries are kept
_SEARCH_HITS = 5
_SEARCH_TIMEOUT_S = 8
_STATE_LOCK = threading.Lock()
_BANK_SHOWN = 3
_BANK_WINDOW_S = 30 * 86400
_BANK_STATE_KEY = "_bank"  # no skill id can start with "_", so it never collides with a skill's recent list
_rng = random.Random()

# Only text clearly about chat-platform formatting or sending media: a platform name, a tool/service
# name, or an act of sending/posting/attaching a GIF or sticker. A bare "signal" or "sticker" stays.
_PLATFORM_RE = re.compile(
    r"\b(telegram|discord|slack|whatsapp|giphy|gif_search)\b"
    r"|\bsignal (?:auto[- ]?preview|link|message|chat|group)s?\b"
    r"|\b(?:send|sends|sending|post|posts|posting|paste|pasting|attach|attaching|reply with|use|using|call|pick)\b[^.\n]{0,40}\b(?:gifs?|stickers?)\b"
    r"|\b(?:gifs?|stickers?)\b[^.\n]{0,30}\b(?:url|link|preview|reaction)\b"
    r"|^#{1,6} .*\b(?:gifs?|stickers?)\b",
    re.I | re.M,
)
_INSTRUCTION = (
    "Answer the user's request in that style, spoken aloud, in your own persona's voice: plain "
    "sentences with no markdown symbols, headings or emoji; say any steps as first, second, third "
    "instead of bullets. Follow the guide's required parts, limits and length; do not read the "
    "guide's headings or notes out loud."
)
_SEARCH_INSTRUCTION = (
    "Base the verdict only from the SEARCH RESULTS above and do not call web_search or any other "
    "tool. Name a source only from the numbered SOURCES list above, by its site name, never by its number; never invent one. If the question "
    "is a matter of definition, taste or opinion (for example \"is a hot dog a sandwich\"), say exactly "
    "\u00abThat's opinion, there's no clean answer.\u00bb and stop. If the results don't settle it, say "
    "\u00abI couldn't find a clean answer.\u00bb"
)
OPINION_REPLY = "That's opinion, there's no clean answer. Give me a fact to check and I'll settle it."
_OPINION_WORDS = re.compile(
    r"\b(?:best(?!-)|better|worse|worst|favou?rite|overrated|underrated|should\s+i|worth\s+it|good|bad|"
    r"greatest|goat|prettier|cooler)\b", re.I)
_OPINION_OR = re.compile(r"(?:(?:which|what)(?:'s| is)?\s+(?:one\s+)?)?(?P<a>[^\d]+?)\s+or\s+(?P<b>[^\d]+?)", re.I)


def _is_opinion(question):
    """A taste or value question has no source to find: decided here, before any search."""
    q = " ".join(question.replace("\u2019", "'").split()).rstrip("?.! ")
    if _OPINION_WORDS.search(q) or re.search(r"\b(?:would\s+you\s+rather|prefer)\b", q, re.I):
        return True
    m = _OPINION_OR.fullmatch(q)
    return bool(m and len(m.group("a").split()) <= 3 and len(m.group("b").split()) <= 3)

# The server cuts a tool result to RESULT_CHARS (600 unless the module sets it) and runs it under
# TIMEOUT_S, so both must fit a whole guide with its sibling files and one web search.
RESULT_CHARS = 60000
TIMEOUT_S = 12.0
ARG_KEY = "request"
ARG_LABEL = "the request, starting with the skill name"
TOOL_LABEL = "voice mode"
REQUIRED = True


def _split_frontmatter(text):
    """(dict of simple top-level keys, body). Comment lines and nested YAML are ignored."""
    meta = {}
    if text.startswith("---"):
        m = re.match(r"---\s*\n(.*?)\n---\s*\n?", text, re.S)
        if m:
            for line in m.group(1).splitlines():
                km = re.match(r"^([A-Za-z_][\w-]*):\s*(.*)$", line)
                if km:
                    meta[km.group(1)] = km.group(2).strip()
            text = text[m.end():]
    return meta, text


def _list_value(raw):
    raw = (raw or "").strip()
    if not raw.startswith("["):
        return []
    try:
        val = json.loads(raw)
    except ValueError:
        val = [p.strip().strip("'\"") for p in raw.strip("[]").split(",")]
    return [str(x).strip() for x in val if str(x).strip()]


def _unquote(s):
    return (s or "").strip().strip("'\"")


def _intents_path():
    raw = os.environ.get("VOICE_SKILL_INTENTS", "").strip()
    if raw:
        return Path(raw).expanduser()
    if _DIR or _PRIVATE_DIR:
        return Path(_DIR or _PRIVATE_DIR).expanduser().parent / "skill_intents.json"
    return None


def _read_intents():
    """(entries, skip ids) from the intents file; unreadable file = nothing."""
    path = _intents_path()
    try:
        raw = json.loads(path.read_text(encoding="utf-8")) if path else {}
    except (OSError, ValueError):
        return [], []
    entries = raw.get("skills", raw.get("intents", [])) if isinstance(raw, dict) else raw
    skip = raw.get("skip", []) if isinstance(raw, dict) else []
    entries = [e for e in entries if isinstance(e, dict)] if isinstance(entries, list) else []
    return entries, [str(x).strip().casefold() for x in skip] if isinstance(skip, list) else []


def _skip_set():
    env = [x.strip().casefold() for x in re.split(r"[,\s]+", os.environ.get("VOICE_SKILLS_SKIP", "")) if x.strip()]
    return set(env) | set(_read_intents()[1])


def _siblings(folder):
    """Other markdown files beside SKILL.md, platform parts cut, each under its own heading."""
    out = []
    for path in sorted(folder.glob("*.md")):
        if path.name == "SKILL.md" or path.name.startswith(("_", ".")):
            continue
        try:
            text = _strip_platform(path.read_text(encoding="utf-8")).strip()
        except OSError:
            continue
        if text:
            out.append(_with_heading(text, path.stem))
    return out


def _with_heading(text, stem):
    if re.match(r"#\s", text.lstrip()):
        return text.strip()
    return "# %s\n\n%s" % (re.sub(r"[-_]+", " ", stem).upper(), text.strip())


def _extras_dir():
    base = os.environ.get("VOICE_SKILL_EXTRAS", "").strip()
    return Path(base).expanduser() if base else _HERE / "skill_extras"


def _extra_text(skill_id, suffix=""):
    try:
        return (_extras_dir() / (skill_id + suffix + ".md")).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _extras(skill_id):
    text = _extra_text(skill_id)
    return _with_heading(text, skill_id) if text else ""


def _subs(skill_id, text):
    """Optional `<id>.sub.json`: [[regex, replacement], ...] applied to the sent copy of the guide."""
    try:
        pairs = json.loads((_extras_dir() / (skill_id + ".sub.json")).read_text(encoding="utf-8"))
        for pattern, repl in pairs:
            text = re.sub(pattern, repl, text, flags=re.M)
    except (OSError, ValueError, TypeError, re.error):
        pass
    return text


def _load_dir(root):
    skills = {}
    base = Path(root)
    if not base.is_dir():
        return skills
    skip = _skip_set()
    for entry in sorted(base.iterdir()):
        if entry.name.startswith(("_", ".")):
            continue
        if entry.is_dir():
            path = entry / "SKILL.md"
            stem = entry.name
        elif entry.suffix == ".md":
            path, stem = entry, entry.stem
        else:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        meta, body = _split_frontmatter(text)
        name = _unquote(meta.get("name")) or stem
        if stem.casefold() in skip or name.casefold() in skip:
            continue  # no sense by voice (the owner's skip list)
        needs = set(_list_value(meta.get("requires_tools")))
        if needs - _SEARCH_TOOLS:
            continue  # needs tools a voice session does not offer
        skills[name] = {
            "id": stem,
            "body": body,
            "search": bool(needs),
            "siblings": _siblings(entry) if entry.is_dir() else [],
        }
    return skills



def _definition():
    if not _SKILLS:
        return None
    lines = []
    for skill in _SKILLS.values():
        lines.append("- " + skill["id"])
    return {
        "type": "function",
        "name": "skill_mode",
        "description": (
            "Use only for a voice mode explicitly selected by the server's voice intent allowlist. "
            "Pass the mode name followed by the user's request, using the mode names listed here. Skills:\n" + "\n".join(lines)
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "request": {
                    "type": "string",
                    "description": "Mode name followed by the user's request in their words.",
                }
            },
            "required": ["request"],
        },
    }




def _strip_platform(body):
    """Drop sections headed with a chat-platform word, then paragraphs that name one."""
    parts = re.split(r"(?m)^(?=#{1,6} )", body)
    kept = [p for p in parts if not (p.startswith("#") and _PLATFORM_RE.search(p.splitlines()[0]))]
    out = []
    for para in re.split(r"\n\s*\n", "".join(kept)):
        if not _PLATFORM_RE.search(para):
            out.append(para)
        elif re.match(r"\s*([-*]|\d+[.)]) ", para):
            # a list: drop only the items that name a platform (item = bullet line + indented continuation)
            items = re.split(r"(?m)^(?=\s*(?:[-*]|\d+[.)]) )", para)
            items = [i for i in items if not _PLATFORM_RE.search(i)]
            if "".join(items).strip():
                out.append("".join(items).rstrip())
    return "\n\n".join(out).strip()


def _cap(body):
    """Over the cap only the Examples section goes: never Shape, On the table or Off the table."""
    if len(body) <= _MAX_CHARS:
        return body
    parts = re.split(r"(?m)^(?=## )", body)
    no_examples = "".join(p for p in parts if not re.match(r"## +examples?\b", p, re.I)).strip()
    return no_examples or body


# ---- recent list ----------------------------------------------------------

def _state_file():
    base = os.environ.get("VOICE_SKILLS_STATE", "").strip()
    return (Path(base).expanduser() if base else _HERE / "state") / "recent.json"


def _read_state():
    try:
        data = json.loads(_state_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_state(data):
    path = _state_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".recent-")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        os.replace(tmp, path)
    except OSError as exc:
        logger.warning("skill_mode: could not save the recent list: %r", exc)


_FILLER = {"please", "hey", "ok", "okay", "can", "you", "could", "let's", "the"}


def _aliases(skill_id):
    names = [skill_id]
    for entry in _read_intents()[0]:
        if str(entry.get("id", entry.get("skill", ""))).casefold() == skill_id.casefold():
            names += [str(n) for n in entry.get("names", []) if str(n).strip()]
    return [n.casefold() for n in names]


def _target(skill_id, request):
    """Normalised words after the mode name: 'roast my car' and 'please roast my car' share a target."""
    tokens = re.findall(r"[\w']+", (request or "").casefold())
    for alias in sorted(_aliases(skill_id), key=len, reverse=True):
        words = re.findall(r"[\w']+", alias)
        for i in range(min(8, len(tokens))):
            if words and tokens[i:i + len(words)] == words:
                tokens = tokens[i + len(words):]
                break
        else:
            continue
        break
    while tokens and tokens[0] in _FILLER:
        tokens = tokens[1:]
    return " ".join(tokens) or "(none)"


def _remember(skill_id, request, text=None):
    """Add an entry for (skill, target); with text, attach it to the newest entry that has none."""
    key = _target(skill_id, request)
    with _STATE_LOCK:
        data = _read_state()
        per_skill = data.setdefault(skill_id, {})
        if not isinstance(per_skill, dict):
            per_skill = data[skill_id] = {}
        entries = per_skill.get(key)
        if not isinstance(entries, list):
            entries = per_skill[key] = []
        if text is not None and entries and isinstance(entries[-1], dict) and entries[-1].get("text") is None:
            entries[-1]["text"] = str(text)
        else:
            entries.append({"t": time.time(), "text": None if text is None else str(text)})
        del entries[:-_RECENT_KEEP]
        if len(per_skill) > _RECENT_TARGETS:
            ranked = sorted(per_skill, key=lambda k: max((e.get("t", 0) for e in per_skill[k] if isinstance(e, dict)), default=0))
            for old in ranked[:len(per_skill) - _RECENT_TARGETS]:
                per_skill.pop(old, None)
        _write_state(data)


# What the affect layer puts in a reply: a leading "[affect: ...]" marker and bare "[laugh]"-style sound tags
# (same shapes as voice_affect.py's marker and tag names). Neither is something the user heard as words.
_AFFECT_MARKER_RE = re.compile(r"\[\s*affect\s*:[^\]\n]{0,200}\]\s*", re.I)
_SOUND_TAG_RE = re.compile(r"\[[A-Za-z][A-Za-z-]{0,30}\]")


def _spoken_text(text):
    text = _SOUND_TAG_RE.sub(" ", _AFFECT_MARKER_RE.sub(" ", str(text)))
    return " ".join(text.split())[:_RECENT_TEXT_CHARS]


def record_output(skill, request, text):
    """Attach the model's reply to the latest request for this skill and target (keeps the last 10).
    Affect markers and sound tags are dropped first, so the cap goes to the words that were said."""
    if skill and text:
        spoken = _spoken_text(text)
        if spoken:
            _remember(skill, request, spoken)


def _in_env_list(name, skill_id):
    ids = {x.strip().casefold() for x in re.split(r"[,\s]+", os.environ.get(name, "")) if x.strip()}
    return skill_id.casefold() in ids


def _no_recent(skill_id):
    return _in_env_list("VOICE_SKILLS_NO_RECENT", skill_id)


def _recent_block(skill_id, request):
    if _no_recent(skill_id):
        return ""
    entries = _read_state().get(skill_id, {})
    if _in_env_list("VOICE_SKILLS_RECENT_ANY_TARGET", skill_id):
        every = [e for per in (entries.values() if isinstance(entries, dict) else ()) if isinstance(per, list)
                 for e in per if isinstance(e, dict)]
        entries = sorted(every, key=lambda e: e.get("t", 0) if isinstance(e.get("t", 0), (int, float)) else 0)
    else:
        entries = entries.get(_target(skill_id, request)) if isinstance(entries, dict) else None
    entries = [e for e in (entries or []) if isinstance(e, dict)][-_RECENT_KEEP:]
    if not entries:
        return ""
    texts = [str(e["text"]).strip() for e in entries if e.get("text")][-_RECENT_SHOWN:]
    head = ("# RECENT - DO NOT REPEAT\n\nYou were already asked for this target %d time(s) before."
            % len(entries))
    if texts:
        return (head + " The previous replies are listed below, oldest first. Do not recycle their structure, "
                "callbacks or punchlines. Find a new angle.\n\n" + "\n\n".join("- " + t for t in texts))
    head += (" Do not recycle the structure, callbacks, jokes or punchlines of those replies; "
             "find a new angle.")
    return head + " Those replies are earlier in this conversation."


def recent_texts(skill, request):
    """The reply texts the RECENT block shows for this skill and request (oldest first); [] when the
    mode has no list (VOICE_SKILLS_NO_RECENT) or nothing was recorded. Honours VOICE_SKILLS_RECENT_ANY_TARGET."""
    if not skill or _no_recent(skill):
        return []
    entries = _read_state().get(skill, {})
    if _in_env_list("VOICE_SKILLS_RECENT_ANY_TARGET", skill):
        every = [e for per in (entries.values() if isinstance(entries, dict) else ()) if isinstance(per, list)
                 for e in per if isinstance(e, dict)]
        entries = sorted(every, key=lambda e: e.get("t", 0) if isinstance(e.get("t", 0), (int, float)) else 0)
    else:
        entries = entries.get(_target(skill, request)) if isinstance(entries, dict) else None
    entries = [e for e in (entries or []) if isinstance(e, dict)][-_RECENT_KEEP:]
    return [str(e["text"]).strip() for e in entries if e.get("text")][-_RECENT_SHOWN:]


_REPEAT_RATIO = 0.75
_REPEAT_RUN = 7
_REPEAT_MIN_WORDS = 5
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[a-z0-9']+")


def _sentences(text):
    text = _SOUND_TAG_RE.sub(" ", _AFFECT_MARKER_RE.sub(" ", str(text)))
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]


def find_repeat(draft, texts):
    """Does `draft` repeat something in `texts`? Returns (the first repeated sentence of the draft or None,
    the share of the draft's words that sit in repeated sentences or runs, 0-1). A sentence repeats when
    it is >= 0.75 similar (difflib) to a sentence of a recent text, or shares a run of 7+ words with one
    (case and punctuation ignored). Sentences under 5 words never count by similarity. Pure, no model."""
    import difflib
    recent_sents = [" ".join(_WORD_RE.findall(s.lower())) for t in texts for s in _sentences(t)]
    recent_sents = [s for s in recent_sents if len(s.split()) >= _REPEAT_MIN_WORDS]
    grams = set()
    for t in texts:
        w = _WORD_RE.findall(_SOUND_TAG_RE.sub(" ", _AFFECT_MARKER_RE.sub(" ", str(t))).lower())
        grams.update(tuple(w[i:i + _REPEAT_RUN]) for i in range(len(w) - _REPEAT_RUN + 1))
    first = None
    total = covered = 0
    words_all = []
    owner = []  # sentence index of each word of the draft
    sents = _sentences(draft)
    for si, s in enumerate(sents):
        w = _WORD_RE.findall(s.lower())
        words_all.extend(w)
        owner.extend([si] * len(w))
    hit = [False] * len(words_all)
    for i in range(len(words_all) - _REPEAT_RUN + 1):
        if tuple(words_all[i:i + _REPEAT_RUN]) in grams:
            for j in range(i, i + _REPEAT_RUN):
                hit[j] = True
    sent_hit = set(owner[j] for j, h in enumerate(hit) if h)
    for si, s in enumerate(sents):
        w = " ".join(_WORD_RE.findall(s.lower()))
        if len(w.split()) >= _REPEAT_MIN_WORDS and any(
                difflib.SequenceMatcher(None, w, r).ratio() >= _REPEAT_RATIO for r in recent_sents):
            sent_hit.add(si)
            for j, o in enumerate(owner):
                if o == si:
                    hit[j] = True
    total = len(words_all)
    covered = sum(hit)
    if sent_hit:
        first = sents[min(sent_hit)]
    return first, (covered / total if total else 0.0)


# ---- retrieval bank -------------------------------------------------------

_BANK_HEADER = ("JOKE BANK: tell ONE of these jokes, retold in your own voice with the same punchline. "
                "Write your own only if none of them fits what was asked.")
_BANK_RIFF_HEADER = ("JOKE BANK (examples of the craft): write ONE NEW joke about what was asked, using the same "
                     "kind of trick as one of these. Do not reuse their setups or punchlines.")
_RIFF_DEFAULT = 0.5


def _riff_probability():
    """VOICE_SKILL_BANK_RIFF: chance of a RIFF call when the bank has a joke on the topic (0-1)."""
    try:
        value = float(os.environ.get("VOICE_SKILL_BANK_RIFF", "").strip())
    except ValueError:
        return _RIFF_DEFAULT
    return value if 0.0 <= value <= 1.0 else _RIFF_DEFAULT  # also rejects nan and inf
_CLEAN_WORDS = frozenset({"clean", "kid", "kids"})
_UNSAFE_STYLES = frozenset({"dirty", "dark"})
# word in the request -> style tag. The ambiguous ones (a dad, a story) count only right before "joke".
_STYLE_WORDS = {
    "dirty": "dirty", "filthy": "dirty", "raunchy": "dirty", "crude": "dirty",
    "dark": "dark", "morbid": "dark",
    "pun": "pun", "puns": "pun", "punny": "pun",
    "oneliner": "one-liner", "observational": "observational",
}
_STYLE_BEFORE_JOKE = {"dad": "dad", "story": "story", "roast": "roast", "anti": "anti"}
_JOKE_WORDS = frozenset({"joke", "jokes", "humor", "humour"})


def _bank_path(skill_id):
    return _extras_dir() / (skill_id + ".bank.jsonl")


def _read_bank(skill_id):
    """Bank entries (dicts with str id/text, list styles) from the file; bad lines are skipped."""
    try:
        raw = _bank_path(skill_id).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    out, seen = [], set()
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if not isinstance(item, dict):
            continue
        jid, text = item.get("id"), item.get("text")
        if isinstance(jid, bool) or not isinstance(jid, (str, int)) or not str(jid).strip():
            continue
        if not isinstance(text, str) or not text.strip() or str(jid) in seen:
            continue
        seen.add(str(jid))
        styles = item.get("styles")
        styles = {str(x).strip().casefold() for x in styles} if isinstance(styles, list) else set()
        names = [str(item[k]).strip() for k in ("form", "credit") if isinstance(item.get(k), str) and item[k].strip()]
        credit = item.get("credit")
        out.append({"id": str(jid), "text": " ".join(text.split()), "styles": styles, "names": names,
                    "credit": " ".join(credit.split()) if isinstance(credit, str) and credit.strip() else None})
    return out


def _words(text):
    return re.findall(r"[a-z0-9']+", (text or "").casefold().replace("-", " ").replace("\u2019", "'"))


def _ask_styles(request):
    """(style tags asked for, clean flag) from the request words."""
    tokens = _words(request.replace("one-liner", "oneliner").replace("one liner", "oneliner"))
    styles = set()
    for i, tok in enumerate(tokens):
        if tok in _STYLE_WORDS:
            styles.add(_STYLE_WORDS[tok])
        elif tok in _STYLE_BEFORE_JOKE and i + 1 < len(tokens) and tokens[i + 1] in _JOKE_WORDS:
            styles.add(_STYLE_BEFORE_JOKE[tok])
    return styles, bool(_CLEAN_WORDS & set(tokens))


def _name_in(name, tokens):
    """True when the whole name, or its last word (3+ letters: 'Dangerfield'), is in the request."""
    words = _words(name)
    if not words:
        return False
    n = len(words)
    if any(tokens[i:i + n] == words for i in range(len(tokens) - n + 1)):
        return True
    return len(words[-1]) >= 3 and words[-1] in tokens


# Words that say how to ask, not what about; everything else left in a request is its topic.
_TOPIC_SKIP = frozenset("""
a an the and or but so if then than that this these those there here it its it's i i'm me my mine we us our you your
he she him her his hers they them their is are was were be been am do does did have has had can could would will
should may might shall let lets let's to of in on at for with from by as into about around over any some something
anything another other one ones more please hey ok okay tell tells told say give gave make made get got want know
hear hearing like style styled kind sort type how what who why when where which not no yes just really very
joke jokes humor humour funny good new bad short long best great
""".split())


def _stem(word):
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def _topic_stems(request, names):
    """Stemmed content words of the request: no filler, no style or comedian-name words."""
    tokens = _words(request)
    skip = set(_TOPIC_SKIP) | set(_STYLE_WORDS) | _CLEAN_WORDS | {"oneliner", "liner"}
    for name in names:
        if _name_in(name, tokens):
            skip.update(_words(name))
    out = set()
    for i, tok in enumerate(tokens):
        if tok in _STYLE_BEFORE_JOKE and i + 1 < len(tokens) and tokens[i + 1] in _JOKE_WORDS:
            continue  # "a dad joke" is a style; "a joke about my dad" keeps dad as the topic
        tok = tok[:-2] if tok.endswith("'s") else tok
        if len(tok) >= 3 and tok not in skip and not tok.isdigit():
            out.add(_stem(tok))
    return out


def _bank_shown(skill_id):
    shown = _read_state().get(_BANK_STATE_KEY, {})
    shown = shown.get(skill_id, {}) if isinstance(shown, dict) else {}
    return {str(k): v for k, v in shown.items() if isinstance(v, (int, float))} if isinstance(shown, dict) else {}


def _bank_pick(skill_id, request):
    """(up to three bank entries, most specific match first; True when the request has topic words and
    no bank joke matched them). ([], False) when the skill has no bank."""
    bank = _read_bank(skill_id)
    if not bank:
        return [], False
    styles, clean = _ask_styles(request)
    tokens = _words(request)
    safe = [j for j in bank if not (clean and j["styles"] & _UNSAFE_STYLES)]
    now = time.time()
    shown = _bank_shown(skill_id)
    fresh = [j for j in safe if now - shown.get(j["id"], 0) >= _BANK_WINDOW_S]
    named = {j["id"] for j in fresh if any(_name_in(n, tokens) for n in j["names"])}
    styled = {j["id"] for j in fresh if j["styles"] & styles} if styles else set()
    topic = _topic_stems(request, {n for j in bank for n in j["names"]})
    topical = {j["id"] for j in fresh if topic & {_stem(w) for w in _words(j["text"])}} if topic else set()
    # most specific first; each tier is shuffled, then the next tier tops up to three
    tiers = [
        [j for j in fresh if j["id"] in topical and j["id"] in styled] if topical and styled else [],
        [j for j in fresh if j["id"] in topical],
        [j for j in fresh if j["id"] in named and j["id"] in styled] if named and styled else [],
        [j for j in fresh if j["id"] in named],
        [j for j in fresh if j["id"] in styled],
        list(fresh),
    ]
    picked = []
    for tier in tiers:
        pool = [j for j in tier if j not in picked]
        _rng.shuffle(pool)
        picked += pool[:_BANK_SHOWN - len(picked)]
        if len(picked) >= _BANK_SHOWN:
            break
    if len(picked) < _BANK_SHOWN:  # bank nearly used up: repeat the least recently shown rather than show nothing
        old = sorted((j for j in safe if j not in picked), key=lambda j: shown.get(j["id"], 0))
        picked += old[:_BANK_SHOWN - len(picked)]
    return picked, bool(topic) and not topical


def _bank_block(skill_id, request):
    picked, topic_unmatched = _bank_pick(skill_id, request)
    if not picked:
        return ""
    # RIFF = write a new joke in the bank's manner. Forced when the bank has nothing on the asked topic,
    # else a draw against VOICE_SKILL_BANK_RIFF. RETELL = tell one of the three.
    riff = topic_unmatched or _rng.random() < _riff_probability()
    lines = []
    for j in picked:
        lines.append("- %s%s" % (j["text"], " (credit: %s)" % j["credit"] if j["credit"] else ""))
    now = time.time()
    with _STATE_LOCK:
        data = _read_state()
        per_skill = data.get(_BANK_STATE_KEY)
        if not isinstance(per_skill, dict):
            per_skill = data[_BANK_STATE_KEY] = {}
        shown = per_skill.get(skill_id)
        shown = {k: v for k, v in shown.items() if isinstance(v, (int, float)) and now - v < _BANK_WINDOW_S} \
            if isinstance(shown, dict) else {}
        for j in picked:
            shown[j["id"]] = now
        per_skill[skill_id] = shown
        _write_state(data)
    return "# " + (_BANK_RIFF_HEADER if riff else _BANK_HEADER) + "\n\n" + "\n".join(lines)


# ---- search-backed modes --------------------------------------------------

def _web_search(query):
    from ddgs import DDGS

    with DDGS(timeout=_SEARCH_TIMEOUT_S) as ddgs:
        return list(ddgs.text(query, max_results=_SEARCH_HITS))


_LEAD = re.compile(r"^(?:(?:hey|ok|okay|please|can you|could you|let's)\s+)*", re.I)
_LEAD_NOUN = re.compile(
    r"^(?:this|an?|the|that|our)?\s*(?:argument|debate|dispute|question|disagreement|one)?\s*"
    r"(?:for me|between us|please)?[\s:,.;-]*", re.I)


def _question(skill_id, rest):
    q = _LEAD.sub("", rest.strip())
    for alias in sorted(_aliases(skill_id), key=len, reverse=True):
        stripped = re.sub(r"^%s\b[\s:,-]*" % re.escape(alias), "", q, flags=re.I)
        if stripped != q:
            q = stripped
            break
    return _LEAD_NOUN.sub("", q).strip()


def _search_block(query):
    try:
        hits = _web_search(query)
    except Exception as exc:
        logger.warning("skill_mode: search failed: %r", exc)
        hits = None
    lines = []
    sources = []
    for hit in (hits or [])[:_SEARCH_HITS]:
        title = " ".join(str(hit.get("title") or "").split())
        body = " ".join(str(hit.get("body") or "").split())[:300]
        host = urlparse(str(hit.get("href") or hit.get("url") or "").strip()).netloc  # a spoken source, never a URL
        if title or body:
            lines.append("- %s: %s%s" % (title, body, " (%s)" % host if host else ""))
            sources.append("%d. %s%s" % (len(sources) + 1, title or host, " (%s)" % host if title and host else ""))
    if not lines:
        return ("# SEARCH FAILED\n\nThe web search for \"%s\" returned nothing. Say you couldn't find a clean "
                "answer and stop; do not guess a verdict." % query)
    return "# SEARCH RESULTS (for: %s)\n\n%s\n\n# SOURCES (name a source only from this list)\n\n%s" % (
        query, "\n".join(lines), "\n".join(sources))


def _pick(request, skill):
    if skill and skill in _SKILLS:
        return skill, request
    low = request.lower()
    for name, mode in _SKILLS.items():
        mode_id = mode.get("id", name)
        match = re.match(r"\s*%s\b[\s:,-]*" % re.escape(mode_id.lower()), low)
        if match:
            return name, request[match.end():].strip()
    for name in sorted(_SKILLS, key=len, reverse=True):
        m = re.match(r"\s*%s\b[\s:,-]*" % re.escape(name.lower()), low)
        if m:
            return name, request[m.end():].strip()

    try:
        from speech_to_speech import turn_intents as intent_parser
    except ImportError:
        try:
            from patches import turn_intents as intent_parser
        except ImportError:
            intent_parser = None
    if intent_parser is None or not hasattr(intent_parser, "parse_skill_request"):
        try:
            from patches import turn_intents as intent_parser
        except ImportError:
            intent_parser = None
    if intent_parser is not None and hasattr(intent_parser, "parse_skill_request"):
        match = intent_parser.parse_skill_request(request, _DIR)
        if match:
            available = {mode.get("id", name).casefold(): name for name, mode in _SKILLS.items()}
            selected = available.get(match[0].casefold())
            if selected:
                return selected, request
    return None, request


def run(request=None, skill=None):
    request = (request or "").strip()
    if not _SKILLS:
        return "No voice modes are set up."
    name, rest = _pick(request, (skill or "").strip())
    if name is None:
        return "Which voice mode? I have: " + ", ".join(_SKILLS) + "."
    mode = _SKILLS[name]
    mode_id = mode["id"]
    asked = rest or request
    parts = ["VOICE MODE: %s" % name]
    pre = _extra_text(mode_id, ".pre")
    if pre:
        parts.append(pre.replace("{request}", asked))
    parts.append(_subs(mode_id, _cap(_strip_platform(mode["body"]))))
    parts += mode.get("siblings", [])
    extra = _extras(mode_id)
    if extra:
        parts.append(extra)
    try:
        bank = _bank_block(mode_id, asked)
    except Exception:
        logger.warning("skill_mode: bank lookup failed", exc_info=True)
        bank = ""
    if bank:
        parts.append(bank)
    recent = _recent_block(mode_id, asked)
    if recent:
        parts.append(recent)
    instruction = _INSTRUCTION
    if mode.get("search"):
        question = _question(mode_id, asked)
        if not question:
            return "VOICE MODE: %s\n\nNo question was given: ask what they want settled." % name
        if _is_opinion(question):
            return ("VOICE MODE: %s\n\nThe server decided this is opinion, not a fact to check. Say the text between the "
                    "\u00ab \u00bb marks now, exactly as written, without reading the marks; do not search or add a verdict. "
                    "\u00ab%s\u00bb" % (name, OPINION_REPLY))
        parts.append(_search_block(question))
        instruction += " " + _SEARCH_INSTRUCTION
    last = _extra_text(mode_id, ".last")
    if last:
        parts.append(last.replace("{request}", asked))  # the final word before the request
    try:
        _remember(mode_id, asked)
    except Exception:
        logger.warning("skill_mode: recent list update failed", exc_info=True)
    return "\n\n".join(parts) + "\n\n---\nUser request: %s\n\n%s" % (
        asked or "(none given: ask what they want)", instruction)


def _load_all():
    """Shared skills, then the private folder on top: a private id replaces a shared one of the same id."""
    skills = _load_dir(_DIR) if _DIR else {}
    if _PRIVATE_DIR:
        private = _load_dir(_PRIVATE_DIR)
        ids = {mode["id"] for mode in private.values()}
        skills = {name: mode for name, mode in skills.items() if mode["id"] not in ids}
        skills.update(private)
    return skills


# Loaded last: the loader above uses helpers defined further down the file.
_SKILLS = _load_all()
# voice_tools skips a module whose TOOL_DEF is not a dict, so with no skills the tool is not offered.
TOOL_DEF = _definition()
