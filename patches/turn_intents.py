"""Small server-owned parsers for intents a model must not be allowed to skip."""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NearbyIntent:
    what: tuple[str, ...]
    anchor_place: str | None = None
    target_name: str | None = None
    target_query: str | None = None


@dataclass(frozen=True)
class WeatherIntent:
    when: str  # "now" / "today" / "tonight" / "tomorrow", the get_weather `when` argument


@dataclass(frozen=True)
class FollowUp:
    kind: str
    ordinal: int | None = None


@dataclass(frozen=True)
class CalendarIntent:
    kind: str  # "day" or "next"
    day: str | None = None  # "today" / "tomorrow" for kind "day"


@dataclass(frozen=True)
class ReminderIntent:
    kind: str  # add / list / cancel / task_add / task_list / task_done (reminders.Request kinds)
    text: str = ""
    when: str = ""  # the spoken time words for "add", resolved by reminders.resolve_when


# The moods the set_mood tool accepts (voice_tools reads this tuple).
MOODS = ("neutral", "happy", "excited", "thinking", "concerned", "playful", "serious")


@dataclass(frozen=True)
class TimeIntent:
    kind: str  # "time" or "date"; the current_time tool answers both


@dataclass(frozen=True)
class TriviaIntent:
    pass


@dataclass(frozen=True)
class MoodIntent:
    mood: str
    known: bool  # False: a mood set_mood does not accept


@dataclass(frozen=True)
class Handoff:
    kind: str
    task: str = ""


_HANDOFF_FILLERS = {"ok", "okay", "hey", "so", "and", "um", "uh", "please", "alright"}
_HANDOFF_TASK_VERBS = frozenset("find book order email send reply draft write check look research schedule remind buy compare summarize summarise plan track search get cancel add make set update fix call text message post review read download file organize organise figure work sort".split())
_HANDOFF_CANCEL = re.compile(r"^(?:cancel|stop|abort|kill)\s+(?:the\s+)?", re.I)
_HANDOFF_NEGATION = re.compile(r"^(?:don't|do not|never|no need to)\s+(?:have|ask|tell|get|let)\s+", re.I)
_HANDOFF_PREFIX = re.compile(r"^(?:(?:can|could|would|will)\s+you\s+)?", re.I)
_HANDOFF_ACTION = re.compile(r"^(have|ask|tell|get|let)\s+", re.I)
_HANDOFF_QUESTION = re.compile(r"^(?:about|what|whether|if|when|where|who|how|why)\b\s*", re.I)
_HANDOFF_WANT = re.compile(r"^i(?:\s+want|\s+need|'d\s+like)\s+", re.I)
_HANDOFF_POLITE = re.compile(r"^(?:please|can you|could you|would you)\b", re.I)


def _handoff_names(names: Any) -> list[str]:
    values = [names] if isinstance(names, str) else list(names or ())
    result: list[str] = []
    for value in values:
        value = str(value or "").strip()
        # Accept the documented human-readable alias notation as well as a
        # plain configured name. The public config remains the source of names.
        match = re.fullmatch(r"(.+?)\s*\(alias\s+(.+?)\)", value, re.I)
        candidates = [match.group(1), *re.split(r"\s*(?:,|\bor\b)\s*", match.group(2))] if match else [value]
        for candidate in candidates:
            candidate = candidate.strip()
            if candidate and candidate not in result:
                result.append(candidate)
    return result


def _handoff_fold(text: str) -> tuple[str, list[int]]:
    folded: list[str] = []
    ends: list[int] = []
    for index, char in enumerate(text):
        for part in unicodedata.normalize("NFKD", char):
            if not unicodedata.combining(part):
                folded.append(part.casefold())
                ends.append(index + 1)
    return "".join(folded), ends


def _handoff_name_at(text: str, names: list[str]) -> tuple[str, int] | None:
    folded_text, offsets = _handoff_fold(text)
    for name in sorted(names, key=len, reverse=True):
        folded_name, _ = _handoff_fold(name)
        match = re.match(re.escape(folded_name) + r"(?=\b|[,;:])", folded_text)
        if match:
            return name, offsets[match.end() - 1]
    return None


def _handoff_task(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip(" \t,.;:!?\"'")


def parse_handoff(utterance: str, names: Any = ()) -> Handoff | None:
    """Parse explicit agent hand-offs and status/cancel requests from one turn."""
    text = " ".join(str(utterance or "").split())
    if not text:
        return None
    configured_names = _handoff_names(names)
    # Inspect each sentence start, but retain the entire tail after the first
    # matching sentence so follow-on constraints remain part of the task.
    for sentence in re.finditer(r"[^.!?]+(?:[.!?]+|$)", text):
        sentence_text = sentence.group().strip()
        for _ in range(8):
            word = re.match(r"([\w']+)[,:]?\s+", sentence_text)
            if not word or word.group(1).casefold() not in _HANDOFF_FILLERS:
                break
            sentence_text = sentence_text[word.end():]

        # Status and cancel have to precede the general delegate patterns.
        folded_sentence, _ = _handoff_fold(sentence_text)
        for name in sorted(configured_names, key=len, reverse=True):
            folded_name, _ = _handoff_fold(name)
            escaped = re.escape(folded_name)
            if re.match(rf"^is\s+{escaped}\s+(?:done|finished|still working|working|busy)\b", folded_sentence) or \
               re.match(rf"^what did\s+{escaped}\s+(?:find|say|come back with|do)\b", folded_sentence) or \
               re.match(rf"^how is\s+{escaped}\s+doing\b", folded_sentence) or \
               re.match(rf"^any(?:thing)?\s+(?:news|word)\s+from\s+{escaped}\b", folded_sentence) or \
               re.match(rf"^did\s+{escaped}\s+finish\b", folded_sentence):
                return Handoff("status")
            if re.match(rf"^tell\s+{escaped}\s+to\s+stop\b", folded_sentence):
                return Handoff("cancel")
            cancel = _HANDOFF_CANCEL.match(sentence_text)
            if cancel:
                found = _handoff_name_at(sentence_text[cancel.end():], [name + "'s" for name in (name,)] + [name])
                if found:
                    tail_start = cancel.end() + found[1]
                    rest = sentence_text[tail_start:]
                    rest = rest.lstrip()
                    rest = re.sub(r"^(?:job|task)\b\s*", "", rest, flags=re.I)
                    if not rest or re.match(r"^(?:job|task)\b", sentence_text[tail_start:], re.I):
                        return Handoff("cancel")
        if re.match(r"^what\s+is\s+", sentence_text, re.I) or re.match(r"^who\s+is\s+", sentence_text, re.I):
            continue
        negation = _HANDOFF_NEGATION.match(sentence_text)
        if negation and _handoff_name_at(sentence_text[negation.end():], configured_names):
            return Handoff("refused")

        # Optional conversational lead-in, then a command verb and agent name.
        command_start = _HANDOFF_PREFIX.match(sentence_text).end()
        action = _HANDOFF_ACTION.match(sentence_text[command_start:])
        task_start: int | None = None
        note_from_owner = False
        if action:
            name_start = command_start + action.end()
            found = _handoff_name_at(sentence_text[name_start:], configured_names)
            if found:
                after_name = name_start + found[1]
                tail = sentence_text[after_name:]
                question_tail = tail.lstrip(" ,:;")
                question = _HANDOFF_QUESTION.match(question_tail)
                if action.group(1).casefold() == "ask" and question:
                    task_start = after_name + len(tail) - len(question_tail)
                    if question.group(0).casefold().startswith("about"):
                        task_start += question.end()
                        task_start += len(question_tail[question.end():]) - len(question_tail[question.end():].lstrip())
                elif action.group(1).casefold() == "tell" and re.match(r"\s+that\b", tail, re.I):
                    that = re.match(r"\s+that\s+", tail, re.I)
                    task_start = after_name + that.end()
                    note_from_owner = True
                else:
                    to = re.match(r"\s+to\s+", tail, re.I)
                    task_start = after_name + to.end() if to else after_name + len(tail) - len(tail.lstrip())
        if task_start is None:
            want = _HANDOFF_WANT.match(sentence_text)
            if want:
                found = _handoff_name_at(sentence_text[want.end():], configured_names)
                if found:
                    tail = sentence_text[want.end() + found[1]:]
                    to = re.match(r"\s+to\s+", tail, re.I)
                    if to:
                        task_start = want.end() + found[1] + to.end()
            if task_start is None:
                found = _handoff_name_at(sentence_text, configured_names)
                if found:
                    after_name = found[1]
                    tail = sentence_text[after_name:]
                    if tail.startswith((",", ":")):
                        candidate = _handoff_task(tail[1:])
                        if re.match(r"^(?:thanks?|thank you|hi|hello|hey|are you|you there)\b", candidate, re.I):
                            continue
                        meaningful = [w for w in candidate.split() if w.casefold() not in {"hey", "hi", "hello", "thanks", "thank", "you", "please"}]
                        if len(meaningful) >= 2:
                            task_start = after_name + 1
                    else:
                        tail_clean = tail.lstrip()
                        first = re.match(r"([\w']+)", tail_clean)
                        if first and (first.group(1).casefold() in _HANDOFF_TASK_VERBS or _HANDOFF_POLITE.match(tail_clean)):
                            task_start = after_name + len(tail) - len(tail_clean)
        if task_start is None:
            continue
        # Keep from the matched command through this sentence, then append any
        # following sentence so later constraints remain part of the task.
        task = _handoff_task(sentence_text[task_start:])
        if note_from_owner:
            task = "Note from the owner: " + task
        # Append any later sentences, which the regex sentence splitter kept
        # outside sentence_text.
        if sentence.end() < len(text):
            punctuation = re.search(r"[.!?]+$", sentence.group().strip())
            later = _handoff_task(text[sentence.end():])
            if later:
                task = task.rstrip() + (punctuation.group() if punctuation else " ") + " " + later
        words = task.split()
        if len(words) <= 1:
            return Handoff("incomplete")
        if len(task) > 600:
            task = task[:600].rsplit(" ", 1)[0]
        return Handoff("delegate", task)
    return None


_CUE = re.compile(r"\b(?:near\s+me|nearby|near\s+here|around\s+(?:me|here)|close\s+by|closest|nearest|within\s+walking\s+distance|where\s+can\s+i\s+eat|what'?s\s+there\s+to\s+eat|anything\s+to\s+eat|i'?m\s+hungry)\b", re.I)
_NEAR_PLACE = re.compile(r"\bnear\s+(?!me\b|here\b)([a-z][\w'-]*)\b", re.I)
_PICTURE_REQUEST = re.compile(
    r"^(?:can\s+you\s+|could\s+you\s+|please\s+)?(?:make|draw|paint|generate|create)\s+"
    r"(?:me\s+)?(?:(?:a|an|some)\s+)?(?P<modifiers>(?:[\w-]+\s+){0,2})"
    r"(?P<form>picture|image|drawing|sketch|cartoon|illustration)\s+(?:of\s+)?(?P<idea>.+?)\s*[?.!]*$",
    re.I,
)
_MEDIA_REQUEST = re.compile(
    r"^(?:can\s+you\s+|could\s+you\s+|please\s+)?(?:make|create|generate|write|compose)\s+"
    r"(?:me\s+|us\s+)?(?:a|an)\s+(?P<mods>(?:(?:short|little|quick|instrumental)\s+)*)"
    r"(?P<form>song|tune|track|video|clip|gif|giff|jif)\s+(?:about|of|where|with|for|showing)\s+(?P<idea>.+?)\s*[?.!]*$",
    re.I,
)
# STT often writes "gif" as "gift"; accepted only in this narrow frame, never as a bare word.
_MEDIA_GIFT = re.compile(
    r"^(?:can\s+you\s+|could\s+you\s+|please\s+)?(?:make|create)\s+(?:me\s+|us\s+)?(?:a|an)\s+"
    r"(?P<mods>(?:(?:short|little|quick)\s+)*)(?P<form>gift)\s+(?:of|showing)\s+(?P<idea>.+?)\s*[?.!]*$",
    re.I,
)
_MEDIA_KIND = {"song": "song", "tune": "song", "track": "song", "video": "video", "clip": "video", "gif": "gif",
               "giff": "gif", "jif": "gif", "gift": "gif"}
_TARGETS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\b(?:coffee|coffee\s+shops?|cafes?|café|cafés)\b", re.I), ("cafe", "cuisine:coffee_shop")),
    (re.compile(r"\bpizza\b", re.I), ("cuisine:pizza",)),
    (re.compile(r"\bsushi\b", re.I), ("cuisine:sushi",)),
    (re.compile(r"\btacos?\b", re.I), ("cuisine:mexican", "cuisine:taco", "cuisine:tacos")),
    (re.compile(r"\bburgers?\b", re.I), ("cuisine:burger", "cuisine:burgers")),
    (re.compile(r"\bchinese(?:\s+(?:food|restaurants?))?\b", re.I), ("cuisine:chinese",)),
    (re.compile(r"\b(?:restaurant|restaurants|places to eat|lunch|dinner)\b", re.I), ("restaurant", "fast_food")),
    (re.compile(r"\b(?:food|eat|hungry)\b", re.I), ("restaurant", "fast_food", "cafe")),
    (re.compile(r"\b(?:gas|petrol|fuel)\s+stations?\b|\bgas\b", re.I), ("fuel",)),
    (re.compile(r"\b(?:ev\s+)?(?:chargers?|charging(?:\s+stations?)?)\b", re.I), ("charging_station",)),
    (re.compile(r"\b(?:pharmacy|pharmacies|drugstores?)\b", re.I), ("pharmacy",)),
    (re.compile(r"\b(?:bar|bars|pub|pubs|drink|beer)\b", re.I), ("bar", "pub")),
    (re.compile(r"\b(?:grocery|groceries|grocers|supermarkets?|convenience\s+stores?)\b", re.I), ("grocery",)),
    (re.compile(r"\batms?\b", re.I), ("atm",)),
    (re.compile(r"\bbanks?\b", re.I), ("bank",)),
    (re.compile(r"\b(?:bathroom|restroom|toilet|toilets)\b", re.I), ("toilets",)),
    (re.compile(r"\b(?:hotels?|motels?|lodging)\b", re.I), ("hotel", "motel", "guest_house", "hostel")),
    (re.compile(r"\bparks?\b", re.I), ("park",)),
    (re.compile(r"\b(?:hospital|hospitals|urgent\s+care)\b", re.I), ("hospital", "clinic")),
)
_ORDINAL = {"first": 1, "1st": 1, "one": 1, "second": 2, "2nd": 2, "two": 2,
            "third": 3, "3rd": 3, "three": 3, "fourth": 4, "4th": 4, "four": 4,
            "fifth": 5, "5th": 5, "five": 5}

_SKILL_TOKEN = re.compile(r"[\w'-]+", re.UNICODE)
_SKILL_PREFIXES = (("hey",), ("ok",), ("okay",), ("can", "you"), ("please",),
                   ("could", "you"), ("let's",))
_SKILL_FUZZY_THRESHOLD = 0.82
_SKILL_FOOD = frozenset("chicken beef turkey pork vegetables vegetable fish salmon steak recipe recipes food dinner lunch".split())
_SKILL_PERSON_OBJECTS = frozenset("me myself you yourself him her them us brother sister friend dad mom mother father wife husband son daughter coworker colleague boss".split())
_SKILL_CACHE_LOCK = threading.RLock()
_SKILL_DIRECTORY_CACHE: dict[str, tuple[tuple, dict[str, Path]]] = {}
_SKILL_METADATA_CACHE: dict[str, tuple[tuple, dict[str, str]]] = {}
_SKILL_INTENTS_CACHE: dict[str, tuple[tuple, list[dict[str, Any]]]] = {}
_SKILL_LOGGED_ERRORS: set[tuple[str, str, tuple]] = set()


def _skill_frontmatter(text: str) -> tuple[dict[str, str], str]:
    meta: dict[str, str] = {}
    match = re.match(r"---\s*\n(.*?)\n---\s*\n?", text, re.S)
    if match:
        for line in match.group(1).splitlines():
            item = re.match(r"^([A-Za-z_][\w-]*):\s*(.*)$", line)
            if item:
                meta[item.group(1)] = item.group(2).strip()
        text = text[match.end():]
    return meta, text


def _skill_words(phrase: str) -> list[str]:
    return [word.casefold() for word in _SKILL_TOKEN.findall(phrase.replace("-", " ").replace("\u2019", "'"))]


def _skill_word_matches(actual: str, expected: str) -> bool:
    if actual == expected:
        return True
    if not actual or not expected or abs(len(actual) - len(expected)) > 2:
        return False
    return SequenceMatcher(None, actual, expected).ratio() >= _SKILL_FUZZY_THRESHOLD


def _log_skill_error_once(kind: str, path: Path, signature: tuple, error: Exception) -> None:
    key = (kind, str(path), signature)
    if key not in _SKILL_LOGGED_ERRORS:
        _SKILL_LOGGED_ERRORS.add(key)
        logger.warning("Ignoring unreadable %s file %s: %s", kind, path, error)


def _file_signature(path: Path) -> tuple:
    try:
        stat = path.stat()
        return (stat.st_mtime_ns, stat.st_size)
    except OSError as exc:
        return ("missing", type(exc).__name__)


def _runtime_skill_files(skills_dir: str | os.PathLike[str] | None) -> dict[str, Path]:
    """Skill files of the shared folder, with VOICE_SKILLS_PRIVATE_DIR's on top (a private id wins)."""
    files = dict(_dir_skill_files(str(skills_dir or os.environ.get("VOICE_SKILLS_DIR", "")).strip()))
    files.update(_dir_skill_files(os.environ.get("VOICE_SKILLS_PRIVATE_DIR", "").strip()))
    return files


def _dir_skill_files(raw: str) -> dict[str, Path]:
    if not raw:
        return {}
    base = Path(raw).expanduser()
    directory_signature = _file_signature(base)
    cache_key = str(base)
    with _SKILL_CACHE_LOCK:
        cached = _SKILL_DIRECTORY_CACHE.get(cache_key)
        if cached and cached[0] == directory_signature:
            return cached[1]
        files: dict[str, Path] = {}
        try:
            entries = sorted(base.iterdir())
        except OSError as exc:
            _log_skill_error_once("skill directory", base, directory_signature, exc)
            entries = []
        for entry in entries:
            if entry.name.startswith(("_", ".")):
                continue
            if entry.is_dir():
                skill_file = entry / "SKILL.md"
                skill_id = entry.name
            elif entry.suffix.casefold() == ".md":
                skill_file, skill_id = entry, entry.stem
            else:
                continue
            if skill_file.is_file():
                files[skill_id] = skill_file
        _SKILL_DIRECTORY_CACHE[cache_key] = (directory_signature, files)
        return files


def _skill_metadata(skill_file: Path) -> dict[str, str] | None:
    signature = _file_signature(skill_file)
    cache_key = str(skill_file)
    with _SKILL_CACHE_LOCK:
        cached = _SKILL_METADATA_CACHE.get(cache_key)
        if cached and cached[0] == signature:
            return cached[1] or None
        try:
            text = skill_file.read_text(encoding="utf-8")
            meta, _body = _skill_frontmatter(text)
            parsed = {"name": (meta.get("name", "").strip().strip("'\"") or skill_file.parent.name),
                      "description": meta.get("description", "").strip().strip("'\"")}
        except Exception as exc:
            _log_skill_error_once("skill", skill_file, signature, exc)
            parsed = {}
        _SKILL_METADATA_CACHE[cache_key] = (signature, parsed)
        return parsed or None


def _load_skill_intents(path_value: str | None) -> list[dict[str, Any]]:
    if not path_value:
        return []
    path = Path(path_value).expanduser()
    signature = _file_signature(path)
    key = str(path)
    with _SKILL_CACHE_LOCK:
        cached = _SKILL_INTENTS_CACHE.get(key)
        if cached and cached[0] == signature:
            return cached[1]
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            entries = raw.get("skills", raw.get("intents", [])) if isinstance(raw, dict) else raw
            if not isinstance(entries, list):
                raise ValueError("expected a JSON array or an object with a skills array")
            valid = []
            for item in entries:
                if not isinstance(item, dict):
                    continue
                skill_id = item.get("id", item.get("skill"))
                names = item.get("names", [])
                patterns = item.get("patterns", [])
                if (isinstance(skill_id, str) and skill_id.strip() and isinstance(names, list)
                        and isinstance(patterns, list)):
                    valid.append({"id": skill_id.strip(),
                                  "names": [str(name).strip() for name in names if str(name).strip()],
                                  "patterns": [str(pattern).strip() for pattern in patterns if str(pattern).strip()]})
        except Exception as exc:
            _log_skill_error_once("skill intents", path, signature, exc)
            valid = []
        _SKILL_INTENTS_CACHE[key] = (signature, valid)
        return valid


def _prefix_start(tokens: list[str]) -> int | None:
    for prefix in _SKILL_PREFIXES:
        if tuple(tokens[:len(prefix)]) == prefix:
            return len(prefix)
    return 0


def _name_match(tokens: list[str], name: list[str], start: int) -> int | None:
    end = start + len(name)
    if end <= len(tokens) and all(_skill_word_matches(a, b) for a, b in zip(tokens[start:end], name)):
        return end
    return None


def _matches_skill_pattern(utterance: str, pattern: str, names: list[str]) -> bool:
    tokens = _skill_words(utterance)
    parts = pattern.casefold().split()
    start = 0 if parts[:1] == ["let's"] and tokens[:1] == ["let's"] else _prefix_start(tokens)
    if start is None:
        return False
    cursor = start
    saw_object = False
    if (cursor == 0 and len(parts) > 1 and parts[:2] == ["what", "would"]
            and tokens[:1] == ["but"]):
        parts = parts[2:]
        cursor = 1
    for part in parts:
        if part == "{name}":
            ends = [_name_match(tokens, _skill_words(name), cursor) for name in names]
            ends = [end for end in ends if end is not None]
            if not ends:
                return False
            cursor = max(ends)
        elif part == "{rest}":
            return True
        elif part == "{object}":
            remaining = tokens[cursor:]
            if not remaining:
                return False
            person_object = remaining[0] in _SKILL_PERSON_OBJECTS
            if remaining[0] == "my" and len(remaining) > 1:
                person_object = remaining[1] in _SKILL_PERSON_OBJECTS
            if remaining[0] in _SKILL_FOOD or not person_object:
                return False
            saw_object = True
            cursor = len(tokens)
        else:
            if cursor >= len(tokens) or tokens[cursor] != part.strip("{}"):
                # One known STT collapse: a leading "But" can replace "What would"
                # in the explicit question template, with the spoken name following it.
                return False
            else:
                cursor += 1
    if "{rest}" not in parts and not saw_object and cursor != len(tokens):
        return False
    return True


def parse_skill_request(utterance: str, skills_dir: str | os.PathLike[str] | None = None) -> tuple[str, str] | None:
    """Return (skill id, original request) only for an explicit allowlisted invocation."""
    found = parse_skill_request_detail(utterance, skills_dir)
    return (found[0], found[1]) if found else None


def parse_skill_request_detail(utterance: str, skills_dir: str | os.PathLike[str] | None = None
                               ) -> tuple[str, str, bool] | None:
    """(skill id, original request, bare): bare is True when the phrase names the mode but carries no
    request ("Settle this" said before a pause); the request then comes in the next turn."""
    text = " ".join(str(utterance or "").split())
    if not text:
        return None
    intents_path = os.environ.get("VOICE_SKILL_INTENTS")
    if not intents_path:
        configured_skills = str(skills_dir or os.environ.get("VOICE_SKILLS_DIR", "")
                                or os.environ.get("VOICE_SKILLS_PRIVATE_DIR", "")).strip()
        if configured_skills:
            intents_path = str(Path(configured_skills).expanduser().parent / "skill_intents.json")
    intents = _load_skill_intents(intents_path)
    if not intents:
        return None
    files = _runtime_skill_files(skills_dir)
    metadata = {skill_id: _skill_metadata(path) for skill_id, path in files.items()}
    for intent in intents:
        skill_id = intent["id"]
        if metadata.get(skill_id) is None:
            continue
        for pattern in intent["patterns"]:
            if _matches_skill_pattern(text, pattern, intent["names"]):
                head = pattern.rstrip()
                bare = (head.endswith("{rest}") and bool(head[:-len("{rest}")].strip())
                        and _matches_skill_pattern(text, head[:-len("{rest}")].strip(), intent["names"]))
                return skill_id, text, bare
    return None


def parse_nearby(utterance: str, locality_resolver: Callable[[str], Any] | None = None) -> NearbyIntent | None:
    text = " ".join(str(utterance or "").strip().split())
    if not text or re.match(r"^(?:remember|forget)\b", text, re.I):
        return None
    if re.match(r"^parked\b", text, re.I):
        return None
    what: tuple[str, ...] | None = None
    target_match = None
    for pattern, kinds in _TARGETS:
        target_match = pattern.search(text)
        if target_match:
            what = kinds
            break
    target_name = None
    cue = _CUE.search(text)
    near_place = _NEAR_PLACE.search(text)
    # A category after "near the" often describes where someone lives,
    # works, or stopped. Without a direct cue, require the requested category
    # to precede the locality phrase (for example, "coffee near Brooklyn").
    explicit_anchor = re.search(r"\bi'?m\s+(?:in|at)\s+([A-Za-z][A-Za-z .'-]{1,48}?)(?:[?.!,]|$)", text, re.I)
    if not cue and not explicit_anchor and (what is None or near_place is None or
                    (target_match is not None and target_match.start() > near_place.start())):
        return None
    if what is None and cue and re.search(r"\b(?:eat|hungry|food)\b", text, re.I):
        what = ("restaurant", "fast_food", "cafe")
    if what is None:
        # Proper nouns after proximity words are allowed as brands/names; the
        # places layer requires a local FTS hit inside the 30-mile radius.
        match = re.search(r"\b(?:closest|nearest|nearby)\s+(?:the\s+)?([A-Za-z][\w&'-]*(?:\s+[A-Za-z][\w&'-]*){0,3})\b", text, re.I)
        if not match:
            return None
        target_name = re.sub(r"\s+near\s+(?:me|here)$", "", match.group(1), flags=re.I).strip()
        if target_name.casefold() in {"star", "neighbour", "neighbor", "neighbour algorithm", "neighbor algorithm"}:
            return None
        what = (f"name:{target_name.casefold()}",)
    anchor_place = None
    if explicit_anchor:
        anchor_place = explicit_anchor.group(1).strip()
    if locality_resolver:
        match = re.search(r"\bnear\s+(?!me\b|here\b)([A-Za-z][A-Za-z .'-]{1,48}?)(?:\s+(?:for|with|and)\b|[?.!,]|$)", text, re.I)
        if match and not anchor_place:
            candidate = match.group(1).strip()
            if locality_resolver(candidate):
                anchor_place = candidate
    target_query = target_match.group(0).casefold() if target_match else target_name
    return NearbyIntent(what=what, anchor_place=anchor_place, target_name=target_name,
                        target_query=target_query)


_CAL_WRITE = re.compile(
    r"^(?:please\s+)?(?:add|schedule|book|cancel|move|reschedule|delete|remove|create|set|remind|put|make|plan|ask|tell|have|let)\b",
    re.I)
_CAL_NOUN = r"(?:calendar|schedule|agenda)"
_CAL_THING = r"(?:meetings?|appointments?|events?|things?|calls?)"
_CAL_DAY = r"(?:today|tomorrow)"


def parse_calendar(utterance: str) -> CalendarIntent | None:
    """Read-only calendar questions. Anything that writes or hands off never matches."""
    text = " ".join(str(utterance or "").strip().split()).rstrip("?.! ")
    text = re.sub(r"^(?:hey|ok|okay|so|and|please|can you tell me|could you tell me|tell me)\s+", "", text, flags=re.I)
    if not text or _CAL_WRITE.match(text):
        return None
    day_match = re.search(rf"\b({_CAL_DAY})\b", text, re.I)
    day = day_match.group(1).casefold() if day_match else "today"
    if re.fullmatch(rf"(?:when(?:'s| is)|what(?:'s| is)|what time(?:'s| is)) (?:my|the) next {_CAL_THING}", text, re.I):
        return CalendarIntent("next")
    if re.fullmatch(rf"what(?:'s| is) next (?:on|in) my {_CAL_NOUN}", text, re.I):
        return CalendarIntent("next")
    if re.fullmatch(rf"what(?:'s| is)(?: going)? on (?:in |on )?my {_CAL_NOUN}(?: {_CAL_DAY})?", text, re.I):
        return CalendarIntent("day", day)
    if re.fullmatch(rf"what(?:'s| is) my {_CAL_NOUN}(?: {_CAL_DAY})?", text, re.I):
        return CalendarIntent("day", day)
    if re.fullmatch(rf"what do i have(?: on my {_CAL_NOUN})? {_CAL_DAY}", text, re.I):
        return CalendarIntent("day", day)
    if re.fullmatch(rf"(?:do i have )?any {_CAL_THING} {_CAL_DAY}", text, re.I):
        return CalendarIntent("day", day)
    return None

_REM_LEAD = re.compile(r"^(?:hey|ok|okay|so|and|um|uh|please|can you|could you|would you|will you|"
                       r"i want you to|i need you to)\b[,\s]*", re.I)
_REM_TAIL = re.compile(r"[,\s]+(?:please|thanks|thank you)$", re.I)
_LIST_NAME = r"(?:shopping|grocery|groceries|to[ -]?do|todo)"
_LIST_REF = rf"(?:my|our)\s+(?:{_LIST_NAME}\s+)?list|the\s+(?:{_LIST_NAME}\s+)?list"


def parse_reminder(utterance: str, agent_names: Any = ()) -> ReminderIntent | None:
    """Reminder and simple-list requests the server carries out itself. Anything addressed to
    the agent by name, any question that only mentions reminders, and "show the list" (the nearby
    follow-up) never match."""
    from .reminders import WHEN

    text = " ".join(str(utterance or "").replace("\u2019", "'").split()).strip()
    text = text.rstrip("?.! ")
    for _ in range(4):
        stripped = _REM_LEAD.sub("", text)
        if stripped == text:
            break
        text = stripped
    text = _REM_TAIL.sub("", text).strip(" ,")
    if not text:
        return None
    lowered = text.casefold()
    for name in _handoff_names(agent_names):
        folded, _ = _handoff_fold(name)
        if re.search(rf"(?:^|\b(?:ask|tell|have|get|let)\s+){re.escape(folded)}\b", _handoff_fold(text)[0]):
            return None

    # add
    rest = None
    m = re.match(r"^remind\s+me\s+(.+)$", text, re.I)
    if m:
        rest = m.group(1)
    else:
        m = re.match(r"^(?:set|make|create|add)\s+(?:me\s+)?(?:a|an)\s+reminder\s+(.+)$", text, re.I)
        if m:
            rest = re.sub(r"^for\s+(?=\S)", "", m.group(1), flags=re.I) if re.match(
                rf"^for\s+{WHEN}\b", m.group(1), re.I) else m.group(1)
    if rest is not None:
        lead = r"(?:to|that|about)"
        found = (re.match(rf"^(?P<when>{WHEN})\s+{lead}\s+(?P<text>.+)$", rest, re.I)
                 or re.match(rf"^{lead}\s+(?P<text>.+?)\s+(?P<when>{WHEN})$", rest, re.I))
        if found:
            return ReminderIntent("add", found.group("text").strip(" ,"), found.group("when").strip())
        bare = re.match(rf"^{lead}\s+(?P<text>.+)$", rest, re.I)
        if bare:
            return ReminderIntent("add", bare.group("text").strip(" ,"), "")
        return None

    # list reminders
    if re.fullmatch(r"(?:what(?:'s| is| are|'re)|whats|read|list|tell me|give me)(?:\s+me)?\s+(?:all\s+)?"
                    r"(?:my|the)\s+reminders(?:\s+(?:for\s+)?(?:today|tomorrow))?"
                    r"|what\s+reminders\s+do\s+i\s+have(?:\s+(?:today|tomorrow))?"
                    r"|do\s+i\s+have\s+any\s+reminders(?:\s+(?:today|tomorrow))?"
                    r"|any\s+reminders", lowered):
        return ReminderIntent("list")

    # cancel
    m = re.fullmatch(r"(?:cancel|delete|remove|clear)\s+(?:the|my|that)?\s*(?P<q>.*?)\s*reminder"
                     r"(?:\s+(?:to|about|for)\s+(?P<q2>.+))?", text, re.I)
    if m:
        query = (m.group("q2") or m.group("q") or "").strip()
        if re.match(r"^(?:all|every|each)\b", query, re.I) or re.match(r"^(?:all|every)\b", m.group("q") or "", re.I):
            return None
        return ReminderIntent("cancel", query)

    # list items
    m = re.fullmatch(rf"(?:add|put)\s+(?P<items>.+?)\s+(?:to|on|onto)\s+(?:{_LIST_REF})", text, re.I)
    if m:
        return ReminderIntent("task_add", m.group("items").strip(" ,"))
    if re.fullmatch(rf"(?:what(?:'s| is| s)|whats)\s+on\s+(?:{_LIST_REF})"
                    rf"|what\s+do\s+i\s+(?:have|need)\s+on\s+(?:{_LIST_REF})"
                    rf"|(?:read|tell|give)(?:\s+me)?\s+(?:my|our)\s+(?:{_LIST_NAME}\s+)?list"
                    rf"|(?:read|tell|give|show)(?:\s+me)?\s+the\s+{_LIST_NAME}\s+list"
                    rf"|show(?:\s+me)?\s+(?:my|our)\s+(?:{_LIST_NAME}\s+)?list", lowered):
        return ReminderIntent("task_list")
    for pattern in (
        rf"(?:check|cross|tick|strike)\s+off\s+(?P<q>.+?)(?:\s+(?:from|on|off)\s+(?:{_LIST_REF}))?",
        rf"(?:check|cross|tick|strike)\s+(?P<q>.+?)\s+off(?:\s+(?:of\s+)?(?:{_LIST_REF}))?",
        rf"mark\s+(?P<q>.+?)\s+(?:as\s+)?(?:done|complete|completed|bought)\s+on\s+(?:{_LIST_REF})",
        rf"(?:take|remove|delete)\s+(?P<q>.+?)\s+(?:off|from)\s+(?:of\s+)?(?:{_LIST_REF})",
    ):
        m = re.fullmatch(pattern, text, re.I)
        if m:
            return ReminderIntent("task_done", m.group("q").strip(" ,"))
    return None


# Weather questions about where the person is. A question that names another place, another day
# ("this weekend", "yesterday") or anything off this list is left to the model and its tool.
_WEATHER_OPENERS = re.compile(
    r"^(?:(?:what(?:'s| is| s)|how(?:'s| is| s)|whats|hows)\s+(?:the\s+)?weather(?:\s+(?:forecast|report))?"
    r"|(?:what(?:'s| is| s)|how(?:'s| is| s)|whats|hows)\s+(?:the\s+)?forecast"
    r"|(?:what(?:'s| is| s)|whats)\s+it\s+like"
    r"|(?:what(?:'s| is| s)|whats)\s+the\s+(?:temperature|temp)"
    r"|(?:the\s+)?weather(?:\s+(?:forecast|report))?"
    r"|(?:is\s+it|will\s+it|is\s+it\s+going\s+to|is\s+it\s+gonna|are\s+we\s+(?:going|gonna)\s+to\s+get|are\s+we\s+gonna\s+get)"
    r"\s+(?:be\s+)?(?:rain|raining|rainy|snow|snowing|snowy|storm|stormy|sunny|cloudy|windy|hot|cold|warm|cool|chilly|nice|freezing)"
    r"|how\s+(?:cold|hot|warm|cool|chilly|windy)\s+(?:is\s+it|it\s+is)"
    r"|(?:do\s+i\s+need|should\s+i\s+(?:bring|take|wear|grab)|do\s+i\s+need\s+to\s+(?:bring|take|wear|grab))"
    r"\s+(?:an?\s+)?(?:umbrella|jacket|coat|raincoat|sweater|scarf|gloves|sunscreen|sunglasses))\b(.*)$", re.I)
_WEATHER_TAIL = frozenset(
    "right now currently at the moment today tonight tomorrow this morning afternoon evening night "
    "outside out there like here in my area around for going to be gonna it is".split())
_WEATHER_FILLER = re.compile(r"^(?:hey|ok|okay|so|and|well|um|uh|please|just|can you|could you|would you|"
                             r"can you tell me|could you tell me|tell me|i want to know|i'd like to know)\s+", re.I)


def parse_weather(utterance: str) -> WeatherIntent | None:
    """Read-only questions about the weather where the speaker is. Anything naming another place
    or day, a handoff, or a non-weather use of the words never matches."""
    text = " ".join(str(utterance or "").replace("\u2019", "'").replace(",", " ").strip().split()).rstrip("?.! ")
    for _ in range(3):
        stripped = _WEATHER_FILLER.sub("", text)
        if stripped == text:
            break
        text = stripped
    text = re.sub(r"^what\s+the\s+weather\s+is$", "what's the weather", text, flags=re.I)
    if not text or re.search(r"\bin\s+(?:here|there)\b", text, re.I):
        return None
    match = _WEATHER_OPENERS.match(text)
    if match is None:
        return None
    tail = match.group(match.lastindex).casefold().replace("'", " ").split()
    if any(word not in _WEATHER_TAIL for word in tail):
        return None
    words = " ".join(tail)
    if "tomorrow" in tail:
        when = "tomorrow"
    elif "tonight" in tail or "evening" in tail:
        when = "tonight"
    elif "today" in tail or "morning" in tail or "afternoon" in tail:
        when = "today"
    elif re.match(r"(?:will|is\s+it\s+going|is\s+it\s+gonna|are\s+we|do\s+i|should\s+i)", text, re.I) and "now" not in words:
        when = "today"
    else:
        when = "now"
    return WeatherIntent(when)


_TIME_FILLER = re.compile(r"^(?:hey|ok|okay|so|and|well|um|uh|please|can you tell me|could you tell me|tell me|"
                          r"can you|could you)\s+", re.I)
_TIME_ASK = re.compile(
    r"what(?:'s| is| s)\s+the\s+(?:current\s+)?time(?:\s+(?:is\s+it\s+)?(?:right\s+)?now)?"
    r"|what\s+time\s+is\s+it(?:\s+(?:right\s+)?now)?"
    r"|what(?:'s| is| s)\s+the\s+(?:current\s+)?date\s+and\s+time"
    r"|do\s+you\s+(?:have|know)\s+the\s+time", re.I)
_DATE_ASK = re.compile(
    r"what(?:'s| is| s)\s+(?:the|today's|todays)\s+(?:current\s+)?date(?:\s+today)?"
    r"|what(?:'s| is| s)\s+today's\s+date"
    r"|what\s+day\s+(?:is\s+it|is\s+today)(?:\s+today)?"
    r"|what\s+is\s+today|what(?:'s| s)\s+today|what(?:'s| is| s)\s+the\s+day(?:\s+today)?", re.I)


def parse_time(utterance: str) -> TimeIntent | None:
    """Plain "what time is it" / "what's the date" questions. Anything else (a store's hours, a meeting
    time, "set the time") never matches."""
    text = " ".join(str(utterance or "").replace("\u2019", "'").replace(",", " ").strip().split()).rstrip("?.! ")
    for _ in range(3):
        stripped = _TIME_FILLER.sub("", text)
        if stripped == text:
            break
        text = stripped
    text = re.sub(r"^tell me the time$", "what's the time", text, flags=re.I)
    if _TIME_ASK.fullmatch(text):
        return TimeIntent("time")
    if _DATE_ASK.fullmatch(text):
        return TimeIntent("date")
    return None


_MOOD_LOOK = re.compile(rf"(?:look|be)\s+(?:more\s+)?(?P<mood>{'|'.join(MOODS)})(?:\s+(?:now|please))?", re.I)
_MOOD_SET = re.compile(r"(?:set|change|switch)\s+(?:your|the)\s+(?:mood|expression)\s+(?:to|as)\s+(?:be\s+)?"
                       r"(?P<mood>[a-z]+)(?:\s+(?:now|please))?", re.I)


def parse_mood(utterance: str) -> MoodIntent | None:
    """"Look happy", "be playful", "set/change your mood to X". Only a mood set_mood accepts is taken from
    "look" and "be" ("look at this", "be quiet" are ordinary speech); "set your mood to X" names a mood on
    purpose, so an unknown X is reported."""
    text = " ".join(str(utterance or "").replace("\u2019", "'").replace(",", " ").strip().split()).rstrip("?.! ")
    for _ in range(3):
        stripped = _TIME_FILLER.sub("", text)
        if stripped == text:
            break
        text = stripped
    for pattern in (_MOOD_LOOK, _MOOD_SET):
        match = pattern.fullmatch(text)
        if match:
            mood = match.group("mood").casefold()
            return MoodIntent(mood, mood in MOODS)
    return None


_TRIVIA_LEAD = re.compile(
    r"^(?:(?:hey|ok|okay|yo|so|well|um|uh|please|can you|could you|can we|could we|let's|lets|let us|"
    r"we should|i want to|i wanna|i'd like to|want to|wanna)\s+)*", re.I)
_TRIVIA_ASK = re.compile(
    r"(?:(?:play|do|start|begin|have|try|run)\s+(?:an?\s+|some\s+|the\s+)?(?:(?:game|round)\s+of\s+)?"
    r"(?:trivia|quiz)(?:\s+(?:game|time|round))?"
    r"|(?:trivia|quiz)\s+(?:time|game|round)"
    r"|quiz\s+me(?:\s+(?:on\s+)?(?:anything|something))?"
    r"|(?:give|ask|tell|hit)\s+me\s+(?:an?\s+|another\s+|one\s+more\s+)?(?:trivia|quiz)\s+questions?"
    r"|(?:ask|give)\s+me\s+(?:an?\s+)?(?:trivia|quiz)\s+(?:question\s+)?please)"
    r"(?:\s+(?:please|now))?", re.I)


def parse_trivia(utterance: str) -> TriviaIntent | None:
    """A request to play or start trivia or a quiz ("let's play trivia", "quiz me", "give me a trivia
    question"), also after "hey" and one name word. A passing mention ("trivia night was fun") never matches."""
    text = " ".join(str(utterance or "").replace("\u2019", "'").replace(",", " ").strip().split()).rstrip("?.! ")
    text = _TRIVIA_LEAD.sub("", text)
    if _TRIVIA_ASK.fullmatch(text):
        return TriviaIntent()
    head, _, rest = text.partition(" ")  # one leading word may be the agent's name
    if rest and head.casefold() not in {"i", "we", "you", "they", "he", "she", "it"}:
        rest = _TRIVIA_LEAD.sub("", rest)
        if _TRIVIA_ASK.fullmatch(rest):
            return TriviaIntent()
    return None


_HOME_VAGUE = frozenset("it that this them those these everything all".split())
_HOME_QUERIES = tuple(re.compile(p, re.I) for p in (
    r"(?:please\s+)?is\s+(?:the\s+)?(?P<e>.+?)\s+(?:on|off)",
    r"(?:please\s+)?(?:check|see|tell\s+me)\s+(?:if|whether)\s+(?:the\s+)?(?P<e>.+?)\s+(?:is\s+)?(?:on|off)",
    r"(?:please\s+)?what(?:'s|\s+is)\s+the\s+(?:state|status)\s+of\s+(?:the\s+)?(?P<e>.+?)",
    r"(?:please\s+)?what\s+(?:state|status)\s+is\s+(?:the\s+)?(?P<e>.+?)(?:\s+in)?"))


def parse_home_query(utterance: str) -> str | None:
    """The device named in a Home Assistant state question ("is the porch light on", "check if X is off",
    "what's the state of X"); None for anything else. Control commands never match."""
    text = " ".join(str(utterance or "").replace("\u2019", "'").replace(",", " ").strip().split()).rstrip("?.! ")
    for _ in range(3):
        stripped = _TIME_FILLER.sub("", text)
        if stripped == text:
            break
        text = stripped
    for pattern in _HOME_QUERIES:
        match = pattern.fullmatch(text)
        if match:
            entity = match.group("e").strip()
            words = entity.casefold().split()
            if not entity or entity.casefold() in _HOME_VAGUE or words[0] in _HOME_VAGUE or len(words) > 5:
                return None
            return entity
    return None


def parse_target_query(utterance: str) -> str | None:
    """Return only the recognized category or named target from an utterance."""
    text = " ".join(str(utterance or "").strip().split())
    for pattern, _kinds in _TARGETS:
        match = pattern.search(text)
        if match:
            return match.group(0).casefold()
    return None


def parse_picture(utterance: str) -> str | None:
    """Extract an explicit make/draw request; display/search requests do not match."""
    text = " ".join(str(utterance or "").strip().split())
    if re.match(r"^(?:please\s+)?(?:don't|do not|never)\s+(?:make|draw|paint|generate|create)\b", text, re.I):
        return None
    if re.search(r"\b(?:show|find|search\s+for)\b", text, re.I):
        return None
    match = _PICTURE_REQUEST.search(text)
    idea = match.group("idea").strip(" \t,.;:") if match else ""
    if match and match.group("form").casefold() in {"picture", "image"}:
        modifiers = match.group("modifiers").strip()
        if modifiers:
            article = re.match(r"^(a|an|some|the|my|your|his|her|our|their|this|that|these|those)\s+(.+)$", idea, re.I)
            if article:
                idea = f"{article.group(1)} {modifiers} {article.group(2)}"
            else:
                idea = f"a {modifiers} {idea}"
    return idea or None


def parse_media(utterance: str) -> tuple[str, str] | None:
    """A make-a-song / short-video / GIF request -> (kind, idea), kind in song|video|gif. "instrumental"
    stays in the idea when said. Display/search requests ("show me a video of ...") do not match."""
    text = " ".join(str(utterance or "").strip().split())
    if re.match(r"^(?:please\s+)?(?:don't|do not|never)\s+(?:make|create|generate|write|compose)\b", text, re.I):
        return None
    if re.search(r"\b(?:show|find|search\s+for)\b", text, re.I):
        return None
    match = _MEDIA_REQUEST.search(text) or _MEDIA_GIFT.search(text)
    idea = match.group("idea").strip(" \t,.;:") if match else ""
    if not idea:
        return None
    if "instrumental" in match.group("mods").casefold() and "instrumental" not in idea.casefold():
        idea = "instrumental " + idea
    return _MEDIA_KIND[match.group("form").casefold()], idea


_CONFIRM_BAD = re.compile(r"\b(?:no|don'?t|not|wait)\b", re.I)
_CONFIRM_YES = re.compile(r"(?:yes|yeah|yep|yup|sure|ok|okay|go\s+ahead|do\s+it|please\s+do|send\s+it)", re.I)
_CONFIRM_YES_ALL = re.compile(rf"^(?:(?:{_CONFIRM_YES.pattern}|please|thanks|thank\s+you|now)(?:\s+|$))+$", re.I)
_CONFIRM_NO = re.compile(r"^(?:no|nope|don'?t|do\s+not|cancel|never\s*mind|stop|not\s+now)\b", re.I)


def parse_confirmation(utterance: str) -> str | None:
    """A short spoken answer to the server's "should I hand that off?" question: "yes", "no" or None.
    The whole utterance must be at most 6 words; a yes also may not contain no / don't / not / wait."""
    text = re.sub(r"[^\w\s']", " ", str(utterance or "").casefold().replace("\u2019", "'"))
    text = " ".join(text.split())
    if not text or len(text.split()) > 6:
        return None
    if not _CONFIRM_BAD.search(text) and _CONFIRM_YES_ALL.match(text) and _CONFIRM_YES.search(text):
        return "yes"
    if _CONFIRM_NO.match(text):
        return "no"
    return None


def parse_followup(utterance: str) -> FollowUp | None:
    text = " ".join(str(utterance or "").casefold().strip().split())
    from .agent_names import agent_names as configured_agent_names
    agent_names = [name.casefold() for name in configured_agent_names()]
    agent_names.append("agent")
    agent_pattern = "|".join(re.escape(name) for name in sorted(agent_names, key=len, reverse=True))
    if re.search(rf"\b(?:show|send|display)\s+(?:me\s+)?(?:the\s+)?(?:{agent_pattern})(?:'s)?\s+(?:result|answer|card)\b", text):
        return FollowUp("agent_result")
    if re.search(r"\b(?:show|send|display) (?:me )?(?:the )?list\b", text):
        return FollowUp("list")
    if re.search(r"\b(?:where is it|how do i get there|how far is (?:it|the|number))\b", text):
        ordinal = _ordinal_in(text)
        return FollowUp("direction", ordinal)
    if re.fullmatch(r"number (?:one|two|three|four|five|1|2|3|4|5)", text):
        return FollowUp("detail", _ordinal_in(text))
    if re.search(r"\b(?:tell me more|tell me about|more about|details about|what about)\b", text):
        ordinal = _ordinal_in(text)
        if ordinal is not None:
            return FollowUp("detail", ordinal)
    if re.search(r"\b(?:the )?(?:first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th) (?:one|place|spot)\b", text):
        return FollowUp("detail", _ordinal_in(text))
    return None


def _ordinal_in(text: str) -> int | None:
    match = re.search(r"\b(first|1st|one|second|2nd|two|third|3rd|three|fourth|4th|four|fifth|5th|five)\b", text)
    return _ORDINAL.get(match.group(1)) if match else None


_HISTORY_V = r"(?:talk(?:ed)?|discuss(?:ed)?|chat(?:ted)?|speak|spoke(?:n)?|mention(?:ed)?|go(?:ne)?\s+over|cover(?:ed)?|bring(?:ing)?\s+up|brought\s+up)"
_HISTORY_SAY = r"(?:say|said|tell|told)"
_HISTORY_WHEN = r"(?:yesterday|last\s+(?:night|week|month|time|session)|earlier|before|previously|the\s+other\s+day|(?:this|that)\s+(?:morning|week)|a\s+(?:while|week|month)\s+ago|(?:days?|weeks?|months?)\s+ago)"
# Measured cue (no bare "remember", no decide/decided, no present-tense "do we talk").
_HISTORY = re.compile(r"""\b(?:
   (?:did|have|had)\s+(?:we|i)\s+(?:ever\s+|already\s+|previously\s+)?%(V)s
 | what\s+(?:did|have|had)\s+(?:we|i)\s+(?:ever\s+|already\s+)?(?:%(V)s|%(S)s)\s+(?:about|before|earlier|last|yesterday|when|regarding)
 | (?:remember|recall)\s+what\s+(?:we|i)\s+(?:%(V)s|%(S)s)
 | what\s+(?:were|are)\s+we\s+(?:talking|discussing|chatting)\s+about\s+(?:%(W)s)
 | (?:remember|recall)\s+when\s+(?:we|i)\b
 | do\s+you\s+(?:remember|recall)\s+(?:when|what\s+(?:we|i)|the\s+time|us)\b
 | last\s+time\s+(?:we|i)\s+(?:%(V)s|met)
 | when\s+(?:did|was)\s+(?:the\s+last\s+time\s+)?(?:we|i)\s+(?:last\s+|first\s+)?%(V)s
 | when\s+did\s+(?:we|i)\s+(?:last|first)\s+\w+
 | what\s+did\s+(?:we|i)\s+(?:do|work\s+on|build|fix|try|ask)\s+(?:%(W)s)
 | (?:%(W)s)\s+(?:you|i|we)\s+(?:%(S)s|%(V)s)\b
 | (?:you|i)\s+(?:%(S)s|mentioned)\s+(?:something\s+)?(?:%(W)s)
 | we\s+(?:talked|spoke|discussed|chatted|mentioned|went\s+over|covered)\s+(?:about|before|earlier|last)
 | (?:our|that|the)\s+(?:last|previous|earlier)\s+(?:conversation|chat|session|talk)
)\b""" % dict(V=_HISTORY_V, S=_HISTORY_SAY, W=_HISTORY_WHEN), re.I | re.X)


def parse_history(text: str) -> bool:
    """True when the words ask about a past conversation (what we said or did before)."""
    return bool(_HISTORY.search(str(text or "")))
