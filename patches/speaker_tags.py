"""Speaker tags: one answer spoken by several voices.

A persona may declare speakers (a name -> voice id map). The model is asked to begin each
speaker's part with ``[Name]`` at a sentence start; this module turns the streamed reply into
``Segment``s of (speaker, text) with the tags removed, so each segment can be synthesised in its
own voice and the client told who is talking.

The rule this module exists to keep: **no bracket is ever spoken.** The model will not always
write the tag the way it was asked (spacing, case, a colon, markdown stars, mid-sentence, split
across two streamed chunks, never closed), so every shape is handled, and anything left over that
still has a bracket in it loses the bracket. Sound tags the affect lane hands to TTS on purpose
(``VOICE_AFFECT_TAGS``) are the one exception and pass through untouched.

Stdlib only (no ``speech_to_speech`` import), like ``voice_affect.py``: importable and testable
standalone.
Spec: docs/plans/device-persona-tier_spec.md §3 (maintainer notes, not in the public export).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

MAX_SPEAKERS = 6
_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 '.\-]{0,23}")
# A held opener longer than this was never a tag (an aside that opened a bracket and kept going):
# it is released as speech, minus the bracket.
_HOLD_BOUND = 60
_AFTER_TAG_RE = re.compile(r"^\s*\**\s*[:\-–—]?\s*")
_WS_RE = re.compile(r"\s+")
_SENTENCE_END = ".!?\u2026\n"
# Full-width and CJK brackets the model may use instead of ASCII ones.
_BRACKETS = str.maketrans({
    "\u3010": "[", "\u3011": "]",  # 【】
    "\uff3b": "[", "\uff3d": "]",  # ［］
    "\u3014": "[", "\u3015": "]",  # 〔〕
    "\u3008": "[", "\u3009": "]",  # 〈〉
    "\u300a": "[", "\u300b": "]",  # 《》
    "\u300c": "[", "\u300d": "]",  # 「」
    "\u300e": "[", "\u300f": "]",  # 『』
})


def valid_name(name: Any) -> bool:
    """A speaker name: 1-24 letters, digits, spaces, apostrophes, full stops or hyphens, starting
    with a letter or digit."""
    return isinstance(name, str) and bool(_NAME_RE.fullmatch(name))


def rule_line(names: Iterable[str]) -> str:
    """The generic instruction appended to a persona that declares speakers. ``""`` for none."""
    names = [n for n in names if n]
    if not names:
        return ""
    return (
        f"Several voices speak in your replies: {', '.join(names)}. Begin each one's part with "
        f"its name in square brackets at the start of a sentence, like [{names[0]}]. "
        "Write the names exactly as listed. The bracketed name is never spoken aloud, so after it write "
        "that speaker's own words, as that speaker talking in the first person, "
        f"like [{names[0]}] I want to blast it! Never use the bracket in place of a name inside a "
        "sentence about someone: a voice only speaks when its own part begins with its tag."
    )


@dataclass(frozen=True)
class Segment:
    """One stretch of speech by one speaker. ``name`` is a declared speaker, or None for the
    persona's own voice (untagged text or an unknown name). ``cue`` is True when the client should
    be told who is speaking before this segment's audio: the first segment of the turn and every
    change of speaker."""

    name: str | None
    text: str
    cue: bool


class SpeakerCue:
    """Audio-queue marker: tell the clients who speaks the audio that follows. Carries the
    generation of the reply it belongs to, so a cancelled reply's cue is dropped like its audio."""

    __slots__ = ("name", "cancel_generation")

    def __init__(self, name: str | None, cancel_generation: int | None = None) -> None:
        self.name = name
        self.cancel_generation = cancel_generation

    def frame(self) -> dict[str, Any]:
        return {"type": "speaker", "name": self.name}

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"SpeakerCue({self.name!r}, gen={self.cancel_generation!r})"


def _squash(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


class SpeakerTagTracker:
    """Per-turn parser. Feed each streamed chunk; call ``finish()`` at the end of the turn."""

    def __init__(self, names: Iterable[str], keep: Iterable[str] = ()) -> None:
        self._names = {n.casefold(): n for n in names if n}
        self._names_nospace = {n.replace(" ", "").casefold(): n for n in self._names.values()}
        self._keep = frozenset(keep)
        self._speaker: str | None = None
        self._cued = False
        self._last_cued: str | None = None
        self._held = ""
        self._held_at_start = False
        alts = "|".join(re.escape(n) for n in sorted(self._names.values(), key=len, reverse=True))
        if alts:
            bare = r"\**\s*(?P<n>" + alts + r")\s*\**\s*[:\]](?=\s|$)"
            self._bare_start = re.compile(r"^\s*" + bare, re.IGNORECASE)
            self._bare_mid = re.compile(r"(?<=[.!?])\s+" + bare, re.IGNORECASE)
            self._paren_re = re.compile(r"\uff08\s*(?P<n>" + alts + r")\s*\uff09", re.IGNORECASE)
        else:
            self._bare_start = self._bare_mid = self._paren_re = None

    # ── public ──────────────────────────────────────────────────────────

    def feed(self, text: str) -> list[Segment]:
        text = self._normalise(text or "")
        if self._held:
            joiner = " " if self._held.rstrip()[-1:] in ".!?" else ""
            buf = self._held + joiner + text
            self._held = ""
            at_start = self._held_at_start
        else:
            buf = text
            at_start = True  # a streamed chunk is a sentence
        return self._emit(self._scan(buf, at_start))

    def finish(self) -> list[Segment]:
        """End of the reply: an opener that never closed was not a tag; its words are spoken,
        the bracket is not."""
        held, self._held = self._held, ""
        if not held:
            return []
        return self._emit([("text", held[1:])])

    # ── internals ───────────────────────────────────────────────────────

    def _normalise(self, text: str) -> str:
        """Full-width and CJK brackets become ASCII ones (so they are parsed, and never spoken).
        Full-width parentheses count as a tag only around a declared name; around anything else
        they are dropped and the words kept."""
        text = text.translate(_BRACKETS)
        if "\uff08" in text or "\uff09" in text:
            if self._paren_re is not None:
                text = self._paren_re.sub(lambda m: "[" + m.group("n") + "]", text)
            text = text.replace("\uff08", " ").replace("\uff09", " ")
        return text

    def _scan(self, buf: str, at_start: bool) -> list[tuple[str, Any]]:
        """Split ``buf`` into ("text", str) and ("switch", name) pieces, holding back an unclosed
        opener at the end. ``at_start``: ``buf`` begins at a sentence start."""
        pieces: list[tuple[str, Any]] = []
        i = 0
        first = True
        after_switch = False
        while True:
            o = buf.find("[", i)
            if o == -1:
                self._text_piece(pieces, buf[i:], first and at_start)
                break
            self._text_piece(pieces, buf[i:o], first and at_start)
            before = buf[:o].rstrip(" \t*")
            starts = (before == "" and at_start) or before[-1:] in _SENTENCE_END or (
                after_switch and buf[i:o].strip(" \t*") == "")
            first = False
            close = buf.find("]", o + 1)
            nested = buf.find("[", o + 1)
            if close == -1:
                rest = buf[o:]
                if len(rest) <= _HOLD_BOUND:
                    self._held = rest
                    self._held_at_start = starts
                else:
                    self._text_piece(pieces, rest[1:], False)
                break
            if nested != -1 and nested < close:
                # A lone opener before another bracket: drop the bracket, keep any words.
                self._text_piece(pieces, buf[o + 1:nested], False)
                i = nested
                continue
            after_switch = self._tag_piece(pieces, buf[o + 1:close], starts)
            i = close + 1
        return pieces

    def _tag_piece(self, pieces: list[tuple[str, Any]], content: str, starts: bool) -> bool:
        """A declared name at a sentence start switches the speaker. Anything else in brackets is
        words: kept, minus the brackets. Returns True for a switch."""
        raw = content.strip().strip("*").strip().rstrip(":").strip()
        if raw in self._keep:
            pieces.append(("keep", "[" + raw + "]"))
            return False
        name = self._names.get(raw.casefold()) or self._names_nospace.get(raw.replace(" ", "").casefold())
        if name is not None and starts:
            pieces.append(("switch", name))
            pieces.append(("after_tag", None))
            return True
        pieces.append(("text", raw))
        return False

    def _text_piece(self, pieces: list[tuple[str, Any]], text: str, at_start: bool) -> None:
        if not text:
            return
        if pieces and pieces[-1][0] == "after_tag":
            text = _AFTER_TAG_RE.sub("", text, count=1)
        if self._bare_start is not None:
            if at_start:
                m = self._bare_start.match(text)
                if m:
                    pieces.append(("switch", self._names[m.group("n").casefold()]))
                    text = _AFTER_TAG_RE.sub("", text[m.end():], count=1)
            while True:
                m = self._bare_mid.search(text)
                if not m:
                    break
                pieces.append(("text", text[:m.start()]))
                pieces.append(("switch", self._names[m.group("n").casefold()]))
                text = _AFTER_TAG_RE.sub("", text[m.end():], count=1)
        pieces.append(("text", text))

    def _emit(self, pieces: list[tuple[str, Any]]) -> list[Segment]:
        out: list[Segment] = []
        run: list[str] = []

        def close_run() -> None:
            text = _squash(" ".join(run))
            run.clear()
            if not text:
                return
            cue = (not self._cued) or self._last_cued != self._speaker
            self._cued = True
            self._last_cued = self._speaker
            out.append(Segment(self._speaker, text, cue))

        for kind, value in pieces:
            if kind == "switch":
                close_run()
                self._speaker = value
            elif kind == "text":
                # Whatever bracket is left at this point is debris: never speak it.
                run.append(value.replace("[", " ").replace("]", " ").rstrip("*") if value else "")
            elif kind == "keep":
                run.append(value)
            # "after_tag" is only a marker for _text_piece
        close_run()
        return out


# ── lint ────────────────────────────────────────────────────────────────

# Speech and narration-of-speech verbs: right after a declared name they make the persona text narrate
# that voice ("Bo wants the pizza", "Ada says...") instead of writing its lines. Descriptions such as
# "Ada is the main voice" are fine and deliberately not matched.
_NARRATION_VERBS = (
    "says", "said", "wants", "wanted", "thinks", "thought", "yells", "yelled", "shouts", "shouted",
    "asks", "asked", "adds", "added", "replies", "replied", "answers", "answered", "insists", "insisted",
    "claims", "claimed", "mutters", "muttered", "grumbles", "grumbled", "screams", "screamed",
    "roars", "roared", "whispers", "whispered", "sighs", "sighed", "laughs", "laughed", "snaps",
    "snapped", "responds", "responded", "exclaims", "exclaimed", "declares", "declared", "speaks", "spoke",
)
_BRACKET_WORD_RE = re.compile(r"\[([^\[\]\n]{1,40})\]")


def lint(text: str, names: Iterable[str], sounds: Iterable[str] = ()) -> list[str]:
    """Warnings about a multi-voice persona text, in plain English. Pure; never refuses anything.

    ``names`` are the declared speakers, ``sounds`` the inline sound tags that may legitimately
    appear in brackets (with or without the brackets). No declared speakers, no warnings.
    """
    declared = [n for n in names if n]
    if not declared or not isinstance(text, str):
        return []
    warnings: list[str] = []
    known = {n.casefold() for n in declared}
    allowed_sounds = {s.strip().strip("[]").strip().casefold() for s in sounds if s}
    verbs = "|".join(_NARRATION_VERBS)
    for name in declared:
        own_tag = re.compile(r"^\s*\[\s*" + re.escape(name) + r"\s*\]", re.IGNORECASE)
        pattern = re.compile(r"(?<![\[\w])" + re.escape(name) + r"\s+(?:" + verbs + r")\b", re.IGNORECASE)
        narrates = None
        for line in text.splitlines():
            if own_tag.match(line):
                continue  # a part written in that voice's own tag is its line, not narration of it
            narrates = pattern.search(line)
            if narrates:
                break
        if narrates:
            warnings.append(
                f"The text narrates {name} (\"{narrates.group(0)}\"). Write {name}'s lines as tagged "
                f"first-person speech like [{name}] I want to..., or the model may speak the name "
                "aloud instead of switching voice."
            )
        if not re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.IGNORECASE):
            warnings.append(
                f"{name} is declared as a speaker but the text never mentions {name}, so the model "
                "has no idea who that voice is."
            )
    seen: set[str] = set()
    for match in _BRACKET_WORD_RE.finditer(text):
        word = match.group(1).strip()
        key = word.casefold()
        if not word or key in known or key in allowed_sounds or key in seen:
            continue
        seen.add(key)
        warnings.append(
            f"[{word}] in the text is not a declared voice or a sound tag, so it would be kept as a "
            f"spoken word. Declare {word} as a speaker or remove the brackets."
        )
    return warnings
