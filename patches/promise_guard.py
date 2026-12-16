"""Detect when a finished reply ends by announcing unfinished work.

This is intentionally independent of the speech-to-speech package so the
same rule can be tested with a small text corpus and no model dependencies.
"""

from __future__ import annotations

import re

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_ACKNOWLEDGEMENT = re.compile(
    r"\b(?:keep (?:that|it) in mind|make sure to|remember|do better next time|"
    r"do it differently next time|stick to|take (?:that|it) into account)\b",
    re.IGNORECASE,
)
_ACTION = re.compile(
    r"\b(?:get|find|try|re-?run|recheck|pull|pulling|look(?:ing)?(?:\s+up|\s+for|\s+at)?|"
    r"check|checking|grab|grabbing|come up with|think of|fix|redo|do|search|tell|"
    r"see if I can|figure out|verify|confirm|fetch|fetching|locate|open|read|watch|"
    r"compare|inspect|calculate|make|making|dig|digging|whip|whipping)\b",
    re.IGNORECASE,
)
_PROMISE_START = re.compile(
    r"(?:let me\b|i'll\b|i will\b|i(?:'m| am)(?: going to)?\b|"
    r"give me a (?:sec(?:ond)?|moment)\b|one (?:sec(?:ond)?|moment)\b|"
    r"hold on\b|hang on\b)",
    re.IGNORECASE,
)
_OFFER_OR_COMPLETED = re.compile(
    r"(?:\blet me know\s+(?:if|whether|when|what|how)\b|"
    r"\b(?:do you|would you) want me to\b|"
    r"\bif you(?:'d| would) like\s*,\s*i can\b|"
    r"\bif you want\s*,\s*i can\b|"
    r"\bget back to you\b|"
    r"\bdo my best to\b|"
    r"\blet me see what you think\b|"
    r"\blet me get to the point\s*:|"
    r"\blet me tell you about\b[^:]*:\s*\S|"
    r"\bi'll tell you a joke\s*:\s*\S)",
    re.IGNORECASE,
)
_HOLD_ONLY = re.compile(
    r"^(?:one (?:sec(?:ond)?|moment)|give me a (?:sec(?:ond)?|moment)|hold on|hang on)[,.! ]*$",
    re.IGNORECASE,
)
_PROGRESSIVE_FRAGMENT = re.compile(
    r"^(?:looking|checking|grabbing|getting|finding|pulling|fetching|digging|making|whipping)\b",
    re.IGNORECASE,
)


def ends_with_unkept_promise(text: str) -> bool:
    """Return True if the last sentence announces an action still to do.

    Callers decide whether tools ran; this function only classifies the text.
    Acknowledgements and already-delivered actions do not count.
    """
    text = text.replace("’", "'")
    sentences = [sentence.strip() for sentence in _SENTENCE_SPLIT.split(text.strip()) if sentence.strip()]
    if not sentences:
        return False
    last = sentences[-1].strip().strip("\"'“”‘’")
    if _OFFER_OR_COMPLETED.search(last):
        return False
    start = _PROMISE_START.search(last)
    if start is None:
        if len(sentences) > 1 and _HOLD_ONLY.fullmatch(sentences[-2].strip()):
            return bool(_PROGRESSIVE_FRAGMENT.match(last))
        return False
    if _ACKNOWLEDGEMENT.search(last):
        return False
    after_start = last[start.end():]
    if not after_start.strip(" ,.!?;:") and re.match(
        r"(?:give me a (?:sec(?:ond)?|moment)|one (?:sec(?:ond)?|moment)|hold on|hang on)",
        last[start.start():], re.IGNORECASE
    ):
        return True
    return bool(_ACTION.search(after_start))
