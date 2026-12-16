"""Deterministic, service-free policy for extracting owner memories."""
from __future__ import annotations

import json
import re
import unicodedata
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo
from typing import Any

from .memory_store import _is_style, _normalized, _terms, date_end_timestamp, env_seconds


# Keep these in sync with the server tool registry. These tools describe a
# mode/persona/voice change or device mechanics, not durable user information.
SKIP_TOOLS = frozenset({
    "skill_mode", "design_voice", "save_voice", "restore_voice",
    "get_device_battery", "set_mood",
})
VOICE_CHECK = re.compile(r"\b(?:can you hear me|testing|your voice|talking like|mic check|did you get your voice)\b", re.I)
_DATE_CUES = re.compile(r"\b(today|tonight|tomorrow|yesterday|this week|next week)\b", re.I)
_TEMP_CUES = re.compile(r"\b(?:currently|right now|this week|tonight|tomorrow|today|staying at|traveling|travelling|going home)\b", re.I)
_IN_CITY = re.compile(r"\bI[' ]?m in\s+[A-Z][\w'-]*(?:[ ,]+[A-Z][\w'-]*)*\b")
_ABOUT_ASSISTANT = re.compile(r"\b(?:assistant|AI|you)\s+is\s+called\b|\brefers?\s+to\s+(?:the\s+)?(?:assistant|AI|you)\s+as\b", re.I)
# A fact about the owner needs the owner speaking about themselves: a first-person word, or a reply that agrees
# with what the assistant just said. Garbled speech, banter and read-backs have neither.
_FIRST_PERSON = re.compile(r"\b(?:I|I'm|I've|I'd|I'll|me|my|mine|myself|we|we're|our|ours|us)\b", re.I)
_AGREEING = re.compile(r"^\W*(?:yes|yeah|yep|yup|exactly|totally|definitely|absolutely|true|right|same|agreed)\b", re.I)
_NAME_FACT = re.compile(r"\bowner(?:'s)?\s+(?:first\s+|last\s+|full\s+)?name\b|\bowner\s+(?:is\s+)?(?:called|named|goes\s+by)\b|\bcall\s+the\s+owner\b", re.I)
_NAMING_FRAME = re.compile(r"\bmy\s+(?:first\s+|last\s+|full\s+)?name(?:'s|\s+is)\b|\bname's\b|\bcall\s+me\b|\bI'm\s+called\b|\bI\s+go\s+by\b", re.I)
# "you gave me X, now you're giving me Y": a complaint about an answer, not a fact about the owner.
_COMPLAINT = re.compile(r"\byou(?:'re|\s+are|\s+were|\s+just)?\s+(?:\w+\s+)?(?:gave|give|giving|told|telling|showed|showing|sent|sending|said|saying|found|got|getting|brought|bringing)\s+me\b", re.I)


_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def _first_json_array(text: str) -> list[Any]:
    text = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", text or "", flags=re.I | re.S)
    text = re.sub(r"```(?:json)?\s*|```", "", text, flags=re.I)
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char == "[":
            try:
                value, _ = decoder.raw_decode(text[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(value, list): return value
    raise ValueError("no JSON array in extraction response")


def parse_candidates(raw: str) -> list[dict]:
    value = _first_json_array(raw)
    return [x for x in value if isinstance(x, dict)]


def _kept_turns(turns: list[dict]) -> list[dict]:
    kept = []
    for turn in turns:
        tools = {str(x).casefold() for x in (turn.get("tools") or [])}
        text = str(turn.get("text") or "")
        if tools & SKIP_TOOLS or VOICE_CHECK.search(text):
            continue
        kept.append({"text": text, "tools": sorted(tools), "prev_reply": str(turn.get("prev_reply") or "")})
    return kept


def build_messages(turns: list[dict], snapshot: list[dict], now: float, tz: str) -> list[dict]:
    kept = _kept_turns(turns)
    if not kept: return []
    zone = ZoneInfo(tz)
    today = datetime.fromtimestamp(now, zone).date()
    snapshot = [{k: row.get(k) for k in ("id", "text", "kind", "source")} for row in snapshot]
    prompt = (
        f"Today is {today.strftime('%A, %B %-d, %Y')} in {tz}. Extract at most five owner memories from the user turns. "
        "Write facts in the third person and dates as absolute dates. Leave out anything about the assistant, comedy bits, "
        "and complaints about the conversation. Any prev_reply is context only, never a source of facts. "
        "temporary is for things true only now or for a trip; style is how the owner "
        "wants to be talked to. Every item must quote supporting user words in evidence. Return [] when nothing qualifies. "
        'Return only JSON: [{"text":"...","tier":"core|fact","kind":"style|lasting|temporary",'
        '"valid_until":"YYYY-MM-DD|null","evidence":"verbatim user quote","replaces_id":null}].\n'
        "Existing memories (active and suggested): " + json.dumps(snapshot, ensure_ascii=False) + "\n"
        "Turns: " + json.dumps(kept, ensure_ascii=False)
    )
    return [{"role": "system", "content": "Extract only grounded owner memories as strict JSON."},
            {"role": "user", "content": prompt}]


def _norm_quote(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(_PUNCT.sub(" ", text).split())


def decide(candidates: list[dict], turns: list[dict], store_rows: list[dict], now: float, tz: str,
           blocked_names: set[str]) -> list[dict]:
    kept = _kept_turns(turns)
    evidence_pool = [_norm_quote(t["text"]) for t in kept]
    zone = ZoneInfo(tz)
    decisions = []
    for candidate in candidates[:5]:
        text = str(candidate.get("text") or "").strip()
        evidence = str(candidate.get("evidence") or "").strip()
        normalized_evidence = _norm_quote(evidence)
        item = {"op": "drop", "reason": "invalid candidate", "text": text,
                "tier": candidate.get("tier", "fact"), "kind": candidate.get("kind", "lasting"),
                "valid_until": None, "evidence": evidence, "replaces_id": candidate.get("replaces_id")}
        if not text: decisions.append(item); continue
        if not normalized_evidence or len(normalized_evidence) < 2 or not any(normalized_evidence in turn for turn in evidence_pool):
            item["reason"] = "evidence not found"; decisions.append(item); continue
        if _ABOUT_ASSISTANT.search(text) or any(re.search(r"(?<!\w)" + re.escape(n).replace(r"\ ", r"\s+") + r"(?!\w)", text, re.I) for n in blocked_names if n):
            item["reason"] = "blocked name or assistant fact"; decisions.append(item); continue
        kind = candidate.get("kind") if candidate.get("kind") in ("style", "lasting", "temporary") else "lasting"
        source_text = " ".join(t["text"] for t in kept if normalized_evidence in _norm_quote(t["text"]))
        if _TEMP_CUES.search(source_text) or _IN_CITY.search(source_text): kind = "temporary"
        dedup_text = text
        text = absolutize_dates(text, now, tz)
        valid_until = candidate.get("valid_until") if kind == "temporary" else None
        if isinstance(valid_until, str):
            try: valid_until = date_end_timestamp(valid_until, tz)
            except ValueError: valid_until = None
        if re.search(r"\btomorrow\b", source_text, re.I):
            tomorrow = datetime.fromtimestamp(now, zone).date() + timedelta(days=1)
            valid_until = date_end_timestamp(tomorrow.isoformat(), tz)
        if kind == "temporary":
            if valid_until is None or valid_until <= now:
                valid_until = now + min(env_seconds("VOICE_MEMORY_TEMP_DAYS", 3.0), 30.0) * 86400
        else:
            valid_until = None
        duplicate = False
        target = None
        matching_suggestion = None
        terms = set(_terms(dedup_text))
        for row in store_rows:
            if row.get("status", "active") not in ("active", "suggested") or row.get("tier", "fact") != ("core" if kind == "style" else "fact"):
                continue
            other = set(_terms(str(row.get("text") or "")))
            overlap = len(terms & other) / max(1, len(terms | other))
            if _normalized(dedup_text) == _normalized(str(row.get("text") or "")) or (terms and terms <= other) or (overlap >= .8 and len(terms) <= len(other)):
                if (row.get("status") == "suggested" and row.get("supersedes") is None and kind == "lasting"
                        and row.get("created") is not None and now - float(row["created"]) > env_seconds("VOICE_MEMORY_SESSION_GAP_S", 1800.0)):
                    matching_suggestion = row
                else:
                    duplicate = True; break
            if (row.get("id") == candidate.get("replaces_id") or overlap >= .8) and row.get("source") in ("said", "model", "panel"):
                target = row
        item.update(text=text, kind="style" if kind != "temporary" and _is_style(text) else kind,
                    tier="core" if kind != "temporary" and (kind == "style" or _is_style(text)) else "fact", valid_until=valid_until,
                    reason="already remembered" if duplicate else "protected target" if target else "")
        if item["kind"] != "style" and not duplicate:
            gate = ("complaint about an answer" if _COMPLAINT.search(source_text)
                    else "not about the owner" if not (_FIRST_PERSON.search(source_text) or _AGREEING.search(source_text))
                    else "no naming frame" if _NAME_FACT.search(text) and not _NAMING_FRAME.search(source_text)
                    else "")
            if gate:
                item.update(op="drop", reason=gate); decisions.append(item); continue
        if matching_suggestion and not duplicate:
            item.update(op="save", reason="confirmed in a later conversation", replaces_id=matching_suggestion["id"])
        elif duplicate:
            item["op"] = "drop"
        elif target:
            item.update(op="suggest", replaces_id=target.get("id"))
        elif kind in ("temporary", "style") or _is_style(text):
            item["op"] = "save"
        else:
            item["op"] = "suggest"
        decisions.append(item)
    return decisions


def absolutize_dates(text: str, now: float, tz: str) -> str:
    zone = ZoneInfo(tz)
    today = datetime.fromtimestamp(now, zone).date()
    def replace(match: re.Match) -> str:
        cue = match.group(0).casefold()
        if cue == "this week":
            monday = today - timedelta(days=today.weekday())
            return f"the week of {monday.strftime('%b %-d, %Y')}"
        if cue == "next week":
            monday = today - timedelta(days=today.weekday()) + timedelta(days=7)
            return f"the week of {monday.strftime('%b %-d, %Y')}"
        day = today + timedelta(days={"tomorrow": 1, "yesterday": -1}.get(cue, 0))
        return f"on {day.strftime('%a %b %-d, %Y')}"
    return _DATE_CUES.sub(replace, text)
