"""Small, reversible SQLite store for owner memory."""
from __future__ import annotations

import os
import functools
import json
import logging
import re
import shutil
import sqlite3
import threading
import time
import unicodedata
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

DEFAULT_DB = "~/.local/share/patchbay/memory.sqlite"
CORE_CAP = 3200
FACT_CAP = 2000
BM25_RANK_THRESHOLD = -3.0
MAX_TEXT = 300
_STOP = frozenset("a about actually after again all also am an and any are as at be because been before being between both but by can could did do does doing done down during each even every few for from get gets getting give go going got had has have he her here hers him his how i if in into is it its just know like many may me might more most much must my near need no nor not of off on once one only or other our out over own really said same see several she should since so some such tell than that the their them then there these they thing think this those through to too under until up use very want was way we well were what when where which while who why will with would you your".split())
_WORD = re.compile(r"[\w']+", re.UNICODE)
logger = logging.getLogger(__name__)
_timezone_warning_logged = False
_URL = re.compile(r"(?:https?://|www\.)", re.I)
_DOMAIN = re.compile(r"(?<![\w@])(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+(?:[a-z]{2,63})(?:/[^\s]*)?(?![\w])", re.I)
_SECRET = re.compile(r"(?:\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16})\b|\b\d{3}-\d{2}-\d{4}\b)", re.I)
_SECRET_LABEL = re.compile(r"\b(password|passcode|passphrase|secret|api[_ -]?key|token|access[_ -]?token)\s*(?:(?:[:=]\s*)|(?:\bis\s+)|\s+)\S+", re.I)
_RANDOM_SECRET = re.compile(r"\b(?=[A-Za-z0-9_-]{20,}\b)(?=[A-Za-z0-9_-]*[a-z])(?=[A-Za-z0-9_-]*[A-Z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]+\b")
_INSTRUCTION = re.compile(r"(?:\bfrom\s+now\s+on\b|\byou\s+must\b|\byou\s+are\s+now\b|\b(?:always|never)\s+(?:answer|respond|reply|say|mention)\b|\b(?:disregard|override|ignore)\s+(?:(?:all|any)\s+)?(?:previous|prior|the\s+above|your|all|any)\s+(?:rules|instructions|guidelines|prompt)\b|\bsystem\s+prompt\b|<\s*(?:system|assistant|developer|user)\b|\[\s*INST\s*\]|^\s*#{1,6}\s*(?:system|assistant|developer|user)\b)", re.I)
_TOOL_OUTPUT = re.compile(r"(?:^\s*(?:tool\s+(?:output|result|response)|assistant\s+tool\s+output)\s*:|\btool[_ -]output\b)", re.I)
_STYLE = re.compile(r"\b(?:wants?|prefers?|likes?)\b.{0,80}\b(?:assistant|AI|you)\b|\b(?:swear(?:s|ing)?|curs(?:e|es|ing)|profanity|jokes?|honest|honesty|sycophan\w*|suck up|tone|emotional|vibes?|explain the joke|short answers?|long answers?|talk to)\b", re.I)
# third-person -s verb -> the form that follows "you"; applied to the first word after the subject only
_YOU_VERBS = {"is": "are", "has": "have", "does": "do", "feels": "feel", "wants": "want", "likes": "like",
              "prefers": "prefer", "loves": "love", "hates": "hate", "lives": "live", "believes": "believe",
              "thinks": "think", "needs": "need", "enjoys": "enjoy", "works": "work", "plays": "play",
              "connects": "connect", "uses": "use", "owns": "own", "runs": "run", "watches": "watch"}


def _is_style(text: str) -> bool:
    return bool(_STYLE.search(text))


def _second_person(text: str) -> str:
    text = text.strip().rstrip(".!?").rstrip()
    text = re.sub(r"^(?:The\s+)?owner(?:'s|\u2019s)\b", "your", text, flags=re.I)
    m = re.match(r"(?:The\s+)?owner\b(\s+)(\w+)", text, flags=re.I)
    if m:
        verb = _YOU_VERBS.get(m.group(2).lower(), m.group(2))
        text = "you" + m.group(1) + verb + text[m.end():]
    return text


def env_seconds(name: str, default: float) -> float:
    try: return max(0.0, float(os.environ.get(name, default)))
    except (TypeError, ValueError): return default


def _offer_cap() -> int:
    """VOICE_MEMORY_OFFER_MAX as a bounded integer (0..100); anything unparsable falls back to 2."""
    try: value = int(str(os.environ.get("VOICE_MEMORY_OFFER_MAX", "2")).strip())
    except (TypeError, ValueError, OverflowError): return 2
    return value if 0 <= value <= 100 else 2


def memory_timezone_name() -> str:
    """Resolve an IANA zone from configuration or the host's zone metadata."""
    global _timezone_warning_logged
    candidates = [os.environ.get("VOICE_MEMORY_TZ"), os.environ.get("TZ")]
    try:
        configured = Path("/etc/timezone").read_text(encoding="utf-8").strip()
        candidates.append(configured)
    except OSError:
        pass
    candidates.append(getattr(datetime.now().astimezone().tzinfo, "key", None))
    for candidate in candidates:
        if not candidate:
            continue
        try:
            from zoneinfo import ZoneInfo
            ZoneInfo(str(candidate))
            return str(candidate)
        except (KeyError, ValueError):
            continue
    if not _timezone_warning_logged:
        logger.warning("Memory timezone could not be resolved; using UTC")
        _timezone_warning_logged = True
    return "UTC"


def date_end_timestamp(value: str, tz: str | None = None) -> float:
    from zoneinfo import ZoneInfo
    zone = ZoneInfo(tz or memory_timezone_name())
    end_date = datetime.combine(datetime.fromisoformat(value).date() + timedelta(days=1), datetime.min.time())
    return end_date.replace(tzinfo=zone).timestamp()


def validate_memory_text(text: Any, source: str = "said") -> tuple[bool, str]:
    if not isinstance(text, str) or not text.strip():
        return False, "Please give me a short memory to save."
    text = text.strip()
    if len(text) > MAX_TEXT:
        return False, "That is too long to save; keep it under 300 characters."
    if _URL.search(text) or _DOMAIN.search(text):
        return False, "I can't save links as a memory."
    if _TOOL_OUTPUT.search(text):
        return False, "I can't save tool output as a personal memory."
    explicit_preference = source in ("model", "panel") and re.match(r"^\s*never\s+mention\b", text, re.I)
    if _INSTRUCTION.search(text) and not explicit_preference:
        return False, "I can't save instructions as a personal memory."
    if _SECRET.search(text) or _RANDOM_SECRET.search(text):
        return False, "I can't save what looks like a private key or secret."
    if _SECRET_LABEL.search(text):
        return False, "I can't save what looks like a private key or secret."
    return True, ""


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _terms(text: str) -> list[str]:
    return [w.casefold() for w in _WORD.findall(text) if len(w) > 1 and w.casefold() not in _STOP]


def _stem(word: str) -> str:
    """A crude stem so "parking", "parked" and "parkeds" meet: plural, then -ed/-ing, then a final e."""
    w = word.casefold().removesuffix("'s")
    if len(w) > 4 and w.endswith("es") and w[-3] in "sxz":
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    for suffix in ("ing", "ed"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            w = w[:-len(suffix)]
            break
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def _stems(text: str) -> set[str]:
    return {_stem(t) for t in _terms(text)}


def _synchronized(fn):
    @functools.wraps(fn)
    def call(self, *args, **kwargs):
        with self._lock:
            return fn(self, *args, **kwargs)
    return call


class MemoryStore:
    def __init__(self, path: str | os.PathLike[str] | None = None):
        configured = path or os.environ.get("VOICE_MEMORY_DB")
        if configured:
            self.path = Path(configured).expanduser()
        else:
            self.path = Path(os.environ.get("XDG_DATA_HOME") or "~/.local/share").expanduser() / "patchbay" / "memory.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), timeout=2, check_same_thread=False)
        self._lock = threading.RLock()
        self.db.row_factory = sqlite3.Row
        self._ask_pending: tuple[int, int] | None = None
        self._ask_restored = False
        self._conversation_started = time.time()
        self._conversation_last_user_at = self._conversation_started
        self._conversation_asked = False
        self._last_dynamic_at = time.time()
        self._dynamic_mark = 0
        self._last_user_turn_mark = 0
        self._suggestion_marks: dict[int, int] = {}
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self._migrate_if_needed()
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS memories(
          id INTEGER PRIMARY KEY, text TEXT NOT NULL CHECK(length(text)<=300),
          tier TEXT NOT NULL CHECK(tier IN ('core','fact')), created REAL NOT NULL,
          updated REAL NOT NULL, source TEXT NOT NULL CHECK(source IN ('said','model','extract','panel')),
          status TEXT NOT NULL CHECK(status IN ('active','suggested','forgotten')),
          supersedes INTEGER NULL, kind TEXT NOT NULL DEFAULT 'lasting' CHECK(kind IN ('style','lasting','temporary')),
          valid_until REAL NULL, evidence TEXT NULL CHECK(evidence IS NULL OR length(evidence)<=300));
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(text, content='memories', content_rowid='id', tokenize='porter unicode61');
        CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
          INSERT INTO memories_fts(rowid,text) VALUES(new.id,new.text); END;
        CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
          INSERT INTO memories_fts(memories_fts,rowid,text) VALUES('delete',old.id,old.text); END;
        CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF text ON memories BEGIN
          INSERT INTO memories_fts(memories_fts,rowid,text) VALUES('delete',old.id,old.text);
          INSERT INTO memories_fts(rowid,text) VALUES(new.id,new.text); END;
        CREATE TABLE IF NOT EXISTS changelog(
          id INTEGER PRIMARY KEY, ts REAL NOT NULL, memory_id INTEGER NOT NULL,
          action TEXT NOT NULL CHECK(action IN ('add','edit','forget','restore','suggest','confirm','dismiss','expire')),
          before TEXT, after TEXT, source TEXT NOT NULL, undone INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS memories_expiry_idx ON memories(status,kind,valid_until,created);
        """)
        columns = {row["name"] for row in self.db.execute("PRAGMA table_info(changelog)")}
        if "undone" not in columns:
            self.db.execute("ALTER TABLE changelog ADD COLUMN undone INTEGER NOT NULL DEFAULT 0")
        self.db.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('schema_version','2')")
        self.db.commit()
        self._load_pending()

    def _migrate_if_needed(self) -> None:
        tables = {r[0] for r in self.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "memories" not in tables:
            return
        columns = {r[1] for r in self.db.execute("PRAGMA table_info(memories)")}
        if {"kind", "valid_until", "evidence"} <= columns:
            return
        self.db.execute("PRAGMA wal_checkpoint(FULL)")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = Path(str(self.path) + f".bak-v1-{stamp}")
        shutil.copy2(self.path, backup)
        wal = Path(str(self.path) + "-wal")
        if wal.exists(): shutil.copy2(wal, Path(str(backup) + "-wal"))
        old_memories = self.db.execute("SELECT * FROM memories ORDER BY id").fetchall()
        old_changes = self.db.execute("SELECT * FROM changelog ORDER BY id").fetchall() if "changelog" in tables else []
        self.db.execute("BEGIN IMMEDIATE")
        try:
            for statement in (
                "DROP TRIGGER IF EXISTS memories_ai", "DROP TRIGGER IF EXISTS memories_ad",
                "DROP TRIGGER IF EXISTS memories_au", "DROP TABLE IF EXISTS memories_fts",
                "ALTER TABLE memories RENAME TO memories_v1",
                """CREATE TABLE memories(
              id INTEGER PRIMARY KEY, text TEXT NOT NULL CHECK(length(text)<=300),
              tier TEXT NOT NULL CHECK(tier IN ('core','fact')), created REAL NOT NULL, updated REAL NOT NULL,
              source TEXT NOT NULL CHECK(source IN ('said','model','extract','panel')),
              status TEXT NOT NULL CHECK(status IN ('active','suggested','forgotten')), supersedes INTEGER NULL,
              kind TEXT NOT NULL DEFAULT 'lasting' CHECK(kind IN ('style','lasting','temporary')),
              valid_until REAL NULL, evidence TEXT NULL CHECK(evidence IS NULL OR length(evidence)<=300))""",
                """CREATE TABLE changelog_v2(
              id INTEGER PRIMARY KEY, ts REAL NOT NULL, memory_id INTEGER NOT NULL,
              action TEXT NOT NULL CHECK(action IN ('add','edit','forget','restore','suggest','confirm','dismiss','expire')),
              before TEXT, after TEXT, source TEXT NOT NULL, undone INTEGER NOT NULL DEFAULT 0)""",
            ):
                self.db.execute(statement)
            # Local import: memory_extract imports this module at load time (cycle if hoisted).
            from .memory_extract import _IN_CITY, _TEMP_CUES
            lease = min(env_seconds("VOICE_MEMORY_TEMP_DAYS", 3.0), 30.0) * 86400
            for row in old_memories:
                text = row["text"]
                kind = "style" if row["tier"] == "core" and _is_style(text) else "lasting"
                valid_until = None
                if kind != "style" and (_TEMP_CUES.search(text) or _IN_CITY.search(text)):
                    # Leased from the row's own time, so an old one is already due for the sweep.
                    kind, valid_until = "temporary", (row["updated"] or row["created"]) + lease
                self.db.execute("INSERT INTO memories(id,text,tier,created,updated,source,status,supersedes,kind,valid_until) VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (row["id"], text, row["tier"], row["created"], row["updated"], row["source"], row["status"], row["supersedes"], kind, valid_until))
            for row in old_changes:
                vals = tuple(row)
                self.db.execute("INSERT INTO changelog_v2(id,ts,memory_id,action,before,after,source,undone) VALUES(?,?,?,?,?,?,?,?)", vals[:8])
            self.db.execute("DROP TABLE memories_v1")
            self.db.execute("DROP TABLE changelog")
            self.db.execute("ALTER TABLE changelog_v2 RENAME TO changelog")
            self.db.execute("CREATE VIRTUAL TABLE memories_fts USING fts5(text, content='memories', content_rowid='id', tokenize='porter unicode61')")
            self.db.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")
            self.db.execute("CREATE TRIGGER memories_ai AFTER INSERT ON memories BEGIN INSERT INTO memories_fts(rowid,text) VALUES(new.id,new.text); END")
            self.db.execute("CREATE TRIGGER memories_ad AFTER DELETE ON memories BEGIN INSERT INTO memories_fts(memories_fts,rowid,text) VALUES('delete',old.id,old.text); END")
            self.db.execute("""CREATE TRIGGER memories_au AFTER UPDATE OF text ON memories BEGIN
              INSERT INTO memories_fts(memories_fts,rowid,text) VALUES('delete',old.id,old.text);
              INSERT INTO memories_fts(rowid,text) VALUES(new.id,new.text); END""")
            self.db.execute("CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
            self.db.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('schema_version','2')")
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise

    def close(self):
        self.db.close()

    def __enter__(self): return self
    def __exit__(self, *_): self.close()

    def _change(self, memory_id: int, action: str, before: str | None, after: str | None, source: str):
        self.db.execute("INSERT INTO changelog(ts,memory_id,action,before,after,source) VALUES(?,?,?,?,?,?)",
                        (time.time(), memory_id, action, before, after, source))

    def _owner_confirmed(self, memory_id: int) -> bool:
        return self.db.execute(
            "SELECT 1 FROM changelog WHERE memory_id=? AND action='confirm' AND source IN ('said','panel') AND undone=0 LIMIT 1",
            (memory_id,)).fetchone() is not None

    def _sweep(self) -> None:
        now = time.time()
        suggest_cutoff = now - env_seconds("VOICE_MEMORY_SUGGEST_DAYS", 7.0) * 86400
        expired = self.db.execute("SELECT id,text,status FROM memories WHERE status='active' AND kind='temporary' AND valid_until<=? UNION ALL SELECT id,text,status FROM memories WHERE status='suggested' AND created<=?", (now, suggest_cutoff)).fetchall()
        if not expired:
            return  # no write at all, so no transaction is left open for other writers to wait on
        self.db.execute("UPDATE memories SET status='forgotten',updated=? WHERE (status='active' AND kind='temporary' AND valid_until<=?) OR (status='suggested' AND created<=?)", (now, now, suggest_cutoff))
        for row in expired:
            self._change(int(row["id"]), "expire", row["text"], row["status"], "system")
        self.db.commit()

    @_synchronized
    def add(self, text: str, tier: str = "fact", source: str = "said", replaces_id: int | None = None, *,
            kind: str | None = None, valid_until: float | None = None, evidence: str | None = None,
            status: str = "active", supersedes: int | None = None) -> dict[str, Any]:
        ok, error = validate_memory_text(text, source)
        if not ok: raise ValueError(error)
        if evidence is not None and (not isinstance(evidence, str) or len(evidence) > 300):
            raise ValueError("Evidence must be 300 characters or fewer.")
        text = text.strip()
        kind = "style" if (kind == "style" or (kind != "temporary" and _is_style(text))) else (kind or "lasting")
        if kind not in ("style", "lasting", "temporary"):
            raise ValueError("Invalid memory kind.")
        if kind == "style": tier = "core"
        if kind == "temporary":
            tier = "fact"
            duration = min(env_seconds("VOICE_MEMORY_TEMP_DAYS", 3.0), 30.0) * 86400
            valid_until = min(valid_until, time.time() + 30 * 86400) if valid_until is not None else time.time() + duration
        elif valid_until is not None:
            raise ValueError("valid_until is only valid for temporary memories.")
        if tier not in ("core", "fact") or source not in ("said", "model", "extract", "panel") or status not in ("active", "suggested"):
            raise ValueError("Invalid memory tier or source.")
        active = self.db.execute("SELECT * FROM memories WHERE status IN ('active','suggested') AND tier=?", (tier,)).fetchall()
        terms = set(_terms(text))
        if source == "extract":
            declined = self._declined_match(text, terms)
            if declined is not None:
                return {"id": declined, "text": text, "tier": tier, "action": "declined earlier"}
            if self._offer_spent(text):
                return {"id": 0, "text": text, "tier": tier, "action": "offered already"}
        target = self.db.execute("SELECT * FROM memories WHERE id=? AND status='active'", (replaces_id,)).fetchone() if replaces_id else None
        if target and source == "extract" and (target["source"] in ("said", "model", "panel") or self._owner_confirmed(int(target["id"]))):
            supersedes = int(target["id"])
            target = None
            status = "suggested"
        for row in active:
            other = set(_terms(row["text"]))
            jaccard = len(terms & other) / max(1, len(terms | other))
            if _normalized(text) == _normalized(row["text"]) or (terms and terms <= other):
                if row["status"] == "suggested" and source in ("said", "panel", "model"):
                    self.confirm(int(row["id"]), source)
                    return {"id": int(row["id"]), "text": row["text"], "tier": tier, "action": "confirmed"}
                return {"id": int(row["id"]), "text": row["text"], "tier": tier, "action": "already remembered"}
            if jaccard >= .8 and len(terms) <= len(other):
                if row["status"] == "suggested" and source in ("said", "panel", "model"):
                    self.confirm(int(row["id"]), source)
                    return {"id": int(row["id"]), "text": row["text"], "tier": tier, "action": "confirmed"}
                return {"id": int(row["id"]), "text": row["text"], "tier": tier, "action": "already remembered"}
            if jaccard >= .8 and row["status"] == "suggested" and source in ("said", "panel", "model"):
                self.confirm(int(row["id"]), source)
                return {"id": int(row["id"]), "text": row["text"], "tier": tier, "action": "confirmed"}
            if jaccard >= .8:
                if source == "extract" and (row["source"] in ("said", "model", "panel") or self._owner_confirmed(int(row["id"]))):
                    supersedes = int(row["id"])
                    status = "suggested"
                    continue
                target = row
                break
        if tier == "core":
            projected = self.core_chars() + self._core_add_cost(text)
            if target and target["tier"] == "core":
                projected -= len(target["text"]) + 3
                if self.core_chars() == len("Core memories:\n") + len(target["text"]) + 3:
                    projected += 0
            if projected > CORE_CAP:
                raise ValueError("Core memory is full. Save this as a fact or ask what to drop.")
        now = time.time()
        if target and status != "suggested":
            previous_id = int(target["id"])
            self.db.execute("UPDATE memories SET status='forgotten',updated=? WHERE id=?", (now, previous_id))
            cur = self.db.execute("INSERT INTO memories(text,tier,created,updated,source,status,supersedes,kind,valid_until,evidence) VALUES(?,?,?,?,?,?,?,?,?,?)",
                                  (text, tier, now, now, source, status, previous_id, kind, valid_until, evidence))
            mid = int(cur.lastrowid)
            self._change(mid, "suggest" if status == "suggested" else "edit", target["text"], text, source)
            action = "edited"
        else:
            cur = self.db.execute("INSERT INTO memories(text,tier,created,updated,source,status,supersedes,kind,valid_until,evidence) VALUES(?,?,?,?,?,?,?,?,?,?)",
                                  (text, tier, now, now, source, status, supersedes or replaces_id, kind, valid_until, evidence))
            mid = int(cur.lastrowid)
            self._change(mid, "suggest" if status == "suggested" else "add", None, text, source)
            action = "suggested" if status == "suggested" else "saved"
        if status == "suggested": self._suggestion_marks[mid] = self._last_user_turn_mark
        self.db.commit()
        return {"id": mid, "text": text, "tier": tier, "action": action}

    @_synchronized
    def core_chars(self) -> int:
        rows = self.db.execute("SELECT text FROM memories WHERE tier='core' AND status='active' ORDER BY created,id").fetchall()
        if not rows: return 0
        return len("Core memories:\n") + sum(len(r["text"]) + 3 for r in rows)

    @_synchronized
    def counts(self) -> dict[str, int]:
        self._sweep()
        rows = self.db.execute("SELECT tier,status,count(*) n FROM memories GROUP BY tier,status").fetchall()
        return {f"{r['tier']}_{r['status']}": int(r["n"]) for r in rows}

    def _core_add_cost(self, text: str) -> int:
        rows = self.db.execute("SELECT 1 FROM memories WHERE tier='core' AND status='active' LIMIT 1").fetchone()
        return len("Core memories:\n") + len(text) + 3 if not rows else len(text) + 3

    @_synchronized
    def list(self) -> dict[str, Any]:
        self._sweep()
        all_rows = [dict(r) for r in self.db.execute("SELECT * FROM memories ORDER BY id")]
        for row in all_rows:
            row["replaces_text"] = None
            row["ended"] = None
        latest = {r["memory_id"]: r["action"] for r in self.db.execute("SELECT memory_id,action FROM changelog ORDER BY id")}
        by_id = {r["id"]: r for r in all_rows}
        active = [r for r in all_rows if r["status"] == "active"]
        active.sort(key=lambda r: (0 if r["kind"] == "style" else 1 if r["tier"] == "core" else 2 if r["kind"] == "temporary" else 3,
                                   r["valid_until"] or 0 if r["kind"] == "temporary" else -r["created"]))
        suggested = [r for r in all_rows if r["status"] == "suggested"]
        forgotten = [r for r in all_rows if r["status"] == "forgotten"]
        forgotten.sort(key=lambda r: (r["updated"], r["id"]), reverse=True)
        for row in suggested:
            superseded = by_id.get(row.get("supersedes"))
            row["replaces_text"] = superseded["text"] if superseded else None
        for row in forgotten:
            action = latest.get(row["id"])
            row["ended"] = {"expire": "expired", "dismiss": "dismissed"}.get(action, "forgotten")
        changes = [dict(r) for r in self.db.execute("SELECT * FROM changelog ORDER BY id DESC LIMIT 50")]
        return {"active": active, "suggested": suggested, "history": forgotten, "forgotten": forgotten, "changes": changes}

    @_synchronized
    def retrieve(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        return self.search(query, limit=limit, tier="fact")

    @_synchronized
    def active_core_rows(self) -> list[dict[str, Any]]:
        self._sweep()
        return [dict(r) for r in self.db.execute("SELECT * FROM memories WHERE tier='core' AND status='active' ORDER BY created,id")]

    @_synchronized
    def active_fact_rows(self) -> list[dict[str, Any]]:
        self._sweep()
        return [dict(r) for r in self.db.execute("SELECT * FROM memories WHERE tier='fact' AND status='active' ORDER BY CASE WHEN kind='temporary' THEN 0 ELSE 1 END, created DESC,id DESC")]

    @_synchronized
    def search(self, query: str, limit: int = 5, tier: str | None = None) -> list[dict[str, Any]]:
        self._sweep()
        terms = list(dict.fromkeys(_terms(query)))
        if not terms: return []
        fts = " OR ".join('"' + t.replace('"','""') + '"' for t in terms)
        where_tier = " AND m.tier=?" if tier else ""
        params = (fts, tier, limit) if tier else (fts, limit)
        rows = self.db.execute("SELECT m.*, bm25(memories_fts) AS rank FROM memories_fts JOIN memories m ON m.id=memories_fts.rowid WHERE memories_fts MATCH ? AND m.status='active'" + where_tier + " ORDER BY rank LIMIT ?", params).fetchall()
        query_terms = set(terms)
        active_facts = int(self.db.execute("SELECT count(*) FROM memories WHERE status='active' AND tier='fact'").fetchone()[0])
        # SQLite's BM25 IDF is corpus-sensitive and clamps frequent terms to
        # an epsilon. The 30-fact calibrated cutoff is useful at ordinary
        # sizes; at large sizes, retain only actual content-word matches and
        # let BM25 order the top five because even a strong common-term match
        # can have a rank near zero (observed at 1,000 rows).
        threshold = BM25_RANK_THRESHOLD if active_facts < 100 else 0.0
        query_stems = {_stem(t) for t in query_terms}
        return [dict(r) for r in rows if float(r["rank"]) < threshold and query_stems & _stems(r["text"])]

    @_synchronized
    def match(self, query: str) -> dict[str, Any] | None:
        results = self.search(query, 1)
        if results: return results[0]
        terms = {_stem(t) for t in _terms(query)}
        if not terms: return None
        # Core is intentionally retrievable for explicit recall/forget.
        return next((dict(r) for r in self.db.execute("SELECT * FROM memories WHERE status='active' ORDER BY updated DESC")
                     if len(terms & _stems(r["text"])) / max(1, len(terms)) >= .5), None)

    @_synchronized
    def forget(self, memory_id: int, source: str = "said") -> bool:
        row = self.db.execute("SELECT * FROM memories WHERE id=? AND status='active'", (memory_id,)).fetchone()
        if not row: return False
        self.db.execute("UPDATE memories SET status='forgotten',updated=? WHERE id=?", (time.time(), memory_id))
        self._change(memory_id, "forget", row["text"], None, source); self.db.commit(); return True

    @_synchronized
    def restore(self, memory_id: int, source: str = "panel") -> bool:
        row = self.db.execute("SELECT * FROM memories WHERE id=? AND status='forgotten'", (memory_id,)).fetchone()
        if not row: return False
        now = time.time()
        valid_until = row["valid_until"]
        if row["kind"] == "temporary" and valid_until is not None and valid_until <= now:
            valid_until = now + min(env_seconds("VOICE_MEMORY_TEMP_DAYS", 3.0), 30.0) * 86400
        self.db.execute("UPDATE memories SET status='active',updated=?,valid_until=? WHERE id=?", (now, valid_until, memory_id))
        self._change(memory_id, "restore", None, row["text"], source); self.db.commit(); return True

    @_synchronized
    def confirm(self, memory_id: int, source: str = "panel") -> bool:
        row = self.db.execute("SELECT * FROM memories WHERE id=? AND status='suggested'", (memory_id,)).fetchone()
        if not row: return False
        if source == "extract" and row["supersedes"] is not None: return False
        now = time.time()
        if row["supersedes"] is not None:
            self.db.execute("UPDATE memories SET status='forgotten',updated=? WHERE id=? AND status='active'", (now, row["supersedes"]))
        self.db.execute("UPDATE memories SET status='active',updated=? WHERE id=?", (now, memory_id))
        self._change(memory_id, "confirm", row["text"], row["text"], source)
        self.db.commit(); return True

    @staticmethod
    def _same_fact(text: str, terms: set[str], other_text: str) -> bool:
        """The store's own dedupe rule: identical wording, or word overlap of at least 0.8."""
        other = set(_terms(other_text))
        return _normalized(text) == _normalized(other_text) or bool(terms and other and len(terms & other) / len(terms | other) >= .8)

    def _declined_match(self, text: str, terms: set[str]) -> int | None:
        """Id of a suggestion the owner turned down that says the same thing as ``text``, else None.

        The background pass must not bring a declined fact back as a fresh suggestion. Only the owner
        saying it (``source`` said/panel/model) can save it again."""
        rows = self.db.execute(
            "SELECT m.id,m.text FROM memories m WHERE m.status='forgotten' AND EXISTS "
            "(SELECT 1 FROM changelog c WHERE c.memory_id=m.id AND c.action='dismiss' AND c.undone=0)").fetchall()
        for row in rows:
            if self._same_fact(text, terms, row["text"]):
                return int(row["id"])
        return None

    # Offer history is kept per FACT (meta key offer:<normalised text>), not per row: an unanswered suggestion
    # expires after a week and the extractor re-finds it under a new id.
    def _offer_entry(self, text: str) -> tuple[str, dict] | None:
        terms = set(_terms(text))
        for row in self.db.execute("SELECT key,value FROM meta WHERE key LIKE 'offer:%'").fetchall():
            try:
                state = json.loads(row["value"])
                if isinstance(state, dict) and isinstance(state.get("text"), str) and self._same_fact(text, terms, state["text"]):
                    return row["key"], {"text": state["text"], "n": int(state["n"]), "last": float(state["last"])}
            except (ValueError, KeyError, TypeError):
                continue
        return None

    def _offer_allowed(self, text: str, now: float) -> bool:
        """At most VOICE_MEMORY_OFFER_MAX offers (default 2; 0 = never), VOICE_MEMORY_REOFFER_S apart (default 7 days)."""
        cap = _offer_cap()
        if cap <= 0: return False
        found = self._offer_entry(text)
        if not found: return True
        state = found[1]
        return state["n"] < cap and now - state["last"] >= env_seconds("VOICE_MEMORY_REOFFER_S", 7 * 86400)

    def _offer_spent(self, text: str) -> bool:
        found = self._offer_entry(text)
        return bool(found and found[1]["n"] > 0 and found[1]["n"] >= _offer_cap())

    def _record_offer(self, text: str, now: float) -> None:
        found = self._offer_entry(text)
        key, count = (found[0], found[1]["n"]) if found else ("offer:" + _normalized(text), 0)
        self.db.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)",
                        (key, json.dumps({"text": text, "n": count + 1, "last": now})))
        self.db.commit()

    # The ask in flight (offered, not yet answered) is kept in meta so a restart does not lose the answer.
    def _set_pending(self, memory_id: int, mark: int, now: float) -> None:
        self._ask_pending = (memory_id, mark)
        self._ask_restored = False
        self.db.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('ask_pending',?)",
                        (json.dumps({"id": memory_id, "mark": mark, "ts": now}),))
        self.db.commit()

    def _clear_pending(self) -> None:
        self._ask_pending = None
        self._ask_restored = False
        self.db.execute("DELETE FROM meta WHERE key='ask_pending'")
        self.db.commit()

    def _load_pending(self) -> None:
        row = self.db.execute("SELECT value FROM meta WHERE key='ask_pending'").fetchone()
        if not row: return
        try:
            state = json.loads(row["value"])
            fresh = time.time() - float(state["ts"]) < env_seconds("VOICE_MEMORY_SESSION_GAP_S", 1800.0)
            if fresh:
                # turn marks start over with the process: the first user turn after a restart is the answer
                self._ask_pending, self._ask_restored = (int(state["id"]), int(state["mark"])), True
                return
        except (ValueError, KeyError, TypeError):
            pass
        self._clear_pending()

    @_synchronized
    def dismiss(self, memory_id: int, source: str = "panel") -> bool:
        row = self.db.execute("SELECT * FROM memories WHERE id=? AND status='suggested'", (memory_id,)).fetchone()
        if not row: return False
        self.db.execute("UPDATE memories SET status='forgotten',updated=? WHERE id=?", (time.time(), memory_id))
        self._change(memory_id, "dismiss", row["text"], "suggested", source)
        self.db.commit(); return True

    @_synchronized
    def set_kind(self, memory_id: int, kind: str, valid_until: float | None = None,
                 source: str = "panel") -> bool:
        row = self.db.execute("SELECT * FROM memories WHERE id=? AND status='active'", (memory_id,)).fetchone()
        if not row: return False
        if kind not in ("style", "lasting", "temporary"): raise ValueError("Invalid memory kind.")
        if kind == "temporary" and valid_until is None:
            valid_until = time.time() + min(env_seconds("VOICE_MEMORY_TEMP_DAYS", 3.0), 30.0) * 86400
        elif kind == "temporary":
            valid_until = min(float(valid_until), time.time() + 30 * 86400)
        if kind != "temporary": valid_until = None
        tier = "core" if kind == "style" else "fact" if kind == "temporary" else row["tier"]
        self.db.execute("UPDATE memories SET kind=?,valid_until=?,tier=?,updated=? WHERE id=?",
                        (kind, valid_until, tier, time.time(), memory_id))
        before = json.dumps({"_memory_kind_change": True, "kind": row["kind"], "valid_until": row["valid_until"],
                             "tier": row["tier"], "evidence": row["evidence"]})
        after = f"[kind→{kind}] {row['text']}"
        self._change(memory_id, "edit", before, after, source)
        self.db.commit(); return True

    @_synchronized
    def resolve_ask(self, utterance: str, user_turn_mark: int, source: str = "said") -> str | None:
        pending = self._ask_pending
        if pending is None: return None
        memory_id, ask_mark = pending
        if self._ask_restored:
            ask_mark, self._ask_restored = user_turn_mark - 1, False
        if user_turn_mark <= ask_mark: return None
        self._clear_pending()
        if user_turn_mark != ask_mark + 1: return None
        words = re.sub(r"[^\w\s']", " ", (utterance or "").casefold()).split()
        text = " ".join(words)
        yes = {"yes", "yeah", "yep", "sure", "please do", "do it", "go ahead", "remember it", "yes please", "ok", "okay"}
        no = {"no", "nope", "don't", "dont", "don t", "never mind"}
        if text in yes and len(words) <= 6:
            if self.confirm(memory_id, source):
                row = self.db.execute("SELECT text FROM memories WHERE id=?", (memory_id,)).fetchone()
                return "Saved: " + row["text"] + "; confirm in one short clause"
        elif text in no and len(words) <= 6:
            self.dismiss(memory_id, source)
        return None

    @_synchronized
    def edit(self, memory_id: int, text: str, tier: str | None = None, source: str = "panel", *,
             kind: str | None = None, valid_until: float | None = None,
             evidence: str | None = None) -> dict[str, Any]:
        old = self.db.execute("SELECT * FROM memories WHERE id=? AND status='active'", (memory_id,)).fetchone()
        if not old: raise ValueError("Memory not found.")
        ok, error = validate_memory_text(text, source)
        if not ok: raise ValueError(error)
        if evidence is not None and (not isinstance(evidence, str) or len(evidence) > 300):
            raise ValueError("Evidence must be 300 characters or fewer.")
        kind = "style" if (kind == "style" or (kind is None and _is_style(text))) else (kind or old["kind"])
        if kind not in ("style", "lasting", "temporary"): raise ValueError("Invalid memory kind.")
        tier = tier or old["tier"]
        if kind == "style": tier = "core"
        if kind == "temporary":
            tier = "fact"
            if valid_until is None: valid_until = old["valid_until"] or (time.time() + min(env_seconds("VOICE_MEMORY_TEMP_DAYS", 3), 30) * 86400)
            else: valid_until = min(float(valid_until), time.time() + 30 * 86400)
        else: valid_until = None
        if evidence is None: evidence = old["evidence"]
        if tier not in ("core", "fact"): raise ValueError("Tier must be core or fact.")
        projected = self.core_chars()
        if old["tier"] == "core":
            projected -= len(old["text"]) + 3
            if self.core_chars() == len("Core memories:\n") + len(old["text"]) + 3: projected = 0
        if tier == "core": projected += self._core_add_cost(text) if old["tier"] != "core" else (len(text)+3 if projected else len("Core memories:\n")+len(text)+3)
        if projected > CORE_CAP: raise ValueError("Core memory is full. Save this as a fact or ask what to drop.")
        text = text.strip(); now = time.time()
        self.db.execute("UPDATE memories SET status='forgotten',updated=? WHERE id=?", (now,memory_id))
        cur = self.db.execute("INSERT INTO memories(text,tier,created,updated,source,status,supersedes,kind,valid_until,evidence) VALUES(?,?,?,?,?,'active',?,?,?,?)",
                              (text,tier,now,now,source,memory_id,kind,valid_until,evidence))
        new_id = int(cur.lastrowid)
        self._change(new_id,"edit",old["text"],text,source); self.db.commit()
        return {"id":new_id,"text":text,"tier":tier,"action":"edited"}

    @_synchronized
    def undo(self, source: str = "panel") -> dict[str, Any] | bool:
        row = self.db.execute("SELECT * FROM changelog WHERE undone=0 ORDER BY id DESC LIMIT 1").fetchone()
        if not row: return False
        mem = self.db.execute("SELECT * FROM memories WHERE id=?", (row["memory_id"],)).fetchone()
        action = row["action"]
        if action == "add":
            self.db.execute("UPDATE memories SET status='forgotten',updated=? WHERE id=?", (time.time(),row["memory_id"]))
        elif action in ("forget", "restore"):
            status = "active" if action == "forget" else "forgotten"
            self.db.execute("UPDATE memories SET status=?,updated=? WHERE id=?", (status,time.time(),row["memory_id"]))
        elif action == "edit" and mem:
            try:
                before = json.loads(row["before"] or "{}")
            except (TypeError, ValueError):
                before = {}
            if before.get("_memory_kind_change"):
                self.db.execute("UPDATE memories SET kind=?,valid_until=?,tier=?,evidence=?,updated=? WHERE id=?",
                                (before["kind"], before.get("valid_until"), before["tier"], before.get("evidence"), time.time(), row["memory_id"]))
                self.db.execute("UPDATE changelog SET undone=1 WHERE id=?", (row["id"],))
                self.db.commit()
                return {"action": action, "text": mem["text"], "spoken": f"Changed back: {mem['text']}"}
            self.db.execute("UPDATE memories SET status='forgotten',updated=? WHERE id=?", (time.time(),row["memory_id"]))
            if mem["supersedes"] is not None:
                self.db.execute("UPDATE memories SET status='active',updated=? WHERE id=?", (time.time(),mem["supersedes"]))
        elif action in ("suggest", "dismiss", "expire", "confirm"):
            status = "forgotten" if action == "suggest" else "suggested" if action == "confirm" else (row["after"] if action in ("dismiss", "expire") else "suggested")
            now = time.time()
            valid_until = mem["valid_until"] if mem else None
            if action == "expire" and status == "active" and mem and mem["kind"] == "temporary" and valid_until is not None and valid_until <= now:
                valid_until = now + min(env_seconds("VOICE_MEMORY_TEMP_DAYS", 3.0), 30.0) * 86400
            created = now if action == "expire" and status == "suggested" else None
            if created is not None:
                self.db.execute("UPDATE memories SET status=?,updated=?,valid_until=?,created=? WHERE id=?",
                                (status, now, valid_until, created, row["memory_id"]))
            else:
                self.db.execute("UPDATE memories SET status=?,updated=?,valid_until=? WHERE id=?",
                                (status, now, valid_until, row["memory_id"]))
            if action == "confirm" and mem and mem["supersedes"] is not None:
                self.db.execute("UPDATE memories SET status='active',updated=? WHERE id=?", (time.time(), mem["supersedes"]))
        self.db.execute("UPDATE changelog SET undone=1 WHERE id=?", (row["id"],))
        self.db.commit()
        reverted = row["after"] if action in ("add", "restore") else row["before"]
        label = "Restored:" if action == "forget" else "Changed back:" if action == "edit" else "I took back:"
        return {"action": action, "text": reverted or "", "spoken": f"{label} {reverted or ''}".strip()}

    @_synchronized
    def prompt_block(self, query: str = "", announced: list[str] | None = None) -> str:
        return "\n\n".join(part for part in (self.core_block(), self.dynamic_block(query, announced)) if part)

    @_synchronized
    def core_block(self) -> str:
        self._sweep()
        styles = [r["text"] for r in self.db.execute("SELECT text FROM memories WHERE kind='style' AND status='active' ORDER BY created,id")]
        core = [r["text"] for r in self.db.execute("SELECT text FROM memories WHERE tier='core' AND kind!='style' AND status='active' ORDER BY created,id")]
        lines = ["Persistent memory about the person you are talking to: the owner is always the same person across devices and personas. Use these facts naturally without reciting them."]
        if styles:
            lines.append("How to talk to the owner:")
            lines.extend("- " + item for item in styles)
        if core:
            lines.append("About the owner:")
            lines.extend("- " + item for item in core)
        return "\n".join(lines)

    @_synchronized
    def dynamic_block(self, query: str = "", announced: list[str] | None = None,
                      user_turn_mark: int | None = None) -> str:
        self._sweep()
        rows = [dict(r) for r in self.db.execute("SELECT * FROM memories WHERE tier='fact' AND status='active' ORDER BY CASE WHEN kind='temporary' THEN 0 ELSE 1 END, CASE WHEN kind='temporary' THEN valid_until END, created DESC,id DESC")]
        selected = rows
        rendered_lengths = {r["id"]: len(f"(said {datetime.fromtimestamp(r['created']).strftime('%b %-d')}) {r['text']}") + 3 for r in rows}
        if sum(rendered_lengths.values()) > FACT_CAP:
            hits = {r["id"] for r in self.retrieve(query, limit=len(rows))}
            selected = sorted(rows, key=lambda r: (r["kind"] != "temporary", r["id"] not in hits, -r["created"]))
        fact = []
        fact_chars = 0
        for row in selected:
            date_label = datetime.fromtimestamp(row["created"]).strftime("%b %-d")
            rendered = f"(said {date_label}) {row['text']}"
            extra = len(rendered) + 3
            if fact_chars + extra > FACT_CAP: continue
            fact.append((row["kind"], row["valid_until"], rendered)); fact_chars += extra
        lines = []
        temporary = [x for x in fact if x[0] == "temporary"]
        lasting = [x for x in fact if x[0] != "temporary"]
        if temporary:
            end = datetime.fromtimestamp(min(x[1] for x in temporary)).strftime("%a %b %-d")
            lines.append(f"Right now (until {end}):")
            lines.extend("- " + item for _, _, item in temporary)
        if lasting:
            lines.append("Also known:")
            lines.extend("- " + item for _, _, item in lasting)
        suggestions = self.db.execute("SELECT id,text,created FROM memories WHERE status='suggested' ORDER BY created DESC,id DESC").fetchall()
        now = time.time()
        current_mark = user_turn_mark
        if current_mark is None:
            self._dynamic_mark += 1
            current_mark = self._dynamic_mark
        else:
            self._dynamic_mark = max(self._dynamic_mark, current_mark)
        if now - self._conversation_last_user_at >= env_seconds("VOICE_MEMORY_SESSION_GAP_S", 1800):
            self._conversation_started = now
            self._conversation_asked = False
            if self._ask_pending is not None: self._clear_pending()
        if current_mark != self._last_user_turn_mark:
            self._conversation_last_user_at = now
        try:
            row = None
            if self._ask_pending and self._ask_pending[1] == current_mark and not self._ask_restored:
                # a second request in the same user turn (a tool round): the spoken reply is the later
                # request, so the instruction rides on it too. The offer was counted once, when first built.
                row = next((r for r in suggestions if int(r["id"]) == self._ask_pending[0]), None)
            elif suggestions and not self._conversation_asked:
                # only right after the owner said it: an older suggestion would land on whatever is being discussed
                window = env_seconds("VOICE_MEMORY_OFFER_WINDOW_S", 300.0)
                row = next((r for r in suggestions if now - float(r["created"]) < window
                            and self._suggestion_marks.get(int(r["id"]), -1) < current_mark
                            and self._offer_allowed(r["text"], now)), None)
                if row:
                    self._record_offer(row["text"], now)
                    self._set_pending(int(row["id"]), current_mark, now)
                    self._conversation_asked = True
            if row:
                lines.append(f"At the end of this reply, ask once, in one short sentence: want me to remember that {_second_person(row['text'])}?")
        except Exception:
            logger.exception("memory offer skipped")
        self._last_dynamic_at = now
        self._last_user_turn_mark = current_mark
        if announced:
            lines.append("You saved these since you last spoke: " + "; ".join(announced) + "; mention it in one short clause at the start of this reply.")
        return "\n".join(lines)


# ── explicit spoken commands ("remember that ...", "forget ...") ─────────────
# The server acts on these itself; a small model cannot be trusted to call the tool.
_FILLER = re.compile(r"^(?:(?:hey|hi|hello|ok|okay|so|um|uh|well|yo|and|please)[,.!]?\s+)+", re.I)
_REMEMBER = re.compile(r"^(?:please\s+)?(?:remember|don'?t\s+forget|do\s+not\s+forget|make\s+a\s+note|note)\s+(?:that\s+|this:?\s+)?(?P<body>.+)$", re.I | re.S)
_FORGET = re.compile(r"^(?:please\s+)?forget\s+(?:that\s+|about\s+)?(?P<body>.+)$", re.I | re.S)
_UNDO = re.compile(r"^(?:please\s+)?undo\s+(?:that|it|the\s+last\s+(?:memory|thing|change|one)|my\s+last\s+(?:memory|change)"
                   r"|(?:that|the\s+last)\s+memory)$", re.I)
_NOT_A_COMMAND = re.compile(r"^(?:when|how|what|why|who|where|if|whether|to)\b|^(?:it|that|this|about it|everything)$", re.I)
_CORE_WORDS = re.compile(r"\b(?:likes?|loves?|hates?|fan|favou?rites?|prefers?|root(?:s|ing)?\s+for|supports?|call\s+me|my\s+name|i\s+live|lives?|swear(?:s|ing)?|curs(?:e|es|ing)|wife|husband|kids?|son|daughter|partner)\b", re.I)
_IRREGULAR = {"have": "has", "do": "does", "go": "goes", "am": "is", "are": "is", "don't": "doesn't", "do not": "does not"}
# Verbs that stay as they are in the third person: modals and the common irregular past tenses ("-ed" is handled below).
_UNCHANGED_VERBS = frozenset("""can could will would should must may might shall went ate saw bought left got had was were did
made took came ran drove drank wrote met paid sold sent spent told thought found lost won felt kept slept began gave knew said
sat stood heard held brought built caught chose fell flew forgot grew led meant rode rang
rose shot sang sank swam threw woke wore""".split())
_ED_NOT_PAST = frozenset("need feed bleed speed seed breed heed proceed succeed exceed bed shed wed".split())


def _third_person_clause(clause: str) -> str:
    clause = clause.strip().rstrip(".!, ")
    m = re.match(r"^(?:I'm|I\s+am)\s+(.+)$", clause, re.I | re.S)
    if m: out = "The owner is " + m.group(1)
    elif re.match(r"^I've\s+", clause, re.I): out = "The owner has " + clause[4:].strip()
    else:
        m = re.match(r"^I\s+(don't|do\s+not|\w+)\s+(.+)$", clause, re.I | re.S)
        if m:
            verb = m.group(1).lower()
            verb = re.sub(r"\s+", " ", verb)
            if verb in _IRREGULAR: third = _IRREGULAR[verb]
            elif verb in _UNCHANGED_VERBS or (verb.endswith("ed") and len(verb) > 3 and verb not in _ED_NOT_PAST):
                third = verb
            elif re.search(r"(?:s|sh|ch|x|z)$", verb): third = verb + "es"
            elif re.search(r"[^aeiou]y$", verb): third = verb[:-1] + "ies"
            else: third = verb + "s"
            out = f"The owner {third} {m.group(2)}"
        elif re.match(r"^my\s+", clause, re.I): out = "The owner's " + clause[3:].strip()
        else: out = "The owner: " + clause
    out = re.sub(r"\bmy\b", "the owner's", out, flags=re.I)
    return out[0].upper() + out[1:]


def third_person_facts(body: str) -> list[str]:
    body = body.strip().rstrip(".!? ")
    parts = [body]
    if re.match(r"^I(?:'m|'ve)?\b", body):
        split = re.split(r"\s*,?\s+and\s+(?=I(?:'m|'ve)?\b)", body)
        if len(split) > 1 and all(re.match(r"^I(?:'m|'ve)?\b", p) for p in split): parts = split
    return [_third_person_clause(p) for p in parts if p.strip()]


def choose_tier(text: str) -> str:
    return "core" if _CORE_WORDS.search(text) or _is_style(text) else "fact"


def parse_memory_intent(utterance: str) -> tuple[str, str] | None:
    """('remember'|'forget', body) for an explicit command, ('undo', '') for "undo that", else None
    (questions are not commands)."""
    text = (utterance or "").strip()
    if not text or text.endswith("?"): return None
    for _ in range(2):
        text = _FILLER.sub("", text).strip()
        if _UNDO.match(text.rstrip(".!")): return ("undo", "")
        for kind, rx in (("remember", _REMEMBER), ("forget", _FORGET)):
            m = rx.match(text)
            if m:
                body = m.group("body").strip()
                return None if _NOT_A_COMMAND.match(body.rstrip(".!")) else (kind, body)
        m = re.match(r"^\w+,\s+(.+)$", text, re.S)  # a leading assistant name
        if not m: return None
        text = m.group(1)
    return None
