"""Check that a multi-voice persona makes a model tag its voices correctly.

A persona with several speakers only works if the model starts each voice's part with its
`[Name]` tag and then speaks in that voice's own first person. Models get this wrong in
repeatable ways. This script sends the persona plus the real rule line to your model server,
splits every reply with the real SpeakerTagTracker (patches/speaker_tags.py) and counts the
failures. Guide: docs/multi-voice-personas.md.

    python3 examples/speaker_check.py --base-url http://127.0.0.1:8080/v1 --model my-model \\
        --persona persona.txt --speakers '{"Ada": "", "Bo": "", "Cy": ""}' \\
        --tools tools.json --n 6

Per reply and in total it reports:
  eaten       a tagged part whose first word starts lowercase ("[Bo] wants to..."): the voice
              switched but its words are narration. Digits never count; a part opening with a
              lowercase proper noun does (a known false positive).
  voiceless   untagged text like "Bo says ...": a voice described instead of speaking
  undeclared  a [Word] at a sentence start that is not a declared name or a common sound tag
  narrated    two or more declared names mentioned but fewer than two tagged parts
  empty       a reply with no text (for example only a tool call): nothing to judge
  lint        warnings from speaker_tags.lint on the persona text, when this repo has it

Exit 0 when every count is 0, else 1 (2 for a usage or connection error). --json prints one
JSON object instead of the text report. Stdlib only. The API key, if any, is read from the
environment variable named by --api-key-env and is never printed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _load_speaker_tags():
    spec = importlib.util.spec_from_file_location("speaker_tags", REPO / "patches" / "speaker_tags.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["speaker_tags"] = mod  # dataclasses needs the module registered while it executes
    spec.loader.exec_module(mod)
    return mod


speaker_tags = _load_speaker_tags()

DEFAULT_QUESTIONS = [
    "I can't decide what to have for dinner tonight. Each of you, tell me what you would pick and why.",
    "Introduce yourselves to me, one at a time, then argue briefly about whether tea or coffee is better.",
    "I am nervous about a job interview tomorrow. What does each of you advise?",
]

# Words that put a voice in the third person when they follow a declared name.
SPEECH_VERBS = (
    "says said wants wanted thinks thought replies replied asks asked shouts shouted mutters muttered "
    "grumbles grumbled laughs laughed sighs sighed snaps snapped adds added whispers whispered yells "
    "yelled groans groaned declares declared insists insisted agrees agreed argues argued complains "
    "complained answers answered responds responded suggests suggested retorts retorted is was feels "
    "felt would likes liked"
).split()

# Sound tags that are legitimate bracket words: not a voice, not an error.
SOUND_TAGS = {
    "laughs", "laugh", "laughing", "chuckle", "chuckles", "giggle", "giggles", "sigh", "sighs", "gasp",
    "gasps", "cough", "coughs", "clears throat", "whisper", "whispers", "breath", "breathes", "groan",
    "groans", "pause", "sniff", "sniffs", "cries", "sobs", "yawn", "yawns", "scream", "screams",
    "applause", "clap", "claps", "hum", "hums", "sneeze", "gulp", "sound", "music", "beat",
}

_TAG_AT_SENTENCE_START = re.compile(r"(?:^|[.!?…\n])[ \t]*\**[ \t]*\[([^\[\]\n]{1,30})\]")


def _word_re(name: str) -> str:
    return r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?![A-Za-z0-9])"


def count_eaten(parts: list[tuple[str | None, str]]) -> int:
    n = 0
    for name, text in parts:
        if name is None or not text:
            continue
        first = text.lstrip()[:1]
        if first.isalpha() and first.islower():
            n += 1
    return n


def count_voiceless(parts: list[tuple[str | None, str]], names: list[str]) -> int:
    verbs = "|".join(SPEECH_VERBS)
    n = 0
    for name, text in parts:
        if name is not None:
            continue
        for declared in names:
            n += len(re.findall(_word_re(declared) + r"\s+(?:" + verbs + r")\b", text, re.IGNORECASE))
    return n


def find_undeclared(raw: str, names: list[str]) -> list[str]:
    known = {x.casefold() for x in names}
    bad = []
    for m in _TAG_AT_SENTENCE_START.finditer(raw):
        word = m.group(1).strip().strip("*").rstrip(":").strip()
        if not word or word.casefold() in known or word.casefold() in SOUND_TAGS:
            continue
        bad.append(word)
    return bad


def is_narrated(parts: list[tuple[str | None, str]], names: list[str]) -> bool:
    body = " ".join(text for _, text in parts)
    mentioned = sum(1 for n in names if re.search(_word_re(n), body, re.IGNORECASE))
    tagged = sum(1 for name, text in parts if name is not None and text)
    return mentioned >= 2 and tagged < 2


def analyse_reply(raw: str, names: list[str]) -> dict:
    tracker = speaker_tags.SpeakerTagTracker(names)
    segs = tracker.feed(raw) + tracker.finish()
    parts = [(s.name, s.text) for s in segs]
    undeclared = find_undeclared(raw, names)
    return {
        "empty": 0 if raw.strip() else 1,
        "parts": [{"speaker": n, "text": t} for n, t in parts],
        "tagged": sum(1 for n, t in parts if n is not None and t),
        "eaten": count_eaten(parts),
        "voiceless": count_voiceless(parts, names),
        "undeclared": len(undeclared),
        "undeclared_tags": undeclared,
        "narrated": 1 if (raw.strip() and is_narrated(parts, names)) else 0,
    }


def ask(base_url: str, model: str, system: str, question: str, tools: list | None,
        key: str | None, timeout: float) -> str:
    body: dict = {"model": model, "stream": False,
                  "messages": [{"role": "system", "content": system},
                               {"role": "user", "content": question}]}
    if tools:
        body["tools"] = tools
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    content = data["choices"][0]["message"].get("content") or ""
    if isinstance(content, list):  # content parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content


def _read_json_arg(value: str):
    if value.startswith("@"):
        return json.loads(Path(value[1:]).read_text())
    return json.loads(value)


def _short(text: str, limit: int = 90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check a multi-voice persona against a live model.")
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible base, e.g. http://host:8080/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--persona", required=True, metavar="FILE", help="persona text file")
    ap.add_argument("--speakers", required=True, metavar="JSON",
                    help='name -> voice id, inline or @file, e.g. \'{"Ada": "", "Bo": ""}\'')
    ap.add_argument("--n", type=int, default=5, help="replies to sample in total (default 5)")
    ap.add_argument("--questions", metavar="FILE", help="one question per line (default: 3 built in)")
    ap.add_argument("--tools", metavar="FILE", help="an OpenAI tools array; recommended, tools change behaviour")
    ap.add_argument("--api-key-env", metavar="NAME", help="environment variable holding the API key")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)

    def fail(msg: str) -> int:
        print("speaker_check: " + msg, file=sys.stderr)
        return 2

    try:
        persona = Path(args.persona).read_text()
        speakers = _read_json_arg(args.speakers)
        tools = json.loads(Path(args.tools).read_text()) if args.tools else None
        questions = ([q.strip() for q in Path(args.questions).read_text().splitlines()
                      if q.strip() and not q.lstrip().startswith("#")]
                     if args.questions else list(DEFAULT_QUESTIONS))
    except (OSError, ValueError) as exc:
        return fail(f"cannot read an input: {exc}")
    if not isinstance(speakers, dict) or not speakers:
        return fail("--speakers must be a non-empty JSON object (name -> voice id)")
    names = list(speakers)
    bad = [n for n in names if not speaker_tags.valid_name(n)]
    if bad or len(names) > speaker_tags.MAX_SPEAKERS:
        return fail(f"invalid speakers (names are 1-24 letters/digits/spaces, at most "
                    f"{speaker_tags.MAX_SPEAKERS}): {bad or len(names)}")
    if tools is not None and not isinstance(tools, list):
        return fail("--tools file must hold a JSON array")
    if not questions or args.n < 1:
        return fail("need at least one question and --n >= 1")
    key = None
    if args.api_key_env:
        key = os.environ.get(args.api_key_env)
        if not key:
            return fail(f"environment variable {args.api_key_env} is not set")

    system = persona.rstrip() + "\n\n" + speaker_tags.rule_line(names)
    lint: list[str] | None = None
    if hasattr(speaker_tags, "lint"):
        lint = list(speaker_tags.lint(persona, names))
    if not args.json:
        if lint is None:
            print("lint unavailable")
        elif lint:
            for w in lint:
                print("lint warning: " + w)
        else:
            print("lint: no warnings")
        if not tools:
            print("note: no --tools given; tools make models follow persona examples more strictly, "
                  "so a clean run without them proves less")

    rows = []
    for i in range(args.n):
        q = questions[i % len(questions)]
        try:
            raw = ask(args.base_url, args.model, system, q, tools, key, args.timeout)
        except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as exc:
            return fail(f"request {i + 1} failed: {type(exc).__name__}: {exc}")
        row = analyse_reply(raw, names)
        row["question"] = q
        rows.append(row)

    metrics = ("eaten", "voiceless", "undeclared", "narrated", "empty")
    totals = {m: sum(r[m] for r in rows) for m in metrics}
    totals["lint"] = len(lint) if lint else 0
    ok = all(v == 0 for v in totals.values())

    if args.json:
        print(json.dumps({"ok": ok, "replies": len(rows), "totals": totals, "lint": lint,
                          "lint_available": lint is not None, "per_reply": rows}, indent=2))
        return 0 if ok else 1

    for i, r in enumerate(rows, 1):
        flags = " ".join(f"{m}={r[m]}" for m in metrics)
        print(f"reply {i}/{len(rows)}: tagged={r['tagged']} {flags}")
        print(f"  Q: {_short(r['question'])}")
        for p in r["parts"]:
            print(f"  [{p['speaker'] or '-'}] {_short(p['text'])}")
        if r["undeclared_tags"]:
            print("  undeclared tags: " + ", ".join(r["undeclared_tags"]))
    print(f"totals over {len(rows)} replies: " + " ".join(f"{k}={v}" for k, v in totals.items()))
    print("RESULT: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
