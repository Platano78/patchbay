#!/usr/bin/env python3
"""Write, check and voice a character's line bank from the command line.

A standalone front end to `patches/line_bank.py` (the same module the service
uses): give it a line spec, a persona text file, a voice name, a LOCAL brain and
a speech server, and it writes `<out>/<key>/{bank.json,audio/*.pcm}`.
Drafting uses the brain only if its brains.json entry says "local": true (--brain with
--brains-json). A brain given only by --brain-url counts as non-local and is refused
unless VOICE_LINE_BANK_ALLOW_CLOUD=1 (an explicit opt-in; the persona text is sent to it).
Only the persona text and the spec are ever sent to the brain.

    # no network, writes nothing: stub brain + stub voice
    python3 examples/line_bank.py --dry-run --spec patches/fixtures/line_bank/spec.json \\
        --persona patches/fixtures/line_bank/persona.txt --voice demo

    # real run
    python3 examples/line_bank.py --spec my.spec.json --persona persona.txt --voice my-voice \\
        --brains-json brains.json --brain local \\
        --tts-url http://localhost:PORT --tts-model voxcpm2 --stt-url http://localhost:PORT \\
        --out ~/.local/share/patchbay/line-banks

Exit codes: 0 done, 1 short or failed, 2 waiting for a local brain or paused.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _load_module():
    spec = importlib.util.spec_from_file_location("line_bank", REPO / "patches" / "line_bank.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["line_bank"] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


lb = _load_module()


def _read_lines(path: str | None) -> list[str]:
    if not path:
        return []
    p = Path(path).expanduser()
    return p.read_text().splitlines() if p.exists() else []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--spec", required=True, help="line spec JSON (patchbay-line-spec/1)")
    ap.add_argument("--persona", required=True, help="persona text file")
    ap.add_argument("--voice", required=True, help="voice name on the speech server")
    ap.add_argument("--out", default=os.environ.get("VOICE_LINE_BANK_DIR") or "~/.local/share/patchbay/line-banks")
    ap.add_argument("--brain-url", help="OpenAI-compatible base URL of a brain NOT listed in brains.json (counts as non-local)")
    ap.add_argument("--brain-model", default="auto")
    ap.add_argument("--brain", help="brain name in --brains-json (its base_url, model and local flag are used)")
    ap.add_argument("--brains-json", default=os.environ.get("VOICE_BRAINS_JSON"))
    ap.add_argument("--tts-url", help="speech server base URL (omit: text-only bank)")
    ap.add_argument("--tts-model", default="voxcpm2")
    ap.add_argument("--tts-source-rate", type=int, default=48000, help="rate of the server's pcm")
    ap.add_argument("--stt-url", help="/v1/audio/transcriptions server for the words check (omit: unchecked)")
    ap.add_argument("--deny-file", default=os.environ.get("VOICE_LINE_BANK_DENY_FILE"))
    ap.add_argument("--cut-list", help="file of lines (one per line) this character must never get again")
    ap.add_argument("--window", default=os.environ.get("VOICE_LINE_BANK_WINDOW"))
    ap.add_argument("--blackout", default=os.environ.get("VOICE_LINE_BANK_BLACKOUT"))
    ap.add_argument("--only", help="only this bucket: 'situation' or 'situation|qualifier'")
    ap.add_argument("--force", action="store_true", help="re-run even if a finished bank has this key")
    ap.add_argument("--dry-run", action="store_true", help="stub brain and stub voice, no network, nothing written")
    args = ap.parse_args(argv)

    spec = lb.load_spec(args.spec)
    persona = Path(args.persona).expanduser().read_text()
    deny = _read_lines(args.deny_file)
    cut = _read_lines(args.cut_list)
    gate = lb.make_gate(args.window, args.blackout)

    if args.dry_run:
        voice_stub = lb.StubVoice()
        res = lb.build_bank(spec, persona, args.voice, args.out, chat=lb.stub_chat, brain={"name": "stub", "model": "stub", "local": True},
                            tts=voice_stub.tts, stt=voice_stub.stt, tts_source_rate=voice_stub.source_rate,
                            deny_words=deny, cut_list=cut, only=args.only, dry_run=True)
        voiced = sum(1 for l in res.lines if l.get("audio"))
        ok = res.state == "done"
        print(f"LINES DRY {'OK' if ok else 'FAIL'} buckets={len(res.manifest['buckets'])} lines={len(res.lines)} voiced={voiced}")
        return 0 if ok else 1

    brain = {"name": args.brain or args.brain_url, "model": args.brain_model, "local": False}
    base = args.brain_url
    if args.brain:
        if not args.brains_json:
            ap.error("--brain needs --brains-json (or $VOICE_BRAINS_JSON)")
        entry = json.loads(Path(args.brains_json).expanduser().read_text()).get(args.brain)
        if not entry:
            ap.error(f"brain {args.brain!r} is not in {args.brains_json}")
        base = entry.get("base_url")
        brain = {"name": args.brain, "model": entry.get("model", "auto"), "local": entry.get("local") is True}
    if not base:
        ap.error("--brain-url (or --brain with --brains-json) is required")
    chat = lb.http_chat(base, brain["model"], api_key=os.environ.get("VOICE_LINE_BANK_API_KEY"))
    tts = lb.http_tts(args.tts_url, args.tts_model) if args.tts_url else None
    stt = lb.http_stt(args.stt_url) if args.stt_url else None

    def progress(ev: dict) -> None:
        print(json.dumps(ev), file=sys.stderr)

    res = lb.build_bank(spec, persona, args.voice, Path(args.out).expanduser(), chat=chat, brain=brain, tts=tts, stt=stt,
                        deny_words=deny, cut_list=cut, gate=gate, on_progress=progress, tts_source_rate=args.tts_source_rate,
                        force=args.force, only=args.only)
    voiced = sum(1 for l in res.lines if l.get("audio"))
    print(f"LINES {res.state.upper()} buckets={len(res.manifest.get('buckets', []))} lines={len(res.lines)} voiced={voiced} dir={res.dir}")
    return {"done": 0, "short": 1, "failed": 1}.get(res.state, 2)


if __name__ == "__main__":
    sys.exit(main())
