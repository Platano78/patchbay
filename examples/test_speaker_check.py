"""Tests for examples/speaker_check.py against a fake OpenAI-compatible server."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from examples import speaker_check as sc

SPEAKERS = '{"Ada": "", "Bo": "", "Cy": ""}'
CLEAN = "[Ada] I think soup is the sensible choice. [Bo] I want the biggest pizza in town! [Cy] Eat the salad, both of you."


class FakeBrain:
    """Serves canned replies in order (the last one repeats) and records every request."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []  # (headers dict, body dict)
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((dict(self.headers), body))
                i = min(len(outer.requests), len(outer.replies)) - 1
                payload = json.dumps({"choices": [{"message": {"role": "assistant",
                                                               "content": outer.replies[i]}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def run(tmp_path, capsys):
    brains = []

    def _run(replies, *extra, n=1, speakers=SPEAKERS, persona="You are a trio. Ada is calm, Bo is loud, Cy is dry."):
        brain = FakeBrain(replies)
        brains.append(brain)
        pf = tmp_path / "persona.txt"
        pf.write_text(persona)
        code = sc.main(["--base-url", brain.url, "--model", "m", "--persona", str(pf),
                        "--speakers", speakers, "--n", str(n), *extra])
        out = capsys.readouterr()
        return code, out.out, out.err, brain

    yield _run
    for b in brains:
        b.close()


def _totals(out: str) -> dict:
    line = [x for x in out.splitlines() if x.startswith("totals over")][0]
    return dict(kv.split("=") for kv in line.split(": ", 1)[1].split())


def test_clean_reply_is_green(run):
    code, out, _, _ = run([CLEAN])
    t = _totals(out)
    assert code == 0 and "RESULT: PASS" in out
    assert (t["eaten"], t["voiceless"], t["undeclared"], t["narrated"], t["empty"]) == ("0",) * 5


def test_eaten_goes_red(run):
    code, out, _, _ = run(["[Ada] wants to eat soup. [Bo] I want pizza!"])
    assert code == 1 and _totals(out)["eaten"] == "1"


def test_eaten_ignores_digits_and_capitals(run):
    code, out, _, _ = run(["[Ada] 2 bowls of soup, easily. [Bo] 3 pizzas for me! [Cy] Salad."])
    assert code == 0 and _totals(out)["eaten"] == "0"


def test_voiceless_goes_red(run):
    code, out, _, _ = run(["Bo says the pizza is best. [Ada] I disagree."])
    assert code == 1 and _totals(out)["voiceless"] == "1"


def test_undeclared_goes_red(run):
    code, out, _, _ = run(["[Main] Welcome in. [Ada] Hello. [Bo] Hi!"])
    t = _totals(out)
    assert code == 1 and t["undeclared"] == "1" and "undeclared tags: Main" in out


def test_sound_tag_is_not_undeclared(run):
    code, out, _, _ = run(["[Ada] Well. [sighs] Fine. [Bo] Pizza, then!"])
    assert code == 0 and _totals(out)["undeclared"] == "0"


def test_narrated_goes_red(run):
    code, out, _, _ = run(["Ada wants soup while Bo wants pizza, but nobody agrees."])
    t = _totals(out)
    assert code == 1 and t["narrated"] == "1"


def test_empty_reply_fails(run):
    code, out, _, _ = run([""])
    assert code == 1 and _totals(out)["empty"] == "1"


def test_n_cycles_questions_and_sends_persona_plus_rule_line(run):
    _, _, _, brain = run([CLEAN], n=4)
    assert len(brain.requests) == 4
    qs = [b["messages"][1]["content"] for _, b in brain.requests]
    assert qs[0] == qs[3] and len(set(qs)) == 3
    system = brain.requests[0][1]["messages"][0]["content"]
    assert system.startswith("You are a trio.") and "Ada, Bo, Cy" in system and "never spoken aloud" in system
    assert "tools" not in brain.requests[0][1]


def test_tools_are_sent(run, tmp_path):
    tf = tmp_path / "tools.json"
    tf.write_text('[{"type": "function", "function": {"name": "t", "parameters": {"type": "object"}}}]')
    _, _, _, brain = run([CLEAN], "--tools", str(tf))
    assert brain.requests[0][1]["tools"][0]["function"]["name"] == "t"


def test_api_key_env_sends_header_and_is_never_printed(run, monkeypatch):
    monkeypatch.setenv("MY_KEY", "sk-secret-123")
    code, out, err, brain = run([CLEAN], "--api-key-env", "MY_KEY")
    assert brain.requests[0][0]["Authorization"] == "Bearer sk-secret-123"
    assert "sk-secret-123" not in out + err and code == 0


def test_no_key_means_no_authorization_header(run):
    _, _, _, brain = run([CLEAN])
    assert "Authorization" not in brain.requests[0][0]


def test_missing_key_env_is_a_usage_error(run, monkeypatch):
    monkeypatch.delenv("NOPE_KEY", raising=False)
    code, out, err, brain = run([CLEAN], "--api-key-env", "NOPE_KEY")
    assert code == 2 and "NOPE_KEY" in err and not brain.requests


def test_json_output(run):
    code, out, _, _ = run(["[Ada] wants soup. [Bo] Pizza!"], "--json")
    data = json.loads(out)
    assert code == 1 and data["ok"] is False and data["totals"]["eaten"] == 1
    assert data["per_reply"][0]["parts"][0]["speaker"] == "Ada"


def test_connection_error_exits_2(tmp_path, capsys):
    pf = tmp_path / "p.txt"
    pf.write_text("x")
    code = sc.main(["--base-url", "http://127.0.0.1:9/v1", "--model", "m", "--persona", str(pf),
                    "--speakers", SPEAKERS, "--n", "1", "--timeout", "2"])
    assert code == 2 and "request 1 failed" in capsys.readouterr().err


def test_speakers_from_file_and_bad_names(run, tmp_path, capsys):
    sf = tmp_path / "s.json"
    sf.write_text('{"Ada": "", "Bo": ""}')
    code, out, _, _ = run(["[Ada] Soup. [Bo] Pizza!"], speakers="@" + str(sf))
    assert code == 0
    code, _, err, _ = run([CLEAN], speakers='{"[bad]": ""}')
    assert code == 2 and "invalid speakers" in err


def test_lint_unavailable_or_counted(run, monkeypatch):
    monkeypatch.delattr(sc.speaker_tags, "lint", raising=False)
    _, out, _, _ = run([CLEAN])
    assert "lint unavailable" in out
    monkeypatch.setattr(sc.speaker_tags, "lint", lambda text, names, sounds=(): ["Bo narrated"], raising=False)
    code, out, _, _ = run([CLEAN])
    assert code == 1 and "lint warning: Bo narrated" in out and _totals(out)["lint"] == "1"
