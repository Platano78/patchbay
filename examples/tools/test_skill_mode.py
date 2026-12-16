"""Tests for the skill_mode drop-in against a fixture skills folder.

    python3 -m pytest examples/tools/test_skill_mode.py -q
"""
from __future__ import annotations

import importlib

import pytest

SAMPLE_MODE = '''---
name: sample-mode
triggers: ["/sample-mode", "/sermon", "sample-mode", "what would sample mode do"]
requires_tools: []
# a long comment block
#   nested: stuff
---

# sample-mode

Someone asked the group's favorite stoner-philosopher BFF for advice. More words here.

## Shape of a reply

- Sermon, then plan, then a mantra.

## Using gifs (optional)

Call `gif_search` with a reaction query.

## Rules

- Never give medical advice.
- The signal to start is the bell.
- A sticker on the fridge means the chore is done.
- Post the Telegram link as plain text.

## Examples

''' + ("- example line that is long enough to push the guide over the cap. " * 120) + "\n"

SHARP_MODE = '''---
name: sharp-mode
triggers: ["/sharp-mode", "sharp-mode me"]
requires_tools: []
---

# sharp-mode

Short mean jokes about a friend.
'''

LIMITED_MODE = '''---
name: limited-mode
triggers: ["make a limited-mode"]
requires_tools: ["gif_search"]
---

# limited-mode

Needs gifs.
'''

FORTUNE_MODE = '''---
name: fortune-mode
triggers: ["horoscope for"]
requires_tools: []
---

# Fake horoscope

Offer a playful horoscope.
'''

GAME_MODE = '''---
name: game-mode
triggers: ["/trivia"]
requires_tools: []
---

# Trivia host

Host a round of trivia.
'''

MEDIA_MODE = '''---
name: media-mode
triggers: ["media-mode"]
requires_tools: []
---

# Media mode

Help with video requests.
'''


@pytest.fixture
def skills_dir(tmp_path):
    (tmp_path / "sample-mode").mkdir()
    (tmp_path / "sample-mode" / "SKILL.md").write_text(SAMPLE_MODE)
    (tmp_path / "sample-mode" / "evals").mkdir()
    (tmp_path / "sharp-mode.md").write_text(SHARP_MODE)
    (tmp_path / "fortune-mode.md").write_text(FORTUNE_MODE)
    (tmp_path / "game-mode.md").write_text(GAME_MODE)
    (tmp_path / "media-mode.md").write_text(MEDIA_MODE)
    (tmp_path / "alt-mode.md").write_text("---\nname: Display Mode\n---\n# Display mode\n")
    (tmp_path / "limited-mode").mkdir()
    (tmp_path / "limited-mode" / "SKILL.md").write_text(LIMITED_MODE)
    (tmp_path / "_harness").mkdir()
    (tmp_path / "_harness" / "SKILL.md").write_text("---\nname: harness\n---\n# h\nx\n")
    return tmp_path


def _load(monkeypatch, d):
    monkeypatch.setenv("VOICE_SKILLS_DIR", str(d))
    intents = d.parent / "skill_intents.json"
    intents.write_text(
        '{"skills":['
        '{"id":"sample-mode","names":["sample mode"],"patterns":["what would {name} do {rest}"]},'
        '{"id":"sharp-mode","names":["sharp mode"],"patterns":["roast {object}"]},'
        '{"id":"fortune-mode","names":["fortune mode"],"patterns":["give me a fake horoscope {rest}"]},'
        '{"id":"game-mode","names":["game mode"],"patterns":["be the trivia host"]},'
        '{"id":"alt-mode","names":["display mode"],"patterns":["invoke {name} {rest}"]}'
        ']}'
    )
    monkeypatch.setenv("VOICE_SKILL_INTENTS", str(intents))
    from examples.tools import skill_mode

    return importlib.reload(skill_mode)


def test_lists_generic_mode_names_without_voice_triggers(monkeypatch, skills_dir):
    mod = _load(monkeypatch, skills_dir)
    d = mod.TOOL_DEF
    assert d["name"] == "skill_mode"
    desc = d["description"]
    assert "- sample-mode" in desc
    assert "- sharp-mode" in desc
    assert "harness" not in desc and "- limited-mode" not in desc
    assert "/sample-mode" not in desc  # slash commands are not spoken triggers
    assert "what would sample mode do" not in desc
    assert "my brother Dave" not in desc


def test_not_offered_without_dir(monkeypatch):
    monkeypatch.delenv("VOICE_SKILLS_DIR", raising=False)
    from examples.tools import skill_mode

    assert importlib.reload(skill_mode).TOOL_DEF is None


def test_named_mode_phrase_selects_guide_and_output_is_clean_and_capped(monkeypatch, skills_dir):
    monkeypatch.setenv("VOICE_SKILLS_MAX_CHARS", "4000")
    mod = _load(monkeypatch, skills_dir)
    out = mod.run("what would sample mode do about my landlord")
    assert out.startswith("VOICE MODE: sample-mode")
    assert "Sermon, then plan" in out and "Never give medical advice" in out
    assert "gif" not in out.lower() and "telegram" not in out.lower()
    assert "name: sample-mode" not in out and "a long comment block" not in out
    guide = out.split("---\nUser request:")[0]
    assert len(guide) <= 4000 + 100
    assert "spoken aloud" in out and "no markdown" in out
    assert "my landlord" in out


def test_name_first_and_skill_kwarg(monkeypatch, skills_dir):
    mod = _load(monkeypatch, skills_dir)
    out = mod.run("please roast my brother Dave")
    assert out.startswith("VOICE MODE: sharp-mode") and "User request: please roast my brother Dave" in out
    assert mod.run("anything", skill="sharp-mode").startswith("VOICE MODE: sharp-mode")
    assert mod.run("alt-mode: an example request").startswith("VOICE MODE: Display Mode")


def test_voice_phrases_select_names_and_reject_incidental_single_word_triggers(monkeypatch, skills_dir):
    mod = _load(monkeypatch, skills_dir)
    assert mod.run("please roast my brother").startswith("VOICE MODE: sharp-mode")
    assert mod.run("give me a fake horoscope").startswith("VOICE MODE: fortune-mode")
    assert mod.run("be the trivia host").startswith("VOICE MODE: game-mode")
    assert "VOICE MODE:" not in mod.run("my youtube is slow")
    assert "VOICE MODE:" not in mod.run("I watched youtube all night")


def test_unknown_request_lists_modes(monkeypatch, skills_dir):
    mod = _load(monkeypatch, skills_dir)
    out = mod.run("do a backflip")
    assert "sample-mode" in out and "sharp-mode" in out and "VOICE MODE" not in out


def test_ordinary_words_signal_and_sticker_survive(monkeypatch, skills_dir):
    mod = _load(monkeypatch, skills_dir)
    out = mod.run("sample-mode help")
    assert "The signal to start is the bell." in out
    assert "A sticker on the fridge means the chore is done." in out
    assert "Telegram link" not in out and "gif_search" not in out


# ---------------------------------------------------------------------------
# Slice B: modes that behave like the originals (skip list, whole guides, sibling files, extras,
# recent list, search-backed settle).
# ---------------------------------------------------------------------------

import json

BIG_MODE = '''---
name: big-mode
requires_tools: []
---

# big-mode

Intro line.

## Shape

''' + ("- shape rule that must survive the cap. " * 90) + '''

## On the table

''' + ("- fair game item that must survive the cap. " * 90) + '''

## Off the table (these ONLY)

- Never kids.
- Never slurs.

## Examples

''' + ("- example line that is allowed to go first. " * 60) + '''

## What this is NOT

- Not a therapy session.
'''

SEARCH_MODE = '''---
name: judge-mode
requires_tools: ["web_search", "fetch_url", "calculator"]
---

# judge-mode

Adjudicate a factual disagreement.

## Rules

- If the question is a matter of opinion, refuse in voice.
- If the search failed, say 'i couldn't find a clean answer' and move on.
'''

TOOLY_MODE = '''---
name: tooly-mode
requires_tools: ["gif_search"]
---

# tooly-mode

Needs gifs.
'''


def _lurker_like(tmp_path, monkeypatch, intents=None, **env):
    """A folder of skills (directory skills with sibling files) plus private dirs, all under tmp_path."""
    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "big-mode").mkdir()
    (skills / "big-mode" / "SKILL.md").write_text(BIG_MODE)
    (skills / "big-mode" / "patterns.md").write_text(
        "# MOVE LIBRARY - structure catalog\n\nMove one: pivot.\n\nSend it to Telegram when done.\n\n## 1. Pivot\n\nBody.\n")
    (skills / "big-mode" / "notes.md").write_text("Plain notes with no heading.\n")
    (skills / "big-mode" / "evals").mkdir()
    (skills / "big-mode" / "evals" / "x.md").write_text("EVAL FILE MUST NOT APPEAR\n")
    (skills / "big-mode" / "data.json").write_text('{"no": 1}')
    (skills / "judge-mode").mkdir()
    (skills / "judge-mode" / "SKILL.md").write_text(SEARCH_MODE)
    (skills / "tooly-mode").mkdir()
    (skills / "tooly-mode" / "SKILL.md").write_text(TOOLY_MODE)
    (skills / "game-mode.md").write_text(GAME_MODE)
    extras = tmp_path / "extras"
    extras.mkdir()
    (extras / "big-mode.md").write_text("# Exception: private teeth\n\nPrivate extra text.\n")
    state = tmp_path / "state"
    intents_path = tmp_path / "intents.json"
    data = intents if intents is not None else {"skills": [
        {"id": "big-mode", "names": ["big mode", "bigs"], "patterns": ["bigs {rest}"]},
        {"id": "judge-mode", "names": ["judge"], "patterns": ["judge this {rest}"]},
    ]}
    intents_path.write_text(json.dumps(data))
    monkeypatch.setenv("VOICE_SKILLS_DIR", str(skills))
    monkeypatch.setenv("VOICE_SKILL_INTENTS", str(intents_path))
    monkeypatch.setenv("VOICE_SKILL_EXTRAS", str(extras))
    monkeypatch.setenv("VOICE_SKILLS_STATE", str(state))
    for key in ("VOICE_SKILLS_SKIP", "VOICE_SKILLS_MAX_CHARS"):
        monkeypatch.delenv(key, raising=False)
    for key, val in env.items():
        monkeypatch.setenv(key, val)
    from examples.tools import skill_mode

    return importlib.reload(skill_mode), skills, extras, state


def test_skip_list_from_env_and_from_the_intents_file(monkeypatch, tmp_path):
    mod, *_ = _lurker_like(tmp_path, monkeypatch, VOICE_SKILLS_SKIP="game-mode, big-mode")
    desc = mod.TOOL_DEF["description"]
    assert "- game-mode" not in desc and "- big-mode" not in desc and "- judge-mode" in desc
    assert "VOICE MODE" not in mod.run("anything", skill="game-mode")
    assert "VOICE MODE" not in mod.run("big-mode hello")
    # the private intents file can carry the list too (no service env change needed)
    (tmp_path / "second").mkdir()
    mod, *_ = _lurker_like(tmp_path / "second", monkeypatch, intents={"skills": [], "skip": ["game-mode"]})
    assert "- game-mode" not in mod.TOOL_DEF["description"] and "- big-mode" in mod.TOOL_DEF["description"]


def test_cap_never_cuts_a_section_and_drops_examples_first(monkeypatch, tmp_path):
    mod, *_ = _lurker_like(tmp_path, monkeypatch)
    out = mod.run("big-mode go")
    guide = out.split("---\nUser request:")[0]
    assert len(BIG_MODE) > 4000
    for heading in ("## Shape", "## On the table", "## Off the table (these ONLY)", "## What this is NOT"):
        assert heading in guide
    assert "- Never kids." in guide and "- Never slurs." in guide
    assert "example line that is allowed to go first" in guide  # under the default cap the examples stay
    # a smaller cap removes the examples, never the limits
    monkeypatch.setenv("VOICE_SKILLS_MAX_CHARS", "9000")
    mod = importlib.reload(mod)
    guide = mod.run("big-mode go").split("---\nUser request:")[0]
    assert "example line that is allowed to go first" not in guide
    assert "## Off the table (these ONLY)" in guide and "- Never slurs." in guide
    assert "## Shape" in guide and "## On the table" in guide and "## What this is NOT" in guide


def test_sibling_markdown_files_and_private_extras_are_appended(monkeypatch, tmp_path):
    mod, skills, extras, _ = _lurker_like(tmp_path, monkeypatch)
    out = mod.run("big-mode go")
    assert "# MOVE LIBRARY - structure catalog" in out and "Move one: pivot." in out
    assert "## 1. Pivot" in out
    assert "# NOTES" in out and "Plain notes with no heading." in out  # no own H1: heading from the file name
    assert "EVAL FILE MUST NOT APPEAR" not in out and '"no": 1' not in out
    assert "telegram" not in out.lower()  # chat-platform parts are removed from siblings too
    assert "# Exception: private teeth" in out and "Private extra text." in out
    assert out.index("Intro line.") < out.index("MOVE LIBRARY") < out.index("private teeth")
    # no extras file, no extras; a mode without siblings is unchanged
    (extras / "big-mode.md").unlink()
    assert "private teeth" not in importlib.reload(mod).run("big-mode go")


def test_whole_assembled_output_fits_the_result_cap_the_server_applies(monkeypatch, tmp_path):
    mod, skills, *_ = _lurker_like(tmp_path, monkeypatch)
    (skills / "big-mode" / "patterns.md").write_text("# MOVES\n\n" + ("A move of twenty chars. " * 900))  # about 21 KB
    out = importlib.reload(mod).run("big-mode go")
    assert len(out) > 30000
    assert isinstance(mod.RESULT_CHARS, int) and len(out) <= mod.RESULT_CHARS
    assert mod.TIMEOUT_S >= 10  # a search-backed mode needs the search time


def _hits():
    return [
        {"title": "Pluto - Wikipedia", "body": "In 2006 the IAU reclassified Pluto as a dwarf planet.", "href": "https://x.test/pluto"},
        {"title": "IAU resolution", "body": "Pluto does not clear its orbit.", "href": "https://x.test/iau"},
    ]


def test_search_backed_mode_loads_and_runs_a_real_search_in_the_same_turn(monkeypatch, tmp_path):
    mod, *_ = _lurker_like(tmp_path, monkeypatch)
    assert "- judge-mode" in mod.TOOL_DEF["description"]
    assert "- tooly-mode" not in mod.TOOL_DEF["description"]  # a mode needing other tools stays out
    seen = []
    monkeypatch.setattr(mod, "_web_search", lambda q: seen.append(q) or _hits())
    out = mod.run("judge-mode: judge this argument is Pluto a planet")
    assert seen == ["is Pluto a planet"]  # the lead-in words are not searched
    assert "SEARCH RESULTS" in out and "Pluto - Wikipedia" in out and "dwarf planet" in out
    assert "(x.test)" in out and "https://" not in out  # the source is a host to say, not a URL to read out
    assert "only from" in out.lower() and "do not call" in out.lower()
    # plain modes never search
    seen.clear()
    mod.run("big-mode go")
    assert seen == []


def test_search_backed_mode_failure_says_so_instead_of_guessing(monkeypatch, tmp_path):
    mod, *_ = _lurker_like(tmp_path, monkeypatch)

    def boom(q):
        raise RuntimeError("network down")

    monkeypatch.setattr(mod, "_web_search", boom)
    out = mod.run("judge-mode: judge this argument is Pluto a planet")
    assert "SEARCH FAILED" in out and "couldn't find a clean answer" in out
    monkeypatch.setattr(mod, "_web_search", lambda q: [])
    assert "SEARCH FAILED" in mod.run("judge-mode: judge this argument is Pluto a planet")
    # no question given: ask for it, do not search
    called = []
    monkeypatch.setattr(mod, "_web_search", lambda q: called.append(q) or _hits())
    out = mod.run("judge-mode: judge this")
    assert called == [] and "what" in out.lower()


def test_instruction_lets_steps_be_spoken_and_keeps_the_guide_length(monkeypatch, tmp_path):
    mod, *_ = _lurker_like(tmp_path, monkeypatch)
    out = mod.run("big-mode go")
    assert "spoken aloud" in out and "no markdown" in out
    assert "first, second" in out
    assert "no lists" not in out.lower()


def test_recent_list_per_skill_and_target_keeps_ten_and_survives_a_bad_file(monkeypatch, tmp_path):
    mod, _, _, state = _lurker_like(tmp_path, monkeypatch)
    first = mod.run("big-mode: bigs my car")
    assert "DO NOT REPEAT" not in first  # nothing earlier
    mod.record_output("big-mode", "bigs my car", "your car is held together by rust and hope")
    second = mod.run("big-mode: bigs my car")
    assert "RECENT" in second and "DO NOT REPEAT" in second
    assert "rust and hope" in second
    # another target does not see it
    assert "rust and hope" not in mod.run("big-mode: bigs my brother")
    # only the last ten are kept
    for i in range(14):
        mod.record_output("big-mode", "bigs my car", "line number %d" % i)
    kept = json.loads((state / "recent.json").read_text())
    assert len(kept["big-mode"]["my car"]) == 10
    third = mod.run("big-mode: bigs my car")
    assert "line number 13" in third and "line number 3" not in third
    # a corrupt state file never breaks a mode
    (state / "recent.json").write_text("{not json")
    assert mod.run("big-mode: bigs my car").startswith("VOICE MODE: big-mode")


def test_recent_list_without_outputs_still_tells_the_model_it_was_asked_before(monkeypatch, tmp_path):
    mod, *_ = _lurker_like(tmp_path, monkeypatch)
    mod.run("big-mode: bigs my car")
    again = mod.run("big-mode: bigs my car")
    assert "DO NOT REPEAT" in again and "asked for this target" in again


def test_fresh_import_the_way_voice_tools_loads_a_drop_in(monkeypatch, tmp_path):
    """importlib.reload keeps the old module globals; a first import must work on its own."""
    import importlib.util
    import sys

    mod, *_ = _lurker_like(tmp_path, monkeypatch)
    path = mod.__file__
    spec = importlib.util.spec_from_file_location("voice_dropin_skill_mode_fresh", path)
    fresh = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = fresh
    try:
        spec.loader.exec_module(fresh)
    finally:
        sys.modules.pop(spec.name, None)
    assert fresh.TOOL_DEF["name"] == "skill_mode"
    assert "# MOVE LIBRARY - structure catalog" in fresh.run("big-mode go")


def test_pre_last_and_substitution_extras_shape_the_sent_copy(monkeypatch, tmp_path):
    mod, skills, extras, _ = _lurker_like(tmp_path, monkeypatch)
    (skills / "big-mode" / "SKILL.md").write_text(BIG_MODE + "\n- 'Buddy says: 1) do it.'\n")
    (extras / "big-mode.pre.md").write_text("# BEFORE\n\nThe user asked: {request}\n")
    (extras / "big-mode.last.md").write_text("# LAST WORD\n\nSpeak as yourself.\n")
    (extras / "big-mode.sub.json").write_text(json.dumps([["Buddy says:\\s*", ""], ["Intro line\\.", "Intro replaced."]]))
    mod = importlib.reload(mod)
    mod.run("big-mode: bigs my car")  # first call: nothing recent yet
    out = mod.run("big-mode: bigs my car")
    assert "The user asked: bigs my car" in out  # {request} is the asked text
    assert out.index("# BEFORE") < out.index("# big-mode") < out.index("# MOVE LIBRARY")
    assert out.index("# Exception: private teeth") < out.index("DO NOT REPEAT") < out.index("# LAST WORD") < out.index("User request:")
    assert "Buddy says" not in out and "1) do it." in out  # substitutions run on the sent copy of the guide
    assert "Intro replaced." in out and "Intro line." not in out


def test_missing_or_broken_pre_last_sub_files_change_nothing(monkeypatch, tmp_path):
    mod, skills, extras, _ = _lurker_like(tmp_path, monkeypatch)
    (extras / "big-mode.sub.json").write_text("{not json")
    (extras / "big-mode.last.md").write_text("   \n")
    out = importlib.reload(mod).run("big-mode go")
    assert out.startswith("VOICE MODE: big-mode\n\n# big-mode") and "Intro line." in out


# ---- private skills dir ----------------------------------------------------

PRIVATE_GUIDE = "---\nname: joke\ndescription: private\n---\n\n# joke\n\nPRIVATE JOKE GUIDE BODY.\n"


def test_private_dir_adds_modes_and_wins_a_clash_and_unset_changes_nothing(monkeypatch, tmp_path):
    private = tmp_path / "private"
    (private / "joke").mkdir(parents=True)
    (private / "joke" / "SKILL.md").write_text(PRIVATE_GUIDE)
    (private / "big-mode").mkdir()
    (private / "big-mode" / "SKILL.md").write_text("---\nname: big-mode\n---\n\n# big-mode\n\nPRIVATE BIG WINS.\n")
    mod, *_ = _lurker_like(tmp_path, monkeypatch, VOICE_SKILLS_PRIVATE_DIR=str(private))
    desc = mod.TOOL_DEF["description"]
    assert "- joke" in desc and "- big-mode" in desc and desc.count("- big-mode") == 1
    assert "PRIVATE JOKE GUIDE BODY." in mod.run("joke: hello")
    out = mod.run("big-mode go")
    assert "PRIVATE BIG WINS." in out and "Intro line." not in out
    # unset: the shared folder only, as before
    monkeypatch.delenv("VOICE_SKILLS_PRIVATE_DIR")
    mod = importlib.reload(mod)
    assert "- joke" not in mod.TOOL_DEF["description"]
    assert "Intro line." in mod.run("big-mode go") and "PRIVATE BIG WINS." not in mod.run("big-mode go")


def test_private_dir_alone_offers_its_modes(monkeypatch, tmp_path):
    private = tmp_path / "private"
    (private / "joke").mkdir(parents=True)
    (private / "joke" / "SKILL.md").write_text(PRIVATE_GUIDE)
    mod, *_ = _lurker_like(tmp_path, monkeypatch, VOICE_SKILLS_PRIVATE_DIR=str(private))
    monkeypatch.delenv("VOICE_SKILLS_DIR")
    mod = importlib.reload(mod)
    assert "- joke" in mod.TOOL_DEF["description"] and "- big-mode" not in mod.TOOL_DEF["description"]


def test_private_dir_mode_is_picked_by_the_intent_allowlist(monkeypatch, tmp_path):
    private = tmp_path / "private"
    (private / "joke").mkdir(parents=True)
    (private / "joke" / "SKILL.md").write_text(PRIVATE_GUIDE)
    intents = {"skills": [{"id": "joke", "names": ["joke"], "patterns": ["tell me a joke", "tell me a joke {rest}"]}]}
    # skill_mode prefers the framework's installed turn_intents, which is whatever patch pack was last
    # applied there; pin this repo's copy so the test checks this tree, not the box it runs on.
    import sys
    from patches import turn_intents as repo_turn_intents

    monkeypatch.setitem(sys.modules, "speech_to_speech.turn_intents", repo_turn_intents)
    try:
        import speech_to_speech
        monkeypatch.setattr(speech_to_speech, "turn_intents", repo_turn_intents, raising=False)
    except ImportError:
        pass
    mod, *_ = _lurker_like(tmp_path, monkeypatch, intents=intents, VOICE_SKILLS_PRIVATE_DIR=str(private))
    out = mod.run("tell me a joke about cats")  # no mode name: only the allowlist can select it
    assert out.startswith("VOICE MODE: joke") and "PRIVATE JOKE GUIDE BODY." in out


# ---- retrieval bank --------------------------------------------------------

HEADER = ("JOKE BANK: tell ONE of these jokes, retold in your own voice with the same punchline. "
          "Write your own only if none of them fits what was asked.")


def _bank_env(monkeypatch, tmp_path, rows, lines=None, skill="big-mode"):
    monkeypatch.setenv("VOICE_SKILL_BANK_RIFF", "0")  # retell unless a test asks for riffs
    mod, skills, extras, state = _lurker_like(tmp_path, monkeypatch)
    text = "\n".join(lines if lines is not None else [json.dumps(r) for r in rows]) + "\n"
    (extras / (skill + ".bank.jsonl")).write_text(text)
    return importlib.reload(mod), extras, state


def _row(i, styles, form=None, credit=None):
    return {"id": "j%d" % i, "text": "TEXT-%d" % i, "styles": styles, "form": form, "credit": credit}


def _shown(out):
    import re
    return sorted(int(n) for n in re.findall(r"TEXT-(\d+)", out))


def test_no_bank_file_means_no_bank_block(monkeypatch, tmp_path):
    mod, *_ = _lurker_like(tmp_path, monkeypatch)
    out = mod.run("big-mode go")
    assert "JOKE BANK" not in out


def test_bank_block_has_the_exact_header_three_jokes_and_credits(monkeypatch, tmp_path):
    rows = [_row(i, ["one-liner"], credit="Some Comic" if i == 1 else None) for i in range(1, 9)]
    mod, _, state = _bank_env(monkeypatch, tmp_path, rows)
    out = mod.run("big-mode: tell me a joke")
    assert HEADER in out
    assert len(_shown(out)) == 3
    guide, _, tail = out.partition(HEADER)
    assert tail.index("TEXT-") < tail.index("User request:")
    assert out.index("Intro line.") < out.index(HEADER)  # after the guide
    if 1 in _shown(out):
        assert "TEXT-1 (credit: Some Comic)" in out
    ids = json.loads((state / "recent.json").read_text())["_bank"]["big-mode"]
    assert sorted(ids) == sorted("j%d" % n for n in _shown(out))


def test_bank_style_and_clean_filters_and_dirty_is_eligible_by_default(monkeypatch, tmp_path):
    rows = ([_row(i, ["dirty"]) for i in range(1, 4)] + [_row(i, ["dark"]) for i in range(4, 7)]
            + [_row(i, ["pun", "dad"]) for i in range(7, 10)] + [_row(i, ["one-liner"]) for i in range(10, 13)])
    mod, _, state = _bank_env(monkeypatch, tmp_path, rows)

    def fresh(request):
        (state / "recent.json").unlink(missing_ok=True)
        return _shown(mod.run("big-mode: " + request))

    assert fresh("tell me a dirty joke") == [1, 2, 3]
    assert fresh("tell me a dark joke") == [4, 5, 6]
    assert fresh("tell me a dad joke") == [7, 8, 9]
    seen = set()
    for _ in range(40):  # no style asked: dirty and dark are eligible
        seen |= set(fresh("tell me a joke"))
    assert seen & {1, 2, 3} and seen & {4, 5, 6}
    for request in ("tell me a clean joke", "tell me a joke for my kids"):
        for _ in range(25):
            assert not set(fresh(request)) & {1, 2, 3, 4, 5, 6}, request
    # clean wins over a dirty ask, and the dirty ones never come back as 'fallback'
    for _ in range(25):
        assert not set(fresh("tell me a clean dirty joke")) & {1, 2, 3, 4, 5, 6}


def test_bank_dad_in_a_sentence_is_not_a_style(monkeypatch, tmp_path):
    rows = [_row(i, ["dad"]) for i in range(1, 4)] + [_row(i, ["pun"]) for i in range(4, 40)]
    mod, _, state = _bank_env(monkeypatch, tmp_path, rows)
    hits = 0
    for _ in range(30):
        (state / "recent.json").unlink(missing_ok=True)
        hits += _shown(mod.run("big-mode: a joke about my dad")) == [1, 2, 3]
    assert hits < 30


def test_bank_comedian_filter_matches_form_or_credit_by_full_or_last_name(monkeypatch, tmp_path):
    rows = ([_row(i, ["one-liner"], form="Rodney Dangerfield") for i in range(1, 4)]
            + [_row(4, ["pun"], credit="Steven Wright")]
            + [_row(i, ["pun"]) for i in range(5, 30)])
    mod, _, state = _bank_env(monkeypatch, tmp_path, rows)

    def fresh(request):
        (state / "recent.json").unlink(missing_ok=True)
        return _shown(mod.run("big-mode: " + request))

    assert fresh("a joke like Dangerfield") == [1, 2, 3]
    assert fresh("tell me a joke in the style of Rodney Dangerfield") == [1, 2, 3]
    out = fresh("joke like steven wright")
    assert 4 in out and len(out) == 3  # one match, topped up from the rest


def test_bank_falls_back_to_any_style_when_the_filter_leaves_fewer_than_three(monkeypatch, tmp_path):
    rows = [_row(1, ["anti"]), _row(2, ["dirty"]), _row(3, ["pun"]), _row(4, ["story"]), _row(5, ["dark"])]
    mod, _, state = _bank_env(monkeypatch, tmp_path, rows)
    out = _shown(mod.run("big-mode: tell me an anti joke"))
    assert 1 in out and len(out) == 3
    (state / "recent.json").unlink()
    out = _shown(mod.run("big-mode: tell me a clean anti joke"))  # fallback still honours clean
    assert len(out) == 3 and not set(out) & {2, 5}


def test_bank_thirty_day_no_repeat_per_skill_and_expiry(monkeypatch, tmp_path):
    rows = [_row(i, ["pun"]) for i in range(1, 10)]
    mod, _, state = _bank_env(monkeypatch, tmp_path, rows)
    first = _shown(mod.run("big-mode: tell me a joke"))
    second = _shown(mod.run("big-mode: tell me a joke"))
    third = _shown(mod.run("big-mode: tell me a joke"))
    assert sorted(first + second + third) == list(range(1, 10))  # nothing repeats until the bank is used up
    # age every record past 30 days: all eligible again, and the stale records are pruned on the next write
    data = json.loads((state / "recent.json").read_text())
    for jid in data["_bank"]["big-mode"]:
        data["_bank"]["big-mode"][jid] -= 31 * 86400
    (state / "recent.json").write_text(json.dumps(data))
    again = _shown(mod.run("big-mode: tell me a joke"))
    assert len(again) == 3
    assert len(json.loads((state / "recent.json").read_text())["_bank"]["big-mode"]) == 3
    # the bank record does not disturb the skill's recent list
    assert "big-mode" in json.loads((state / "recent.json").read_text())


def test_bank_exhausted_repeats_the_oldest_rather_than_showing_nothing(monkeypatch, tmp_path):
    rows = [_row(i, ["pun"]) for i in range(1, 5)]
    mod, _, state = _bank_env(monkeypatch, tmp_path, rows)
    mod.run("big-mode: tell me a joke")
    out = _shown(mod.run("big-mode: tell me a joke"))
    assert len(out) == 3 and len(set(out)) == 3


def test_bank_malformed_lines_are_skipped_not_fatal(monkeypatch, tmp_path):
    good = [json.dumps(_row(i, ["pun"])) for i in range(1, 4)]
    bad = ["{not json", "[1, 2]", "42", '{"id": "x"}', '{"text": "no id"}', '{"id": "", "text": "blank id"}',
           '{"id": "s", "text": "TEXT-77", "styles": "pun", "credit": 5}', "", "   ", '{"id": "j1", "text": "DUPE"}']
    mod, _, state = _bank_env(monkeypatch, tmp_path, None, lines=bad[:4] + good + bad[4:])
    out = mod.run("big-mode: tell me a joke")
    assert HEADER in out and "DUPE" not in out and "blank id" not in out and "no id" not in out
    assert len(_shown(out)) == 3 and set(_shown(out)) <= {1, 2, 3, 77}
    assert out.startswith("VOICE MODE: big-mode")
    # a file of nothing but junk: no block, no crash
    (tmp_path / "extras" / "big-mode.bank.jsonl").write_bytes(b"\xff\xfe junk\n{{{\n")
    assert "JOKE BANK" not in importlib.reload(mod).run("big-mode: tell me a joke")


def test_bank_is_generic_per_skill_id_and_state_survives_a_corrupt_file(monkeypatch, tmp_path):
    rows = [_row(i, ["pun"]) for i in range(1, 6)]
    mod, extras, state = _bank_env(monkeypatch, tmp_path, rows, skill="judge-mode")
    monkeypatch.setattr(mod, "_web_search", lambda q: _hits())
    assert "JOKE BANK" in mod.run("judge-mode: judge this argument is Pluto a planet")
    assert "JOKE BANK" not in mod.run("big-mode go")  # a skill without a bank file is untouched
    (state / "recent.json").write_text("{not json")
    assert "JOKE BANK" in mod.run("judge-mode: judge this argument is Pluto a planet")

def _no_search(monkeypatch, mod):
    called = []
    monkeypatch.setattr(mod, "_web_search", lambda q: called.append(q) or _hits())
    return called


def test_opinion_questions_get_the_fixed_reply_and_never_search(monkeypatch, tmp_path):
    mod, *_ = _lurker_like(tmp_path, monkeypatch)
    called = _no_search(monkeypatch, mod)
    for q in ("what is the best pizza topping", "is Python better than Rust", "is pineapple on pizza good",
              "is it worth it to buy a boat", "who is the greatest of all time", "should I get a dog",
              "cats or dogs", "which is cooler, trains or planes", "would you rather fly or swim",
              "is a sequel overrated"):
        out = mod.run("judge-mode: judge this " + q)
        assert "«That's opinion, there's no clean answer. Give me a fact to check and I'll settle it.»" in out, q
        assert "SEARCH RESULTS" not in out, q
    assert called == []


def test_fact_questions_still_search_and_list_the_sources(monkeypatch, tmp_path):
    mod, *_ = _lurker_like(tmp_path, monkeypatch)
    called = _no_search(monkeypatch, mod)
    for q in ("how tall is Mount Everest", "is a tomato a fruit", "is Everest taller than K2 or Lhotse"):
        out = mod.run("judge-mode: judge this " + q)
        assert "SEARCH RESULTS" in out, q
    assert len(called) == 3
    assert "1. Pluto - Wikipedia (x.test)" in out and "2. IAU resolution (x.test)" in out
    assert "name a source only from this list" in out.lower()
    assert "Name a source only from the numbered SOURCES list" in out
    assert "«That's opinion, there's no clean answer.»" in out and "hot dog a sandwich" in out
    assert "«I couldn't find a clean answer.»" in out


def _topic_rows():
    return ([{"id": "c%d" % i, "text": "TEXT-%d the cat sat on a mat" % i, "styles": ["dirty"], "form": None, "credit": None}
             for i in range(1, 3)]
            + [{"id": "c3", "text": "TEXT-3 my cats are clean freaks", "styles": ["pun"], "form": None, "credit": None},
               {"id": "c4", "text": "TEXT-4 a clean cat joke", "styles": ["pun"], "form": None, "credit": None}]
            + [_row(i, ["dirty"]) for i in range(5, 12)] + [_row(i, ["pun"]) for i in range(12, 20)])


def test_header_has_no_credit_clause_but_lines_keep_their_credit(monkeypatch, tmp_path):
    mod, *_ = _bank_env(monkeypatch, tmp_path, [_row(i, ["pun"], credit="Some Comic") for i in range(1, 4)])
    out = mod.run("big-mode: tell me a joke")
    assert "# " + HEADER in out and "as <credit> said" not in out
    assert out.count("(credit: Some Comic)") == 3


def test_bank_topic_words_outrank_everything_but_keep_style_and_clean(monkeypatch, tmp_path):
    mod, _, state = _bank_env(monkeypatch, tmp_path, _topic_rows())

    def fresh(request):
        (state / "recent.json").unlink(missing_ok=True)
        return _shown(mod.run("big-mode: " + request))

    # topic+style first, then topic, then the rest
    for _ in range(15):
        out = fresh("tell me a dirty joke about cats")
        assert {1, 2} <= set(out) and len(set(out) & {3, 4}) == 1 and len(out) == 3
    for _ in range(15):
        assert len(set(fresh("give me a joke about cats please")) & {1, 2, 3, 4}) == 3
    # plural and singular meet (trailing s)
    assert len(set(fresh("a joke about a cat")) & {1, 2, 3, 4}) == 3
    # clean is never relaxed for a topic hit
    for _ in range(20):
        assert not set(fresh("tell me a clean joke about cats")) & {1, 2}
    # no topic words left (joke/style/filler only): behaves as before, any bank joke
    seen = set()
    for _ in range(30):
        seen |= set(fresh("tell me a dirty joke"))
    assert seen & set(range(5, 12)) and not seen & {3, 4}


def test_bank_topic_keeps_dad_as_a_topic_but_not_as_a_style_word(monkeypatch, tmp_path):
    rows = ([{"id": "d1", "text": "TEXT-1 my dad fixed the sink", "styles": ["pun"], "form": None, "credit": None}]
            + [_row(i, ["dad"]) for i in range(2, 30)])
    mod, _, state = _bank_env(monkeypatch, tmp_path, rows)
    for _ in range(15):
        (state / "recent.json").unlink(missing_ok=True)
        assert 1 in _shown(mod.run("big-mode: a joke about my dad"))
    seen = set()
    for _ in range(15):  # "dad joke": a style, no topic, so the first joke has no special place
        (state / "recent.json").unlink(missing_ok=True)
        seen |= set(_shown(mod.run("big-mode: tell me a dad joke")))
    assert seen & set(range(2, 30))


# ---- riff mode and remembered replies --------------------------------------

RIFF_HEADER = ("JOKE BANK (examples of the craft): write ONE NEW joke about what was asked, using the same kind "
               "of trick as one of these. Do not reuse their setups or punchlines.")


class _FixedRng:
    """Stands in for the module's Random: a fixed draw, no shuffling."""

    def __init__(self, draw):
        self.draw = draw

    def random(self):
        return self.draw

    def shuffle(self, seq):
        return None


def _riff_bank(monkeypatch, tmp_path):
    rows = ([{"id": "c%d" % i, "text": "TEXT-%d the cat sat" % i, "styles": ["pun"], "form": None, "credit": None}
             for i in range(1, 4)] + [_row(i, ["pun"]) for i in range(4, 12)])
    return _bank_env(monkeypatch, tmp_path, rows)


def test_riff_env_one_and_zero_force_the_header_when_the_topic_is_covered(monkeypatch, tmp_path):
    mod, _, state = _riff_bank(monkeypatch, tmp_path)
    monkeypatch.setenv("VOICE_SKILL_BANK_RIFF", "1")
    out = mod.run("big-mode: tell me a joke about cats")
    assert "# " + RIFF_HEADER in out and HEADER not in out
    assert sorted(_shown(out)) == [1, 2, 3]  # still the best-tier jokes
    assert sorted(json.loads((state / "recent.json").read_text())["_bank"]["big-mode"]) == ["c1", "c2", "c3"]
    monkeypatch.setenv("VOICE_SKILL_BANK_RIFF", "0")
    (state / "recent.json").unlink()
    out = mod.run("big-mode: tell me a joke about cats")
    assert "# " + HEADER in out and RIFF_HEADER not in out


def test_riff_is_forced_when_a_topic_has_no_bank_joke_even_at_zero(monkeypatch, tmp_path):
    mod, _, state = _riff_bank(monkeypatch, tmp_path)
    monkeypatch.setenv("VOICE_SKILL_BANK_RIFF", "0")
    out = mod.run("big-mode: tell me a joke about submarines")
    assert "# " + RIFF_HEADER in out and len(_shown(out)) == 3  # three jokes still shown, as craft examples
    assert "big-mode" in json.loads((state / "recent.json").read_text())["_bank"]
    # no topic words at all: not forced
    out = mod.run("big-mode: tell me a joke")
    assert "# " + HEADER in out


def test_riff_probability_comes_from_the_injected_draw_and_bad_values_mean_half(monkeypatch, tmp_path):
    mod, _, state = _riff_bank(monkeypatch, tmp_path)
    for value in ("abc", "2", "-0.1", "nan", ""):
        monkeypatch.setenv("VOICE_SKILL_BANK_RIFF", value)
        assert mod._riff_probability() == 0.5, value
    monkeypatch.setenv("VOICE_SKILL_BANK_RIFF", "0.25")
    assert mod._riff_probability() == 0.25
    monkeypatch.delenv("VOICE_SKILL_BANK_RIFF")
    assert mod._riff_probability() == 0.5
    monkeypatch.setattr(mod, "_rng", _FixedRng(0.49))
    assert RIFF_HEADER in mod.run("big-mode: tell me a joke")
    (state / "recent.json").unlink()
    monkeypatch.setattr(mod, "_rng", _FixedRng(0.51))
    assert HEADER in mod.run("big-mode: tell me a joke")


def test_record_output_is_collapsed_cut_to_300_chars_and_shown_in_recent(monkeypatch, tmp_path):
    mod, _, state = _riff_bank(monkeypatch, tmp_path)
    mod.run("big-mode: tell me a joke about cats")
    told = "Why did the cat   sit on the\nmat? " + ("x" * 400)
    mod.record_output("big-mode", "tell me a joke about cats", told)
    entry = json.loads((state / "recent.json").read_text())["big-mode"]["tell me a joke about cats"][-1]
    assert len(entry["text"]) == 300 and "\n" not in entry["text"] and "cat sit on the mat?" in entry["text"]
    again = mod.run("big-mode: tell me a joke about cats")
    assert "RECENT - DO NOT REPEAT" in again and "Why did the cat sit on the mat?" in again
    assert "x" * 301 not in again


def test_recent_block_lists_the_last_five_texts_with_the_do_not_recycle_wording(monkeypatch, tmp_path):
    mod, *_ = _lurker_like(tmp_path, monkeypatch)
    for i in range(8):
        mod.run("big-mode: bigs my car")
        mod.record_output("big-mode", "bigs my car", "told line %d" % i)
    block = mod.run("big-mode: bigs my car")
    for kept in (3, 4, 5, 6, 7):
        assert "- told line %d" % kept in block
    assert "told line 2" not in block and "told line 0" not in block
    assert block.index("told line 3") < block.index("told line 7")  # oldest first
    assert "Do not recycle their structure, callbacks or punchlines. Find a new angle." in block


def test_no_recent_env_keeps_the_block_off_listed_modes_but_still_records(monkeypatch, tmp_path):
    mod, _, _, state = _lurker_like(tmp_path, monkeypatch, VOICE_SKILLS_NO_RECENT="Judge-Mode, other")
    monkeypatch.setattr(mod, "_web_search", lambda q: _hits())
    ask = "judge-mode: judge this argument is Pluto a planet"
    mod.run(ask)
    mod.record_output("judge-mode", "judge this argument is Pluto a planet", "Pluto is a dwarf planet.")
    again = mod.run(ask)
    assert "DO NOT REPEAT" not in again and "Pluto is a dwarf planet." not in again.split("SEARCH RESULTS")[0]
    stored = json.loads((state / "recent.json").read_text())["judge-mode"]
    assert any(e["text"] == "Pluto is a dwarf planet." for entries in stored.values() for e in entries)
    # modes not on the list, and an unset variable, behave as before
    mod.run("big-mode: bigs my car")
    assert "DO NOT REPEAT" in mod.run("big-mode: bigs my car")
    monkeypatch.delenv("VOICE_SKILLS_NO_RECENT")
    assert "DO NOT REPEAT" in mod.run(ask)


def test_recent_any_target_lists_the_newest_five_across_targets_and_no_recent_wins(monkeypatch, tmp_path):
    mod, *_ = _lurker_like(tmp_path, monkeypatch)
    for i, target in enumerate(["my car", "my brother", "my car", "the dog", "my brother", "my car", "the dog"]):
        mod.run("big-mode: bigs " + target)
        mod.record_output("big-mode", "bigs " + target, "told line %d" % i)
    per_target = mod.run("big-mode: bigs my car")
    assert "told line 3" not in per_target  # unchanged default: only this target's replies
    monkeypatch.setenv("VOICE_SKILLS_RECENT_ANY_TARGET", "Big-Mode")
    block = mod.run("big-mode: bigs something new")  # a target never seen
    for kept in (2, 3, 4, 5, 6):
        assert "- told line %d" % kept in block
    assert "told line 1" not in block and "told line 0" not in block
    assert block.index("told line 2") < block.index("told line 6")
    assert "Do not recycle their structure, callbacks or punchlines. Find a new angle." in block
    monkeypatch.setenv("VOICE_SKILLS_NO_RECENT", "big-mode")
    assert "DO NOT REPEAT" not in mod.run("big-mode: bigs something new")


def test_record_output_strips_the_affect_marker_and_sound_tags_before_the_cap(monkeypatch, tmp_path):
    mod, _, _, state = _lurker_like(tmp_path, monkeypatch)
    live = ("[affect: a sharp, biting roast - high energy, confident, slightly mocking] Dave isn't "
            "the sharpest tool in the shed. [laugh] He's the shed.")
    mod.run("big-mode: bigs dave")
    mod.record_output("big-mode", "bigs dave", live)
    stored = json.loads((state / "recent.json").read_text())["big-mode"]["dave"][-1]["text"]
    assert stored == "Dave isn't the sharpest tool in the shed. He's the shed."
    block = mod.run("big-mode: bigs dave")
    assert "affect" not in block.lower().split("recent - do not repeat")[1] and "[laugh]" not in block
    # a long marker no longer eats the 300-char budget
    mod.record_output("big-mode", "bigs dave", "[affect: " + "x" * 190 + "] " + "w" * 400)
    again = json.loads((state / "recent.json").read_text())["big-mode"]["dave"][-1]["text"]
    assert again == "w" * 300
    # nothing left after stripping: no entry text is attached
    mod.run("big-mode: bigs sam")
    mod.record_output("big-mode", "bigs sam", "[affect: flat] [laugh]")
    assert json.loads((state / "recent.json").read_text())["big-mode"]["sam"][-1]["text"] is None
    # ordinary brackets that are not tags survive
    mod.record_output("big-mode", "bigs dave", "Take [2 beers] and call me.")
    assert json.loads((state / "recent.json").read_text())["big-mode"]["dave"][-1]["text"] == "Take [2 beers] and call me."


# ---- recent_texts / find_repeat (VOICE_SKILLS_CHECK_REPEAT) ----

def test_find_repeat_by_similar_sentence_by_seven_word_run_and_ignoring_short_ones(monkeypatch, tmp_path):
    skill_mode, *_ = _lurker_like(tmp_path, monkeypatch)
    old = ["He looks like he was assembled from leftover parts and then put on sale for a clearance price. Ouch."]
    sentence, score = skill_mode.find_repeat(
        "Dave is fine. He looks like he was assembled from leftover parts and then put on sale for clearance!", old)
    assert sentence.startswith("He looks like he was assembled") and 0 < score <= 1
    sentence, _ = skill_mode.find_repeat(  # a 7-word run inside a different sentence
        "Honestly, assembled from leftover parts and then put on a shelf somewhere.", old)
    assert sentence and "leftover parts" in sentence
    assert skill_mode.find_repeat("Dave has a boat. It floats, mostly.", old) == (None, 0.0)
    assert skill_mode.find_repeat("Ouch.", ["Ouch."]) == (None, 0.0)  # short sentences never count
    assert skill_mode.find_repeat("", old) == (None, 0.0)
    assert skill_mode.find_repeat("Anything at all goes here today.", []) == (None, 0.0)


def test_find_repeat_ignores_case_punctuation_markers_and_sound_tags(monkeypatch, tmp_path):
    skill_mode, *_ = _lurker_like(tmp_path, monkeypatch)
    old = ["Why did the cat sit on the mat? Because it was the only thing it could find!"]
    sentence, _ = skill_mode.find_repeat(
        "[affect: wry] why DID the cat sit on the mat... [laugh] because it was the only thing it could find", old)
    assert sentence is not None


def test_recent_texts_are_the_ones_the_recent_block_shows(monkeypatch, tmp_path):
    mod, *_ = _lurker_like(tmp_path, monkeypatch)
    for n in range(7):
        mod.run("big-mode: bigs cat %d" % n)
        mod.record_output("big-mode", "bigs cat %d" % n, "Joke number %d told here today." % n)
    assert mod.recent_texts("big-mode", "bigs cat 6") == ["Joke number 6 told here today."]
    monkeypatch.setenv("VOICE_SKILLS_RECENT_ANY_TARGET", "big-mode")
    texts = mod.recent_texts("big-mode", "bigs something unrelated")
    assert texts == ["Joke number %d told here today." % n for n in range(2, 7)]
    block = mod.run("big-mode: bigs something unrelated")
    assert all(t in block for t in texts)
    monkeypatch.setenv("VOICE_SKILLS_NO_RECENT", "big-mode")
    assert mod.recent_texts("big-mode", "x") == []
    assert mod.recent_texts("nothing", "x") == []
