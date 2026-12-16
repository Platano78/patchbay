import os
from pathlib import Path

import pytest

from patches import turn_intents
from patches.turn_intents import parse_followup, parse_handoff, parse_confirmation, parse_media, parse_nearby, parse_picture


@pytest.mark.parametrize("utterance,task", [
    ("Have Hermes book a table", "book a table"),
    ("have Hermes to book a table", "book a table"),
    ("ask Hermes to compare the two", "compare the two"),
    ("tell Hermes email Dana", "email Dana"),
    ("get Hermes to look into this", "look into this"),
    ("let Hermes find a route", "find a route"),
    ("could you ask Hermes to compare the two", "compare the two"),
    ("would you have Hermes book a table", "book a table"),
    ("will you get Hermes to check the price", "check the price"),
    ("can you tell Hermes to email Dana", "email Dana"),
    ("ask Hermes about the return policy", "the return policy"),
    ("Have Hermès find the return policy", "find the return policy"),
    ("ask Hermes what the store hours are", "what the store hours are"),
    ("ask Hermes whether the store is open", "whether the store is open"),
    ("ask Hermes if the store is open", "if the store is open"),
    ("ask Hermes when the store opens", "when the store opens"),
    ("ask Hermes where the package is", "where the package is"),
    ("ask Hermes who owns the company", "who owns the company"),
    ("ask Hermes how the warranty works", "how the warranty works"),
    ("ask Hermes why the order was delayed", "why the order was delayed"),
    ("I want Hermes to find flights", "find flights"),
    ("I need Hermes to book a room", "book a room"),
    ("I'd like Hermes to compare plans", "compare plans"),
    ("Hermes, find a quiet hotel", "find a quiet hotel"),
    ("Hermes: book a table", "book a table"),
    ("Hermes find a quiet hotel", "find a quiet hotel"),
    ("Hermes please check the train times", "please check the train times"),
    ("Hermes can you compare these", "can you compare these"),
    ("Hermes could you draft a reply", "could you draft a reply"),
    ("Tell Hermes that I am out Friday", "Note from the owner: I am out Friday"),
    ("Okay, have Hermes find flights", "find flights"),
    ("Hey, ask Hermes to order flowers", "order flowers"),
    ("So, tell Hermes to send the note", "send the note"),
    ("And get Hermes to review this", "review this"),
    ("Um, let Hermes schedule a reminder", "schedule a reminder"),
    ("Please have Hermes write the summary", "write the summary"),
    ("Alright, Hermes, track the package", "track the package"),
    ("Have Hermes find flights to Denver. Friday after five.", "find flights to Denver. Friday after five"),
    ("First answer this. Have Hermes research the venue", "research the venue"),
    ("Have Hermes find it, and ask Hermes to compare options", "find it, and ask Hermes to compare options"),
    ("Please, could you tell Hermes to call the office", "call the office"),
    ("Have Hermes summarize the report", "summarize the report"),
    ("Hermes, organize my notes", "organize my notes"),
    ("Could you get Hermes to set a reminder", "set a reminder"),
    ("Tell Hermes to figure out the issue", "figure out the issue"),
    ("Have Hermes text Alex", "text Alex"),
])
def test_handoff_delegate_table(utterance, task):
    result = parse_handoff(utterance, names=("Hermes",))
    assert result.kind == "delegate"
    assert result.task == task


@pytest.mark.parametrize("utterance", [
    "Hermes is slow", "what is Hermes", "I told Hermes to stop",
    "my friend said ask Hermes", "her mess everywhere",
])
def test_handoff_ordinary_mentions_do_not_match(utterance):
    assert parse_handoff(utterance, names=("Hermes",)) is None


def test_handoff_refusal_incomplete_status_cancel_and_aliases():
    assert parse_handoff("don't ask Hermes to book it", names=("Hermes",)).kind == "refused"
    assert parse_handoff("ask Hermes", names=("Hermes",)).kind == "incomplete"
    assert parse_handoff("is Hermes done", names=("Hermes",)).kind == "status"
    assert parse_handoff("is Hermès done", names=("Hermes",)).kind == "status"
    assert parse_handoff("tell Hermes to stop", names=("Hermes",)).kind == "cancel"
    assert parse_handoff("Scout, find a hotel", names=("Hermes", "Scout (alias Scout)")).task == "find a hotel"


@pytest.mark.parametrize("name", ("Scout", "Scout", "Scout", "Scout", "Scout", "Hermes"))
def test_handoff_accepts_configured_recognizer_spellings(name):
    result = parse_handoff(f"{name}, find the receipt", names=("Scout", "Hermes", "Scout", "Scout", "Scout", "Scout"))
    assert result == turn_intents.Handoff("delegate", "find the receipt")


def test_handoff_uses_first_match_and_bounds_task_length():
    assert parse_handoff("Have Hermes find it. Have Hermes book it", names=("Hermes",)).task == "find it. Have Hermes book it"
    result = parse_handoff("Have Hermes " + "word " * 150, names=("Hermes",))
    assert len(result.task) <= 600


def test_handoff_followup_can_show_agent_result():
    assert parse_followup("show Hermes's result").kind == "agent_result"


def test_cancel_job_and_comma_address_require_real_task():
    assert parse_handoff("cancel Scout's job", names=("Scout", "Hermes")) == turn_intents.Handoff("cancel")
    for phrase in ("Scout, thanks for yesterday", "Scout, you there?"):
        assert parse_handoff(phrase, names=("Scout",)) is None
    assert parse_handoff("Scout, find a hotel", names=("Scout",)) == turn_intents.Handoff("delegate", "find a hotel")


def test_picture_intent_parses_make_draw_create_but_not_search_language():
    assert parse_picture("Make me a picture of a red fox") == "a red fox"
    assert parse_picture("Draw a picture of a tiny moon") == "a tiny moon"
    assert parse_picture("Can you create an image of a paper boat?") == "a paper boat"
    assert parse_picture("Show me a picture of a fox") is None


def test_picture_intent_rejects_negation_how_to_and_past_reports():
    for text in (
        "don't make a picture of a cat",
        "do not make a picture of a cat",
        "never make a picture of a cat",
        "how do I draw a cat?",
        "I asked you to draw a cat yesterday",
    ):
        assert parse_picture(text) is None, text


def test_picture_intent_accepts_direct_creation_with_two_adjectives():
    assert parse_picture("make me a funny picture of a cat") == "a funny cat"
    assert parse_picture("draw me a cartoon of a cat") == "a cat"
    assert parse_picture("paint a quick sketch of a cat") == "a cat"
    assert parse_picture("make a funny little picture of a cat") == "a funny little cat"


def test_picture_intent_preserves_articles_after_modifiers():
    assert parse_picture("make a big picture of the sun") == "the big sun"
    assert parse_picture("make me a nice picture of my dog") == "my nice dog"


def test_quiet_schedule_defaults_and_can_be_overridden(monkeypatch):
    from datetime import datetime
    from patches import places_schedule

    monkeypatch.delenv("VOICE_PLACES_QUIET_WINDOWS", raising=False)
    assert places_schedule.quiet_window_reason(datetime(2026, 12, 4, 9, 0))
    assert places_schedule.quiet_window_reason(datetime(2026, 12, 5, 3, 5))
    assert places_schedule.quiet_window_reason(datetime(2026, 12, 5, 12, 0)) is None
    monkeypatch.setenv("VOICE_PLACES_QUIET_WINDOWS", "Daily@12:00-13:00")
    assert places_schedule.quiet_window_reason(datetime(2026, 12, 5, 12, 30))
    assert places_schedule.quiet_window_reason(datetime(2026, 12, 5, 3, 5)) is None


def test_nearby_category_and_locality():
    resolved = []
    intent = parse_nearby("Any coffee near Brooklyn?", lambda name: resolved.append(name) or {"lat": 1})
    assert intent.what == ("cafe", "cuisine:coffee_shop")
    assert intent.anchor_place == "Brooklyn"
    assert resolved == ["Brooklyn"]


def test_nearby_name_target_is_left_for_local_fts_validation():
    intent = parse_nearby("What's the closest Wawa near me?")
    assert intent.target_name == "Wawa"
    assert intent.what == ("name:wawa",)


def test_nearby_non_intents_stay_false():
    examples = (
        "how close is the Knicks game",
        "near the end of the movie",
        "I'm nearly done",
        "what's the nearest star",
        "nearest neighbour algorithm",
        "remember I live near the park",
    )
    assert all(parse_nearby(example) is None for example in examples)
    assert parse_nearby("near the end of the tunnel") is None
    assert parse_nearby("parked near the park") is None


def test_nearby_cues_do_not_fire_on_ordinary_nearby_phrases():
    for utterance in (
        "I parked near the park",
        "I sat near the bar",
        "we live near the school",
    ):
        assert parse_nearby(utterance) is None, utterance


def test_nearby_cues_still_match_place_requests():
    for utterance in (
        "is there a bar near me",
        "coffee near here",
        "closest gas station",
    ):
        assert parse_nearby(utterance) is not None, utterance


def test_place_like_category_allows_near_without_you_here():
    assert parse_nearby("coffee near Brooklyn") is not None


def test_owner_food_question_with_explicit_town_is_server_intent():
    intent = parse_nearby("Hey what's there to eat around me? I'm in Denver")
    assert intent is not None
    assert intent.anchor_place == "Denver"
    assert intent.what == ("restaurant", "fast_food", "cafe")


def test_followups_cover_list_detail_and_direction():
    assert parse_followup("show the list").kind == "list"
    assert parse_followup("tell me more about the second one").ordinal == 2
    assert parse_followup("how far is the third one").kind == "direction"


def test_followups_accept_number_two_and_number_three_phrasing():
    assert parse_followup("number two").kind == "detail"
    assert parse_followup("tell me about number two").ordinal == 2
    followup = parse_followup("how far is number three")
    assert followup.kind == "direction" and followup.ordinal == 3


def _configure_skill_intents(tmp_path, monkeypatch):
    skills = tmp_path / "skills"
    skills.mkdir()
    for skill_id in ("sample-mode", "sharp-mode", "game-mode", "word-mode"):
        folder = skills / skill_id
        folder.mkdir()
        (folder / "SKILL.md").write_text(
            f"---\nname: {skill_id}\ndescription: legacy words\ntriggers: [\\\"ordinary chat\\\"]\n---\nGuide.\n",
            encoding="utf-8",
        )
    allowlist = tmp_path / "intents.json"
    allowlist.write_text(
        '{"intents":['
        '{"skill":"sample-mode","names":["bright comet"],"patterns":["what would {name} do {rest}","{name} what do you think {rest}","ask {name} {rest}"]},'
        '{"skill":"sharp-mode","names":["sharp one"],"patterns":["roast {object}"]},'
        '{"skill":"game-mode","names":["game guide"],"patterns":["be the {name}","start {name} {rest}","let\'s play trivia"]},'
        '{"skill":"word-mode","names":["word art"],"patterns":["make me a {name} {rest}"]}'
        ']}' , encoding="utf-8"
    )
    monkeypatch.setenv("VOICE_SKILLS_DIR", str(skills))
    monkeypatch.setenv("VOICE_SKILL_INTENTS", str(allowlist))
    return skills, allowlist


def test_skill_request_uses_only_allowlisted_invocation_templates(tmp_path, monkeypatch):
    _configure_skill_intents(tmp_path, monkeypatch)
    cases = {
        "What would Bright Comet do about my traffic": "sample-mode",
        "But Bright Comet do about my traffic.": "sample-mode",
        "Bright Comet what do you think about my inbox": "sample-mode",
        "ask Bright Comet about my inbox": "sample-mode",
        "please roast my brother": "sharp-mode",
        "be the game guide": "game-mode",
        "let's play trivia": "game-mode",
        "make me a word art of a cat": "word-mode",
    }
    for utterance, skill_id in cases.items():
        assert turn_intents.parse_skill_request(utterance) == (skill_id, utterance), utterance

    for utterance in (
        "ordinary chat: hello",
        "legacy words: hello",
        "I saw Bright Comet yesterday",
        "I saw Brite Comet yesterday",
        "roast chicken recipe please",
        "roast beef sandwich",
        "I will roast my brother later",
        "which sharp one should I buy",
    ):
        assert turn_intents.parse_skill_request(utterance) is None, utterance


def test_skill_request_needs_explicit_allowlist_and_armed_tool(tmp_path, monkeypatch):
    skills, _allowlist = _configure_skill_intents(tmp_path, monkeypatch)
    monkeypatch.delenv("VOICE_SKILL_INTENTS")
    assert turn_intents.parse_skill_request("What would Bright Comet do about my traffic") is None
    monkeypatch.setenv("VOICE_SKILL_INTENTS", str(tmp_path / "missing.json"))
    assert turn_intents.parse_skill_request("What would Bright Comet do about my traffic") is None


def test_skill_request_logs_and_ignores_bad_guide_or_allowlist_once(tmp_path, monkeypatch, caplog):
    skills, allowlist = _configure_skill_intents(tmp_path, monkeypatch)
    (skills / "broken-mode").mkdir()
    (skills / "broken-mode" / "SKILL.md").write_bytes(b"\xff")
    assert turn_intents.parse_skill_request("What would Bright Comet do about my traffic")
    assert turn_intents.parse_skill_request("What would Bright Comet do about my traffic")
    assert len([record for record in caplog.records if "broken-mode/SKILL.md" in record.message]) == 1
    allowlist.write_bytes(b"\xff")
    assert turn_intents.parse_skill_request("What would Bright Comet do about my traffic") is None
    assert turn_intents.parse_skill_request("What would Bright Comet do about my traffic") is None
    assert len([record for record in caplog.records if "intents.json" in record.message]) == 1


def test_skill_files_and_allowlist_are_cached_until_mtime_changes(tmp_path, monkeypatch):
    skills, allowlist = _configure_skill_intents(tmp_path, monkeypatch)
    guide = skills / "sample-mode" / "SKILL.md"
    reads = []
    original_read_text = Path.read_text

    def counted_read_text(path, *args, **kwargs):
        if path == allowlist or path == guide:
            reads.append(path)
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counted_read_text)
    phrase = "What would Bright Comet do about my traffic"
    assert turn_intents.parse_skill_request(phrase)
    assert turn_intents.parse_skill_request(phrase)
    assert reads.count(allowlist) == 1 and reads.count(guide) == 1

    guide.write_text("---\nname: sample-mode\n---\nUpdated.\n", encoding="utf-8")
    assert turn_intents.parse_skill_request(phrase)
    assert reads.count(guide) == 2 and reads.count(allowlist) == 1


def test_real_skills_voice_golden(monkeypatch):
    skills = os.environ.get("VOICE_SKILL_GOLDEN_DIR")
    intents = os.environ.get("VOICE_SKILL_INTENTS")
    if not skills or not intents:
        pytest.skip("set VOICE_SKILL_GOLDEN_DIR and VOICE_SKILL_INTENTS for the real-skills golden")

    positives = (
        ("What would Sage do about my traffic", "sage"),
        ("But Sage do about my traffic.", "sage"),
        ("Sage what do you think about my inbox", "sage"),
        ("roast my brother", "roast"),
        ("give me a fake horoscope", "fake-horoscope"),
        ("settle this: pineapple on pizza", "settle"),
        ("be the trivia host", "trivia-host"),
        ("make me a meme of a cat", "meme"),
    )
    negatives = (
        "roast chicken recipe please", "roast beef sandwich for lunch", "youtube music", "summarize that",
        "which one should I buy, the blue or the red", "tell me which one is cheaper",
        "I'm not sure who's right about the price", "I need an excuse for being late",
        "no, do you want more coffee", "No, what do you think we should have for dinner",
        "remember when we went to Florida", "that's an inside joke about us", "we did research about the house last week",
        "I need to settle what to do about the bill", "I need to look up a recipe", "can you look up the score of the game",
        "google maps is down again", "catch me up on the news", "I think the meme about cats is funny",
        "No, do you want more coffee", "which one should I buy", "remember when we went to Florida",
        "can you look up the score", "google maps is down again", "catch me up on the news",
        "I need an excuse for being late", "roast chicken recipe please", "settle down", "summarize that",
        "what is the weather in Boston", "will it rain tomorrow", "set a timer for five minutes",
        "start a ten minute timer", "play some music", "play jazz music", "pause the music", "skip this song",
        "turn the volume down", "what is playing", "no thanks", "not right now", "remind me to call mom",
        "wake me at seven", "what time is it", "tell me a joke", "how do I make pancakes", "find a recipe for dinner",
        "what is the capital of France", "translate hello to Spanish", "define ephemeral", "spell accommodation",
        "how many ounces in a cup", "convert ten miles to kilometers", "what is two plus two", "calculate my tip",
        "send a message to Alex", "call the dentist", "add milk to my shopping list", "what is on my calendar",
        "when is my next meeting", "summarize that", "read that again", "repeat the last thing",
        "turn on the kitchen lights", "the wifi is slow", "my phone battery is low", "traffic is bad today",
        "what should I wear", "tell me about the news", "give me a weather update", "set an alarm for tomorrow",
        "roast vegetables with olive oil", "settle down and relax", "I remember a funny story", "buy the blue one or red one",
    )

    monkeypatch.setenv("VOICE_SKILL_INTENTS", intents)
    monkeypatch.setenv("VOICE_SKILLS_DIR", skills)
    observed = []
    for utterance, expected in positives:
        match = turn_intents.parse_skill_request(utterance)
        actual = match[0] if match else None
        observed.append((utterance, actual, expected))
    for utterance in negatives:
        match = turn_intents.parse_skill_request(utterance)
        actual = match[0] if match else None
        observed.append((utterance, actual, None))
    print("utterance | actual | expected")
    for utterance, actual, expected in observed:
        print(f"{utterance} | {actual or 'None'} | {expected or 'None'}")
    assert len(negatives) >= 60
    assert all(actual == expected for _utterance, actual, expected in observed), observed


_HISTORY_TRUE = [
    "Did we ever talk about Hermes?", "What did we talk about last week?",
    "Remember when we discussed the garden lights?", "What did I say about Patchbay before?",
    "When did we last talk about the echo gate?", "When did I first set up the voice agent?",
    "What did I say about the TTS voices before?", "What did I do yesterday with Claude?",
    "Last time we spoke you said it was Tuesday", "What were we talking about earlier?",
    "Have we ever discussed the weather?", "Did I talk to you yesterday?",
    "What did you say last night?", "We talked about this before, remember?",
    "Remember what we said about Patchbay",
]
_HISTORY_FALSE = [
    "What is Hermes?", "Tell me about the garden lights", "What's the weather tomorrow?",
    "Who won the Knicks game last night?", "What did the Knicks do last night?",
    "Remember that I am a big Knicks fan", "What did we decide about the echo gate?",
    "Why did we choose two processes?", "Do we talk about the Knicks a lot?",
    "Do you remember about me?", "What did I say?", "Did the Knicks talk about it yesterday",
    "Did I ever tell you about my brother?", "", None,
]


@pytest.mark.parametrize("text", _HISTORY_TRUE)
def test_parse_history_true(text):
    assert turn_intents.parse_history(text) is True


@pytest.mark.parametrize("text", _HISTORY_FALSE)
def test_parse_history_false(text):
    assert turn_intents.parse_history(text) is False


_FIXTURE_INTENTS = Path(__file__).parent / "fixtures" / "skill_intents.json"


def _joke_skill_env(tmp_path, monkeypatch, *, public=True, private=False):
    """The shipped example intents, with a `joke` guide in the shared and/or the private skills folder."""
    for name, wanted in (("skills", public), ("private", private)):
        if wanted:
            folder = tmp_path / name / "joke"
            folder.mkdir(parents=True)
            (folder / "SKILL.md").write_text("---\nname: joke\ndescription: x\n---\nGuide.\n", encoding="utf-8")
    monkeypatch.setenv("VOICE_SKILLS_DIR", str(tmp_path / "skills") if public else "")
    if private:
        monkeypatch.setenv("VOICE_SKILLS_PRIVATE_DIR", str(tmp_path / "private"))
    else:
        monkeypatch.delenv("VOICE_SKILLS_PRIVATE_DIR", raising=False)
    monkeypatch.setenv("VOICE_SKILL_INTENTS", str(_FIXTURE_INTENTS))


JOKE_ASKS = [
    "tell me a joke",
    "Tell me a joke about my cat.",
    "can you tell me a joke",
    "hey tell me a dirty joke",
    "tell me a dirty joke about a plumber",
    "tell me a clean joke",
    "Tell me a clean joke for my kids",
    "tell me a dark joke",
    "tell me a dad joke",
    "tell me a dad joke about cars",
    "tell me a funny joke",
    "a joke in the style of Someone Famous",
    "tell me a joke in the style of Someone Famous",
    "joke like Someone Famous",
    "tell me a joke like Someone Famous",
    "tell me another one",
    "tell me another joke",
    "tell me another",
    "make me laugh",
    "please make me laugh",
    "that wasn't a joke",
    "That wasn't funny.",
    "that wasn’t funny",
    "that was not funny",
]

NOT_JOKE_ASKS = [
    "the meeting was a joke",
    "that meeting was a joke and we all knew it",
    "I told a joke at dinner yesterday",
    "he said it as a joke",
    "that's not a joke, I was serious",
    "that wasn't a joke, I meant it",
    "he made me laugh yesterday",
    "do you know any good jokes about the meeting",
    "the joke is on me",
    "why did you tell me another one of those",
    "what is the best joke you have heard",
]


def test_shipped_example_intents_route_every_joke_phrase_to_joke(tmp_path, monkeypatch):
    _joke_skill_env(tmp_path, monkeypatch)
    for utterance in JOKE_ASKS:
        found = turn_intents.parse_skill_request_detail(utterance)
        assert found is not None and found[0] == "joke", utterance
        # a finished ask is never held for "the request in the next turn"
        assert found[2] is False, utterance


def test_shipped_example_intents_leave_incidental_joke_words_alone(tmp_path, monkeypatch):
    _joke_skill_env(tmp_path, monkeypatch)
    for utterance in NOT_JOKE_ASKS:
        assert turn_intents.parse_skill_request_detail(utterance) is None, utterance


def test_private_skills_dir_is_seen_by_the_intent_parser(tmp_path, monkeypatch):
    # guide only in the private folder: found
    _joke_skill_env(tmp_path, monkeypatch, public=False, private=True)
    (tmp_path / "skills").mkdir()
    monkeypatch.setenv("VOICE_SKILLS_DIR", str(tmp_path / "skills"))
    assert turn_intents.parse_skill_request("tell me a dirty joke") == ("joke", "tell me a dirty joke")
    # the explicit skills_dir argument (what skill_mode passes) does not hide the private folder
    assert turn_intents.parse_skill_request("tell me a joke", str(tmp_path / "skills"))[0] == "joke"
    # unset: exactly today's behaviour, the guide is not there
    monkeypatch.delenv("VOICE_SKILLS_PRIVATE_DIR")
    assert turn_intents.parse_skill_request("tell me a dirty joke") is None


def test_curly_apostrophe_matches_straight_in_skill_phrases(tmp_path, monkeypatch):
    skills, _ = _configure_skill_intents(tmp_path, monkeypatch)
    assert turn_intents.parse_skill_request("let’s play trivia") == ("game-mode", "let’s play trivia")


def test_comedian_style_and_pun_asks_route_to_joke(tmp_path, monkeypatch):
    # 2026-12-13 after-gate: "tell me a Stephen Wright style joke" and "tell me a pun" missed joke mode.
    _joke_skill_env(tmp_path, monkeypatch)
    for utterance in ("Tell me a Stephen Wright style joke.", "tell me a Mitch Hedberg style joke",
                      "tell me a Rodney Dangerfield joke", "Tell me a pun.", "tell me a pun about cheese"):
        found = turn_intents.parse_skill_request_detail(utterance)
        assert found is not None and found[0] == "joke" and found[2] is False, utterance


def test_media_intent_parses_song_video_gif_requests():
    assert parse_media("Make me a song about my cat") == ("song", "my cat")
    assert parse_media("Can you write me a short song about the rain?") == ("song", "the rain")
    assert parse_media("compose a tune for my dog's birthday") == ("song", "my dog's birthday")
    assert parse_media("Make me a short video of a corgi astronaut") == ("video", "a corgi astronaut")
    assert parse_media("create a quick clip where a robot dances") == ("video", "a robot dances")
    assert parse_media("Make me a gif of a cat") == ("gif", "a cat")
    assert parse_media("generate a GIF with a spinning donut.") == ("gif", "a spinning donut")
    assert parse_media("please make us a little track about summer") == ("song", "summer")


def test_media_intent_keeps_instrumental_in_the_idea():
    assert parse_media("make me an instrumental song about a storm") == ("song", "instrumental a storm")
    assert parse_media("make me a short instrumental track of rainy jazz") == ("song", "instrumental rainy jazz")
    assert parse_media("make me a song about an instrumental band")[1] == "an instrumental band"


def test_media_intent_rejects_show_search_negation_and_other_asks():
    for text in (
        "show me a video of a cat",
        "find a song about love",
        "search for a video of a fox",
        "don't make a song about a cat",
        "never create a gif of a cat",
        "how do I make a song?",
        "make me a song",
        "play me a song about a cat",
        "I made a song about a cat yesterday",
        "make me a picture of a cat",
    ):
        assert parse_media(text) is None, text


def test_picture_parser_does_not_claim_media_requests_and_media_parser_not_pictures():
    for text in ("make me a gif of a cat", "make me a short video of a cat", "write me a song about a cat"):
        assert parse_picture(text) is None, text
    assert parse_media("Make me a picture of a red fox") is None
    assert parse_media("draw me a cartoon of a cat") is None


def test_media_intent_accepts_stt_spellings_of_gif():
    assert parse_media("make me a giff of a corgi") == ("gif", "a corgi")
    assert parse_media("Make me a jif of a dancing frog") == ("gif", "a dancing frog")
    assert parse_media("create a GIFF showing a cat on a skateboard") == ("gif", "a cat on a skateboard")


def test_media_intent_accepts_gift_only_in_the_make_a_gift_of_frame():
    assert parse_media("make me a gift of a frog jumping") == ("gif", "a frog jumping")
    assert parse_media("Create us a short gift showing a cat") == ("gif", "a cat")
    for text in (
        "what gift should I buy for my mom",
        "I need a gift of some kind",
        "make me a gift",
        "write me a gift of a poem",
        "show me a gift of a frog",
        "don't make a gift of a frog",
        "buy a gift of flowers",
        "make a gift basket for my mom",
    ):
        assert parse_media(text) is None, text


def test_parse_confirmation_yes_and_no():
    for text in ("Yes, go ahead.", "yes", "Yeah", "yep", "yup", "sure", "ok", "okay", "go ahead", "do it", "please do",
                 "send it", "Yes please", "okay, go ahead", "sure, send it"):
        assert parse_confirmation(text) == "yes", text
    for text in ("no", "No.", "nope", "don't", "cancel", "never mind", "stop", "not now", "no, don't send it"):
        assert parse_confirmation(text) == "no", text


def test_parse_confirmation_rejects_long_negated_and_other_speech():
    for text in ("yes but not that one", "yes wait", "yes no", "yes don't", "wait", "what time is it",
                 "yes please go ahead and send it right now", "maybe", "", "tell me a story"):
        assert parse_confirmation(text) is None, text
