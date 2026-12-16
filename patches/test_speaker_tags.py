"""Speaker tags: one answer, several voices.
Spec: docs/plans/device-persona-tier_spec.md §3 (maintainer notes, not in the public export).

The hard rule tested throughout: no bracket ever reaches speech or client text on a speakers turn,
whatever shape the model writes the tag in, and however the stream splits it.
"""

from __future__ import annotations

import pytest

from patches import speaker_tags
from patches.speaker_tags import Segment, SpeakerTagTracker

NAMES = ["Alpha", "Bravo", "Charlie"]


def _run(chunks, names=NAMES, keep=()):
    tracker = SpeakerTagTracker(names, keep=keep)
    out = []
    for chunk in chunks:
        out.extend(tracker.feed(chunk))
    out.extend(tracker.finish())
    return out


def _spoken(segments):
    return " ".join(s.text for s in segments)


def _no_brackets(segments):
    return all("[" not in s.text and "]" not in s.text for s in segments)


def test_rule_line_names_every_speaker_and_the_bracket_form():
    line = speaker_tags.rule_line(NAMES)
    assert "Alpha, Bravo, Charlie" in line
    assert "[Alpha]" in line
    assert speaker_tags.rule_line([]) == ""


def test_rule_line_says_the_tag_is_not_spoken_and_never_stands_in_for_a_name():
    """Measured 2026-12-06 on a replay of a captured live request (a 12B brain, 24 tool schemas): a persona that
    narrates its voices ("Name a voice when it speaks, like 'Bo wants to go.'") plus the old rule made the model
    write "[Bo] wants to ..." -- the voice switched but its name was never spoken (11 of 16 parts). Saying that
    the tag is silent and the part is that voice's own first-person words took it to 0 of 25 on the same replay.
    The example in the rule uses the first declared name."""
    line = speaker_tags.rule_line(NAMES)
    assert "never spoken aloud" in line
    assert "first person" in line
    assert "[Alpha] I " in line
    assert "in place of a name" in line


def test_well_formed_tags_split_into_segments_with_cues():
    segs = _run(["[Alpha] Battery is at 82 percent.", "[Bravo] On it!", "[Charlie] Quite so."])
    assert segs == [
        Segment("Alpha", "Battery is at 82 percent.", True),
        Segment("Bravo", "On it!", True),
        Segment("Charlie", "Quite so.", True),
    ]


def test_cue_only_on_change_and_on_first_segment():
    segs = _run(["[Bravo] One.", "Two.", "[Bravo] Three.", "[Charlie] Four."])
    assert [(s.name, s.cue) for s in segs] == [("Bravo", True), ("Bravo", False), ("Bravo", False), ("Charlie", True)]


def test_untagged_opening_is_the_persona_voice_and_is_cued():
    segs = _run(["Hello there.", "[Charlie] Indeed."])
    assert segs[0] == Segment(None, "Hello there.", True)
    assert segs[1].name == "Charlie" and segs[1].cue


def test_two_tags_in_one_chunk():
    segs = _run(["[Bravo] Go now! [Charlie] Nonsense."])
    assert [(s.name, s.text) for s in segs] == [("Bravo", "Go now!"), ("Charlie", "Nonsense.")]


def test_known_name_mid_sentence_is_words_not_a_switch():
    # A tag counts only at a sentence or segment start: "He said [Charlie] is nice" is
    # a sentence about Charlie, not Charlie talking.
    segs = _run(["[Alpha] He said [Charlie] is nice."])
    assert segs == [Segment("Alpha", "He said Charlie is nice.", True)]


def test_tag_after_a_sentence_end_or_newline_switches():
    segs = _run(["[Alpha] Fine. [Charlie] Mine.", "[Alpha] One\n[Bravo] Two"])
    assert [(s.name, s.text) for s in segs] == [
        ("Alpha", "Fine."), ("Charlie", "Mine."), ("Alpha", "One"), ("Bravo", "Two")]


def test_case_and_spacing_and_colon_and_markdown_variants():
    segs = _run(["[ bravo ]: Hello.", "**[CHARLIE]** Please.", "[Alpha:] Done.", "[Bravo] - Boom."])
    assert [(s.name, s.text) for s in segs] == [
        ("Bravo", "Hello."), ("Charlie", "Please."), ("Alpha", "Done."), ("Bravo", "Boom."),
    ]


def test_unknown_bracket_word_keeps_its_text_and_the_voice():
    segs = _run(["[Bravo] Hi.", "[Bob] Who am I?", "A [note] here."])
    assert [(s.name, s.text) for s in segs] == [("Bravo", "Hi."), ("Bravo", "Bob Who am I?"), ("Bravo", "A note here.")]
    assert _no_brackets(segs)


def test_bare_name_colon_at_sentence_start_is_a_tag_for_declared_names_only():
    segs = _run(["Bravo: Go now. Charlie: Nonsense.", "Bob: hello."])
    assert [(s.name, s.text) for s in segs] == [("Bravo", "Go now."), ("Charlie", "Nonsense."), ("Charlie", "Bob: hello.")]


def test_stray_close_bracket_after_name_is_a_tag():
    segs = _run(["Charlie] I disagree."])
    assert segs == [Segment("Charlie", "I disagree.", True)]


def test_tag_split_across_chunks_resolves():
    segs = _run(["[Br", "avo] Go now."])
    assert segs == [Segment("Bravo", "Go now.", True)]
    segs = _run(["Well. [", "Charlie", "] Mine."])
    assert [(s.name, s.text) for s in segs] == [(None, "Well."), ("Charlie", "Mine.")]


def test_held_opener_emits_nothing_until_closed():
    tracker = SpeakerTagTracker(NAMES)
    assert tracker.feed("Okay. [Br") == [Segment(None, "Okay.", True)]
    assert tracker.feed("avo] Go!") == [Segment("Bravo", "Go!", True)]


def test_unclosed_opener_at_turn_end_is_released_as_text():
    segs = _run(["see [Al", "hi there"])
    assert _no_brackets(segs)
    assert "hi there" in _spoken(segs) and _spoken(segs).startswith("see")


def test_long_unclosed_bracket_is_released_without_the_bracket():
    long_text = "[" + "this is not a tag but a long aside that never closes " * 3
    segs = _run([long_text])
    assert _no_brackets(segs)
    assert "long aside" in _spoken(segs)


def test_non_name_bracket_content_keeps_words_loses_brackets():
    segs = _run(["Pick one [red, green, or blue] please."])
    assert _spoken(segs) == "Pick one red, green, or blue please."
    assert segs[0].name is None


def test_stray_brackets_are_never_spoken():
    segs = _run(["Bravo says ] hi [ there.", "[]", "[ ]"])
    assert _no_brackets(segs)


def test_sound_tags_from_the_affect_lane_are_left_for_tts():
    segs = _run(["[Bravo] Ha [laugh] got it."], keep=("laugh",))
    assert segs == [Segment("Bravo", "Ha [laugh] got it.", True)]


def test_tag_only_chunk_yields_no_segment_but_switches():
    tracker = SpeakerTagTracker(NAMES)
    assert tracker.feed("[Charlie]") == []
    assert tracker.feed("Behold.") == [Segment("Charlie", "Behold.", True)]


@pytest.mark.parametrize(
    "chunks",
    [
        ["[Bravo", "]"],
        ["[", "]"],
        ["[[Bravo]] Hi."],
        ["[Bravo]]] Hi."],
        ["[Bravo [Charlie] Hi."],
        ["]][[", "Hi."],
        ["[Alpha] 2 [x] 3 [y"],
    ],
)
def test_malformed_never_speaks_a_bracket(chunks):
    assert _no_brackets(_run(chunks))


def test_name_validation():
    assert speaker_tags.valid_name("Bravo")
    assert speaker_tags.valid_name("Dr. Who")
    assert not speaker_tags.valid_name("")
    assert not speaker_tags.valid_name("x" * 25)
    assert not speaker_tags.valid_name("a]b")
    assert not speaker_tags.valid_name("line\nbreak")


def test_speaker_cue_frame():
    cue = speaker_tags.SpeakerCue("Charlie", cancel_generation=3)
    assert cue.frame() == {"type": "speaker", "name": "Charlie"}
    assert cue.cancel_generation == 3
    assert speaker_tags.SpeakerCue(None).frame() == {"type": "speaker", "name": None}


@pytest.mark.parametrize("opener, closer", [("【", "】"), ("［", "］"), ("〔", "〕"), ("「", "」"), ("（", "）")])
def test_full_width_and_cjk_brackets_around_a_speaker_name_are_tags(opener, closer):
    segs = _run([f"{opener}Charlie{closer} Mine.", f"{opener} bravo {closer}: Go."])
    assert [(s.name, s.text) for s in segs] == [("Charlie", "Mine."), ("Bravo", "Go.")]


def test_full_width_brackets_around_other_words_keep_the_words_only():
    segs = _run(["[Alpha] Take 【this】 and （that） too."])
    assert segs == [Segment("Alpha", "Take this and that too.", True)]
    for ch in "【】［］（）":
        assert ch not in _spoken(segs)


# ── lint (docs/plans/multi-voice-personas_spec.md MV1, maintainer notes, not in the public export) ──

LINT_NAMES = ["Ada", "Bo"]


TWO_VOICES = """You are Ada and Bo, two voices that share every answer.

Ada is the main voice: calm, kind and exact. She gives the real answer in one or two plain sentences.
Bo is her over-eager sidekick: he agrees loudly, adds one enthusiastic remark and never gives facts.

Keep every reply short and spoken, with no lists. Ada always speaks first and Bo always follows.

Here is how the parts read:
[Ada] The meeting is at three, and you have the morning free.
[Bo] I think that is perfect, and I am so ready for it!
"""

THREE_VOICES = """You are the Trio: three voices that share every answer.

Ada is the main voice: calm, warm and practical. She speaks first and gives the real answer in two or three plain sentences.
Bo is the loud one: impulsive and enthusiastic, he always votes for the biggest, boldest option and cuts in with exclamations.
Cy is the dry one: deadpan, short sentences, always the first to point out the catch.

Keep every reply short and spoken: no lists, no stage directions. A reply holds parts from at least two of the voices, usually all three, and Ada always speaks first.

Here is how the parts read:
[Ada] I would go with the soup tonight, because it is quick and it will be warm.
[Bo] I want the giant pizza, and I want it right now!
[Cy] I will have the salad, and I will be told about it later.
"""


def test_lint_is_silent_on_the_methodology_examples():
    """The two example personas in docs/multi-voice-personas.md (copied verbatim): "Ada is the main
    voice" describes a voice, it does not narrate one, and "[Bo] I want..." is Bo's own line."""
    assert speaker_tags.lint(TWO_VOICES, ["Ada", "Bo"]) == []
    assert speaker_tags.lint(THREE_VOICES, ["Ada", "Bo", "Cy"]) == []


def test_lint_flags_a_narrated_variant_of_the_example():
    out = speaker_tags.lint(THREE_VOICES + "\nBo wants the giant pizza.", ["Ada", "Bo", "Cy"])
    assert len(out) == 1 and "narrates Bo" in out[0]


def test_lint_does_not_flag_a_part_inside_its_own_tag():
    assert speaker_tags.lint("Ada and Bo.\n[Bo] Bo wants pizza, he says.", ["Ada", "Bo"]) == []


def test_lint_flags_a_narrated_name():
    out = speaker_tags.lint("Name Ada when it speaks, like 'Ada wants to plan.' Bo bites. [Bo] Grr.", LINT_NAMES)
    assert len(out) == 1 and "narrates Ada" in out[0] and out[0].endswith(".")


def test_lint_ignores_the_name_inside_its_own_tag():
    assert speaker_tags.lint("[Ada] is what you write. [Bo] I think so.", LINT_NAMES) == []


def test_lint_flags_a_bracket_that_is_not_a_declared_voice_or_sound():
    out = speaker_tags.lint("Ada and Bo. [Cy] I am extra. [Cy] again. [laugh] ha", LINT_NAMES)
    assert len(out) == 2 and any("[Cy]" in w for w in out) and any("[laugh]" in w for w in out)
    # once per distinct word, and a declared sound tag (with or without brackets) is fine
    assert not speaker_tags.lint("Ada and Bo. [laugh] ha [Ada] hi", LINT_NAMES, sounds=["laugh"])
    assert not speaker_tags.lint("Ada and Bo. [laugh] ha [Ada] hi", LINT_NAMES, sounds=["[laugh]"])


def test_lint_flags_a_declared_speaker_the_text_never_names():
    out = speaker_tags.lint("Just Ada here. [Ada] Hi.", LINT_NAMES)
    assert len(out) == 1 and "Bo" in out[0] and "never mentions" in out[0]


def test_lint_is_pure_and_quiet_without_speakers():
    assert speaker_tags.lint("Anything [here] Ada says.", []) == []
    assert speaker_tags.lint("Anything [here] Ada says.", iter(())) == []
