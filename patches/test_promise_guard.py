"""Corpus tests for the dependency-free unkept-promise detector."""

from patches.promise_guard import ends_with_unkept_promise as detects


LIVE_STALLS = [
    "You're right, that was stale, let me get a better one for the fans.",
    "Let me re-run that for your actual area near the city.",
    "I'll check that for you.",
]


PROMISES = [
    "Let me find the current train schedule.",
    "I'll get the exact number for you.",
    "I'll look up the recipe now.",
    "I will check the weather before we leave.",
    "I'm going to try a different approach.",
    "Give me a moment to find the right file.",
    "Give me a sec, I'll check the address.",
    "One sec, I'll get the details.",
    "One moment, I'll look for a nearby café.",
    "Hold on, I'll check the opening hours.",
    "Hold on a second, let me search for the source.",
    "Let me go and find the original quote.",
    "I'll just grab the link for you.",
    "I'll come up with another example.",
    "Let me think of a better name.",
    "I'll recheck the calculation.",
    "I'll rerun the command with the right option.",
    "Let me pull the latest release notes.",
    "I'll see if I can find another route.",
    "I'll try to get a clearer answer.",
    "Let me fix that typo.",
    "I'll redo the comparison with the new figures.",
    "Let me do a quick search for that paper.",
    "I'll tell you what I find.",
    "One sec, let me look at the map.",
    "Hang on, I'm grabbing the details.",
    "One sec. Looking that up now.",
    "I'll make the recipe for you right now.",
    "I'll see what I can dig up.",
    "I'll pull that up now.",
    "I'll fetch the schedule now.",
    "I'll whip up a new version.",
]


NOT_PROMISES = [
    "The train leaves every half hour.",
    "Paris is the capital of France.",
    "I found the answer: the file is in Downloads.",
    "The recipe uses flour, eggs, and milk.",
    "Thanks, I'll keep that in mind.",
    "I'll make sure to keep the vibes high.",
    "I'll remember your preference.",
    "I'll do better next time.",
    "I'll stick to your requested format from now on.",
    "I'll make sure to include the source.",
    "Could you tell me which city you mean?",
    "Would you like the short version or the detailed one?",
    "What time should I set the reminder for?",
    "Do you want me to use metric units?",
    "Can you share the model name?",
    "Why did the bicycle fall over? It was two-tired.",
    "I checked the forecast: it should stay dry today.",
    "Here are three options, with their prices.",
    "The answer is 42. Let me check. Actually, the answer is still 42.",
    "I can help with that. What format works best?",
    "That sounds good; I'll keep the same tone.",
    "I will make sure to ask before changing anything.",
    "Let's do it now: the result is 12.",
    "A moment ago, I found the page you wanted.",
    "",
    "Let me know if you need anything else.",
    "Let me know whether you'd like me to look it up.",
    "Let me know when you want me to read it.",
    "Let me know what I can do to help.",
    "Let me know how you'd like me to continue.",
    "Do you want me to find another option?",
    "Would you want me to check the details?",
    "If you'd like, I can look up the schedule.",
    "If you want, I can make a recipe for you.",
    "Let me see what you think of this one.",
    "Let me get to the point: the answer is no.",
    "Let me tell you about the weather: it's sunny today.",
    "I'll do it differently next time.",
    "I'll tell you a joke: why did the chicken cross the road?",
    "I'll do my best to make it funny.",
    "I'll get back to you on that whenever you're ready.",
]


def test_live_stalls_are_flagged():
    assert all(detects(text) for text in LIVE_STALLS)


def test_realistic_unkept_promises_are_flagged():
    assert len(PROMISES) >= 20
    assert all(detects(text) for text in PROMISES)


def test_answers_acknowledgements_questions_and_completed_jokes_are_not_flagged():
    assert len(NOT_PROMISES) >= 20
    assert not any(detects(text) for text in NOT_PROMISES)


def test_only_the_last_sentence_controls_the_result():
    assert not detects("Let me check. The Knicks won 114 to 103.")
    assert detects("The Knicks won 114 to 103. Let me check the next game.")


def test_i_am_is_read_like_im():
    """F3 2026-12-14 23:43: no tool call on the turn, yet "I am on it, making that for you right now!" went out;
    "I am" was not read as a promise opener while "I'm" was."""
    assert detects("You want a gift of a penguin? I am on it, making that for you right now!")
    assert detects("I am making it now.")
    assert detects("I am going to check the weather.")
    assert not detects("I am happy to help.")
    assert not detects("I am not sure what you mean.")
    assert not detects("I am a voice assistant.")
    assert not detects("I am glad you liked the song.")
