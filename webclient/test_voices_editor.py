"""The persona panel's Voices editor (multi-voice personas, slice MV2).

Real Chromium against the stub control socket. The editor edits the speakers of the persona tier
the panel is showing (global, or the active brain), and they travel in the SAME config_set as the
persona text: the server clears a tier's speakers whenever it gets new text without them, so a
text-only frame from this panel would silently wipe the cast.
"""

import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_webclient import (  # noqa: E402,F401  (fixtures are imported by name so pytest finds them)
    CONFIG_STATE, _webclient_temp_root, browser, client, static_server)

CAST = {"Ada": "alba", "Bo": "jean", "Cy": ""}
VOICES = ["alba", "jean", "fantine"]


def tiers(**kw):
    base = {
        "resolved_from": "global", "global": "You are Ada, Bo and Cy.", "brain": "local",
        "brain_mode": "custom", "brain_text": "You are Dee and Ed.", "preset": "", "presets": {},
        "global_speakers": CAST, "brain_speakers": {"Dee": "jean", "Ed": ""}, "speakers": CAST,
    }
    base.update(kw)
    return base


def state(**kw):
    return dict(CONFIG_STATE, voices=VOICES, voice="alba", persona="You are Ada, Bo and Cy.",
                default_persona="", persona_persisted=True, persona_tiers=tiers(), **kw)


@pytest.fixture
def panel(client):
    page, server = client
    server.send(state())
    page.click("#personaDisplay")
    page.wait_for_function("() => document.getElementById('personaGroup').open", timeout=10000)
    page.wait_for_function("() => document.querySelectorAll('#personaVoiceRows .voiceRow').length > 0", timeout=10000)
    return page, server


def rows(page):
    return page.evaluate(
        "() => [...document.querySelectorAll('#personaVoiceRows .voiceRow')].map(r => "
        "[r.querySelector('input').value, r.querySelector('select').value])")


def persona_frames(server):
    return [m for m in server.text_msgs if m.get("type") == "config_set" and "persona" in m]


def wait_frame(page, server, n=1):
    for _ in range(100):
        if len(persona_frames(server)) >= n:
            return persona_frames(server)[-1]
        page.wait_for_timeout(50)
    raise AssertionError("no persona config_set arrived")


def test_editor_renders_the_speakers_of_each_scope(panel):
    page, server = panel
    assert rows(page) == [["Ada", "alba"], ["Bo", "jean"], ["Cy", ""]]
    # the voice list is the server's, plus the persona's own voice as ""
    opts = page.evaluate("() => [...document.querySelector('#personaVoiceRows select').options].map(o => [o.value, o.text])")
    assert [v for v, _ in opts] == ["", *VOICES]
    assert "own voice" in opts[0][1]
    page.click("#personaScopeBrainBtn")
    assert rows(page) == [["Dee", "jean"], ["Ed", ""]]
    page.click("#personaScopeGlobalBtn")
    assert rows(page) == [["Ada", "alba"], ["Bo", "jean"], ["Cy", ""]]


def test_add_and_remove_rows_with_a_cap_of_six(panel):
    page, server = panel
    page.click("#personaVoiceAddBtn")
    assert len(rows(page)) == 4
    for _ in range(5):
        if not page.is_enabled("#personaVoiceAddBtn"):
            break
        page.click("#personaVoiceAddBtn")
    assert len(rows(page)) == 6
    assert page.is_disabled("#personaVoiceAddBtn"), "the 7th voice must not be offered"
    page.click("#personaVoiceRows .voiceRow:nth-child(2) .voiceRemove")
    assert [r[0] for r in rows(page)][:2] == ["Ada", "Cy"]
    assert len(rows(page)) == 5
    assert page.is_enabled("#personaVoiceAddBtn")
    assert page.get_attribute("#personaVoiceRows .voiceRow input", "maxlength") == "24"


def test_apply_sends_text_scope_and_speakers_in_one_frame(panel):
    page, server = panel
    page.fill("#personaInput", "You are Ada, Bo and Cy. [Ada] Hello.")
    page.select_option("#personaVoiceRows .voiceRow:nth-child(3) select", "fantine")
    page.click("#applyPersonaBtn")
    f = wait_frame(page, server)
    assert f == {"type": "config_set", "persona": "You are Ada, Bo and Cy. [Ada] Hello.",
                 "persona_scope": "global", "speakers": {"Ada": "alba", "Bo": "jean", "Cy": "fantine"}}
    assert len(persona_frames(server)) == 1


def test_brain_scope_sends_the_brain_cast(panel):
    page, server = panel
    page.click("#personaScopeBrainBtn")
    page.click("#personaVoiceAddBtn")
    page.fill("#personaVoiceRows .voiceRow:nth-child(3) input", "Fay")
    page.click("#applyPersonaBtn")
    f = wait_frame(page, server)
    assert f["persona_scope"] == "brain"
    assert f["speakers"] == {"Dee": "jean", "Ed": "", "Fay": ""}


def test_a_text_only_edit_still_sends_the_existing_speakers(panel):
    """The wipe guard: the server clears a tier's speakers on new text without them."""
    page, server = panel
    page.fill("#personaInput", "A different Ada, Bo and Cy.")
    page.click("#applyPersonaBtn")
    f = wait_frame(page, server)
    assert f["speakers"] == CAST, f
    # the other persona senders carry the list too (library pick, then the same persona in brain scope)
    server.text_msgs.clear()
    page.evaluate("() => { savePersonas({Mine: 'Mine, Ada.'}); populatePersonaSelect(); }")
    page.select_option("#personaSelect", "Mine")
    f = wait_frame(page, server)
    assert f["persona"] == "Mine, Ada." and f["speakers"] == CAST, f


def test_an_empty_list_is_sent_as_an_empty_object(panel):
    """No voices is `{}`, not an absent key: absent means the server's clear-on-new-text too, but
    only `{}` says it on purpose, and the contract documents `{}`."""
    page, server = panel
    for _ in range(3):
        page.click("#personaVoiceRows .voiceRow .voiceRemove")
    page.click("#applyPersonaBtn")
    f = wait_frame(page, server)
    assert f["speakers"] == {} and "speakers" in f


def test_clearing_the_persona_sends_no_speakers_and_empties_the_list(panel):
    """The server refuses speakers with empty text, and the cast goes with the text."""
    page, server = panel
    page.click("#personaResetBtn")
    f = wait_frame(page, server)
    assert f["persona"] == "" and f["speakers"] == {}
    server.send(state(**{}) | {"persona_tiers": tiers(**{"global": "", "global_speakers": {}})})
    page.wait_for_function("() => document.querySelectorAll('#personaVoiceRows .voiceRow').length === 0", timeout=5000)


def test_duplicate_names_are_caught_before_the_object_collapses_them(panel):
    page, server = panel
    page.fill("#personaVoiceRows .voiceRow:nth-child(2) input", "ada")
    page.click("#applyPersonaBtn")
    page.wait_for_function("() => document.getElementById('personaVoiceIssues').textContent.includes('twice')", timeout=5000)
    assert persona_frames(server) == []


def test_warnings_show_next_to_the_text_then_clear(panel):
    page, server = panel
    page.click("#applyPersonaBtn")
    wait_frame(page, server)
    server.send(dict(state(), type="config_ack", ok=True, warnings=["Ada says... narrates a voice.", "Cy is never named."]))
    page.wait_for_function("() => document.getElementById('personaVoiceIssues').textContent.includes('narrates')", timeout=5000)
    text = page.inner_text("#personaVoiceIssues")
    assert "Ada says... narrates a voice." in text and "Cy is never named." in text
    # next to the text: between the persona textarea and the Voices list
    order = page.evaluate(
        "() => { const q = (s) => document.querySelector(s).getBoundingClientRect().top;"
        "return [q('#personaInput'), q('#personaVoiceIssues'), q('#personaVoiceRows')]; }")
    assert order[0] < order[1] < order[2]
    server.text_msgs.clear()
    page.click("#applyPersonaBtn")
    wait_frame(page, server)
    server.send(dict(state(), type="config_ack", ok=True))
    page.wait_for_function("() => document.getElementById('personaVoiceIssues').textContent === ''", timeout=5000)
    assert page.is_hidden("#personaVoiceIssues")


def test_a_refusal_shows_the_servers_error_and_keeps_the_editor(panel):
    page, server = panel
    page.click("#applyPersonaBtn")
    wait_frame(page, server)
    err = "speaker Ada: per-device voices need the remote-speech TTS backend (it takes a voice per request)"
    server.send({"type": "config_ack", "ok": False, "error": err})
    page.wait_for_function("() => document.getElementById('personaVoiceIssues').textContent.includes('remote-speech')", timeout=5000)
    assert page.get_attribute("#personaVoiceIssues", "class").find("error") >= 0
    assert page.is_visible("#personaVoiceRows")
    assert rows(page) == [["Ada", "alba"], ["Bo", "jean"], ["Cy", ""]]


def test_the_editor_never_sends_the_device_scope(panel):
    page, server = panel
    page.fill("#personaInput", "x Ada Bo Cy")
    page.click("#applyPersonaBtn")
    page.click("#personaResetBtn")
    page.click("#personaScopeBrainBtn")
    page.click("#applyPersonaBtn")
    page.click("#personaPresetBtn", force=True) if page.is_visible("#personaPresetBtn") else None
    page.wait_for_timeout(300)
    frames = [m for m in server.text_msgs if m.get("type") == "config_set" and ("persona" in m or "speakers" in m)]
    assert len(frames) >= 3
    assert all(m.get("persona_scope") in ("global", "brain") for m in frames), frames


def test_a_draft_survives_an_unrelated_broadcast(panel):
    """A blank row the user just added is not on the server; a config_state that says nothing new
    about the cast must not throw it away."""
    page, server = panel
    page.click("#personaVoiceAddBtn")
    page.evaluate("() => document.activeElement.blur()")  # focus inside the editor would skip the reload on its own
    server.send(state())
    page.wait_for_timeout(300)
    assert len(rows(page)) == 4


def test_an_older_server_without_speaker_tiers_gets_no_editor_and_no_speakers(client):
    page, server = client
    server.send(state() | {"persona_tiers": {k: v for k, v in tiers().items() if "speakers" not in k}})
    page.click("#personaDisplay")
    page.wait_for_function("() => document.getElementById('personaGroup').open", timeout=10000)
    assert page.is_hidden("#personaVoices")
    page.fill("#personaInput", "plain")
    page.click("#applyPersonaBtn")
    f = wait_frame(page, server)
    assert "speakers" not in f


def test_designed_voices_are_offered_and_cloned_ones_are_not(client):
    """The server lists designed voices under custom_voices for display, but accepts them for a
    speaker; a cloned voice (no designed: prefix) is refused, so it must not be offered."""
    page, server = client
    server.send(state(custom_voices=["designed:x-y", "myclone"]))
    page.click("#personaDisplay")
    page.wait_for_function("() => document.querySelectorAll('#personaVoiceRows .voiceRow').length > 0", timeout=10000)
    opts = page.evaluate("() => [...document.querySelector('#personaVoiceRows select').options].map(o => o.value)")
    assert opts == ["", *VOICES, "designed:x-y"]
    page.select_option("#personaVoiceRows .voiceRow:nth-child(1) select", "designed:x-y")
    page.click("#applyPersonaBtn")
    f = wait_frame(page, server)
    assert f["speakers"]["Ada"] == "designed:x-y"
