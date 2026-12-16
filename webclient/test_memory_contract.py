"""Static WebSocket contract check for the Memory panel (no browser required)."""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_memory_panel_message_types_match_brain_control_api():
    html = (ROOT / "webclient" / "index.html").read_text(encoding="utf-8")
    control = (ROOT / "patches" / "brain_control.py").read_text(encoding="utf-8")
    for kind in ("memory_list", "memory_add", "memory_edit", "memory_undo"):
        assert f'memorySend("{kind}"' in html
        assert f'kind == "{kind}"' in control
    for kind in ("memory_forget", "memory_restore"):
        assert f'"{kind}"' in html
        assert f'kind == "{kind}"' in control
    assert 'memorySend("memory_add", { text, tier: els.memoryAddTier.value })' in html
    assert 'memorySend("memory_edit", memoryEditFields(item, area.value, item.tier))' in html
    assert 'memorySend("memory_forget", { id: item.id })' in html
    assert 'memorySend("memory_restore", { id: item.id })' in html


def test_memory_panel_renders_control_error_for_missing_forget_or_restore():
    html = (ROOT / "webclient" / "index.html").read_text(encoding="utf-8")
    control = (ROOT / "patches" / "brain_control.py").read_text(encoding="utf-8")
    assert "Memory not found or already forgotten." in control
    assert "Memory not found or already active." in control
    assert 'ev.error && ev.type === "config_ack"' in html
    assert "els.memoryStatus.textContent = ev.error" in html


def test_memory_panel_sends_s38_message_types_with_frozen_payloads():
    """Spec S38 2.7: confirm / dismiss / set_kind payload shapes."""
    html = (ROOT / "webclient" / "index.html").read_text(encoding="utf-8")
    assert 'memorySend("memory_confirm", { id: item.id })' in html
    assert 'memorySend("memory_dismiss", { id: item.id })' in html
    assert 'memorySend("memory_set_kind", { id: item.id, kind: select.value })' in html
    # the three kind values the server accepts, and nothing else
    for kind in ("style", "lasting", "temporary"):
        assert f'["{kind}", ' in html


def test_memory_panel_has_all_five_group_headings():
    html = (ROOT / "webclient" / "index.html").read_text(encoding="utf-8")
    for section, heading in (("memorySecStyle", "How to talk to me"), ("memorySecAbout", "About me"),
                             ("memorySecNow", "Right now"), ("memorySecSuggested", "Suggested"),
                             ("memorySecHistory", "History")):
        assert f'id="{section}"' in html
        assert f"<span>{heading}</span>" in html
    assert "Nothing waiting" in html
    assert "would change: " in html
    assert "You said: '" in html


def test_memory_panel_new_message_types_are_handled_by_brain_control():
    control = (ROOT / "patches" / "brain_control.py").read_text(encoding="utf-8")
    for kind in ("memory_confirm", "memory_dismiss", "memory_set_kind"):
        assert f'kind == "{kind}"' in control
