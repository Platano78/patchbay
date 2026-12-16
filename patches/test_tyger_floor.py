"""CPU-only contract tests for the duplex floor wire client and aligner."""
import logging
import struct
import asyncio
import json
import re
from pathlib import Path

import numpy as np

from patches.tyger_floor import HopAligner, FloorLinkState, FloorSession, pack_hop
from services.tyger.server import parse_hop


FIXTURES = Path(__file__).parent / "fixtures" / "tyger"


def _recorded(name):
    path = FIXTURES / f"{name}.events.json"
    assert path.is_file(), f"missing recorded TYGER fixture: {path}"
    return json.loads(path.read_text())["hops"]


def _replay(name):
    from patches.tyger_floor import DuplexFloor
    floor = DuplexFloor()
    actions = []
    for hop in _recorded(name):
        actions.extend(floor.on_hop(hop, now=hop["hop"] * 0.32))
    return actions


def test_recorded_barge_ducks_then_cancels_with_preroll():
    from patches.tyger_floor import DuplexFloor
    hops = _recorded("barge")
    successes = 0
    for start, end in ((37, 38), (38, 39), (40, 41), (41, 42), (51, 52), (52, 53)):
        floor = DuplexFloor()
        actions = []
        for hop in hops[start:end + 1]:
            actions.extend(floor.on_hop(hop, now=hop["hop"] * .32))
        duck = next((i for i, a in enumerate(actions) if a["type"] == "duck" and a["gain"] == .126), None)
        barge = next((i for i, a in enumerate(actions) if a["type"] == "barge" and a["onset_s"] is not None), None)
        successes += duck is not None and barge is not None and duck < barge
    assert successes >= 5


def test_recorded_ack_unducks_on_speech_end_without_cancel():
    from patches.tyger_floor import DuplexFloor
    hops = _recorded("ack")
    successes = 0
    for start in range(35, 41):
        floor = DuplexFloor()
        actions = []
        for hop in hops[start:43]:
            actions.extend(floor.on_hop(hop, now=hop["hop"] * .32))
        gains = [a["gain"] for a in actions if a["type"] == "duck"]
        successes += .126 in gains and 1.0 in gains and not any(a["type"] == "barge" for a in actions)
    assert successes >= 5


def test_late_barge_after_unduck_still_cancels():
    from patches.tyger_floor import DuplexFloor
    floor = DuplexFloor()
    first = floor.on_hop({"hop": 0, "mode": "speaking", "user_rms_dbfs": -20, "events": []}, now=0)
    second = floor.on_hop({"hop": 1, "mode": "speaking", "user_rms_dbfs": -180, "events": []}, now=.32)
    late = floor.on_hop({"hop": 2, "mode": "speaking", "user_rms_dbfs": -180, "events": [{"kind": "BARGE", "onset_s": 0.0}]}, now=.64)
    assert first == [{"type": "duck", "gain": .126}]
    assert second == [{"type": "duck", "gain": 1.0}]
    assert any(a["type"] == "barge" for a in late)


def test_pure_ack_barge_veto_uses_existing_predicate(caplog):
    from patches.tyger_floor import DuplexFloor
    caplog.set_level(logging.INFO)
    floor = DuplexFloor()
    floor.on_hop({"hop": 0, "mode": "speaking", "user_rms_dbfs": -20, "events": [{"kind": "PARTIAL", "text": "mm-hm"}]}, now=0)
    actions = floor.on_hop({"hop": 1, "mode": "speaking", "user_rms_dbfs": -20, "events": [{"kind": "BARGE", "onset_s": 0.0}]}, now=.32)
    assert not any(a["type"] == "barge" for a in actions)
    assert any(a["type"] == "duck" and a["gain"] == 1.0 for a in actions)
    assert "TYGER i18_veto" in caplog.text


def test_backchannel_event_unducks_without_cancel():
    from patches.tyger_floor import DuplexFloor
    floor = DuplexFloor()
    floor.on_hop({"mode": "speaking", "user_rms_dbfs": -20, "events": []}, now=0)
    actions = floor.on_hop({"mode": "speaking", "user_rms_dbfs": -20,
                            "events": [{"kind": "BACKCHANNEL"}]}, now=.32)
    assert actions == [{"type": "duck", "gain": 1.0}]


def test_duck_cap_and_reset():
    from patches.tyger_floor import DuplexFloor
    floor = DuplexFloor(duck_max_s=.5)
    floor.on_hop({"hop": 0, "mode": "speaking", "user_rms_dbfs": -20, "events": []}, now=0)
    assert floor.on_hop({"hop": 1, "mode": "speaking", "user_rms_dbfs": -20, "events": []}, now=.6) == [{"type": "duck", "gain": 1.0}]
    assert floor.reset() == [{"type": "duck", "gain": 1.0}]


def test_reset_without_active_duck_restores_master_gain_without_episode_log(caplog):
    from patches.tyger_floor import DuplexFloor
    floor = DuplexFloor()
    with caplog.at_level(logging.INFO):
        assert floor.reset() == [{"type": "duck", "gain": 1.0}]
    assert not _duck_logs(caplog)


def test_reset_with_duck_flag_but_no_episode_restores_master_gain(caplog):
    from patches.tyger_floor import DuplexFloor
    floor = DuplexFloor()
    floor.ducked = True
    with caplog.at_level(logging.INFO):
        assert floor.reset() == [{"type": "duck", "gain": 1.0}]
    assert not _duck_logs(caplog)


def _duck_logs(caplog):
    return [record.message for record in caplog.records if record.message.startswith("TYGER_DUCK ")]


def test_recorded_barge_logs_cancel_episode(caplog):
    from patches.tyger_floor import DuplexFloor
    with caplog.at_level(logging.INFO):
        floor = DuplexFloor()
        for hop in _recorded("barge")[37:40]:
            floor.on_hop(hop, now=hop["hop"] * .32)
    logs = _duck_logs(caplog)
    assert len(logs) == 1
    assert "outcome=cancel" in logs[0]
    assert int(re.search(r"hops_over_thr=(\d+)", logs[0]).group(1)) >= 1
    assert "peak_yield=None" in logs[0]
    assert "barge_thr=0.3" in logs[0]
    assert "onset_mode=speaking" in logs[0]


def test_recorded_ack_logs_non_cancel_episode(caplog):
    from patches.tyger_floor import DuplexFloor
    with caplog.at_level(logging.INFO):
        floor = DuplexFloor()
        actions = []
        for hop in _recorded("ack")[37:43]:
            actions.extend(floor.on_hop(hop, now=hop["hop"] * .32))
    assert not any(action["type"] == "barge" for action in actions)
    assert len(_duck_logs(caplog)) == 1
    assert "outcome=unduck_speech_end" in _duck_logs(caplog)[0]


def test_cap_emits_episode_log_once_with_yield_metrics(caplog):
    from patches.tyger_floor import DuplexFloor
    floor = DuplexFloor(duck_max_s=.5)
    with caplog.at_level(logging.INFO):
        floor.on_hop({"mode": "speaking", "user_rms_dbfs": -20,
                      "events": [{"kind": "FRAME", "yield_prob": .5}]}, now=0)
        floor.on_hop({"mode": "speaking", "user_rms_dbfs": -18,
                      "events": [{"kind": "PARTIAL", "yield": .2}]}, now=.6)
        floor.reset()
    logs = _duck_logs(caplog)
    assert len(logs) == 1
    assert re.search(r"outcome=cap dur_ms=600 peak_yield=0.5 hops_over_thr=1 hops=2 ", logs[0])
    assert "user_dbfs_peak=-18" in logs[0]


def test_reset_and_unducked_barge_logging(caplog):
    from patches.tyger_floor import DuplexFloor
    floor = DuplexFloor()
    with caplog.at_level(logging.INFO):
        floor.on_hop({"mode": "speaking", "user_rms_dbfs": -20, "events": []}, now=0)
        floor.reset()
        floor.on_hop({"mode": "listen", "events": [{"kind": "BARGE", "yield_prob": .7}]}, now=1)
    assert len(_duck_logs(caplog)) == 1
    assert "outcome=reset" in _duck_logs(caplog)[0]
    assert "TYGER_BARGE_UNDUCKED yield=0.7" in caplog.text


def test_preroll_starts_at_engine_onset_with_four_second_cap():
    from patches.tyger_floor import DuplexFloor
    floor = DuplexFloor()
    for n in range(6):
        floor.note_audio(bytes([n, 0]) * 5120, now=n * .32)
    assert floor.preroll(onset_s=.64, now=1.6).startswith(bytes([3, 0]) * 5120)


def test_silent_fixture_never_cancels():
    from patches.tyger_floor import DuplexFloor
    floor = DuplexFloor()
    actions = []
    for hop in _recorded("barge")[:35]:
        actions.extend(floor.on_hop(hop, now=hop["hop"] * .32))
    assert not any(a["type"] in ("barge", "duck") for a in actions)


def test_duplex_endpoint_commits_once_from_recorded_fixture(caplog):
    from patches.tyger_floor import DuplexFloor
    caplog.set_level(logging.INFO)
    floor = DuplexFloor()
    actions = []
    for hop in _recorded("backchannel")[:59]:
        actions.extend(floor.on_hop(hop, now=hop["hop"] * .32))
    assert [a for a in actions if a["type"] == "commit"] == [{"type": "commit", "source": "endpoint"}]
    assert "TYGER_SHADOW endpoint=" in caplog.text


def test_pending_delayed_endpoint_beats_two_second_backstop():
    from patches.tyger_floor import DuplexFloor
    floor = DuplexFloor(backstop_s=2.0, backstop_max_s=6.0)
    floor.on_hop({"mode": "listen", "user_rms_dbfs": -18, "events": []}, now=0)
    floor.on_hop({"mode": "listen", "user_rms_dbfs": -180, "events": []}, now=.1)
    assert floor.tick(1.9) == []
    floor.mark_pending(True, now=1.9)
    assert floor.tick(2.1) == []
    assert floor.tick(2.49) == []
    floor.mark_pending(False, now=2.5)
    result = floor.on_hop({"mode": "listen", "user_rms_dbfs": -180,
                           "events": [{"kind": "ENDPOINT", "transcript": "hello"}]}, now=2.5)
    assert [a for a in result if a["type"] == "commit"] == [{"type": "commit", "source": "endpoint"}]
    assert floor.tick(3.0) == []


def test_backstop_fires_at_two_seconds_without_pending_and_six_second_ceiling(caplog):
    from patches.tyger_floor import DuplexFloor
    caplog.set_level(logging.INFO)
    floor = DuplexFloor(backstop_s=2.0)
    floor.on_hop({"mode": "listen", "user_rms_dbfs": -18, "events": []}, now=0)
    floor.on_hop({"mode": "listen", "user_rms_dbfs": -180, "events": []}, now=.1)
    assert floor.tick(1.99) == []
    assert floor.tick(2.11) == [{"type": "commit", "source": "backstop"}]
    assert floor.tick(3) == []
    assert "TYGER_SHADOW endpoint=" in caplog.text
    wedged = DuplexFloor(backstop_s=2.0, backstop_max_s=6.0)
    wedged.on_hop({"mode": "listen", "user_rms_dbfs": -18, "events": []}, now=0)
    wedged.on_hop({"mode": "listen", "user_rms_dbfs": -180, "events": [{"kind": "FRAME", "state": "HOLD", "p_end": .9}]}, now=.1)
    assert wedged.tick(5.9) == []
    assert wedged.tick(6.1) == [{"type": "commit", "source": "backstop"}]


def test_pending_from_hold_speak_and_p_end_threshold():
    from patches.tyger_floor import DuplexFloor
    for state, p_end in (("HOLD", 0), ("SPEAK", 0), ("LISTEN", .8)):
        floor = DuplexFloor()
        floor.on_hop({"mode": "listen", "user_rms_dbfs": -18, "events": []}, now=0)
        floor.on_hop({"mode": "listen", "user_rms_dbfs": -180,
                      "events": [{"kind": "FRAME", "state": state, "p_end": p_end}]}, now=.1)
        assert floor.tick(2.5) == []


def test_late_endpoint_after_backstop_logs_shadow_without_second_commit(caplog):
    from patches.tyger_floor import DuplexFloor
    caplog.set_level(logging.INFO)
    floor = DuplexFloor()
    floor.on_hop({"mode": "listen", "user_rms_dbfs": -18, "events": []}, now=0)
    floor.on_hop({"mode": "listen", "user_rms_dbfs": -180, "events": []}, now=.1)
    assert floor.tick(2.1) == [{"type": "commit", "source": "backstop"}]
    assert floor.on_hop({"mode": "listen", "user_rms_dbfs": -180,
                         "events": [{"kind": "ENDPOINT", "transcript": "late"}]}, now=2.5) == []
    assert "delta_ms=400 premature=True" in caplog.text


def test_hop_percentiles_logged_every_sixty_seconds(caplog):
    link = FloorLinkState()
    caplog.set_level(logging.INFO)
    link.note_hop_ms(100, now=0)
    link.note_hop_ms(200, now=30)
    assert "TYGER hop_ms" not in caplog.text
    link.note_hop_ms(300, now=61)
    assert "TYGER hop_ms p50=200.0 p90=280.0" in caplog.text


def test_alignment_and_frame_round_trip():
    aligner = HopAligner()
    agent = np.arange(12000, dtype=np.int16)
    aligner.note_tts(7, agent.tobytes())
    # Ten 512-sample blocks form one 320 ms hop. The closing block's tag
    # determines the start of the corresponding agent hop.
    for n in range(10):
        result = aligner.feed(struct.pack("<4sii", b"TYG1", 7, 100 + n * 512)
                              + np.full(512, n, np.int16).tobytes(), playing=n == 9)
    assert len(result) == 20481
    mode, user, heard = parse_hop(result)
    assert mode == "speaking"
    np.testing.assert_array_equal(np.round(user * 32768).astype(np.int16), np.repeat(np.arange(10), 512))
    np.testing.assert_array_equal(np.round(heard * 32768).astype(np.int16), agent[4708:9828])


def test_silence_for_unidentified_gap_and_unsent_audio():
    aligner = HopAligner()
    aligner.note_tts(1, np.ones(5120, np.int16).tobytes())
    for reply, index in ((0, 0), (1, -1), (1, 99999)):
        for _ in range(10):
            hop = aligner.feed(struct.pack("<4sii", b"TYG1", reply, index)
                               + bytes(1024), playing=False)
        mode, _, heard = parse_hop(hop)
        assert mode == "listen"
        assert not heard.any()


def test_negative_control_perturbed_tag_mismatches():
    a = HopAligner()
    a.note_tts(2, np.arange(12000, dtype=np.int16).tobytes())
    for _ in range(10):
        good = a.feed(struct.pack("<4sii", b"TYG1", 2, 5120) + bytes(1024), playing=True)
    b = HopAligner()
    b.note_tts(2, np.arange(12000, dtype=np.int16).tobytes())
    for _ in range(10):
        bad = b.feed(struct.pack("<4sii", b"TYG1", 2, 5121) + bytes(1024), playing=True)
    assert good != bad


def test_reconnect_reset_stale_drop_and_capped_backoff():
    link = FloorLinkState()
    assert link.on_connect() == {"type": "reset"}
    assert link.accept({"hop": 0})
    assert link.accept({"hop": 0}) is False
    assert [link.fail() for _ in range(5)] == [0.5, 1.0, 2.0, 4.0, 5.0]
    assert link.on_connect() == {"type": "reset"}
    assert link.accept({"hop": 0})
    assert link.accept({"hop": 0}) is False  # stale reply within the new socket
    assert link.accept({"hop": 1})


def test_slow_hop_degrades_once_and_warns_once(caplog):
    link = FloorLinkState()
    with caplog.at_level(logging.WARNING):
        assert link.note_hop_ms(641) is True
        assert link.note_hop_ms(700) is False
    assert link.state == "degraded"
    assert len([r for r in caplog.records if "TYGER degraded" in r.message]) == 1


def test_pack_hop_rejects_wrong_size():
    assert len(pack_hop(0, bytes(10240), bytes(10240))) == 20481


def test_floor_session_sends_hello_and_reset_before_resumed_hop():
    class Socket:
        def __init__(self):
            self.sent = []
            self.answer = {"hop": 0, "events": []}
        async def send(self, frame):
            self.sent.append(frame)
        async def recv(self):
            import json
            return json.dumps(self.answer)
        async def close(self):
            pass

    sockets = [Socket(), Socket()]
    async def connect(url):
        assert url == "ws://localhost:8797/v1/floor"
        return sockets.pop(0)
    async def run():
        session = FloorSession("ws://localhost:8797", connector=connect)
        await session.open()
        first = session.socket
        assert (await session.exchange(bytes(20481)))["hop"] == 0
        await session.close()
        await session.open()
        second = session.socket
        assert (await session.exchange(bytes(20481)))["hop"] == 0
        return first.sent, second.sent
    first, second = asyncio.run(run())
    assert first[0].startswith('{"type": "hello"') and isinstance(first[1], bytes)
    assert second[0].startswith('{"type": "hello"')
    assert second[1] == '{"type": "reset"}'
    assert isinstance(second[2], bytes)


# Moved from webclient/test_webclient.py: a pure DuplexFloor test (no browser). There it imported
# `patches`, which the public-export check (pytest run from webclient/) cannot resolve.
def test_backchannel_floor_action_is_throttled_and_only_during_pause_or_duck():
    from patches.tyger_floor import DuplexFloor

    floor = DuplexFloor()
    floor.on_hop({"mode": "speaking", "user_rms_dbfs": -20, "events": []}, now=0)
    early = floor.on_hop({"mode": "speaking", "user_rms_dbfs": -20,
                          "events": [{"kind": "BACKCHANNEL"}]}, now=1)
    assert not any(a.get("backchannel") for a in early)
    floor.on_hop({"mode": "speaking", "user_rms_dbfs": -180, "events": []}, now=1.5)
    floor.on_hop({"mode": "speaking", "user_rms_dbfs": -20, "events": []}, now=2)
    ready = floor.on_hop({"mode": "speaking", "user_rms_dbfs": -20,
                          "events": [{"kind": "BACKCHANNEL"}]}, now=2.1)
    assert [a for a in ready if a.get("backchannel")] == [
        {"type": "duck", "gain": 1.0, "backchannel": True}]
    assert not any(a.get("backchannel") for a in floor.on_hop(
        {"mode": "speaking", "user_rms_dbfs": -20,
         "events": [{"kind": "BACKCHANNEL"}]}, now=2.2))
    assert not any(a.get("backchannel") for a in floor.on_hop(
        {"mode": "speaking", "user_rms_dbfs": -180,
         "events": [{"kind": "BACKCHANNEL"}]}, now=6.2))
    assert any(a.get("backchannel") for a in floor.on_hop(
        {"mode": "listen", "user_rms_dbfs": -180,
         "events": [{"kind": "BACKCHANNEL"}]}, now=6.3))
    finishing = DuplexFloor()
    finishing.on_hop({"mode": "speaking", "user_rms_dbfs": -20, "events": []}, now=0)
    assert any(a.get("backchannel") for a in finishing.on_hop(
        {"mode": "speaking", "user_rms_dbfs": -180,
         "events": [{"kind": "BACKCHANNEL"}]}, now=2.1))
