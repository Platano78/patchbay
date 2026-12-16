"""Pure duplex hop alignment and floor-link state; no model dependencies.

The WebSocket transport lives in the streamer. This module owns the byte
contract and the state that must survive a sidecar reconnect.
"""

import logging
import struct
import asyncio
import json
import time
import os
from collections import deque
from urllib.parse import urlsplit, urlunsplit
from urllib.request import urlopen

import numpy as np

HOP_SAMPLES = 5120
HOP_BYTES = HOP_SAMPLES * 2
TAG = struct.Struct("<4sii")
_SILENCE = bytes(HOP_BYTES)
logger = logging.getLogger(__name__)
_BARGE_THR = 0.3


class DuplexFloor:
    """Per-client floor decisions. Returns effects for the streamer to apply."""

    def __init__(self, duck_max_s=None, voice_dbfs=-40.0, backstop_s=None, backstop_max_s=None,
                 turn_dbfs=-60.0):
        self.duck_max_s = float(duck_max_s if duck_max_s is not None else os.environ.get("VOICE_TYGER_DUCK_MAX_S", "3.0"))
        self.voice_dbfs = voice_dbfs
        self.turn_dbfs = turn_dbfs
        self.ducked = False
        self.duck_since = None
        self.duck_peak_yield = None
        self.duck_hops_over_thr = 0
        self.duck_hops = 0
        self.duck_user_dbfs_peak = None
        self.duck_onset_mode = None
        self.voice_active = False
        self.voice_onset = None
        self.duck_capped = False
        self.barge_fired = False
        self.transcripts = []
        self.audio = deque()
        self.audio_bytes = 0
        self.pending_hops = 0
        self.backstop_s = float(backstop_s if backstop_s is not None else os.environ.get("VOICE_TYGER_BACKSTOP_S", "2.0"))
        self.backstop_max_s = float(backstop_max_s if backstop_max_s is not None else os.environ.get("VOICE_TYGER_BACKSTOP_MAX_S", "6.0"))
        self.ep_thr = float(os.environ.get("VOICE_TYGER_EP_THR", ".915"))
        self.turn_open = False
        self.turn_committed = False
        self.silence_started = None
        self.active_silence = 0.0
        self.last_tick = None
        self.latest_state = None
        self.latest_p_end = 0.0
        self.last_endpoint_at = None
        self.last_backstop_at = None
        self.last_audio_voiced = None
        self.backchannel_turn_started = None
        self.last_backchannel_at = None

    def mark_pending(self, sent, now=None):
        if now is not None:
            self.tick(now)
        self.pending_hops = max(0, self.pending_hops + (1 if sent else -1))

    def tick(self, now=None):
        if now is None:
            now = time.monotonic()
        if not self.turn_open or self.turn_committed or self.silence_started is None:
            return []
        if self.last_tick is None:
            self.last_tick = self.silence_started
        if not self._decision_pending():
            self.active_silence += max(0.0, now - self.last_tick)
        self.last_tick = now
        if now - self.silence_started >= self.backstop_max_s - 1e-6 or self.active_silence >= self.backstop_s:
            return self._commit("backstop", now)
        return []

    def _decision_pending(self):
        return (self.pending_hops > 0 or self.latest_state in ("HOLD", "SPEAK")
                or self.latest_p_end >= .8 * self.ep_thr)

    def _note_voice(self, voiced, now):
        if voiced:
            if not self.turn_open or self.turn_committed:
                self.turn_committed = False
                self.turn_open = True
                self.last_endpoint_at = None
                self.last_backstop_at = None
            self.silence_started = None
            self.active_silence = 0.0
            self.last_tick = None
        elif self.turn_open and self.silence_started is None:
            self.silence_started = now
            self.last_tick = now

    def _commit(self, source, now):
        if not self.turn_open:
            return []
        if self.turn_committed:
            if source == "endpoint":
                self.last_endpoint_at = now
                self._log_shadow()
            return []
        self.turn_committed = True
        if source == "endpoint":
            self.last_endpoint_at = now
        else:
            self.last_backstop_at = now
        self._log_shadow()
        return [{"type": "commit", "source": source}]

    def _log_shadow(self):
        delta = (round((self.last_endpoint_at - self.last_backstop_at) * 1000)
                 if self.last_endpoint_at is not None and self.last_backstop_at is not None else None)
        logger.info("TYGER_SHADOW endpoint=%s vad=%s delta_ms=%s premature=%s",
                    self.last_endpoint_at, self.last_backstop_at, delta,
                    self.last_backstop_at is not None and (self.last_endpoint_at is None or self.last_backstop_at < self.last_endpoint_at))

    def note_audio(self, pcm, now, listening=False):
        """Keep at most four seconds of mic PCM, including speech hidden from VAD."""
        self.audio.append((now, pcm))
        self.audio_bytes += len(pcm)
        while self.audio and (self.audio_bytes > 4 * 16000 * 2 or now - self.audio[0][0] > 4.0):
            _, old = self.audio.popleft()
            self.audio_bytes -= len(old)
        if listening and pcm:
            samples = np.frombuffer(pcm, dtype="<i2")
            dbfs = 20.0 * np.log10(max(float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) / 32768.0, 1e-9))
            self.last_audio_voiced = bool(dbfs > self.turn_dbfs)
            self._note_voice(self.last_audio_voiced, now)

    def preroll(self, onset_s=None, now=None):
        if not self.audio:
            return b""
        if now is None:
            now = self.audio[-1][0]
        # The engine reports seconds back from this decision to the utterance
        # onset. The ring uses the same local time as the hop send path.
        start = (now - max(0.0, float(onset_s))) if onset_s is not None else (
            self.voice_onset if self.voice_onset is not None else now - 2.0)
        start = max(start, now - 4.0)
        return b"".join(pcm for at, pcm in self.audio if at + 1e-6 >= start)

    def reset(self):
        self._unduck("reset", time.monotonic())
        self.ducked = False
        self.duck_since = None
        self.voice_active = False
        self.voice_onset = None
        self.duck_capped = False
        self.barge_fired = False
        self.transcripts.clear()
        self.turn_open = False
        self.turn_committed = False
        self.silence_started = None
        self.active_silence = 0.0
        self.last_tick = None
        self.latest_state = None
        self.latest_p_end = 0.0
        self.last_audio_voiced = None
        self.backchannel_turn_started = None
        self.last_backchannel_at = None
        return [{"type": "duck", "gain": 1.0}]

    def _unduck(self, outcome, now):
        if not self.ducked:
            return []
        if self.duck_since is not None:
            logger.info("TYGER_DUCK outcome=%s dur_ms=%d peak_yield=%s hops_over_thr=%d hops=%d "
                        "barge_thr=%s user_dbfs_peak=%s onset_mode=%s",
                        outcome, max(0, round((now - self.duck_since) * 1000)), self.duck_peak_yield,
                        self.duck_hops_over_thr, self.duck_hops, _BARGE_THR,
                        self.duck_user_dbfs_peak, self.duck_onset_mode)
        self.ducked = False
        self.duck_since = None
        self.duck_peak_yield = None
        self.duck_hops_over_thr = 0
        self.duck_hops = 0
        self.duck_user_dbfs_peak = None
        self.duck_onset_mode = None
        return [{"type": "duck", "gain": 1.0}]

    def on_hop(self, answer, now=None):
        """Consume a real /v1/floor answer or an equivalent recorded hop."""
        if now is None:
            now = time.monotonic()
        events = answer.get("events", ())
        speaking = answer.get("mode") == "speaking"
        dbfs = answer.get("user_rms_dbfs", -180.0)
        voiced = dbfs > self.voice_dbfs
        if not speaking:
            self._note_voice(dbfs > self.turn_dbfs, now)
        # Live FRAME replies may supply yield_prob. Recorded 2026-11-28
        # fixtures omit it, so measured mic energy remains the onset fallback.
        yields = [e.get("yield_prob", e.get("yield")) for e in events if e.get("kind") == "FRAME"]
        if yields and any(v is not None for v in yields):
            voiced = voiced and max(v for v in yields if v is not None) >= .35
        actions = []
        if voiced and self.backchannel_turn_started is None:
            self.backchannel_turn_started = now
        if speaking and voiced and not self.voice_active:
            self.voice_onset = now
            if not self.duck_capped and not self.barge_fired:
                self.ducked, self.duck_since = True, now
                self.duck_onset_mode = answer.get("mode", "listen")
                self.transcripts.clear()
                actions.append({"type": "duck", "gain": .126})
        was_ducked = self.ducked
        if self.ducked:
            episode_yields = [event.get("yield_prob", event.get("yield")) for event in events]
            episode_yields = [value for value in episode_yields if value is not None]
            self.duck_hops += 1
            self.duck_user_dbfs_peak = (dbfs if self.duck_user_dbfs_peak is None
                                        else max(self.duck_user_dbfs_peak, dbfs))
            if episode_yields:
                peak = max(episode_yields)
                self.duck_peak_yield = (peak if self.duck_peak_yield is None
                                        else max(self.duck_peak_yield, peak))
            # Older recorded TYGER events omit yield; BARGE itself proves a crossing.
            if any(value >= _BARGE_THR for value in episode_yields) or (
                    not episode_yields and any(event.get("kind") == "BARGE" for event in events)):
                self.duck_hops_over_thr += 1
        if self.voice_active and not voiced:
            actions.extend(self._unduck("unduck_speech_end", now))
            self.duck_capped = False
        self.voice_active = voiced
        if self.ducked and self.duck_since is not None and now - self.duck_since >= self.duck_max_s:
            actions.extend(self._unduck("cap", now))
            self.duck_capped = True
        frames = [event for event in events if event.get("kind") == "FRAME"]
        if frames:
            self.latest_state = str(frames[-1].get("state", "")).upper()
            self.latest_p_end = float(frames[-1].get("p_end", 0.0))
        for event in events:
            kind = event.get("kind")
            if kind in ("PARTIAL", "ENDPOINT"):
                transcript = event.get("transcript") or event.get("text")
                if transcript and (self.ducked or self.voice_active):
                    self.transcripts.append(transcript)
                if kind == "ENDPOINT" and not speaking:
                    actions.extend(self._commit("endpoint", now))
            elif kind == "BACKCHANNEL":
                may_play = not speaking or was_ducked
                unduck = self._unduck("backchannel", now)
                if (may_play and self.backchannel_turn_started is not None
                        and now - self.backchannel_turn_started >= 2.0
                        and (self.last_backchannel_at is None or now - self.last_backchannel_at >= 4.0)):
                    self.last_backchannel_at = now
                    if unduck:
                        unduck[0]["backchannel"] = True
                    elif actions and actions[-1].get("type") == "duck" and actions[-1].get("gain") == 1.0:
                        actions[-1]["backchannel"] = True
                    else:
                        unduck = [{"type": "duck", "gain": 1.0, "backchannel": True}]
                actions.extend(unduck)
            elif kind == "BARGE":
                if not self.ducked:
                    logger.info("TYGER_BARGE_UNDUCKED yield=%s", event.get("yield_prob", event.get("yield")))
                if not speaking or self.barge_fired:
                    continue
                from .backchannel import is_backchannel
                if self.transcripts and is_backchannel(self.transcripts[-1]):
                    logger.info("TYGER i18_veto")
                    actions.extend(self._unduck("ack_veto", now))
                else:
                    self.barge_fired = True
                    actions.append({"type": "barge", "onset_s": event.get("onset_s"),
                                    "preroll": self.preroll(event.get("onset_s"), now)})
                    actions.extend(self._unduck("cancel", now))
        actions.extend(self.tick(now))
        return actions


def pack_hop(mode, user, agent):
    if mode not in (0, 1) or len(user) != HOP_BYTES or len(agent) != HOP_BYTES:
        raise ValueError("TYGER hop requires mode 0/1 and two 5120-sample int16 channels")
    return bytes((mode,)) + user + agent


class SentTTSRing:
    """Last twelve seconds of sent 16 kHz PCM, with absolute reply offsets."""

    def __init__(self, limit=12 * 16000):
        self.limit = limit
        self.reply_id = 0
        self.start = 0
        self.data = bytearray()

    def append(self, reply_id, pcm):
        if reply_id != self.reply_id:
            self.reply_id, self.start = reply_id, 0
            self.data.clear()
        self.data.extend(pcm)
        excess = max(0, len(self.data) // 2 - self.limit)
        if excess:
            del self.data[:excess * 2]
            self.start += excess

    def read(self, reply_id, sample, count=HOP_SAMPLES):
        if reply_id == 0 or reply_id != self.reply_id or sample < self.start:
            return bytes(count * 2)
        offset = (sample - self.start) * 2
        data = self.data[offset:offset + count * 2]
        return bytes(data) + bytes(count * 2 - len(data))


class HopAligner:
    """Collect tagged mic PCM into 320 ms TYGER hops."""

    def __init__(self):
        self.sent = SentTTSRing()
        self.user = bytearray()

    def note_tts(self, reply_id, pcm):
        self.sent.append(reply_id, pcm)

    def feed(self, tagged_pcm, playing=False):
        if len(tagged_pcm) < TAG.size:
            raise ValueError("short TYG1 frame")
        magic, reply_id, sample = TAG.unpack_from(tagged_pcm)
        if magic != b"TYG1" or (len(tagged_pcm) - TAG.size) % 2:
            raise ValueError("invalid TYG1 frame")
        self.user.extend(tagged_pcm[TAG.size:])
        if len(self.user) < HOP_BYTES:
            return None
        user = bytes(self.user[:HOP_BYTES])
        del self.user[:HOP_BYTES]
        agent = self.sent.read(reply_id, sample) if sample >= 0 else _SILENCE
        return pack_hop(int(bool(playing)), user, agent)


class FloorLinkState:
    """Reconnect ordering and one-warning degradation transition."""

    def __init__(self):
        self.state = "offline"
        self.last_hop = -1
        self.failures = 0
        self.hop_samples = []
        self.hop_report_at = None

    def on_connect(self):
        self.state = "live"
        self.failures = 0
        self.last_hop = -1  # /v1/floor numbers hops from zero on each socket
        return {"type": "reset"}

    def accept(self, answer):
        hop = answer.get("hop", -1)
        if not isinstance(hop, int) or hop <= self.last_hop:
            return False
        self.last_hop = hop
        return True

    def fail(self):
        delay = min(5.0, 0.5 * 2 ** self.failures)
        self.failures += 1
        self.degrade()
        return delay

    def note_hop_ms(self, ms, now=None):
        if now is None:
            now = time.monotonic()
        if self.hop_report_at is None:
            self.hop_report_at = now
        self.hop_samples.append(ms)
        if now - self.hop_report_at >= 60.0:
            logger.info("TYGER hop_ms p50=%.1f p90=%.1f n=%d",
                        np.percentile(self.hop_samples, 50), np.percentile(self.hop_samples, 90), len(self.hop_samples))
            self.hop_samples.clear()
            self.hop_report_at = now
        return self.degrade() if ms > 640 else False

    def degrade(self):
        if self.state == "degraded":
            return False
        self.state = "degraded"
        logger.warning("TYGER degraded")
        return True


def floor_url(base):
    """Accept a service root or the complete /v1/floor URL."""
    parts = urlsplit(base)
    if parts.scheme not in ("ws", "wss", "http", "https") or not parts.netloc:
        raise ValueError("VOICE_TYGER_URL must be an HTTP or WebSocket URL")
    scheme = {"http": "ws", "https": "wss"}.get(parts.scheme, parts.scheme)
    path = parts.path.rstrip("/")
    if not path.endswith("/v1/floor"):
        path += "/v1/floor"
    return urlunsplit((scheme, parts.netloc, path, "", ""))


def health_url(base):
    parts = urlsplit(floor_url(base))
    return urlunsplit(("https" if parts.scheme == "wss" else "http", parts.netloc, "/health", "", ""))


def health_reachable(base):
    if not base:
        return False
    try:
        with urlopen(health_url(base), timeout=0.5) as response:
            return response.status == 200 and isinstance(json.load(response), dict)
    except (OSError, ValueError, TimeoutError):
        return False


class FloorSession:
    """One ordered /v1/floor conversation; connector is injectable for tests."""

    def __init__(self, base, connector=None, clock=time.monotonic):
        self.base = base
        self.connector = connector
        self.clock = clock
        self.socket = None
        self.link = FloorLinkState()
        self.next_hop = 0
        self.retry_at = 0.0

    async def open(self):
        if self.connector is None:
            from websockets.asyncio.client import connect
            self.connector = connect
        self.socket = await self.connector(floor_url(self.base))
        await self.socket.send(json.dumps({"type": "hello", "thresholds": {"barge_thr": _BARGE_THR}}))
        if self.next_hop:
            await self.socket.send(json.dumps(self.link.on_connect()))
        else:
            self.link.on_connect()
        return self

    async def exchange(self, hop):
        if self.socket is None:
            if self.clock() < self.retry_at:
                return None
            try:
                await self.open()
            except Exception:
                await self.close()
                self._failed()
                return None
        try:
            await self.socket.send(hop)
            self.next_hop += 1
            started = self.clock()
            answer = json.loads(await asyncio.wait_for(self.socket.recv(), timeout=0.64))
            elapsed = (self.clock() - started) * 1000
            if self.link.note_hop_ms(elapsed):
                await self.close()
                return None
            return answer if self.link.accept(answer) else None
        except Exception:
            self._failed()
            await self.close()
            return None

    def _failed(self):
        self.retry_at = self.clock() + self.link.fail()

    async def close(self):
        socket, self.socket = self.socket, None
        if socket is not None:
            await socket.close()
