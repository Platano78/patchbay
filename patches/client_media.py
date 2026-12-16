"""Images and camera requests for connected clients.

Any voice tool, on any thread, can call:
  send_image(bytes, caption, source)      -> show a picture on the origin and mirror clients
  request_camera_frame(reason, timeout_s) -> ask a client with a camera for one frame

The WebSocket streamer registers its sequence broadcaster at startup (``register_broadcast``).
Nothing here raises into the caller: a failure is logged and reported through the return value.

  send_card(jpeg, caption, device_ids)   -> a small answer card (glance_cards) to clients that take images

Wire format sent to clients (every message is a JSON text frame of at most 32768 bytes):
  image_begin  {type,id,mime:"image/jpeg",w:466,h:466,bytes,chunks,caption,source}
  image_chunk  {type,id,seq,data:<base64, <=12000 chars>}   (in order)
  image_end    {type,id,sha256}
  camera_request {type,id,reason,timeout_s}
  media_ready  {type,v:1,id,job,kind,mime,caption,url}   (send_media_ready; phone-kind devices only)
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import threading
import time
import uuid
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

IMAGE_SIDE = 466
MAX_JPEG_BYTES = 90000
CHUNK_B64_CHARS = 12000  # 9000 raw bytes per chunk
CHUNK_RAW_BYTES = CHUNK_B64_CHARS // 4 * 3
MAX_MESSAGE_BYTES = 32768
CAPTION_MAX = 80
_SOURCES = ("generated", "search", "nearby", "agent", "card")
_MAX_INPUT_BYTES = 20_000_000
_MAX_INPUT_PIXELS = 60_000_000

_lock = threading.Lock()
_broadcast: Optional[Callable[[list], None]] = None
_targeted: Optional[Callable[[list[str], list], bool]] = None
_cards: dict[str, dict[str, Any]] = {}
_deferred_pictures: dict[str, tuple[list[dict[str, Any]], threading.Timer | None, str | None, str]] = {}
_deferred_origins: dict[str, dict[str, Any] | None] = {}
_late_pictures: dict[str, list[tuple[list[dict[str, Any]], float, str | None, str | None]]] = {}
_jobs: dict[str, dict[str, Any]] = {}
_held_media: list[tuple[dict[str, Any], float]] = []  # (media_ready frame, expiry) kept for phones that connect later
_MEDIA_HOLD_MAX = 20
_MEDIA_HOLD_S = 24 * 3600.0
_MEDIA_MIMES = {"song": "audio/mpeg", "video": "video/mp4", "gif": "image/gif"}
_activity_worker_started = False
_last_audio_sent = 0.0
_ACTIVITY_HEARTBEAT_S = 10.0
_ACTIVITY_AUDIO_IDLE_S = 1.0


def register_broadcast(fn: Optional[Callable[[list], None]]) -> None:
    """The streamer passes a function that takes a LIST of JSON-able payloads and sends them,
    in order, to every connected client. None unregisters."""
    global _broadcast
    with _lock:
        _broadcast = fn


def register_targeted(fn: Optional[Callable[[list[str], list], bool]]) -> None:
    global _targeted
    with _lock:
        _targeted = fn


def _device_state():
    try:
        from . import client_hello
        return client_hello
    except ImportError:
        try:
            from speech_to_speech import client_hello
            return client_hello
        except ImportError:
            return None


def _expire_late(device_id: str) -> None:
    with _lock:
        now = time.time()
        remaining = [entry for entry in _late_pictures.get(device_id, []) if entry[1] > now]
        if remaining:
            _late_pictures[device_id] = remaining
        else:
            _late_pictures.pop(device_id, None)


def client_connected(device_id: Any, client_id: int) -> None:
    if not isinstance(device_id, str):
        return
    state = _device_state()
    connected = state.client_snapshot(client_id) if state is not None else None
    with _lock:
        pending = _late_pictures.get(device_id, [])
        sender = _targeted
        now = time.time()
        held = [dict(frame) for frame, expiry in _held_media if expiry > now] if (
            connected is not None and connected.get("kind") == "phone") else []
    if sender is None or connected is None:
        return
    for frame in held:  # the app ignores an id it already has
        sender([device_id], [frame])
    now = time.time()
    remaining = []
    for msgs, expiry, kind, name in pending:
        if expiry > now and connected.get("kind") == kind and connected.get("name") == name:
            sender([device_id], msgs)
        elif expiry > now:
            remaining.append((msgs, expiry, kind, name))
    with _lock:
        if remaining:
            _late_pictures[device_id] = remaining
        else:
            _late_pictures.pop(device_id, None)


def _phone_device_ids() -> list[str]:
    state = _device_state()
    if state is None:
        return []
    with state._lock:
        return list(dict.fromkeys(item["device_id"] for item in state._clients.values()
                                  if not item.get("closed_at") and item.get("kind") == "phone"))


def send_media_ready(kind: str, url: str, caption: str = "", job: str = "") -> bool:
    """Announce a finished song / video / GIF to connected phones (the phone downloads `url` itself).
    The frame is also held 24 h (newest 20) and replayed to a phone that says hello later.
    True when it was sent live or held."""
    mime = _MEDIA_MIMES.get(kind)
    if mime is None or not isinstance(url, str) or not url or len(url) > 1024:
        logger.warning("client_media: media_ready refused (kind %r)", kind)
        return False
    frame = {"type": "media_ready", "v": 1, "id": _new_id(), "job": str(job or "")[:64], "kind": kind,
             "mime": mime, "caption": str(caption or "")[:CAPTION_MAX], "url": url}
    now = time.time()
    with _lock:
        _held_media[:] = [(f, exp) for f, exp in _held_media if exp > now]
        _held_media.append((frame, now + _MEDIA_HOLD_S))
        del _held_media[:-_MEDIA_HOLD_MAX]
        sender = _targeted
    phones = _phone_device_ids()
    if sender is not None and phones:
        try:
            sender(phones, [dict(frame)])
        except Exception:
            logger.warning("client_media: media_ready send failed", exc_info=True)
    return True


def _deliver_image(msgs: list[dict[str, Any]], origin: dict[str, Any] | None) -> bool:
    state = _device_state()
    with _lock:
        broadcast, targeted = _broadcast, _targeted
    if state is None or origin is None:
        return bool(broadcast and broadcast(msgs) is not False)
    targets = state.targets("image", origin)
    if targets is None:
        return bool(broadcast and broadcast(msgs) is not False)
    origin_active = origin.get("device_id") in targets
    deliver_to = list(targets)
    defer_to_origin = bool(origin.get("images") and origin.get("screen") is not None
                           and not origin_active and origin.get("device_id"))
    if defer_to_origin:
        for mirror in state.mirror_targets():
            if mirror not in deliver_to:
                deliver_to.append(mirror)
    delivered = True
    if deliver_to:
        delivered = bool(targeted and targeted(deliver_to, msgs) is not False)
    if defer_to_origin:
        device_id = origin["device_id"]
        with _lock:
            _late_pictures.setdefault(device_id, []).append((
                list(msgs), time.time() + 600.0, origin.get("kind"), origin.get("name")
            ))
        timer = threading.Timer(600.0, _expire_late, args=(device_id,))
        timer.daemon = True
        timer.start()
        return delivered
    return delivered and bool(deliver_to)


def _camera_frame_path() -> str:
    return os.environ.get("VOICE_CAMERA_FRAME", "/dev/shm/voice_camera_frame.jpg")


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


def _activity_enabled() -> bool:
    return os.environ.get("VOICE_ACTIVITY", "on").strip().lower() != "off"


def _safe_kind(kind: Any) -> str:
    import re

    value = re.sub(r"[^a-z_]", "", str(kind or "tool").casefold())[:15]
    return value or "tool"


def _frame_for_job(job_id: str, job: dict[str, Any], state: str) -> dict[str, Any]:
    payload = {"type": "activity", "id": job_id, "scope": job["scope"], "state": state}
    if job.get("kind"):
        payload["kind"] = job["kind"]
    if job["scope"] == "turn":
        if job.get("turn_id") is not None:
            payload["turn_id"] = job["turn_id"]
        if job.get("turn_revision") is not None:
            payload["turn_revision"] = job["turn_revision"]
    if state == "running":
        if job.get("expect_s") is not None:
            payload["expect_s"] = job["expect_s"]
        payload["seq"] = job["seq"]
    return payload


def _emit_activity_locked(frame: dict[str, Any]) -> bool:
    """Broadcast while `_lock` is held to serialize heartbeats and terminal frames."""
    if not _activity_enabled():
        return False
    if len(json.dumps(frame, separators=(",", ":")).encode("utf-8")) > 512:
        logger.warning("client_media: activity frame exceeded 512 bytes; dropped")
        return False
    fn = _broadcast
    return bool(fn and fn([frame]) is not False)


def job_begin(kind: str, expect_s: float | None = None, *, scope: str = "job",
              turn_id: Any = None, turn_revision: Any = None) -> str:
    """Register background or turn-scoped work and announce its start."""
    global _activity_worker_started
    if scope not in ("job", "turn"):
        scope = "job"
    job_id = _new_id()
    state = _device_state()
    origin = state.origin_for_turn() if state is not None else None
    expect = max(0.0, min(float(expect_s), 7200.0)) if expect_s is not None else None
    now = time.monotonic()
    job = {"scope": scope, "kind": _safe_kind(kind), "expect_s": expect, "seq": 0,
           "started": now, "next_heartbeat": now + _ACTIVITY_HEARTBEAT_S,
           "deadline": now + (expect if expect is not None else 180.0) + 10.0,
           "turn_id": str(turn_id)[:64] if turn_id is not None else None,
           "turn_revision": turn_revision,
           "origin": dict(origin) if origin is not None else None,
           "origin_device_id": origin.get("device_id") if origin is not None else None}
    with _lock:
        _jobs[job_id] = job
        if not _activity_worker_started:
            thread = threading.Thread(target=_activity_worker, name="patchbay-activity", daemon=True)
            thread.start()
            _activity_worker_started = True
        _emit_activity_locked(_frame_for_job(job_id, job, "running"))
    return job_id


def _activity_tick(now: float | None = None) -> None:
    now = time.monotonic() if now is None else now
    with _lock:
        timed_out = [job_id for job_id, job in _jobs.items() if now >= job["deadline"]]
        for job_id in timed_out:
            job = _jobs.pop(job_id, None)
            frame = _frame_for_job(job_id, job, "timeout") if job else None
            if frame:
                try:
                    _emit_activity_locked(frame)
                except Exception:
                    logger.debug("client_media: timeout activity broadcast failed", exc_info=True)
        for job_id, job in _jobs.items():
            if job_id in timed_out or now < job["next_heartbeat"]:
                continue
            if now - _last_audio_sent < _ACTIVITY_AUDIO_IDLE_S:
                job["next_heartbeat"] = now + 0.2
                continue
            job["seq"] += 1
            job["next_heartbeat"] = now + _ACTIVITY_HEARTBEAT_S
            frame = _frame_for_job(job_id, job, "running")
            try:
                _emit_activity_locked(frame)
            except Exception:
                logger.debug("client_media: heartbeat broadcast failed", exc_info=True)


def _activity_worker() -> None:
    while True:
        time.sleep(0.1)
        _activity_tick()


def job_end(job_id: str, result: str = "done") -> bool:
    """End one job exactly once, with one terminal state frame."""
    terminal = result if result in {"done", "failed", "timeout", "cancelled"} else "failed"
    with _lock:
        job = _jobs.pop(job_id, None)
        frame = _frame_for_job(job_id, job, terminal) if job else None
        if frame:
            try:
                _emit_activity_locked(frame)
            except Exception:
                logger.debug("client_media: terminal activity broadcast failed", exc_info=True)
    if not job:
        return False
    return True


def _job_terminal_frame(job_id: str, state: str) -> dict[str, Any] | None:
    with _lock:
        job = _jobs.get(job_id)
        return _frame_for_job(job_id, job, state) if job else None


def _finish_job_local(job_id: str) -> None:
    with _lock:
        _jobs.pop(job_id, None)


def live_activity_snapshot() -> list[dict[str, Any]]:
    with _lock:
        return [_frame_for_job(job_id, job, "running") for job_id, job in _jobs.items()]


def note_audio_sent() -> None:
    global _last_audio_sent
    _last_audio_sent = time.monotonic()


def encode_square_jpeg(raw: bytes) -> bytes:
    """Decode any image Pillow reads, center-crop to a square, resize to 466x466 and encode a
    baseline 4:2:0 JPEG of at most MAX_JPEG_BYTES (quality stepped down from 85). Raises ValueError."""
    from PIL import Image  # framework venv ships Pillow; imported late so the module imports without it

    if not raw or len(raw) > _MAX_INPUT_BYTES:
        raise ValueError("image missing or too large")
    try:
        Image.MAX_IMAGE_PIXELS = _MAX_INPUT_PIXELS
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception as e:  # noqa: BLE001 - Pillow raises many types
        raise ValueError(f"not a decodable image: {e}") from e
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.getchannel("A"))
        img = bg
    else:
        img = img.convert("RGB")
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    img = img.crop((left, top, left + side, top + side)).resize((IMAGE_SIDE, IMAGE_SIDE), Image.LANCZOS)
    for quality in range(85, 14, -5):
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=quality, progressive=False, optimize=False, subsampling=2)
        data = buf.getvalue()
        if len(data) <= MAX_JPEG_BYTES:
            return data
    raise ValueError("could not fit image under the byte limit")


def build_image_messages(jpeg: bytes, caption: str, source: str, image_id: Optional[str] = None,
                         job_id: str | None = None) -> list:
    image_id = image_id or _new_id()
    pieces = [jpeg[i : i + CHUNK_RAW_BYTES] for i in range(0, len(jpeg), CHUNK_RAW_BYTES)]
    msgs: list = [
        {
            "type": "image_begin",
            "id": image_id,
            "mime": "image/jpeg",
            "w": IMAGE_SIDE,
            "h": IMAGE_SIDE,
            "bytes": len(jpeg),
            "chunks": len(pieces),
            "caption": (caption or "")[:CAPTION_MAX],
            "source": source if source in _SOURCES else "generated",
        }
    ]
    if job_id and _activity_enabled():
        msgs[0]["job"] = job_id
    for seq, piece in enumerate(pieces):
        msgs.append({"type": "image_chunk", "id": image_id, "seq": seq, "data": base64.b64encode(piece).decode("ascii")})
    msgs.append({"type": "image_end", "id": image_id, "sha256": hashlib.sha256(jpeg).hexdigest()})
    if job_id and _activity_enabled():
        frame = _job_terminal_frame(job_id, "done")
        if frame:
            msgs.append(frame)
    return msgs


def send_image(image_bytes: bytes, caption: str = "", source: str = "generated", *,
               job_id: str | None = None, force: bool = False,
               job_status: str = "done") -> bool:
    """Normalize and route an image. True when queued for delivery or late hold."""
    terminal = job_status if job_status in {"done", "failed", "timeout", "cancelled"} else "failed"
    try:
        state = _device_state()
        origin = state.origin_for_turn() if state is not None else None
        with _lock:
            if job_id and job_id in _jobs and _jobs[job_id].get("origin") is not None:
                origin = dict(_jobs[job_id]["origin"])
            fn = _broadcast
            targeted = _targeted
        if fn is None and targeted is None:
            logger.warning("client_media: send_image with no streamer registered")
            return False
        jpeg = encode_square_jpeg(image_bytes)
        msgs = build_image_messages(jpeg, caption, source, job_id=None)
        for m in msgs:
            if len(json.dumps(m).encode()) > MAX_MESSAGE_BYTES:
                raise ValueError("message exceeds transport limit")
        with _lock:
            now = time.time()
            _prune_cards_locked(now)
            list_sources = {"nearby", "agent"}
            if source in list_sources and not force:
                picture = next((card for card in reversed(list(_cards.values()))
                                if card["source"] not in list_sources and not card["decided"]
                                and now - card["sent_at"] < 600), None)
                if picture is not None:
                    if source == "nearby":
                        logger.info("client_media: nearby card held behind undecided picture %s", picture["id"])
                        return False
                    timer = threading.Timer(30.0, _flush_deferred_picture, args=(msgs[0]["id"],))
                    timer.daemon = True
                    _deferred_pictures[msgs[0]["id"]] = (msgs, timer, job_id, terminal)
                    _deferred_origins[msgs[0]["id"]] = dict(origin) if origin else None
                    timer.start()
                    logger.info("client_media: agent receipt held behind undecided picture %s", picture["id"])
                    return True
            elif source not in list_sources:
                list_card = next((card for card in reversed(list(_cards.values()))
                                  if card["source"] in {"nearby", "agent"} and not card["decided"]
                                  and now - card["sent_at"] < 30), None)
                if list_card is not None:
                    if job_id and job_id in _jobs:
                        _jobs[job_id]["deadline"] = max(_jobs[job_id]["deadline"], time.monotonic() + 40.0)
                    timer = threading.Timer(30.0, _flush_deferred_picture, args=(msgs[0]["id"],))
                    timer.daemon = True
                    _deferred_pictures[msgs[0]["id"]] = (msgs, timer, job_id, terminal)
                    _deferred_origins[msgs[0]["id"]] = dict(origin) if origin else None
                    timer.start()
                    logger.info("client_media: picture %s held behind fresh nearby card %s", msgs[0]["id"], list_card["id"])
                    return True
            delivery = list(msgs)
            activity_frames = []
            if job_id:
                job = _jobs.get(job_id)
                if job is None:
                    logger.warning("client_media: image %s job already reached a terminal state", msgs[0]["id"])
                    return False
                if _activity_enabled():
                    delivery[0]["job"] = job_id
                    done_frame = _frame_for_job(job_id, job, terminal)
                    if origin is None or state is None:
                        # Legacy broadcast clients historically receive image and
                        # completion in one ordered sequence.
                        delivery.append(done_frame)
                    else:
                        activity_frames.append(done_frame)
            _cards[msgs[0]["id"]] = {"id": msgs[0]["id"], "source": source, "sent_at": time.time(), "decided": False}
            _prune_cards_locked(time.time())
            if job_id:
                _jobs.pop(job_id, None)
        delivered = _deliver_image(delivery, origin)
        if activity_frames:
            _emit_activity_locked(activity_frames[0])
        if not delivered:
            logger.warning("client_media: image %s not delivered: the streamer could not schedule it", msgs[0]["id"])
            return False
        logger.info("client_media: image %s sent (%d bytes, %d chunks, source=%s)", msgs[0]["id"], len(jpeg), msgs[0]["chunks"], source)
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("client_media: send_image failed: %r", e)
        return False


def send_card(jpeg: bytes, caption: str = "", device_ids: list[str] | None = None) -> bool:
    """Send a glanceable answer card (source "card"). With no `device_ids` it goes to the turn's
    origin when that client said `images:true` and has a screen, plus mirror clients; never to a
    turn without a known origin. With `device_ids`, to those of them that are connected and take
    images. A card never waits behind a picture and never holds one: it is not a decision card."""
    try:
        state = _device_state()
        if state is None:
            return False
        with _lock:
            targeted = _targeted
        if targeted is None:
            return False
        if device_ids is None:
            origin = state.origin_for_turn()
            if not origin or not origin.get("images") or origin.get("screen") is None:
                return False
            ids = [origin["device_id"]] + [m for m in state.mirror_targets() if m != origin["device_id"]]
        else:
            ids = list(dict.fromkeys(device_ids))
        able = state.image_devices()
        ids = [device_id for device_id in ids if device_id in able]
        if not ids:
            return False
        msgs = build_image_messages(jpeg, caption, "card")
        for m in msgs:
            if len(json.dumps(m).encode()) > MAX_MESSAGE_BYTES:
                raise ValueError("message exceeds transport limit")
        if targeted(ids, msgs) is False:
            logger.warning("client_media: card %s not delivered: the streamer could not schedule it", msgs[0]["id"])
            return False
        logger.info("client_media: card %s sent to %d device(s) (%d bytes)", msgs[0]["id"], len(ids), len(jpeg))
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("client_media: send_card failed: %r", e)
        return False


def request_camera_frame(reason: str, timeout_s: float = 20.0) -> bool:
    """Ask clients for a camera frame and wait until $VOICE_CAMERA_FRAME is newer than the request.
    True when a newer frame landed in time, False otherwise (no streamer, no answer, any error)."""
    try:
        state = _device_state()
        origin = state.origin_for_turn() if state is not None else None
        with _lock:
            fn, targeted = _broadcast, _targeted
        if fn is None and targeted is None:
            return False
        recipients = state.targets("camera", origin) if state is not None else None
        if recipients is not None and not recipients:
            return False
        path = _camera_frame_path()
        t0 = time.time()
        frame = [{"type": "camera_request", "id": _new_id(), "reason": (reason or "")[:CAPTION_MAX], "timeout_s": int(timeout_s)}]
        delivered = (fn(frame) if recipients is None and fn else targeted(recipients, frame)
                     if recipients is not None and targeted else False)
        if delivered is False:
            logger.warning("client_media: camera_request not delivered: the streamer could not schedule it")
            return False
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            try:
                if os.stat(path).st_mtime > t0:
                    return True
            except OSError:
                pass
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.1)
    except Exception as e:  # noqa: BLE001
        logger.warning("client_media: request_camera_frame failed: %r", e)
        return False


def note_camera_frame(request_id: Any, client_id: Any = None) -> None:
    """Log the optional request_id a client put on its camera_frame answer."""
    if isinstance(request_id, str) and request_id:
        logger.info("client_media: camera_frame answers request %s (client %s)", request_id[:12], client_id)


def note_image_choice(msg: dict, client_id: Any = None) -> None:
    """Log a client's optional image_choice; the server takes no action."""
    choice = msg.get("choice")
    if choice in ("keep", "toss") and isinstance(msg.get("id"), str):
        logger.info("client_media: client %s chose %s for image %s", client_id, choice, msg["id"][:12])
        with _lock:
            card = _cards.get(msg["id"])
            if card is not None:
                card["decided"] = True
                if card["source"] in {"nearby", "agent"}:
                    if not any(other["source"] in {"nearby", "agent"} and not other["decided"]
                               and time.time() - other["sent_at"] < 30 for other in _cards.values()):
                        _flush_first_picture_locked()
                elif any(msgs[0].get("source") == "agent" for msgs, _timer, _job, _state in _deferred_pictures.values()):
                    _flush_first_picture_locked()


def _prune_cards_locked(now: float) -> None:
    for image_id, card in list(_cards.items()):
        limit = 600 if card["source"] != "nearby" else 600
        if now - card["sent_at"] > limit:
            _cards.pop(image_id, None)


def _flush_first_picture_locked() -> None:
    for image_id, (msgs, timer, job_id, job_status) in list(_deferred_pictures.items()):
        if timer is not None:
            timer.cancel()
        del _deferred_pictures[image_id]
        threading.Thread(target=_send_deferred, args=(msgs, job_id, job_status), daemon=True).start()
        break


def _flush_deferred_picture(image_id: str) -> None:
    with _lock:
        pending = _deferred_pictures.pop(image_id, None)
    if pending is not None:
        _send_deferred(pending[0], pending[2], pending[3])


def _send_deferred(msgs: list[dict[str, Any]], job_id: str | None = None, job_status: str = "done") -> None:
    with _lock:
        delivery = list(msgs)
        activity = None
        origin = _deferred_origins.pop(msgs[0].get("id"), None)
        if job_id:
            job = _jobs.get(job_id)
            if job is None:
                logger.warning("client_media: deferred picture job %s already ended", job_id)
                return
            origin = dict(job["origin"]) if job.get("origin") else origin
            if _activity_enabled():
                delivery[0] = dict(delivery[0], job=job_id)
                done_frame = _frame_for_job(job_id, job, job_status)
                if origin is None or _device_state() is None:
                    delivery.append(done_frame)
                else:
                    activity = done_frame
    sent = _deliver_image(delivery, origin)
    if activity:
        _emit_activity_locked(activity)
    with _lock:
        if not sent:
            logger.warning("client_media: deferred picture %s could not be scheduled", msgs[0].get("id"))
            # Leave the job live so the caller can end it as failed.
            failed = True
        else:
            failed = False
            _cards[msgs[0]["id"]] = {"id": msgs[0]["id"], "source": msgs[0].get("source", "generated"),
                                      "sent_at": time.time(), "decided": False}
            _prune_cards_locked(time.time())
            if job_id:
                _jobs.pop(job_id, None)
    if failed:
        if job_id:
            job_end(job_id, "failed")
        return
