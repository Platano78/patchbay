from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RemoteSpeechTTSHandlerArguments:
    """CLI/JSON args for the `remote-speech` TTS backend.

    Named by protocol, not by any specific server: `remote-speech` talks to any
    server implementing OpenAI's `/v1/audio/speech` API. Strictly opt-in --
    `remote_speech_base_url` unset means the backend is unavailable and `pocket`
    (the shipped default) is unaffected. When primary, pocket is the automatic,
    never-silent fallback: by default it is NOT constructed until the first
    failover (`remote_speech_fallback_preload=False`), accepting a cold start on
    that one utterance so its weights are never loaded on the pipeline host in
    the common case; set `remote_speech_fallback_preload` to construct it warm
    at startup instead (see `TTS/remote_speech_tts_handler.py`).
    """

    remote_speech_base_url: Optional[str] = field(
        default=None,
        metadata={
            "help": "Base URL of an OpenAI-compatible /v1/audio/speech server, e.g. "
            "'http://host:port'. Unset (the default) disables this backend entirely."
        },
    )
    remote_speech_fallback_preload: bool = field(
        default=False,
        metadata={
            "help": "If true, construct and setup() the pocket fallback at startup so it is warm "
            "before the first utterance (higher RAM, no cold-start on first failover). Default "
            "false: pocket is not constructed at all until the first failover, accepting a cold "
            "start on that one utterance in exchange for not loading pocket's weights on the "
            "pipeline host in the common case where the remote never fails. A cheap boot-time "
            "check (no weights loaded) still validates the fallback is constructible either way."
        },
    )
    remote_speech_model: str = field(
        default="tts-1",
        metadata={"help": "The `model` field sent in the /v1/audio/speech request body."},
    )
    remote_speech_voice: Optional[str] = field(
        default=None,
        metadata={"help": "Optional `voice` field, passed through to the server verbatim."},
    )
    remote_speech_instructions: str = field(
        default="",
        metadata={
            "help": "The `instructions` field, passed through to the server verbatim -- the "
            "expression/prosody handle. Sets the startup value; live-settable afterwards via "
            "config_set {speech_style: ...} (see brain_control.py). "
            "Empty by default: nothing is sent unless you set one, and an empty/whitespace "
            "value means the field is OMITTED from the request rather than sent blank -- a "
            "backend that declares accepts_instructions: false (probed at runtime, see "
            "tts_capabilities.py) never receives it even if you do set one. See "
            "docs/plans/tts-capability-seam_spec.md (maintainer notes, not in the public export) "
            "for the wire facts this is built on."
        },
    )
    remote_speech_sample_rate: int = field(
        default=16000,
        metadata={
            "help": "Output sample rate in Hz to match the pipeline's audio output. The remote "
            "server's 24kHz PCM response is resampled to this rate."
        },
    )
    remote_speech_source_sample_rate: int = field(
        default=24000,
        metadata={
            "help": "Sample rate in Hz of the s16le mono PCM the SERVER returns (24000 per the "
            "OpenAI pcm contract; some servers return e.g. 48000). Resampled to "
            "remote_speech_sample_rate."
        },
    )
    remote_speech_stream_format: str = field(
        default="",
        metadata={
            "help": "Optional `stream_format` field, sent in the request body, whitespace trimmed (some servers "
            "only stream incrementally when it is set, e.g. 'audio'). Empty (the default): omitted."
        },
    )
    remote_speech_runon_chars_per_s: float = field(
        default=0.0,
        metadata={
            "help": "Run-on guard, off at 0. When > 0, an utterance whose received audio exceeds "
            "2 + len(text)/this seconds is cut off where it stands once audio has started (one warning; no pocket "
            "fallback, since the start was already spoken, and not counted as a failure)."
        },
    )
    remote_speech_style_channel: str = field(
        default="instructions",
        metadata={
            "help": "How the per-turn delivery style reaches the server: 'instructions' (the default: the "
            "OpenAI `instructions` field) or 'prefix' (a parenthesised description at the start of the "
            "input text, e.g. '(warm, slow)Hello.'; for servers whose style control lives in the text, "
            "such as VoxCPM2 on audio.cpp, which ignores `instructions`). Anything else is a startup error."
        },
    )
    remote_speech_extra_body: str = field(
        default="",
        metadata={
            "help": "A JSON object merged verbatim into every request body, e.g. "
            "'{\"options\": {\"guidance_scale\": 3.0}}'. Keys model, input, voice, response_format, "
            "stream_format and instructions are refused (other flags own them). Empty (the default): nothing added."
        },
    )
    remote_speech_blocksize: int = field(
        default=512,
        metadata={"help": "Size of audio blocks to yield for streaming. Default is 512."},
    )
    remote_speech_connect_timeout_s: float = field(
        default=1.0,
        metadata={
            "help": "Connect timeout in seconds, kept short and separate from the read timeout so "
            "a stopped remote (ECONNREFUSED) fails fast instead of hanging."
        },
    )
    remote_speech_read_timeout_s: float = field(
        default=10.0,
        metadata={"help": "Per-read (inter-chunk) timeout in seconds."},
    )
    remote_speech_max_duration_s: float = field(
        default=0.0,
        metadata={
            "help": "Deprecated and ignored: there is no total-duration cap any more, so a stream of any "
            "length plays to the end. Setting it only logs a warning. Streams are ended by a stall instead "
            "(--remote_speech_read_timeout_s of silence, or --remote_speech_stall_lag_s behind real time)."
        },
    )
    remote_speech_stall_lag_s: float = field(
        default=10.0,
        metadata={
            "help": "A trickle defeats the read timeout (it resets on every byte), so the stream also ends "
            "when its audio falls this many seconds behind real time, measured from the first audio. A "
            "healthy stream runs at or above real time and never trips it, however long the text. Once "
            "audio has played the chunk just ends (no pocket replay in another voice); before any audio "
            "it fails over to pocket. 0 disables."
        },
    )
    remote_speech_failure_threshold: int = field(
        default=3,
        metadata={
            "help": "Consecutive remote failures before the circuit breaker opens: further "
            "utterances are served by pocket directly (no remote attempt) until the cooldown ends."
        },
    )
    remote_speech_cooldown_s: float = field(
        default=30.0,
        metadata={"help": "Seconds the circuit breaker stays open before re-probing the remote via GET /health."},
    )
