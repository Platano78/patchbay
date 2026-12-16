#!/usr/bin/env bash
# Re-apply the persona/brain-selector patch pack after a package reinstall.
# Copies the modified $PKG files + brain_control.py into whatever venv the
# speech_to_speech package currently lives in. brains.json and webclient/
# live outside the package and are untouched by reinstalls, so they are not
# copied here. Idempotent: safe to re-run over an already-patched tree.
#
# Since #8 (2026-07-03), the live install is an editable install from
# github.com/huggingface/speech-to-speech main
# ($INSTALL_DIR (default $HOME/speech-to-speech-main), venv at .venv there); $PKG resolves
# straight to the repo's src/speech_to_speech, so a pip reinstall of deps
# does not wipe these edits — only `git checkout` of the repo files would.
#
# Because that resolution lands on the LIVE source tree, a plain run deploys —
# there is no separate staging step. Use --dry-run to see what would be
# written first, and --dest to write somewhere other than the live install.
set -euo pipefail

USAGE="Usage: apply.sh [-n|--dry-run] [--dest DIR]   (DIR also settable as \$DEST)"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_DIR="${INSTALL_DIR:-$HOME/speech-to-speech-main}"
DEST="${DEST:-}"
DRY_RUN=0

while [ $# -gt 0 ]; do
  case "$1" in
    -n|--dry-run) DRY_RUN=1; shift ;;
    --dest)
      [ $# -ge 2 ] || { echo "--dest requires a directory argument" >&2; exit 2; }
      DEST="$2"; shift 2 ;;
    --dest=*) DEST="${1#*=}"; shift ;;
    -h|--help) echo "$USAGE"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; echo "$USAGE" >&2; exit 2 ;;
  esac
done

# src (relative to SCRIPT_DIR) | dst (relative to PKG)
FILES=(
  "agent_names.py|agent_names.py"
  "capabilities.py|capabilities.py"
  "brain_control.py|brain_control.py"
  "memory_store.py|memory_store.py"
  "memory_extract.py|memory_extract.py"
  "brain_discovery.py|brain_discovery.py"
  "brain_lanes.py|brain_lanes.py"
  "voice_clone.py|voice_clone.py"
  "tts_capabilities.py|tts_capabilities.py"
  "voice_design.py|voice_design.py"
  "client_hello.py|client_hello.py"
  "speaker_tags.py|speaker_tags.py"
  "device_persona.py|device_persona.py"
  "websocket_streamer.py|connections/websocket_streamer.py"
  "s2s_pipeline.py|s2s_pipeline.py"
  "lm_output_processor.py|LLM/lm_output_processor.py"
  "voice_tools.py|voice_tools.py"
  "turn_stats.py|turn_stats.py"
  "parrot_lane.py|parrot_lane.py"
  "hermes_cockpit.py|hermes_cockpit.py"
  "wakeword_gate.py|wakeword_gate.py"
  "echo_gate.py|echo_gate.py"
  "think_filter.py|think_filter.py"
  "voice_rules.py|voice_rules.py"
  "promise_guard.py|promise_guard.py"
  "voice_affect.py|voice_affect.py"
  "phone_context.py|phone_context.py"
  "calendar_ics.py|calendar_ics.py"
  "places.py|places.py"
  "line_bank.py|line_bank.py"
  "places_schedule.py|places_schedule.py"
  "turn_intents.py|turn_intents.py"
  "client_status.py|client_status.py"
  "client_media.py|client_media.py"
  "reminders.py|reminders.py"
  "glance_cards.py|glance_cards.py"
  "transcript_buffer.py|transcript_buffer.py"
  "backchannel.py|backchannel.py"
  "floor_state.py|floor_state.py"
  "tyger_floor.py|tyger_floor.py"
  "vocab_snap.py|vocab_snap.py"
  "turn_classifier.py|turn_classifier.py"
  "filler_clips.py|filler_clips.py"
  "vad_handler.py|VAD/vad_handler.py"
  "chat_completions_language_model.py|LLM/chat_completions_language_model.py"
  "remote_speech_tts_handler.py|TTS/remote_speech_tts_handler.py"
  "remote_speech_tts_arguments.py|arguments_classes/remote_speech_tts_arguments.py"
  "remote_transcription_stt_handler.py|STT/remote_transcription_stt_handler.py"
  "remote_transcription_stt_arguments.py|arguments_classes/remote_transcription_stt_arguments.py"
  "module_arguments.py|arguments_classes/module_arguments.py"
)

if [ -n "$DEST" ]; then
  PKG="$DEST"
  ORIGIN="--dest override"
else
  PKG="$("$INSTALL_DIR/.venv/bin/python3" -c 'import speech_to_speech, os; print(os.path.dirname(speech_to_speech.__file__))')"
  ORIGIN="live install, resolved via $INSTALL_DIR/.venv"
fi

if [ -z "$PKG" ] || [ ! -d "$PKG" ]; then
  echo "Could not locate speech_to_speech package directory: ${PKG:-<empty>}" >&2
  exit 1
fi

# Pre-flight every source file and destination directory BEFORE copying
# anything. Without this a missing file aborts mid-list under `set -e`, leaving
# the tree half-applied with no error until the service next restarts. It also
# keeps --dry-run honest: a preview promising 16 files must not be followed by
# a run that delivers 9.
problems=0
for entry in "${FILES[@]}"; do
  [ -f "$SCRIPT_DIR/${entry%%|*}" ] || {
    echo "missing source file: $SCRIPT_DIR/${entry%%|*}" >&2; problems=$((problems + 1)); }
  dst_dir="$(dirname "$PKG/${entry#*|}")"
  [ -d "$dst_dir" ] || {
    echo "missing destination directory: $dst_dir" >&2; problems=$((problems + 1)); }
done
[ "$problems" -eq 0 ] || {
  echo "Aborting: $problems problem(s) found, nothing was copied." >&2; exit 1; }

[ "$DRY_RUN" -eq 1 ] && echo "DRY RUN — nothing will be written."
echo "Destination: $PKG"
echo "  ($ORIGIN)"

# Back up every file we are about to overwrite, BEFORE overwriting any of them.
# The deploy runbook has always said "backup FIRST", but that was a manual step
# nobody automated -- a deploy on 2026-09-04 found the newest tar was ten days
# stale, i.e. the safety net named in the docs did not exist. Only files that
# already exist are saved; a `new` file has no prior version to restore. A
# failed backup ABORTS rather than warning, because proceeding anyway would
# silently recreate exactly the gap this closes.
if [ "$DRY_RUN" -eq 0 ]; then
  backup_tar="/tmp/pipeline-backup-$(date -u +%Y%m%d-%H%M%S).tar.gz"
  backup_files=()
  for entry in "${FILES[@]}"; do
    rel="${entry#*|}"
    [ -f "$PKG/$rel" ] && backup_files+=("$rel")
  done
  if [ "${#backup_files[@]}" -gt 0 ]; then
    tar czf "$backup_tar" -C "$PKG" "${backup_files[@]}" || {
      echo "Aborting: backup to $backup_tar failed, nothing was copied." >&2
      exit 1; }
    echo "Backup: $backup_tar (${#backup_files[@]} file(s))"
    echo "  restore with: tar xzf $backup_tar -C $PKG"
  else
    echo "Backup: none needed — no existing destination files (first install)."
  fi
fi

for entry in "${FILES[@]}"; do
  src="$SCRIPT_DIR/${entry%%|*}"
  dst="$PKG/${entry#*|}"
  if [ ! -f "$dst" ]; then
    status="new"
  elif cmp -s "$src" "$dst"; then
    status="unchanged"
  else
    status="OVERWRITE"
  fi

  if [ "$DRY_RUN" -eq 1 ]; then
    printf '  %-10s %s\n' "$status" "${entry#*|}"
  else
    cp "$src" "$dst"
  fi
done

# Record which source revision this install came from, so a box running a mix
# of versions is traceable. `-dirty` = uncommitted changes under patches/;
# "unknown" = not a git checkout (e.g. an exported tarball). Not part of FILES:
# it is generated, and --dry-run never reports it as pending work.
patch_version="unknown"
if rev="$(git -C "$SCRIPT_DIR" rev-parse --short HEAD 2>/dev/null)" && [ -n "$rev" ]; then
  patch_version="$rev"
  if [ -n "$(git -C "$SCRIPT_DIR" status --porcelain -- . 2>/dev/null)" ]; then
    patch_version="$rev-dirty"
  fi
fi
echo "Patch version: $patch_version"

if [ "$DRY_RUN" -eq 1 ]; then
  echo "Re-run without --dry-run to apply."
else
  printf '%s\n' "$patch_version" > "$PKG/PATCH_VERSION"
  echo "Patches applied."
fi
