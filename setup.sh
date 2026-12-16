#!/usr/bin/env bash
# Installs the huggingface/speech-to-speech framework pinned at the commit
# Patchbay's patch pack (patches/) was built against, creates its venv,
# and applies the patch pack on top.
#
# NOTE: patches/apply.sh locates the target package by importing
# speech_to_speech from "$INSTALL_DIR/.venv" — it reads the same INSTALL_DIR
# env var this script does, so overriding INSTALL_DIR here needs no edit to
# apply.sh. (To write the pack somewhere other than the resolved install
# entirely, pass `apply.sh --dest DIR`; `--dry-run` previews without writing.)
#
# Because the install below is editable, that import resolves to the live
# src/speech_to_speech tree — so apply.sh deploys straight into the running
# install. That is intended here, but see patches/README.md before running it
# by hand against a production box.
set -euo pipefail

REPO_URL="https://github.com/huggingface/speech-to-speech.git"
REPO_SHA="1e63f7e9343e491809d0d60e64f7ea551dbe845a"
INSTALL_DIR="${INSTALL_DIR:-$HOME/speech-to-speech-main}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CHECK_MODE=0
for arg in "$@"; do
  case "$arg" in
    --check) CHECK_MODE=1 ;;
    *) echo "unknown argument: $arg" >&2; echo "Usage: setup.sh [--check]" >&2; exit 2 ;;
  esac
done

# --check verifies an existing install/apply without installing or writing
# anything (safe to run any number of times, including in CI or by an agent
# looping on its output). Prints one "CHECK <name>: PASS|FAIL <reason>" line
# per check; required checks (venv, package-import, patches-applied) must all
# PASS for exit 0, optional checks (playwright) never affect the exit code.
run_checks() {
  local overall=0

  if [ -x "$INSTALL_DIR/.venv/bin/python3" ]; then
    echo "CHECK venv: PASS venv found at $INSTALL_DIR/.venv"
  else
    echo "CHECK venv: FAIL no venv at $INSTALL_DIR/.venv (run ./setup.sh first, or set INSTALL_DIR to where it lives)"
    overall=1
  fi

  # Import the patched entry points themselves, not just the bare package --
  # `import speech_to_speech` alone only exercises upstream's own __init__.py
  # and would PASS even if a patch module's cross-import were unshippable
  # (see patches/test_apply_pack.py for the incident this replays). Picked
  # for being genuine entry points that are also cheap: brain_control (the
  # agent lane) and websocket_streamer (the cockpit transport) together pull
  # in most of the patch pack. s2s_pipeline was tried and rejected here --
  # it drags in torch/transformers and triggers an nltk data check, ~3.4s
  # and network-shaped versus ~1.5s and offline for these two.
  if [ -x "$INSTALL_DIR/.venv/bin/python3" ] \
     && "$INSTALL_DIR/.venv/bin/python3" -c "import speech_to_speech.brain_control, speech_to_speech.connections.websocket_streamer" >/dev/null 2>&1; then
    echo "CHECK package-import: PASS speech_to_speech's patched entry points import cleanly from the venv"
  else
    echo "CHECK package-import: FAIL speech_to_speech.brain_control / connections.websocket_streamer did not import (venv missing, editable install incomplete, or a patch module's cross-import is unshippable -- run: bash patches/apply.sh)"
    overall=1
  fi

  local dry_out
  if dry_out="$(bash "$SCRIPT_DIR/patches/apply.sh" --dry-run 2>&1)"; then
    if echo "$dry_out" | grep -qE '^[[:space:]]+(new|OVERWRITE)[[:space:]]'; then
      echo "CHECK patches-applied: FAIL patch pack is not fully/cleanly applied (run: bash patches/apply.sh)"
      overall=1
    else
      echo "CHECK patches-applied: PASS all patch files present and unchanged (idempotent re-run confirmed)"
    fi
  else
    # Last line only: when speech_to_speech isn't importable apply.sh dies
    # with a whole Python traceback, and the line that names the problem is
    # the final one.
    echo "CHECK patches-applied: FAIL patches/apply.sh --dry-run errored: $(printf '%s\n' "$dry_out" | tail -n 1) (run ./setup.sh first, or set INSTALL_DIR to where it lives)"
    overall=1
  fi

  # The test suite runs in the framework venv, not the system python3: on
  # PEP-668 distros system python can't pip-install at all, and it lacks the
  # patch pack's own deps (httpx, numpy, openai, pydantic) -- probe the
  # interpreter the tests actually use.
  if [ -x "$INSTALL_DIR/.venv/bin/python3" ] && "$INSTALL_DIR/.venv/bin/python3" -c "import playwright.sync_api" >/dev/null 2>&1; then
    echo "CHECK playwright (optional): PASS installed in the venv ($INSTALL_DIR/.venv) — webclient browser tests will run"
  else
    echo "CHECK playwright (optional): FAIL not installed in the venv ($INSTALL_DIR/.venv, where the tests run) — webclient browser tests will skip, rest of the suite still runs"
  fi

  return "$overall"
}

if [ "$CHECK_MODE" -eq 1 ]; then
  run_checks
  exit $?
fi

if [ -d "$INSTALL_DIR" ]; then
  echo "INSTALL_DIR already exists: $INSTALL_DIR" >&2
  echo "Remove it or set INSTALL_DIR to a fresh path, then re-run." >&2
  exit 1
fi

# Preflight, before anything is created: a clone followed by a failed venv
# step leaves INSTALL_DIR behind, and the re-run then refuses to touch it.
if ! command -v git >/dev/null 2>&1; then
  echo "git is not installed. On Debian/Ubuntu: sudo apt install git   then re-run ./setup.sh" >&2
  exit 1
fi
if ! python3 -c 'import venv, ensurepip' >/dev/null 2>&1; then
  echo "python3 cannot create virtual environments on this system (the venv module is missing). On Debian/Ubuntu: sudo apt install python3-venv   then re-run ./setup.sh" >&2
  exit 1
fi

echo "Cloning $REPO_URL @ $REPO_SHA into $INSTALL_DIR"
git clone "$REPO_URL" "$INSTALL_DIR"
git -C "$INSTALL_DIR" checkout "$REPO_SHA"

echo "Creating venv at $INSTALL_DIR/.venv"
python3 -m venv "$INSTALL_DIR/.venv"

echo "Installing speech-to-speech (editable) + extras"
"$INSTALL_DIR/.venv/bin/pip" install --upgrade pip

# Install CPU-only torch/torchaudio first so the framework's dependency
# resolve below (which only pins torch>=2.4.0 on Linux) sees them already
# satisfied, instead of pulling the default CUDA build (~5GB of nvidia-*-cu13
# + triton). GPU users: swap in a CUDA build post-install if you want one.
echo "Installing CPU-only torch/torchaudio (default install has no GPU requirement)"
"$INSTALL_DIR/.venv/bin/pip" install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# kokoro (an optional TTS) caps Requires-Python below 3.13, so on a newer
# Python its extra fails the whole install.
VENV_PY_VERSION="$("$INSTALL_DIR/.venv/bin/python3" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if "$INSTALL_DIR/.venv/bin/python3" -c 'import sys; sys.exit(0 if sys.version_info < (3, 13) else 1)'; then
  "$INSTALL_DIR/.venv/bin/pip" install -e "$INSTALL_DIR[kokoro]"
else
  echo "Skipping the optional kokoro TTS extra: it does not support Python $VENV_PY_VERSION yet (pocket, the default TTS, is unaffected)."
fi
"$INSTALL_DIR/.venv/bin/pip" install -e "$INSTALL_DIR[pocket,websocket]"
# Optional read-only calendar tool (docs/calendar.md). If these fail to import, the tool stays off.
"$INSTALL_DIR/.venv/bin/pip" install icalendar recurring-ical-events

echo "Applying cockpit patch pack"
bash "$SCRIPT_DIR/patches/apply.sh"

if [ ! -f "$SCRIPT_DIR/brains.json" ]; then
  echo "No brains.json found — copying brains.json.example (edit it before starting the service)"
  cp "$SCRIPT_DIR/brains.json.example" "$SCRIPT_DIR/brains.json"
fi

# Advisory only, never fatal: brain_discovery.py is standalone (stdlib +
# httpx, no speech_to_speech import of its own — see its module docstring),
# so it can run even though the pipeline hasn't started yet. Tells a
# first-time installer what's actually on their box instead of leaving them
# to guess from the generic example. Loopback-only probe, see README's
# "Finding your local model server".
echo
echo "Checking for a local model server already running (loopback only)..."
"$INSTALL_DIR/.venv/bin/python3" "$SCRIPT_DIR/patches/brain_discovery.py" || true

cat <<EOF

Setup complete.

Next steps:
  1. Edit $SCRIPT_DIR/brains.json with your LLM endpoint(s).
  2. Start the pipeline (SETUP.md step 4 has the full walkthrough), e.g.:
       BRAINS_JSON=$SCRIPT_DIR/brains.json $INSTALL_DIR/.venv/bin/speech-to-speech \\
         --mode websocket --ws_host 127.0.0.1 --ws_port 8765 \\
         --stt parakeet-tdt --parakeet_tdt_device cpu \\
         --tts pocket --pocket_tts_voice jean --pocket_tts_device cpu \\
         --llm_backend chat-completions \\
         --responses_api_base_url http://localhost:11434/v1 \\
         --responses_api_api_key dummy \\
         --model_name <your-model-name> \\
         --responses_api_stream
  3. Serve the cockpit, then open http://localhost:8770 on this machine:
       python3 $SCRIPT_DIR/webclient/serve.py --port 8770
     (Both bind this machine only. For a phone or another computer, read
     "Who can connect" in README.md first.)

Verify the install any time with: $SCRIPT_DIR/setup.sh --check
EOF

echo "SETUP OK"
