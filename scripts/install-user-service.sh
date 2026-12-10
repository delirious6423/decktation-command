#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/systemd/user"
APP_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/applications"

VOICE_HOST="${VOICE_HOST:-127.0.0.1}"
VOICE_PORT="${VOICE_PORT:-8765}"
VOICE_SERVER_URL="${VOICE_SERVER_URL:-http://${VOICE_HOST}:${VOICE_PORT}}"

# --- Validate inputs that land verbatim in generated systemd units -------------------
# Environment values are interpolated into unit files; CR/LF would let a value inject
# whole new directives (ExecStartPre=, Environment=LD_PRELOAD=, ...), and "%" would be
# treated as a systemd specifier. Reject control characters outright and escape the rest.
if [[ "${VOICE_HOST}" != "[::1]" && ! "${VOICE_HOST}" =~ ^[A-Za-z0-9._:\-]+$ ]]; then
  echo "ERROR: invalid VOICE_HOST: ${VOICE_HOST}" >&2
  exit 1
fi
if [[ ! "${VOICE_PORT}" =~ ^[0-9]+$ ]] || (( VOICE_PORT < 1 || VOICE_PORT > 65535 )); then
  echo "ERROR: invalid VOICE_PORT: ${VOICE_PORT}" >&2
  exit 1
fi
case "${VOICE_HOST}" in
  127.0.0.1|localhost|::1|"[::1]") ;;
  *)
    echo "WARNING: VOICE_HOST=${VOICE_HOST} binds beyond loopback; the server refuses to" >&2
    echo "         start without VOICE_API_TOKEN set (it would otherwise expose" >&2
    echo "         unauthenticated transcription + model load/unload)." >&2
    ;;
esac

escape_env_value() {
  local value="$1"
  if [[ "${value}" == *$'\n'* || "${value}" == *$'\r'* ]]; then
    echo "ERROR: environment value contains CR/LF and cannot be written to a unit file: ${value@Q}" >&2
    exit 1
  fi
  value="${value//\\/\\\\}"
  value="${value//\"/\\\"}"
  value="${value//%/%%}"
  printf '"%s"' "${value}"
}

mkdir -p "${SERVICE_DIR}" "${APP_DIR}"

# Optional server overrides (unset by default so ~/.config/deckvox/config.toml [server] works directly)
OPTIONAL_SERVER_ENV=""
for var in VOICE_NUM_THREADS VOICE_LAZY_LOAD VOICE_IDLE_UNLOAD_SECONDS VOICE_GAME_AUTO_UNLOAD VOICE_GAME_UNLOAD_GRACE_SECONDS VOICE_ASR_MODEL VOICE_MODELS_DIR VOICE_ENABLE_ASR VOICE_MAX_UPLOAD_MB VOICE_FFMPEG_TIMEOUT VOICE_MAX_AUDIO_SECONDS VOICE_API_TOKEN VOICE_HOTWORDS VOICE_LANGUAGE; do
  if [[ -n "${!var:-}" ]]; then
    OPTIONAL_SERVER_ENV+="Environment=${var}=$(escape_env_value "${!var}")"$'\n'
  fi
done

cat > "${SERVICE_DIR}/deckvox-server.service" <<EOF
[Unit]
Description=Deckvox Local ASR Server (Qwen3-ASR-0.6B INT8, Low-RAM Lazy/Idle Unload)
After=network.target pipewire.service

[Service]
Type=simple
WorkingDirectory=${PROJECT_DIR}
Environment="VOICE_HOST=${VOICE_HOST}"
Environment="VOICE_PORT=${VOICE_PORT}"
Environment=MALLOC_ARENA_MAX=2
${OPTIONAL_SERVER_ENV}ExecStart="${PROJECT_DIR}/.venv/bin/uvicorn" voice_server:app --host \${VOICE_HOST} --port \${VOICE_PORT} --no-access-log
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
EOF

# Note: dictation settings are loaded from ~/.config/deckvox/config.toml (with built-in defaults)
# unless explicitly exported when running this installer, so user TOML settings are never shadowed.
OPTIONAL_ENV=""
for var in DICTATION_BUTTON DICTATION_CANCEL_BUTTON DICTATION_PRELOAD_BUTTON DICTATION_MODE DICTATION_HYBRID_HOLD_SEC DICTATION_WARM_MIC DICTATION_IDLE_MIC_CLOSE DICTATION_AUTO_STOP_SILENCE DICTATION_DEAD_MIC_WARN_SEC DICTATION_HUD DICTATION_HUD_POSITION DICTATION_HUD_IDLE_CLOSE DICTATION_HUD_COMMIT_HOLD DICTATION_LIVE_PREVIEW DICTATION_VOICE_COMMANDS DICTATION_CHINESE_VARIANT DICTATION_HAPTICS DICTATION_HISTORY_SIZE DICTATION_MIN_SILENCE DICTATION_MIN_SPEECH DICTATION_VAD_THRESHOLD DICTATION_MIN_SEGMENT_SEC DICTATION_PREROLL_FRAMES DICTATION_SEGMENT_PAD_MS DICTATION_LANGUAGE DICTATION_STITCH_SEGMENTS DICTATION_STITCH_MERGE_WAIT DICTATION_STITCH_SHORT_MAX_SEC DICTATION_STITCH_SHORT_WAIT DICTATION_STITCH_MAX_GAP DICTATION_STITCH_MAX_DURATION DICTATION_STITCH_PUNCTUATION DICTATION_STITCH_SENTENCE_PAUSE DICTATION_STITCH_LOWERCASE DICTATION_DEBUG_DUMP_DIR DICTATION_PASTE_SHORTCUT DICTATION_PASTE_SHIFT DICTATION_VAD_MODEL DICTATION_PREVIEW_MODEL DICTATION_PREVIEW_THREADS DICTATION_RESTORE_CLIPBOARD DICTATION_CHIMES DICTATION_NOTIFY; do
  if [[ -n "${!var:-}" ]]; then
    OPTIONAL_ENV+="Environment=${var}=$(escape_env_value "${!var}")"$'\n'
  fi
done

cat > "${SERVICE_DIR}/deckvox-daemon.service" <<EOF
[Unit]
Description=Deckvox Continuous Voice Dictation & Commands (Hardware Trigger + Silero VAD)
After=deckvox-server.service graphical-session.target pipewire.service
Wants=deckvox-server.service

[Service]
Type=simple
WorkingDirectory=${PROJECT_DIR}
Environment="VOICE_SERVER_URL=${VOICE_SERVER_URL}"
Environment=MALLOC_ARENA_MAX=2
${OPTIONAL_ENV}ExecStart="${PROJECT_DIR}/.venv/bin/python" "${PROJECT_DIR}/dictation_daemon.py"
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
EOF

cat > "${APP_DIR}/deckvox-toggle.desktop" <<EOF
[Desktop Entry]
Name=Toggle Deckvox
GenericName=Voice Dictation & Commands Trigger
Comment=Toggle Deckvox local continuous voice dictation ON/OFF
Exec="${PROJECT_DIR}/scripts/dictate-toggle.sh"
Icon=audio-input-microphone
Terminal=false
Type=Application
Categories=Utility;Audio;
Keywords=dictation;voice;mic;asr;speech;command;deckvox;
EOF

echo "Installed user systemd units and desktop toggle launcher:"
echo "  ${SERVICE_DIR}/deckvox-server.service"
echo "  ${SERVICE_DIR}/deckvox-daemon.service"
echo "  ${APP_DIR}/deckvox-toggle.desktop"
