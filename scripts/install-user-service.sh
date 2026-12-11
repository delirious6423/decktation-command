#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${HOME:-}" ]]; then
  echo "ERROR: HOME is not set; cannot locate ~/.config/systemd/user." >&2
  echo "Run this from a normal login shell, or set HOME to your home directory." >&2
  exit 1
fi

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/systemd/user"
APP_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/applications"

VOICE_HOST="${VOICE_HOST:-127.0.0.1}"
VOICE_PORT="${VOICE_PORT:-8765}"
if [[ "${#VOICE_PORT}" -gt 5 ]] || [[ ! "${VOICE_PORT}" =~ ^[1-9][0-9]*$ ]] || (( 10#${VOICE_PORT} > 65535 )); then
  echo "ERROR: invalid VOICE_PORT: ${VOICE_PORT} (expected a decimal port 1-65535, no leading zeros)" >&2
  exit 1
fi

# --- Validate + normalize inputs that land in generated unit files -------------------
# Environment values are interpolated into unit files; CR/LF would let a value inject
# whole new directives (ExecStartPre=, Environment=LD_PRELOAD=, ...), and "%" would be
# treated as a systemd specifier. Reject control characters outright and escape the rest.
# Resolve a validator: system python3, else the project venv interpreter; fail closed
# (host validation is a safety boundary, not optional polish).
VALIDATOR_PY=""
if command -v python3 >/dev/null 2>&1; then
  VALIDATOR_PY="python3"
elif [[ -x "${PROJECT_DIR}/.venv/bin/python" ]]; then
  VALIDATOR_PY="${PROJECT_DIR}/.venv/bin/python"
else
  echo "ERROR: python3 is required to validate VOICE_HOST; install it or run scripts/setup.sh first." >&2
  exit 1
fi

# Bracketed IPv6 literal: must parse as IPv6 with no scope/zone ID (%-forms are corrupted
# by systemd specifier expansion downstream, so reject them outright).
if [[ "${VOICE_HOST}" == \[*\] ]]; then
  inner_host="${VOICE_HOST:1:-1}"
  if ! "${VALIDATOR_PY}" -c 'import ipaddress,sys; a=ipaddress.IPv6Address(sys.argv[1]); assert a.scope_id is None' "${inner_host}" 2>/dev/null; then
    echo "ERROR: invalid VOICE_HOST (not a valid IPv6 literal, or scoped/zoned form): ${VOICE_HOST}" >&2
    exit 1
  fi
elif [[ "${VOICE_HOST}" == *:* ]]; then
  # Unbracketed colon host: must be a plain IPv6 literal too.
  if ! "${VALIDATOR_PY}" -c 'import ipaddress,sys; a=ipaddress.IPv6Address(sys.argv[1]); assert a.scope_id is None' "${VOICE_HOST}" 2>/dev/null; then
    echo "ERROR: invalid VOICE_HOST (colon hosts must be valid IPv6 literals): ${VOICE_HOST}" >&2
    exit 1
  fi
elif [[ ! "${VOICE_HOST}" =~ ^[A-Za-z0-9._\-]+$ ]]; then
  echo "ERROR: invalid VOICE_HOST: ${VOICE_HOST}" >&2
  exit 1
fi
_host_is_loopback=0
_check_host="${VOICE_HOST}"
_check_host="${_check_host#[}"
_check_host="${_check_host%]}"
if [[ "${_check_host}" =~ ^[Ll][Oo][Cc][Aa][Ll][Hh][Oo][Ss][Tt]$ ]]; then
  _host_is_loopback=1
elif "${VALIDATOR_PY}" -c 'import ipaddress,sys; sys.exit(0 if ipaddress.ip_address(sys.argv[1]).is_loopback else 1)' "${_check_host}" 2>/dev/null; then
  _host_is_loopback=1
fi
if [[ "${_host_is_loopback}" == "0" ]]; then
  echo "WARNING: VOICE_HOST=${VOICE_HOST} binds beyond loopback; the server refuses to" >&2
  echo "         start without VOICE_API_TOKEN set (it would otherwise expose" >&2
  echo "         unauthenticated transcription + model load/unload)." >&2
fi

# Normalize the bind host once: strip brackets for Environment/uvicorn --host, and
# bracketize IPv6 literals when building URLs (http://::1:8765 is invalid).
BIND_HOST="${VOICE_HOST}"
if [[ "${BIND_HOST}" == \[*\] ]]; then
  BIND_HOST="${BIND_HOST:1:-1}"
fi
if [[ "${BIND_HOST}" == *:* ]]; then
  URL_HOST="[${BIND_HOST}]"
else
  URL_HOST="${BIND_HOST}"
fi
VOICE_SERVER_URL="${VOICE_SERVER_URL:-http://${URL_HOST}:${VOICE_PORT}}"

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

# Quote a filesystem path for a systemd directive (WorkingDirectory=, ExecStart=).
systemd_quote() {
  local value="$1"
  if [[ "${value}" == *$'\n'* || "${value}" == *$'\r'* ]]; then
    echo "ERROR: path contains CR/LF: ${value@Q}" >&2
    exit 1
  fi
  value="${value//\\/\\\\}"
  value="${value//\"/\\\"}"
  value="${value//%/%%}"
  printf '"%s"' "${value}"
}

# Quote a command path for a .desktop Exec= line.
desktop_quote() {
  local value="$1"
  value="${value//\\/\\\\}"
  value="${value//\"/\\\"}"
  value="${value//%/%%}"
  printf '"%s"' "${value}"
}

# --- Compute every escaped value BEFORE writing anything -----------------------------
# A rejection here (e.g. CR/LF in a daemon env var) must not leave a fresh server unit
# beside a stale/absent daemon unit.
case "${PROJECT_DIR}" in
  *'"'*|*"'"*|*\\*)
    echo "ERROR: project path contains a quote or backslash, which systemd forbids in executable paths:" >&2
    echo "  ${PROJECT_DIR}" >&2
    echo "Move the clone to a path without those characters, then rerun." >&2
    exit 1
    ;;
esac

SERVER_URL_ENV="$(escape_env_value "${VOICE_SERVER_URL}")"
PROJECT_DIR_QUOTED="$(systemd_quote "${PROJECT_DIR}")"
# WorkingDirectory= takes a bare (unquoted) path in systemd; only specifier escaping applies.
_us_escaped="${PROJECT_DIR//%/%%}"
PROJECT_DIR_UNQUOTED="${_us_escaped}"
SERVER_BIN_QUOTED="$(systemd_quote "${PROJECT_DIR}/.venv/bin/uvicorn")"
DAEMON_PY_QUOTED="$(systemd_quote "${PROJECT_DIR}/.venv/bin/python")"
DAEMON_SCRIPT_QUOTED="$(systemd_quote "${PROJECT_DIR}/dictation_daemon.py")"
TOGGLE_SCRIPT_QUOTED="$(desktop_quote "${PROJECT_DIR}/scripts/dictate-toggle.sh")"

mkdir -p "${SERVICE_DIR}" "${APP_DIR}"

# Optional server overrides (unset by default so ~/.config/deckvox/config.toml [server] works directly).
# Forwarded when SET (even empty, so "" can override a TOML value back to off/default).
OPTIONAL_SERVER_ENV=""
for var in VOICE_LOG_LEVEL VOICE_NUM_THREADS VOICE_LAZY_LOAD VOICE_IDLE_UNLOAD_SECONDS VOICE_GAME_AUTO_UNLOAD VOICE_GAME_UNLOAD_GRACE_SECONDS VOICE_ASR_MODEL VOICE_MODELS_DIR VOICE_ENABLE_ASR VOICE_MAX_UPLOAD_MB VOICE_FFMPEG_TIMEOUT VOICE_MAX_AUDIO_SECONDS VOICE_API_TOKEN VOICE_HOTWORDS VOICE_LANGUAGE DECKVOX_CONFIG; do
  if [[ -n "${!var+x}" ]]; then
    OPTIONAL_SERVER_ENV+="Environment=${var}=$(escape_env_value "${!var}")"$'\n'
  fi
done

# Note: dictation settings are loaded from ~/.config/deckvox/config.toml (with built-in defaults)
# unless explicitly exported when running this installer, so user TOML settings are never shadowed.
OPTIONAL_ENV=""
for var in DICTATION_LOG_LEVEL DECKVOX_CONFIG VOICE_API_TOKEN VOICE_MODELS_DIR DICTATION_BUTTON DICTATION_CANCEL_BUTTON DICTATION_PRELOAD_BUTTON DICTATION_MODE DICTATION_HYBRID_HOLD_SEC DICTATION_WARM_MIC DICTATION_IDLE_MIC_CLOSE DICTATION_AUTO_STOP_SILENCE DICTATION_DEAD_MIC_WARN_SEC DICTATION_HUD DICTATION_HUD_POSITION DICTATION_HUD_IDLE_CLOSE DICTATION_HUD_COMMIT_HOLD DICTATION_LIVE_PREVIEW DICTATION_VOICE_COMMANDS DICTATION_CHINESE_VARIANT DICTATION_HAPTICS DICTATION_HISTORY_SIZE DICTATION_MIN_SILENCE DICTATION_MIN_SPEECH DICTATION_VAD_THRESHOLD DICTATION_MIN_SEGMENT_SEC DICTATION_PREROLL_FRAMES DICTATION_SEGMENT_PAD_MS DICTATION_LANGUAGE DICTATION_STITCH_SEGMENTS DICTATION_STITCH_MERGE_WAIT DICTATION_STITCH_SHORT_MAX_SEC DICTATION_STITCH_SHORT_WAIT DICTATION_STITCH_MAX_GAP DICTATION_STITCH_MAX_DURATION DICTATION_STITCH_PUNCTUATION DICTATION_STITCH_SENTENCE_PAUSE DICTATION_STITCH_LOWERCASE DICTATION_DEBUG_DUMP_DIR DICTATION_PASTE_SHORTCUT DICTATION_PASTE_SHIFT DICTATION_VAD_MODEL DICTATION_PREVIEW_MODEL DICTATION_PREVIEW_THREADS DICTATION_RESTORE_CLIPBOARD DICTATION_CHIMES DICTATION_NOTIFY; do
  if [[ -n "${!var+x}" ]]; then
    OPTIONAL_ENV+="Environment=${var}=$(escape_env_value "${!var}")"$'\n'
  fi
done

# --- Generate to temp files, then move into place only on full success ---------------
SERVER_TMP="${SERVICE_DIR}/.deckvox-server.service.tmp"
DAEMON_TMP="${SERVICE_DIR}/.deckvox-daemon.service.tmp"
DESKTOP_TMP="${APP_DIR}/.deckvox-toggle.desktop.tmp"
trap 'rm -f "${SERVER_TMP}" "${DAEMON_TMP}" "${DESKTOP_TMP}"' EXIT

cat > "${SERVER_TMP}" <<EOF
[Unit]
Description=Deckvox Local ASR Server (Qwen3-ASR-0.6B INT8, Low-RAM Lazy/Idle Unload)
After=network.target pipewire.service plasma-workspace.target
BindsTo=plasma-workspace.target

[Service]
Type=simple
WorkingDirectory=${PROJECT_DIR_UNQUOTED}
Environment="VOICE_HOST=${BIND_HOST}"
Environment="VOICE_PORT=${VOICE_PORT}"
Environment=MALLOC_ARENA_MAX=2
${OPTIONAL_SERVER_ENV}ExecStart=${SERVER_BIN_QUOTED} voice_server:app --host \${VOICE_HOST} --port \${VOICE_PORT} --no-access-log
Restart=on-failure
RestartSec=3

[Install]
WantedBy=plasma-workspace.target
EOF

cat > "${DAEMON_TMP}" <<EOF
[Unit]
Description=Deckvox Continuous Voice Dictation & Commands (Hardware Trigger + Silero VAD)
After=deckvox-server.service graphical-session.target pipewire.service plasma-workspace.target
BindsTo=plasma-workspace.target
Wants=deckvox-server.service

[Service]
Type=simple
WorkingDirectory=${PROJECT_DIR_UNQUOTED}
Environment=VOICE_SERVER_URL=${SERVER_URL_ENV}
Environment=MALLOC_ARENA_MAX=2
${OPTIONAL_ENV}ExecStart=${DAEMON_PY_QUOTED} ${DAEMON_SCRIPT_QUOTED}
Restart=on-failure
RestartSec=3

[Install]
WantedBy=plasma-workspace.target
EOF

cat > "${DESKTOP_TMP}" <<EOF
[Desktop Entry]
Name=Toggle Deckvox
GenericName=Voice Dictation & Commands Trigger
Comment=Toggle Deckvox continuous dictation ON/OFF
Exec=${TOGGLE_SCRIPT_QUOTED}
Icon=audio-input-microphone
Terminal=false
Type=Application
Categories=Utility;Audio;
Keywords=dictation;voice;mic;asr;speech;command;deckvox;
EOF

for dest in "${SERVICE_DIR}/deckvox-server.service" "${SERVICE_DIR}/deckvox-daemon.service" "${APP_DIR}/deckvox-toggle.desktop"; do
  if [[ -d "${dest}" ]]; then
    echo "ERROR: destination exists as a directory, refusing to install over it: ${dest}" >&2
    exit 1
  fi
done

mv -f "${SERVER_TMP}" "${SERVICE_DIR}/deckvox-server.service"
mv -f "${DAEMON_TMP}" "${SERVICE_DIR}/deckvox-daemon.service"
mv -f "${DESKTOP_TMP}" "${APP_DIR}/deckvox-toggle.desktop"
trap - EXIT

echo "Installed user systemd units and desktop toggle launcher:"
echo "  ${SERVICE_DIR}/deckvox-server.service"
echo "  ${SERVICE_DIR}/deckvox-daemon.service"
echo "  ${APP_DIR}/deckvox-toggle.desktop"
