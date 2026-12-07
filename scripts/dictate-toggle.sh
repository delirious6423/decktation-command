#!/usr/bin/env bash
set -euo pipefail

# Toggle Deckvox continuous dictation on/off via user systemd or private runtime PID file.
PID_FILE="${XDG_RUNTIME_DIR:-}/deckvox/dictation.pid"

if command -v systemctl >/dev/null 2>&1 && systemctl --user is-active --quiet deckvox-daemon.service; then
  systemctl --user kill --kill-who=main -s SIGUSR1 deckvox-daemon.service
  exit 0
fi

if [[ -n "${XDG_RUNTIME_DIR:-}" && -f "${PID_FILE}" ]]; then
  pid="$(tr -cd '0-9' < "${PID_FILE}")"
  if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
    kill -USR1 "${pid}"
    exit 0
  fi
fi

if command -v notify-send >/dev/null 2>&1; then
  notify-send -a "Deckvox" -- \
    "Deckvox is not running" \
    "Start with: systemctl --user start deckvox-daemon.service"
fi
echo "Deckvox daemon is not running." >&2
exit 1
