#!/usr/bin/env bash
set -euo pipefail

# Toggle Deckvox continuous dictation on/off via user systemd or private runtime PID file.
PID_FILE="${XDG_RUNTIME_DIR:-}/deckvox/dictation.pid"

if command -v systemctl >/dev/null 2>&1 && systemctl --user is-active --quiet deckvox-daemon.service; then
  systemctl --user kill --kill-who=main -s SIGUSR1 deckvox-daemon.service
  exit 0
fi

if [[ -n "${XDG_RUNTIME_DIR:-}" && -f "${PID_FILE}" ]]; then
  # Strict parse: first line must be a plain decimal PID (never concatenate stray digits),
  # and the PID must still belong to the daemon (a stale pidfile must not signal an
  # innocent process that reused the PID).
  pid="$(head -n 1 "${PID_FILE}" | tr -d '[:space:]')"
  if [[ "${pid}" =~ ^[0-9]+$ ]] && (( pid >= 2 )) \
      && [[ -r "/proc/${pid}/cmdline" ]] \
      && tr '\0' ' ' < "/proc/${pid}/cmdline" | grep -q "dictation_daemon"; then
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
