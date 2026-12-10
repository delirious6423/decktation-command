#!/usr/bin/env bash
set -euo pipefail

# Toggle Deckvox continuous dictation on/off via user systemd or private runtime PID file.
PID_FILE="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/deckvox/dictation.pid"

if command -v systemctl >/dev/null 2>&1 && systemctl --user is-active --quiet deckvox-daemon.service; then
  systemctl --user kill --kill-who=main -s SIGUSR1 deckvox-daemon.service
  exit 0
fi

pid_is_daemon() {
  local pid="$1"
  [[ -r "/proc/${pid}/cmdline" ]] || return 1
  local -a args=()
  mapfile -d '' -t args < "/proc/${pid}/cmdline"
  [[ "${#args[@]}" -gt 0 ]] || return 1
  # Structural match: argv[0] is the daemon/console script (direct/shebang launch), or
  # argv[0] is a Python interpreter and argv[1] is the daemon script. A process merely
  # *mentioning* the filename in its arguments (editor, grep, tail) must never be
  # signalled — hence the interpreter check on argv[0].
  local base0="${args[0]##*/}"
  if [[ "${args[0]}" != *" "* && ( "${base0}" == "deckvox-daemon" || "${base0}" == "dictation_daemon.py" ) ]]; then
    return 0
  fi
  local base1=""
  if [[ "${#args[@]}" -ge 2 ]]; then
    base1="${args[1]##*/}"
  fi
  [[ "${base0}" =~ ^python([0-9.]*)$ && "${base1}" == "dictation_daemon.py" ]]
}

if [[ -f "${PID_FILE}" ]]; then
  # Strict parse: trim only leading/trailing whitespace of the first line, then require a
  # plain decimal PID (internal whitespace/digits from stray text are rejected, never joined).
  pid="$(head -n 1 "${PID_FILE}" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')"
  pid_num=0
  pid_norm="${pid#"${pid%%[!0]*}"}"
  [[ -n "${pid_norm}" ]] || pid_norm="0"
  if [[ "${pid}" =~ ^[0-9]+$ ]] && (( ${#pid_norm} <= 7 )); then
    pid_num=$((10#${pid_norm}))
  fi
  if [[ "${pid}" =~ ^[0-9]+$ ]] && (( pid_num >= 2 )) && pid_is_daemon "${pid_num}"; then
    kill -USR1 "${pid_num}"
    exit 0
  fi
fi

if command -v notify-send >/dev/null 2>&1; then
  notify-send -a "Deckvox" -- \
    "Deckvox is not running" \
    "Start with: systemctl --user start deckvox-daemon.service" || true
fi
echo "Deckvox daemon is not running." >&2
exit 1
