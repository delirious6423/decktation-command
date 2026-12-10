#!/usr/bin/env python3
"""Continuous local voice dictation daemon with Steam Deck hardware button trigger.

Features:
- Hardware button trigger via Steam Deck raw HID (VID 28DE / PID 1205, input2 interface),
  supporting R1, L1, L4, R4, L5, R5, DPAD_UP, DPAD_RIGHT, DPAD_LEFT, DPAD_DOWN, or 'none'.
- Single-button `hybrid` trigger mode (<250 ms tap latches continuous dictation; >=250 ms hold
  acts as push-to-talk and flushes immediately on release) alongside `toggle` and `hold`.
- Context-sensitive `cancel_button` (default `R4`): aborts VAD & in-flight ASR before pasting
  while speaking, or clears the last pasted segment during the 4.0s post-paste window.
- Steam Deck native trackpad haptics via HID feature report 0x8F (`ID_TRIGGER_HAPTIC_PULSE`).
- Real-time Silero VAD + audio RMS level meter (`0..8`) with 2.0s muted-mic (0 dB) detection,
  adaptive short-command segment coalescing, and live cross-chunk punctuation stitching.
- Active-window terminal detection (`konsole`, `kitty`, `alacritty`, `ghostty`, `wezterm`, `foot`)
  for automatic `Ctrl+Shift+V` paste and `SIGTSTP`-safe (`Ctrl+Z`-free) segment clearing.
- Multi-MIME clipboard preservation (`image/png`, `text/uri-list`, `text/plain`) plus a 10-item
  RAM-backed transcript ring buffer (`paste-last` via HUD `↻ Paste`, voice command, or CLI).
"""

from __future__ import annotations

import argparse
import collections
import ctypes
import dataclasses
import datetime
import fcntl
import glob
import io
import json
import logging
import math
import os
import platform
import queue
import re
import select
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np
import sherpa_onnx
import soundfile as sf

try:
    from opencc import OpenCC
except ImportError:  # pragma: no cover
    OpenCC = None  # type: ignore[assignment,misc]

import voice_commands

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    try:
        import tomli as tomllib  # Python 3.10 (declared dependency in pyproject)
    except ImportError:
        tomllib = None  # type: ignore[assignment]

__version__ = "0.3.0"

def _resolve_log_level(env_key: str) -> int:
    raw = os.environ.get(env_key, "INFO").upper()
    try:
        return logging._checkLevel(raw)  # type: ignore[attr-defined]
    except Exception:
        print(f"Invalid {env_key}={raw!r}; falling back to INFO", file=sys.stderr)
        return logging.INFO


logging.basicConfig(
    level=_resolve_log_level("DICTATION_LOG_LEVEL"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
# Silence per-request httpx/httpcore INFO spam to minimize persistent journald SSD writes
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("deckvox.dictation")

BASE_DIR = Path(__file__).resolve().parent
_XDG_CONFIG_HOME = (os.environ.get("XDG_CONFIG_HOME") or "").strip() or str(Path.home() / ".config")
CONFIG_FILE = Path(
    (os.environ.get("DECKVOX_CONFIG") or "").strip()
    or str(Path(_XDG_CONFIG_HOME) / "deckvox" / "config.toml")
)


def _load_toml_sections(path: Path) -> tuple[dict[str, object], dict[str, str], dict[str, object]]:
    if tomllib is None or not path.is_file():
        return {}, {}, {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        section = data.get("dictation", data)
        dict_cfg = section if isinstance(section, dict) else {}
        raw_vocab = data.get("vocabulary", {})
        vocab: dict[str, str] = {}
        if isinstance(raw_vocab, dict):
            for k, v in raw_vocab.items():
                ks = str(k).strip()
                if ks and isinstance(v, str):
                    vocab[ks] = v
        raw_server = data.get("server", {})
        server_cfg = raw_server if isinstance(raw_server, dict) else {}
        return dict_cfg, vocab, server_cfg
    except Exception as exc:
        logger.warning("Failed to parse config %s: %s", path, exc)
        return {}, {}, {}


_CFG, VOCABULARY_ALIASES, _SERVER_CFG = _load_toml_sections(CONFIG_FILE)


def _cfg_str(env_key: str, toml_key: str, default: str) -> str:
    # Precedence: non-empty env > present-but-empty env (=> default; this is how the
    # installer forwards "reset this key" for TOML values) > non-empty TOML > default.
    # Empty TOML placeholders (models_dir = "", vad_model = "") fall back to the default
    # instead of collapsing to "." paths. Returned values are stripped.
    if env_key in os.environ:
        env_val = os.environ[env_key].strip()
        return env_val if env_val else default
    val = _CFG.get(toml_key)
    if val is None:
        return default
    text = str(val).strip()
    return text if (text or default == "") else default


def _cfg_bool(env_key: str, toml_key: str, default: bool) -> bool:
    if env_key in os.environ:
        return os.environ[env_key].strip().lower() not in ("0", "false", "no", "off", "")
    val = _CFG.get(toml_key)
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() not in ("0", "false", "no", "off", "")
    if isinstance(val, int):
        return bool(val)
    return default


def _cfg_float(env_key: str, toml_key: str, default: float) -> float:
    """Parse a finite float from env or TOML (quoted numeric strings coerced too);
    warn and fall back to the default on bad values instead of crashing at import."""
    raw: object = os.environ[env_key] if env_key in os.environ else _CFG.get(toml_key)
    if raw is None or isinstance(raw, bool):
        return default
    try:
        value = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        logger.warning("Invalid numeric value for %s=%r; using default %s", env_key, raw, default)
        return default
    if not math.isfinite(value):
        logger.warning("Non-finite numeric value for %s=%r; using default %s", env_key, raw, default)
        return default
    return value


def _cfg_int(env_key: str, toml_key: str, default: int) -> int:
    raw: object = os.environ[env_key] if env_key in os.environ else _CFG.get(toml_key)
    if raw is None or isinstance(raw, bool):
        return default
    try:
        value = int(raw) if isinstance(raw, int) else int(float(raw))  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        logger.warning("Invalid integer value for %s=%r; using default %s", env_key, raw, default)
        return default
    return value


def _models_dir_cfg() -> Path:
    if "VOICE_MODELS_DIR" in os.environ:
        env_val = os.environ["VOICE_MODELS_DIR"].strip()
        return Path(env_val) if env_val else BASE_DIR / "models"
    for section in (_CFG, _SERVER_CFG):
        val = section.get("models_dir")
        if isinstance(val, str) and val.strip():
            return Path(val.strip())
    return BASE_DIR / "models"


MODELS_DIR_CFG = _models_dir_cfg()
VAD_MODEL_PATH = Path(_cfg_str("DICTATION_VAD_MODEL", "vad_model", str(MODELS_DIR_CFG / "silero_vad.onnx")))
DEFAULT_PARAFORMER_DIR = MODELS_DIR_CFG / "sherpa-onnx-streaming-paraformer-bilingual-zh-en"
DEFAULT_ZIPFORMER_DIR = MODELS_DIR_CFG / "sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20"
PREVIEW_MODEL_DIR = Path(
    _cfg_str(
        "DICTATION_PREVIEW_MODEL",
        "preview_model",
        str(DEFAULT_PARAFORMER_DIR if DEFAULT_PARAFORMER_DIR.is_dir() else DEFAULT_ZIPFORMER_DIR),
    )
)
HUD_QML_PATH = BASE_DIR / "hud_overlay.qml"
HUD_NATIVE_PATH = BASE_DIR / "wayland_hud.py"
ENABLE_HUD = _cfg_bool("DICTATION_HUD", "hud", True)
_RAW_HUD_POS = _cfg_str("DICTATION_HUD_POSITION", "hud_position", "top").strip().lower()
HUD_POSITION = "bottom" if _RAW_HUD_POS == "bottom" else "top"
HUD_IDLE_CLOSE_SEC = max(0.0, _cfg_float("DICTATION_HUD_IDLE_CLOSE", "hud_idle_close_seconds", 60.0))
HUD_COMMIT_HOLD_SEC = max(0.5, _cfg_float("DICTATION_HUD_COMMIT_HOLD", "hud_commit_hold_seconds", 4.0))
ENABLE_LIVE_PREVIEW = _cfg_bool("DICTATION_LIVE_PREVIEW", "live_preview", False)
ENABLE_VOICE_COMMANDS = _cfg_bool("DICTATION_VOICE_COMMANDS", "voice_commands", True)
CHINESE_VARIANT = _cfg_str("DICTATION_CHINESE_VARIANT", "chinese_variant", "none").strip().lower()
PREVIEW_THREADS = max(1, _cfg_int("DICTATION_PREVIEW_THREADS", "preview_threads", 2))
VOICE_SERVER_URL = _cfg_str("VOICE_SERVER_URL", "server_url", "http://127.0.0.1:8765")
DEFAULT_BUTTON = _cfg_str("DICTATION_BUTTON", "button", "L4").upper()
DEFAULT_PRELOAD_BUTTON = _cfg_str("DICTATION_PRELOAD_BUTTON", "preload_button", "NONE").upper()
DEFAULT_CANCEL_BUTTON = _cfg_str("DICTATION_CANCEL_BUTTON", "cancel_button", "R4").upper()
DEFAULT_MODE = _cfg_str("DICTATION_MODE", "mode", "hybrid").lower()
HYBRID_HOLD_SEC = max(0.10, _cfg_float("DICTATION_HYBRID_HOLD_SEC", "hybrid_hold_seconds", 0.25))
WARM_MIC = _cfg_bool("DICTATION_WARM_MIC", "warm_mic", True)
IDLE_MIC_CLOSE_SEC = max(0.0, _cfg_float("DICTATION_IDLE_MIC_CLOSE", "idle_mic_close_seconds", 45.0))
AUTO_STOP_SILENCE_SEC = max(0.0, _cfg_float("DICTATION_AUTO_STOP_SILENCE", "auto_stop_silence_seconds", 60.0))
DEAD_MIC_WARN_SEC = max(0.0, _cfg_float("DICTATION_DEAD_MIC_WARN_SEC", "dead_mic_warn_seconds", 2.0))
RESTORE_CLIPBOARD = _cfg_bool("DICTATION_RESTORE_CLIPBOARD", "restore_clipboard", True)
PASTE_WITH_SHIFT = _cfg_bool("DICTATION_PASTE_SHIFT", "paste_with_shift", False)
PASTE_SHORTCUT = _cfg_str("DICTATION_PASTE_SHORTCUT", "paste_shortcut", "auto").strip().lower()
PLAY_CHIMES = _cfg_bool("DICTATION_CHIMES", "chimes", True)
ENABLE_HAPTICS = _cfg_bool("DICTATION_HAPTICS", "haptics", True)
SEND_NOTIFICATIONS = _cfg_bool("DICTATION_NOTIFY", "notify", True)
HISTORY_MAX_ITEMS = max(1, _cfg_int("DICTATION_HISTORY_SIZE", "history_size", 10))
MIN_SILENCE_SEC = _cfg_float("DICTATION_MIN_SILENCE", "min_silence", 0.70)
MIN_SPEECH_SEC = _cfg_float("DICTATION_MIN_SPEECH", "min_speech", 0.15)
VAD_THRESHOLD = _cfg_float("DICTATION_VAD_THRESHOLD", "vad_threshold", 0.45)
MIN_SEGMENT_SEC = max(0.0, _cfg_float("DICTATION_MIN_SEGMENT_SEC", "min_segment_sec", 0.10))
ASR_LANGUAGE = _cfg_str("DICTATION_LANGUAGE", "language", "").strip()
DEBUG_DUMP_DIR = _cfg_str("DICTATION_DEBUG_DUMP_DIR", "debug_dump_dir", "").strip()
STITCH_SEGMENTS = _cfg_bool("DICTATION_STITCH_SEGMENTS", "stitch_segments", True)
STITCH_MERGE_WAIT_SEC = max(0.0, _cfg_float("DICTATION_STITCH_MERGE_WAIT", "stitch_merge_wait_seconds", 0.35))
STITCH_SHORT_CMD_MAX_SEC = max(0.0, _cfg_float("DICTATION_STITCH_SHORT_MAX_SEC", "stitch_short_command_max_seconds", 1.40))
STITCH_SHORT_MERGE_WAIT_SEC = max(0.0, _cfg_float("DICTATION_STITCH_SHORT_WAIT", "stitch_short_merge_wait_seconds", 0.10))
STITCH_MAX_GAP_SEC = max(0.0, _cfg_float("DICTATION_STITCH_MAX_GAP", "stitch_max_gap_seconds", 1.20))
STITCH_MAX_DURATION_SEC = max(1.0, _cfg_float("DICTATION_STITCH_MAX_DURATION", "stitch_max_duration_seconds", 12.0))
STITCH_PUNCTUATION = _cfg_bool("DICTATION_STITCH_PUNCTUATION", "stitch_punctuation", True)
STITCH_SENTENCE_PAUSE_SEC = max(0.0, _cfg_float("DICTATION_STITCH_SENTENCE_PAUSE", "stitch_sentence_pause_seconds", 1.50))
STITCH_LOWERCASE_CONTINUATION = _cfg_bool("DICTATION_STITCH_LOWERCASE", "stitch_lowercase_continuation", True)
SEGMENT_PAD_MS = max(0, _cfg_int("DICTATION_SEGMENT_PAD_MS", "segment_pad_ms", 160))
PREROLL_FRAMES = _cfg_int("DICTATION_PREROLL_FRAMES", "preroll_frames", 15)  # 15 * 32 ms = 480 ms
SAMPLE_RATE = 16000
WINDOW_SIZE = 512  # 32 ms @ 16 kHz

MAX_BINARY_CLIP_BYTES = 8 * 1024 * 1024
BINARY_CLIP_MIMES = ("image/png", "image/jpeg", "image/webp", "image/bmp", "text/uri-list")

TERMINAL_WINDOW_CLASSES = frozenset(
    {
        "konsole",
        "org.kde.konsole",
        "yakuake",
        "org.kde.yakuake",
        "kitty",
        "alacritty",
        "ghostty",
        "com.mitchellh.ghostty",
        "wezterm",
        "org.wezfurlong.wezterm",
        "foot",
        "footclient",
        "xterm",
        "uxterm",
        "gnome-terminal",
        "gnome-terminal-server",
        "org.gnome.terminal",
        "org.gnome.console",
        "kgx",
        "xfce4-terminal",
        "tilix",
        "terminator",
        "sakura",
        "lxterminal",
        "qterminal",
        "rio",
        "warp",
        "tabby",
    }
)

# Linux kernel drivers/hid/hid-steam.c (ID_CONTROLLER_DECK_STATE: pkt[2]==0x09, pkt[3]==0x40)
STEAM_DECK_HID_ID = "0003:000028DE:00001205"
HIDIOCSFEATURE_65 = 0xC0414806  # _IOC(_IOC_WRITE|_IOC_READ, 'H', 0x06, 65)
ID_TRIGGER_HAPTIC_PULSE = 0x8F

DECK_BUTTON_MAP: dict[str, tuple[int, int]] = {
    "R1": (8, 1 << 2),         # BTN_TR:         byte 8, bit 2 (Right Bumper)
    "L1": (8, 1 << 3),         # BTN_TL:         byte 8, bit 3 (Left Bumper)
    "L4": (13, 1 << 1),        # BTN_GRIPL:      byte 13, bit 1 (Upper-Left Back Paddle)
    "R4": (13, 1 << 2),        # BTN_GRIPR:      byte 13, bit 2 (Upper-Right Back Paddle)
    "L5": (9, 1 << 7),         # BTN_GRIPL2:     byte 9, bit 7 (Lower-Left Back Paddle)
    "R5": (10, 1 << 0),        # BTN_GRIPR2:     byte 10, bit 0 (Lower-Right Back Paddle)
    "DPAD_UP": (9, 1 << 0),    # BTN_DPAD_UP:    byte 9, bit 0 (D-Pad Up)
    "DPAD_RIGHT": (9, 1 << 1), # BTN_DPAD_RIGHT: byte 9, bit 1 (D-Pad Right)
    "DPAD_LEFT": (9, 1 << 2),  # BTN_DPAD_LEFT:  byte 9, bit 2 (D-Pad Left)
    "DPAD_DOWN": (9, 1 << 3),  # BTN_DPAD_DOWN:  byte 9, bit 3 (D-Pad Down)
}
VALID_BUTTONS = (*DECK_BUTTON_MAP.keys(), "NONE")
VALID_MODES = ("hybrid", "toggle", "hold")

# Linux input / uinput constants (64-bit little-endian Linux: x86_64 / aarch64)
EV_SYN = 0x00
EV_KEY = 0x01
SYN_REPORT = 0x00
KEY_ESC = 1
KEY_BACKSPACE = 14
KEY_TAB = 15
KEY_ENTER = 28
KEY_LEFTCTRL = 29
KEY_A = 30
KEY_S = 31
KEY_F = 33
KEY_LEFTSHIFT = 42
KEY_Z = 44
KEY_X = 45
KEY_C = 46
KEY_V = 47
KEY_SPACE = 57
KEY_HOME = 102
KEY_UP = 103
KEY_PAGEUP = 104
KEY_LEFT = 105
KEY_RIGHT = 106
KEY_END = 107
KEY_DOWN = 108
KEY_PAGEDOWN = 109
KEY_DELETE = 111

KEY_NAME_MAP: dict[str, int] = {
    "esc": KEY_ESC,
    "backspace": KEY_BACKSPACE,
    "tab": KEY_TAB,
    "enter": KEY_ENTER,
    "a": KEY_A,
    "s": KEY_S,
    "f": KEY_F,
    "z": KEY_Z,
    "x": KEY_X,
    "c": KEY_C,
    "v": KEY_V,
    "space": KEY_SPACE,
    "home": KEY_HOME,
    "up": KEY_UP,
    "pageup": KEY_PAGEUP,
    "left": KEY_LEFT,
    "right": KEY_RIGHT,
    "end": KEY_END,
    "down": KEY_DOWN,
    "pagedown": KEY_PAGEDOWN,
    "delete": KEY_DELETE,
}

UI_SET_EVBIT = 0x40045564
UI_SET_KEYBIT = 0x40045565
UI_DEV_SETUP = 0x405C5503
UI_DEV_CREATE = 0x5501
UI_DEV_DESTROY = 0x5502
BUS_VIRTUAL = 0x06


def _get_runtime_dir() -> tuple[Path, bool]:
    """Return a user-private (0700) runtime directory, avoiding predictable /tmp paths."""
    xdg_rt = (os.environ.get("XDG_RUNTIME_DIR") or "").strip()
    if xdg_rt and os.path.isdir(xdg_rt):
        try:
            rt = Path(xdg_rt) / "deckvox"
            rt.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(rt, 0o700)
            return rt, False
        except OSError:
            pass  # fall through to the standard/fallback runtime dirs below
    # Prefer the standard per-user runtime dir (matching voice_cli/dictate-toggle.sh
    # fallbacks) so a manually launched daemon stays reachable by the CLI helpers.
    user_rt = Path(f"/run/user/{os.getuid()}")
    if user_rt.is_dir():
        try:
            rt = user_rt / "deckvox"
            rt.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(rt, 0o700)
            return rt, False
        except OSError:
            pass
    tmp = Path(tempfile.mkdtemp(prefix="deckvox-"))
    os.chmod(tmp, 0o700)
    return tmp, True


def _spawn_and_reap(cmd: list[str], env: dict[str, str] | None = None) -> None:
    """Spawn a short-lived helper command and reap it asynchronously to prevent zombies."""

    def _run() -> None:
        try:
            subprocess.run(
                cmd,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10.0,
                check=False,
            )
        except Exception:
            pass

    threading.Thread(target=_run, daemon=True).start()


def compute_rms_level(samples: np.ndarray) -> tuple[int, bool]:
    """Quantize float32 audio frame energy into 0..8 HUD meter bars and flag exact digital silence."""
    if samples.size == 0:
        return 0, True
    peak = float(np.max(np.abs(samples)))
    if peak < 1e-6:
        return 0, True
    rms = float(np.sqrt(np.mean(samples * samples)))
    if rms <= 1e-5:
        return 0, False
    db = 20.0 * math.log10(rms)
    # Map [-50 dBFS, -12 dBFS] -> [1, 8]
    norm = (db - (-50.0)) / 38.0
    if norm <= 0.0:
        return 1, False
    return min(8, max(1, int(round(1.0 + norm * 7.0)))), False


def build_haptic_feature_report(
    pad: int = 0,
    amplitude: int = 1600,
    period_us: int = 12000,
    count: int = 1,
) -> bytes:
    """Build a 65-byte Valve Steam Deck HID feature report (0x8F ID_TRIGGER_HAPTIC_PULSE)."""
    buf = bytearray(65)
    buf[0] = 0x00  # HID report ID
    buf[1] = ID_TRIGGER_HAPTIC_PULSE
    buf[2] = 0x07  # payload byte length
    buf[3] = pad & 0xFF
    struct.pack_into("<HHH", buf, 4, amplitude & 0xFFFF, period_us & 0xFFFF, count & 0xFFFF)
    return bytes(buf)


def trigger_deck_haptic(fd: int | None, kind: str = "start", enabled: bool = ENABLE_HAPTICS) -> bool:
    """Emit a tactile trackpad pulse on an open rw Steam Deck hidraw descriptor."""
    if not enabled or fd is None or fd < 0:
        return False
    if kind == "cancel":
        report = build_haptic_feature_report(pad=0, amplitude=2200, period_us=18000, count=2)
    elif kind == "command":
        report = build_haptic_feature_report(pad=0, amplitude=1700, period_us=9000, count=2)
    else:
        report = build_haptic_feature_report(pad=0, amplitude=1500, period_us=10000, count=1)
    try:
        buf = bytearray(report)
        fcntl.ioctl(fd, HIDIOCSFEATURE_65, buf)
        return True
    except OSError:
        return False


def apply_vocabulary_aliases(text: str, vocab: dict[str, str] | None) -> str:
    """Apply deterministic post-ASR vocabulary replacements from `[vocabulary]` in config.toml."""
    if not text or not vocab:
        return text
    out = text
    for src in sorted(vocab, key=len, reverse=True):
        dst = vocab[src]
        if not src:
            continue
        is_ascii_word = all(ord(c) < 128 for c in src) and (src[0].isalnum() or src[-1].isalnum())
        escaped = re.escape(src)
        if is_ascii_word:
            pat = re.compile(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])", re.IGNORECASE)
        else:
            pat = re.compile(escaped, re.IGNORECASE)
        out = pat.sub(lambda _m, rep=dst: rep, out)
    return out


def is_terminal_window_class(wm_class: str | None) -> bool:
    """Return True if a Wayland resourceClass / X11 WM_CLASS belongs to a terminal emulator."""
    if not wm_class:
        return False
    tokens = [t.strip().strip('"').lower() for t in re.split(r"[,;\s]+", wm_class) if t.strip()]
    for tok in tokens:
        if tok in TERMINAL_WINDOW_CLASSES:
            return True
        base = tok.rsplit(".", 1)[-1]
        if base in TERMINAL_WINDOW_CLASSES:
            return True
    return False


def _x11_active_wm_class(display: str) -> str | None:
    """Zero-fork X11/XWayland active window WM_CLASS lookup via ctypes libX11 (~0.3 ms)."""
    try:
        x11 = ctypes.CDLL("libX11.so.6")
    except OSError:
        return None

    c_vp = ctypes.c_void_p
    c_ul = ctypes.c_ulong
    c_i = ctypes.c_int
    c_long = ctypes.c_long

    x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x11.XOpenDisplay.restype = c_vp
    x11.XCloseDisplay.argtypes = [c_vp]
    x11.XDefaultRootWindow.argtypes = [c_vp]
    x11.XDefaultRootWindow.restype = c_ul
    x11.XInternAtom.argtypes = [c_vp, ctypes.c_char_p, c_i]
    x11.XInternAtom.restype = c_ul
    x11.XGetWindowProperty.argtypes = [
        c_vp,
        c_ul,
        c_ul,
        c_long,
        c_long,
        c_i,
        c_ul,
        ctypes.POINTER(c_ul),
        ctypes.POINTER(c_i),
        ctypes.POINTER(c_ul),
        ctypes.POINTER(c_ul),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte)),
    ]
    x11.XGetWindowProperty.restype = c_i
    x11.XFree.argtypes = [c_vp]

    dpy = x11.XOpenDisplay(display.encode("utf-8"))
    if not dpy:
        return None
    try:
        root = x11.XDefaultRootWindow(dpy)
        net_active = x11.XInternAtom(dpy, b"_NET_ACTIVE_WINDOW", 1)
        wm_class_atom = x11.XInternAtom(dpy, b"WM_CLASS", 1)
        if not net_active or not wm_class_atom:
            return None

        actual_type = c_ul()
        actual_fmt = c_i()
        nitems = c_ul()
        bytes_after = c_ul()
        prop = ctypes.POINTER(ctypes.c_ubyte)()

        rc = x11.XGetWindowProperty(
            dpy,
            root,
            net_active,
            0,
            1,
            0,
            0,
            ctypes.byref(actual_type),
            ctypes.byref(actual_fmt),
            ctypes.byref(nitems),
            ctypes.byref(bytes_after),
            ctypes.byref(prop),
        )
        if rc != 0 or not prop or nitems.value == 0:
            if prop:
                x11.XFree(prop)
            return None
        win_id = ctypes.cast(prop, ctypes.POINTER(c_ul))[0]
        x11.XFree(prop)
        if not win_id:
            return None

        prop2 = ctypes.POINTER(ctypes.c_ubyte)()
        rc2 = x11.XGetWindowProperty(
            dpy,
            win_id,
            wm_class_atom,
            0,
            64,
            0,
            0,
            ctypes.byref(actual_type),
            ctypes.byref(actual_fmt),
            ctypes.byref(nitems),
            ctypes.byref(bytes_after),
            ctypes.byref(prop2),
        )
        if rc2 != 0 or not prop2 or nitems.value == 0:
            if prop2:
                x11.XFree(prop2)
            return None
        raw = bytes(prop2[: nitems.value])
        x11.XFree(prop2)
        parts = [p.decode("utf-8", errors="ignore").strip() for p in raw.split(b"\x00") if p]
        return " ".join(parts) if parts else None
    except Exception:
        return None
    finally:
        x11.XCloseDisplay(dpy)


def _kwin_scripting_active_window_class(qdbus: str, env: dict[str, str]) -> str | None:
    """Query active Wayland window resourceClass via KDE KWin Scripting D-Bus (Plasma 5 & 6)."""
    journalctl = shutil.which("journalctl")
    if not journalctl:
        return None
    tok = f"{os.getpid()}_{time.monotonic_ns()}"
    plugin = f"deckvox_winprobe_{tok}"
    marker = f"DECKVOX_WIN:{tok}:"
    js = (
        'var w = (typeof workspace.activeWindow !== "undefined") '
        "? workspace.activeWindow : workspace.activeClient;\n"
        'var cls = w ? (w.resourceClass || w.resourceName || "") : "";\n'
        f'print("{marker}" + cls);\n'
    )
    js_path: str | None = None
    loaded = False
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".js", prefix="deckvox_kwin_", delete=False) as tf:
            tf.write(js)
            js_path = tf.name
        r_load = subprocess.run(
            [qdbus, "org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting.loadScript", js_path, plugin],
            capture_output=True,
            text=True,
            env=env,
            timeout=0.30,
            check=False,
        )
        sid = r_load.stdout.strip()
        if r_load.returncode != 0 or not sid.isdigit():
            return None
        loaded = True
        r_run = subprocess.run(
            [qdbus, "org.kde.KWin", f"/Scripting/Script{sid}", "org.kde.kwin.Script.run"],
            capture_output=True,
            text=True,
            env=env,
            timeout=0.30,
            check=False,
        )
        if r_run.returncode != 0:
            return None
        for attempt in range(2):
            r_log = subprocess.run(
                [journalctl, "--user", "_COMM=kwin_wayland", "-n", "15", "--no-pager", "-o", "cat"],
                capture_output=True,
                text=True,
                env=env,
                timeout=0.30,
                check=False,
            )
            if r_log.returncode == 0 and r_log.stdout:
                for line in reversed(r_log.stdout.splitlines()):
                    if marker in line:
                        cls = line.split(marker, 1)[1].strip()
                        return cls or None
            if attempt == 0:
                time.sleep(0.015)
    except Exception:
        return None
    finally:
        if loaded:
            try:
                subprocess.run(
                    [qdbus, "org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting.unloadScript", plugin],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=0.25,
                    check=False,
                )
            except Exception:
                pass
        if js_path:
            try:
                os.unlink(js_path)
            except OSError:
                pass
    return None


def detect_active_window_class() -> str | None:
    """Detect focused window resourceClass / WM_CLASS across KDE Wayland and X11/XWayland."""
    disp_env = _detect_display_env()
    kdotool = shutil.which("kdotool")
    if kdotool and ("WAYLAND_DISPLAY" in disp_env or "DISPLAY" in disp_env):
        env = _dbus_env()
        env.update(disp_env)
        try:
            proc = subprocess.run(
                [kdotool, "getactivewindow", "getwindowclassname"],
                capture_output=True,
                text=True,
                env=env,
                timeout=0.25,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except Exception:
            pass

    # Fast zero-fork X11 / XWayland check (on KDE Wayland, native Wayland focus sets _NET_ACTIVE_WINDOW=0)
    if "DISPLAY" in disp_env:
        cls = _x11_active_wm_class(disp_env["DISPLAY"])
        if cls:
            return cls

    # Fallback: KDE KWin supportInformation active client parse (works for native Wayland Konsole on SteamOS)
    qdbus = shutil.which("qdbus6") or shutil.which("qdbus")
    if qdbus and "WAYLAND_DISPLAY" in disp_env:
        env = _dbus_env()
        env.update(disp_env)
        cls = _kwin_scripting_active_window_class(qdbus, env)
        if cls:
            return cls
        try:
            proc = subprocess.run(
                [qdbus, "org.kde.KWin", "/KWin", "org.kde.KWin.supportInformation"],
                capture_output=True,
                text=True,
                env=env,
                timeout=0.30,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                # KWin dumps each client block with `resourceClass: ...` and `active: true`
                cur_cls: str | None = None
                for line in proc.stdout.splitlines():
                    s = line.strip()
                    if s.startswith("resourceClass:"):
                        cur_cls = s.split(":", 1)[1].strip()
                    elif s.startswith("active:") and s.split(":", 1)[1].strip().lower() in ("true", "1"):
                        if cur_cls:
                            return cur_cls
        except Exception:
            pass

    return None


class UInputPasteKeyboard:
    """Minimal pure-Python /dev/uinput virtual keyboard for Wayland/X11 Ctrl+V paste."""

    def __init__(self) -> None:
        self.fd: int | None = None
        self.available: bool = False
        self._io_lock = threading.Lock()

    def open(self) -> bool:
        if self.fd is not None:
            return True
        if sys.platform != "linux" or struct.calcsize("P") != 8 or sys.byteorder != "little":
            logger.warning("Direct /dev/uinput paste requires 64-bit little-endian Linux (got %s)", platform.machine())
            self.available = False
            return False

        fd = os.open("/dev/uinput", os.O_WRONLY | os.O_NONBLOCK)
        try:
            fcntl.ioctl(fd, UI_SET_EVBIT, EV_KEY)
            for key in (KEY_LEFTCTRL, KEY_LEFTSHIFT, *KEY_NAME_MAP.values()):
                fcntl.ioctl(fd, UI_SET_KEYBIT, key)
            setup = struct.pack("<HHHH80sI", BUS_VIRTUAL, 0x1234, 0x5678, 1, b"Deckvox-Kbd", 0)
            fcntl.ioctl(fd, UI_DEV_SETUP, setup)
            fcntl.ioctl(fd, UI_DEV_CREATE)
            time.sleep(0.3)
            self.fd = fd
            self.available = True
            return True
        except Exception:
            os.close(fd)
            self.available = False
            raise

    def close(self) -> None:
        with self._io_lock:
            self.available = False
            if self.fd is not None:
                try:
                    fcntl.ioctl(self.fd, UI_DEV_DESTROY)
                except Exception:
                    pass
                try:
                    os.close(self.fd)
                except Exception:
                    pass
                self.fd = None

    def _emit(self, ev_type: int, code: int, value: int) -> None:
        assert self.fd is not None
        now = time.time()
        sec = int(now)
        usec = int((now - sec) * 1_000_000)
        os.write(self.fd, struct.pack("<qqHHi", sec, usec, ev_type, code, value))

    def send_key(self, key_name: str, ctrl: bool = False, shift: bool = False, repeat: int = 1) -> None:
        keycode = KEY_NAME_MAP.get(key_name.lower())
        if keycode is None:
            return
        with self._io_lock:
            if not self.available or self.fd is None:
                return
            for _ in range(max(1, repeat)):
                ctrl_held = False
                shift_held = False
                try:
                    if ctrl:
                        self._emit(EV_KEY, KEY_LEFTCTRL, 1)
                        ctrl_held = True
                    if shift:
                        self._emit(EV_KEY, KEY_LEFTSHIFT, 1)
                        shift_held = True
                    if ctrl or shift:
                        self._emit(EV_SYN, SYN_REPORT, 0)
                        time.sleep(0.008)

                    self._emit(EV_KEY, keycode, 1)
                    self._emit(EV_SYN, SYN_REPORT, 0)
                    time.sleep(0.012)

                    self._emit(EV_KEY, keycode, 0)
                    if shift:
                        self._emit(EV_KEY, KEY_LEFTSHIFT, 0)
                        shift_held = False
                    if ctrl:
                        self._emit(EV_KEY, KEY_LEFTCTRL, 0)
                        ctrl_held = False
                    self._emit(EV_SYN, SYN_REPORT, 0)
                finally:
                    # Never leave a modifier stuck down if a write failed mid-chord.
                    if shift_held:
                        try:
                            self._emit(EV_KEY, KEY_LEFTSHIFT, 0)
                        except Exception:
                            pass
                    if ctrl_held:
                        try:
                            self._emit(EV_KEY, KEY_LEFTCTRL, 0)
                        except Exception:
                            pass
                    if ctrl_held or shift_held:
                        try:
                            self._emit(EV_SYN, SYN_REPORT, 0)
                        except Exception:
                            pass
                if repeat > 1:
                    time.sleep(0.008)

    def send_paste(self, with_shift: bool = False) -> None:
        self.send_key("v", ctrl=True, shift=with_shift, repeat=1)


def _detect_display_env() -> dict[str, str]:
    """Discover active WAYLAND_DISPLAY / DISPLAY dynamically (survives early boot before Plasma exports env)."""
    found: dict[str, str] = {}
    xdg_rt = (os.environ.get("XDG_RUNTIME_DIR") or "").strip() or f"/run/user/{os.getuid()}"

    wl = os.environ.get("WAYLAND_DISPLAY", "").strip()
    if wl:
        sock_path = wl if os.path.isabs(wl) else os.path.join(xdg_rt, wl)
        if os.path.exists(sock_path):
            found["WAYLAND_DISPLAY"] = wl
    if "WAYLAND_DISPLAY" not in found and os.path.isdir(xdg_rt):
        for candidate in sorted(glob.glob(os.path.join(xdg_rt, "wayland-*"))):
            if candidate.endswith(".lock"):
                continue
            try:
                if stat.S_ISSOCK(os.stat(candidate).st_mode):
                    found["WAYLAND_DISPLAY"] = os.path.basename(candidate)
                    break
            except OSError:
                continue

    disp = os.environ.get("DISPLAY", "").strip()
    if disp:
        found["DISPLAY"] = disp
    elif os.path.isdir("/tmp/.X11-unix"):
        for candidate in sorted(glob.glob("/tmp/.X11-unix/X*")):
            suffix = os.path.basename(candidate)[1:]
            if suffix.isdigit():
                found["DISPLAY"] = f":{suffix}"
                break

    if xdg_rt and not (os.environ.get("XDG_RUNTIME_DIR") or "").strip() and os.path.isdir(xdg_rt):
        found["XDG_RUNTIME_DIR"] = xdg_rt
    return found


def _server_auth_headers() -> dict[str, str]:
    if "VOICE_API_TOKEN" in os.environ:
        token = os.environ["VOICE_API_TOKEN"].strip()
    else:
        token = str(_SERVER_CFG.get("api_token") or "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def _dbus_env() -> dict[str, str]:
    env = os.environ.copy()
    for key, value in _detect_display_env().items():
        if not (env.get(key) or "").strip():
            env[key] = value
    if not (env.get("DBUS_SESSION_BUS_ADDRESS") or "").strip():
        xdg_rt = env.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
        bus = os.path.join(xdg_rt, "bus")
        if os.path.exists(bus):
            env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus}"
    return env


@dataclasses.dataclass(frozen=True)
class ClipboardSnapshot:
    """Multi-MIME clipboard snapshot supporting binary screenshots (`image/png`) and plain text."""

    mime: str
    data: bytes | str


class ClipboardBackend:
    """Cross-desktop clipboard abstraction (wl-clipboard -> KDE Klipper -> xclip/xsel)."""

    def __init__(self) -> None:
        self.wl_copy = shutil.which("wl-copy")
        self.wl_paste = shutil.which("wl-paste")
        self.dbus_send = shutil.which("dbus-send")
        self.qdbus = shutil.which("qdbus6") or shutil.which("qdbus")
        self.xclip = shutil.which("xclip")
        self.xsel = shutil.which("xsel")

    def _env(self) -> dict[str, str]:
        """Environment for clipboard tools, merged with discovered display env.

        Hooks the same socket discovery the rest of the daemon uses (_detect_display_env),
        so early-boot runs before Plasma exports WAYLAND_DISPLAY still use wl-clipboard
        instead of silently falling back (or failing) in the clipboard backend only.
        """
        env = os.environ.copy()
        env.update(_detect_display_env())
        return env

    def _run(self, argv: list[str], **kwargs):  # type: ignore[no-untyped-def]
        """subprocess.run that returns None on launch/timeout failures instead of raising."""
        kwargs.setdefault("timeout", 2.0)
        kwargs.setdefault("check", False)
        if "env" not in kwargs:
            kwargs["env"] = self._env()
        try:
            return subprocess.run(argv, **kwargs)
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("Clipboard command %s failed: %s", argv[0] if argv else "?", exc)
            return None

    def snapshot(self) -> ClipboardSnapshot | None:
        """Capture current clipboard contents including binary images (up to 8 MB) so screenshots survive.

        A binary fetch failure or oversize (>8 MB) never aborts the snapshot: it falls through
        to the text/plain content when available, instead of returning None and letting the
        paste overwrite (and permanently lose) the user's clipboard with no restore possible.
        """
        env = self._env()
        if self.wl_paste and env.get("WAYLAND_DISPLAY"):
            types_proc = self._run(
                [self.wl_paste, "--list-types"],
                capture_output=True,
                text=True,
            )
            if types_proc is not None and types_proc.returncode == 0:
                types = set(types_proc.stdout.splitlines())
                binary_candidates = [m for m in BINARY_CLIP_MIMES if m in types]
                binary_candidates += sorted(t for t in types if t.startswith("image/") and t not in binary_candidates)
                for mime in binary_candidates:
                    raw_proc = self._run(
                        [self.wl_paste, "--type", mime],
                        capture_output=True,
                        text=False,
                    )
                    if raw_proc is not None and raw_proc.returncode == 0 and 0 < len(raw_proc.stdout) <= MAX_BINARY_CLIP_BYTES:
                        return ClipboardSnapshot(mime=mime, data=raw_proc.stdout)
                    logger.warning("Could not snapshot binary clipboard %s; falling back to text snapshot", mime)
                val = self._run(
                    [self.wl_paste, "--no-newline"],
                    capture_output=True,
                    text=True,
                )
                if val is not None and val.returncode == 0:
                    return ClipboardSnapshot(mime="text/plain", data=val.stdout)

        if self.xclip and env.get("DISPLAY"):
            tgt_proc = self._run(
                [self.xclip, "-selection", "clipboard", "-t", "TARGETS", "-o"],
                capture_output=True,
                text=True,
            )
            if tgt_proc is not None and tgt_proc.returncode == 0:
                targets = set(tgt_proc.stdout.splitlines())
                for mime in BINARY_CLIP_MIMES:
                    if mime in targets:
                        raw_proc = self._run(
                            [self.xclip, "-selection", "clipboard", "-t", mime, "-o"],
                            capture_output=True,
                            text=False,
                        )
                        if raw_proc is not None and raw_proc.returncode == 0 and 0 < len(raw_proc.stdout) <= MAX_BINARY_CLIP_BYTES:
                            return ClipboardSnapshot(mime=mime, data=raw_proc.stdout)
                        logger.warning("Could not snapshot X11 clipboard %s; falling back to text snapshot", mime)

        plain = self.get_text_if_plain()
        return ClipboardSnapshot(mime="text/plain", data=plain) if plain is not None else None

    def restore(self, snap: ClipboardSnapshot | str | None) -> bool:
        """Restore a plain-text or binary MIME clipboard snapshot."""
        if snap is None:
            return False
        if isinstance(snap, str):
            return self.set_text(snap)
        if isinstance(snap.data, str) or snap.mime == "text/plain":
            text_val = snap.data if isinstance(snap.data, str) else snap.data.decode("utf-8", errors="ignore")
            return self.set_text(text_val)
        return self.set_binary(snap.mime, snap.data)

    def set_binary(self, mime: str, data: bytes) -> bool:
        if not data:
            return False
        env = self._env()
        if self.wl_copy and env.get("WAYLAND_DISPLAY"):
            proc = self._run(
                [self.wl_copy, "--type", mime],
                input=data,
                text=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if proc is not None and proc.returncode == 0:
                return True
        if self.xclip and env.get("DISPLAY"):
            proc = self._run(
                [self.xclip, "-selection", "clipboard", "-t", mime, "-i"],
                input=data,
                text=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if proc is not None and proc.returncode == 0:
                return True
        return False

    def get_text_if_plain(self) -> str | None:
        """Return current plain-text clipboard, or None if non-text/binary (e.g. image) to avoid clobbering."""
        env = self._env()
        if self.wl_paste and env.get("WAYLAND_DISPLAY"):
            types_proc = self._run(
                [self.wl_paste, "--list-types"],
                capture_output=True,
                text=True,
            )
            if types_proc is not None and types_proc.returncode == 0:
                types = set(types_proc.stdout.splitlines())
                if any(t.startswith("image/") or t == "text/uri-list" for t in types):
                    return None
                val = self._run(
                    [self.wl_paste, "--no-newline"],
                    capture_output=True,
                    text=True,
                )
                return val.stdout if val is not None and val.returncode == 0 else None

        if self.qdbus:
            proc = self._run(
                [self.qdbus, "org.kde.klipper", "/klipper", "getClipboardContents"],
                capture_output=True,
                text=True,
                env=_dbus_env(),
            )
            if proc is not None and proc.returncode == 0:
                text = proc.stdout.removesuffix("\n")
                return text if text != "" else None

        if self.xclip and env.get("DISPLAY"):
            proc = self._run(
                [self.xclip, "-selection", "clipboard", "-o"],
                capture_output=True,
                text=True,
            )
            return proc.stdout if proc is not None and proc.returncode == 0 and proc.stdout != "" else None

        if self.xsel and env.get("DISPLAY"):
            proc = self._run(
                [self.xsel, "--clipboard", "--output"],
                capture_output=True,
                text=True,
            )
            return proc.stdout if proc is not None and proc.returncode == 0 and proc.stdout != "" else None

        return None

    def set_text(self, text: str) -> bool:
        env = self._env()
        if self.wl_copy and env.get("WAYLAND_DISPLAY"):
            proc = self._run(
                [self.wl_copy, "--"],
                input=text,
                text=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if proc is not None and proc.returncode == 0:
                return True

        # Use dbus-send with explicit `string:` prefix so transcripts starting with '-' are never parsed as flags
        if self.dbus_send:
            proc = self._run(
                [
                    self.dbus_send,
                    "--session",
                    "--type=method_call",
                    "--print-reply",
                    "--dest=org.kde.klipper",
                    "/klipper",
                    "org.kde.klipper.klipper.setClipboardContents",
                    f"string:{text}",
                ],
                env=_dbus_env(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if proc is not None and proc.returncode == 0:
                return True

        if self.qdbus:
            proc = self._run(
                [self.qdbus, "org.kde.klipper", "/klipper", "setClipboardContents", text],
                env=_dbus_env(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if proc is not None and proc.returncode == 0:
                return True

        if self.xclip and env.get("DISPLAY"):
            proc = self._run(
                [self.xclip, "-selection", "clipboard", "-i"],
                input=text,
                text=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if proc is not None and proc.returncode == 0:
                return True

        if self.xsel and env.get("DISPLAY"):
            proc = self._run(
                [self.xsel, "--clipboard", "--input"],
                input=text,
                text=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if proc is not None and proc.returncode == 0:
                return True

        return False


def notify(title: str, body: str) -> None:
    if not SEND_NOTIFICATIONS:
        return
    notify_bin = shutil.which("notify-send")
    if not notify_bin:
        return
    _spawn_and_reap(
        [
            notify_bin,
            "-a",
            "Deckvox",
            "-t",
            "1600",
            "-h",
            "string:x-canonical-private-synchronous:deckvox",
            "--",
            title,
            body,
        ],
        env=_dbus_env(),
    )


def prepare_chimes(runtime_dir: Path) -> dict[bool, Path]:
    chime_files: dict[bool, Path] = {}
    sr = 24000
    for rising, name in ((True, "on"), (False, "off")):
        path = runtime_dir / f"chime-{name}.wav"
        freqs = (740.0, 1046.5) if rising else (880.0, 587.3)
        parts = []
        for f in freqs:
            n = int(sr * 0.055)
            t = np.arange(n, dtype=np.float32) / sr
            env = np.minimum(1.0, np.minimum(t * 100.0, (0.055 - t) * 100.0))
            parts.append(0.16 * env * np.sin(2.0 * math.pi * f * t))
        sf.write(str(path), np.concatenate(parts), sr, format="WAV", subtype="PCM_16")
        chime_files[rising] = path
    return chime_files


def play_chime(chime_files: dict[bool, Path], rising: bool) -> None:
    if not PLAY_CHIMES:
        return
    path = chime_files.get(rising)
    if path is None or not path.exists():
        return
    player = shutil.which("pw-play") or shutil.which("aplay")
    if not player:
        return
    env = os.environ.copy()
    env["PIPEWIRE_LATENCY"] = "256/24000"
    _spawn_and_reap([player, str(path)], env=env)


def find_deck_hidraw() -> str | None:
    """Locate the Valve Steam Deck HID input2 interface safely by VID:PID (28DE:1205)."""
    for uevent_path in sorted(glob.glob("/sys/class/hidraw/hidraw*/device/uevent")):
        try:
            text = Path(uevent_path).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        fields = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
        hid_id = fields.get("HID_ID", "").upper()
        hid_phys = fields.get("HID_PHYS", "")
        if hid_id == STEAM_DECK_HID_ID and hid_phys.endswith("/input2"):
            dev_name = Path(uevent_path).parent.parent.name
            dev_path = f"/dev/{dev_name}"
            if os.path.exists(dev_path):
                return dev_path

    by_id_matches = sorted(glob.glob("/dev/input/by-id/usb-Valve_Software_Steam_Controller_*-if02-hidraw"))
    for link in by_id_matches:
        real = os.path.realpath(link)
        if os.path.exists(real):
            return real
    return None


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3000 <= code <= 0x30FF  # CJK symbols/punctuation, Hiragana, Katakana
        or 0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
        or 0x3400 <= code <= 0x4DBF  # CJK Extension A
        or 0xAC00 <= code <= 0xD7AF  # Hangul
        or 0xFF00 <= code <= 0xFFEF  # Fullwidth ASCII/punctuation
    )


def _needs_trailing_space(text: str) -> bool:
    """Append a space after Latin/Western text so consecutive phrases flow cleanly; skip after CJK."""
    if not text:
        return False
    last = text[-1]
    if last.isspace() or _is_cjk_char(last):
        return False
    cat = unicodedata.category(last)
    return cat.startswith(("L", "N", "P"))


@dataclasses.dataclass
class CapturedSegment:
    """A VAD-emitted speech segment with sample-accurate timeline metadata."""

    samples: np.ndarray
    gap_sec: float | None = None
    start_sample: int | None = None
    utterance_gen: int = 0
    # True while this segment is still counted in _pending_segments (cleared by the
    # generation-scoped decrement helper so stale discards can't steal a newer count).
    counted: bool = True


def merge_audio_segments(
    prev: CapturedSegment,
    nxt: CapturedSegment,
    *,
    max_gap_sec: float = STITCH_MAX_GAP_SEC,
    max_duration_sec: float = STITCH_MAX_DURATION_SEC,
    sample_rate: int = SAMPLE_RATE,
) -> CapturedSegment | None:
    """Merge two adjacent speech segments when separated by a short pause and within the duration cap."""
    # Never merge across utterance generations (a cancel bumps the generation; merging there
    # would adopt the newer generation and resurrect its segment). Generation 0 means unset
    # (raw-array segments), which is compatible with any generation.
    if prev.utterance_gen and nxt.utterance_gen and prev.utterance_gen != nxt.utterance_gen:
        return None
    if nxt.gap_sec is None or nxt.gap_sec > max_gap_sec:
        return None
    silence_sec = min(max(0.0, nxt.gap_sec), 0.35)
    silence_len = int(round(silence_sec * sample_rate))
    total_samples = len(prev.samples) + silence_len + len(nxt.samples)
    if (total_samples / float(sample_rate)) > max_duration_sec:
        return None
    if silence_len > 0:
        merged = np.concatenate([prev.samples, np.zeros(silence_len, dtype=np.float32), nxt.samples])
    else:
        merged = np.concatenate([prev.samples, nxt.samples])
    return CapturedSegment(
        samples=merged,
        gap_sec=prev.gap_sec,
        start_sample=prev.start_sample,
        utterance_gen=prev.utterance_gen or nxt.utterance_gen,
    )


def _lowercase_continuation_start(text: str) -> str:
    """Lowercase the first Latin letter of a mid-sentence continuation unless it is 'I' or an acronym."""
    if not text:
        return text
    first = text[0]
    if not ("A" <= first <= "Z"):
        return text
    idx = 0
    while idx < len(text) and (text[idx].isalpha() or text[idx] == "'"):
        idx += 1
    lead_word = text[:idx]
    if lead_word == "I" or lead_word.startswith("I'"):
        return text
    upper_count = sum(1 for ch in lead_word if "A" <= ch <= "Z")
    if upper_count >= 2:
        return text
    return first.lower() + text[1:]


def stitch_transcript_pair(
    prev_text: str,
    next_text: str,
    gap_sec: float | None,
    *,
    sentence_pause_sec: float = STITCH_SENTENCE_PAUSE_SEC,
    lowercase_continuation: bool = STITCH_LOWERCASE_CONTINUATION,
) -> tuple[str, str]:
    """Remove a spurious mid-sentence period between independently decoded chunks on short pauses."""
    if not prev_text or not next_text:
        return prev_text, next_text
    if gap_sec is None or gap_sec >= sentence_pause_sec:
        return prev_text, next_text
    if prev_text.endswith(".") and not prev_text.endswith(".."):
        new_prev = prev_text[:-1].rstrip()
        new_next = _lowercase_continuation_start(next_text) if lowercase_continuation else next_text
        return new_prev, new_next
    return prev_text, next_text


def join_stitched_transcripts(
    items: list[tuple[str, float | None]],
    *,
    sentence_pause_sec: float = STITCH_SENTENCE_PAUSE_SEC,
    lowercase_continuation: bool = STITCH_LOWERCASE_CONTINUATION,
) -> str:
    """Join a sequence of (transcript, gap_sec_before_item) pairs with pause-aware stitching."""
    cleaned = [(text.strip(), gap) for text, gap in items if text and text.strip()]
    if not cleaned:
        return ""
    out_parts: list[str] = [cleaned[0][0]]
    for text, gap in cleaned[1:]:
        prev_stitched, next_stitched = stitch_transcript_pair(
            out_parts[-1],
            text,
            gap,
            sentence_pause_sec=sentence_pause_sec,
            lowercase_continuation=lowercase_continuation,
        )
        out_parts[-1] = prev_stitched
        out_parts.append(next_stitched)
    result = out_parts[0]
    for part in out_parts[1:]:
        sep = " " if _needs_trailing_space(result) else ""
        result = f"{result}{sep}{part}"
    return result


def decode_deck_button(pkt: bytes, button: str) -> bool | None:
    """Return pressed state for a Steam Deck button from a 64-byte HID input2 report, or None if unrelated."""
    if len(pkt) < 16 or pkt[2] != 0x09 or pkt[3] != 0x40:
        return None
    mapping = DECK_BUTTON_MAP.get(button)
    if mapping is None:
        return None
    byte_idx, bit_mask = mapping
    return bool(pkt[byte_idx] & bit_mask)


def build_chinese_converter(variant: str):
    """Build an OpenCC converter (e.g. 's2twp', 's2tw', 's2t') or return None if disabled."""
    if not variant or variant in ("none", "off", "0", "false"):
        return None
    if OpenCC is None:
        logger.warning("DICTATION_CHINESE_VARIANT=%s requested, but opencc is not installed", variant)
        return None
    try:
        return OpenCC(variant)
    except Exception as exc:
        logger.warning("Failed to initialize OpenCC(%s): %s", variant, exc)
        return None


def convert_chinese(text: str, converter) -> str:
    if converter is None or not text:
        return text
    return converter.convert(text)


def format_preview_text(raw: str, converter=None, max_chars: int = 90) -> str:
    """Normalize ALL-CAPS English from streaming models, apply OpenCC, and keep the newest spoken tail."""
    text = " ".join(raw.strip().split())
    if not text:
        return ""
    if any("A" <= c <= "Z" for c in text) and not any("a" <= c <= "z" for c in text):
        text = text.lower()
    text = convert_chinese(text, converter)
    if max_chars > 0 and len(text) > max_chars:
        if max_chars <= 1:
            return "…"
        return "…" + text[-(max_chars - 1) :]
    return text


class HudOverlay:
    """Floating Wayland LayerShell HUD pill (never steals keyboard focus).

    Uses the native zero-polling Wayland HUD (wayland_hud.py, ~29 MB RSS, 0% GPU)
    on Wayland with automatic fallback to Qt6/KDE LayerShell (qml6 + hud_overlay.qml).
    When idle_close_sec > 0 (default 60s), the HUD process is spawned lazily on first
    show and terminated after remaining hidden for idle_close_sec so idle RAM drops to 0 MB.
    """

    def __init__(
        self,
        runtime_dir: Path,
        enabled: bool = ENABLE_HUD,
        idle_close_sec: float = HUD_IDLE_CLOSE_SEC,
        on_action: Callable[[str], None] | None = None,
        position: str = HUD_POSITION,
    ) -> None:
        self.state_path = runtime_dir / "hud_state.json"
        self.enabled = enabled
        self.idle_close_sec = max(0.0, idle_close_sec)
        self.on_action = on_action
        self.position = "bottom" if position == "bottom" else "top"
        self.proc: subprocess.Popen | None = None
        self._qml_bin: str | None = None
        self._backend: str = "none"  # "wayland" | "qml6" | "none"
        self._wayland_failed: bool = False
        self._can_spawn = False
        self._lock = threading.Lock()
        self._hide_timer: threading.Timer | None = None
        self._hide_gen: int = 0
        self._idle_close_timer: threading.Timer | None = None
        self._idle_gen: int = 0
        self._expected_exits: set[int] = set()
        self._signal_respawns: int = 0
        self._last_payload: tuple[object, ...] | None = None
        self._closing = False

    def _write_state_json_locked(
        self,
        payload: tuple[bool, str, str, str, bool, bool, int],
    ) -> str:
        visible, state, text, hint, can_clear, can_repaste, rms = payload
        obj: dict[str, object] = {
            "visible": visible,
            "state": state,
            "text": text,
            "hint": hint,
            "can_clear": can_clear,
            "can_repaste": can_repaste,
            "position": getattr(self, "position", "top"),
        }
        if rms >= 0:
            obj["rms"] = rms
        raw = json.dumps(obj, ensure_ascii=False)
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(raw, encoding="utf-8")
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.state_path)
        return raw

    def _dispatch_action_line(self, line: str) -> bool:
        action: str | None = None
        if line.startswith("{"):
            try:
                parsed = json.loads(line)
                if isinstance(parsed, dict) and isinstance(parsed.get("action"), str):
                    action = parsed["action"].strip()
            except Exception:
                pass
        elif "DECKVOX_ACTION:" in line:
            action = line.split("DECKVOX_ACTION:", 1)[1].strip()
        if not action:
            return False
        # Defense in depth: the HUD may only ever request these two actions
        # (a compromised/spoofed HUD child must not reach "quit"/"toggle"/...).
        if action not in ("clear_last", "paste_last"):
            logger.warning("Ignoring disallowed HUD action: %r", action)
            return False
        if self.on_action is not None:
            try:
                self.on_action(action)
            except Exception as exc:
                logger.warning("HUD action callback failed (%s): %s", action, exc)
        return True

    def _watch_stdout(self, proc: subprocess.Popen) -> None:
        try:
            if proc.stdout is None:
                return
            for raw_line in proc.stdout:
                line = raw_line.decode(errors="ignore").strip()
                if line:
                    self._dispatch_action_line(line)
        except Exception:
            pass

    def _push_stdin_locked(self, raw_json: str) -> None:
        if self._backend != "wayland" or self.proc is None or self.proc.stdin is None:
            return
        try:
            self.proc.stdin.write((raw_json + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except OSError:
            pass

    def _watch_stderr_and_exit(self, proc: subprocess.Popen) -> None:
        try:
            if proc.stderr is not None:
                for raw_line in proc.stderr:
                    line = raw_line.decode(errors="ignore").strip()
                    if line and not self._dispatch_action_line(line):
                        logger.debug("HUD stderr: %s", line)
            rc = proc.wait()
            with self._lock:
                expected = proc.pid in self._expected_exits
                self._expected_exits.discard(proc.pid)
                if self.proc is proc:
                    self.proc = None
                if not self._closing and not expected:
                    if rc in (-signal.SIGUSR1, -signal.SIGUSR2, -signal.SIGURG) and self._signal_respawns < 5:
                        self._signal_respawns += 1
                        logger.warning("Floating HUD interrupted by signal (rc=%s); respawning if visible", rc)
                        if self._last_payload is not None and bool(self._last_payload[0]) and self._can_spawn:
                            self._spawn_proc_locked()
                    elif self._backend == "wayland" and self._qml_bin and HUD_QML_PATH.is_file():
                        logger.warning("Native Wayland HUD exited (rc=%s); falling back to qml6 HUD", rc)
                        self._wayland_failed = True
                        self._backend = "qml6"
                        if self._last_payload is not None and bool(self._last_payload[0]) and self._can_spawn:
                            self._spawn_proc_locked()
                    else:
                        logger.warning("Floating HUD exited unexpectedly (rc=%s); falling back to notifications", rc)
                        self.enabled = False
        except Exception:
            pass

    def _spawn_proc_locked(self) -> None:
        """Spawn HUD overlay process; caller must hold self._lock."""
        if not self._can_spawn or self._closing or self.proc is not None:
            return
        disp_env = _detect_display_env()
        has_wayland = "WAYLAND_DISPLAY" in disp_env
        has_x11 = "DISPLAY" in disp_env
        if not has_wayland and not has_x11:
            return

        if has_wayland and HUD_NATIVE_PATH.is_file() and not self._wayland_failed:
            self._backend = "wayland"
        elif self._qml_bin and HUD_QML_PATH.is_file():
            self._backend = "qml6"
        else:
            return

        env = os.environ.copy()
        env.update(disp_env)
        env["DICTATION_HUD_POSITION"] = getattr(self, "position", "top")
        try:
            if self._backend == "wayland":
                proc = subprocess.Popen(
                    [sys.executable, str(HUD_NATIVE_PATH)],
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    start_new_session=True,
                )
                self.proc = proc
                threading.Thread(target=self._watch_stdout, args=(proc,), daemon=True).start()
                threading.Thread(target=self._watch_stderr_and_exit, args=(proc,), daemon=True).start()
                if self._last_payload is not None and len(self._last_payload) >= 4:
                    lp = self._last_payload
                    cc = bool(lp[4]) if len(lp) > 4 else False
                    cr = bool(lp[5]) if len(lp) > 5 else False
                    rms = int(lp[6]) if len(lp) > 6 and isinstance(lp[6], int) else -1
                    raw_obj: dict[str, object] = {
                        "visible": bool(lp[0]),
                        "state": str(lp[1]),
                        "text": str(lp[2]),
                        "hint": str(lp[3]),
                        "can_clear": cc,
                        "can_repaste": cr,
                        "position": getattr(self, "position", "top"),
                    }
                    if rms >= 0:
                        raw_obj["rms"] = rms
                    self._push_stdin_locked(json.dumps(raw_obj, ensure_ascii=False))
                logger.info(
                    "Native Wayland LayerShell HUD started (pid=%d, display=%s, pos=%s, zero-polling)",
                    proc.pid,
                    disp_env["WAYLAND_DISPLAY"],
                    getattr(self, "position", "top"),
                )
                return

            if not self._qml_bin:
                return
            env["QML_XHR_ALLOW_FILE_READ"] = "1"
            env.setdefault("QML_DISABLE_DISK_CACHE", "1")
            env.setdefault("QT_QUICK_BACKEND", "software")
            if has_wayland:
                env.setdefault("QT_QPA_PLATFORM", "wayland")
            proc = subprocess.Popen(
                [self._qml_bin, "--transparent", str(HUD_QML_PATH), "--", str(self.state_path)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            self.proc = proc
            threading.Thread(target=self._watch_stdout, args=(proc,), daemon=True).start()
            threading.Thread(target=self._watch_stderr_and_exit, args=(proc,), daemon=True).start()
            logger.info("Floating Wayland LayerShell HUD started (pid=%d, qml6)", proc.pid)
        except OSError as exc:
            logger.warning("Failed to start HUD overlay: %s", exc)
            self.enabled = False
            self._can_spawn = False

    def _terminate_proc(self, proc: subprocess.Popen) -> None:
        stdin = getattr(proc, "stdin", None)
        if stdin is not None:
            try:
                stdin.close()
            except Exception:
                pass
        try:
            proc.terminate()
            proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _on_idle_close(self, gen: int | None = None) -> None:
        proc: subprocess.Popen | None = None
        with self._lock:
            if gen is not None and gen != self._idle_gen:
                return
            self._idle_close_timer = None
            if self._closing or (self._last_payload is not None and bool(self._last_payload[0])):
                return
            if self.proc is not None:
                proc = self.proc
                self.proc = None
                self._expected_exits.add(proc.pid)
        if proc is not None:
            self._terminate_proc(proc)
            logger.info("Closed idle HUD overlay to reclaim RAM")

    def start(self) -> None:
        if not self.enabled:
            return
        self._qml_bin = shutil.which("qml6")
        has_native = HUD_NATIVE_PATH.is_file()
        has_qml = bool(self._qml_bin and HUD_QML_PATH.is_file())
        if not has_native and not has_qml:
            logger.info("HUD disabled (neither wayland_hud.py nor qml6/hud_overlay.qml available)")
            self.enabled = False
            return

        self._can_spawn = True
        self.update(visible=False, state="idle", text="", hint="")
        disp_env = _detect_display_env()
        if "WAYLAND_DISPLAY" in disp_env and has_native:
            self._backend = "wayland"
        elif has_qml:
            self._backend = "qml6"
        if self.idle_close_sec <= 0 and disp_env:
            with self._lock:
                self._spawn_proc_locked()
        else:
            logger.info(
                "Floating HUD ready in lazy low-RAM mode (backend=%s, pos=%s, idle close=%.0fs)",
                self._backend if disp_env else "auto-detect",
                getattr(self, "position", "top"),
                self.idle_close_sec,
            )

    def update(
        self,
        visible: bool,
        state: str,
        text: str = "",
        hint: str = "",
        auto_clear_sec: float = 0.0,
        can_clear: bool | None = None,
        can_repaste: bool | None = None,
        rms: int | None = None,
    ) -> None:
        with self._lock:
            if not self.enabled or self._closing:
                return
            lp = self._last_payload
            if can_clear is None:
                eff_can_clear = (
                    bool(lp[4])
                    if (visible and state != "idle" and lp is not None and len(lp) > 4)
                    else False
                )
            else:
                eff_can_clear = bool(can_clear) and visible

            if can_repaste is None:
                eff_can_repaste = (
                    bool(lp[5])
                    if (visible and state == "committed" and lp is not None and len(lp) > 5)
                    else False
                )
            else:
                eff_can_repaste = bool(can_repaste) and visible

            if rms is None:
                if visible and state in ("listening", "speaking") and lp is not None and len(lp) > 6 and isinstance(lp[6], int):
                    eff_rms = int(lp[6])
                else:
                    eff_rms = -1
            else:
                eff_rms = int(rms) if (visible and rms >= 0) else -1

            payload = (visible, state, text, hint, eff_can_clear, eff_can_repaste, eff_rms)
            self._hide_gen += 1
            if self._hide_timer is not None:
                self._hide_timer.cancel()
                self._hide_timer = None
            if visible:
                self._idle_gen += 1
                self._signal_respawns = 0
                if self._idle_close_timer is not None:
                    self._idle_close_timer.cancel()
                    self._idle_close_timer = None
            raw_json: str | None = None
            if payload != self._last_payload:
                raw_json = self._write_state_json_locked(payload)
                self._last_payload = payload
            if visible and self._can_spawn and self.proc is None:
                self._spawn_proc_locked()
            elif raw_json is not None:
                self._push_stdin_locked(raw_json)
            if not visible and self._can_spawn and self.idle_close_sec > 0 and self.proc is not None:
                self._idle_gen += 1
                if self._idle_close_timer is not None:
                    self._idle_close_timer.cancel()
                t_idle = threading.Timer(self.idle_close_sec, self._on_idle_close, args=(self._idle_gen,))
                t_idle.daemon = True
                self._idle_close_timer = t_idle
                t_idle.start()
            if auto_clear_sec > 0:
                t = threading.Timer(auto_clear_sec, self._on_auto_clear, args=(self._hide_gen,))
                t.daemon = True
                self._hide_timer = t
                t.start()

    def _on_auto_clear(self, gen: int) -> None:
        with self._lock:
            if gen != self._hide_gen or not self.enabled or self._closing:
                return
            self._hide_timer = None
            payload = (False, "idle", "", "", False, False, -1)
            if payload != self._last_payload:
                raw_json = self._write_state_json_locked(payload)
                self._last_payload = payload
                self._push_stdin_locked(raw_json)
            if self._can_spawn and self.idle_close_sec > 0 and self.proc is not None:
                self._idle_gen += 1
                if self._idle_close_timer is not None:
                    self._idle_close_timer.cancel()
                t_idle = threading.Timer(self.idle_close_sec, self._on_idle_close, args=(self._idle_gen,))
                t_idle.daemon = True
                self._idle_close_timer = t_idle
                t_idle.start()

    def close(self) -> None:
        self._closing = True
        proc: subprocess.Popen | None = None
        with self._lock:
            if self._hide_timer is not None:
                self._hide_timer.cancel()
                self._hide_timer = None
            if self._idle_close_timer is not None:
                self._idle_close_timer.cancel()
                self._idle_close_timer = None
            if self.proc is not None:
                proc = self.proc
                self.proc = None
                self._expected_exits.add(proc.pid)
        if proc is not None:
            self._terminate_proc(proc)
        self.state_path.unlink(missing_ok=True)


class StreamingPreviewer:
    """Stage-1 streaming previewer supporting Streaming Paraformer (preferred) or Zipformer INT8."""

    def __init__(
        self,
        model_dir: Path,
        hud: HudOverlay,
        enabled: bool = ENABLE_LIVE_PREVIEW,
        converter=None,
    ) -> None:
        self.model_dir = model_dir
        self.hud = hud
        self.enabled = enabled
        self.converter = converter
        self.recognizer: sherpa_onnx.OnlineRecognizer | None = None
        self.queue: queue.Queue[tuple[int, object] | None] = queue.Queue(maxsize=96)
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._generation = 0
        self._active = False
        self._last_text = ""

    @property
    def last_text(self) -> str:
        with self._lock:
            return self._last_text

    def _load_recognizer(self) -> sherpa_onnx.OnlineRecognizer | None:
        tokens = self.model_dir / "tokens.txt"
        if not tokens.is_file():
            return None

        para_enc = self.model_dir / "encoder.int8.onnx"
        para_dec = self.model_dir / "decoder.int8.onnx"
        if not (para_enc.is_file() and para_dec.is_file()):
            para_enc = self.model_dir / "encoder.onnx"
            para_dec = self.model_dir / "decoder.onnx"
        if para_enc.is_file() and para_dec.is_file():
            return sherpa_onnx.OnlineRecognizer.from_paraformer(
                tokens=str(tokens),
                encoder=str(para_enc),
                decoder=str(para_dec),
                num_threads=PREVIEW_THREADS,
                provider="cpu",
                decoding_method="greedy_search",
            )

        zip_enc = self.model_dir / "encoder-epoch-99-avg-1.int8.onnx"
        zip_dec = self.model_dir / "decoder-epoch-99-avg-1.int8.onnx"
        zip_join = self.model_dir / "joiner-epoch-99-avg-1.int8.onnx"
        if zip_enc.is_file() and zip_dec.is_file() and zip_join.is_file():
            return sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(tokens),
                encoder=str(zip_enc),
                decoder=str(zip_dec),
                joiner=str(zip_join),
                num_threads=PREVIEW_THREADS,
                provider="cpu",
                decoding_method="greedy_search",
            )
        return None

    def start(self) -> None:
        if not self.enabled:
            return
        t0 = time.perf_counter()
        try:
            self.recognizer = self._load_recognizer()
        except Exception as exc:
            # Corrupt/incompatible model files must not crash daemon startup (which would
            # orphan the already-spawned HUD); disable live preview and continue without it.
            logger.warning("Streaming preview model failed to load (%s); live preview disabled", exc)
            self.recognizer = None
            self.enabled = False
            return
        if self.recognizer is None:
            logger.info("No streaming preview model found in %s; Stage-1 live preview disabled", self.model_dir)
            self.enabled = False
            return
        logger.info(
            "Loaded Stage-1 streaming previewer (%s) in %.2fs | threads=%d",
            self.model_dir.name,
            time.perf_counter() - t0,
            PREVIEW_THREADS,
        )
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def set_active(self, active: bool) -> None:
        with self._lock:
            self._active = active
            self._generation += 1
            self._last_text = ""
            gen = self._generation
        self._clear_and_enqueue_reset(gen)

    def reset(self) -> None:
        with self._lock:
            self._generation += 1
            self._last_text = ""
            gen = self._generation
        self._clear_and_enqueue_reset(gen)

    def _clear_and_enqueue_reset(self, gen: int) -> None:
        if not self.enabled or self.recognizer is None:
            return
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        try:
            self.queue.put_nowait((gen, "RESET"))
        except queue.Full:
            pass

    def push_audio(self, samples: np.ndarray) -> None:
        if not self.enabled or self.recognizer is None:
            return
        with self._lock:
            if not self._active:
                return
            gen = self._generation
        try:
            self.queue.put_nowait((gen, samples))
        except queue.Full:
            pass

    def _is_current(self, gen: int) -> bool:
        with self._lock:
            return self._active and gen == self._generation

    def _loop(self) -> None:
        assert self.recognizer is not None
        try:
            stream = self.recognizer.create_stream()
        except Exception as exc:
            logger.warning("Streaming previewer stream creation failed (%s); live preview disabled", exc)
            self._disable_after_error()
            return
        stream_gen = -1
        frames_since_decode = 0
        while not self.stop_event.is_set():
            try:
                item = self.queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            gen, payload = item
            try:
                if isinstance(payload, str) and payload == "RESET":
                    stream = self.recognizer.create_stream()
                    stream_gen = gen
                    frames_since_decode = 0
                    continue
                if not self._is_current(gen):
                    continue
                if stream_gen != gen:
                    stream = self.recognizer.create_stream()
                    stream_gen = gen
                    frames_since_decode = 0
                if isinstance(payload, np.ndarray):
                    stream.accept_waveform(SAMPLE_RATE, payload)
                    frames_since_decode += 1
                    if frames_since_decode >= 3 or self.queue.empty():
                        frames_since_decode = 0
                        while self.recognizer.is_ready(stream):
                            if not self._is_current(gen):
                                break
                            self.recognizer.decode_stream(stream)
                        if not self._is_current(gen):
                            continue
                        preview = format_preview_text(self.recognizer.get_result(stream), self.converter)
                        if preview:
                            with self._lock:
                                if self._active and gen == self._generation and preview != self._last_text:
                                    self._last_text = preview
                                    try:
                                        self.hud.update(visible=True, state="listening", text=preview)
                                    except Exception:
                                        logger.warning("Preview HUD update failed; continuing preview", exc_info=True)
            except Exception as exc:
                # A recognizer failure must not silently kill this thread while `enabled`
                # stays True (that freezes RMS HUD feedback); disable preview so the
                # daemon falls back to RMS-based HUD updates.
                logger.warning("Streaming previewer failed (%s); live preview disabled", exc)
                self._disable_after_error()
                break

    def _disable_after_error(self) -> None:
        with self._lock:
            self._active = False
            self._generation += 1
            self._last_text = ""
        self.enabled = False

    def close(self) -> None:
        self.set_active(False)
        self.stop_event.set()
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass
        if self.thread is not None:
            self.thread.join(timeout=2.0)


class ContinuousDictationDaemon:
    def __init__(
        self,
        button: str,
        mode: str,
        server_url: str,
        vad_model: Path,
        warm_mic: bool = WARM_MIC,
        preload_button: str = DEFAULT_PRELOAD_BUTTON,
        cancel_button: str = DEFAULT_CANCEL_BUTTON,
    ) -> None:
        btn = button.upper()
        if btn not in VALID_BUTTONS:
            raise ValueError(f"Unsupported button {button!r}; choose from {VALID_BUTTONS}")
        preload_btn = preload_button.upper()
        if preload_btn not in VALID_BUTTONS:
            raise ValueError(f"Unsupported preload_button {preload_button!r}; choose from {VALID_BUTTONS}")
        cancel_btn = cancel_button.upper()
        if cancel_btn not in VALID_BUTTONS:
            raise ValueError(f"Unsupported cancel_button {cancel_button!r}; choose from {VALID_BUTTONS}")
        mode_norm = mode.lower()
        if mode_norm not in VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; choose from {VALID_MODES}")

        self.button = btn
        self.preload_button = preload_btn if preload_btn != btn else "NONE"
        self.cancel_button = cancel_btn if cancel_btn not in (btn, self.preload_button) else "NONE"
        self.mode = mode_norm
        self.server_url = server_url.rstrip("/")
        self.vad_model = vad_model
        self.warm_mic = warm_mic
        self.idle_mic_close_sec = IDLE_MIC_CLOSE_SEC
        self.auto_stop_silence_sec = AUTO_STOP_SILENCE_SEC

        self.runtime_dir, self._owns_runtime_dir = _get_runtime_dir()
        self.pid_file = self.runtime_dir / "dictation.pid"
        self.cli_cmd_file = self.runtime_dir / "cli_command"
        self.history_file = self.runtime_dir / "history.json"
        self.last_transcript_file = self.runtime_dir / "last_transcript.txt"
        self.chime_files = prepare_chimes(self.runtime_dir)
        self.zh_converter = build_chinese_converter(CHINESE_VARIANT)
        if self.zh_converter is not None:
            logger.info("Chinese script conversion enabled: %s", CHINESE_VARIANT)
        self.vocab_aliases: dict[str, str] = dict(VOCABULARY_ALIASES)

        self.stop_event = threading.Event()
        self.cmd_queue: queue.SimpleQueue[str] = queue.SimpleQueue()
        self.hud = HudOverlay(
            self.runtime_dir,
            enabled=ENABLE_HUD,
            on_action=self.cmd_queue.put,
            position=HUD_POSITION,
        )
        self.previewer = StreamingPreviewer(
            PREVIEW_MODEL_DIR,
            self.hud,
            enabled=ENABLE_LIVE_PREVIEW,
            converter=self.zh_converter,
        )
        self.active = False
        self.state_lock = threading.Lock()
        self.preroll: collections.deque[np.ndarray] = collections.deque(maxlen=max(1, PREROLL_FRAMES))
        self._speech_preroll: collections.deque[np.ndarray] = collections.deque(maxlen=8)
        self._in_speech = False
        self._pending_segments = 0
        self._utterance_gen = 0
        self.flush_requested = False
        self._mic_wake_event = threading.Event()
        self._mic_ready_event = threading.Event()
        self._cancel_wake_event = threading.Event()
        self._mic_reader_alive = False
        self._last_dictation_end: float = 0.0
        self._last_speech_ts: float = 0.0
        self._last_vad_end_sample: int | None = None
        self._segment_flush_event = threading.Event()
        self._hid_fd: int | None = None
        self._hybrid_hold_active = False
        self._can_clear_until: float = 0.0

        # Live RMS & dead-mic tracking
        self._last_rms_level: int = -1
        self._last_rms_push_ts: float = 0.0
        self._zero_audio_frames: int = 0
        self._dead_mic_warned: bool = False

        # Transcript history ring buffer & live stitch state
        self.transcript_history: collections.deque[dict[str, object]] = collections.deque(maxlen=HISTORY_MAX_ITEMS)
        self._session_last_text: str = ""
        self._last_pasted_in_terminal: bool = False

        self.debug_dump_dir: Path | None = Path(DEBUG_DUMP_DIR).expanduser() if DEBUG_DUMP_DIR else None
        self._debug_seq: int = 0
        self._debug_lock = threading.Lock()

        # On-demand capture thread controls (when warm_mic=False)
        self.ondemand_thread: threading.Thread | None = None
        self.ondemand_stop = threading.Event()

        self.segment_queue: queue.Queue[CapturedSegment | np.ndarray | None] = queue.Queue(maxsize=16)
        self.kbd = UInputPasteKeyboard()
        self.clipboard = ClipboardBackend()
        self.http = httpx.Client(timeout=60.0)
        self._warmup_http = httpx.Client(timeout=60.0)
        self._restore_timer: threading.Timer | None = None
        self._restore_in_progress: bool = False
        self._saved_clip: ClipboardSnapshot | str | None = None
        self._clip_lock = threading.Lock()
        self._last_pasted_len: int = 0
        self._warmup_lock = threading.Lock()
        self._warmup_in_flight = False

        vad_cfg = sherpa_onnx.VadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(
                model=str(self.vad_model),
                threshold=VAD_THRESHOLD,
                min_silence_duration=MIN_SILENCE_SEC,
                min_speech_duration=MIN_SPEECH_SEC,
                window_size=WINDOW_SIZE,
                max_speech_duration=20.0,
            ),
            sample_rate=SAMPLE_RATE,
            num_threads=1,
            provider="cpu",
        )
        if not vad_cfg.validate():
            raise RuntimeError(f"Invalid Silero VAD config for {self.vad_model}")
        self.vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=60)

    def _listening_hint(self) -> str:
        if getattr(self, "_hybrid_hold_active", False) and self.button != "NONE":
            return f"Hold to speak — release {self.button} to send"
        cancel_btn = getattr(self, "cancel_button", "NONE")
        if self.button != "NONE" and cancel_btn != "NONE":
            return f"Listening... ({self.button} stop · {cancel_btn} cancel)"
        if self.button != "NONE":
            return f"Listening... ({self.button} to stop)"
        return "Listening..."

    def _emit_haptic(self, kind: str) -> None:
        trigger_deck_haptic(getattr(self, "_hid_fd", None), kind=kind, enabled=ENABLE_HAPTICS)

    def _is_terminal_focused(self) -> bool:
        try:
            return is_terminal_window_class(detect_active_window_class())
        except Exception:
            return False

    def _resolve_paste_shift(self, is_terminal: bool) -> bool:
        if PASTE_WITH_SHIFT or PASTE_SHORTCUT in ("ctrl_shift_v", "shift", "true", "1"):
            return True
        if PASTE_SHORTCUT in ("ctrl_v", "false", "0"):
            return False
        return is_terminal

    def _record_transcript_history(self, text: str) -> None:
        clean = text.strip()
        if not clean:
            return
        hist = getattr(self, "transcript_history", None)
        if hist is None:
            hist = collections.deque(maxlen=HISTORY_MAX_ITEMS)
            self.transcript_history = hist
        hist.append({"ts": datetime.datetime.now().isoformat(timespec="seconds"), "text": clean})

        rt_dir = getattr(self, "runtime_dir", None)
        if rt_dir is None or not Path(rt_dir).is_dir():
            return
        try:
            h_path = getattr(self, "history_file", Path(rt_dir) / "history.json")
            tmp_h = h_path.with_suffix(".json.tmp")
            tmp_h.write_text(json.dumps(list(hist), ensure_ascii=False), encoding="utf-8")
            os.chmod(tmp_h, 0o600)
            os.replace(tmp_h, h_path)

            l_path = getattr(self, "last_transcript_file", Path(rt_dir) / "last_transcript.txt")
            tmp_l = l_path.with_suffix(".txt.tmp")
            tmp_l.write_text(clean, encoding="utf-8")
            os.chmod(tmp_l, 0o600)
            os.replace(tmp_l, l_path)
        except OSError as exc:
            logger.debug("Could not persist runtime transcript history: %s", exc)

    def _safe_flush_vad(self) -> None:
        """Flush VAD + drain segments without ever killing the calling capture thread."""
        try:
            self.vad.flush()
            self._drain_vad_segments()
        except Exception:
            logger.exception("VAD flush failed; continuing capture")

    def _decrement_pending(self, seg: CapturedSegment | None = None) -> None:
        """Decrement _pending_segments for `seg` exactly once, generation-scoped.

        A stale segment (older utterance generation, already zeroed by cancel/start)
        must not steal the pending count of a newer utterance, and the worker's
        exception handler must not double-decrement a segment whose success path
        already accounted for it.
        """
        with self.state_lock:
            if seg is not None:
                if not getattr(seg, "counted", True):
                    return
                seg.counted = False
                if seg.utterance_gen != getattr(self, "_utterance_gen", 0):
                    return
            self._pending_segments = max(0, self._pending_segments - 1)

    def _enqueue_segment(self, samples: CapturedSegment | np.ndarray) -> int:
        """Enqueue an audio segment, evicting the oldest if full. Returns number of evicted items."""
        evicted = 0
        while True:
            try:
                self.segment_queue.put_nowait(samples)
                return evicted
            except queue.Full:
                try:
                    self.segment_queue.get_nowait()
                    evicted += 1
                    logger.warning("ASR queue full; evicted oldest pending segment")
                except queue.Empty:
                    return evicted

    def _feed_active_frame(self, samples: np.ndarray) -> None:
        """Feed a frame to Silero VAD, update live RMS / dead-mic feedback, and gate Stage-1 preview."""
        rms_lvl, is_zero = compute_rms_level(samples)
        if is_zero:
            self._zero_audio_frames = getattr(self, "_zero_audio_frames", 0) + 1
        else:
            self._zero_audio_frames = 0
            self._dead_mic_warned = False

        self.vad.accept_waveform(samples)
        speech_now = self.vad.is_speech_detected()
        was_in_speech = self._in_speech
        now_ts = time.monotonic()

        if speech_now:
            self._last_speech_ts = now_ts
            if not was_in_speech:
                self._in_speech = True
                if self.previewer.enabled:
                    for pre in self._speech_preroll:
                        self.previewer.push_audio(pre)
                    self._speech_preroll.clear()
                else:
                    self._last_rms_level = rms_lvl
                    self._last_rms_push_ts = now_ts
                    self.hud.update(visible=True, state="speaking", text="", hint="Hearing you...", rms=rms_lvl)
            elif not self.previewer.enabled and (
                rms_lvl != getattr(self, "_last_rms_level", -1)
                and (now_ts - getattr(self, "_last_rms_push_ts", 0.0)) >= 0.08
            ):
                self._last_rms_level = rms_lvl
                self._last_rms_push_ts = now_ts
                self.hud.update(visible=True, state="speaking", text="", hint="Hearing you...", rms=rms_lvl)
            if self.previewer.enabled:
                self.previewer.push_audio(samples)
        else:
            self._in_speech = False
            if self.previewer.enabled:
                self._speech_preroll.append(samples)

        self._drain_vad_segments()

        if self._pending_segments == 0 and not speech_now:
            dead_frames_thresh = int(round((DEAD_MIC_WARN_SEC * SAMPLE_RATE) / WINDOW_SIZE)) if DEAD_MIC_WARN_SEC > 0 else 0
            if (
                dead_frames_thresh > 0
                and getattr(self, "_zero_audio_frames", 0) >= dead_frames_thresh
                and not getattr(self, "_dead_mic_warned", False)
            ):
                self._dead_mic_warned = True
                self._last_rms_level = 0
                self._last_rms_push_ts = now_ts
                self.hud.update(
                    visible=True,
                    state="listening",
                    text="",
                    hint="Mic muted? (0 dB — check PipeWire input)",
                    rms=0,
                )
            elif was_in_speech:
                self._last_rms_level = rms_lvl
                self._last_rms_push_ts = now_ts
                self.hud.update(visible=True, state="listening", text="", hint=self._listening_hint(), rms=rms_lvl)
            elif (
                not getattr(self, "_dead_mic_warned", False)
                and rms_lvl != getattr(self, "_last_rms_level", -1)
                and (now_ts - getattr(self, "_last_rms_push_ts", 0.0)) >= 0.08
            ):
                self._last_rms_level = rms_lvl
                self._last_rms_push_ts = now_ts
                self.hud.update(visible=True, state="listening", text="", hint=self._listening_hint(), rms=rms_lvl)

    def _dump_debug_segment(
        self,
        samples: np.ndarray,
        *,
        duration_sec: float,
        gap_sec: float | None,
        discarded: bool = False,
        raw_text: str | None = None,
        final_text: str | None = None,
        latency_ms: float | None = None,
        rtf: float | None = None,
    ) -> Path | None:
        dump_dir = getattr(self, "debug_dump_dir", None)
        if dump_dir is None:
            return None
        debug_lock = getattr(self, "_debug_lock", None)
        if debug_lock is None:
            debug_lock = threading.Lock()
            self._debug_lock = debug_lock
        try:
            with debug_lock:
                dump_dir.mkdir(parents=True, exist_ok=True)
                seq = getattr(self, "_debug_seq", 0) + 1
                self._debug_seq = seq
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                suffix = "_discarded" if discarded else ""
                wav_name = f"seg_{ts}_{seq:04d}{suffix}.wav"
                wav_path = dump_dir / wav_name
                sf.write(str(wav_path), samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
                record = {
                    "ts": ts,
                    "seq": seq,
                    "wav": wav_name,
                    "duration_sec": round(duration_sec, 3),
                    "gap_sec": gap_sec,
                    "discarded": discarded,
                    "raw_text": raw_text,
                    "final_text": final_text,
                    "latency_ms": latency_ms,
                    "rtf": rtf,
                }
                with (dump_dir / "segments.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            logger.info(
                "Debug dump: %s | dur=%.3fs | gap=%s | discarded=%s | text=%r",
                wav_name,
                duration_sec,
                f"{gap_sec:.3f}s" if gap_sec is not None else "none",
                discarded,
                final_text if final_text is not None else raw_text,
            )
            return wav_path
        except Exception as exc:
            logger.warning("Debug dump failed: %s", exc)
            return None

    def _drain_vad_segments(self) -> None:
        min_samples = int(round(SAMPLE_RATE * MIN_SEGMENT_SEC))
        last_end = getattr(self, "_last_vad_end_sample", None)
        cur_gen = getattr(self, "_utterance_gen", 0)
        while not self.vad.empty():
            front = self.vad.front
            seg_start = getattr(front, "start", None)
            samples = np.array(front.samples, dtype=np.float32)
            self.vad.pop()
            dur_sec = len(samples) / float(SAMPLE_RATE)
            gap_sec: float | None = None
            if seg_start is not None:
                if last_end is not None and seg_start >= last_end:
                    gap_sec = round((seg_start - last_end) / float(SAMPLE_RATE), 3)
                last_end = seg_start + len(samples)
                self._last_vad_end_sample = last_end
            if len(samples) >= min_samples:
                last_preview = self.previewer.last_text
                self.previewer.reset()
                self._in_speech = False
                self._speech_preroll.clear()
                seg = CapturedSegment(
                    samples=samples,
                    gap_sec=gap_sec,
                    start_sample=seg_start,
                    utterance_gen=cur_gen,
                )
                evicted = self._enqueue_segment(seg)
                self._pending_segments = max(0, self._pending_segments - evicted) + 1
                busy_label = last_preview or ("Polishing..." if self.previewer.enabled else "Transcribing...")
                self.hud.update(visible=True, state="polishing", text=busy_label, rms=-1)
            else:
                logger.debug("Discarded short VAD segment (%.3fs < %.3fs)", dur_sec, MIN_SEGMENT_SEC)
                self._dump_debug_segment(samples, duration_sec=dur_sec, gap_sec=gap_sec, discarded=True)

    def _trigger_model_warmup(self, show_ready_toast: bool = False) -> None:
        """Hot-load the ASR model asynchronously so loading overlaps with speaking."""
        with self._warmup_lock:
            if self._warmup_in_flight:
                return
            self._warmup_in_flight = True

        warmup_done = False
        shown_loading = False

        def _show_loading_hint() -> None:
            nonlocal shown_loading
            with self._warmup_lock:
                if warmup_done or self.stop_event.is_set():
                    return
                with self.state_lock:
                    still_active = self.active
                    in_speech = self._in_speech
                    pending = self._pending_segments
                if in_speech or pending > 0:
                    return
                if not show_ready_toast and not still_active:
                    return
                shown_loading = True
                hint = (
                    "Loading ASR model... (speak anytime)"
                    if still_active
                    else "Loading ASR model..."
                )
                self.hud.update(visible=True, state="loading", text="", hint=hint)

        loading_timer = threading.Timer(0.35, _show_loading_hint)
        loading_timer.daemon = True
        loading_timer.start()

        def _run() -> None:
            nonlocal warmup_done
            try:
                resp = self._warmup_http.post(f"{self.server_url}/v1/models/load", headers=_server_auth_headers())
                resp.raise_for_status()
                data = resp.json()
                already = bool(data.get("already_loaded"))
                if not already:
                    logger.info(
                        "ASR model hot-loaded in %ss (rss=%s MB)",
                        data.get("load_seconds"),
                        data.get("current_rss_mb"),
                    )
                loading_timer.cancel()
                with self._warmup_lock:
                    warmup_done = True
                    was_shown = shown_loading
                with self.state_lock:
                    still_active = self.active
                    in_speech = self._in_speech
                    pending = self._pending_segments
                if still_active and was_shown and not in_speech and pending == 0:
                    self.hud.update(visible=True, state="listening", text="", hint=self._listening_hint())
                elif show_ready_toast and not still_active and not in_speech and pending == 0:
                    label = "ASR ready" if already else f"ASR ready ({data.get('load_seconds', 0)}s)"
                    self.hud.update(visible=True, state="committed", text=label, auto_clear_sec=1.2)
                elif was_shown and not still_active and not in_speech and pending == 0:
                    self.hud.update(visible=False, state="idle", text="", hint="")
            except Exception as exc:
                loading_timer.cancel()
                with self._warmup_lock:
                    warmup_done = True
                    was_shown = shown_loading
                logger.warning("ASR model hot-load failed: %s", exc)
                with self.state_lock:
                    in_speech = self._in_speech
                    pending = self._pending_segments
                if (was_shown or show_ready_toast) and not in_speech and pending == 0:
                    self.hud.update(visible=True, state="error", text="ASR load failed", auto_clear_sec=2.5)
                if show_ready_toast and not self.hud.enabled:
                    notify("Deckvox", f"ASR load failed: {exc}")
            finally:
                with self._warmup_lock:
                    self._warmup_in_flight = False

        threading.Thread(target=_run, daemon=True).start()

    def start_dictation(self) -> None:
        changed = False
        with self.state_lock:
            if not self.active:
                self.vad.reset()
                self._in_speech = False
                self._speech_preroll.clear()
                self._last_speech_ts = time.monotonic()
                self._last_vad_end_sample = None
                self._session_last_text = ""
                self._pending_segments = 0
                if getattr(self, "_utterance_gen", 0) == 0:
                    self._utterance_gen = 1
                self._zero_audio_frames = 0
                self._dead_mic_warned = False
                self._last_rms_level = -1
                self._can_clear_until = 0.0
                cancel_wake = getattr(self, "_cancel_wake_event", None)
                if cancel_wake is not None:
                    cancel_wake.clear()
                flush_ev = getattr(self, "_segment_flush_event", None)
                if flush_ev is not None:
                    flush_ev.clear()
                self.previewer.set_active(True)
                if self.warm_mic:
                    for frame in self.preroll:
                        self._feed_active_frame(frame)
                    self.preroll.clear()
                    self._mic_wake_event.set()
                else:
                    self.ondemand_stop.clear()
                    self.ondemand_thread = threading.Thread(target=self._ondemand_capture_loop, daemon=True)
                    self.ondemand_thread.start()
                self.flush_requested = False
                self.active = True
                changed = True
        if changed:
            logger.info("Dictation ON")
            self._emit_haptic("start")
            self._trigger_model_warmup(show_ready_toast=False)
            if (
                self.warm_mic
                and getattr(self, "_mic_reader_alive", False)
                and not self._mic_ready_event.is_set()
            ):
                self.hud.update(visible=True, state="loading", text="", hint="Waking microphone...", can_clear=False)
                # Interruptible 50 ms polling. Each poll scans the whole command queue
                # (drain-and-requeue preserving order) for a stop/cancel/toggle: only those
                # abort the start, and the aborting command is CONSUMED by the rollback
                # (otherwise a queued "toggle" would be reprocessed afterwards and turn
                # dictation straight back on). Unrelated commands stay queued in order and
                # run right after the start completes normally.
                deadline = time.monotonic() + 1.5
                stop_ev = getattr(self, "stop_event", None)
                cancel_wake = getattr(self, "_cancel_wake_event", None)
                cmd_q = getattr(self, "cmd_queue", None)
                rollback = False
                while time.monotonic() < deadline:
                    if self._mic_ready_event.wait(timeout=0.04):
                        break
                    if (stop_ev is not None and stop_ev.is_set()) or (
                        cancel_wake is not None and cancel_wake.is_set()
                    ):
                        break
                    if cmd_q is not None:
                        drained: list[str] = []
                        while True:
                            try:
                                drained.append(cmd_q.get_nowait())
                            except Exception:
                                break
                        abort_at = next(
                            (i for i, c in enumerate(drained) if c in ("stop", "cancel", "toggle")),
                            None,
                        )
                        for i, queued in enumerate(drained):
                            if abort_at is not None and i == abort_at:
                                continue  # consumed by the rollback below
                            cmd_q.put(queued)
                        if abort_at is not None:
                            rollback = True
                            break
                if stop_ev is not None and stop_ev.is_set():
                    return
                if rollback:
                    # Roll back like cancel_dictation: no pending audio from the aborted
                    # wake may survive to be transcribed/pasted afterwards.
                    with self.state_lock:
                        self.active = False
                        self._in_speech = False
                        self._speech_preroll.clear()
                        self._pending_segments = 0
                        self._utterance_gen = getattr(self, "_utterance_gen", 0) + 1
                        self._session_last_text = ""
                        if hasattr(self, "vad") and self.vad is not None:
                            self.vad.reset()
                        self.previewer.set_active(False)
                    while not self.segment_queue.empty():
                        try:
                            queued_seg = self.segment_queue.get_nowait()
                            if queued_seg is None:
                                self.segment_queue.put_nowait(None)
                                break
                        except Exception:
                            break
                    flush_ev = getattr(self, "_segment_flush_event", None)
                    if flush_ev is not None:
                        flush_ev.set()
                    self.hud.update(visible=False, state="idle", text="", hint="")
                    return
                if not self._mic_ready_event.is_set():
                    logger.warning("Timed out waiting for PipeWire mic stream to deliver first audio frame")
            with self.state_lock:
                if not self.active:
                    return
            play_chime(self.chime_files, rising=True)
            self._last_pasted_len = 0
            hint = self._listening_hint()
            self.hud.update(visible=True, state="listening", text="", hint=hint, can_clear=False, can_repaste=False)
            if not self.hud.enabled:
                notify("Dictation ON", hint)

    def stop_dictation(self, reason: str = "manual") -> None:
        changed = False
        thread_to_join: threading.Thread | None = None
        cancel_wake = getattr(self, "_cancel_wake_event", None)
        if cancel_wake is not None:
            cancel_wake.set()
        with self.state_lock:
            self._hybrid_hold_active = False
            if self.active:
                self.active = False
                self._in_speech = False
                self._speech_preroll.clear()
                self._last_dictation_end = time.monotonic()
                flush_ev = getattr(self, "_segment_flush_event", None)
                if flush_ev is not None:
                    flush_ev.set()
                self.previewer.set_active(False)
                if self.warm_mic:
                    if hasattr(self, "vad") and self.vad is not None:
                        self._safe_flush_vad()
                    self.flush_requested = False
                else:
                    self.ondemand_stop.set()
                    thread_to_join = self.ondemand_thread
                    self.ondemand_thread = None
                changed = True
        if thread_to_join is not None and thread_to_join.is_alive():
            thread_to_join.join(timeout=3.0)
        if changed:
            logger.info("Dictation OFF (%s)", reason)
            play_chime(self.chime_files, rising=False)
            with self.state_lock:
                has_pending = self._pending_segments > 0 or not self.segment_queue.empty()
            if not has_pending:
                if reason == "auto_silence":
                    self.hud.update(visible=True, state="command", text="⏸ Paused (idle silence)", auto_clear_sec=1.5)
                else:
                    self.hud.update(visible=False, state="idle", text="", hint="")
            if not self.hud.enabled:
                notify("Dictation OFF", "Paused (idle silence)" if reason == "auto_silence" else "Paused")

    def cancel_dictation(self) -> None:
        """Non-destructively abort active speech and in-flight ASR without touching clipboard or cursor."""
        thread_to_join: threading.Thread | None = None
        cancel_wake = getattr(self, "_cancel_wake_event", None)
        if cancel_wake is not None:
            cancel_wake.set()
        was_busy = False
        with self.state_lock:
            self._hybrid_hold_active = False
            self._utterance_gen = getattr(self, "_utterance_gen", 0) + 1
            was_busy = self.active or self._pending_segments > 0 or not self.segment_queue.empty()
            self.active = False
            self._in_speech = False
            self._speech_preroll.clear()
            self._session_last_text = ""
            self._pending_segments = 0
            self._last_dictation_end = time.monotonic()
            flush_ev = getattr(self, "_segment_flush_event", None)
            if flush_ev is not None:
                flush_ev.set()
            self.previewer.set_active(False)
            if hasattr(self, "vad") and self.vad is not None:
                self.vad.reset()
            if not self.warm_mic and self.ondemand_thread is not None:
                self.ondemand_stop.set()
                thread_to_join = self.ondemand_thread
                self.ondemand_thread = None

        while not self.segment_queue.empty():
            try:
                peek = self.segment_queue.get_nowait()
                if peek is None:
                    self.segment_queue.put_nowait(None)
                    break
            except queue.Empty:
                break

        if thread_to_join is not None and thread_to_join.is_alive():
            thread_to_join.join(timeout=2.0)

        if was_busy:
            logger.info("Dictation CANCELLED (dropped audio buffer & pending ASR)")
            self._emit_haptic("cancel")
            self.hud.update(
                visible=True,
                state="error",
                text="✕ Cancelled",
                auto_clear_sec=0.9,
                can_clear=False,
                can_repaste=False,
                rms=-1,
            )

    def toggle_dictation(self) -> None:
        with self.state_lock:
            is_active = self.active
        if is_active:
            self.stop_dictation()
        else:
            self.start_dictation()

    def _delete_pasted_chars(self, pasted_len: int, in_terminal: bool) -> bool:
        """Delete `pasted_len` characters with backspaces, in batches until fully consumed.

        NEVER emits Ctrl+Z: terminal detection can miss a terminal (unknown window class or
        a failed detection), and Ctrl+Z in a shell suspends the foreground job (SIGTSTP) —
        the exact failure this exists to prevent. Backspacing is always safe; the
        `in_terminal` argument is kept for signature compatibility/logging only.
        """
        if pasted_len <= 0 or not self.kbd.available:
            return False
        remaining = pasted_len
        while remaining > 0:
            batch = min(remaining, 1000)
            self.kbd.send_key("backspace", repeat=batch)
            remaining -= batch
        return True

    def clear_last_segment(self) -> None:
        """Delete the last pasted segment from the target app and keep listening cleanly."""
        deleted = False
        clip_lock = getattr(self, "_clip_lock", None)
        if clip_lock is not None:
            with clip_lock:
                pasted_len = self._last_pasted_len
                in_term = getattr(self, "_last_pasted_in_terminal", False)
                self._last_pasted_len = 0
        else:
            pasted_len = self._last_pasted_len
            in_term = getattr(self, "_last_pasted_in_terminal", False)
            self._last_pasted_len = 0

        self._can_clear_until = 0.0
        self._session_last_text = ""

        if pasted_len > 0:
            if self.kbd.available:
                eff_terminal = in_term or self._is_terminal_focused()
                deleted = self._delete_pasted_chars(pasted_len, eff_terminal)
            else:
                logger.warning("Cannot clear last segment without /dev/uinput")

        with self.state_lock:
            still_active = self.active
            if hasattr(self, "vad") and self.vad is not None:
                self.vad.reset()
            self._in_speech = False
            self._speech_preroll.clear()
            self._last_vad_end_sample = None
            self._last_speech_ts = time.monotonic()

        if deleted:
            self._emit_haptic("cancel")
            logger.info("HUD Clear pill: deleted last pasted segment")
        if still_active:
            self.hud.update(
                visible=True,
                state="listening",
                text="",
                hint="Cleared — speak again",
                can_clear=False,
                can_repaste=False,
            )
        else:
            self.hud.update(
                visible=True,
                state="command",
                text="Cleared last segment",
                auto_clear_sec=1.0,
                can_clear=False,
                can_repaste=False,
            )

    def paste_last_transcript(self) -> bool:
        """Re-paste the most recent finalized transcript from the 10-item ring buffer."""
        hist = getattr(self, "transcript_history", None)
        last_text = ""
        if hist:
            last_entry = hist[-1]
            last_text = str(last_entry.get("text") or "") if isinstance(last_entry, dict) else str(last_entry)
        if not last_text:
            l_path = getattr(self, "last_transcript_file", None)
            if l_path is not None and Path(l_path).is_file():
                try:
                    last_text = Path(l_path).read_text(encoding="utf-8").strip()
                except OSError:
                    last_text = ""
        if not last_text:
            self.hud.update(
                visible=True,
                state="error",
                text="No recent transcript to paste",
                auto_clear_sec=1.4,
                can_clear=False,
                can_repaste=False,
            )
            return False

        pasted_ok = self._paste_text(last_text, record_history=False)
        # The re-paste changed the document tail; any stale stitch basis is invalid now.
        self._session_last_text = ""
        if not pasted_ok:
            self.hud.update(
                visible=True,
                state="error",
                text="Paste failed",
                auto_clear_sec=1.4,
                can_clear=False,
                can_repaste=False,
            )
            return False
        self._emit_haptic("command")
        with self.state_lock:
            still_active = self.active
        can_clear = getattr(self, "_last_pasted_len", 0) > 0
        if can_clear and not still_active:
            self._can_clear_until = time.monotonic() + HUD_COMMIT_HOLD_SEC
        self.hud.update(
            visible=True,
            state="committed",
            text=last_text,
            auto_clear_sec=0.0 if still_active else (HUD_COMMIT_HOLD_SEC if can_clear else 1.4),
            can_clear=can_clear,
            can_repaste=True,
        )
        return True

    def _spawn_pw_record(self) -> subprocess.Popen | None:
        pw_record = shutil.which("pw-record")
        if not pw_record:
            logger.error("'pw-record' not found on PATH; cannot capture microphone audio")
            return None
        env = os.environ.copy()
        env["PIPEWIRE_LATENCY"] = f"{WINDOW_SIZE}/{SAMPLE_RATE}"
        try:
            return subprocess.Popen(
                [pw_record, f"--rate={SAMPLE_RATE}", "--channels=1", "--format=s16", "-"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            logger.error("Failed to start pw-record: %s", exc)
            return None

    def _ondemand_capture_loop(self) -> None:
        proc = self._spawn_pw_record()
        if proc is None or proc.stdout is None:
            return
        fd = proc.stdout.fileno()
        bytes_per_window = WINDOW_SIZE * 2
        buf = bytearray()
        flush_on_exit = True
        try:
            while not self.ondemand_stop.is_set() and not self.stop_event.is_set():
                r, _, _ = select.select([fd], [], [], 0.1)
                if not r:
                    continue
                chunk = os.read(fd, 4096)
                if not chunk:
                    break
                buf.extend(chunk)
                while len(buf) >= bytes_per_window:
                    raw = bytes(buf[:bytes_per_window])
                    del buf[:bytes_per_window]
                    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    with self.state_lock:
                        if self.active:
                            try:
                                self._feed_active_frame(samples)
                            except Exception:
                                logger.exception("Error processing mic frame; continuing")
                        else:
                            flush_on_exit = False
                            break
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                proc.kill()
            if flush_on_exit:
                with self.state_lock:
                    self._safe_flush_vad()

    def _warm_audio_reader_loop(self) -> None:
        self._mic_reader_alive = True
        bytes_per_window = WINDOW_SIZE * 2
        if self.idle_mic_close_sec > 0:
            logger.info(
                "Warm PipeWire mic stream in lazy idle-close mode (auto-close after %.0fs idle)",
                self.idle_mic_close_sec,
            )
        try:
            while not self.stop_event.is_set():
                self._mic_ready_event.clear()
                if self.idle_mic_close_sec > 0:
                    while not self.stop_event.is_set():
                        with self.state_lock:
                            if self.active:
                                break
                        self._mic_wake_event.wait(timeout=0.5)
                        self._mic_wake_event.clear()
                    if self.stop_event.is_set():
                        break

                proc = self._spawn_pw_record()
                if proc is None or proc.stdout is None:
                    time.sleep(2.0)
                    continue
                fd = proc.stdout.fileno()
                buf = bytearray()
                logger.info("Warm low-latency PipeWire mic stream ready (%d ms pre-roll)", PREROLL_FRAMES * 32)
                closed_for_idle = False
                try:
                    while not self.stop_event.is_set():
                        r, _, _ = select.select([fd], [], [], 0.1)
                        if not r:
                            with self.state_lock:
                                if self.flush_requested:
                                    self.flush_requested = False
                                    self._safe_flush_vad()
                                elif (
                                    not self.active
                                    and self.idle_mic_close_sec > 0
                                    and self._last_dictation_end > 0
                                    and (time.monotonic() - self._last_dictation_end) >= self.idle_mic_close_sec
                                ):
                                    self.preroll.clear()
                                    self._mic_wake_event.clear()
                                    closed_for_idle = True
                                    break
                            continue
                        try:
                            chunk = os.read(fd, 4096)
                        except OSError as exc:
                            logger.warning("Mic stream read failed (%s); restarting capture", exc)
                            break
                        if not chunk:
                            break
                        if not self._mic_ready_event.is_set():
                            self._mic_ready_event.set()
                        buf.extend(chunk)
                        while len(buf) >= bytes_per_window:
                            raw = bytes(buf[:bytes_per_window])
                            del buf[:bytes_per_window]
                            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                            with self.state_lock:
                                if self.active:
                                    try:
                                        self._feed_active_frame(samples)
                                    except Exception:
                                        # One bad frame (HUD write, VAD, ...) must never kill
                                        # the reader thread for the rest of the process.
                                        logger.exception("Error processing mic frame; continuing")
                                else:
                                    if self.flush_requested:
                                        self.flush_requested = False
                                        self._safe_flush_vad()
                                    elif (
                                        self.idle_mic_close_sec > 0
                                        and self._last_dictation_end > 0
                                        and (time.monotonic() - self._last_dictation_end) >= self.idle_mic_close_sec
                                    ):
                                        self.preroll.clear()
                                        self._mic_wake_event.clear()
                                        closed_for_idle = True
                                        break
                                    self.preroll.append(samples)
                        if closed_for_idle:
                            break
                finally:
                    self._mic_ready_event.clear()
                    try:
                        proc.terminate()
                        proc.wait(timeout=2.0)
                    except Exception:
                        proc.kill()
                if closed_for_idle:
                    logger.info("Closed idle PipeWire mic stream (Bluetooth A2DP & power saved)")
                elif not self.stop_event.is_set():
                    time.sleep(1.0)
        finally:
            self._mic_reader_alive = False
            self._mic_ready_event.clear()

    def _restore_clipboard_later(self) -> None:
        with self._clip_lock:
            saved = self._saved_clip
            timer = self._restore_timer
            if saved is None:
                self._restore_timer = None
                return
            self._restore_in_progress = True
        try:
            self.clipboard.restore(saved)
        finally:
            with self._clip_lock:
                self._restore_in_progress = False
                if self._saved_clip is saved:
                    self._saved_clip = None
                if self._restore_timer is timer:
                    self._restore_timer = None

    def _run_single_voice_action(self, action: voice_commands.VoiceAction) -> bool:
        """Execute one VoiceAction. Returns True if dictation stop/cancel was requested."""
        if action.kind == "stop_dictation":
            self.cmd_queue.put("stop")
            return True
        if action.kind == "cancel_dictation":
            self.cmd_queue.put("cancel")
            return True
        if action.kind == "paste_last":
            # On failure: stop the chain here (True = stopped) so later actions don't run
            # and the error toast isn't overwritten with a success summary.
            return not self.paste_last_transcript()
        if not self.kbd.available:
            logger.warning("Cannot execute voice command %r without /dev/uinput", action.label)
            return False
        self._session_last_text = ""
        if action.kind == "key":
            if action.ctrl and action.key in ("c", "x"):
                with self._clip_lock:
                    if self._restore_timer is not None:
                        self._restore_timer.cancel()
                        self._restore_timer = None
                    self._saved_clip = None
            self.kbd.send_key(action.key, ctrl=action.ctrl, shift=action.shift, repeat=action.repeat)
            if action.key == "backspace" and not action.ctrl:
                self._last_pasted_len = max(0, self._last_pasted_len - action.repeat)
            else:
                self._last_pasted_len = 0
        elif action.kind == "delete_last":
            # Fail-safe: never fall back to a bare Ctrl+Z "undo" in whatever app is focused
            # (a terminal would suspend its foreground job). With nothing tracked as pasted,
            # there is nothing safe to delete.
            if self._last_pasted_len > 0:
                in_term = getattr(self, "_last_pasted_in_terminal", False) or self._is_terminal_focused()
                self._delete_pasted_chars(self._last_pasted_len, in_term)
            self._last_pasted_len = 0
        elif action.kind == "clear_all":
            self.kbd.send_key("a", ctrl=True)
            time.sleep(0.03)
            self.kbd.send_key("backspace")
            self._last_pasted_len = 0
        elif action.kind == "copy_all":
            with self._clip_lock:
                if self._restore_timer is not None:
                    self._restore_timer.cancel()
                    self._restore_timer = None
                self._saved_clip = None
            self.kbd.send_key("a", ctrl=True)
            time.sleep(0.03)
            self.kbd.send_key("c", ctrl=True)
        elif action.kind == "delete_line":
            self.kbd.send_key("end")
            time.sleep(0.02)
            self.kbd.send_key("home", shift=True)
            time.sleep(0.02)
            self.kbd.send_key("backspace")
            self._last_pasted_len = 0
        return False

    def _execute_voice_actions(self, actions: list[voice_commands.VoiceAction]) -> None:
        labels = [convert_chinese(a.label, self.zh_converter) for a in actions]
        summary = " → ".join(labels)
        logger.info("Voice command: %s", summary)
        self._emit_haptic("command")

        stopped = False
        for idx, action in enumerate(actions):
            if idx > 0:
                time.sleep(0.045)
            if self._run_single_voice_action(action):
                stopped = True
                break

        if stopped:
            return

        with self.state_lock:
            still_active = self.active
            in_speech = self._in_speech
        if not in_speech:
            self.hud.update(
                visible=True,
                state="command",
                text=summary,
                auto_clear_sec=0.0 if still_active else 1.2,
                can_clear=getattr(self, "_last_pasted_len", 0) > 0,
            )

    def _schedule_clip_restore(self) -> None:
        """Schedule restoring the pre-paste clipboard snapshot (if any) exactly once."""
        if not RESTORE_CLIPBOARD:
            return
        with self._clip_lock:
            if self._saved_clip is not None and self._restore_timer is None:
                timer = threading.Timer(0.35, self._restore_clipboard_later)
                timer.daemon = True
                self._restore_timer = timer
                timer.start()

    def _paste_text(
        self,
        text: str,
        *,
        record_history: bool = True,
        leading_backspaces: int = 0,
    ) -> bool:
        """Paste via clipboard + uinput. Returns True when the text reached the clipboard.

        Clipboard lifecycle (single exit discipline): every path after a snapshot is taken
        either schedules the restore timer or explicitly clears the saved snapshot, so the
        original clipboard is never silently stranded (which made the *next* paste snapshot
        the previous transcript as if it were the user's own clipboard). History is recorded
        only after the clipboard write succeeds, and _last_pasted_len describes only a paste
        that actually happened.
        """
        is_pure_punct = bool(text) and all(
            unicodedata.category(ch).startswith("P") or ch in "\n\r\t" for ch in text
        )
        out_text = text if is_pure_punct else (text + (" " if _needs_trailing_space(text) else ""))

        try:
            win_class = detect_active_window_class()
        except Exception:
            win_class = None
        is_term = is_terminal_window_class(win_class)
        use_shift = self._resolve_paste_shift(is_term)

        # If a previous restore is mid-flight, wait (bounded) for it to land: snapshotting
        # now could capture the previous transcript instead of the user's restored content.
        _restore_deadline = time.monotonic() + 2.0
        while getattr(self, "_restore_in_progress", False) and time.monotonic() < _restore_deadline:
            time.sleep(0.01)

        with self._clip_lock:
            self._last_pasted_len = 0
            self._last_pasted_in_terminal = is_term
            if self._restore_timer is not None:
                self._restore_timer.cancel()
                self._restore_timer = None
            elif RESTORE_CLIPBOARD:
                self._saved_clip = self.clipboard.snapshot()

        if not self.clipboard.set_text(out_text):
            logger.warning("No clipboard backend available; transcript: %s", out_text)
            # Clipboard was not overwritten; if an earlier paste left a pending restore,
            # honor it now instead of stranding the previous transcript on the clipboard.
            self._schedule_clip_restore()
            return False

        if not self.kbd.available:
            # Clipboard-only mode: the transcript IS the delivery mechanism, so it stays on
            # the clipboard for a manual paste — do not restore the old snapshot over it.
            logger.info("Transcript copied to clipboard (uinput disabled): %s", out_text)
            if record_history:
                self._record_transcript_history(text)
            with self._clip_lock:
                self._saved_clip = None
            return True

        try:
            if leading_backspaces > 0:
                self.kbd.send_key("backspace", repeat=leading_backspaces)
                time.sleep(0.015)
            time.sleep(0.03)
            self.kbd.send_paste(with_shift=use_shift)
        except Exception as exc:
            # The paste keystroke failed: the text never reached any document. Restore the
            # original clipboard, record no history, and report failure to callers.
            logger.warning("uinput paste failed: %s", exc)
            self._schedule_clip_restore()
            return False

        if record_history:
            self._record_transcript_history(text)
        with self._clip_lock:
            self._last_pasted_len = len(out_text)
            self._last_pasted_in_terminal = is_term
            self._last_paste_window_class = (win_class or "").strip()
        self._schedule_clip_restore()
        return True

    def _coalesce_segments(
        self, first: CapturedSegment
    ) -> tuple[CapturedSegment, CapturedSegment | np.ndarray | None, bool]:
        """Optionally merge back-to-back short-gap segments before ASR.

        Uses a shorter merge wait for sub-1.4s command-sized clips so voice commands
        fire snappily while multi-clause prose segments still coalesce smoothly.
        """
        if not STITCH_SEGMENTS:
            return first, None, False
        seg = first
        flush_ev = getattr(self, "_segment_flush_event", None)
        while (len(seg.samples) / float(SAMPLE_RATE)) < STITCH_MAX_DURATION_SEC:
            nxt_item: CapturedSegment | np.ndarray | None = None
            got_next = False
            try:
                nxt_item = self.segment_queue.get_nowait()
                got_next = True
            except queue.Empty:
                cur_dur = len(seg.samples) / float(SAMPLE_RATE)
                wait_budget = (
                    min(STITCH_MERGE_WAIT_SEC, STITCH_SHORT_MERGE_WAIT_SEC)
                    if cur_dur <= STITCH_SHORT_CMD_MAX_SEC
                    else STITCH_MERGE_WAIT_SEC
                )
                if wait_budget > 0 and not self.stop_event.is_set():
                    deadline = time.monotonic() + wait_budget
                    while not self.stop_event.is_set():
                        with self.state_lock:
                            still_active = self.active
                        if not still_active or (flush_ev is not None and flush_ev.is_set()):
                            break
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        try:
                            nxt_item = self.segment_queue.get(timeout=min(0.05, remaining))
                            got_next = True
                            break
                        except queue.Empty:
                            continue
            if not got_next:
                return seg, None, False
            if nxt_item is None:
                return seg, None, True
            nxt_seg = nxt_item if isinstance(nxt_item, CapturedSegment) else CapturedSegment(samples=nxt_item)
            try:
                merged = merge_audio_segments(
                    seg,
                    nxt_seg,
                    max_gap_sec=STITCH_MAX_GAP_SEC,
                    max_duration_sec=STITCH_MAX_DURATION_SEC,
                )
            except Exception:
                # The dequeued segment is consumed either way: account it before the
                # worker's handler drops `seg`, or _pending_segments leaks forever.
                if isinstance(nxt_item, CapturedSegment):
                    self._decrement_pending(nxt_seg)
                raise
            if merged is None:
                return seg, nxt_item, False
            seg = merged
            if isinstance(nxt_item, CapturedSegment):
                self._decrement_pending(nxt_seg)
        return seg, None, False

    def _transcribe_worker(self) -> None:
        deferred_item: CapturedSegment | np.ndarray | None = None
        shutdown_after = False
        while not self.stop_event.is_set():
            if deferred_item is not None:
                item: CapturedSegment | np.ndarray | None = deferred_item
                deferred_item = None
            elif shutdown_after:
                break
            else:
                try:
                    item = self.segment_queue.get(timeout=0.25)
                except queue.Empty:
                    continue
            if item is None:
                break
            seg = (
                item
                if isinstance(item, CapturedSegment)
                else CapturedSegment(samples=item, utterance_gen=getattr(self, "_utterance_gen", 0))
            )
            if seg.utterance_gen != getattr(self, "_utterance_gen", 0):
                self._decrement_pending(seg)
                continue
            try:
                seg, deferred_item, saw_sentinel = self._coalesce_segments(seg)
            except Exception:
                logger.exception("Segment coalescing failed; dropping segment")
                self._decrement_pending(seg)
                continue
            if saw_sentinel:
                shutdown_after = True
            if seg.utterance_gen != getattr(self, "_utterance_gen", 0):
                self._decrement_pending(seg)
                continue

            samples = seg.samples
            dur_sec = len(samples) / float(SAMPLE_RATE)
            if SEGMENT_PAD_MS > 0:
                pad_len = int(round(SAMPLE_RATE * (SEGMENT_PAD_MS / 1000.0)))
                pad = np.zeros(pad_len, dtype=np.float32)
                asr_samples = np.concatenate([pad, samples, pad])
            else:
                asr_samples = samples
            pcm16 = (np.clip(asr_samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
            post_kwargs: dict[str, object] = {
                "content": pcm16,
                "headers": {**_server_auth_headers(), "Content-Type": "application/octet-stream"},
            }
            if ASR_LANGUAGE:
                post_kwargs["params"] = {"language": ASR_LANGUAGE}
            try:
                resp = self.http.post(
                    f"{self.server_url}/v1/audio/transcriptions/pcm16",
                    **post_kwargs,
                )
                resp.raise_for_status()
                # Discard result if R4 / cancel_dictation occurred while HTTP request was in flight
                if seg.utterance_gen != getattr(self, "_utterance_gen", 0):
                    self._decrement_pending(seg)
                    continue
                data = resp.json()
                raw_text = (data.get("text") or "").strip()
                if raw_text:
                    if ENABLE_VOICE_COMMANDS:
                        actions = voice_commands.parse_voice_commands(raw_text)
                        if not actions and self.zh_converter is not None:
                            actions = voice_commands.parse_voice_commands(convert_chinese(raw_text, self.zh_converter))
                        if actions:
                            self._dump_debug_segment(
                                samples,
                                duration_sec=dur_sec,
                                gap_sec=seg.gap_sec,
                                raw_text=raw_text,
                                final_text=f"<command:{raw_text}>",
                                latency_ms=data.get("latency_ms"),
                                rtf=data.get("rtf"),
                            )
                            with self.state_lock:
                                self._last_speech_ts = time.monotonic()
                            self._decrement_pending(seg)
                            self._execute_voice_actions(actions)
                            continue
                        text = convert_chinese(voice_commands.apply_spoken_punctuation(raw_text), self.zh_converter)
                    else:
                        text = convert_chinese(raw_text, self.zh_converter)

                    text = apply_vocabulary_aliases(text, getattr(self, "vocab_aliases", None))

                    # Live cross-chunk punctuation stitching on short mid-sentence pauses
                    leading_bs = 0
                    paste_payload = text
                    prev_chunk = getattr(self, "_session_last_text", "")
                    if (
                        STITCH_PUNCTUATION
                        and prev_chunk
                        and seg.gap_sec is not None
                        and getattr(getattr(self, "kbd", None), "available", False)
                    ):
                        new_prev, new_next = stitch_transcript_pair(
                            prev_chunk,
                            text,
                            seg.gap_sec,
                            sentence_pause_sec=STITCH_SENTENCE_PAUSE_SEC,
                            lowercase_continuation=STITCH_LOWERCASE_CONTINUATION,
                        )
                        if new_prev != prev_chunk:
                            # Blind backspaces at the *current* cursor are only safe while the
                            # same window is focused as received the previous chunk. If focus
                            # changed in between, skip stitch-backspacing (still paste the
                            # continuation as its own text) rather than deleting someone
                            # else's characters in the wrong window.
                            try:
                                cur_win = (detect_active_window_class() or "").strip()
                            except Exception:
                                cur_win = ""
                            prev_win = (getattr(self, "_last_paste_window_class", "") or "").strip()
                            # Fail closed: stitch backspaces only when the current window is
                            # positively identified AND matches the window that received the
                            # previous chunk. Unknown detection (None/"") must skip, not bite.
                            if not prev_win or not cur_win or prev_win != cur_win:
                                logger.warning(
                                    "Focus changed during stitch (%r -> %r); skipping stitch backspaces",
                                    prev_win,
                                    cur_win,
                                )
                            else:
                                had_space = _needs_trailing_space(prev_chunk)
                                leading_bs = (len(prev_chunk) - len(new_prev)) + (1 if had_space else 0)
                                sep = " " if _needs_trailing_space(new_prev) else ""
                                paste_payload = f"{sep}{new_next}"

                    self._dump_debug_segment(
                        samples,
                        duration_sec=dur_sec,
                        gap_sec=seg.gap_sec,
                        raw_text=raw_text,
                        final_text=text,
                        latency_ms=data.get("latency_ms"),
                        rtf=data.get("rtf"),
                    )
                    logger.info("(%sms, RTF=%s): %s", data.get("latency_ms"), data.get("rtf"), text)
                    if leading_bs > 0:
                        paste_ok = self._paste_text(paste_payload, record_history=False, leading_backspaces=leading_bs)
                        if paste_ok:
                            self._record_transcript_history(text)
                    else:
                        paste_ok = self._paste_text(text)
                    # Stitch basis tracks only text that actually reached the document.
                    self._session_last_text = text if paste_ok else ""

                    self._decrement_pending(seg)
                    with self.state_lock:
                        self._last_speech_ts = time.monotonic()
                        still_active = self.active
                        in_speech = self._in_speech
                    if not in_speech and not paste_ok:
                        self.hud.update(
                            visible=True,
                            state="error",
                            text="Paste failed",
                            auto_clear_sec=2.0,
                            can_clear=False,
                            can_repaste=False,
                        )
                    elif not in_speech:
                        can_clear = getattr(self, "_last_pasted_len", 0) > 0
                        has_hist = bool(getattr(self, "transcript_history", None))
                        if still_active:
                            self._can_clear_until = time.monotonic() + 30.0 if can_clear else 0.0
                            self.hud.update(
                                visible=True,
                                state="committed",
                                text=text,
                                can_clear=can_clear,
                                can_repaste=has_hist,
                            )
                        else:
                            hold_sec = HUD_COMMIT_HOLD_SEC if (can_clear or has_hist) else 1.2
                            self._can_clear_until = (time.monotonic() + hold_sec) if can_clear else 0.0
                            self.hud.update(
                                visible=True,
                                state="committed",
                                text=text,
                                auto_clear_sec=hold_sec,
                                can_clear=can_clear,
                                can_repaste=has_hist,
                            )
                else:
                    self._dump_debug_segment(
                        samples,
                        duration_sec=dur_sec,
                        gap_sec=seg.gap_sec,
                        raw_text="",
                        final_text="",
                        latency_ms=data.get("latency_ms"),
                        rtf=data.get("rtf"),
                    )
                    self._decrement_pending(seg)
                    with self.state_lock:
                        still_active = self.active
                        in_speech = self._in_speech
                        pending = self._pending_segments
                    if not in_speech and pending == 0:
                        if still_active:
                            self.hud.update(visible=True, state="listening", text="", hint=self._listening_hint())
                        else:
                            self.hud.update(visible=False, state="idle", text="", hint="")
            except Exception as exc:
                logger.error("ASR request error: %s", exc)
                self._decrement_pending(seg)
                try:
                    self.hud.update(visible=True, state="error", text=f"ASR error: {exc}", auto_clear_sec=2.5)
                    if not self.hud.enabled:
                        notify("Dictation Error", f"Voice server error: {exc}")
                except Exception:
                    logger.exception("Error HUD/notification failed; transcribe worker continuing")

    def _on_cancel_button_press(self) -> None:
        """Context-sensitive R4 escape: abort active speech before paste, or clear last pasted text."""
        with self.state_lock:
            is_busy = self.active or self._pending_segments > 0 or not self.segment_queue.empty()
        if is_busy:
            self.cmd_queue.put("cancel")
        elif getattr(self, "_last_pasted_len", 0) > 0 and time.monotonic() <= getattr(self, "_can_clear_until", 0.0):
            self.cmd_queue.put("clear_last")

    def _hid_watcher_loop(self) -> None:
        cancel_btn = getattr(self, "cancel_button", "NONE")
        if self.button == "NONE" and self.preload_button == "NONE" and cancel_btn == "NONE":
            logger.info("Hardware HID trigger disabled (--button none); listening for SIGUSR1/SIGUSR2/SIGURG")
            return

        was_pressed = False
        preload_was_pressed = False
        cancel_was_pressed = False
        last_toggle_ts = 0.0
        last_preload_ts = 0.0
        last_cancel_ts = 0.0
        hybrid_press_ts: float | None = None
        hybrid_started_from_idle = False
        hybrid_hint_promoted = False

        while not self.stop_event.is_set():
            dev_path = find_deck_hidraw()
            if not dev_path:
                time.sleep(2.0)
                continue
            fd: int | None = None
            try:
                try:
                    fd = os.open(dev_path, os.O_RDWR | os.O_NONBLOCK)
                except OSError:
                    fd = os.open(dev_path, os.O_RDONLY | os.O_NONBLOCK)
            except OSError as exc:
                logger.warning("Cannot open %s: %s", dev_path, exc)
                time.sleep(2.0)
                continue

            self._hid_fd = fd
            extras = []
            if cancel_btn != "NONE":
                extras.append(f"cancel={cancel_btn}")
            if self.preload_button != "NONE":
                extras.append(f"preload={self.preload_button}")
            extra_str = (" + " + ", ".join(extras)) if extras else ""
            logger.info("Watching Steam Deck %s on %s (mode=%s%s)", self.button, dev_path, self.mode, extra_str)
            try:
                while not self.stop_event.is_set():
                    r, _, _ = select.select([fd], [], [], 0.05 if hybrid_press_ts is not None else 0.25)
                    now = time.monotonic()

                    # Promote hybrid press into push-to-talk hold hint once held >= HYBRID_HOLD_SEC
                    if (
                        self.mode == "hybrid"
                        and hybrid_press_ts is not None
                        and hybrid_started_from_idle
                        and not hybrid_hint_promoted
                        and (now - hybrid_press_ts) >= HYBRID_HOLD_SEC
                    ):
                        hybrid_hint_promoted = True
                        with self.state_lock:
                            self._hybrid_hold_active = True
                            can_update_hint = self.active and not self._in_speech and self._pending_segments == 0
                        if can_update_hint:
                            self.hud.update(visible=True, state="listening", text="", hint=self._listening_hint())

                    if not r:
                        continue
                    pkt = os.read(fd, 64)
                    if not pkt:
                        break
                    now = time.monotonic()

                    if self.button != "NONE":
                        pressed = decode_deck_button(pkt, self.button)
                        if pressed is not None:
                            if self.mode == "toggle":
                                if pressed and not was_pressed and (now - last_toggle_ts) > 0.35:
                                    last_toggle_ts = now
                                    self.cmd_queue.put("toggle")
                            elif self.mode == "hold":
                                if pressed and not was_pressed:
                                    self.cmd_queue.put("start")
                                elif not pressed and was_pressed:
                                    self.cmd_queue.put("stop")
                            else:  # "hybrid": <250ms tap latches continuous; >=250ms hold commits on release
                                if pressed and not was_pressed:
                                    with self.state_lock:
                                        currently_active = self.active
                                    if not currently_active and (now - last_toggle_ts) > 0.20:
                                        hybrid_press_ts = now
                                        hybrid_started_from_idle = True
                                        hybrid_hint_promoted = False
                                        self.cmd_queue.put("start")
                                    elif currently_active and (now - last_toggle_ts) > 0.20:
                                        last_toggle_ts = now
                                        hybrid_press_ts = None
                                        hybrid_started_from_idle = False
                                        hybrid_hint_promoted = False
                                        self.cmd_queue.put("stop")
                                elif not pressed and was_pressed:
                                    if hybrid_started_from_idle and hybrid_press_ts is not None:
                                        held_for = now - hybrid_press_ts
                                        if held_for >= HYBRID_HOLD_SEC:
                                            last_toggle_ts = now
                                            self.cmd_queue.put("stop")
                                    hybrid_press_ts = None
                                    hybrid_started_from_idle = False
                                    hybrid_hint_promoted = False
                            was_pressed = pressed

                    if cancel_btn != "NONE":
                        c_pressed = decode_deck_button(pkt, cancel_btn)
                        if c_pressed is not None:
                            if c_pressed and not cancel_was_pressed and (now - last_cancel_ts) > 0.25:
                                last_cancel_ts = now
                                hybrid_press_ts = None
                                hybrid_started_from_idle = False
                                hybrid_hint_promoted = False
                                self._on_cancel_button_press()
                            cancel_was_pressed = c_pressed

                    if self.preload_button != "NONE":
                        p_pressed = decode_deck_button(pkt, self.preload_button)
                        if p_pressed is not None:
                            if p_pressed and not preload_was_pressed and (now - last_preload_ts) > 0.5:
                                last_preload_ts = now
                                self.cmd_queue.put("preload")
                            preload_was_pressed = p_pressed
            except OSError as exc:
                logger.warning("HID read error (%s); reconnecting...", exc)
                time.sleep(1.0)
            finally:
                self._hid_fd = None
                if (self.mode == "hold" and was_pressed) or (
                    self.mode == "hybrid" and was_pressed and hybrid_hint_promoted
                ):
                    self.cmd_queue.put("stop")
                was_pressed = False
                preload_was_pressed = False
                cancel_was_pressed = False
                hybrid_press_ts = None
                hybrid_started_from_idle = False
                hybrid_hint_promoted = False
                try:
                    os.close(fd)
                except OSError:
                    pass

    def _handle_signal(self, signum: int, _frame: object) -> None:
        # Strictly async-signal-safe: never acquire locks or spawn processes inside signal handlers.
        if signum == signal.SIGUSR1:
            self.cmd_queue.put("toggle")
        elif signum == signal.SIGUSR2:
            self.cmd_queue.put("stop")
        elif hasattr(signal, "SIGURG") and signum == signal.SIGURG:
            self.cmd_queue.put("cli_cmd")
        else:
            self.cmd_queue.put("quit")

    def _dispatch_cli_command_file(self) -> None:
        """Drain all pending CLI command files (per-invocation unique names + legacy).

        Each voice_cli invocation writes its own timestamp-ordered file, so concurrent
        calls cannot overwrite each other; several may be queued by the time SIGURG is
        handled, and all of them execute in file order.
        """
        cmd_path = getattr(self, "cli_cmd_file", None)
        if cmd_path is None:
            return
        cmd_path = Path(cmd_path)
        candidates: list[Path] = []
        if cmd_path.is_file():
            candidates.append(cmd_path)
        try:
            candidates.extend(
                p for p in sorted(cmd_path.parent.glob("cli_command.*")) if p.is_file() and p.name != cmd_path.name
            )
        except OSError:
            pass
        for path in candidates:
            try:
                action = path.read_text(encoding="utf-8").strip().lower()
            except (OSError, UnicodeError):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            try:
                if action in ("paste_last", "paste-last", "repaste"):
                    self.paste_last_transcript()
                elif action == "cancel":
                    self.cancel_dictation()
                elif action == "clear_last":
                    self.clear_last_segment()
                elif action in ("toggle", "start", "stop", "preload"):
                    self.cmd_queue.put(action)
            except Exception:
                logger.exception("CLI command file %s action %r failed; continuing drain", path.name, action)

    def _check_auto_stop_silence(self) -> None:
        if self.auto_stop_silence_sec <= 0 or self.mode not in ("toggle", "hybrid"):
            return
        if getattr(self, "_hybrid_hold_active", False):
            return
        should_stop = False
        with self.state_lock:
            if (
                self.active
                and not self._in_speech
                and self._pending_segments == 0
                and self._last_speech_ts > 0
                and (time.monotonic() - self._last_speech_ts) >= self.auto_stop_silence_sec
            ):
                should_stop = True
        if should_stop:
            self.stop_dictation(reason="auto_silence")

    def run(self) -> None:
        # Single-instance guard: flock held for the process lifetime. Without it, a second
        # launch would share pid/HUD/history files and split HID packets between readers.
        lock_fd: int | None = None
        lock_path = self.runtime_dir / "daemon.lock"
        try:
            lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            logger.error("Another Deckvox daemon instance is already running (%s); exiting", exc)
            if lock_fd is not None:
                os.close(lock_fd)
            return
        self._instance_lock_fd = lock_fd

        audio_thread: threading.Thread | None = None
        worker: threading.Thread | None = None
        hid_thread: threading.Thread | None = None

        def _safe_step(label: str, fn) -> None:  # type: ignore[no-untyped-def]
            try:
                fn()
            except Exception:
                logger.exception("Daemon cleanup step failed: %s", label)

        try:
            # Sweep stale per-invocation CLI command files from a previous instance:
            # they must never replay on a later SIGURG in this process.
            for stale in self.runtime_dir.glob("cli_command*"):
                try:
                    stale.unlink(missing_ok=True)
                except OSError:
                    pass
            self.pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
            try:
                if self.kbd.open():
                    logger.info("Virtual /dev/uinput paste keyboard ready")
            except Exception as exc:
                logger.warning("/dev/uinput init failed (%s); clipboard-only mode", exc)

            # Startup stays inside the cleanup try: a failure here (e.g. previewer load)
            # must not orphan the HUD process or strand the pid file.
            self.hud.start()
            self.previewer.start()

            if self.warm_mic:
                audio_thread = threading.Thread(target=self._warm_audio_reader_loop, daemon=True)
                audio_thread.start()

            worker = threading.Thread(target=self._transcribe_worker, daemon=True)
            worker.start()

            hid_thread = threading.Thread(target=self._hid_watcher_loop, daemon=True)
            hid_thread.start()

            signal.signal(signal.SIGUSR1, self._handle_signal)
            signal.signal(signal.SIGUSR2, self._handle_signal)
            if hasattr(signal, "SIGURG"):
                signal.signal(signal.SIGURG, self._handle_signal)
            signal.signal(signal.SIGTERM, self._handle_signal)
            signal.signal(signal.SIGINT, self._handle_signal)

            logger.info(
                "Ready | trigger=%s (%s, cancel=%s) + SIGUSR1 | warm_mic=%s | server=%s | pid=%s",
                self.button,
                self.mode,
                self.cancel_button,
                self.warm_mic,
                self.server_url,
                self.pid_file,
            )

            while not self.stop_event.is_set():
                try:
                    cmd = self.cmd_queue.get(timeout=0.25)
                except queue.Empty:
                    try:
                        self._check_auto_stop_silence()
                    except Exception:
                        logger.exception("Auto-stop-silence check failed")
                    continue
                # Per-command guard: a transient IO failure in one command (stalled
                # clipboard helper, HUD write, uinput write, ...) must never kill the daemon.
                try:
                    if cmd == "toggle":
                        self.toggle_dictation()
                    elif cmd == "start":
                        self.start_dictation()
                    elif cmd == "stop":
                        self.stop_dictation()
                    elif cmd == "cancel":
                        self.cancel_dictation()
                    elif cmd == "preload":
                        self._trigger_model_warmup(show_ready_toast=True)
                    elif cmd == "clear_last":
                        self.clear_last_segment()
                    elif cmd == "paste_last":
                        self.paste_last_transcript()
                    elif cmd == "cli_cmd":
                        self._dispatch_cli_command_file()
                    elif cmd == "quit":
                        self.stop_event.set()
                except Exception:
                    logger.exception("Daemon command %r failed; continuing", cmd)
                    try:
                        self.hud.update(visible=True, state="error", text="Command failed", auto_clear_sec=2.0)
                    except Exception:
                        pass
        finally:
            self.stop_event.set()
            _safe_step("set mic wake", self._mic_wake_event.set)
            _safe_step("set cancel wake", self._cancel_wake_event.set)
            _safe_step("stop_dictation", self.stop_dictation)

            def _cancel_restore_timer() -> None:
                with self._clip_lock:
                    if self._restore_timer is not None:
                        self._restore_timer.cancel()
                        self._restore_timer = None
                    saved = self._saved_clip
                    self._saved_clip = None
                # A quit inside the 0.35s post-paste window must still restore the user's
                # original clipboard instead of stranding the transcript there.
                if saved is not None:
                    self.clipboard.restore(saved)

            _safe_step("restore clipboard on shutdown", _cancel_restore_timer)
            if audio_thread is not None:
                _safe_step("join audio thread", lambda: audio_thread.join(timeout=3.0))
            if hid_thread is not None:
                _safe_step("join hid thread", lambda: hid_thread.join(timeout=2.0))

            def _drain_and_sentinel() -> None:
                while not self.segment_queue.empty():
                    try:
                        self.segment_queue.get_nowait()
                    except queue.Empty:
                        break
                try:
                    self.segment_queue.put_nowait(None)
                except queue.Full:
                    pass

            _safe_step("drain segment queue", _drain_and_sentinel)
            if worker is not None:
                _safe_step("join worker", lambda: worker.join(timeout=3.0))

            _safe_step("previewer.close", self.previewer.close)
            _safe_step("hud.close", self.hud.close)
            _safe_step("kbd.close", self.kbd.close)
            _safe_step("http.close", self.http.close)
            _safe_step("warmup http.close", self._warmup_http.close)
            _safe_step("unlink pid file", lambda: self.pid_file.unlink(missing_ok=True))
            def _unlink_cli_files() -> None:
                for stale in self.runtime_dir.glob("cli_command*"):
                    stale.unlink(missing_ok=True)

            _safe_step("unlink cli command files", _unlink_cli_files)
            if self._owns_runtime_dir:
                _safe_step("remove runtime dir", lambda: shutil.rmtree(self.runtime_dir, ignore_errors=True))
            _safe_step("release instance lock", lambda: os.close(lock_fd))


def test_buttons(seconds: float) -> None:
    dev = find_deck_hidraw()
    if not dev:
        print("No Steam Deck HID input2 device found (VID:PID 28DE:1205).", file=sys.stderr)
        sys.exit(1)
    print(f"Monitoring {dev} for {seconds:.0f}s — press {'/'.join(DECK_BUTTON_MAP)}...")
    fd = os.open(dev, os.O_RDONLY | os.O_NONBLOCK)
    prev = {k: False for k in DECK_BUTTON_MAP}
    end = time.monotonic() + seconds
    try:
        while time.monotonic() < end:
            r, _, _ = select.select([fd], [], [], 0.1)
            if not r:
                continue
            pkt = os.read(fd, 64)
            for name in DECK_BUTTON_MAP:
                cur = decode_deck_button(pkt, name)
                if cur is not None and cur != prev[name]:
                    print(f"{name}: {'PRESSED' if cur else 'RELEASED'}", flush=True)
                    prev[name] = cur
    finally:
        os.close(fd)


def test_vad_wav(wav_path: Path, server_url: str, vad_model: Path) -> None:
    samples, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise RuntimeError(f"Expected {SAMPLE_RATE} Hz WAV, got {sr} Hz")

    vad_cfg = sherpa_onnx.VadModelConfig(
        silero_vad=sherpa_onnx.SileroVadModelConfig(
            model=str(vad_model),
            threshold=VAD_THRESHOLD,
            min_silence_duration=MIN_SILENCE_SEC,
            min_speech_duration=MIN_SPEECH_SEC,
            window_size=WINDOW_SIZE,
            max_speech_duration=20.0,
        ),
        sample_rate=SAMPLE_RATE,
        num_threads=1,
        provider="cpu",
    )
    vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=60)
    padded = np.concatenate([samples, np.zeros(SAMPLE_RATE, dtype=np.float32)])
    for i in range(0, len(padded), WINDOW_SIZE):
        chunk = padded[i : i + WINDOW_SIZE]
        if len(chunk) < WINDOW_SIZE:
            chunk = np.pad(chunk, (0, WINDOW_SIZE - len(chunk)))
        vad.accept_waveform(chunk)
    vad.flush()

    segments: list[CapturedSegment] = []
    discarded = 0
    min_samples = int(round(SAMPLE_RATE * MIN_SEGMENT_SEC))
    last_end: int | None = None
    while not vad.empty():
        front = vad.front
        seg_start = getattr(front, "start", None)
        seg_samples = np.array(front.samples, dtype=np.float32)
        vad.pop()
        gap_sec: float | None = None
        if seg_start is not None:
            if last_end is not None and seg_start >= last_end:
                gap_sec = round((seg_start - last_end) / float(SAMPLE_RATE), 3)
            last_end = seg_start + len(seg_samples)
        if len(seg_samples) < min_samples:
            discarded += 1
            continue
        segments.append(CapturedSegment(samples=seg_samples, gap_sec=gap_sec, start_sample=seg_start))
    print(
        f"Silero VAD detected {len(segments)} speech segment(s) in {wav_path.name}"
        + (f" ({discarded} discarded < {MIN_SEGMENT_SEC:.2f}s)" if discarded else "")
    )
    transcripts: list[tuple[str, float | None]] = []
    for idx, seg in enumerate(segments, 1):
        buf = io.BytesIO()
        sf.write(buf, seg.samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        form_data = {"language": ASR_LANGUAGE} if ASR_LANGUAGE else None
        r = httpx.post(
            f"{server_url.rstrip('/')}/v1/audio/transcriptions",
            files={"file": (f"seg{idx}.wav", buf.getvalue(), "audio/wav")},
            data=form_data,
            headers=_server_auth_headers(),
            timeout=60.0,
        )
        r.raise_for_status()
        d = r.json()
        gap_label = f", gap={seg.gap_sec:.3f}s" if seg.gap_sec is not None else ""
        print(
            f"  Segment {idx} ({d['audio_seconds']}s{gap_label} -> {d['latency_ms']}ms, RTF {d['rtf']}): {d['text']!r}"
        )
        transcripts.append((d["text"], seg.gap_sec))
    if STITCH_PUNCTUATION and len(transcripts) > 1:
        stitched = join_stitched_transcripts(
            transcripts,
            sentence_pause_sec=STITCH_SENTENCE_PAUSE_SEC,
            lowercase_continuation=STITCH_LOWERCASE_CONTINUATION,
        )
        print(f"Stitched transcript: {stitched!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Deckvox Continuous Dictation Daemon")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--button", default=DEFAULT_BUTTON, type=str.upper, choices=VALID_BUTTONS)
    parser.add_argument(
        "--cancel-button",
        default=DEFAULT_CANCEL_BUTTON,
        type=str.upper,
        choices=VALID_BUTTONS,
        help="Context-sensitive button to abort active speech before paste or clear last pasted segment",
    )
    parser.add_argument(
        "--preload-button",
        default=DEFAULT_PRELOAD_BUTTON,
        type=str.upper,
        choices=VALID_BUTTONS,
        help="Optional dedicated button to hot-load the ASR model without starting dictation",
    )
    parser.add_argument("--mode", default=DEFAULT_MODE, choices=VALID_MODES)
    parser.add_argument("--server-url", default=VOICE_SERVER_URL)
    parser.add_argument("--vad-model", type=Path, default=VAD_MODEL_PATH)
    parser.add_argument(
        "--warm-mic",
        action=argparse.BooleanOptionalAction,
        default=WARM_MIC,
        help="Keep low-latency PipeWire mic stream warm with 480 ms pre-roll for instant actuation",
    )
    parser.add_argument("--test-buttons", type=float, default=0.0, help="Monitor Steam Deck buttons for N seconds")
    parser.add_argument("--test-vad", type=Path, default=None, help="Run offline Silero VAD + ASR test on a 16 kHz WAV")
    args = parser.parse_args()

    if args.test_buttons > 0:
        test_buttons(args.test_buttons)
        return
    if args.test_vad is not None:
        test_vad_wav(args.test_vad, args.server_url, args.vad_model)
        return

    daemon = ContinuousDictationDaemon(
        button=args.button,
        mode=args.mode,
        server_url=args.server_url,
        vad_model=args.vad_model,
        warm_mic=args.warm_mic,
        preload_button=args.preload_button,
        cancel_button=args.cancel_button,
    )
    daemon.run()


if __name__ == "__main__":
    main()
