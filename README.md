# Deckvox — Offline Voice Dictation & Composable Commands for Steam Deck & Linux Wayland

**Deckvox** (`v0.3.0`) is a 100% offline, local-first **OpenAI-compatible ASR server** and **hardware-triggered continuous voice dictation & command daemon** designed to survive SteamOS A/B updates cleanly (zero `/usr` modifications, zero `pacman` installs, zero `ydotool` daemon required).

## Highlights
- **Zero `/usr` footprint (SteamOS A/B update-safe):** Installs entirely under `$HOME` (`uv`/venv + `~/.config/systemd/user/`).
- **Zero-Idle-Footprint Architecture (~91–120 MB idle RAM, 0% GPU, 0% idle mic, 0 SSD writes):**
  - **Lazy load + idle & game-aware auto-unload:** `Qwen3-ASR-0.6B` INT8 stays unloaded while idle (default auto-unload after 90 seconds of inactivity, or within 5 seconds when a Steam/Proton/Wine game launches, calling glibc `malloc_trim(0)` to return ~1.1 GB back to Linux).
  - **Instant hot-load + native Steam Deck trackpad haptics:** Pressing `L4` triggers a crisp `14 ms` tactile trackpad pulse via HID feature report `0x8F` and hot-loads ASR in the background while you speak.
  - **Bluetooth-friendly idle mic auto-close & interruptible cold-mic sync:** Keeps the PipeWire mic warm with a 480 ms pre-roll across back-to-back sentences, then closes `pw-record` after 45s idle so Bluetooth headsets return to high-quality A2DP stereo. On cold wake, shows `"Waking microphone..."` and waits (interruptibly in 40 ms slices) for PipeWire's first audio frame before playing the rising chime.
  - **Zero-jitter, OSK-safe Wayland HUD with live 4-bar RMS meter, `↻ Paste`, and `✕ Clear`:** Fixed-canvas Wayland `LayerShell` overlay (`wayland_hud.py`, ~29 MB RSS, 0% GPU, zero resize roundtrips, with `qml6` fallback) anchors to `top` by default (clear of KDE's 44 px panel, bottom chat bars, and the Steam On-Screen Keyboard), displays a real-time 4-bar audio RMS meter with `2.0s` muted-mic (`0 dB`) detection, and exposes thumb-friendly `38 px` **`↻ Paste`** and **`✕ Clear`** pills (46 px padded `wl_region` hitboxes, zero focus steal).
- **Single-Button `hybrid` Trigger + Context-Sensitive `R4` Escape:**
  - **`mode = "hybrid"` (default):** Quick `L4` tap (`<250 ms`) latches hands-free continuous dictation; holding `L4` (`≥250 ms`) switches to push-to-talk and flushes immediately on release.
  - **`cancel_button = "R4"` (default):** Pressing `R4` while speaking or transcribing aborts VAD and discards in-flight ASR *before* pasting; pressing `R4` during the `4.0s` post-paste toast clears the last pasted segment hands-free (and does nothing when idle so stock `R4`=`Page Up` works normally).
- **Window-Aware Terminal `Ctrl+Shift+V` & `SIGTSTP`-Safe Clear:** Automatically detects focused terminals (`konsole`, `yakuake`, `kitty`, `alacritty`, `ghostty`, `wezterm`, `foot`, `xterm`, etc.) across KDE Wayland (`kdotool` or KWin Scripting D-Bus on Plasma 5/6) and X11/XWayland (zero-fork `libX11`) to dispatch `Ctrl+Shift+V` for paste and prevent `✕ Clear` / `"scratch that"` from ever sending `Ctrl+Z` (`SIGTSTP`) into a running terminal job.
- **Screenshot-Safe Multi-MIME Clipboard + 10-Item `paste-last` Ring Buffer:** Snapshots and restores binary `image/png` screenshots (up to 8 MB) as well as plain text, while retaining the last 10 transcripts in RAM-backed `$XDG_RUNTIME_DIR/deckvox/history.json` (`0600`, zero SSD writes).
- **Hardened Local Server & Installer:** Bounded compressed-upload and decoded-audio caps, Host/Origin validation, optional Bearer-token auth (`VOICE_API_TOKEN`, required on non-loopback binds), checksum-verified model downloads, and injection-safe systemd unit generation.
- **Adaptive Short-Command Coalescing, Live Punctuation Stitching & `[vocabulary]` Aliases:** Fast-paths sub-`1.4s` voice commands (`0.10s` stitch wait vs. `0.35s` for prose), strips spurious mid-sentence periods live across consecutive chunks, and applies deterministic `[vocabulary]` post-ASR replacements.

## Measured Steam Deck OLED Footprint
| Mode | ASR Server RAM | Daemon + VAD RAM | HUD Overlay | Mic (`pw-record`) | GPU Usage |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Idle (default)** | ~39–65 MB | ~52–80 MB | 0 MB (auto-closed) | 0 MB (auto-closed) | **0%** |
| **Active dictation** | ~1,245 MB | ~52–97 MB | ~29 MB (`wayland_hud.py`) | ~9 MB | **0%** |

## Requirements
- Python `>=3.10` (3.12 recommended; [`uv`](https://docs.astral.sh/uv/) makes setup automatic)
- System tools (already present on SteamOS Desktop Mode): `pipewire` (`pw-record`, `pw-play`), `ffmpeg`, a clipboard tool (`wl-copy`/`wl-paste`, KDE `dbus-send`/`qdbus6`, or `xclip`/`xsel`), and `qdbus6`/`journalctl` (or `kdotool`) for native KDE Wayland terminal detection
- Access to `/dev/uinput` for auto-paste and `/dev/hidraw*` for Steam Deck hardware buttons & haptics (already granted to `deck` on SteamOS).

## Quick Start

```bash
# 0. Clone the repository
git clone https://github.com/delirious6423/deckvox.git
cd deckvox

# 1. Create virtualenv and download INT8 ASR + Silero VAD (~955 MB extracted; SHA-256-verified, idempotent on rerun)
bash scripts/setup.sh

# 2. Install and start persistent user systemd services (survives SteamOS updates)
bash scripts/install-user-service.sh
systemctl --user daemon-reload
systemctl --user enable --now deckvox-server.service deckvox-daemon.service

# 3. Verify health & idle RAM
.venv/bin/deckvox health
```

> **Note on Steam Deck Desktop Layout:** `L4` is chosen as the default trigger because Valve's stock Desktop Layout maps `L4` to `Left Shift` (single taps have no desktop side effects). `R4` (`cancel_button`) is only intercepted while Deckvox is actively recording or showing its 4-second post-paste toast, preserving stock `R4` (`Page Up`) scrolling when idle.

> **Desktop Mode only:** Deckvox now runs only in Desktop Mode; it is stopped entirely in Game Mode and restarts automatically in Desktop. Existing users upgrading must re-run the installer and re-enable the units as described under [Upgrading](#upgrading) so stale `default.target.wants` symlinks are removed.

## Configuration

Configure via **`~/.config/deckvox/config.toml`** (override path with `DECKVOX_CONFIG`) or environment variables (env vars override TOML; a present-but-empty env var resets that key to its built-in default, skipping the TOML value):

> **Installer-time keys:** under the generated systemd units, `host`/`port` (server) and `server_url` (daemon) are baked into the units by `install-user-service.sh` from `VOICE_HOST`/`VOICE_PORT`/`VOICE_SERVER_URL` at install time and shadow the TOML keys. To change them, re-export the env vars and re-run the installer (then `daemon-reload` + restart), or edit the generated unit directly.

```toml
[server]
host = "127.0.0.1"            # bind address (non-loopback requires api_token below; installer-time under systemd: see note)
port = 8765                   # server port (installer-time under systemd: see note)
api_token = ""                # optional shared Bearer token; REQUIRED when host is non-loopback
models_dir = ""               # models root ("" = <repo>/models)
asr_model = "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25" # ASR model directory name under models_dir
enable_asr = true             # false = serve /health only (503 on transcription)
max_upload_mb = 25            # compressed upload cap (MB)
max_audio_seconds = 1800      # decoded-audio duration cap (seconds)
ffmpeg_timeout = 30           # ffmpeg decode timeout (seconds)
lazy_load = true              # true = don't load Qwen3-ASR until first trigger (~65 MB idle RAM)
idle_unload_seconds = 90      # auto-unload ASR after N idle seconds (0 = keep resident forever)
game_auto_unload = true       # auto-unload ASR shortly after a Steam/Proton/Wine game launches
game_unload_grace_seconds = 5 # idle grace seconds before game auto-unload triggers
num_threads = 4               # CPU threads for ONNX Runtime (4 is optimal on Steam Deck)
hotwords = ""                 # optional comma-separated biasing words (e.g. "Steam Deck,Vulkan,GitHub")
language = ""                 # optional default Qwen3-ASR language hint (e.g. "English", "" = auto)

[dictation]
button = "L4"                 # L4, L5, R4, R5, L1, R1, DPAD_UP/DOWN/LEFT/RIGHT, or "NONE"
cancel_button = "R4"          # context-sensitive pre-paste abort & post-paste Clear button ("NONE" disables)
preload_button = "NONE"       # optional dedicated button to hot-load ASR without starting mic
mode = "hybrid"               # "hybrid" (<250ms tap latches, >=250ms hold PTT), "toggle", or "hold"
hybrid_hold_seconds = 0.25    # hold threshold (seconds) promoting hybrid press to push-to-talk
haptics = true                # tactile Steam Deck trackpad feedback via HID 0x8F
live_preview = false          # opt-in Stage-1 streaming preview (uses ~400 MB extra RAM)
hud = true                    # zero-polling native Wayland LayerShell pill (qml6 fallback polls the state file)
hud_position = "top"          # "top" (32px, clear of KDE panel & Steam OSK) or "bottom" (56px)
hud_idle_close_seconds = 60   # close HUD overlay after N idle seconds (0 = keep resident)
hud_commit_hold_seconds = 4.0 # seconds to keep the HUD + Paste/Clear pills visible after stopping
warm_mic = true               # keep PipeWire mic warm between back-to-back phrases
idle_mic_close_seconds = 45   # close idle PipeWire mic after N seconds (45s restores BT A2DP)
auto_stop_silence_seconds = 60 # auto-pause latched/toggle mode after N seconds of silence
dead_mic_warn_seconds = 2.0   # warn on HUD if mic delivers exact 0 dB digital silence for N seconds
min_silence = 0.70            # pause duration (seconds) before VAD cuts a speech segment
min_speech = 0.15             # minimum speech duration (seconds) to trigger VAD
vad_threshold = 0.45          # Silero VAD sensitivity (0.0 - 1.0)
min_segment_sec = 0.10        # discard VAD segments shorter than N seconds
preroll_frames = 15           # warm mic pre-roll frames (15 * 32 ms = 480 ms)
segment_pad_ms = 160          # leading & trailing silence padding (ms) added before ASR
language = ""                 # optional per-request language hint sent to voice_server ("" = auto)
stitch_segments = true        # merge consecutive short-gap audio segments before ASR
stitch_merge_wait_seconds = 0.35 # wait after prose VAD cut to coalesce quick continuations
stitch_short_command_max_seconds = 1.40 # fast-path clips shorter than N seconds (snappy commands)
stitch_short_merge_wait_seconds = 0.10  # reduced coalesce wait (seconds) for short command clips
stitch_max_gap_seconds = 1.20 # max audio gap (seconds) eligible for pre-ASR segment merging
stitch_max_duration_seconds = 12.0 # max merged audio length (seconds)
stitch_punctuation = true     # live & batch pause-based mid-sentence period stitching
stitch_sentence_pause_seconds = 1.50 # pause threshold (seconds) separating sentences
stitch_lowercase_continuation = true # lowercase Latin continuation after stripped mid-sentence period
history_size = 10             # RAM-backed ring buffer size for `deckvox paste-last` / `history`
restore_clipboard = true      # restore prior text or binary image/png clipboard after pasting
paste_shortcut = "auto"       # "auto" (Ctrl+Shift+V in terminals, Ctrl+V elsewhere), "ctrl_v", or "ctrl_shift_v"
chinese_variant = "none"      # optional OpenCC profile: "none", "s2t", "s2tw", "s2twp", "s2hk", "t2s"
debug_dump_dir = ""           # opt-in directory to save VAD WAVs + segments.jsonl ("" = off)
server_url = "http://127.0.0.1:8765" # voice_server base URL (VOICE_SERVER_URL env overrides)
vad_model = ""                # Silero VAD model path ("" = <models_dir>/silero_vad.onnx)
preview_model = ""            # Stage-1 streaming preview model dir ("" = auto-detect under models_dir)
preview_threads = 2           # ONNX threads for the streaming previewer
paste_with_shift = false      # force Ctrl+Shift+V paste (terminal-style) everywhere
chimes = true                 # play start/stop chimes via pw-play (false = silent)
notify = true                 # desktop notifications when HUD is disabled
voice_commands = true         # parse spoken commands ("backspace", "paste last", ...) instead of dictating them

[vocabulary]
# Optional deterministic post-ASR replacements (case-insensitive whole-word for ASCII, exact for CJK)
# "deck vox" = "Deckvox"
# "cube control" = "kubectl"
```

## Bilingual Voice Commands & Spoken Punctuation (English + Simplified/Traditional Chinese)
- **Composable Command Chains (all-or-nothing safe):** Chain up to 8 actions in one breath using natural connectors (`、` / `然后`/`然後` / `再` / `并`/`並` / `and` / `then`), e.g. `全選、複製、再貼上` or `select all, copy, then paste and press enter`. If any clause is normal prose, zero actions fire and the entire sentence is pasted literally.
- **Editing, Recovery & Abort:** `backspace` / `backspace N` / `退格兩次` / `刪掉三個字`, `delete word` / `delete 3 words` / `刪詞`, `delete that` / `scratch that` / `剛才講錯了` / `重講`, `paste last` / `re-paste` / `重貼上一句` / `貼上剛才那句`, `delete line` / `整行刪掉`, `undo` / `undo N` / `撤銷兩次`, `redo` / `重做`, `select all` / `全選`, `clear all` / `清空`, `cancel dictation` / `取消聽寫`.
- **Clipboard, Navigation & Control:** `copy` / `複製`, `copy all` / `全部複製`, `cut` / `剪下`, `paste` / `貼上`, `save file` / `存檔`, `press enter` / `回車`/`送出`, `space` / `空白鍵`, `tab`, `escape`, `跳到開頭` / `跳到結尾`, `拉到最上面` / `拉到最下面`, `往上滑兩次` / `往下滑兩次`, `往左移三個字` / `往上移兩行`, `stop dictation` / `停止聽寫`.
- **Spoken Punctuation (inline or standalone):** `new line` / `換行`, `new paragraph` / `新段落`, `comma` / `逗號`, `period` / `句號`, `question mark` / `問號`, `exclamation mark` / `驚嘆號`, `colon` / `冒號`, `semicolon` / `分號`, `ellipsis` / `省略號`, `open/close quote` / `左/右引號`, `open/close parenthesis` / `左/右括號`, `左/右書名號`.

## ASR Server API

The server (`voice_server:app`, default `http://127.0.0.1:8765`) is OpenAI-compatible:

- `GET /health` — status, model state, RSS
- `GET /v1/models` — model list
- `POST /v1/models/load` / `POST /v1/models/unload` — hot-load / unload the ASR model (RAM)
- `POST /v1/audio/transcriptions` — multipart audio upload (`file`, `response_format=json|text|verbose_json`, `language`)
- `POST /v1/audio/transcriptions/pcm16` — raw 16 kHz mono s16le PCM (`?language=&response_format=`)

Errors use the OpenAI envelope (`{"error": {"message", "type", "code"}}`). Uploads are capped twice: compressed size (`max_upload_mb`, default 25 MB) and decoded duration (`max_audio_seconds`, default 1800 s). If `api_token` / `VOICE_API_TOKEN` is set, every endpoint requires `Authorization: Bearer <token>` (the CLI and daemon send it automatically from the env/config); binding a non-loopback `host` without a token is refused at startup.

## CLI & Diagnostics
```bash
# Check server status & RAM usage
.venv/bin/deckvox health

# Manually hot-load, unload, toggle, cancel, or re-paste last transcript
.venv/bin/deckvox load
.venv/bin/deckvox unload
.venv/bin/deckvox toggle
.venv/bin/deckvox cancel
.venv/bin/deckvox paste-last
.venv/bin/deckvox history

# If the server requires a token (VOICE_API_TOKEN / [server] api_token), export
# VOICE_API_TOKEN for the CLI as well — it is sent on all server requests.

# Run live hot-load -> transcribe -> unload smoke test
.venv/bin/deckvox selftest

# Monitor live Steam Deck buttons for 10 seconds
.venv/bin/deckvox-daemon --test-buttons 10

# Test Silero VAD + ASR + pause-based stitching on a 16 kHz WAV clip
.venv/bin/deckvox-daemon --test-vad clip.wav

# Run unit tests (no model downloads required)
.venv/bin/python -m unittest discover -s tests -v
# or, if pytest is installed:
pytest -v
```

## Upgrading
```bash
git pull --ff-only
bash scripts/setup.sh                    # refresh venv/deps (idempotent; reuses existing venv/models)
bash scripts/install-user-service.sh     # REGENERATE systemd units (env forwarding/escaping fixes live here)
systemctl --user daemon-reload
systemctl --user restart deckvox-server.service deckvox-daemon.service
```

> **Migration (Game Mode change):** Deckvox now runs only in Desktop Mode; it is stopped entirely in Game Mode and restarts automatically in Desktop. Existing users must rerun `bash scripts/install-user-service.sh`, then `systemctl --user daemon-reload`, `systemctl --user disable deckvox-server.service deckvox-daemon.service` (removes stale `default.target.wants` symlinks), `systemctl --user enable --now deckvox-server.service deckvox-daemon.service`, and `systemctl --user restart deckvox-server.service deckvox-daemon.service` (required: `enable --now` does not restart an already-running process, so the old unit definition/HUD state would otherwise persist). Verify symlinks exist under `~/.config/systemd/user/plasma-workspace.target.wants/` and none under `~/.config/systemd/user/default.target.wants/`.

See [CHANGELOG.md](CHANGELOG.md) for release notes and default changes (in `v0.3.0`, `mode = "hybrid"` and `hud_position = "top"` are now enabled by default unless overridden in `~/.config/deckvox/config.toml`).

## License
Code is licensed under the [Apache License 2.0](LICENSE). Downloaded open-weight models and runtimes remain under their upstream licenses; see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
