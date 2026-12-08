# Deckvox — Offline Voice Dictation & Composable Commands for Steam Deck & Linux Wayland

**Deckvox** is a 100% offline, local-first **OpenAI-compatible ASR server** and **hardware-triggered continuous voice dictation & command daemon** designed to survive SteamOS A/B updates cleanly (zero `/usr` modifications, zero `pacman` installs, zero `ydotool` daemon required).

## Highlights
- **Zero `/usr` footprint (SteamOS A/B update-safe):** Installs entirely under `$HOME` (`uv`/venv + `~/.config/systemd/user/`).
- **Zero-Idle-Footprint Architecture (~91–120 MB idle RAM, 0% GPU, 0% idle mic, 0 SSD writes):**
  - **Lazy load + idle & game-aware auto-unload:** `Qwen3-ASR-0.6B` INT8 stays unloaded while idle (default auto-unload after 90 seconds of inactivity, or within 5 seconds when a Steam/Proton/Wine game launches, calling glibc `malloc_trim(0)` to return ~1.1 GB back to Linux).
  - **Instant hot-load on button press:** Pressing your dictation trigger button (default `L4`, or an optional dedicated `preload_button`) immediately hot-loads the ASR model in the background while you speak, so loading overlaps with your first sentence.
  - **Bluetooth-friendly idle mic auto-close & cold-mic sync:** Keeps the PipeWire mic warm with a 480 ms pre-roll across back-to-back sentences, then automatically closes `pw-record` after 45s idle so Bluetooth headsets drop back to high-quality A2DP stereo. When waking from idle, the HUD shows `"Waking microphone..."` and waits (up to 1.5s) for PipeWire's first audio frame before playing the rising chime so opening words aren't lost.
  - **Interactive, multi-line Wayland HUD with live VAD feedback:** The zero-polling native Wayland `LayerShell` status pill (`wayland_hud.py`, ~29 MB RSS, 0% GPU, with automatic `qml6` fallback) wraps text up to 4 lines, pulses live when your voice is heard (`VOICE`), switches to `ASR` while transcribing and `ERR` on failures, shows a smart **`✕ Clear`** pill after pasting (mouse/trackpad/touchscreen, zero focus steal, deletes the last pasted segment and keeps listening, held for 4.0s by default), and closes cleanly after 60s idle (0 MB RAM / 0% CPU).
  - **Auto-pause on prolonged silence:** In `toggle` mode, automatically pauses dictation after 60s of silence so an accidentally left-on mic never wastes RAM or pastes background chatter.
- **Local Bilingual ASR (`Qwen3-ASR-0.6B` INT8 via `sherpa-onnx`):** Runs on CPU/AVX2 (~0.40–0.45 RTF on Steam Deck, with `malloc_trim(0)` only on unload rather than per-request), supporting English, Mandarin Chinese, optional `language` pinning, custom `hotwords`, and mixed code-switching while keeping the GPU 100% free for games or local LLMs.
- **Continuous Silero VAD, Segment Coalescing & Auto-Paste:** Chunks speech on natural pauses (`~0.70s` default), pads each chunk with 160 ms leading/trailing silence for clean onset recognition, merges short-gap consecutive chunks before ASR (up to 12s) to prevent stray mid-sentence periods, and pastes clean UTF-8 text into any focused Wayland/X11 window via `wl-clipboard`, KDE Klipper D-Bus, or `xclip`/`xsel` + pure-Python `/dev/uinput` `Ctrl+V`.
- **Direct Steam Deck Hardware Trigger:** Reads Valve HID VID:PID `28DE:1205` (`input2`) directly for `L4`, `L5`, `R4`, `R5`, `L1`, `R1`, `DPAD_UP`, `DPAD_RIGHT`, `DPAD_LEFT`, `DPAD_DOWN`, or runs in `--button none` + `SIGUSR1` / KDE Global Shortcut mode on any Linux desktop.

## Measured Steam Deck OLED Footprint
| Mode | ASR Server RAM | Daemon + VAD RAM | HUD Overlay | Mic (`pw-record`) | GPU Usage |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Idle (default)** | ~39–65 MB | ~52–80 MB | 0 MB (auto-closed) | 0 MB (auto-closed) | **0%** |
| **Active dictation** | ~1,245 MB | ~52–97 MB | ~29 MB (`wayland_hud.py`) | ~9 MB | **0%** |

## Requirements
- Python `>=3.10` (3.12 recommended; [`uv`](https://docs.astral.sh/uv/) makes setup automatic)
- System tools (already present on SteamOS Desktop Mode): `pipewire` (`pw-record`, `pw-play`), `ffmpeg`, and a clipboard tool (`wl-copy`/`wl-paste`, KDE `dbus-send`/`qdbus6`, or `xclip`/`xsel`)
- Access to `/dev/uinput` for auto-paste and `/dev/hidraw*` for Steam Deck hardware buttons (already granted to `deck` on SteamOS; on other Linux distros add your user to the `input` group and a `udev` rule for `uinput`).

## Quick Start

```bash
# 0. Clone the repository
git clone https://github.com/delirious6423/deckvox.git
cd deckvox

# 1. Create virtualenv and download INT8 ASR + Silero VAD (~955 MB extracted)
bash scripts/setup.sh

# (Optional: also download Stage-1 Streaming Paraformer for opt-in live preview)
# SETUP_WITH_PREVIEW=1 bash scripts/setup.sh

# 2. Install and start persistent user systemd services (survives SteamOS updates)
bash scripts/install-user-service.sh
systemctl --user daemon-reload
systemctl --user enable --now deckvox-server.service deckvox-daemon.service

# 3. Verify health & idle RAM
.venv/bin/deckvox health
```

> **Note on Steam Deck Desktop Layout:** `L4` is chosen as the default because Valve's stock Desktop Layout maps `L4` to `Left Shift` (single taps have no desktop side effects, unlike `L5`=`Super`, `R4`=`Page Up`, `R5`=`Page Down`, or `R1`=`Left Alt`, and using a back paddle reduces bumper wear). If you prefer another button, clear its desktop binding in **Steam → Settings → Controller → Non-Game Controller Layouts → Desktop Layout**.

## Configuration

Configure via **`~/.config/deckvox/config.toml`** (override path with `DECKVOX_CONFIG`) or environment variables (env vars override TOML):

```toml
[server]
lazy_load = true              # true = don't load Qwen3-ASR until first trigger (~65 MB idle RAM)
idle_unload_seconds = 90      # auto-unload ASR after N idle seconds (0 = keep resident forever)
game_auto_unload = true       # auto-unload ASR shortly after a Steam/Proton/Wine game launches
game_unload_grace_seconds = 5 # idle grace seconds before game auto-unload triggers
num_threads = 4               # CPU threads for ONNX Runtime (4 is optimal on Steam Deck)
hotwords = ""                 # optional comma-separated biasing words (e.g. "Steam Deck,Vulkan,GitHub")
language = ""                 # optional default Qwen3-ASR language hint (e.g. "English", "" = auto)

[dictation]
button = "L4"                 # L4, L5, R4, R5, L1, R1, DPAD_UP/DOWN/LEFT/RIGHT, or "NONE" (hotkey-only); auto hot-loads ASR
preload_button = "NONE"       # optional dedicated button to hot-load ASR without starting mic
mode = "toggle"               # "toggle" (continuous dictation) or "hold" (push-to-talk)
live_preview = false          # opt-in Stage-1 streaming preview (uses ~400 MB extra RAM)
hud = true                    # zero-polling multi-line Wayland LayerShell status pill (with qml6 fallback)
hud_idle_close_seconds = 60   # close HUD overlay after N idle seconds (0 = keep resident)
hud_commit_hold_seconds = 4.0 # seconds to keep the HUD + Clear pill visible after stopping dictation
warm_mic = true               # keep PipeWire mic warm between back-to-back phrases
idle_mic_close_seconds = 45   # close idle PipeWire mic after N seconds (0 = always warm; 45s restores BT A2DP)
auto_stop_silence_seconds = 60 # auto-pause toggle mode after N seconds of silence (0 = disabled)
min_silence = 0.70            # pause duration (seconds) before VAD cuts a speech segment
min_speech = 0.15             # minimum speech duration (seconds) to trigger VAD
vad_threshold = 0.45          # Silero VAD sensitivity (0.0 - 1.0)
min_segment_sec = 0.10        # discard VAD segments shorter than N seconds
preroll_frames = 15           # warm mic pre-roll frames (15 * 32 ms = 480 ms)
segment_pad_ms = 160          # leading & trailing silence padding (ms) added before ASR
language = ""                 # optional per-request language hint sent to voice_server ("" = auto)
stitch_segments = true        # merge consecutive short-gap audio segments before ASR (live dictation)
stitch_merge_wait_seconds = 0.35 # brief wait after VAD cut to coalesce quick continuations (flushes on stop)
stitch_max_gap_seconds = 1.20 # max audio gap (seconds) eligible for pre-ASR segment merging
stitch_max_duration_seconds = 12.0 # max merged audio length (seconds)
stitch_punctuation = true     # pause-based punctuation stitching in --test-vad / batch transcript joins
stitch_sentence_pause_seconds = 1.50 # pause threshold (seconds) separating sentences in batch stitching
stitch_lowercase_continuation = true # lowercase Latin continuation after stripped mid-sentence period
debug_dump_dir = ""           # opt-in directory to save VAD WAVs + segments.jsonl ("" = off)
restore_clipboard = true      # restore plain-text clipboard after pasting
paste_with_shift = false      # set true to send Ctrl+Shift+V (e.g. terminals)
chinese_variant = "none"      # optional OpenCC profile: "none", "s2t", "s2tw", "s2twp", "s2hk", "t2s"
```

| Environment Variable | Default | Purpose |
| :--- | :--- | :--- |
| `DECKVOX_CONFIG` | `~/.config/deckvox/config.toml` | Path to the TOML configuration file |
| `VOICE_HOST` / `VOICE_PORT` | `127.0.0.1` / `8765` | Local bind address and port (localhost only by default) |
| `VOICE_NUM_THREADS` | `4` | ONNX Runtime CPU threads (4 matches Steam Deck's physical cores) |
| `VOICE_LAZY_LOAD` | `1` | `1` keeps ASR unloaded on startup until first dictation trigger or API call |
| `VOICE_IDLE_UNLOAD_SECONDS` | `90` | Unload ASR model and call `malloc_trim(0)` after N idle seconds (`0` disables) |
| `VOICE_GAME_AUTO_UNLOAD` | `1` | `1` automatically unloads ASR when a Steam/Proton/Wine game is detected running |
| `VOICE_GAME_UNLOAD_GRACE_SECONDS` | `5` | Idle grace seconds before game auto-unload triggers |
| `VOICE_HOTWORDS` | `""` | Optional comma-separated hotwords to boost recognition of technical terms |
| `VOICE_LANGUAGE` | `""` | Optional default Qwen3-ASR language hint (`stream.set_option("language", ...)`) |
| `VOICE_MAX_UPLOAD_MB` | `25` | Maximum audio upload size per request |
| `DICTATION_BUTTON` | `L4` | `L4`, `L5`, `R4`, `R5`, `L1`, `R1`, `DPAD_UP`, `DPAD_RIGHT`, `DPAD_LEFT`, `DPAD_DOWN`, or `NONE` |
| `DICTATION_PRELOAD_BUTTON` | `NONE` | Optional dedicated button to hot-load ASR without starting recording |
| `DICTATION_MODE` | `toggle` | `toggle` (press to start/stop) or `hold` (push-to-talk) |
| `DICTATION_LIVE_PREVIEW` | `0` | `0` disables Stage-1 streaming preview to save ~400 MB RAM; `1` enables it |
| `DICTATION_HUD_IDLE_CLOSE` | `60` | Seconds after hiding before closing the HUD overlay to reclaim RAM (`0` keeps open) |
| `DICTATION_HUD_COMMIT_HOLD` | `4.0` | Seconds to keep the HUD + `✕ Clear` pill visible after stopping dictation |
| `DICTATION_WARM_MIC` | `1` | `1` keeps low-latency 480 ms pre-roll warm; `0` opens mic strictly on demand |
| `DICTATION_IDLE_MIC_CLOSE` | `45` | Seconds of idle before closing warm `pw-record` stream (`0` keeps always open) |
| `DICTATION_AUTO_STOP_SILENCE` | `60` | Seconds of silence before auto-pausing `toggle` mode (`0` disables) |
| `DICTATION_MIN_SILENCE` | `0.70` | Seconds of silence before VAD cuts a speech segment |
| `DICTATION_MIN_SPEECH` | `0.15` | Minimum speech duration (seconds) to trigger VAD |
| `DICTATION_VAD_THRESHOLD` | `0.45` | Silero VAD probability threshold (`0.0`–`1.0`) |
| `DICTATION_MIN_SEGMENT_SEC` | `0.10` | Minimum VAD segment length (seconds); shorter clips are discarded |
| `DICTATION_PREROLL_FRAMES` | `15` | Warm mic pre-roll frames (`15 × 32 ms = 480 ms`) |
| `DICTATION_SEGMENT_PAD_MS` | `160` | Leading and trailing silence padding (ms) added before ASR |
| `DICTATION_LANGUAGE` | `""` | Optional per-request language hint passed to `voice_server` |
| `DICTATION_STITCH_SEGMENTS` | `1` | `1` merges short-gap audio chunks before ASR in live dictation |
| `DICTATION_STITCH_MERGE_WAIT` | `0.35` | Extra seconds to wait after VAD cut to coalesce quick continuations (`0` = no wait) |
| `DICTATION_STITCH_MAX_GAP` | `1.20` | Max gap (seconds) between segments eligible for pre-ASR merging |
| `DICTATION_STITCH_MAX_DURATION` | `12.0` | Max combined duration (seconds) for merged audio segments |
| `DICTATION_STITCH_PUNCTUATION` | `1` | `1` enables pause-based punctuation stitching in `--test-vad` / batch joins |
| `DICTATION_STITCH_SENTENCE_PAUSE` | `1.50` | Pause threshold (seconds) for sentence boundaries in batch stitching |
| `DICTATION_STITCH_LOWERCASE` | `1` | `1` lowercases Latin continuations after stripped mid-sentence periods |
| `DICTATION_DEBUG_DUMP_DIR` | `""` | Opt-in directory to dump VAD WAV clips + `segments.jsonl` (off by default) |
| `DICTATION_VOICE_COMMANDS` | `1` | `1` enables bilingual voice commands and spoken punctuation |
| `DICTATION_CHINESE_VARIANT` | `none` | Optional OpenCC Chinese script profile: `none` (default, raw model output), `s2t`, `s2tw`, `s2twp`, `s2hk`, or `t2s` |
| `DICTATION_PASTE_SHIFT` | `0` | `1` sends `Ctrl+Shift+V` instead of `Ctrl+V` |

## Bilingual Voice Commands & Spoken Punctuation (English + Simplified/Traditional Chinese)
- **Composable Command Chains (all-or-nothing safe):** Chain up to 8 actions in one breath using natural connectors (`、` / `然后`/`然後` / `再` / `并`/`並` / `and` / `then`), e.g. `全选、复制、再粘贴` / `全選、複製、再貼上`, `帮我全选、复制、移到结尾、换行、再贴上` / `幫我全選、複製、移到結尾、換行、再貼上`, or `select all, copy, then paste and press enter`. If any clause is normal prose, zero actions fire and the entire sentence is pasted literally.
- **Editing & Deletions:** `backspace` / `backspace N` / `退格两次`/`退格兩次` / `删掉三个字`/`刪掉三個字`, `delete word` / `delete 3 words` / `删词`/`刪詞`, `delete that` / `scratch that` / `刚才讲错了`/`剛才講錯了` / `重讲`/`重講`, `delete line` / `整行删掉`/`整行刪掉`, `undo` / `undo N` / `撤销两次`/`撤銷兩次` / `复原`/`復原`, `redo` / `redo N` / `重做`, `select all` / `全选`/`全選`, `clear all` / `全选并删除`/`全選並刪除` / `清空`.
- **Clipboard, Navigation & Control:** `copy` / `拷贝`/`拷貝` / `复制`/`複製`, `copy all` / `全部复制`/`全部複製`, `cut` / `剪切`/`剪下`, `paste` / `粘贴`/`貼上`, `save file` / `保存文件`/`存檔`/`存档`, `press enter` / `回车`/`回車`/`送出`, `space` / `空格`/`空白鍵`, `tab`, `escape`, `跳到开头`/`跳到開頭` / `跳到结尾`/`跳到結尾`, `拉到最上面` / `拉到最下面`, `往上滑两次`/`往上滑兩次` / `往下滑两次`/`往下滑兩次`, `往左移三个字`/`往左移三個字` / `往上移两行`/`往上移兩行`, `stop dictation` / `停止听写`/`停止聽寫`.
- **Spoken Punctuation (inline or standalone):** `new line` / `换行`/`換行`, `new paragraph` / `新段落`, `comma` / `逗号`/`逗號`, `period` / `句号`/`句號`, `question mark` / `问号`/`問號`, `exclamation mark` / `感叹号`/`驚嘆號`, `colon` / `冒号`/`冒號`, `semicolon` / `分号`/`分號`, `ellipsis` / `省略号`/`刪節號`, `open/close quote` / `左/右引号`/`左/右引號`, `open/close parenthesis` / `左/右括号`/`左/右括號`, `左/右书名号`/`左/右書名號`.

## HTTP API (`http://127.0.0.1:8765`)
- `GET /health` — Model load state (`asr_loaded`, `asr_loading`), idle & game auto-unload settings, thread count, default `language`, current & peak RSS MB
- `POST /v1/models/load` — Hot-load `Qwen3-ASR-0.6B` into RAM (idempotent; refreshes idle timer)
- `POST /v1/models/unload` — Unload ASR model and reclaim OS RAM immediately
- `POST /v1/audio/transcriptions` — OpenAI Whisper-compatible multipart upload (`json` or `text`, optional `language` form field; auto-loads if unloaded)
- `POST /v1/audio/transcriptions/pcm16` — Low-overhead raw 16 kHz mono signed 16-bit PCM body (optional `?language=...` query parameter; auto-loads if unloaded)

## CLI & Diagnostics
```bash
# Check server status & RAM usage (`.venv/bin/deckvox` or `.venv/bin/python voice_cli.py`)
.venv/bin/deckvox health

# Manually hot-load, unload, or toggle dictation
.venv/bin/deckvox load
.venv/bin/deckvox unload
.venv/bin/deckvox toggle

# Run live hot-load -> transcribe -> unload smoke test
.venv/bin/deckvox selftest

# Monitor live Steam Deck buttons for 10 seconds
.venv/bin/deckvox-daemon --test-buttons 10

# Test Silero VAD + ASR + pause-based stitching on a 16 kHz WAV clip
.venv/bin/deckvox-daemon --test-vad clip.wav

# Toggle dictation via shell script or KDE Global Shortcut
bash scripts/dictate-toggle.sh

# Run unit tests (no model downloads required)
.venv/bin/python -m unittest discover -s tests -v
# Or, after installing dev extras (`pip install -e ".[dev]"`):
pytest -v
```

## How Deckvox Differs from Existing Tools
Deckvox builds alongside several existing voice-input projects in the Steam Deck and Linux ecosystem:
- [`silverfoxy/decktation`](https://github.com/silverfoxy/decktation) — Decky Loader plugin focused on Game Mode / MMO chat (Whisper + game presets).
- [`kamjin3086/steamdeck-desktop-voice-input`](https://github.com/kamjin3086/steamdeck-desktop-voice-input) — Qt Desktop Mode GUI using `sherpa-onnx` for dictation (no voice command execution).
- [`goodroot/hyprwhspr`](https://github.com/goodroot/hyprwhspr) & [`peteonrails/voxtype`](https://github.com/peteonrails/voxtype) — General Linux/Wayland dictation daemons.

Deckvox focuses on a distinct scope:
- **SteamOS A/B-update-safe `$HOME`-only install:** Uses `uv` / virtualenv and user `systemd` units with zero `pacman` packages, zero `/usr` edits, and no `ydotool` daemon.
- **Zero-idle-footprint lazy loading:** Unloads `Qwen3-ASR-0.6B` on idle with glibc `malloc_trim(0)` (~91–120 MB total idle RAM across server + daemon, 0% GPU), auto-closes the Wayland HUD, and closes the PipeWire mic after idle so Bluetooth headsets return to A2DP stereo.
- **Direct Valve HID (`28DE:1205`) hardware trigger:** Reads Steam Deck paddles, bumpers, or D-pad directly without Decky Loader or Steam Input remapping.
- **Local OpenAI-compatible HTTP API (`127.0.0.1:8765`):** Exposes `/v1/audio/transcriptions` and `/v1/audio/transcriptions/pcm16` for reuse by scripts or local tools.
- **All-or-nothing composable bilingual (EN/ZH) voice command chains:** Chains up to 8 editing/navigation actions in one utterance while falling back to literal text if any clause is normal prose.

## License
Code is licensed under the [Apache License 2.0](LICENSE). Downloaded open-weight models and runtimes remain under their upstream licenses; see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
