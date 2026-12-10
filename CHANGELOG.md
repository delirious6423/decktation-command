# Changelog

All notable changes to **Deckvox** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed (swarm review rounds 1-5)
- Daemon no longer dies on transient clipboard/HUD/thread errors; clipboard restore lifecycle fixed (no stranded transcripts, history only for successful pastes); segment clearing always backspaces (never `Ctrl+Z`); single-instance guard; stitch backspaces fail closed on unknown focus.
- ASR server: decoded-audio duration cap, ffmpeg stdin-pipe decoding (playlist local-file reads blocked), request guards (body size, Host/Origin, optional `VOICE_API_TOKEN`), OpenAI error envelope, `verbose_json`, cancellation-safe model lock.
- HUD/CLI/installer hardening: SHM buffer deferral, Wayland wire guards, PID identity checks before signalling, per-invocation CLI command files, systemd unit injection/escaping fixes, `setup.sh` rerun recovery with pinned SHA-256 checksums.
- Round 3: empty config values no longer collapse to `.` paths; server `[server]` token/models honored by the daemon; generation-scoped pending accounting; HUD redraw-loop fix; atomic CLI command publishing; `poll()`-based ffmpeg streaming; installer IPv6/port/path validation and destination preflight.
- Round 4: present-but-empty env overrides TOML back to defaults (matching the installer's forwarding contract); worker/HUD failure guards; failed-paste honesty in HUD/voice chains; spoken count `0` is not a command; chunked body limits on all POSTs; `httpx.InvalidURL` handling; QML HUD elides from the left like the native path.
- Round 5: runtime-dir/config-path empty-value hardening; clipboard restore race closed; dispatch/previewer error isolation; Unicode-digit spoken counts; truncated chunked-body handlers no longer execute; bracketed-IPv6 bind normalization; installer IPv6/loopback validation; setup preflight ordering.

### Upgrade note
- Re-run `bash scripts/setup.sh` and `bash scripts/install-user-service.sh` after pulling: generated systemd units and venv dependencies are not refreshed by `git pull` alone.

## [0.3.0] - 2026-12-08

### Added
- **Window-Aware Terminal Auto-Paste (`paste_shortcut = "auto"`)** ([#1](https://github.com/delirious6423/deckvox/pull/1)):
  - Automatically detects focused terminal emulators (`konsole`, `yakuake`, `kitty`, `alacritty`, `ghostty`, `wezterm`, `foot`, `xterm`, `gnome-terminal`, `warp`, `tabby`, etc.) across KDE Wayland (`kdotool`, KDE Plasma 5/6 KWin Scripting D-Bus via `qdbus6` + `journalctl`) and X11/XWayland (zero-fork `ctypes` `libX11` `_NET_ACTIVE_WINDOW` `WM_CLASS`) to send `Ctrl+Shift+V` in terminals and `Ctrl+V` elsewhere.
- **Screenshot-Safe Multi-MIME Clipboard Preservation (`ClipboardSnapshot`)** ([#1](https://github.com/delirious6423/deckvox/pull/1)):
  - Snapshots and restores binary clipboard payloads (`image/png`, `image/jpeg`, `image/webp`, `image/bmp`, `text/uri-list`, up to `8 MB`) in addition to plain text so Spectacle screenshots are no longer clobbered by dictation pastes.
- **Fixed-Canvas Wayland HUD, Top/OSK-Safe Anchor & Live 4-Bar RMS Meter** ([#5](https://github.com/delirious6423/deckvox/pull/5)):
  - Rebuilt `wayland_hud.py` around a single fixed transparent `960×224` ARGB32 surface painted centered with Cairo, eliminating per-character synchronous resize roundtrips, `memfd` reallocations, and horizontal edge jitter across 1-to-4-line wraps.
  - Added `hud_position = "top"` (default, `32 px` from top edge, clear of KDE's `44 px` bottom panel, chat inputs, and the Steam On-Screen Keyboard) and `"bottom"` (`56 px`).
  - Scaled `↻ Paste` and `✕ Clear` pills to thumb-friendly `38 px` height with `46 px` padded `wl_region` hitboxes (matching pointer/touch hit-testing).
  - Added real-time 4-bar audio RMS level meter (`0..8` at `≤ 12.5 Hz`) and `2.0 s` muted-mic (`0 dB` digital silence) HUD warning (`dead_mic_warn_seconds`).
- **10-Item RAM-Backed Transcript Ring Buffer (`paste-last` / `history`)** ([#5](https://github.com/delirious6423/deckvox/pull/5)):
  - Retains the last 10 transcripts in `$XDG_RUNTIME_DIR/deckvox/history.json` (`0600`, zero SSD writes), accessible via the HUD `↻ Paste` pill, bilingual `"paste last"` / `"重貼上一句"` voice commands, or `deckvox paste-last` and `deckvox history`.
- **Single-Button `hybrid` Trigger & Context-Sensitive `R4` Escape** ([#3](https://github.com/delirious6423/deckvox/pull/3)):
  - Added `mode = "hybrid"` (default) where quick taps (`< 250 ms`) latch hands-free continuous dictation and holds (`≥ 250 ms`, configurable via `hybrid_hold_seconds`) promote to push-to-talk and flush immediately on release.
  - Added `cancel_button = "R4"` (default): aborts VAD and discards in-flight ASR before pasting while speaking/transcribing, or triggers `clear_last_segment()` during the `4.0 s` post-paste toast (idle presses pass through untouched so stock `R4` = `Page Up` works normally).
  - Added `deckvox cancel` CLI subcommand and bilingual `"cancel dictation"` / `"取消聽寫"` voice commands.
- **Native Steam Deck Trackpad Haptics (`0x8F`)** ([#3](https://github.com/delirious6423/deckvox/pull/3)):
  - Emits tactile `HIDIOCSFEATURE` pulses on Valve HID `28DE:1205` (`O_RDWR` with automatic `O_RDONLY` fallback) for dictation start, voice commands, and cancel/clear (`haptics = true`).
- **Adaptive Short-Command Coalescing, Live Period Stitching & `[vocabulary]` Aliases** ([#4](https://github.com/delirious6423/deckvox/pull/4)):
  - Fast-paths short (`≤ 1.40 s`) clips with a `0.10 s` coalesce wait (vs. `0.35 s` for prose) so standalone voice commands fire `250 ms` faster.
  - Wired `stitch_transcript_pair()` into the live transcription worker to strip spurious trailing periods across mid-sentence pauses (`1.20 s < gap < 1.50 s`) and lowercase Latin continuations.
  - Added deterministic `[vocabulary]` alias replacements in `~/.config/deckvox/config.toml` (case-insensitive whole-word for ASCII, exact for CJK).
- **Pre-0.3.0 Enhancements Merged Ahead of Stack**:
  - Bilingual `space` / `空白鍵` voice command and uinput `KEY_SPACE` mapping (`0d0872e`).
  - D-pad hardware triggers (`DPAD_UP/DOWN/LEFT/RIGHT`), zero-polling native Wayland `LayerShell` HUD, and game-aware ASR auto-unload (`c4e403f`).
  - Improved Silero VAD onset accuracy (480 ms pre-roll, 160 ms padding), pre-ASR segment coalescing, `--test-vad` diagnostics, and interactive HUD `✕ Clear` pill (`5d3ded0`).

### Fixed
- **Prevented `SIGTSTP` (`Ctrl+Z`) Terminal Suspend on `✕ Clear`** ([#1](https://github.com/delirious6423/deckvox/pull/1)): Terminal pastes now record `_last_pasted_in_terminal` and always clear via `Backspace × N` instead of falling back to `Ctrl+Z` above 120 characters, avoiding accidental suspension of foreground CLI jobs (`vim`, `ssh`, coding agents).
- **Interruptible Cold-Mic Wake** ([#3](https://github.com/delirious6423/deckvox/pull/3)): Polls `_mic_ready_event` in `40 ms` slices so queued stop/cancel commands interrupt Bluetooth HFP mic wake immediately without stalling or playing a late `"ON"` chime.
- **Early-Boot HUD Display Discovery** (`909a9d6`): Dynamically discovers active `WAYLAND_DISPLAY` / `DISPLAY` sockets when started before Plasma exports session environment variables.

## [0.2.0] - 2026-12-06

### Added
- Initial public release of Deckvox:
  - Offline OpenAI-compatible FastAPI ASR server (`voice_server.py`) powered by `Qwen3-ASR-0.6B` INT8 (`sherpa-onnx`) with lazy loading, idle auto-unload, and `malloc_trim(0)`.
  - Steam Deck raw HID hardware trigger daemon (`dictation_daemon.py`) with Silero VAD, warm PipeWire mic auto-close, `/dev/uinput` auto-paste, and QML6 floating HUD.
  - Composable bilingual (English + Simplified/Traditional Chinese) voice command and spoken punctuation engine (`voice_commands.py`) with optional OpenCC script conversion.
  - CLI (`voice_cli.py`), systemd user service installer (`scripts/install-user-service.sh`), and unit test suite (`tests/test_voice_stack.py`).
