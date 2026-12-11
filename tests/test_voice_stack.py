"""Unit tests for Deckvox voice_server, dictation_daemon, and voice_commands (no model weights required)."""

from __future__ import annotations

import asyncio
import os
import signal
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import numpy as np

import dictation_daemon
import voice_commands
import voice_server


class FakeStream:
    def __init__(self, text: str) -> None:
        self.samples: list[float] = []
        self.options: dict[str, str] = {}
        self.result = SimpleNamespace(text=text)

    def accept_waveform(self, _sr: int, samples) -> None:
        self.samples = list(samples)

    def set_option(self, key: str, value: str) -> None:
        self.options[key] = value


class FakeASR:
    def __init__(self, text: str = "hello world") -> None:
        self.text = text
        self.last_stream: FakeStream | None = None

    def create_stream(self) -> FakeStream:
        self.last_stream = FakeStream(self.text)
        return self.last_stream

    def decode_stream(self, _stream: FakeStream) -> None:
        return None


class TestVoiceServer(unittest.TestCase):
    def _run(self, coro):
        return asyncio.run(coro)

    def test_lazy_hot_load_transcribe_and_unload(self) -> None:
        async def scenario() -> None:
            old_asr = voice_server.asr_engine
            old_last = voice_server.asr_last_used
            old_load_sec = voice_server.asr_last_load_sec
            voice_server.asr_engine = None
            voice_server.asr_last_used = 0.0
            voice_server.asr_last_load_sec = None
            load_calls = 0

            def fake_loader():
                nonlocal load_calls
                load_calls += 1
                return FakeASR("测试 ok")

            try:
                with patch.object(voice_server, "_load_asr", side_effect=fake_loader):
                    transport = httpx.ASGITransport(app=voice_server.app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                        # Starts unloaded in low-RAM mode
                        h0 = (await client.get("/health")).json()
                        self.assertEqual(h0["status"], "ok")
                        self.assertTrue(h0["asr_enabled"])
                        self.assertFalse(h0["asr_loaded"])

                        # Explicit hot-load
                        l1 = (await client.post("/v1/models/load")).json()
                        self.assertTrue(l1["loaded"])
                        self.assertFalse(l1["already_loaded"])
                        self.assertEqual(load_calls, 1)

                        # Idempotent second load does not reload
                        l2 = (await client.post("/v1/models/load")).json()
                        self.assertTrue(l2["loaded"])
                        self.assertTrue(l2["already_loaded"])
                        self.assertEqual(load_calls, 1)

                        # Raw PCM16 transcription works
                        pcm = (np.zeros(1600, dtype=np.int16)).tobytes()
                        r = await client.post("/v1/audio/transcriptions/pcm16", content=pcm)
                        self.assertEqual(r.status_code, 200)
                        self.assertEqual(r.json()["text"], "测试 ok")

                        # Manual unload releases engine
                        u1 = (await client.post("/v1/models/unload")).json()
                        self.assertFalse(u1["loaded"])
                        self.assertTrue(u1["unloaded"])
                        self.assertIsNone(voice_server.asr_engine)

                        # Unloading again is a clean no-op
                        u2 = (await client.post("/v1/models/unload")).json()
                        self.assertFalse(u2["unloaded"])

                        # Transcription while unloaded automatically hot-loads again
                        r2 = await client.post("/v1/audio/transcriptions/pcm16", content=pcm)
                        self.assertEqual(r2.status_code, 200)
                        self.assertEqual(r2.json()["text"], "测试 ok")
                        self.assertEqual(load_calls, 2)
            finally:
                voice_server.asr_engine = old_asr
                voice_server.asr_last_used = old_last
                voice_server.asr_last_load_sec = old_load_sec

        self._run(scenario())

    def test_idle_unload_respects_activity_timestamp(self) -> None:
        async def scenario() -> None:
            old_asr = voice_server.asr_engine
            old_last = voice_server.asr_last_used
            old_idle = voice_server.IDLE_UNLOAD_SECONDS
            voice_server.asr_engine = FakeASR("ok")
            voice_server.IDLE_UNLOAD_SECONDS = 60.0
            try:
                # Recently used: idle unload must NOT drop the engine
                voice_server.asr_last_used = voice_server.time.monotonic()
                async with voice_server.asr_lock:
                    dropped = await voice_server._unload_asr_locked("idle")
                self.assertFalse(dropped)
                self.assertIsNotNone(voice_server.asr_engine)

                # Past idle window: idle unload drops the engine
                voice_server.asr_last_used = voice_server.time.monotonic() - 120.0
                async with voice_server.asr_lock:
                    dropped = await voice_server._unload_asr_locked("idle")
                self.assertTrue(dropped)
                self.assertIsNone(voice_server.asr_engine)
            finally:
                voice_server.asr_engine = old_asr
                voice_server.asr_last_used = old_last
                voice_server.IDLE_UNLOAD_SECONDS = old_idle

        self._run(scenario())

    def test_language_option_and_no_per_request_malloc_trim(self) -> None:
        async def scenario() -> None:
            old_asr = voice_server.asr_engine
            old_lang = voice_server.DEFAULT_LANGUAGE
            fake = FakeASR("from here")
            voice_server.asr_engine = fake
            voice_server.DEFAULT_LANGUAGE = "English"
            try:
                with patch.object(voice_server, "_trim_malloc_only") as mock_trim:
                    transport = httpx.ASGITransport(app=voice_server.app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                        pcm = (np.zeros(1600, dtype=np.int16)).tobytes()
                        # Uses server default language
                        r1 = await client.post("/v1/audio/transcriptions/pcm16", content=pcm)
                        self.assertEqual(r1.status_code, 200)
                        assert fake.last_stream is not None
                        self.assertEqual(fake.last_stream.options.get("language"), "English")

                        # Per-request query param overrides default
                        r2 = await client.post("/v1/audio/transcriptions/pcm16?language=Chinese", content=pcm)
                        self.assertEqual(r2.status_code, 200)
                        self.assertEqual(fake.last_stream.options.get("language"), "Chinese")

                        # Multipart /v1/audio/transcriptions language form field
                        import io as _io

                        import soundfile as _sf

                        wav_buf = _io.BytesIO()
                        _sf.write(wav_buf, np.zeros(1600, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
                        r3 = await client.post(
                            "/v1/audio/transcriptions",
                            files={"file": ("clip.wav", wav_buf.getvalue(), "audio/wav")},
                            data={"language": "Japanese"},
                        )
                        self.assertEqual(r3.status_code, 200)
                        self.assertEqual(fake.last_stream.options.get("language"), "Japanese")

                        # Per-request malloc_trim must NOT be called during transcription
                        mock_trim.assert_not_called()

                        # Unload still calls malloc_trim via _release_memory_to_os
                        u = await client.post("/v1/models/unload")
                        self.assertEqual(u.status_code, 200)
                        self.assertEqual(mock_trim.call_count, 1)
            finally:
                voice_server.asr_engine = old_asr
                voice_server.DEFAULT_LANGUAGE = old_lang

        self._run(scenario())


class TestDictationDaemonHelpers(unittest.TestCase):
    def test_needs_trailing_space_unicode(self) -> None:
        self.assertTrue(dictation_daemon._needs_trailing_space("Hello world."))
        self.assertTrue(dictation_daemon._needs_trailing_space("café"))
        self.assertTrue(dictation_daemon._needs_trailing_space("über"))
        self.assertFalse(dictation_daemon._needs_trailing_space("你好。"))
        self.assertFalse(dictation_daemon._needs_trailing_space("中文"))
        self.assertFalse(dictation_daemon._needs_trailing_space("already spaced "))
        self.assertFalse(dictation_daemon._needs_trailing_space(""))

    def test_decode_deck_button(self) -> None:
        base = bytearray(64)
        base[2] = 0x09
        base[3] = 0x40
        # Explicit Steam Deck HID bit contract for D-pad + L5 (all share byte 9)
        self.assertEqual(dictation_daemon.DECK_BUTTON_MAP["DPAD_UP"], (9, 1 << 0))
        self.assertEqual(dictation_daemon.DECK_BUTTON_MAP["DPAD_RIGHT"], (9, 1 << 1))
        self.assertEqual(dictation_daemon.DECK_BUTTON_MAP["DPAD_LEFT"], (9, 1 << 2))
        self.assertEqual(dictation_daemon.DECK_BUTTON_MAP["DPAD_DOWN"], (9, 1 << 3))
        self.assertEqual(dictation_daemon.DECK_BUTTON_MAP["L5"], (9, 1 << 7))

        for name, (byte_idx, mask) in dictation_daemon.DECK_BUTTON_MAP.items():
            pkt = bytearray(base)
            self.assertFalse(dictation_daemon.decode_deck_button(bytes(pkt), name))
            pkt[byte_idx] |= mask
            self.assertTrue(dictation_daemon.decode_deck_button(bytes(pkt), name))
            # Verify isolation: no other button falsely triggers
            for other in dictation_daemon.DECK_BUTTON_MAP:
                if other != name:
                    self.assertFalse(dictation_daemon.decode_deck_button(bytes(pkt), other))

        # Non-deck packet ignored
        wrong = bytearray(64)
        wrong[2] = 0x01
        self.assertIsNone(dictation_daemon.decode_deck_button(bytes(wrong), "R1"))

    def test_clipboard_leading_dash_uses_dbus_string_prefix(self) -> None:
        backend = dictation_daemon.ClipboardBackend()
        backend.wl_copy = None
        backend.dbus_send = "/usr/bin/dbus-send"
        with patch("dictation_daemon.subprocess.run") as mock_run:
            mock_run.return_value = SimpleNamespace(returncode=0)
            ok = backend.set_text("--dangerous -5")
            self.assertTrue(ok)
            cmd = mock_run.call_args[0][0]
            self.assertIn("string:--dangerous -5", cmd)

    def test_signal_handler_enqueues_without_locking(self) -> None:
        daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
        daemon.cmd_queue = dictation_daemon.queue.SimpleQueue()
        daemon._handle_signal(signal.SIGUSR1, None)
        daemon._handle_signal(signal.SIGUSR2, None)
        daemon._handle_signal(signal.SIGTERM, None)
        self.assertEqual(daemon.cmd_queue.get_nowait(), "toggle")
        self.assertEqual(daemon.cmd_queue.get_nowait(), "stop")
        self.assertEqual(daemon.cmd_queue.get_nowait(), "quit")

    def test_enqueue_segment_evicts_oldest_when_full(self) -> None:
        daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
        daemon.segment_queue = dictation_daemon.queue.Queue(maxsize=2)
        a = np.array([1.0], dtype=np.float32)
        b = np.array([2.0], dtype=np.float32)
        c = np.array([3.0], dtype=np.float32)
        daemon._enqueue_segment(a)
        daemon._enqueue_segment(b)
        daemon._enqueue_segment(c)
        self.assertEqual(daemon.segment_queue.get_nowait()[0], 2.0)
        self.assertEqual(daemon.segment_queue.get_nowait()[0], 3.0)

    def test_format_preview_text(self) -> None:
        self.assertEqual(dictation_daemon.format_preview_text("  HELLO   WORLD "), "hello world")
        self.assertEqual(dictation_daemon.format_preview_text("昨天是 MONDAY"), "昨天是 monday")
        self.assertEqual(dictation_daemon.format_preview_text("Mixed Case"), "Mixed Case")
        self.assertEqual(dictation_daemon.format_preview_text("   "), "")
        long_text = "a" * 120
        clipped = dictation_daemon.format_preview_text(long_text, max_chars=20)
        self.assertEqual(len(clipped), 20)
        self.assertTrue(clipped.startswith("…"))

    def test_previewer_generation_blocks_stale_hud_updates(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            hud = dictation_daemon.HudOverlay(Path(tmp), enabled=True)
            prev = dictation_daemon.StreamingPreviewer(Path(tmp), hud, enabled=False)
            prev.set_active(True)
            gen1 = prev._generation
            self.assertTrue(prev._is_current(gen1))
            prev.set_active(False)
            self.assertFalse(prev._is_current(gen1))
            hud.close()

    def test_hud_overlay_atomic_state_write(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            hud = dictation_daemon.HudOverlay(Path(tmp), enabled=True)
            hud.update(visible=True, state="listening", text="你好 world", hint="R1 to stop")
            data = json.loads((Path(tmp) / "hud_state.json").read_text(encoding="utf-8"))
            self.assertEqual(data["visible"], True)
            self.assertEqual(data["state"], "listening")
            self.assertEqual(data["text"], "你好 world")
            hud.close()

    def test_deckvox_config_and_runtime_naming(self) -> None:
        import os
        import tempfile
        from pathlib import Path

        self.assertEqual(voice_server.logger.name, "deckvox.server")
        self.assertEqual(dictation_daemon.logger.name, "deckvox.dictation")
        self.assertEqual(voice_server.app.title, "Deckvox Local ASR Server")
        if "DECKVOX_CONFIG" not in os.environ:
            self.assertEqual(voice_server.CONFIG_FILE.parts[-2:], ("deckvox", "config.toml"))
            self.assertEqual(dictation_daemon.CONFIG_FILE.parts[-2:], ("deckvox", "config.toml"))
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"XDG_RUNTIME_DIR": tmp}, clear=False):
                rt, is_tmp = dictation_daemon._get_runtime_dir()
                self.assertFalse(is_tmp)
                self.assertEqual(rt, Path(tmp) / "deckvox")

    def test_cfg_int_and_float_reject_booleans(self) -> None:
        with patch.dict(voice_server._CFG, {"num_threads": True, "idle_unload_seconds": False}, clear=False):
            self.assertEqual(voice_server._cfg_int("__NONEXISTENT_ENV__", "num_threads", 4), 4)
            self.assertEqual(voice_server._cfg_float("__NONEXISTENT_ENV__", "idle_unload_seconds", 300.0), 300.0)
        with patch.dict(dictation_daemon._CFG, {"preroll_frames": True, "min_silence": False}, clear=False):
            self.assertEqual(dictation_daemon._cfg_int("__NONEXISTENT_ENV__", "preroll_frames", 10), 10)
            self.assertEqual(dictation_daemon._cfg_float("__NONEXISTENT_ENV__", "min_silence", 0.52), 0.52)

    def test_warmup_failure_clears_loading_hud_and_never_freezes(self) -> None:
        import json
        import tempfile
        import threading
        import time
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
            daemon.state_lock = threading.Lock()
            daemon.stop_event = threading.Event()
            daemon._warmup_lock = threading.Lock()
            daemon._warmup_in_flight = False
            daemon.active = True
            daemon._in_speech = False
            daemon._pending_segments = 0
            daemon.button = "R1"
            daemon.server_url = "http://test"
            daemon.hud = dictation_daemon.HudOverlay(Path(tmp), enabled=True)

            def slow_fail(*_args, **_kwargs):
                time.sleep(0.45)
                raise httpx.ConnectError("connection refused")

            daemon._warmup_http = SimpleNamespace(post=slow_fail)
            daemon._trigger_model_warmup(show_ready_toast=False)
            # Wait past 0.35s timer so loading state appears, then past failure
            time.sleep(0.65)

            state = json.loads((Path(tmp) / "hud_state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["state"], "error")
            self.assertIn("failed", state["text"].lower())
            self.assertFalse(daemon._warmup_in_flight)
            daemon.hud.close()

    def test_auto_stop_silence_pauses_toggle_mode(self) -> None:
        import json
        import tempfile
        import threading
        import time
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
            daemon.state_lock = threading.Lock()
            daemon.stop_event = threading.Event()
            daemon.segment_queue = dictation_daemon.queue.Queue(maxsize=4)
            daemon.mode = "toggle"
            daemon.active = True
            daemon._in_speech = False
            daemon._speech_preroll = dictation_daemon.collections.deque(maxlen=4)
            daemon._pending_segments = 0
            daemon.warm_mic = True
            daemon.flush_requested = False
            daemon.auto_stop_silence_sec = 10.0
            daemon._last_speech_ts = time.monotonic() - 15.0
            daemon._last_dictation_end = 0.0
            daemon.ondemand_thread = None
            daemon.ondemand_stop = threading.Event()
            daemon.chime_files = {}
            daemon.hud = dictation_daemon.HudOverlay(Path(tmp), enabled=True)
            daemon.previewer = dictation_daemon.StreamingPreviewer(Path(tmp), daemon.hud, enabled=False)

            daemon._check_auto_stop_silence()
            self.assertFalse(daemon.active)
            state = json.loads((Path(tmp) / "hud_state.json").read_text(encoding="utf-8"))
            self.assertIn("idle silence", state["text"])
            daemon.hud.close()

    def test_hud_expected_idle_exit_does_not_disable_hud(self) -> None:
        import tempfile
        from pathlib import Path

        class FakeProc:
            pid = 424242
            stderr = None

            def __init__(self) -> None:
                self.terminated = False

            def terminate(self) -> None:
                self.terminated = True

            def wait(self, timeout=None) -> int:
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            hud = dictation_daemon.HudOverlay(Path(tmp), enabled=True, idle_close_sec=0.05)
            fake_proc = FakeProc()
            hud.proc = fake_proc
            hud._last_payload = (False, "idle", "", "")
            hud._on_idle_close()
            self.assertTrue(fake_proc.terminated)
            self.assertIsNone(hud.proc)
            # Watcher seeing expected exit keeps HUD enabled
            hud._watch_stderr_and_exit(fake_proc)
            self.assertTrue(hud.enabled)
            hud.close()

    def test_hud_sigusr1_does_not_disable_and_stale_auto_clear_is_ignored(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        class SigUsr1Proc:
            pid = 515151
            stderr = None

            def wait(self, timeout=None) -> int:
                return -signal.SIGUSR1

        class CrashProc:
            pid = 616161
            stderr = None

            def wait(self, timeout=None) -> int:
                return 1

        with tempfile.TemporaryDirectory() as tmp:
            hud = dictation_daemon.HudOverlay(Path(tmp), enabled=True)
            sig_proc = SigUsr1Proc()
            hud.proc = sig_proc
            hud._watch_stderr_and_exit(sig_proc)
            self.assertTrue(hud.enabled)
            self.assertIsNone(hud.proc)

            # Stale auto-clear generation must not clobber newer visible HUD
            hud.update(visible=True, state="listening", text="", hint="DPAD_UP to stop")
            stale_gen = hud._hide_gen - 1
            hud._on_auto_clear(stale_gen)
            data = json.loads((Path(tmp) / "hud_state.json").read_text(encoding="utf-8"))
            self.assertTrue(data["visible"])

            # Non-signal crash still disables HUD
            crash_proc = CrashProc()
            hud.proc = crash_proc
            hud._watch_stderr_and_exit(crash_proc)
            self.assertFalse(hud.enabled)
            hud.close()

    def test_voice_cli_toggle_targets_main_pid_only(self) -> None:
        import argparse

        import voice_cli

        with patch("voice_cli.shutil.which", return_value="/usr/bin/systemctl"), patch(
            "voice_cli.subprocess.run"
        ) as mock_run:
            mock_run.return_value = SimpleNamespace(returncode=0)
            voice_cli.cmd_toggle(argparse.Namespace())
            self.assertEqual(mock_run.call_count, 2)
            kill_cmd = mock_run.call_args_list[1][0][0]
            self.assertIn("--kill-who=main", kill_cmd)
            self.assertIn("SIGUSR1", kill_cmd)

    def test_clean_asr_text_strips_special_tokens(self) -> None:
        self.assertEqual(voice_server._clean_asr_text("<asr_text>D one."), "D one.")
        self.assertEqual(voice_server._clean_asr_text("language English<asr_text>Hello world"), "Hello world")
        self.assertEqual(voice_server._clean_asr_text("<|endoftext|>你好<|im_end|>"), "你好")
        self.assertEqual(voice_server._clean_asr_text("  Normal sentence.  "), "Normal sentence.")

    def test_detect_running_game_from_proc(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Non-game process
            (root / "100").mkdir()
            (root / "100" / "cmdline").write_bytes(b"/usr/bin/python3\x00dictation_daemon.py\x00")
            self.assertIsNone(voice_server._detect_running_game(root))

            # Steam game process
            (root / "200").mkdir()
            (root / "200" / "cmdline").write_bytes(b"/home/deck/.local/share/Steam/ubuntu12_32/reaper\x00SteamLaunch\x00AppId=1091500\x00--\x00game\x00")
            self.assertEqual(voice_server._detect_running_game(root), "steam:AppId=1091500")

            # Proton/Wine process
            (root / "200" / "cmdline").write_bytes(b"/usr/bin/wine64-preloader\x00game.exe\x00")
            self.assertEqual(voice_server._detect_running_game(root), "proton/wine")

    def test_hud_native_wayland_fallback_to_qml6(self) -> None:
        import tempfile
        from pathlib import Path

        class CrashProc:
            pid = 717171
            stdin = None
            stderr = None

            def wait(self, timeout=None) -> int:
                return 1

        with tempfile.TemporaryDirectory() as tmp:
            hud = dictation_daemon.HudOverlay(Path(tmp), enabled=True)
            hud._backend = "wayland"
            hud._qml_bin = "/usr/bin/qml6"
            hud._can_spawn = True
            crash_proc = CrashProc()
            hud.proc = crash_proc
            hud._watch_stderr_and_exit(crash_proc)
            self.assertTrue(hud.enabled)
            self.assertEqual(hud._backend, "qml6")
            hud.close()

    def test_wayland_hud_wire_roundtrip_eof_and_id_recycling(self) -> None:
        import struct

        import wayland_hud

        # String padding to 4-byte boundary
        packed = wayland_hud._pack_wl_str("abc")
        self.assertEqual(len(packed), 8)  # 4-byte len + "abc\0"
        packed2 = wayland_hud._pack_wl_str("ab")
        self.assertEqual(len(packed2), 8)  # 4-byte len + "ab\0" + 1 pad

        # _roundtrip terminates cleanly on compositor EOF instead of spinning
        hud = object.__new__(wayland_hud.WaylandHud)
        hud._next_id = 2
        hud._free_ids = []
        hud._rx_buf = b""
        hud.closed = False
        hud.sock = SimpleNamespace(sendall=lambda _b: None, recv=lambda _n: b"")
        hud._roundtrip()
        self.assertTrue(hud.closed)

        # wl_display.delete_id (oid=1, op=1) recycles object IDs
        hud._dispatch(1, 1, struct.pack("<I", 42))
        self.assertEqual(hud.alloc_id(), 42)

    def test_voice_copy_cancels_clipboard_restore_timer(self) -> None:
        import threading

        class DummyTimer:
            def __init__(self) -> None:
                self.cancelled = False

            def cancel(self) -> None:
                self.cancelled = True

        daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
        daemon._clip_lock = threading.Lock()
        daemon._saved_clip = "old clip"
        timer = DummyTimer()
        daemon._restore_timer = timer
        daemon._last_pasted_len = 5
        daemon.kbd = SimpleNamespace(available=True, send_key=lambda *_a, **_kw: None)

        action = voice_commands.VoiceAction(kind="key", key="c", ctrl=True, label="Copy")
        daemon._run_single_voice_action(action)
        self.assertTrue(timer.cancelled)
        self.assertIsNone(daemon._restore_timer)
        self.assertIsNone(daemon._saved_clip)

    def test_hud_survives_early_boot_without_display_env_and_discovers_wayland_socket(self) -> None:
        import os
        import socket
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            # Simulate early boot: no WAYLAND_DISPLAY / DISPLAY in env
            clean_env = {"XDG_RUNTIME_DIR": tmp}
            with patch.dict(os.environ, clean_env, clear=True):
                hud = dictation_daemon.HudOverlay(Path(tmp), enabled=True)
                hud.start()
                # Must stay enabled so HUD works once compositor starts
                self.assertTrue(hud.enabled)
                self.assertTrue(hud._can_spawn)

                # Now Wayland compositor creates wayland-0 socket
                sock_path = Path(tmp) / "wayland-0"
                srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    srv.bind(str(sock_path))
                    detected = dictation_daemon._detect_display_env()
                    self.assertEqual(detected.get("WAYLAND_DISPLAY"), "wayland-0")
                finally:
                    srv.close()
                hud.close()


class TestVoiceCommands(unittest.TestCase):
    def test_standalone_action_commands_en_and_zh(self) -> None:
        self.assertEqual(voice_commands.parse_voice_command("Backspace.").key, "backspace")
        self.assertEqual(voice_commands.parse_voice_command("退格。").key, "backspace")
        self.assertEqual(voice_commands.parse_voice_command("backspace 4").repeat, 4)
        self.assertEqual(voice_commands.parse_voice_command("Press enter!").key, "enter")
        self.assertEqual(voice_commands.parse_voice_command("回车").key, "enter")
        self.assertEqual(voice_commands.parse_voice_command("Space.").key, "space")
        self.assertEqual(voice_commands.parse_voice_command("press space").key, "space")
        self.assertEqual(voice_commands.parse_voice_command("空格").key, "space")
        self.assertEqual(voice_commands.parse_voice_command("空白鍵").key, "space")
        self.assertEqual(voice_commands.parse_voice_command("space 3").repeat, 3)
        self.assertEqual(voice_commands.parse_voice_command("空格两次").repeat, 2)
        self.assertEqual([a.key for a in voice_commands.parse_voice_commands("paste, space, then paste")], ["v", "space", "v"])
        self.assertIn("space", dictation_daemon.KEY_NAME_MAP)
        self.assertEqual(voice_commands.parse_voice_command("Scratch that.").kind, "delete_last")
        self.assertEqual(voice_commands.parse_voice_command("删掉刚才那句。").kind, "delete_last")
        self.assertEqual(voice_commands.parse_voice_command("Undo").ctrl, True)
        self.assertEqual([a.key for a in voice_commands.parse_voice_commands("全選並刪除。")], ["a", "backspace"])
        self.assertEqual([a.key for a in voice_commands.parse_voice_commands("全选并删除")], ["a", "backspace"])
        self.assertEqual(
            [a.key for a in voice_commands.parse_voice_commands("Select all and delete.")],
            ["a", "backspace"],
        )
        self.assertEqual(
            [a.key for a in voice_commands.parse_voice_commands("全選、複製、再貼上。")],
            ["a", "c", "v"],
        )
        self.assertEqual(
            [a.key for a in voice_commands.parse_voice_commands("幫我全選、複製、移到結尾、換行、再貼上")],
            ["a", "c", "end", "enter", "v"],
        )
        self.assertEqual(
            [a.key for a in voice_commands.parse_voice_commands("please select all, copy, then paste and press enter")],
            ["a", "c", "v", "enter"],
        )
        self.assertEqual(voice_commands.parse_voice_commands("我想要複製這段文字然後貼上"), [])
        self.assertEqual(voice_commands.parse_voice_command("刪掉三個字。").repeat, 3)
        self.assertEqual(voice_commands.parse_voice_command("退格兩次").repeat, 2)
        self.assertEqual(voice_commands.parse_voice_command("backspace five").repeat, 5)
        self.assertEqual(voice_commands.parse_voice_command("往左移三個字").key, "left")
        self.assertEqual(voice_commands.parse_voice_command("刪掉兩個詞").ctrl, True)
        self.assertEqual(voice_commands.parse_voice_command("delete 3 words").repeat, 3)
        self.assertEqual(voice_commands.parse_voice_command("剛才講錯了。").kind, "delete_last")
        self.assertEqual(voice_commands.parse_voice_command("重講。").kind, "delete_last")
        self.assertEqual(voice_commands.parse_voice_command("整行刪掉").kind, "delete_line")
        self.assertEqual(voice_commands.parse_voice_command("全部複製").kind, "copy_all")
        self.assertEqual(voice_commands.parse_voice_command("拷貝").key, "c")
        self.assertEqual(voice_commands.parse_voice_command("貼上去").key, "v")
        self.assertEqual(voice_commands.parse_voice_command("幫我存檔").key, "s")
        self.assertEqual(voice_commands.parse_voice_command("帮我存档").key, "s")
        self.assertEqual(voice_commands.parse_voice_command("储存档案").key, "s")
        self.assertEqual(voice_commands.parse_voice_command("刚刚讲错了").kind, "delete_last")
        self.assertEqual(voice_commands.parse_voice_command("复原一下").key, "z")
        self.assertEqual(voice_commands.parse_voice_command("往上卷").key, "pageup")
        self.assertEqual(voice_commands.parse_voice_command("往上滑兩次").repeat, 2)
        self.assertEqual(voice_commands.parse_voice_command("下一頁三次").key, "pagedown")
        self.assertEqual(voice_commands.parse_voice_command("下一頁三次").repeat, 3)
        self.assertEqual(voice_commands.parse_voice_command("往上移两行").key, "up")
        self.assertEqual(voice_commands.parse_voice_command("往上移两行").repeat, 2)
        self.assertEqual(voice_commands.parse_voice_command("up 3 lines").key, "up")
        self.assertEqual(voice_commands.parse_voice_command("up 3 lines").repeat, 3)
        self.assertEqual(voice_commands.parse_voice_command("down 2 times").key, "down")
        self.assertEqual(voice_commands.parse_voice_command("down 2 times").repeat, 2)
        capped = voice_commands.parse_voice_command("move left 50")
        self.assertEqual(capped.repeat, 20)
        self.assertIn("×20", capped.label)
        self.assertEqual(voice_commands.parse_voice_command("undo 3").repeat, 3)
        self.assertEqual(voice_commands.parse_voice_command("撤銷兩次").repeat, 2)
        self.assertEqual(voice_commands.parse_voice_command("拉到最上面").key, "home")
        self.assertEqual(voice_commands.parse_voice_command("往下滑").key, "pagedown")
        self.assertEqual(voice_commands.parse_voice_command("Stop dictation.").kind, "stop_dictation")

    def test_normal_sentences_never_trigger_commands(self) -> None:
        self.assertIsNone(voice_commands.parse_voice_command("Please delete this file and press enter."))
        self.assertIsNone(voice_commands.parse_voice_command("我想删除这个文件再按回车。"))
        self.assertIsNone(voice_commands.parse_voice_command("Do not undo my changes."))
        self.assertIsNone(voice_commands.parse_voice_command("I need more space."))
        self.assertIsNone(voice_commands.parse_voice_command("最上面。"))
        self.assertIsNone(voice_commands.parse_voice_command("up one"))

    def test_spoken_punctuation_en_and_zh(self) -> None:
        self.assertEqual(voice_commands.apply_spoken_punctuation("Question mark."), "?")
        self.assertEqual(voice_commands.apply_spoken_punctuation("句號"), "。")
        self.assertEqual(voice_commands.apply_spoken_punctuation("驚嘆號"), "！")
        self.assertEqual(
            voice_commands.apply_spoken_punctuation("Wait comma are you sure question mark"),
            "Wait, are you sure?",
        )
        self.assertEqual(
            voice_commands.apply_spoken_punctuation("Well ellipsis maybe dot dot dot"),
            "Well... maybe...",
        )
        self.assertEqual(
            voice_commands.apply_spoken_punctuation("我要分段处理这个问题"),
            "我要分段处理这个问题",
        )
        self.assertEqual(voice_commands.apply_spoken_punctuation("分段"), "\n\n")
        self.assertEqual(
            voice_commands.apply_spoken_punctuation("左引号 测试 右引号"),
            "“测试”",
        )
        self.assertEqual(
            voice_commands.apply_spoken_punctuation("你好 逗號 這是測試 句號"),
            "你好，這是測試。",
        )
        self.assertEqual(
            voice_commands.apply_spoken_punctuation("Hello new line world"),
            "Hello\nworld",
        )
        self.assertEqual(
            voice_commands.apply_spoken_punctuation("第一行 換行 第二行"),
            "第一行\n第二行",
        )
        self.assertEqual(
            voice_commands.apply_spoken_punctuation("左書名號 三體 右書名號"),
            "《三體》",
        )
        self.assertEqual(
            voice_commands.apply_spoken_punctuation("左引號 測試 右引號"),
            "「測試」",
        )

    def test_chinese_script_opencc_profiles(self) -> None:
        conv_twp = dictation_daemon.build_chinese_converter("s2twp")
        conv_t2s = dictation_daemon.build_chinese_converter("t2s")
        self.assertIsNotNone(conv_twp)
        self.assertIsNotNone(conv_t2s)
        self.assertEqual(
            dictation_daemon.convert_chinese("软件和内存测试。", conv_twp),
            "軟體和記憶體測試。",
        )
        self.assertEqual(
            dictation_daemon.convert_chinese("語音識別測試。", conv_t2s),
            "语音识别测试。",
        )
        self.assertEqual(
            dictation_daemon.format_preview_text("测试 VIDEO 内存", conv_twp),
            "測試 video 記憶體",
        )
        self.assertIsNone(dictation_daemon.build_chinese_converter("none"))
        # Commands work seamlessly under both Simplified and OpenCC-converted outputs
        for cmd_text in ("发送", "傳送", "撤销上一步", "撤銷上一步", "复原", "復原", "删掉刚才那句", "刪掉剛纔那句"):
            self.assertIsNotNone(voice_commands.parse_voice_command(cmd_text), f"Missed command: {cmd_text}")


    def test_stop_dictation_voice_command_clears_pending_and_hides_hud(self) -> None:
        import json
        import tempfile
        import threading
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
            daemon.state_lock = threading.Lock()
            daemon.stop_event = threading.Event()
            daemon.cmd_queue = dictation_daemon.queue.SimpleQueue()
            daemon.segment_queue = dictation_daemon.queue.Queue(maxsize=4)
            daemon.active = True
            daemon._in_speech = False
            daemon._speech_preroll = dictation_daemon.collections.deque(maxlen=4)
            daemon._pending_segments = 1
            daemon.warm_mic = True
            daemon.flush_requested = False
            daemon.ondemand_thread = None
            daemon.ondemand_stop = threading.Event()
            daemon.chime_files = {}
            daemon.zh_converter = None
            daemon.hud = dictation_daemon.HudOverlay(Path(tmp), enabled=True)
            daemon.previewer = dictation_daemon.StreamingPreviewer(Path(tmp), daemon.hud, enabled=False)
            daemon.kbd = dictation_daemon.UInputPasteKeyboard()
            daemon.hud.update(visible=True, state="polishing", text="stop dictation")

            fake_resp = SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"text": "stop dictation.", "latency_ms": 100.0, "rtf": 0.2},
            )
            daemon.http = SimpleNamespace(post=lambda *_a, **_kw: fake_resp)
            daemon.server_url = "http://test"

            daemon.segment_queue.put(np.zeros(3200, dtype=np.float32))
            daemon.segment_queue.put(None)
            daemon._transcribe_worker()

            self.assertEqual(daemon._pending_segments, 0)
            self.assertEqual(daemon.cmd_queue.get_nowait(), "stop")
            daemon.stop_dictation()
            state = json.loads((Path(tmp) / "hud_state.json").read_text(encoding="utf-8"))
            self.assertFalse(state["visible"])
            self.assertEqual(state["state"], "idle")
            daemon.hud.close()

    def test_stitch_transcript_pair_and_join(self) -> None:
        # Short pause removes spurious mid-sentence period and lowercases continuation
        self.assertEqual(
            dictation_daemon.join_stitched_transcripts(
                [("I went to the store.", None), ("And then I came home.", 0.6)],
                sentence_pause_sec=1.5,
                lowercase_continuation=True,
            ),
            "I went to the store and then I came home.",
        )
        # Long pause preserves sentence boundary
        self.assertEqual(
            dictation_daemon.join_stitched_transcripts(
                [("We are done.", None), ("Next sentence.", 1.8)],
                sentence_pause_sec=1.5,
                lowercase_continuation=True,
            ),
            "We are done. Next sentence.",
        )
        # Preserves 'I' / contractions and acronyms
        self.assertEqual(
            dictation_daemon.join_stitched_transcripts(
                [("I went to the store.", None), ("I'm back now.", 0.4), ("API worked.", 0.5)],
                sentence_pause_sec=1.5,
                lowercase_continuation=True,
            ),
            "I went to the store I'm back now API worked.",
        )
        # Preserves explicit ?, !, and ellipsis
        self.assertEqual(
            dictation_daemon.join_stitched_transcripts(
                [("Are you sure?", None), ("Yes!", 0.4), ("Wait...", 0.4), ("Okay.", 0.4)],
                sentence_pause_sec=1.5,
                lowercase_continuation=True,
            ),
            "Are you sure? Yes! Wait... Okay.",
        )
        # Disabling lowercase heuristic keeps original case after stripped period
        self.assertEqual(
            dictation_daemon.join_stitched_transcripts(
                [("Go to the store.", None), ("And then.", 0.5)],
                sentence_pause_sec=1.5,
                lowercase_continuation=False,
            ),
            "Go to the store And then.",
        )
        # CJK punctuation is untouched
        self.assertEqual(
            dictation_daemon.join_stitched_transcripts(
                [("我去商店。", None), ("然後回家。", 0.5)],
                sentence_pause_sec=1.5,
                lowercase_continuation=True,
            ),
            "我去商店。然後回家。",
        )

    def test_merge_audio_segments_and_worker_coalescing(self) -> None:
        import tempfile
        import threading
        from pathlib import Path

        s1 = dictation_daemon.CapturedSegment(samples=np.ones(16000, dtype=np.float32), gap_sec=None, start_sample=0)
        s2 = dictation_daemon.CapturedSegment(samples=np.full(16000, 2.0, dtype=np.float32), gap_sec=0.5, start_sample=24000)
        s3 = dictation_daemon.CapturedSegment(samples=np.full(16000, 3.0, dtype=np.float32), gap_sec=2.0, start_sample=72000)

        # Short gap within cap merges cleanly
        merged = dictation_daemon.merge_audio_segments(s1, s2, max_gap_sec=1.2, max_duration_sec=12.0)
        self.assertIsNotNone(merged)
        assert merged is not None
        self.assertEqual(len(merged.samples), 16000 + int(round(0.35 * 16000)) + 16000)

        # Long gap refuses merge
        self.assertIsNone(dictation_daemon.merge_audio_segments(s2, s3, max_gap_sec=1.2, max_duration_sec=12.0))
        # Duration cap refuses merge
        self.assertIsNone(dictation_daemon.merge_audio_segments(s1, s2, max_gap_sec=1.2, max_duration_sec=1.5))

        # Worker coalesces s1+s2 into 1 ASR call and sends s3 as a 2nd call
        with tempfile.TemporaryDirectory() as tmp:
            daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
            daemon.state_lock = threading.Lock()
            daemon.stop_event = threading.Event()
            daemon._segment_flush_event = threading.Event()
            daemon.cmd_queue = dictation_daemon.queue.SimpleQueue()
            daemon.segment_queue = dictation_daemon.queue.Queue(maxsize=8)
            daemon.active = True
            daemon._in_speech = False
            daemon._pending_segments = 3
            daemon.zh_converter = None
            daemon.button = "NONE"
            daemon.hud = dictation_daemon.HudOverlay(Path(tmp), enabled=False)
            daemon.debug_dump_dir = Path(tmp) / "dump"
            daemon._debug_seq = 0
            daemon.server_url = "http://test"

            posted_lens: list[int] = []
            pasted: list[str] = []

            def fake_post(_url, **kwargs):
                posted_lens.append(len(kwargs["content"]) // 2)
                return SimpleNamespace(
                    raise_for_status=lambda: None,
                    json=lambda: {"text": f"chunk {len(posted_lens)}", "latency_ms": 50.0, "rtf": 0.1},
                )

            daemon.http = SimpleNamespace(post=fake_post)
            daemon._paste_text = lambda txt: pasted.append(txt)  # type: ignore[method-assign]

            daemon.segment_queue.put(s1)
            daemon.segment_queue.put(s2)
            daemon.segment_queue.put(s3)
            daemon.segment_queue.put(None)
            with patch.object(dictation_daemon, "STITCH_MERGE_WAIT_SEC", 0.0):
                daemon._transcribe_worker()

            self.assertEqual(len(posted_lens), 2)
            pad_samples = 2 * int(round(dictation_daemon.SAMPLE_RATE * (dictation_daemon.SEGMENT_PAD_MS / 1000.0)))
            self.assertEqual(posted_lens[0], len(merged.samples) + pad_samples)
            self.assertEqual(posted_lens[1], len(s3.samples) + pad_samples)
            self.assertEqual(pasted, ["chunk 1", "chunk 2"])
            self.assertEqual(daemon._pending_segments, 0)
            # Debug dump saved 2 WAVs + 2 JSONL entries
            wavs = sorted((Path(tmp) / "dump").glob("*.wav"))
            self.assertEqual(len(wavs), 2)
            lines = (Path(tmp) / "dump" / "segments.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            daemon.hud.close()

    def test_vad_discard_floor_and_debug_dump(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        class FakeVad:
            def __init__(self, segs):
                self._segs = list(segs)

            def empty(self) -> bool:
                return not self._segs

            @property
            def front(self):
                return self._segs[0]

            def pop(self) -> None:
                self._segs.pop(0)

        with tempfile.TemporaryDirectory() as tmp:
            daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
            daemon.segment_queue = dictation_daemon.queue.Queue(maxsize=8)
            daemon._pending_segments = 0
            daemon._in_speech = True
            daemon._speech_preroll = dictation_daemon.collections.deque(maxlen=4)
            daemon._last_vad_end_sample = None
            daemon.debug_dump_dir = Path(tmp) / "vad_dump"
            daemon._debug_seq = 0
            daemon.hud = dictation_daemon.HudOverlay(Path(tmp), enabled=False)
            daemon.previewer = dictation_daemon.StreamingPreviewer(Path(tmp), daemon.hud, enabled=False)

            # Seg 1: 0.08s (< 0.10s floor -> discarded); Seg 2: 0.14s (>= 0.10s floor -> kept, would have been dropped at old 0.20s!)
            short_seg = SimpleNamespace(start=0, samples=np.zeros(int(0.08 * 16000), dtype=np.float32))
            from_seg = SimpleNamespace(start=16000, samples=np.ones(int(0.14 * 16000), dtype=np.float32))
            daemon.vad = FakeVad([short_seg, from_seg])

            with patch.object(dictation_daemon, "MIN_SEGMENT_SEC", 0.10):
                daemon._drain_vad_segments()

            self.assertEqual(daemon._pending_segments, 1)
            queued = daemon.segment_queue.get_nowait()
            self.assertIsInstance(queued, dictation_daemon.CapturedSegment)
            self.assertEqual(len(queued.samples), int(0.14 * 16000))
            self.assertAlmostEqual(queued.gap_sec, (16000 - int(0.08 * 16000)) / 16000.0, places=3)

            # Discarded segment was dumped to debug_dump_dir
            discarded_wavs = list((Path(tmp) / "vad_dump").glob("*_discarded.wav"))
            self.assertEqual(len(discarded_wavs), 1)
            meta = json.loads((Path(tmp) / "vad_dump" / "segments.jsonl").read_text(encoding="utf-8").strip())
            self.assertTrue(meta["discarded"])
            daemon.hud.close()

    def test_new_vad_and_stitch_config_defaults(self) -> None:
        self.assertAlmostEqual(dictation_daemon.MIN_SILENCE_SEC, 0.70, places=2)
        self.assertAlmostEqual(dictation_daemon.MIN_SPEECH_SEC, 0.15, places=2)
        self.assertAlmostEqual(dictation_daemon.VAD_THRESHOLD, 0.45, places=2)
        self.assertAlmostEqual(dictation_daemon.MIN_SEGMENT_SEC, 0.10, places=2)
        self.assertEqual(dictation_daemon.SEGMENT_PAD_MS, 160)
        self.assertEqual(dictation_daemon.PREROLL_FRAMES, 15)
        self.assertEqual(dictation_daemon.DEBUG_DUMP_DIR, "")

    def test_start_dictation_waits_for_cold_mic_before_chime(self) -> None:
        import tempfile
        import threading
        import time
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
            daemon.state_lock = threading.Lock()
            daemon.active = False
            daemon.warm_mic = True
            daemon.button = "DPAD_UP"
            daemon._in_speech = False
            daemon._speech_preroll = dictation_daemon.collections.deque(maxlen=4)
            daemon.preroll = dictation_daemon.collections.deque(maxlen=4)
            daemon._last_speech_ts = 0.0
            daemon._last_vad_end_sample = None
            daemon._segment_flush_event = threading.Event()
            daemon._mic_wake_event = threading.Event()
            daemon._mic_ready_event = threading.Event()
            daemon._mic_reader_alive = True
            daemon.flush_requested = False
            daemon.chime_files = {}
            daemon.vad = SimpleNamespace(reset=lambda: None)
            daemon.hud = dictation_daemon.HudOverlay(Path(tmp), enabled=False)
            daemon.previewer = dictation_daemon.StreamingPreviewer(Path(tmp), daemon.hud, enabled=False)
            daemon._trigger_model_warmup = lambda **_kw: None  # type: ignore[method-assign]

            events: list[str] = []

            def simulate_mic_ready() -> None:
                time.sleep(0.08)
                events.append("mic_ready")
                daemon._mic_ready_event.set()

            threading.Thread(target=simulate_mic_ready, daemon=True).start()
            with patch.object(dictation_daemon, "play_chime", side_effect=lambda *_a, **_kw: events.append("chime")):
                daemon.start_dictation()

            self.assertEqual(events, ["mic_ready", "chime"])
            daemon.hud.close()

    def test_hud_clear_pill_pointer_touch_and_clear_last_segment(self) -> None:
        import io
        import json
        import struct
        import tempfile
        import threading
        from pathlib import Path

        import wayland_hud

        # 1. WaylandHud pointer click & touch tap inside Clear pill emit {"action": "clear_last"}
        wh = object.__new__(wayland_hud.WaylandHud)
        wh.surface_id = 10
        wh.seat_id = 20
        wh.pointer_id = 21
        wh.touch_id = 22
        wh._registry_id = 2
        wh.layer_surface_id = 0
        wh.buffers = {}
        wh.visible = True
        wh.configured = False
        wh.can_clear = True
        wh._clear_btn_rect = (200, 14, 70, 26)
        wh._clear_hovered = False
        wh._pointer_in_surface = False
        wh._pointer_x = -1.0
        wh._pointer_y = -1.0

        out_buf = io.StringIO()
        with patch.object(wayland_hud.sys, "stdout", out_buf):
            # Pointer enters outside button -> click ignored
            wh._dispatch(21, 0, struct.pack("<IIii", 1, 10, 50 * 256, 20 * 256))
            wh._dispatch(21, 3, struct.pack("<IIII", 2, 100, wayland_hud.BTN_LEFT, 1))
            self.assertEqual(out_buf.getvalue(), "")
            self.assertTrue(wh.can_clear)

            # Pointer moves into button -> click triggers clear_last
            wh._dispatch(21, 2, struct.pack("<Iii", 110, 220 * 256, 25 * 256))
            self.assertTrue(wh._clear_hovered)
            wh._dispatch(21, 3, struct.pack("<IIII", 3, 120, wayland_hud.BTN_LEFT, 1))
            self.assertEqual(json.loads(out_buf.getvalue().strip()), {"action": "clear_last"})
            self.assertFalse(wh.can_clear)

            # Touch down inside button triggers clear_last
            wh.can_clear = True
            out_buf2 = io.StringIO()
            with patch.object(wayland_hud.sys, "stdout", out_buf2):
                wh._dispatch(22, 0, struct.pack("<IIIiii", 4, 130, 10, 0, 230 * 256, 24 * 256))
                self.assertEqual(json.loads(out_buf2.getvalue().strip()), {"action": "clear_last"})

        # 2. HudOverlay parses JSON on stdout and QML console.log on stderr
        with tempfile.TemporaryDirectory() as tmp:
            received: list[str] = []
            hud = dictation_daemon.HudOverlay(Path(tmp), enabled=True, on_action=received.append)
            fake_proc = SimpleNamespace(
                pid=999999,
                stdout=io.BytesIO(b'{"action": "clear_last"}\n'),
                stderr=io.BytesIO(b"qml: DECKVOX_ACTION:clear_last\n"),
                wait=lambda timeout=None: 0,
            )
            hud._expected_exits.add(999999)
            hud._watch_stdout(fake_proc)  # type: ignore[arg-type]
            hud._watch_stderr_and_exit(fake_proc)  # type: ignore[arg-type]
            self.assertEqual(received, ["clear_last", "clear_last"])

            # 3. clear_last_segment deletes last pasted chars, resets VAD, stays listening, hides Clear pill
            daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
            daemon.state_lock = threading.Lock()
            daemon._clip_lock = threading.Lock()
            daemon.active = True
            daemon._in_speech = True
            daemon._speech_preroll = dictation_daemon.collections.deque(maxlen=4)
            daemon._last_vad_end_sample = 32000
            daemon._last_speech_ts = 0.0
            daemon._last_pasted_len = 12
            vad_resets = []
            daemon.vad = SimpleNamespace(reset=lambda: vad_resets.append(True))
            sent_keys: list[tuple[str, bool, int]] = []
            daemon.kbd = SimpleNamespace(
                available=True,
                send_key=lambda key, ctrl=False, shift=False, repeat=1: sent_keys.append((key, ctrl, repeat)),
            )
            daemon.hud = hud
            hud.update(visible=True, state="committed", text="wrong text", can_clear=True)

            daemon.clear_last_segment()
            self.assertEqual(sent_keys, [("backspace", False, 12)])
            self.assertEqual(daemon._last_pasted_len, 0)
            self.assertTrue(daemon.active)
            self.assertEqual(len(vad_resets), 1)
            state = json.loads((Path(tmp) / "hud_state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["state"], "listening")
            self.assertFalse(state["can_clear"])

            # 4. Long segment (>120 chars) still deletes with backspaces (never Ctrl+Z); inactive mode shows command feedback
            sent_keys.clear()
            daemon.active = False
            daemon._last_pasted_len = 150
            daemon.clear_last_segment()
            self.assertEqual(sent_keys, [("backspace", False, 150)])
            state2 = json.loads((Path(tmp) / "hud_state.json").read_text(encoding="utf-8"))
            self.assertEqual(state2["state"], "command")
            self.assertFalse(state2["can_clear"])
            hud.close()


    def test_terminal_detection_auto_shift_v_and_sigtstp_safe_clear(self) -> None:
        import tempfile
        import threading
        from pathlib import Path

        self.assertTrue(dictation_daemon.is_terminal_window_class("konsole org.kde.konsole"))
        self.assertTrue(dictation_daemon.is_terminal_window_class("Alacritty"))
        self.assertTrue(dictation_daemon.is_terminal_window_class("com.mitchellh.ghostty"))
        self.assertTrue(dictation_daemon.is_terminal_window_class("org.wezfurlong.wezterm"))
        self.assertFalse(dictation_daemon.is_terminal_window_class("Navigator firefox"))
        self.assertFalse(dictation_daemon.is_terminal_window_class("discord"))
        self.assertFalse(dictation_daemon.is_terminal_window_class(None))

        with tempfile.TemporaryDirectory() as tmp:
            daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
            daemon.state_lock = threading.Lock()
            daemon._clip_lock = threading.Lock()
            daemon.runtime_dir = Path(tmp)
            daemon.active = False
            daemon._in_speech = False
            daemon._speech_preroll = dictation_daemon.collections.deque(maxlen=4)
            daemon._restore_timer = None
            daemon._saved_clip = None
            daemon._last_pasted_len = 0
            daemon._last_pasted_in_terminal = False
            daemon.vad = SimpleNamespace(reset=lambda: None)
            daemon.hud = dictation_daemon.HudOverlay(Path(tmp), enabled=False)

            paste_shifts: list[bool] = []
            sent_keys: list[tuple[str, bool, int]] = []
            daemon.kbd = SimpleNamespace(
                available=True,
                send_paste=lambda with_shift=False: paste_shifts.append(with_shift),
                send_key=lambda key, ctrl=False, shift=False, repeat=1: sent_keys.append((key, ctrl, repeat)),
            )
            daemon.clipboard = SimpleNamespace(
                snapshot=lambda: dictation_daemon.ClipboardSnapshot("text/plain", "prior"),
                set_text=lambda _t: True,
                restore=lambda _s: True,
            )

            # 1. Focused Konsole auto-selects Ctrl+Shift+V and NEVER sends Ctrl+Z (SIGTSTP) on >120-char Clear
            long_cmd = "echo " + ("a" * 150)
            with patch.object(dictation_daemon, "detect_active_window_class", return_value="org.kde.konsole"), patch.object(
                dictation_daemon, "RESTORE_CLIPBOARD", False
            ):
                daemon._paste_text(long_cmd)
                self.assertEqual(paste_shifts, [True])
                self.assertTrue(daemon._last_pasted_in_terminal)
                expected_len = daemon._last_pasted_len
                self.assertGreater(expected_len, 120)

                daemon.clear_last_segment()
                self.assertEqual(sent_keys, [("backspace", False, expected_len)])

            # 2. Focused Firefox auto-selects Ctrl+V and >120-char Clear STILL backspaces
            #    (fail-safe: terminal detection can miss, and Ctrl+Z would suspend a shell job)
            paste_shifts.clear()
            sent_keys.clear()
            with patch.object(dictation_daemon, "detect_active_window_class", return_value="firefox"), patch.object(
                dictation_daemon, "RESTORE_CLIPBOARD", False
            ):
                daemon._paste_text(long_cmd)
                self.assertEqual(paste_shifts, [False])
                self.assertFalse(daemon._last_pasted_in_terminal)
                daemon.clear_last_segment()
                self.assertEqual(sent_keys, [("backspace", False, expected_len)])
            daemon.hud.close()

        # 3. KDE Plasma 6 Wayland fallback uses KWin Scripting D-Bus + journalctl and always unloads
        kwin_calls: list[list[str]] = []
        captured_marker: list[str] = []

        def fake_kwin_run(cmd, **_kw):
            kwin_calls.append(list(cmd))
            if "org.kde.kwin.Scripting.loadScript" in cmd:
                js_text = Path(cmd[4]).read_text(encoding="utf-8")
                m = dictation_daemon.re.search(r"DECKVOX_WIN:[^:]+:", js_text)
                assert m is not None
                captured_marker.append(m.group(0))
                return SimpleNamespace(returncode=0, stdout="7\n")
            if "/Scripting/Script7" in cmd:
                return SimpleNamespace(returncode=0, stdout="")
            if cmd[0].endswith("journalctl"):
                return SimpleNamespace(returncode=0, stdout=f"{captured_marker[0]}org.kde.konsole\n")
            if "org.kde.kwin.Scripting.unloadScript" in cmd:
                return SimpleNamespace(returncode=0, stdout="true\n")
            return SimpleNamespace(returncode=1, stdout="")

        with patch.object(dictation_daemon.shutil, "which", return_value="/usr/bin/journalctl"), patch.object(
            dictation_daemon.subprocess, "run", side_effect=fake_kwin_run
        ):
            cls = dictation_daemon._kwin_scripting_active_window_class("/usr/bin/qdbus6", {})
            self.assertEqual(cls, "org.kde.konsole")
            self.assertTrue(dictation_daemon.is_terminal_window_class(cls))
            self.assertTrue(any("org.kde.kwin.Scripting.unloadScript" in c for c in kwin_calls))

    def test_binary_png_clipboard_snapshot_and_restore(self) -> None:
        import os

        png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR_FAKE_SCREENSHOT"
        backend = dictation_daemon.ClipboardBackend()
        backend.wl_paste = "/usr/bin/wl-paste"
        backend.wl_copy = "/usr/bin/wl-copy"

        calls: list[tuple[list[str], object]] = []

        def fake_run(cmd, **kwargs):
            calls.append((list(cmd), kwargs.get("input")))
            if "--list-types" in cmd:
                return SimpleNamespace(returncode=0, stdout="image/png\ntext/plain\n")
            if "--type" in cmd and "wl-paste" in cmd[0]:
                return SimpleNamespace(returncode=0, stdout=png_bytes)
            return SimpleNamespace(returncode=0, stdout=b"")

        with patch.dict(os.environ, {"WAYLAND_DISPLAY": "wayland-0"}, clear=False), patch(
            "dictation_daemon.subprocess.run", side_effect=fake_run
        ):
            snap = backend.snapshot()
            self.assertIsNotNone(snap)
            assert snap is not None
            self.assertEqual(snap.mime, "image/png")
            self.assertEqual(snap.data, png_bytes)

            ok = backend.restore(snap)
            self.assertTrue(ok)
            self.assertEqual(calls[-1][0], ["/usr/bin/wl-copy", "--type", "image/png"])
            self.assertEqual(calls[-1][1], png_bytes)

    def test_transcript_history_ring_buffer_repaste_pill_and_commands(self) -> None:
        import io
        import json
        import struct
        import tempfile
        import threading
        from pathlib import Path

        import wayland_hud

        # Bilingual voice commands for paste_last and cancel_dictation
        self.assertEqual(voice_commands.parse_voice_command("paste last").kind, "paste_last")
        self.assertEqual(voice_commands.parse_voice_command("重貼上一句。").kind, "paste_last")
        self.assertEqual(voice_commands.parse_voice_command("贴上刚才那句").kind, "paste_last")
        self.assertEqual(voice_commands.parse_voice_command("cancel dictation").kind, "cancel_dictation")
        self.assertEqual(voice_commands.parse_voice_command("取消聽寫").kind, "cancel_dictation")

        # WaylandHud padded hit region + repaste button click
        padded = wayland_hud.pad_hit_rect((100, 10, 80, 38), slop=4, max_w=960, max_h=224)
        self.assertEqual(padded, (96, 6, 88, 46))

        wh = object.__new__(wayland_hud.WaylandHud)
        wh.surface_id = 10
        wh.seat_id = 20
        wh.pointer_id = 21
        wh.touch_id = 22
        wh._registry_id = 2
        wh.layer_surface_id = 0
        wh.buffers = {}
        wh.visible = True
        wh.configured = False
        wh.can_clear = True
        wh.can_repaste = True
        wh._repaste_btn_rect = (110, 10, 78, 38)
        wh._clear_btn_rect = (196, 10, 78, 38)
        wh._clear_hovered = False
        wh._repaste_hovered = False
        wh._pointer_in_surface = False
        wh._pointer_x = -1.0
        wh._pointer_y = -1.0

        out_buf = io.StringIO()
        with patch.object(wayland_hud.sys, "stdout", out_buf):
            # Touch inside 4px outer slop halo of repaste button triggers paste_last
            wh._dispatch(22, 0, struct.pack("<IIIiii", 1, 100, 10, 0, 107 * 256, 20 * 256))
            self.assertEqual(json.loads(out_buf.getvalue().strip()), {"action": "paste_last"})

        # Ring buffer caps at maxlen and paste_last_transcript re-injects latest entry
        with tempfile.TemporaryDirectory() as tmp:
            daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
            daemon.state_lock = threading.Lock()
            daemon._clip_lock = threading.Lock()
            daemon.runtime_dir = Path(tmp)
            daemon.history_file = Path(tmp) / "history.json"
            daemon.last_transcript_file = Path(tmp) / "last_transcript.txt"
            daemon.transcript_history = dictation_daemon.collections.deque(maxlen=3)
            daemon.active = False
            daemon._restore_timer = None
            daemon._saved_clip = None
            daemon._last_pasted_len = 0
            daemon._last_pasted_in_terminal = False
            daemon.hud = dictation_daemon.HudOverlay(Path(tmp), enabled=True)
            pasted_texts: list[str] = []
            daemon.clipboard = SimpleNamespace(
                snapshot=lambda: None,
                set_text=lambda t: (pasted_texts.append(t), True)[1],
                restore=lambda _s: True,
            )
            daemon.kbd = SimpleNamespace(available=True, send_paste=lambda **_kw: None, send_key=lambda *_a, **_kw: None)

            with patch.object(dictation_daemon, "detect_active_window_class", return_value="firefox"):
                for msg in ("one", "two", "three", "four"):
                    daemon._record_transcript_history(msg)
                saved_hist = json.loads(daemon.history_file.read_text(encoding="utf-8"))
                self.assertEqual([e["text"] for e in saved_hist], ["two", "three", "four"])
                self.assertTrue(daemon.paste_last_transcript())
                self.assertEqual(pasted_texts, ["four "])
            daemon.hud.close()

    def test_cancel_dictation_drops_inflight_asr_and_r4_context_routing(self) -> None:
        import tempfile
        import threading
        import time
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
            daemon.state_lock = threading.Lock()
            daemon.stop_event = threading.Event()
            daemon._segment_flush_event = threading.Event()
            daemon._cancel_wake_event = threading.Event()
            daemon.cmd_queue = dictation_daemon.queue.SimpleQueue()
            daemon.segment_queue = dictation_daemon.queue.Queue(maxsize=8)
            daemon.active = True
            daemon.warm_mic = True
            daemon.ondemand_thread = None
            daemon.ondemand_stop = threading.Event()
            daemon._in_speech = True
            daemon._speech_preroll = dictation_daemon.collections.deque(maxlen=4)
            daemon._pending_segments = 1
            daemon._utterance_gen = 1
            daemon._last_pasted_len = 0
            daemon._can_clear_until = 0.0
            daemon.zh_converter = None
            daemon.vocab_aliases = {}
            daemon.button = "L4"
            daemon.cancel_button = "R4"
            daemon.vad = SimpleNamespace(reset=lambda: None)
            daemon.hud = dictation_daemon.HudOverlay(Path(tmp), enabled=True)
            daemon.previewer = dictation_daemon.StreamingPreviewer(Path(tmp), daemon.hud, enabled=False)
            daemon.server_url = "http://test"

            pasted: list[str] = []
            daemon._paste_text = lambda txt, **_kw: pasted.append(txt)  # type: ignore[method-assign]

            def cancel_during_http(*_a, **_kw):
                # User hits R4 while HTTP /pcm16 request is in flight!
                daemon.cancel_dictation()
                return SimpleNamespace(
                    raise_for_status=lambda: None,
                    json=lambda: {"text": "should never be pasted", "latency_ms": 40.0, "rtf": 0.1},
                )

            daemon.http = SimpleNamespace(post=cancel_during_http)
            daemon.segment_queue.put(
                dictation_daemon.CapturedSegment(samples=np.ones(4000, dtype=np.float32), utterance_gen=1)
            )
            daemon.segment_queue.put(None)
            daemon._transcribe_worker()
            self.assertEqual(pasted, [])
            self.assertFalse(daemon.active)

            # Context-sensitive R4 routing:
            # 1) Idle outside clear window -> complete no-op
            daemon._on_cancel_button_press()
            self.assertTrue(daemon.cmd_queue.empty())
            # 2) Idle inside post-paste clear window -> clear_last
            daemon._last_pasted_len = 10
            daemon._can_clear_until = time.monotonic() + 3.0
            daemon._on_cancel_button_press()
            self.assertEqual(daemon.cmd_queue.get_nowait(), "clear_last")
            # 3) Active speech -> cancel
            daemon.active = True
            daemon._on_cancel_button_press()
            self.assertEqual(daemon.cmd_queue.get_nowait(), "cancel")
            daemon.hud.close()

    def test_interruptible_cold_mic_wake_and_fast_short_command_coalesce(self) -> None:
        import tempfile
        import threading
        import time
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
            daemon.state_lock = threading.Lock()
            daemon.stop_event = threading.Event()
            daemon._cancel_wake_event = threading.Event()
            daemon._segment_flush_event = threading.Event()
            daemon._mic_wake_event = threading.Event()
            daemon._mic_ready_event = threading.Event()
            daemon._mic_reader_alive = True
            daemon.cmd_queue = dictation_daemon.queue.SimpleQueue()
            daemon.segment_queue = dictation_daemon.queue.Queue(maxsize=4)
            daemon.active = False
            daemon.warm_mic = True
            daemon.button = "L4"
            daemon.cancel_button = "R4"
            daemon._in_speech = False
            daemon._speech_preroll = dictation_daemon.collections.deque(maxlen=4)
            daemon.preroll = dictation_daemon.collections.deque(maxlen=4)
            daemon._pending_segments = 0
            daemon.chime_files = {}
            daemon.vad = SimpleNamespace(reset=lambda: None)
            daemon.hud = dictation_daemon.HudOverlay(Path(tmp), enabled=False)
            daemon.previewer = dictation_daemon.StreamingPreviewer(Path(tmp), daemon.hud, enabled=False)
            daemon._trigger_model_warmup = lambda **_kw: None  # type: ignore[method-assign]

            # Queueing "stop" 60 ms into a cold-mic wake interrupts start_dictation() immediately with zero chime
            chimes: list[bool] = []

            def enqueue_stop_soon() -> None:
                time.sleep(0.06)
                daemon.cmd_queue.put("stop")

            t0 = time.monotonic()
            threading.Thread(target=enqueue_stop_soon, daemon=True).start()
            with patch.object(dictation_daemon, "play_chime", side_effect=lambda *_a, **kw: chimes.append(kw["rising"])):
                daemon.start_dictation()
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.45)
            self.assertEqual(chimes, [])

            # Fast-path short command coalesce wait (<=1.4s waits ~0.08s instead of 0.35s)
            # The aborting "stop" was consumed by start_dictation's rollback; drain if present.
            try:
                daemon.cmd_queue.get_nowait()
            except Exception:
                pass
            daemon.active = True
            short_cmd_seg = dictation_daemon.CapturedSegment(samples=np.ones(int(0.8 * 16000), dtype=np.float32))
            t1 = time.monotonic()
            with patch.object(dictation_daemon, "STITCH_MERGE_WAIT_SEC", 0.40), patch.object(
                dictation_daemon, "STITCH_SHORT_MERGE_WAIT_SEC", 0.05
            ):
                daemon._coalesce_segments(short_cmd_seg)
            self.assertLess(time.monotonic() - t1, 0.20)
            daemon.hud.close()

    def test_live_cross_chunk_punctuation_stitching_and_vocabulary_aliases(self) -> None:
        import tempfile
        import threading
        from pathlib import Path

        vocab = {"deck vox": "Deckvox", "cube control": "kubectl", "语音助手": "Deckvox語音"}
        self.assertEqual(
            dictation_daemon.apply_vocabulary_aliases("Run cube control with deck vox and 语音助手.", vocab),
            "Run kubectl with Deckvox and Deckvox語音.",
        )

        with tempfile.TemporaryDirectory() as tmp:
            daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
            daemon.state_lock = threading.Lock()
            daemon.stop_event = threading.Event()
            daemon._segment_flush_event = threading.Event()
            daemon.cmd_queue = dictation_daemon.queue.SimpleQueue()
            daemon.segment_queue = dictation_daemon.queue.Queue(maxsize=8)
            daemon.active = True
            daemon._in_speech = False
            daemon._pending_segments = 2
            daemon._utterance_gen = 0
            daemon._session_last_text = ""
            daemon.vocab_aliases = {"deck vox": "Deckvox"}
            daemon.zh_converter = None
            daemon.button = "NONE"
            daemon.server_url = "http://test"
            daemon.hud = dictation_daemon.HudOverlay(Path(tmp), enabled=False)
            daemon.kbd = SimpleNamespace(available=True)

            replies = iter(["I tested deck vox.", "And it felt instant."])
            daemon.http = SimpleNamespace(
                post=lambda *_a, **_kw: SimpleNamespace(
                    raise_for_status=lambda: None,
                    json=lambda: {"text": next(replies), "latency_ms": 30.0, "rtf": 0.1},
                )
            )
            paste_calls: list[tuple[str, int]] = []

            def _fake_paste(txt, *, record_history=True, leading_backspaces=0):  # type: ignore[no-untyped-def]
                paste_calls.append((txt, leading_backspaces))
                daemon._last_paste_window_class = "fake-window"
                return True

            daemon._paste_text = _fake_paste  # type: ignore[method-assign]
            daemon._last_paste_window_class = "fake-window"

            # Use 2.0s gap on Chunk 2? No: gap=1.30s (> STITCH_MAX_GAP_SEC 1.20s so unmerged in audio,
            # < STITCH_SENTENCE_PAUSE_SEC 1.50s so stitched live via leading_backspaces=2!)
            c1 = dictation_daemon.CapturedSegment(samples=np.ones(8000, dtype=np.float32), gap_sec=None)
            c2 = dictation_daemon.CapturedSegment(samples=np.ones(8000, dtype=np.float32), gap_sec=1.30)
            daemon.segment_queue.put(c1)
            daemon.segment_queue.put(c2)
            daemon.segment_queue.put(None)

            with patch.object(dictation_daemon, "STITCH_MERGE_WAIT_SEC", 0.0), patch.object(
                dictation_daemon, "detect_active_window_class", return_value="fake-window"
            ):
                daemon._transcribe_worker()

            self.assertEqual(
                paste_calls,
                [
                    ("I tested Deckvox.", 0),
                    (" and it felt instant.", 2),
                ],
            )
            daemon.hud.close()

    def test_rms_level_quantization_dead_mic_warning_and_haptic_report(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        lvl0, zero0 = dictation_daemon.compute_rms_level(np.zeros(512, dtype=np.float32))
        self.assertEqual((lvl0, zero0), (0, True))
        lvl_loud, zero_loud = dictation_daemon.compute_rms_level(np.full(512, 0.25, dtype=np.float32))
        self.assertFalse(zero_loud)
        self.assertGreaterEqual(lvl_loud, 7)

        pkt = dictation_daemon.build_haptic_feature_report(pad=0, amplitude=1500, period_us=10000, count=2)
        self.assertEqual(len(pkt), 65)
        self.assertEqual(pkt[1], 0x8F)
        self.assertEqual(pkt[2], 0x07)

        with tempfile.TemporaryDirectory() as tmp:
            daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
            daemon._in_speech = False
            daemon._pending_segments = 0
            daemon._zero_audio_frames = 0
            daemon._dead_mic_warned = False
            daemon._last_rms_level = -1
            daemon._last_rms_push_ts = 0.0
            daemon.button = "L4"
            daemon.cancel_button = "R4"
            daemon.vad = SimpleNamespace(
                accept_waveform=lambda _s: None,
                is_speech_detected=lambda: False,
                empty=lambda: True,
            )
            daemon.hud = dictation_daemon.HudOverlay(Path(tmp), enabled=True)
            daemon.previewer = dictation_daemon.StreamingPreviewer(Path(tmp), daemon.hud, enabled=False)

            with patch.object(dictation_daemon, "DEAD_MIC_WARN_SEC", 0.10):
                for _ in range(5):
                    daemon._feed_active_frame(np.zeros(512, dtype=np.float32))

            state = json.loads((Path(tmp) / "hud_state.json").read_text(encoding="utf-8"))
            self.assertIn("0 dB", state["hint"])
            self.assertEqual(state["rms"], 0)
            daemon.hud.close()

    def test_cli_paste_last_cancel_and_history_ipc(self) -> None:
        import argparse
        import io
        import json
        import os
        import tempfile
        from pathlib import Path

        import voice_cli

        with tempfile.TemporaryDirectory() as tmp:
            rt = Path(tmp) / "deckvox"
            rt.mkdir(mode=0o700)
            (rt / "history.json").write_text(
                json.dumps([{"ts": "2026-12-08T14:55:00", "text": "hello deckvox"}]),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"XDG_RUNTIME_DIR": tmp}, clear=False):
                out = io.StringIO()
                with patch("sys.stdout", out):
                    voice_cli.cmd_history(argparse.Namespace(json=False))
                self.assertIn("hello deckvox", out.getvalue())

                # Verify daemon _dispatch_cli_command_file routes paste_last and cancel
                daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
                daemon.cli_cmd_file = rt / "cli_command"
                called: list[str] = []
                daemon.paste_last_transcript = lambda: (called.append("paste_last"), True)[1]  # type: ignore[method-assign]
                daemon.cancel_dictation = lambda: called.append("cancel")  # type: ignore[method-assign]

                daemon.cli_cmd_file.write_text("paste_last\n", encoding="utf-8")
                daemon._dispatch_cli_command_file()
                daemon.cli_cmd_file.write_text("cancel\n", encoding="utf-8")
                daemon._dispatch_cli_command_file()
                self.assertEqual(called, ["paste_last", "cancel"])
                self.assertFalse(daemon.cli_cmd_file.exists())


class TestSwarmRound1Regression(unittest.TestCase):
    """Regression tests for bugs confirmed in swarm review round 1."""

    # --- voice_commands -------------------------------------------------
    def test_count_caps_uniform_and_huge_digits_do_not_crash(self) -> None:
        huge = voice_commands.parse_voice_command("backspace " + "9" * 5000)
        self.assertIsNotNone(huge)
        self.assertEqual(huge.repeat, 20)
        self.assertEqual(voice_commands.parse_voice_command("backspace 999").repeat, 20)
        self.assertEqual(voice_commands.parse_voice_command("delete 999 words").repeat, 20)
        self.assertEqual(voice_commands.parse_voice_command("move left 999").repeat, 20)
        self.assertEqual(voice_commands.parse_voice_command("space 999").repeat, 20)

    def test_chain_splitting_keeps_zai_paste_last_and_double_polite(self) -> None:
        actions = voice_commands.parse_voice_commands("全选、再贴一次")
        self.assertEqual([a.key for a in actions], ["a", ""])
        self.assertEqual(actions[-1].kind, "paste_last")
        self.assertEqual(voice_commands.parse_voice_commands("please please copy")[0].key, "c")
        self.assertEqual(voice_commands.parse_voice_commands("please can you copy")[0].key, "c")

    def test_spoken_punctuation_boundaries(self) -> None:
        f = voice_commands.apply_spoken_punctuation
        self.assertEqual(f("换行符是多少"), "换行符是多少")
        self.assertEqual(f("逗号键"), "逗号键")
        self.assertEqual(f("左括号键"), "左括号键")
        self.assertEqual(f("新段落标题"), "新段落标题")
        self.assertEqual(f("你好逗号世界"), "你好，世界")
        self.assertEqual(f("你好。逗号世界"), "你好。，世界")
        self.assertEqual(f("are you sure question mark。"), "are you sure?")
        self.assertEqual(f("hashtag trending"), "#trending")
        self.assertEqual(f("hello open parenthesis world"), "hello(world")
        self.assertEqual(f("... full stop"), "....")

    # --- voice_server ---------------------------------------------------
    def test_server_openai_surface_and_guards(self) -> None:
        import io as _io

        import soundfile as _sf

        async def scenario() -> None:
            old_engine = voice_server.asr_engine
            voice_server.asr_engine = FakeASR("hi")
            try:
                transport = httpx.ASGITransport(app=voice_server.app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    pcm = b"\x00\x00" * 16000
                    r = await client.post("/v1/audio/transcriptions/pcm16?response_format=verbose_json", content=pcm)
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.json()["text"], "hi")
                    self.assertIn("segments", r.json())
                    r = await client.post("/v1/audio/transcriptions/pcm16?response_format=text", content=pcm)
                    self.assertEqual((r.status_code, r.text), (200, "hi"))
                    r = await client.get("/v1/models")
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.json()["data"][0]["id"], voice_server.ASR_DIR.name)
                    r = await client.get("/nope")
                    self.assertEqual(r.status_code, 404)
                    self.assertIn("error", r.json())
                    r = await client.get("/health", headers={"Host": "evil.example"})
                    self.assertEqual(r.status_code, 403)
                    r = await client.post("/v1/models/load", headers={"Origin": "https://evil.example"})
                    self.assertEqual(r.status_code, 403)
                    # Invalid format is rejected before any decode attempt.
                    r = await client.post(
                        "/v1/audio/transcriptions",
                        files={"file": ("x.wav", b"not audio", "audio/wav")},
                        data={"response_format": "srt"},
                    )
                    self.assertEqual(r.status_code, 400)
                    self.assertIn("response_format", r.json()["error"]["message"])
                    # Absurd client filename cannot crash temp-file creation (pipe decode).
                    buf = _io.BytesIO()
                    _sf.write(buf, np.zeros(1600, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
                    r = await client.post(
                        "/v1/audio/transcriptions",
                        files={"file": ("a." + "x" * 300, buf.getvalue(), "audio/wav")},
                    )
                    self.assertEqual(r.status_code, 200)
            finally:
                voice_server.asr_engine = old_engine

        asyncio.run(scenario())

    def test_server_decode_duration_cap_and_load_failure_status(self) -> None:
        import io as _io

        import soundfile as _sf

        buf = _io.BytesIO()
        _sf.write(buf, np.zeros(32000, dtype=np.float32), 16000, format="FLAC")
        with patch.object(voice_server, "MAX_AUDIO_SECONDS", 1.0), patch.object(
            voice_server, "MAX_AUDIO_SAMPLES", 16000
        ):
            with self.assertRaises(voice_server.HTTPException) as ctx:
                voice_server._decode_to_16k_mono_float32(buf.getvalue(), "silence.flac")
            self.assertEqual(ctx.exception.status_code, 413)

        async def scenario() -> None:
            old_engine = voice_server.asr_engine
            voice_server.asr_engine = None
            try:
                with patch.object(voice_server, "_load_asr", side_effect=RuntimeError("boom")):
                    transport = httpx.ASGITransport(app=voice_server.app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                        r = await client.post("/v1/models/load")
                        self.assertEqual(r.status_code, 503)
                        self.assertIn("error", r.json())
            finally:
                voice_server.asr_engine = old_engine

        asyncio.run(scenario())

    def test_server_body_limit_middleware_rejects_oversized(self) -> None:
        async def scenario() -> None:
            old_engine = voice_server.asr_engine
            voice_server.asr_engine = FakeASR("hi")
            try:
                with patch.object(voice_server, "MAX_BODY_BYTES", 1024):
                    transport = httpx.ASGITransport(app=voice_server.app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                        r = await client.post(
                            "/v1/audio/transcriptions",
                            files={"file": ("a.wav", b"x" * 8192, "audio/wav")},
                        )
                        self.assertEqual(r.status_code, 413)
            finally:
                voice_server.asr_engine = old_engine

        asyncio.run(scenario())

    # --- dictation_daemon ----------------------------------------------
    def test_delete_pasted_chars_always_backspaces_in_batches(self) -> None:
        sent: list[tuple] = []
        daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
        daemon.kbd = SimpleNamespace(
            available=True,
            send_key=lambda key, **kw: sent.append((key, kw.get("ctrl", False), kw.get("repeat", 1))),
        )
        self.assertTrue(daemon._delete_pasted_chars(2000, in_terminal=False))
        self.assertEqual(sent, [("backspace", False, 1000), ("backspace", False, 1000)])

        # Voice "delete last" with nothing pasted must not fall back to bare Ctrl+Z.
        daemon._last_pasted_len = 0
        daemon._last_pasted_in_terminal = False
        daemon._is_terminal_focused = lambda: False  # type: ignore[method-assign]
        daemon._session_last_text = ""
        sent.clear()
        daemon._run_single_voice_action(voice_commands.VoiceAction("delete_last", "x"))
        self.assertEqual(sent, [])

    def test_merge_rejects_generation_mismatch_and_preview_edge(self) -> None:
        s1 = dictation_daemon.CapturedSegment(samples=np.ones(8000, dtype=np.float32), gap_sec=0.5, utterance_gen=1)
        s2 = dictation_daemon.CapturedSegment(samples=np.ones(8000, dtype=np.float32), gap_sec=0.5, utterance_gen=2)
        self.assertIsNone(dictation_daemon.merge_audio_segments(s1, s2))
        s1b = dictation_daemon.CapturedSegment(samples=np.ones(8000, dtype=np.float32), gap_sec=0.5, utterance_gen=1)
        merged = dictation_daemon.merge_audio_segments(s1b, s1)
        self.assertIsNotNone(merged)
        self.assertEqual(merged.utterance_gen, 1)
        self.assertEqual(dictation_daemon.format_preview_text("abcdef", max_chars=1), "…")

    def test_clipboard_snapshot_falls_back_to_text_on_oversize_binary(self) -> None:
        import os

        backend = object.__new__(dictation_daemon.ClipboardBackend)
        backend.wl_copy = None
        backend.wl_paste = "/bin/wl-paste"
        backend.xclip = None
        backend.xsel = None
        backend.qdbus = None
        backend.dbus_send = None

        def fake_run(argv, **_kw):
            if "--list-types" in argv:
                return SimpleNamespace(returncode=0, stdout="image/png\ntext/plain\n")
            if "--type" in argv:
                return SimpleNamespace(returncode=0, stdout=b"x" * 64)
            return SimpleNamespace(returncode=0, stdout="fallback text")

        saved = os.environ.get("WAYLAND_DISPLAY")
        os.environ["WAYLAND_DISPLAY"] = "wayland-1"
        try:
            with patch.object(dictation_daemon.subprocess, "run", side_effect=fake_run), patch.object(
                dictation_daemon, "MAX_BINARY_CLIP_BYTES", 8
            ):
                snap = backend.snapshot()
        finally:
            if saved is None:
                os.environ.pop("WAYLAND_DISPLAY", None)
            else:
                os.environ["WAYLAND_DISPLAY"] = saved
        self.assertIsNotNone(snap)
        self.assertEqual(snap.mime, "text/plain")
        self.assertEqual(snap.data, "fallback text")

    def test_paste_text_failure_restores_and_skips_history(self) -> None:
        import threading

        daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
        daemon._clip_lock = threading.Lock()
        daemon._restore_timer = None
        daemon._saved_clip = None
        daemon._last_pasted_len = 5
        daemon._last_pasted_in_terminal = False
        daemon.transcript_history = dictation_daemon.collections.deque(maxlen=10)
        daemon.runtime_dir = None
        daemon.history_file = None
        daemon.last_transcript_file = None
        daemon.kbd = SimpleNamespace(available=False, send_paste=lambda **_kw: None)
        daemon.clipboard = SimpleNamespace(
            snapshot=lambda: dictation_daemon.ClipboardSnapshot("text/plain", "orig"),
            set_text=lambda _t: False,
            restore=lambda _s: True,
        )
        with patch.object(dictation_daemon, "detect_active_window_class", return_value="firefox"):
            ok = daemon._paste_text("hello")
        self.assertFalse(ok)
        self.assertEqual(len(daemon.transcript_history), 0)
        self.assertEqual(daemon._last_pasted_len, 0)
        self.assertIsNotNone(daemon._restore_timer)
        daemon._restore_timer.cancel()

    def test_uinput_releases_modifiers_on_write_failure(self) -> None:
        import threading

        kbd = object.__new__(dictation_daemon.UInputPasteKeyboard)
        kbd.fd = 999
        kbd.available = True
        kbd._io_lock = threading.Lock()
        events: list[tuple[int, int, int]] = []

        def flaky_emit(_t, code, value):
            events.append((code, value, 0))
            if code == dictation_daemon.KEY_NAME_MAP["v"] and value == 1:
                raise OSError("device gone")

        kbd._emit = flaky_emit  # type: ignore[method-assign]
        with self.assertRaises(OSError):
            kbd.send_key("v", ctrl=True)
        self.assertIn((dictation_daemon.KEY_LEFTCTRL, 0, 0), events)

    def test_single_instance_lock_refuses_second_daemon(self) -> None:
        import fcntl
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
            daemon.runtime_dir = Path(tmp)
            daemon.pid_file = Path(tmp) / "dictation.pid"
            lock_fd = os.open(Path(tmp) / "daemon.lock", os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                daemon.run()
                self.assertFalse(daemon.pid_file.exists())
            finally:
                os.close(lock_fd)

    def test_config_parsing_tolerates_bad_values(self) -> None:
        with patch.dict(dictation_daemon.os.environ, {"DICTATION_VAD_THRESHOLD_X": "abc"}, clear=False):
            self.assertEqual(dictation_daemon._cfg_float("DICTATION_VAD_THRESHOLD_X", "nope", 0.45), 0.45)
        with patch.dict(dictation_daemon.os.environ, {"DICTATION_VAD_THRESHOLD_X": "inf"}, clear=False):
            self.assertEqual(dictation_daemon._cfg_float("DICTATION_VAD_THRESHOLD_X", "nope", 0.45), 0.45)
        with patch.dict(dictation_daemon._CFG, {"hud": "false"}):
            environ_key = "DICTATION_HUD_X_UNSET"
            with patch.dict(dictation_daemon.os.environ, {}, clear=False):
                dictation_daemon.os.environ.pop(environ_key, None)
                self.assertFalse(dictation_daemon._cfg_bool(environ_key, "hud", True))

    # --- wayland_hud ----------------------------------------------------
    def test_hud_busy_buffer_and_malformed_wire(self) -> None:
        import struct as _struct

        import wayland_hud

        wh = object.__new__(wayland_hud.WaylandHud)
        b1 = SimpleNamespace(width=960, height=224, busy=True)
        b2 = SimpleNamespace(width=960, height=224, busy=True)
        wh._pool_bufs = [b1, b2]
        self.assertIsNone(wh._acquire_buffer(960, 224))

        wh2 = object.__new__(wayland_hud.WaylandHud)
        wh2._registry_id = 7
        wh2._free_ids = []
        wh2.globals = {}
        wh2.layer_surface_id = 99
        wh2.send = lambda *_a, **_k: None  # type: ignore[method-assign]
        wh2._dispatch(1, 0, b"\x01\x02")  # truncated protocol error: no raise
        wh2._dispatch(1, 1, b"\x01")  # truncated delete_id: no raise
        wh2._dispatch(7, 0, b"\x01\x00")  # truncated registry global: no raise
        wh2._dispatch(99, 0, b"\x01")  # truncated configure: no raise

        # sz < 8 wedges nothing: stream is declared closed so daemon fallback engages.
        wh3 = object.__new__(wayland_hud.WaylandHud)
        wh3._rx_buf = b""
        wh3.closed = False
        wh3.sock = SimpleNamespace(recv=lambda _n: _struct.pack("<II", 2, (4 << 16) | 0))
        self.assertEqual(wh3._read_events(), [])
        self.assertTrue(wh3.closed)

    def test_hud_apply_state_sanitizes_nan_and_surrogates(self) -> None:
        import wayland_hud

        wh = object.__new__(wayland_hud.WaylandHud)
        wh.visible = False
        wh.state = "idle"
        wh.text = ""
        wh.hint = ""
        wh.rms_level = -1
        wh.can_clear = False
        wh.can_repaste = False
        wh.position = "top"
        wh._clear_hovered = False
        wh._repaste_hovered = False
        wh._pulse_t0 = 0.0
        wh._redraw = lambda: None  # type: ignore[method-assign]
        wh.apply_state({"visible": True, "state": "listening", "text": "\ud800bad", "rms": float("nan")})
        self.assertEqual(wh.rms_level, -1)
        self.assertNotIn("\ud800", wh.text)
        wh.apply_state({"visible": True, "state": "listening", "rms": float("inf")})
        self.assertEqual(wh.rms_level, -1)

    # --- voice_cli ------------------------------------------------------
    def test_cli_pidfile_guards_and_action_cleanup(self) -> None:
        import tempfile
        from pathlib import Path

        import voice_cli

        with tempfile.TemporaryDirectory() as tmp:
            rt = Path(tmp) / "deckvox"
            rt.mkdir(mode=0o700)
            with patch.dict(os.environ, {"XDG_RUNTIME_DIR": tmp}, clear=False), patch.object(
                voice_cli.shutil, "which", return_value=None
            ), patch.object(voice_cli.os, "kill") as mock_kill:
                (rt / "dictation.pid").write_text("0\n", encoding="utf-8")
                self.assertFalse(voice_cli._send_daemon_signal("SIGUSR1", signal.SIGUSR1))
                (rt / "dictation.pid").write_text("999999999999\n", encoding="utf-8")
                self.assertFalse(voice_cli._send_daemon_signal("SIGUSR1", signal.SIGUSR1))
                (rt / "dictation.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
                self.assertFalse(voice_cli._send_daemon_signal("SIGUSR1", signal.SIGUSR1))
                mock_kill.assert_not_called()

                with patch.object(voice_cli, "_send_daemon_signal", return_value=False):
                    self.assertFalse(voice_cli._send_daemon_action("cancel"))
                self.assertFalse((rt / "cli_command").exists())

    def test_cli_history_corrupt_and_selftest_unloads_on_failure(self) -> None:
        import argparse
        import tempfile
        from pathlib import Path

        import voice_cli

        with tempfile.TemporaryDirectory() as tmp:
            rt = Path(tmp) / "deckvox"
            rt.mkdir(mode=0o700)
            (rt / "history.json").write_text("not json", encoding="utf-8")
            with patch.dict(os.environ, {"XDG_RUNTIME_DIR": tmp}, clear=False):
                with self.assertRaises(SystemExit) as ctx:
                    voice_cli.cmd_history(argparse.Namespace(json=False))
                self.assertEqual(ctx.exception.code, 1)

        ok_resp = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"status": "ready"})
        calls: list[str] = []

        def fake_post(url, **_kw):
            calls.append(url)
            if "transcriptions" in url:
                raise RuntimeError("asr boom")
            return ok_resp

        with patch.object(voice_cli.httpx, "get", return_value=ok_resp), patch.object(
            voice_cli.httpx, "post", side_effect=fake_post
        ):
            with self.assertRaises(RuntimeError):
                voice_cli.cmd_selftest(argparse.Namespace(url="http://test"))
        self.assertTrue(any("unload" in c for c in calls))

    # --- installer script ----------------------------------------------
    def test_installer_rejects_unit_injection_and_forwards_env(self) -> None:
        import subprocess
        import tempfile

        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                **os.environ,
                "HOME": tmp,
                "XDG_CONFIG_HOME": f"{tmp}/.config",
                "XDG_DATA_HOME": f"{tmp}/.local/share",
                "VOICE_HOTWORDS": "x\nExecStartPre=/tmp/pwned",
                "VOICE_MODELS_DIR": "/mnt/models",
            }
            r = subprocess.run(
                ["bash", str(root / "scripts" / "install-user-service.sh")],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(r.returncode, 0)
            env["VOICE_HOTWORDS"] = "hello %n"
            r = subprocess.run(
                ["bash", str(root / "scripts" / "install-user-service.sh")],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            unit = Path(tmp, ".config/systemd/user/deckvox-server.service").read_text(encoding="utf-8")
            self.assertIn("VOICE_MODELS_DIR", unit)
            self.assertIn("%%n", unit)
            self.assertNotIn("ExecStartPre=/tmp/pwned", unit)

    def test_installer_binds_units_to_plasma_workspace_only(self) -> None:
        import subprocess
        import tempfile

        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                **os.environ,
                "HOME": tmp,
                "XDG_CONFIG_HOME": f"{tmp}/.config",
                "XDG_DATA_HOME": f"{tmp}/.local/share",
            }
            r = subprocess.run(
                ["bash", str(root / "scripts" / "install-user-service.sh")],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            for name in ("deckvox-server.service", "deckvox-daemon.service"):
                unit = Path(tmp, ".config/systemd/user", name).read_text(encoding="utf-8")
                self.assertIn("BindsTo=plasma-workspace.target", unit, name)
                unit_section = unit.split("[Service]", 1)[0]
                self.assertTrue(
                    any("plasma-workspace.target" in line for line in unit_section.splitlines() if line.startswith("After=")),
                    name,
                )
                self.assertNotIn("WantedBy=default.target", unit, name)
                install_section = unit.split("[Install]", 1)[1]
                self.assertIn("WantedBy=plasma-workspace.target", install_section, name)
            daemon_unit = Path(tmp, ".config/systemd/user/deckvox-daemon.service").read_text(encoding="utf-8")
            self.assertIn("Wants=deckvox-server.service", daemon_unit)
            self.assertIn("After=deckvox-server.service", daemon_unit)



class TestSwarmRound2Regression(unittest.TestCase):
    """Regression tests for bugs confirmed in swarm review round 2."""

    def test_pending_decrement_is_generation_scoped_and_single(self) -> None:
        import threading

        daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
        daemon.state_lock = threading.Lock()
        daemon._pending_segments = 1
        daemon._utterance_gen = 5
        stale = dictation_daemon.CapturedSegment(samples=np.ones(8, dtype=np.float32), utterance_gen=3)
        daemon._decrement_pending(stale)
        self.assertEqual(daemon._pending_segments, 1)  # stale discard must not steal the new count
        current = dictation_daemon.CapturedSegment(samples=np.ones(8, dtype=np.float32), utterance_gen=5)
        daemon._decrement_pending(current)
        self.assertEqual(daemon._pending_segments, 0)
        daemon._pending_segments = 1
        daemon._decrement_pending(current)  # second accounting (exception path) is a no-op
        self.assertEqual(daemon._pending_segments, 1)

    def test_paste_clipboard_only_keeps_transcript_and_uinput_failure_is_honest(self) -> None:
        import threading

        def make_daemon(kbd_available: bool, paste_raises: bool):
            daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
            daemon._clip_lock = threading.Lock()
            daemon._restore_timer = None
            daemon._saved_clip = None
            daemon._last_pasted_len = 0
            daemon._last_pasted_in_terminal = False
            daemon.transcript_history = dictation_daemon.collections.deque(maxlen=10)
            daemon.runtime_dir = None
            daemon.history_file = None
            daemon.last_transcript_file = None

            def _send_paste(with_shift=False):  # noqa: ARG001
                if paste_raises:
                    raise OSError("device gone")

            daemon.kbd = SimpleNamespace(available=kbd_available, send_paste=_send_paste, send_key=lambda *a, **k: None)
            daemon.clipboard = SimpleNamespace(
                snapshot=lambda: dictation_daemon.ClipboardSnapshot("text/plain", "orig"),
                set_text=lambda _t: True,
                restore=lambda _s: True,
            )
            return daemon

        with patch.object(dictation_daemon, "detect_active_window_class", return_value="firefox"):
            daemon = make_daemon(kbd_available=False, paste_raises=False)
            self.assertTrue(daemon._paste_text("hello"))
            self.assertIsNone(daemon._saved_clip)  # transcript intentionally stays on clipboard
            self.assertIsNone(daemon._restore_timer)
            self.assertEqual(len(daemon.transcript_history), 1)

            daemon2 = make_daemon(kbd_available=True, paste_raises=True)
            self.assertFalse(daemon2._paste_text("never pasted"))
            self.assertEqual(len(daemon2.transcript_history), 0)
            self.assertIsNotNone(daemon2._restore_timer)  # restore scheduled on failure
            daemon2._restore_timer.cancel()

    def test_safe_flush_vad_never_raises(self) -> None:
        daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)

        def boom():
            raise RuntimeError("vad gone")

        daemon.vad = SimpleNamespace(flush=boom)
        daemon._drain_vad_segments = lambda: None  # type: ignore[method-assign]
        daemon._safe_flush_vad()  # must not propagate

    def test_server_wildcard_bind_health_and_405_envelope(self) -> None:
        async def scenario() -> None:
            old_engine = voice_server.asr_engine
            voice_server.asr_engine = FakeASR("hi")
            try:
                with patch.object(voice_server, "HOST_CONFIG", "0.0.0.0"), patch.object(voice_server, "API_TOKEN", ""):
                    transport = httpx.ASGITransport(app=voice_server.app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://192.168.1.5:8765") as client:
                        r = await client.get("/health")
                        self.assertEqual(r.status_code, 200)  # wildcard bind: any Host, token is the gate
                        r = await client.post("/health")
                        self.assertEqual(r.status_code, 405)
                        self.assertIn("error", r.json())
                        self.assertIn("allow", {k.lower() for k in r.headers})
            finally:
                voice_server.asr_engine = old_engine

        asyncio.run(scenario())

    def test_server_token_nonascii_and_health_auth(self) -> None:
        async def scenario() -> None:
            old_engine = voice_server.asr_engine
            voice_server.asr_engine = FakeASR("hi")
            try:
                with patch.object(voice_server, "API_TOKEN", "s3cret"):
                    transport = httpx.ASGITransport(app=voice_server.app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                        # httpx refuses non-ASCII headers; drive raw ASGI like a raw client.
                        sent: list[dict] = []

                        async def _send(message) -> None:
                            sent.append(message)

                        async def _recv() -> dict:
                            return {"type": "http.request", "body": b"", "more_body": False}

                        scope = {
                            "type": "http",
                            "method": "GET",
                            "path": "/health",
                            "headers": [
                                (b"host", b"test"),
                                (b"authorization", "Bearer café".encode("latin-1")),
                            ],
                            "query_string": b"",
                            "scheme": "http",
                            "server": ("test", 80),
                            "client": ("testclient", 50000),
                        }
                        await voice_server.app(scope, _recv, _send)
                        start_msgs = [m for m in sent if m["type"] == "http.response.start"]
                        self.assertEqual(start_msgs[0]["status"], 401)  # not a 500 from compare_digest
                        r = await client.get("/health")
                        self.assertEqual(r.status_code, 401)
                        r = await client.get("/health", headers={"Authorization": "Bearer s3cret"})
                        self.assertEqual(r.status_code, 200)
            finally:
                voice_server.asr_engine = old_engine

        asyncio.run(scenario())

    def test_server_chunked_oversize_returns_413_envelope(self) -> None:
        async def scenario() -> None:
            old_engine = voice_server.asr_engine
            voice_server.asr_engine = FakeASR("hi")
            try:
                with patch.object(voice_server, "MAX_BODY_BYTES", 1024):
                    transport = httpx.ASGITransport(app=voice_server.app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                        async def gen():
                            yield b"x" * 4096
                            yield b"y" * 4096

                        r = await client.post("/v1/audio/transcriptions", content=gen())
                        self.assertEqual(r.status_code, 413)
                        self.assertIn("error", r.json())
            finally:
                voice_server.asr_engine = old_engine

        asyncio.run(scenario())

    def test_server_failed_load_clears_loading_and_cancelled_load_is_kept(self) -> None:
        import time as _time

        async def scenario() -> None:
            old_engine = voice_server.asr_engine
            voice_server.asr_engine = None
            voice_server.asr_loading = False
            try:
                with patch.object(voice_server, "_load_asr", side_effect=RuntimeError("boom")):
                    transport = httpx.ASGITransport(app=voice_server.app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                        r = await client.post("/v1/models/load")
                        self.assertEqual(r.status_code, 503)
                        self.assertFalse(voice_server.asr_loading)

                def slow_loader():
                    _time.sleep(0.3)
                    return FakeASR("late")

                with patch.object(voice_server, "_load_asr", side_effect=slow_loader):
                    transport = httpx.ASGITransport(app=voice_server.app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                        task = asyncio.ensure_future(client.post("/v1/models/load"))
                        await asyncio.sleep(0.05)
                        task.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await task
                        for _ in range(100):
                            if voice_server.asr_engine is not None:
                                break
                            await asyncio.sleep(0.02)
                        self.assertIsNotNone(voice_server.asr_engine)
                        self.assertFalse(voice_server.asr_loading)
            finally:
                voice_server.asr_engine = old_engine

        asyncio.run(scenario())

    def test_ffmpeg_streamed_cap_rejects_overlong_opus(self) -> None:
        import shutil
        import subprocess
        import tempfile

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self.skipTest("ffmpeg not available")
        with tempfile.TemporaryDirectory() as tmp:
            webm = Path(tmp) / "clip.webm"
            enc = subprocess.run(
                [ffmpeg, "-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "2", "-c:a", "libopus", str(webm)],
                capture_output=True,
                timeout=30,
            )
            if enc.returncode != 0 or not webm.is_file():
                self.skipTest("libopus encoder unavailable")
            with patch.object(voice_server, "MAX_AUDIO_SECONDS", 1.0), patch.object(
                voice_server, "MAX_AUDIO_SAMPLES", 16000
            ):
                with self.assertRaises(voice_server.HTTPException) as ctx:
                    voice_server._decode_to_16k_mono_float32(webm.read_bytes(), "clip.webm")
                self.assertEqual(ctx.exception.status_code, 413)

    def test_hud_deferred_redraw_reschedules_and_huge_rms_safe(self) -> None:
        import wayland_hud

        wh = object.__new__(wayland_hud.WaylandHud)
        wh.visible = True
        wh.closed = False
        wh.configured = True
        wh.surface_id = 10
        wh.position = "top"
        wh._mapped_position = "top"
        wh.width = 960
        wh.height = 224
        wh.state = "committed"
        wh.text = "hi"
        wh.hint = ""
        wh.rms_level = -1
        wh.can_clear = False
        wh.can_repaste = False
        wh._clear_hovered = False
        wh._repaste_hovered = False
        wh._needs_redraw = False
        wh._pulse_t0 = 0.0
        wh.gfx = SimpleNamespace(measure_pill=lambda *a, **k: (100, 50))
        wh._acquire_buffer = lambda w, h: None  # type: ignore[method-assign]
        wh._redraw()
        self.assertTrue(wh._needs_redraw)

        wh2 = object.__new__(wayland_hud.WaylandHud)
        wh2._registry_id = 7
        wh2.layer_surface_id = 99
        wh2.send = lambda *_a, **_k: None  # type: ignore[method-assign]
        wh2.buffers = {5: SimpleNamespace(busy=True)}
        wh2._needs_redraw = False
        wh2._dispatch(5, 0, b"")
        self.assertFalse(wh2.buffers[5].busy)
        # Release alone must not set the flag (that self-triggered a redraw loop in R2);
        # only _redraw's deferral branches set it, and run() retries on the next batch.
        self.assertFalse(wh2._needs_redraw)

        wh.apply_state({"visible": True, "state": "listening", "rms": 10**400})
        self.assertEqual(wh.rms_level, -1)

    def test_cli_pid_identity_is_structural(self) -> None:
        import subprocess
        import sys
        import tempfile

        import voice_cli

        innocent = subprocess.Popen(["bash", "-c", 'exec -a "vim /x/dictation_daemon.py" sleep 30'])
        try:
            self.assertFalse(voice_cli._pid_looks_like_daemon(innocent.pid))
        finally:
            innocent.kill()
            innocent.wait(timeout=5)

        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "dictation_daemon.py"
            script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
            daemon_like = subprocess.Popen([sys.executable, str(script)])
            try:
                import time as _t

                for _ in range(50):
                    if voice_cli._pid_looks_like_daemon(daemon_like.pid):
                        break
                    _t.sleep(0.02)
                self.assertTrue(voice_cli._pid_looks_like_daemon(daemon_like.pid))
            finally:
                daemon_like.kill()
                daemon_like.wait(timeout=5)

    def test_cli_history_non_utf8_and_empty_server_url(self) -> None:
        import argparse
        import importlib
        import tempfile

        import voice_cli

        with tempfile.TemporaryDirectory() as tmp:
            rt = Path(tmp) / "deckvox"
            rt.mkdir(mode=0o700)
            (rt / "history.json").write_bytes(b"\xff\xfe{}")
            with patch.dict(os.environ, {"XDG_RUNTIME_DIR": tmp}, clear=False):
                with self.assertRaises(SystemExit) as ctx:
                    voice_cli.cmd_history(argparse.Namespace(json=False))
                self.assertEqual(ctx.exception.code, 1)

        with patch.dict(os.environ, {"VOICE_SERVER_URL": ""}, clear=False):
            importlib.reload(voice_cli)
            try:
                self.assertTrue(voice_cli.DEFAULT_URL.startswith("http://"))
            finally:
                importlib.reload(voice_cli)

    def test_installer_url_injection_ipv6_and_port_validation(self) -> None:
        import subprocess
        import tempfile

        root = Path(__file__).resolve().parent.parent

        def run_installer(tmp: str, extra: dict) -> subprocess.CompletedProcess:
            env = {
                **os.environ,
                "HOME": tmp,
                "XDG_CONFIG_HOME": f"{tmp}/.config",
                "XDG_DATA_HOME": f"{tmp}/.local/share",
                **extra,
            }
            return subprocess.run(
                ["bash", str(root / "scripts" / "install-user-service.sh")],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )

        with tempfile.TemporaryDirectory() as tmp:
            r = run_installer(tmp, {"VOICE_SERVER_URL": "http://x\nExecStartPre=/tmp/pwned"})
            self.assertNotEqual(r.returncode, 0)
            unit = Path(tmp, ".config/systemd/user/deckvox-daemon.service")
            self.assertFalse(unit.exists())
            r = run_installer(tmp, {"VOICE_PORT": "08"})
            self.assertNotEqual(r.returncode, 0)
            r = run_installer(tmp, {"VOICE_HOST": "[::1]"})
            self.assertEqual(r.returncode, 0, r.stderr)
            daemon_unit = Path(tmp, ".config/systemd/user/deckvox-daemon.service").read_text(encoding="utf-8")
            self.assertIn("http://[::1]:8765", daemon_unit)
            server_unit = Path(tmp, ".config/systemd/user/deckvox-server.service").read_text(encoding="utf-8")
            self.assertIn('VOICE_HOST=::1', server_unit)

    def test_toggle_script_rejects_innocent_pid(self) -> None:
        import subprocess
        import tempfile

        root = Path(__file__).resolve().parent.parent
        innocent = subprocess.Popen(["bash", "-c", 'exec -a "vim /x/dictation_daemon.py" sleep 30'])
        try:
            import time as _t

            _t.sleep(0.2)  # let exec -a settle
            with tempfile.TemporaryDirectory() as tmp:
                rt = Path(tmp) / "deckvox"
                rt.mkdir(mode=0o700)
                (rt / "dictation.pid").write_text(f"{innocent.pid}\n", encoding="utf-8")
                stub_bin = Path(tmp) / "bin"
                stub_bin.mkdir()
                stub = stub_bin / "systemctl"
                stub.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
                stub.chmod(0o755)
                env = {**os.environ, "XDG_RUNTIME_DIR": tmp, "PATH": f"{stub_bin}:{os.environ['PATH']}"}
                env.pop("SYSTEMD_UNIT", None)
                r = subprocess.run(
                    ["bash", str(root / "scripts" / "dictate-toggle.sh")],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertNotEqual(r.returncode, 0)
                self.assertIsNone(innocent.poll())
        finally:
            innocent.kill()
            innocent.wait(timeout=5)



class TestSwarmRound3Regression(unittest.TestCase):
    """Regression tests for bugs confirmed in swarm review round 3."""

    def test_cfg_str_empty_values_fall_back_to_default(self) -> None:
        with patch.dict(os.environ, {"VOICE_MODELS_DIR_X": ""}, clear=False), patch.dict(voice_server._CFG, {}, clear=True):
            self.assertEqual(
                voice_server._cfg_str("VOICE_MODELS_DIR_X", "models_dir", "/default/models"),
                "/default/models",
            )
        with patch.dict(dictation_daemon._CFG, {"vad_model": ""}, clear=True):
            with patch.dict(dictation_daemon.os.environ, {}, clear=False):
                dictation_daemon.os.environ.pop("DICTATION_VAD_MODEL_X", None)
                self.assertEqual(
                    dictation_daemon._cfg_str("DICTATION_VAD_MODEL_X", "vad_model", "/default/vad.onnx"),
                    "/default/vad.onnx",
                )

    def test_daemon_reads_server_section_token_and_models_dir(self) -> None:
        with patch.dict(dictation_daemon._SERVER_CFG, {"api_token": "s3cret", "models_dir": "/mnt/models"}, clear=True), patch.dict(
            dictation_daemon._CFG, {}, clear=True
        ):
            with patch.dict(dictation_daemon.os.environ, {}, clear=False):
                dictation_daemon.os.environ.pop("VOICE_API_TOKEN", None)
                dictation_daemon.os.environ.pop("VOICE_MODELS_DIR", None)
                self.assertEqual(dictation_daemon._server_auth_headers(), {"Authorization": "Bearer s3cret"})
                self.assertEqual(str(dictation_daemon._models_dir_cfg()), "/mnt/models")

    def test_coalesce_merge_failure_accounts_next_segment(self) -> None:
        import threading

        daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
        daemon.state_lock = threading.Lock()
        daemon.stop_event = threading.Event()
        daemon.segment_queue = dictation_daemon.queue.Queue(maxsize=4)
        daemon._pending_segments = 2
        daemon._utterance_gen = 0
        seg1 = dictation_daemon.CapturedSegment(samples=np.ones(8000, dtype=np.float32), gap_sec=None)
        seg2 = dictation_daemon.CapturedSegment(samples=np.ones(8000, dtype=np.float32), gap_sec=0.1)
        daemon.segment_queue.put(seg2)
        with patch.object(dictation_daemon, "merge_audio_segments", side_effect=RuntimeError("merge boom")):
            with self.assertRaises(RuntimeError):
                daemon._coalesce_segments(seg1)
        self.assertEqual(daemon._pending_segments, 1)
        self.assertFalse(seg2.counted)
        self.assertTrue(seg1.counted)

    def test_dispatch_skips_non_utf8_command_file(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            rt = Path(tmp)
            bad = rt / "cli_command.111.1.aaaa"
            bad.write_bytes(b"\xff\xfe")
            good = rt / "cli_command.222.1.bbbb"
            good.write_text("toggle\n", encoding="utf-8")
            daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
            daemon.cli_cmd_file = rt / "cli_command"
            daemon.cmd_queue = dictation_daemon.queue.SimpleQueue()
            daemon._dispatch_cli_command_file()
            self.assertFalse(bad.exists())
            self.assertEqual(daemon.cmd_queue.get_nowait(), "toggle")

    def test_paste_last_transcript_reports_paste_failure(self) -> None:
        daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
        daemon.transcript_history = dictation_daemon.collections.deque([{"text": "old"}], maxlen=10)
        daemon.last_transcript_file = Path("/nonexistent/last.txt")
        daemon._paste_text = lambda *_a, **_k: False  # type: ignore[method-assign]
        daemon._emit_haptic = lambda _k: None  # type: ignore[method-assign]
        updates: list[dict] = []
        daemon.hud = SimpleNamespace(update=lambda **kw: updates.append(kw), enabled=False)
        self.assertFalse(daemon.paste_last_transcript())
        self.assertTrue(any(u.get("state") == "error" for u in updates))

    def test_cli_action_publish_is_atomic_and_complete(self) -> None:
        import tempfile

        import voice_cli

        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"XDG_RUNTIME_DIR": tmp}, clear=False), patch.object(
                voice_cli, "_send_daemon_signal", return_value=True
            ):
                self.assertTrue(voice_cli._send_daemon_action("cancel"))
            rt = Path(tmp) / "deckvox"
            published = sorted(rt.glob("cli_command.*"))
            self.assertEqual(len(published), 1)
            self.assertEqual(published[0].read_text(encoding="utf-8"), "cancel\n")
            self.assertEqual(list(rt.glob(".cli_tmp.*")), [])

    def test_selftest_unloads_when_load_response_is_malformed(self) -> None:
        import argparse

        import voice_cli

        calls: list[str] = []

        def fake_post(url, **_kw):
            calls.append(url)
            if "load" in url and "unload" not in url:
                return SimpleNamespace(
                    raise_for_status=lambda: None,
                    json=lambda: (_ for _ in ()).throw(ValueError("bad json")),
                )
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"status": "ok"})

        ok_resp = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"status": "ok"})
        with patch.object(voice_cli.httpx, "get", return_value=ok_resp), patch.object(
            voice_cli.httpx, "post", side_effect=fake_post
        ):
            with self.assertRaises(ValueError):
                voice_cli.cmd_selftest(argparse.Namespace(url="http://test"))
        self.assertTrue(any("unload" in c for c in calls))

    def test_server_malformed_ipv6_host_is_403_not_500(self) -> None:
        async def scenario() -> None:
            sent: list[dict] = []

            async def _send(message) -> None:
                sent.append(message)

            async def _recv() -> dict:
                return {"type": "http.request", "body": b"", "more_body": False}

            scope = {
                "type": "http",
                "method": "GET",
                "path": "/health",
                "headers": [(b"host", b"[::1")],
                "query_string": b"",
                "scheme": "http",
                "server": ("test", 80),
                "client": ("testclient", 50000),
            }
            await voice_server.app(scope, _recv, _send)
            starts = [m for m in sent if m["type"] == "http.response.start"]
            self.assertEqual(starts[0]["status"], 403)

        asyncio.run(scenario())

    def test_guard_suppresses_error_after_response_started(self) -> None:
        async def scenario() -> None:
            starts: list[dict] = []

            async def _send(message) -> None:
                if message["type"] == "http.response.start":
                    starts.append(message)
                    return
                raise RuntimeError("client disconnected mid-body")

            async def _recv() -> dict:
                return {"type": "http.request", "body": b"", "more_body": False}

            scope = {
                "type": "http",
                "method": "GET",
                "path": "/health",
                "headers": [(b"host", b"127.0.0.1")],
                "query_string": b"",
                "scheme": "http",
                "server": ("127.0.0.1", 8765),
                "client": ("127.0.0.1", 50000),
            }
            old_engine = voice_server.asr_engine
            voice_server.asr_engine = FakeASR("hi")
            try:
                await voice_server.app(scope, _recv, _send)  # must not raise a second-start error
            finally:
                voice_server.asr_engine = old_engine
            self.assertEqual(len(starts), 1)

        asyncio.run(scenario())

    def test_installer_port_overflow_bracketed_v6_and_quote_path(self) -> None:
        import shutil
        import subprocess
        import tempfile

        root = Path(__file__).resolve().parent.parent

        def run_installer(script: Path, tmp: str, extra: dict) -> subprocess.CompletedProcess:
            env = {
                **os.environ,
                "HOME": tmp,
                "XDG_CONFIG_HOME": f"{tmp}/.config",
                "XDG_DATA_HOME": f"{tmp}/.local/share",
                **extra,
            }
            return subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=30)

        with tempfile.TemporaryDirectory() as tmp:
            script = root / "scripts" / "install-user-service.sh"
            r = run_installer(script, tmp, {"VOICE_PORT": "18446744073709560381"})
            self.assertNotEqual(r.returncode, 0)
            r = run_installer(script, tmp, {"VOICE_HOST": "[2001:db8::1]"})
            self.assertEqual(r.returncode, 0, r.stderr)
            daemon_unit = Path(tmp, ".config/systemd/user/deckvox-daemon.service").read_text(encoding="utf-8")
            self.assertIn("http://[2001:db8::1]:8765", daemon_unit)
            quoted_dir = Path(tmp) / 'proj"quote' / "scripts"
            quoted_dir.mkdir(parents=True)
            dst = quoted_dir / "install-user-service.sh"
            shutil.copy(script, dst)
            r = run_installer(dst, tmp, {})
            self.assertNotEqual(r.returncode, 0)

    def test_toggle_script_zero_padded_pid(self) -> None:
        import subprocess
        import sys
        import tempfile

        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            fake_script = Path(tmp) / "dictation_daemon.py"
            fake_script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
            proc = subprocess.Popen([sys.executable, str(fake_script)])
            try:
                rt = Path(tmp) / "deckvox"
                rt.mkdir(mode=0o700)
                (rt / "dictation.pid").write_text(f"0{proc.pid}\n", encoding="utf-8")
                stub_bin = Path(tmp) / "bin"
                stub_bin.mkdir()
                stub = stub_bin / "systemctl"
                stub.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
                stub.chmod(0o755)
                env = {**os.environ, "XDG_RUNTIME_DIR": tmp, "PATH": f"{stub_bin}:{os.environ['PATH']}"}
                r = subprocess.run(
                    ["bash", str(root / "scripts" / "dictate-toggle.sh")],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(r.returncode, 0, r.stderr)
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=5)



class TestSwarmRound4Regression(unittest.TestCase):
    """Regression tests for bugs confirmed in swarm review round 4."""

    def test_cfg_str_empty_env_overrides_toml_and_strips(self) -> None:
        with patch.dict(os.environ, {"DICTATION_LANGUAGE_X": ""}, clear=False), patch.dict(
            dictation_daemon._CFG, {"language": "English"}, clear=True
        ):
            self.assertEqual(dictation_daemon._cfg_str("DICTATION_LANGUAGE_X", "language", ""), "")
        with patch.dict(os.environ, {"DICTATION_MODE_X": " hybrid "}, clear=False):
            self.assertEqual(dictation_daemon._cfg_str("DICTATION_MODE_X", "mode", "toggle"), "hybrid")
        with patch.dict(os.environ, {"VOICE_TOKEN_X": ""}, clear=False), patch.dict(
            voice_server._CFG, {"api_token": "toml-secret"}, clear=True
        ):
            self.assertEqual(voice_server._cfg_str("VOICE_TOKEN_X", "api_token", ""), "")
        # Daemon models/token helpers follow the same presence contract.
        with patch.dict(dictation_daemon._SERVER_CFG, {"api_token": "toml-secret", "models_dir": "/mnt/m"}, clear=True), patch.dict(
            dictation_daemon.os.environ, {"VOICE_API_TOKEN": "", "VOICE_MODELS_DIR": ""}, clear=False
        ):
            self.assertEqual(dictation_daemon._server_auth_headers(), {})
            self.assertEqual(dictation_daemon._models_dir_cfg(), dictation_daemon.BASE_DIR / "models")

    def test_worker_survives_hud_failure_in_error_handler(self) -> None:
        import threading

        daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
        daemon.state_lock = threading.Lock()
        daemon.stop_event = threading.Event()
        daemon.segment_queue = dictation_daemon.queue.Queue(maxsize=4)
        daemon._pending_segments = 1
        daemon._utterance_gen = 0
        daemon._in_speech = False
        daemon.active = False
        daemon.server_url = "http://test"
        daemon.zh_converter = None
        daemon.http = SimpleNamespace(post=lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("net down")))
        daemon.hud = SimpleNamespace(
            enabled=True,
            update=lambda **_kw: (_ for _ in ()).throw(OSError("hud_state write failed")),
        )
        daemon.segment_queue.put(
            dictation_daemon.CapturedSegment(samples=np.ones(8000, dtype=np.float32), gap_sec=None)
        )
        daemon.segment_queue.put(None)
        daemon._transcribe_worker()  # must return, not die with the HUD OSError
        self.assertEqual(daemon._pending_segments, 0)

    def test_failed_worker_paste_shows_error_not_committed(self) -> None:
        import threading

        daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
        daemon.state_lock = threading.Lock()
        daemon.stop_event = threading.Event()
        daemon.segment_queue = dictation_daemon.queue.Queue(maxsize=4)
        daemon._pending_segments = 1
        daemon._utterance_gen = 0
        daemon._in_speech = False
        daemon.active = False
        daemon._session_last_text = ""
        daemon._last_pasted_len = 0
        daemon._last_paste_window_class = ""
        daemon.transcript_history = dictation_daemon.collections.deque(maxlen=10)
        daemon.vocab_aliases = {}
        daemon.zh_converter = None
        daemon.button = "NONE"
        daemon.server_url = "http://test"
        daemon.kbd = SimpleNamespace(available=True)
        updates: list[dict] = []
        daemon.hud = SimpleNamespace(update=lambda **kw: updates.append(kw), enabled=False)
        daemon.http = SimpleNamespace(
            post=lambda *_a, **_k: SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"text": "hello world", "latency_ms": 1.0, "rtf": 0.1},
            )
        )
        daemon._paste_text = lambda *_a, **_k: False  # type: ignore[method-assign]
        daemon.segment_queue.put(
            dictation_daemon.CapturedSegment(samples=np.ones(8000, dtype=np.float32), gap_sec=None)
        )
        daemon.segment_queue.put(None)
        with patch.object(dictation_daemon, "STITCH_MERGE_WAIT_SEC", 0.0):
            daemon._transcribe_worker()
        self.assertTrue(updates)
        self.assertEqual(updates[-1]["state"], "error")
        self.assertEqual(daemon._session_last_text, "")

    def test_voice_paste_last_failure_stops_chain(self) -> None:
        daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
        daemon.transcript_history = dictation_daemon.collections.deque([{"text": "old"}], maxlen=10)
        daemon.last_transcript_file = Path("/nonexistent/last.txt")
        daemon._paste_text = lambda *_a, **_k: False  # type: ignore[method-assign]
        daemon._emit_haptic = lambda _k: None  # type: ignore[method-assign]
        daemon._session_last_text = "prev"
        daemon.hud = SimpleNamespace(update=lambda **_kw: None, enabled=False)
        action = voice_commands.VoiceAction("paste_last", "↻ Re-pasted last")
        self.assertTrue(daemon._run_single_voice_action(action))

    def test_dispatch_unlink_failure_does_not_wedge_drain(self) -> None:
        import tempfile

        orig_unlink = Path.unlink

        def flaky_unlink(self, missing_ok=False):  # type: ignore[no-untyped-def]
            if "111" in self.name:
                raise PermissionError("denied")
            return orig_unlink(self, missing_ok=missing_ok)

        with tempfile.TemporaryDirectory() as tmp:
            rt = Path(tmp)
            (rt / "cli_command.111.1.aaaa").write_text("cancel\n", encoding="utf-8")
            (rt / "cli_command.222.1.bbbb").write_text("toggle\n", encoding="utf-8")
            daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
            daemon.cli_cmd_file = rt / "cli_command"
            daemon.cmd_queue = dictation_daemon.queue.SimpleQueue()
            daemon.cancel_dictation = lambda: None  # type: ignore[method-assign]
            with patch.object(Path, "unlink", flaky_unlink):
                daemon._dispatch_cli_command_file()
            self.assertEqual(daemon.cmd_queue.get_nowait(), "toggle")

    def test_spoken_count_zero_is_not_a_command(self) -> None:
        self.assertEqual(voice_commands.parse_voice_commands("backspace 0"), [])
        self.assertEqual(voice_commands.parse_voice_commands("undo 0"), [])
        self.assertEqual(voice_commands.parse_voice_commands("move left 0"), [])
        self.assertEqual(voice_commands.parse_voice_commands("delete 0 words"), [])

    def test_server_chunked_oversize_all_post_paths(self) -> None:
        async def scenario() -> None:
            old_engine = voice_server.asr_engine
            voice_server.asr_engine = FakeASR("hi")
            try:
                with patch.object(voice_server, "MAX_BODY_BYTES", 1024):
                    transport = httpx.ASGITransport(app=voice_server.app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                        async def gen():
                            yield b"x" * 8192

                        r = await client.post("/v1/models/load", content=gen())
                        self.assertEqual(r.status_code, 413)
                        self.assertIn("error", r.json())
            finally:
                voice_server.asr_engine = old_engine

        asyncio.run(scenario())

    def test_cli_invalid_url_is_clean_error(self) -> None:
        import sys

        import voice_cli

        with patch.object(sys, "argv", ["prog", "--url", "http://[::1", "health"]), patch.object(
            voice_cli.httpx, "get", side_effect=voice_cli.httpx.InvalidURL("bad url")
        ):
            with self.assertRaises(SystemExit) as ctx:
                voice_cli.main()
            self.assertEqual(ctx.exception.code, 1)

    def test_qml_elides_from_left_like_native(self) -> None:
        root = Path(__file__).resolve().parent.parent
        qml = (root / "hud_overlay.qml").read_text(encoding="utf-8")
        self.assertIn("Text.ElideLeft", qml)
        self.assertNotIn("Text.ElideRight", qml)

    def test_installer_rejects_bogus_bracketed_host(self) -> None:
        import subprocess
        import tempfile

        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                **os.environ,
                "HOME": tmp,
                "XDG_CONFIG_HOME": f"{tmp}/.config",
                "XDG_DATA_HOME": f"{tmp}/.local/share",
                "VOICE_HOST": "[dead]",
            }
            r = subprocess.run(
                ["bash", str(root / "scripts" / "install-user-service.sh")],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(r.returncode, 0)

    def test_toggle_script_rejects_overflow_pid(self) -> None:
        import subprocess
        import sys
        import tempfile

        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            fake_script = Path(tmp) / "dictation_daemon.py"
            fake_script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
            proc = subprocess.Popen([sys.executable, str(fake_script)])
            try:
                rt = Path(tmp) / "deckvox"
                rt.mkdir(mode=0o700)
                (rt / "dictation.pid").write_text(f"{2**64 + proc.pid}\n", encoding="utf-8")
                stub_bin = Path(tmp) / "bin"
                stub_bin.mkdir()
                stub = stub_bin / "systemctl"
                stub.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
                stub.chmod(0o755)
                env = {**os.environ, "XDG_RUNTIME_DIR": tmp, "PATH": f"{stub_bin}:{os.environ['PATH']}"}
                r = subprocess.run(
                    ["bash", str(root / "scripts" / "dictate-toggle.sh")],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertNotEqual(r.returncode, 0)
                self.assertIsNone(proc.poll())
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=5)



class TestSwarmRound5Regression(unittest.TestCase):
    """Regression tests for bugs confirmed in swarm review round 5."""

    def test_unicode_digit_counts(self) -> None:
        self.assertEqual(voice_commands.parse_voice_commands("backspace ０"), [])
        self.assertEqual(voice_commands.parse_voice_commands("undo ０"), [])
        three = voice_commands.parse_voice_command("backspace ００３")
        self.assertIsNotNone(three)
        self.assertEqual(three.repeat, 3)

    def test_dispatch_action_failure_does_not_wedge_drain(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            rt = Path(tmp)
            (rt / "cli_command.111.1.aaaa").write_text("paste_last\n", encoding="utf-8")
            (rt / "cli_command.222.1.bbbb").write_text("toggle\n", encoding="utf-8")
            daemon = object.__new__(dictation_daemon.ContinuousDictationDaemon)
            daemon.cli_cmd_file = rt / "cli_command"
            daemon.cmd_queue = dictation_daemon.queue.SimpleQueue()
            daemon.paste_last_transcript = lambda: (_ for _ in ()).throw(OSError("hud gone"))  # type: ignore[method-assign]
            daemon._dispatch_cli_command_file()
            self.assertEqual(daemon.cmd_queue.get_nowait(), "toggle")

    def test_runtime_dir_primary_failure_falls_through(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "xdg"
            blocker.write_text("not a dir", encoding="utf-8")
            with patch.dict(os.environ, {"XDG_RUNTIME_DIR": str(blocker)}, clear=False):
                rt, owns = dictation_daemon._get_runtime_dir()
            self.assertTrue(rt.is_dir())
            self.assertIn("deckvox", rt.name)
            if owns:
                import shutil

                shutil.rmtree(rt, ignore_errors=True)

    def test_server_chunked_disconnect_does_not_execute_handler(self) -> None:
        async def scenario() -> None:
            old_engine = voice_server.asr_engine
            fake = FakeASR("hi")
            voice_server.asr_engine = fake
            sent: list[dict] = []
            messages = [
                {"type": "http.request", "body": b"partial", "more_body": True},
                {"type": "http.disconnect"},
            ]

            async def _recv() -> dict:
                return messages.pop(0) if messages else {"type": "http.disconnect"}

            async def _send(message) -> None:
                sent.append(message)

            scope = {
                "type": "http",
                "method": "POST",
                "path": "/v1/models/unload",
                "headers": [(b"host", b"127.0.0.1")],
                "query_string": b"",
                "scheme": "http",
                "server": ("127.0.0.1", 8765),
                "client": ("127.0.0.1", 50000),
            }
            try:
                await voice_server.app(scope, _recv, _send)
                engine_after = voice_server.asr_engine
            finally:
                voice_server.asr_engine = old_engine
            self.assertIs(engine_after, fake)  # unload handler never ran
            self.assertEqual(sent, [])  # handler never ran, no response started

        asyncio.run(scenario())

    def test_host_config_brackets_normalized(self) -> None:
        import importlib

        with patch.dict(os.environ, {"VOICE_HOST": "[::1]"}, clear=False):
            importlib.reload(voice_server)
            try:
                self.assertEqual(voice_server.HOST_CONFIG, "::1")
                self.assertTrue(voice_server._is_loopback_host(voice_server.HOST_CONFIG))
            finally:
                importlib.reload(voice_server)

    def test_transcribe_unreadable_file_is_clean_error(self) -> None:
        import argparse
        import tempfile

        import voice_cli

        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "a.wav"
            f.write_bytes(b"x")
            f.chmod(0)
            try:
                with self.assertRaises(SystemExit) as ctx:
                    voice_cli.cmd_transcribe(argparse.Namespace(audio=str(f), url="http://test"))
                self.assertEqual(ctx.exception.code, 1)
            finally:
                f.chmod(0o644)

    def test_installer_rejects_scoped_and_bogus_colon_hosts(self) -> None:
        import subprocess
        import tempfile

        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            for host in ("[fe80::1%lo]", "dead:beef"):
                env = {
                    **os.environ,
                    "HOME": tmp,
                    "XDG_CONFIG_HOME": f"{tmp}/.config",
                    "XDG_DATA_HOME": f"{tmp}/.local/share",
                    "VOICE_HOST": host,
                }
                r = subprocess.run(
                    ["bash", str(root / "scripts" / "install-user-service.sh")],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertNotEqual(r.returncode, 0, host)


if __name__ == "__main__":
    unittest.main()
