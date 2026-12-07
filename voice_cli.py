#!/usr/bin/env python3
"""CLI helper for Deckvox local ASR server (Qwen3-ASR-0.6B INT8).

Usage:
  voice_cli.py health
  voice_cli.py load
  voice_cli.py unload
  voice_cli.py toggle
  voice_cli.py transcribe input.wav
  voice_cli.py ptt [--chat-url http://127.0.0.1:8080/v1/chat/completions]
  voice_cli.py selftest
"""

from __future__ import annotations

import argparse
import io
import mimetypes
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

__version__ = "0.2.0"
DEFAULT_URL = os.environ.get("VOICE_SERVER_URL", "http://127.0.0.1:8765")


def cmd_health(args: argparse.Namespace) -> None:
    r = httpx.get(f"{args.url.rstrip('/')}/health", timeout=30.0)
    r.raise_for_status()
    print(r.json())


def cmd_load(args: argparse.Namespace) -> None:
    r = httpx.post(f"{args.url.rstrip('/')}/v1/models/load", timeout=120.0)
    r.raise_for_status()
    print(r.json())


def cmd_unload(args: argparse.Namespace) -> None:
    r = httpx.post(f"{args.url.rstrip('/')}/v1/models/unload", timeout=30.0)
    r.raise_for_status()
    print(r.json())


def cmd_toggle(_args: argparse.Namespace) -> None:
    systemctl = shutil.which("systemctl")
    if systemctl:
        check = subprocess.run(
            [systemctl, "--user", "is-active", "--quiet", "deckvox-daemon.service"],
            check=False,
        )
        if check.returncode == 0:
            subprocess.run(
                [systemctl, "--user", "kill", "--kill-who=main", "-s", "SIGUSR1", "deckvox-daemon.service"],
                check=True,
            )
            print("Toggled deckvox-daemon.service")
            return

    xdg_rt = os.environ.get("XDG_RUNTIME_DIR")
    if xdg_rt:
        pid_file = Path(xdg_rt) / "deckvox" / "dictation.pid"
        if pid_file.is_file():
            raw = pid_file.read_text(encoding="utf-8").strip()
            if raw.isdigit():
                try:
                    os.kill(int(raw), signal.SIGUSR1)
                    print(f"Sent SIGUSR1 to pid {raw}")
                    return
                except ProcessLookupError:
                    pass

    print(
        "Deckvox daemon is not running. "
        "Start it with: systemctl --user start deckvox-daemon.service",
        file=sys.stderr,
    )
    sys.exit(1)


def cmd_transcribe(args: argparse.Namespace) -> None:
    path = Path(args.audio)
    mime, _ = mimetypes.guess_type(path.name)
    content_type = mime or "application/octet-stream"
    with path.open("rb") as f:
        r = httpx.post(
            f"{args.url.rstrip('/')}/v1/audio/transcriptions",
            files={"file": (path.name, f, content_type)},
            timeout=120.0,
        )
    r.raise_for_status()
    data = r.json()
    print(f"Transcript: {data['text']}")
    print(f"Stats: audio={data['audio_seconds']}s | latency={data['latency_ms']}ms | RTF={data['rtf']}")


def cmd_ptt(args: argparse.Namespace) -> None:
    recorder = shutil.which("pw-record")
    if not recorder:
        raise RuntimeError("'pw-record' not found on PATH.")
    print("Press ENTER to start recording (Ctrl+C to quit)...")
    while True:
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            return
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = Path(tmp.name)
        try:
            print("Recording via PipeWire... press ENTER to stop.")
            proc = subprocess.Popen(
                [recorder, "--rate=16000", "--channels=1", "--format=s16", str(wav_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                input()
            except KeyboardInterrupt:
                return
            finally:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()

            with wav_path.open("rb") as f:
                r = httpx.post(
                    f"{args.url.rstrip('/')}/v1/audio/transcriptions",
                    files={"file": (wav_path.name, f, "audio/wav")},
                    timeout=120.0,
                )
            r.raise_for_status()
            asr = r.json()
            text = asr["text"]
            print(f"[You] ({asr['latency_ms']}ms, RTF {asr['rtf']}): {text}")

            if text and args.chat_url:
                headers = {}
                if args.api_key:
                    headers["Authorization"] = f"Bearer {args.api_key}"
                chat_resp = httpx.post(
                    args.chat_url,
                    headers=headers,
                    json={
                        "model": args.chat_model,
                        "messages": [{"role": "user", "content": text}],
                    },
                    timeout=120.0,
                )
                chat_resp.raise_for_status()
                reply = chat_resp.json()["choices"][0]["message"]["content"].strip()
                print(f"[AI]: {reply}")
        finally:
            wav_path.unlink(missing_ok=True)
        print("\nPress ENTER to record again (Ctrl+C to quit)...")


def cmd_selftest(args: argparse.Namespace) -> None:
    base = args.url.rstrip("/")
    health_before = httpx.get(f"{base}/health", timeout=30.0)
    health_before.raise_for_status()
    print(f"Health (before): {health_before.json()}")

    load_resp = httpx.post(f"{base}/v1/models/load", timeout=120.0)
    load_resp.raise_for_status()
    print(f"Hot-load       : {load_resp.json()}")

    buf = io.BytesIO()
    sf.write(buf, np.zeros(16000, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
    asr_resp = httpx.post(
        f"{base}/v1/audio/transcriptions",
        files={"file": ("silence.wav", buf.getvalue(), "audio/wav")},
        timeout=120.0,
    )
    asr_resp.raise_for_status()
    print(f"ASR smoke test : {asr_resp.json()}")

    unload_resp = httpx.post(f"{base}/v1/models/unload", timeout=30.0)
    unload_resp.raise_for_status()
    print(f"Unload         : {unload_resp.json()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Deckvox Local ASR CLI")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--url", default=DEFAULT_URL, help="Voice server base URL")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("health")
    sub.add_parser("load")
    sub.add_parser("unload")
    sub.add_parser("toggle")

    p_tr = sub.add_parser("transcribe")
    p_tr.add_argument("audio")

    p_ptt = sub.add_parser("ptt")
    p_ptt.add_argument("--chat-url", default=os.environ.get("VOICE_CHAT_URL", ""))
    p_ptt.add_argument("--chat-model", default=os.environ.get("VOICE_CHAT_MODEL", "local"))
    p_ptt.add_argument("--api-key", default=os.environ.get("VOICE_CHAT_API_KEY", ""))

    sub.add_parser("selftest")

    args = parser.parse_args()
    handlers = {
        "health": cmd_health,
        "load": cmd_load,
        "unload": cmd_unload,
        "toggle": cmd_toggle,
        "transcribe": cmd_transcribe,
        "ptt": cmd_ptt,
        "selftest": cmd_selftest,
    }
    try:
        handlers[args.cmd](args)
    except httpx.ConnectError:
        print(
            f"Could not connect to voice server at {args.url}. "
            "Start it with: systemctl --user start deckvox-server.service",
            file=sys.stderr,
        )
        sys.exit(1)
    except httpx.HTTPStatusError as exc:
        print(f"Server returned HTTP {exc.response.status_code}: {exc.response.text}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
