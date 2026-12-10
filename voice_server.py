"""Local OpenAI-compatible ASR server (Qwen3-ASR-0.6B INT8 via sherpa-onnx).

Designed for Steam Deck and Linux desktops on CPU/AVX2, keeping the GPU free for
games or other local workloads while minimizing idle RAM via lazy loading and
automatic idle model unloading (with glibc malloc_trim OS page reclamation).

Endpoints:
  GET  /health                        - Service status, model state, current & peak RSS
  POST /v1/models/load                - Hot-load ASR model into RAM (idempotent)
  POST /v1/models/unload              - Unload ASR model and release RAM back to OS
  POST /v1/audio/transcriptions       - OpenAI Whisper-compatible ASR (WAV/MP3/Opus/FLAC)
  POST /v1/audio/transcriptions/pcm16 - Low-overhead raw 16 kHz mono s16le PCM ASR
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import gc
import io
import ipaddress
import logging
import math
import os
import re
import resource
import secrets
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import sherpa_onnx
import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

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
    level=_resolve_log_level("VOICE_LOG_LEVEL"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("deckvox.server")

BASE_DIR = Path(__file__).resolve().parent
_XDG_CONFIG_HOME = (os.environ.get("XDG_CONFIG_HOME") or "").strip() or str(Path.home() / ".config")
CONFIG_FILE = Path(
    (os.environ.get("DECKVOX_CONFIG") or "").strip()
    or str(Path(_XDG_CONFIG_HOME) / "deckvox" / "config.toml")
)


def _load_server_config(path: Path) -> dict[str, object]:
    if tomllib is None or not path.is_file():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        section = data.get("server", {})
        return section if isinstance(section, dict) else {}
    except Exception as exc:
        logger.warning("Failed to parse config %s: %s", path, exc)
        return {}


_CFG = _load_server_config(CONFIG_FILE)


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
    """Parse a finite float from env or TOML; warn and fall back to default on bad values.

    TOML strings holding numbers ("1.5") are coerced too, so quoted config values are not
    silently ignored while bad env values crash at import.
    """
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


MODELS_DIR = Path(_cfg_str("VOICE_MODELS_DIR", "models_dir", str(BASE_DIR / "models")))
ASR_DIR = MODELS_DIR / _cfg_str("VOICE_ASR_MODEL", "asr_model", "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25")
ENABLE_ASR = _cfg_bool("VOICE_ENABLE_ASR", "enable_asr", True)
LAZY_LOAD = _cfg_bool("VOICE_LAZY_LOAD", "lazy_load", True)
IDLE_UNLOAD_SECONDS = max(0.0, _cfg_float("VOICE_IDLE_UNLOAD_SECONDS", "idle_unload_seconds", 90.0))
GAME_AUTO_UNLOAD = _cfg_bool("VOICE_GAME_AUTO_UNLOAD", "game_auto_unload", True)
GAME_UNLOAD_GRACE_SECONDS = max(0.0, _cfg_float("VOICE_GAME_UNLOAD_GRACE_SECONDS", "game_unload_grace_seconds", 5.0))
NUM_THREADS = max(1, _cfg_int("VOICE_NUM_THREADS", "num_threads", 4))
MAX_UPLOAD_BYTES = max(1024 * 1024, int(_cfg_float("VOICE_MAX_UPLOAD_MB", "max_upload_mb", 25.0) * 1024 * 1024))
FFMPEG_TIMEOUT_SEC = max(1.0, _cfg_float("VOICE_FFMPEG_TIMEOUT", "ffmpeg_timeout", 30.0))
HOTWORDS = _cfg_str("VOICE_HOTWORDS", "hotwords", "")
DEFAULT_LANGUAGE = _cfg_str("VOICE_LANGUAGE", "language", "").strip()
# Decoded-audio bound: a few-MB FLAC/Opus upload can otherwise expand to gigabytes of f32 PCM.
MAX_AUDIO_SECONDS = max(1.0, _cfg_float("VOICE_MAX_AUDIO_SECONDS", "max_audio_seconds", 1800.0))
MAX_AUDIO_SAMPLES = int(MAX_AUDIO_SECONDS * 16000)
HOST_CONFIG = _cfg_str("VOICE_HOST", "host", "127.0.0.1")
if HOST_CONFIG.startswith("[") and HOST_CONFIG.endswith("]"):
    HOST_CONFIG = HOST_CONFIG[1:-1]  # normalize bracketed IPv6 once for bind + guards
API_TOKEN = _cfg_str("VOICE_API_TOKEN", "api_token", "")
# Multipart overhead allowance (boundaries, filenames, other fields) on top of the file cap.
BODY_LIMIT_OVERHEAD_BYTES = 1024 * 1024
MAX_BODY_BYTES = MAX_UPLOAD_BYTES + BODY_LIMIT_OVERHEAD_BYTES

SUPPORTED_TRANSCRIPTION_FORMATS = {"json", "text", "verbose_json"}

_ASR_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]+\|>")


def _clean_asr_text(raw: str) -> str:
    """Strip leaked Qwen3-ASR special tags (e.g. '<asr_text>', '<|...|>')."""
    text = raw.strip()
    if "<asr_text>" in text:
        text = text.rsplit("<asr_text>", 1)[-1]
    text = text.replace("</asr_text>", "")
    text = _ASR_SPECIAL_TOKEN_RE.sub("", text)
    return text.strip()


_LIBC = None
try:
    _LIBC = ctypes.CDLL("libc.so.6")
    _LIBC.malloc_trim.argtypes = [ctypes.c_size_t]
    _LIBC.malloc_trim.restype = ctypes.c_int
except Exception:
    _LIBC = None


def _trim_malloc_only() -> None:
    """Return freed C/ONNX heap pages to Linux without forcing full Python GC."""
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass

asr_engine: sherpa_onnx.OfflineRecognizer | None = None
asr_loading: bool = False
asr_last_used: float = 0.0
asr_last_load_sec: float | None = None
asr_lock = asyncio.Lock()


def _load_asr() -> sherpa_onnx.OfflineRecognizer:
    if not ASR_DIR.is_dir():
        raise FileNotFoundError(
            f"ASR model directory not found: {ASR_DIR}. Run scripts/setup.sh to download models."
        )
    return sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
        conv_frontend=str(ASR_DIR / "conv_frontend.onnx"),
        encoder=str(ASR_DIR / "encoder.int8.onnx"),
        decoder=str(ASR_DIR / "decoder.int8.onnx"),
        tokenizer=str(ASR_DIR / "tokenizer"),
        num_threads=NUM_THREADS,
        provider="cpu",
        max_total_len=512,
        max_new_tokens=256,
        hotwords=HOTWORDS,
    )


def _release_memory_to_os() -> None:
    """Run Python GC and ask glibc to return freed ONNX heap pages to Linux."""
    gc.collect()
    _trim_malloc_only()


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _current_rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    return _peak_rss_mb()


async def _await_thread(func) -> object:
    """Await a worker thread shielded from cancellation.

    On cancellation the worker keeps running detached; the raised CancelledError carries
    the worker task as ``_detached_task`` so the lock holder can defer releasing asr_lock
    (and clearing asr_loading) until the thread actually finishes. Without this, a client
    disconnect mid-load/decode would let a second request start a concurrent load/decode.
    """
    task = asyncio.ensure_future(asyncio.to_thread(func))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError as exc:
        exc._detached_task = task  # type: ignore[attr-defined]
        raise


def _release_lock_on_done(task: asyncio.Task | None) -> None:
    def _release(_done: asyncio.Task) -> None:
        if not _done.cancelled():
            done_exc = _done.exception()
            if done_exc is not None:
                logger.warning("Detached ASR operation failed in background: %r", done_exc)
        if asr_lock.locked():
            asr_lock.release()

    if task is not None:
        task.add_done_callback(_release)
    elif asr_lock.locked():
        asr_lock.release()


async def _load_asr_locked() -> tuple[sherpa_onnx.OfflineRecognizer, bool]:
    """Ensure ASR engine is loaded; caller must hold asr_lock."""
    global asr_engine, asr_loading, asr_last_used, asr_last_load_sec
    if not ENABLE_ASR:
        raise HTTPException(status_code=503, detail="ASR engine is disabled")
    if asr_engine is not None:
        asr_last_used = time.monotonic()
        return asr_engine, True

    asr_loading = True
    detached = False
    try:
        t0 = time.perf_counter()
        loaded = await _await_thread(_load_asr)
        asr_engine = loaded  # type: ignore[assignment]
        asr_last_load_sec = round(time.perf_counter() - t0, 3)
        asr_last_used = time.monotonic()
        logger.info(
            "Hot-loaded ASR=%s in %.2fs | threads=%d | rss=%.1f MB",
            ASR_DIR.name,
            asr_last_load_sec,
            NUM_THREADS,
            _current_rss_mb(),
        )
        return loaded, False  # type: ignore[return-value]
    except asyncio.CancelledError as exc:
        detached = True
        task = getattr(exc, "_detached_task", None)

        def _finish(_done: asyncio.Task) -> None:
            global asr_engine, asr_loading, asr_last_used, asr_last_load_sec
            try:
                if _done.cancelled():
                    return
                done_exc = _done.exception()
                if done_exc is not None:
                    logger.warning("Detached ASR load failed in background: %r", done_exc)
                    return
                if asr_engine is None:
                    # Keep the finished engine instead of discarding a completed load
                    # (the next request would otherwise pay a second full load).
                    asr_engine = _done.result()
                    asr_last_load_sec = round(time.perf_counter() - t0, 3)
                    asr_last_used = time.monotonic()
            except Exception:
                logger.warning("Detached ASR load failed in background", exc_info=True)
            finally:
                asr_loading = False

        if task is not None:
            task.add_done_callback(_finish)
        else:
            asr_loading = False
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("ASR model load failed")
        raise HTTPException(status_code=503, detail="ASR model failed to load; see server logs") from exc
    finally:
        if not detached:
            asr_loading = False


async def _unload_asr_locked(reason: str) -> bool:
    """Unload ASR engine and release OS memory; caller must hold asr_lock."""
    global asr_engine
    if asr_engine is None:
        return False
    if reason == "idle" and IDLE_UNLOAD_SECONDS > 0:
        if (time.monotonic() - asr_last_used) < IDLE_UNLOAD_SECONDS:
            return False

    before_mb = _current_rss_mb()
    old = asr_engine
    asr_engine = None
    del old
    await asyncio.to_thread(_release_memory_to_os)
    after_mb = _current_rss_mb()
    logger.info("Unloaded ASR (%s) | rss %.1f MB -> %.1f MB", reason, before_mb, after_mb)
    return True


def _detect_running_game(proc_root: Path = Path("/proc")) -> str | None:
    """Detect active Steam / Proton / Wine games via /proc (only called while ASR is loaded)."""
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return None
    for name in entries:
        if not name.isdigit():
            continue
        try:
            raw = (proc_root / name / "cmdline").read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        if b"SteamLaunch" in raw and b"AppId=" in raw:
            for part in raw.split(b"\x00"):
                if part.startswith(b"AppId="):
                    return f"steam:{part.decode(errors='ignore')}"
            return "steam:game"
        if b"wine64-preloader" in raw or b"wine-preloader" in raw:
            return "proton/wine"
    return None


async def _idle_reaper_loop(stop_event: asyncio.Event) -> None:
    while not stop_event.is_set():
        poll = min(10.0, max(1.0, IDLE_UNLOAD_SECONDS / 4.0)) if IDLE_UNLOAD_SECONDS > 0 else 10.0
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=poll)
            break
        except (TimeoutError, asyncio.TimeoutError):
            pass

        if asr_engine is None:
            continue
        idle_for = time.monotonic() - asr_last_used
        if IDLE_UNLOAD_SECONDS > 0 and idle_for >= IDLE_UNLOAD_SECONDS:
            async with asr_lock:
                await _unload_asr_locked("idle")
        elif GAME_AUTO_UNLOAD and idle_for >= GAME_UNLOAD_GRACE_SECONDS:
            game = await asyncio.to_thread(_detect_running_game)
            if game:
                async with asr_lock:
                    if asr_engine is not None and (time.monotonic() - asr_last_used) >= GAME_UNLOAD_GRACE_SECONDS:
                        await _unload_asr_locked(f"game:{game}")


def _feed_ffmpeg_stdin(proc: subprocess.Popen, raw_bytes: bytes) -> None:
    try:
        assert proc.stdin is not None
        proc.stdin.write(raw_bytes)
        proc.stdin.close()
    except (BrokenPipeError, OSError, ValueError):
        pass


def _audio_too_long_detail() -> str:
    return f"Audio exceeds the maximum decoded duration ({MAX_AUDIO_SECONDS:.0f}s)."


def _decode_to_16k_mono_float32(raw_bytes: bytes, filename: str = "") -> tuple[np.ndarray, int]:
    """Read WAV/FLAC directly if 16 kHz mono, otherwise convert cleanly via ffmpeg.

    The client filename is deliberately ignored: audio is fed to ffmpeg over a pipe
    (``-protocol_whitelist pipe``) so a crafted playlist upload (e.g. an .m3u8 referencing
    ``file:///…`` segments) cannot make ffmpeg read arbitrary local media files.
    Decoded duration is capped in both the soundfile and ffmpeg paths so a small
    compressed upload cannot expand into gigabytes of float32 PCM.
    """
    max_bytes = MAX_AUDIO_SAMPLES * 4
    try:
        info = sf.info(io.BytesIO(raw_bytes))
        if info.samplerate and info.frames and info.frames / float(info.samplerate) > MAX_AUDIO_SECONDS:
            raise HTTPException(status_code=413, detail=_audio_too_long_detail())
        if info.samplerate == 16000:
            samples, _sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
            if samples.ndim > 1:
                samples = samples.mean(axis=1)
            if len(samples) > MAX_AUDIO_SAMPLES:
                raise HTTPException(status_code=413, detail=_audio_too_long_detail())
            return np.ascontiguousarray(samples, dtype=np.float32), 16000
    except HTTPException:
        raise
    except Exception:
        pass

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise HTTPException(
            status_code=503,
            detail="Audio requires resampling/decoding, but 'ffmpeg' is not installed on PATH.",
        )

    def _run_ffmpeg_capped() -> tuple[int, bytes, bytes]:
        """Feed input over stdin; stream stdout and kill past the decoded-size cap.

        Returns (returncode, stdout, stderr). Raises HTTPException 413/408 directly.
        Stderr goes to a temp file so a chatty ffmpeg cannot deadlock on a full pipe.
        """
        with tempfile.TemporaryFile() as err_file:
            proc = subprocess.Popen(
                [
                    ffmpeg_bin,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-protocol_whitelist",
                    "pipe",
                    "-i",
                    "pipe:0",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "f32le",
                    "pipe:1",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err_file,
            )
            writer = threading.Thread(
                target=lambda: _feed_ffmpeg_stdin(proc, raw_bytes),
                daemon=True,
            )
            writer.start()
            out = bytearray()
            deadline = time.monotonic() + FFMPEG_TIMEOUT_SEC
            try:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        proc.kill()
                        raise HTTPException(status_code=408, detail="ffmpeg audio decoding timed out")
                    fd = proc.stdout.fileno()  # type: ignore[union-attr]
                    poller = select.poll()
                    poller.register(fd, select.POLLIN)
                    ready = poller.poll(int(min(remaining, 0.5) * 1000))
                    if not ready:
                        if proc.poll() is not None:
                            break
                        continue
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        break
                    out.extend(chunk)
                    if len(out) > max_bytes:
                        proc.kill()
                        proc.wait(timeout=5)
                        raise HTTPException(status_code=413, detail=_audio_too_long_detail())
                proc.wait(timeout=max(0.1, deadline - time.monotonic()))
            except HTTPException:
                raise
            except subprocess.TimeoutExpired as exc:
                proc.kill()
                raise HTTPException(status_code=408, detail="ffmpeg audio decoding timed out") from exc
            finally:
                writer.join(timeout=1.0)
                if proc.poll() is None:
                    proc.kill()
                    with contextlib.suppress(Exception):
                        proc.wait(timeout=2.0)
            err_file.seek(0)
            return proc.returncode or 0, bytes(out), err_file.read()

    returncode, stdout_data, stderr_data = _run_ffmpeg_capped()
    if returncode != 0 or not stdout_data:
        err = (stderr_data or b"").decode(errors="ignore").strip()
        if err:
            logger.warning("ffmpeg decode failed: %s", err[:500])
        raise HTTPException(status_code=400, detail="Audio decoding failed; unsupported or corrupt audio.")
    stdout_data = stdout_data[: len(stdout_data) - (len(stdout_data) % 4)]
    samples = np.frombuffer(stdout_data, dtype=np.float32)
    return np.ascontiguousarray(samples, dtype=np.float32), 16000


async def _read_bounded_upload(upload: UploadFile) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Audio upload exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
            )
        chunks.append(chunk)
    return b"".join(chunks)


async def _read_bounded_body(request: Request) -> bytes:
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"PCM payload exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _is_loopback_host(host: str) -> bool:
    h = (host or "").strip().lower()
    if h in ("localhost", "::1", "[::1]"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not _is_loopback_host(HOST_CONFIG) and not API_TOKEN:
        raise RuntimeError(
            f"Refusing to bind non-loopback host {HOST_CONFIG!r} without VOICE_API_TOKEN set; "
            "the ASR endpoints are unauthenticated by default."
        )
    stop_event = asyncio.Event()
    if ENABLE_ASR and not LAZY_LOAD:
        await asr_lock.acquire()
        try:
            await _load_asr_locked()
        except HTTPException as exc:
            # Fail soft into lazy mode: /health must keep serving so operators can diagnose,
            # instead of the process dying on startup with a stray HTTPException.
            logger.error("Eager ASR load failed (%s); continuing unloaded (lazy) — %s", exc.status_code, exc.detail)
            asr_lock.release()
        except asyncio.CancelledError as exc:
            _release_lock_on_done(getattr(exc, "_detached_task", None))
            raise
        else:
            asr_lock.release()
    else:
        logger.info(
            "Ready in low-RAM lazy mode | asr=%s | idle_unload=%.0fs | threads=%d | rss=%.1f MB",
            ASR_DIR.name if ENABLE_ASR else "disabled",
            IDLE_UNLOAD_SECONDS,
            NUM_THREADS,
            _current_rss_mb(),
        )

    reaper_task = asyncio.create_task(_idle_reaper_loop(stop_event))
    try:
        yield
    finally:
        stop_event.set()
        reaper_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await reaper_task
        async with asr_lock:
            await _unload_asr_locked("shutdown")


def _safe_hostname(urlish: str) -> str:
    try:
        return (urlparse(urlish).hostname or "").lower()
    except ValueError:
        return ""


def _openai_error(status_code: int, message: str, headers: dict | None = None) -> JSONResponse:
    types = {
        401: "authentication_error",
        403: "permission_error",
        404: "not_found_error",
        429: "rate_limit_error",
    }
    err_type = types.get(status_code, "api_error" if status_code >= 500 else "invalid_request_error")
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": str(message), "type": err_type, "code": status_code}},
        headers=headers or {},
    )


class _BodyTooLarge(Exception):
    pass


class _GuardMiddleware:
    """Pure-ASGI guard running before routing/form parsing:

    - rejects request bodies larger than MAX_BODY_BYTES (Content-Length pre-check plus
      streamed byte counting) so Starlette never spools an unbounded multipart upload
      to disk before the handler's own limit can fire;
    - validates the Host header (loopback / configured host / ASGI test hosts only) and
      rejects browser cross-origin POSTs (foreign Origin) — simple cross-origin form
      POSTs to a loopback server otherwise execute load/unload/transcribe silently;
    - when VOICE_API_TOKEN is set, requires it as a Bearer token on all but /health.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def tracking_send(message) -> None:
            nonlocal started
            if message.get("type") == "http.response.start":
                started = True
            await send(message)

        try:
            await self._guarded(scope, receive, tracking_send)
        except _BodyTooLarge:
            if started:
                raise
            resp = _openai_error(413, f"Request body exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")
            await resp(scope, receive, send)
        except Exception:
            if started:
                # Response already began (e.g. client disconnect mid-body): a second
                # http.response.start would itself raise. Suppress like ServerErrorMiddleware.
                logger.warning("Guard middleware error after response started; suppressing", exc_info=True)
                return
            logger.exception("Guard middleware error")
            resp = _openai_error(500, "Internal server error")
            await resp(scope, receive, send)

    async def _guarded(self, scope, receive, send) -> None:
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        method = scope.get("method", "GET")

        host = headers.get("host", "")
        hostname = _safe_hostname(f"//{host}")
        bind_host = HOST_CONFIG.strip().lower().strip("[]")
        wildcard_bind = bind_host in ("0.0.0.0", "::", "")
        allowed_hosts: set[str] = set()
        if _is_loopback_host(HOST_CONFIG):
            # ASGI test transports (httpx.ASGITransport) use these synthetic hosts;
            # they are only honored in the default loopback configuration.
            allowed_hosts.update({"testserver", "test"})
        elif not wildcard_bind:
            allowed_hosts.add(bind_host)
        if not hostname:
            resp = _openai_error(403, "Missing Host header")
            await resp(scope, receive, send)
            return
        if not wildcard_bind and not (_is_loopback_host(hostname) or hostname in allowed_hosts):
            resp = _openai_error(403, f"Host {hostname!r} is not allowed")
            await resp(scope, receive, send)
            return
        # Wildcard bind (token-protected LAN mode): any Host is accepted; the token is the gate.

        origin = headers.get("origin", "")
        if origin:
            origin_host = _safe_hostname(origin)
            if not (_is_loopback_host(origin_host) or origin_host in allowed_hosts or wildcard_bind):
                resp = _openai_error(403, "Cross-origin requests are not allowed")
                await resp(scope, receive, send)
                return

        if API_TOKEN:
            auth = headers.get("authorization", "")
            provided = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            # Compare as bytes: str compare_digest raises TypeError on non-ASCII input.
            provided_b = provided.encode("latin-1", errors="ignore")
            token_b = API_TOKEN.encode("utf-8", errors="ignore")
            if not provided_b or not secrets.compare_digest(provided_b, token_b):
                resp = _openai_error(401, "Missing or invalid API token")
                await resp(scope, receive, send)
                return

        content_length = headers.get("content-length", "").strip()
        has_cl = content_length.isascii() and content_length.isdigit() and len(content_length) <= 18
        if has_cl and int(content_length) > MAX_BODY_BYTES:
            resp = _openai_error(413, f"Request body exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")
            await resp(scope, receive, send)
            return

        # Chunked POST (no Content-Length): bounded pre-read so the 413 decision is ours,
        # not Starlette's form-parser error conversion. Applies to every POST path (not
        # just ones whose handler reads the body). Legit clients send a Content-Length,
        # so this stays off the hot path; the buffer is cap-bounded and replayed.
        if method == "POST" and not has_cl:
            body = bytearray()
            complete = False
            while True:
                message = await receive()
                if message.get("type") != "http.request":
                    break
                body.extend(message.get("body", b""))
                if len(body) > MAX_BODY_BYTES:
                    raise _BodyTooLarge()
                if not message.get("more_body", False):
                    complete = True
                    break
            if not complete:
                # Client disconnected mid-body: never execute a handler on truncated input.
                return
            replayed = False

            async def replay_receive():
                nonlocal replayed
                if not replayed:
                    replayed = True
                    return {"type": "http.request", "body": bytes(body), "more_body": False}
                return {"type": "http.disconnect"}

            await self.app(scope, replay_receive, send)
            return

        seen = 0

        async def counting_receive():
            nonlocal seen
            message = await receive()
            if message.get("type") == "http.request":
                seen += len(message.get("body", b""))
                if seen > MAX_BODY_BYTES:
                    raise _BodyTooLarge()
            return message

        await self.app(scope, counting_receive, send)

app = FastAPI(title="Deckvox Local ASR Server", version=__version__, lifespan=lifespan)
app.add_middleware(_GuardMiddleware)


@app.exception_handler(StarletteHTTPException)
async def _http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    # Registered for the starlette class so routing errors (405 etc.) raised by the
    # router also get the envelope (and their Allow header forwarded).
    return _openai_error(exc.status_code, str(exc.detail), headers=getattr(exc, "headers", None))


@app.exception_handler(Exception)
async def _unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled server error: %s", exc)
    return _openai_error(500, "Internal server error")


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    return _openai_error(422, f"Request validation failed: {exc.errors()}")


@app.exception_handler(404)
async def _not_found_handler(_request: Request, _exc: HTTPException) -> JSONResponse:
    return _openai_error(404, "Not found")


@app.get("/health")
async def health():
    idle_sec = round(max(0.0, time.monotonic() - asr_last_used), 1) if asr_engine is not None else None
    return {
        "status": "ok",
        "version": __version__,
        "asr_enabled": ENABLE_ASR,
        "asr_loaded": asr_engine is not None,
        "asr_loading": asr_loading,
        "asr_model": ASR_DIR.name if ENABLE_ASR else None,
        "lazy_load": LAZY_LOAD,
        "idle_unload_seconds": IDLE_UNLOAD_SECONDS,
        "game_auto_unload": GAME_AUTO_UNLOAD,
        "idle_seconds": idle_sec,
        "last_load_seconds": asr_last_load_sec,
        "num_threads": NUM_THREADS,
        "language": DEFAULT_LANGUAGE or None,
        "current_rss_mb": _current_rss_mb(),
        "peak_rss_mb": _peak_rss_mb(),
    }


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{"id": ASR_DIR.name, "object": "model", "created": 0, "owned_by": "deckvox"}],
    }


@app.post("/v1/models/load")
async def load_models():
    """Hot-load the ASR model into RAM (or refresh its idle timer if already loaded)."""
    await asr_lock.acquire()
    try:
        _, already_loaded = await _load_asr_locked()
    except asyncio.CancelledError as exc:
        _release_lock_on_done(getattr(exc, "_detached_task", None))
        raise
    except BaseException:
        asr_lock.release()
        raise
    asr_lock.release()
    return {
        "status": "ready",
        "loaded": True,
        "already_loaded": already_loaded,
        "asr_model": ASR_DIR.name,
        "load_seconds": 0.0 if already_loaded else asr_last_load_sec,
        "current_rss_mb": _current_rss_mb(),
    }


@app.post("/v1/models/unload")
async def unload_models():
    """Unload the ASR model and release RAM back to the operating system immediately."""
    async with asr_lock:
        unloaded = await _unload_asr_locked("manual")
    return {
        "status": "unloaded",
        "loaded": False,
        "unloaded": unloaded,
        "current_rss_mb": _current_rss_mb(),
    }


async def _transcribe_samples(
    samples: np.ndarray,
    sr: int,
    model_name: str,
    response_format: str,
    language: str = "",
):
    global asr_last_used
    if not ENABLE_ASR:
        raise HTTPException(status_code=503, detail="ASR engine is disabled")
    if response_format not in SUPPORTED_TRANSCRIPTION_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported response_format {response_format!r}; supported: {sorted(SUPPORTED_TRANSCRIPTION_FORMATS)}",
        )
    if samples.size == 0:
        if response_format == "text":
            return Response(content="", media_type="text/plain")
        if response_format == "verbose_json":
            return {
                "task": "transcribe",
                "language": (language or DEFAULT_LANGUAGE).strip() or "en",
                "duration": 0.0,
                "text": "",
                "words": [],
                "segments": [],
            }
        return {"text": "", "model": model_name, "audio_seconds": 0.0, "latency_ms": 0.0, "rtf": 0.0}

    if len(samples) > MAX_AUDIO_SAMPLES * (sr // 16000 if sr >= 16000 else 1):
        raise HTTPException(status_code=413, detail=_audio_too_long_detail())
    # Non-finite / out-of-range samples (e.g. crafted float WAV) must not reach the engine unchecked.
    if not np.isfinite(samples).all():
        samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    if samples.size and float(np.max(np.abs(samples))) > 1.0:
        samples = np.clip(samples, -1.0, 1.0)

    audio_dur = len(samples) / float(sr) if sr else 0.0
    eff_language = (language or DEFAULT_LANGUAGE).strip()

    await asr_lock.acquire()
    lock_deferred = False
    try:
        engine, _ = await _load_asr_locked()

        def _run_asr() -> str:
            stream = engine.create_stream()
            if eff_language and hasattr(stream, "set_option"):
                stream.set_option("language", eff_language)
            stream.accept_waveform(sr, samples)
            engine.decode_stream(stream)
            text = _clean_asr_text(stream.result.text)
            del stream
            return text

        t0 = time.perf_counter()
        try:
            text = await _await_thread(_run_asr)
        except asyncio.CancelledError as exc:
            asr_last_used = time.monotonic()
            lock_deferred = True
            _release_lock_on_done(getattr(exc, "_detached_task", None))
            raise
        except Exception as exc:
            asr_last_used = time.monotonic()
            logger.exception("ASR decode failed")
            raise HTTPException(status_code=503, detail="ASR engine failed to decode audio; see server logs") from exc
        finally:
            asr_last_used = time.monotonic()
        elapsed = time.perf_counter() - t0
    except asyncio.CancelledError as exc:
        # Cancellation during _load_asr_locked (inner decode already deferred its own release):
        # defer the lock release to the detached load task so serialization is preserved.
        if not lock_deferred:
            _release_lock_on_done(getattr(exc, "_detached_task", None))
        raise
    except BaseException:
        if asr_lock.locked():
            asr_lock.release()
        raise
    else:
        asr_lock.release()

    rtf = round(elapsed / audio_dur, 3) if audio_dur > 0 else 0.0
    if response_format == "text":
        return Response(content=text, media_type="text/plain")
    if response_format == "verbose_json":
        return {
            "task": "transcribe",
            "language": eff_language or "en",
            "duration": round(audio_dur, 3),
            "text": text,
            "words": [],
            "segments": [],
        }
    return {
        "text": text,
        "model": model_name,
        "audio_seconds": round(audio_dur, 3),
        "latency_ms": round(elapsed * 1000.0, 1),
        "rtf": rtf,
    }


@app.post("/v1/audio/transcriptions")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form(default="qwen3-asr-0.6b-int8"),
    response_format: str = Form(default="json"),
    language: str = Form(default=""),
):
    if not ENABLE_ASR:
        raise HTTPException(status_code=503, detail="ASR engine is disabled")
    # Validate format before touching the upload so invalid-format requests fail fast (no wasted decode).
    if response_format not in SUPPORTED_TRANSCRIPTION_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported response_format {response_format!r}; supported: {sorted(SUPPORTED_TRANSCRIPTION_FORMATS)}",
        )
    raw = await _read_bounded_upload(file)
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio upload")

    samples, sr = await asyncio.to_thread(_decode_to_16k_mono_float32, raw, file.filename or "audio.wav")
    return await _transcribe_samples(samples, sr, model, response_format, language=language)


@app.post("/v1/audio/transcriptions/pcm16")
async def transcribe_pcm16(request: Request, language: str = "", response_format: str = "json"):
    """Low-overhead raw 16 kHz mono s16le PCM endpoint for continuous local dictation."""
    if not ENABLE_ASR:
        raise HTTPException(status_code=503, detail="ASR engine is disabled")
    if response_format not in SUPPORTED_TRANSCRIPTION_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported response_format {response_format!r}; supported: {sorted(SUPPORTED_TRANSCRIPTION_FORMATS)}",
        )
    raw = await _read_bounded_body(request)
    if len(raw) < 2:
        raise HTTPException(status_code=400, detail="Empty PCM payload")

    usable = raw[: len(raw) - (len(raw) % 2)]
    samples = np.frombuffer(usable, dtype="<i2").astype(np.float32) / 32768.0
    return await _transcribe_samples(samples, 16000, ASR_DIR.name, response_format, language=language)


def main() -> None:
    host = HOST_CONFIG
    if not _is_loopback_host(host) and not API_TOKEN:
        raise SystemExit(
            f"Refusing to bind non-loopback host {host!r} without VOICE_API_TOKEN set; "
            "the ASR endpoints are unauthenticated by default."
        )
    port = _cfg_int("VOICE_PORT", "port", 8765)
    uvicorn.run("voice_server:app", host=host, port=port)


if __name__ == "__main__":
    main()
