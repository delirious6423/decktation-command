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
import logging
import os
import re
import resource
import shutil
import subprocess
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

__version__ = "0.2.0"

logging.basicConfig(
    level=os.environ.get("VOICE_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("deckvox.server")

BASE_DIR = Path(__file__).resolve().parent
CONFIG_FILE = Path(
    os.environ.get(
        "DECKVOX_CONFIG",
        str(Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))) / "deckvox" / "config.toml"),
    )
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
    if env_key in os.environ:
        return os.environ[env_key]
    val = _CFG.get(toml_key)
    return str(val) if val is not None else default


def _cfg_bool(env_key: str, toml_key: str, default: bool) -> bool:
    if env_key in os.environ:
        return os.environ[env_key].strip().lower() not in ("0", "false", "no", "off", "")
    val = _CFG.get(toml_key)
    if isinstance(val, bool):
        return val
    return default


def _cfg_float(env_key: str, toml_key: str, default: float) -> float:
    if env_key in os.environ:
        return float(os.environ[env_key])
    val = _CFG.get(toml_key)
    return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else default


def _cfg_int(env_key: str, toml_key: str, default: int) -> int:
    if env_key in os.environ:
        return int(os.environ[env_key])
    val = _CFG.get(toml_key)
    return int(val) if isinstance(val, int) and not isinstance(val, bool) else default


MODELS_DIR = Path(_cfg_str("VOICE_MODELS_DIR", "models_dir", str(BASE_DIR / "models")))
ASR_DIR = MODELS_DIR / _cfg_str("VOICE_ASR_MODEL", "asr_model", "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25")
ENABLE_ASR = _cfg_bool("VOICE_ENABLE_ASR", "enable_asr", True)
LAZY_LOAD = _cfg_bool("VOICE_LAZY_LOAD", "lazy_load", True)
IDLE_UNLOAD_SECONDS = max(0.0, _cfg_float("VOICE_IDLE_UNLOAD_SECONDS", "idle_unload_seconds", 90.0))
GAME_AUTO_UNLOAD = _cfg_bool("VOICE_GAME_AUTO_UNLOAD", "game_auto_unload", True)
GAME_UNLOAD_GRACE_SECONDS = max(0.0, _cfg_float("VOICE_GAME_UNLOAD_GRACE_SECONDS", "game_unload_grace_seconds", 5.0))
NUM_THREADS = max(1, _cfg_int("VOICE_NUM_THREADS", "num_threads", 4))
MAX_UPLOAD_BYTES = int(_cfg_float("VOICE_MAX_UPLOAD_MB", "max_upload_mb", 25.0) * 1024 * 1024)
FFMPEG_TIMEOUT_SEC = _cfg_float("VOICE_FFMPEG_TIMEOUT", "ffmpeg_timeout", 30.0)
HOTWORDS = _cfg_str("VOICE_HOTWORDS", "hotwords", "")
DEFAULT_LANGUAGE = _cfg_str("VOICE_LANGUAGE", "language", "").strip()

SUPPORTED_TRANSCRIPTION_FORMATS = {"json", "text"}

_ASR_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]+\|>")


def _clean_asr_text(raw: str) -> str:
    """Strip leaked Qwen3-ASR special tags (e.g. '<asr_text>', '<|...|>')."""
    text = raw.strip()
    if "<asr_text>" in text:
        text = text.rsplit("<asr_text>", 1)[-1]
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


async def _load_asr_locked() -> tuple[sherpa_onnx.OfflineRecognizer, bool]:
    """Ensure ASR engine is loaded; caller must hold asr_lock."""
    global asr_engine, asr_loading, asr_last_used, asr_last_load_sec
    if not ENABLE_ASR:
        raise HTTPException(status_code=503, detail="ASR engine is disabled")
    if asr_engine is not None:
        asr_last_used = time.monotonic()
        return asr_engine, True

    asr_loading = True
    try:
        t0 = time.perf_counter()
        loaded = await asyncio.to_thread(_load_asr)
        asr_engine = loaded
        asr_last_load_sec = round(time.perf_counter() - t0, 3)
        asr_last_used = time.monotonic()
        logger.info(
            "Hot-loaded ASR=%s in %.2fs | threads=%d | rss=%.1f MB",
            ASR_DIR.name,
            asr_last_load_sec,
            NUM_THREADS,
            _current_rss_mb(),
        )
        return loaded, False
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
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


def _decode_to_16k_mono_float32(raw_bytes: bytes, filename: str) -> tuple[np.ndarray, int]:
    """Read WAV/FLAC directly if 16 kHz mono, otherwise convert cleanly via ffmpeg."""
    try:
        samples, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        if sr == 16000:
            return np.ascontiguousarray(samples, dtype=np.float32), 16000
    except Exception:
        pass

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise HTTPException(
            status_code=503,
            detail="Audio requires resampling/decoding, but 'ffmpeg' is not installed on PATH.",
        )

    suffix = Path(filename or "audio.bin").suffix or ".bin"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as src:
        src.write(raw_bytes)
        src.flush()
        try:
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    src.name,
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "f32le",
                    "pipe:1",
                ],
                capture_output=True,
                timeout=FFMPEG_TIMEOUT_SEC,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(status_code=408, detail="ffmpeg audio decoding timed out") from exc

        if proc.returncode != 0 or not proc.stdout:
            err = proc.stderr.decode(errors="ignore").strip()
            raise HTTPException(status_code=400, detail=f"Audio decoding failed via ffmpeg: {err}")
        samples = np.frombuffer(proc.stdout, dtype=np.float32)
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


@asynccontextmanager
async def lifespan(_app: FastAPI):
    stop_event = asyncio.Event()
    if ENABLE_ASR and not LAZY_LOAD:
        async with asr_lock:
            await _load_asr_locked()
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


app = FastAPI(title="Deckvox Local ASR Server", version=__version__, lifespan=lifespan)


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


@app.post("/v1/models/load")
async def load_models():
    """Hot-load the ASR model into RAM (or refresh its idle timer if already loaded)."""
    async with asr_lock:
        _, already_loaded = await _load_asr_locked()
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
        return {"text": "", "model": model_name, "audio_seconds": 0.0, "latency_ms": 0.0, "rtf": 0.0}

    audio_dur = len(samples) / float(sr) if sr else 0.0
    eff_language = (language or DEFAULT_LANGUAGE).strip()

    async with asr_lock:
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
            text = await asyncio.to_thread(_run_asr)
        finally:
            asr_last_used = time.monotonic()
        elapsed = time.perf_counter() - t0

    rtf = round(elapsed / audio_dur, 3) if audio_dur > 0 else 0.0
    if response_format == "text":
        return Response(content=text, media_type="text/plain")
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
    raw = await _read_bounded_upload(file)
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio upload")

    samples, sr = await asyncio.to_thread(_decode_to_16k_mono_float32, raw, file.filename or "audio.wav")
    return await _transcribe_samples(samples, sr, model, response_format, language=language)


@app.post("/v1/audio/transcriptions/pcm16")
async def transcribe_pcm16(request: Request, language: str = ""):
    """Low-overhead raw 16 kHz mono s16le PCM endpoint for continuous local dictation."""
    if not ENABLE_ASR:
        raise HTTPException(status_code=503, detail="ASR engine is disabled")
    raw = await _read_bounded_body(request)
    if len(raw) < 2:
        raise HTTPException(status_code=400, detail="Empty PCM payload")

    usable = raw[: len(raw) - (len(raw) % 2)]
    samples = np.frombuffer(usable, dtype="<i2").astype(np.float32) / 32768.0
    return await _transcribe_samples(samples, 16000, ASR_DIR.name, "json", language=language)


def main() -> None:
    host = _cfg_str("VOICE_HOST", "host", "127.0.0.1")
    port = _cfg_int("VOICE_PORT", "port", 8765)
    uvicorn.run("voice_server:app", host=host, port=port)


if __name__ == "__main__":
    main()
