from __future__ import annotations

import base64
import binascii
import ipaddress
import math
import os
import socket
import stat
import subprocess
import tempfile
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from stt_engines import ENGINES, build_engine, catalog
from stt_engines.base import PastTheEnd, Transcript, WindowTranscript
from stt_engines.media import audio_duration_s, measured_audio_s, measured_length
from stt_engines.pool import EnginePool


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Check the settings and load the engines of STT_PRELOAD. A failure stops the start:
    a worker that cannot load its model should not look healthy until the first request."""
    # a typo in a setting must not wait for the first request
    _max_audio_s()
    _max_call_s()
    if (root := _audio_root()) and not os.path.isdir(root):
        raise ValueError("STT_AUDIO_ROOT is not a folder")
    for spec in os.getenv("STT_PRELOAD", "").split(","):
        if spec.strip():
            _pool(_spec(spec.strip()))
    yield


app = FastAPI(title="stt model worker", lifespan=_lifespan)

_MAX_INLINE_AUDIO_BYTES = 32 << 20  # matches go-stt's request cap
# The memory of a window call grows with the window: about 8 MB for two minutes of sound.
_MAX_WINDOW_S = 600

# Engines are cached by spec so a model loads once and is reused across requests.
_cache: dict[str, EnginePool] = {}
# One lock for loading and inference: local models share one GPU, and MLX is not
# safe to drive from several threads at once. Concurrent requests wait here.
_model_lock = threading.Lock()
# Pooled engines (STTEngine.pooled) run side by side and stay out of _model_lock; this
# lock only keeps two requests from loading the same pool twice.
_pool_load_lock = threading.Lock()


def _spec(engine: str, model: str | None = None) -> str:
    """The cache key: one per model, however the request names it. The model can also come
    inside the engine string ("tinyasr:en-ru-uk", as go-stt sends it), and the default model
    needs no name. A second key would load a second pool and double the instances."""
    key, _sep, inline = engine.partition(":")
    if inline and model and inline != model:
        raise ValueError(f"two different models in one request: {inline!r} and {model!r}")
    model = inline or model
    cls = ENGINES.get(key)
    if not model or (cls and model == cls.default_model):
        return key
    return f"{key}:{model}"


def _pool(spec: str) -> EnginePool:
    pool = _cache.get(spec)
    if pool is not None:
        return pool
    cls = ENGINES.get(spec.partition(":")[0])
    pooled = cls is not None and cls.pooled
    with _pool_load_lock if pooled else _model_lock:
        pool = _cache.get(spec)  # double-checked: don't load the same model twice concurrently
        if pool is None:
            size = cls.pool_size() if cls and pooled else 1
            engines = [build_engine(spec) for _ in range(size)]
            pool = _cache[spec] = EnginePool(engines, guard=None if pooled else _model_lock)
        return pool


def _max_audio_s() -> float | None:
    """STT_MAX_AUDIO_SECONDS, the longest recording; None means no cap."""
    return _seconds("STT_MAX_AUDIO_SECONDS")


def _max_call_s() -> float | None:
    """The longest recording a call without a window takes: it is held in memory at once."""
    caps = [cap for cap in (_seconds("STT_MAX_CALL_SECONDS"), _max_audio_s()) if cap is not None]
    return min(caps, default=None)


def _seconds(name: str) -> float | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a positive number, got {raw!r}")
    return value


def _audio_root() -> str:
    """STT_AUDIO_ROOT: the only folder audio_path may point into; empty means anywhere."""
    return os.getenv("STT_AUDIO_ROOT", "").strip()


class TranscribeRequest(BaseModel):
    engine: str = "mock"
    model: str | None = None
    language: str | None = None
    audio_path: str | None = None
    audio_url: str | None = None
    audio_base64: str | None = None
    # A window of the recording in audio_path, in seconds of its decoded sound: both or none.
    offset_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    duration_s: float | None = Field(default=None, gt=0, le=_MAX_WINDOW_S)
    seek: bool = True  # what /length answered; false reads the file from its start


class LengthRequest(BaseModel):
    audio_path: str


class LengthResponse(BaseModel):
    duration_s: float
    seek: bool


class SegmentOut(BaseModel):
    start: float
    end: float
    text: str
    speaker: str | None = None


class TranscribeResponse(BaseModel):
    text: str
    engine: str
    model: str
    latency_ms: int
    detected_language: str | None = None
    audio_duration_s: float | None = None
    cost_usd: float | None = None
    segments: list[SegmentOut] = []


class WordOut(BaseModel):
    start: float
    end: float
    text: str


class WindowResponse(TranscribeResponse):
    """The answer to a window. audio_duration_s is the sound the window held; all times count
    from the start of the recording."""

    offset_s: float
    duration_s: float
    end_of_audio: bool
    words: list[WordOut]


# async on purpose: sync routes share a thread pool with the transcriptions, and enough
# waiting requests would leave no thread to answer the health check
@app.get("/health")
async def health():
    pools = {key: {"instances": 0, "busy": 0} for key, cls in ENGINES.items() if cls.pooled}
    for spec, pool in list(_cache.items()):
        if pool.pooled:
            pools[spec] = {"instances": pool.instances, "busy": pool.busy}
    return {
        "status": "ok",
        "engines": list(ENGINES),
        "loaded": list(_cache),
        "pools": pools,
        "catalog": catalog(),
    }


@app.get("/version")
async def version():
    return {
        "commit": os.getenv("APP_VERSION") or "unknown",
        "build_time": os.getenv("BUILD_TIME") or "unknown",
    }


@app.post("/length", response_model=LengthResponse)
def length(req: LengthRequest):
    """The decoded length of a recording, without recognizing it."""
    audio = _local_file(req.audio_path)
    limit_s = _max_audio_s()
    try:
        length_s, seek = measured_length(audio, limit_s or _NO_CAP_S)
    except subprocess.SubprocessError as exc:
        raise _unreadable() from exc
    if limit_s is not None and length_s > limit_s:
        raise _too_long(limit_s)
    return LengthResponse(duration_s=length_s, seek=seek)


@app.post("/transcribe", response_model=TranscribeResponse | WindowResponse)
def transcribe(req: TranscribeRequest):
    window = _window(req)
    try:
        spec = _spec(req.engine, req.model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        pool = _pool(spec)
    except Exception as exc:  # missing dep, unknown key, model load failure
        raise HTTPException(status_code=400, detail=f"engine '{spec}' load failed: {exc}") from exc

    audio, is_temp = _resolve_audio(req)
    result: Transcript
    try:
        if window:
            duration_s = None
        else:
            _check_length(audio)
            duration_s = audio_duration_s(audio)
        with pool.lease() as engine:
            started = time.perf_counter()
            if window:
                result = engine.transcribe_window(audio, *window, req.language, req.seek)
            else:
                result = engine.transcribe(audio, req.language)
            latency_ms = int((time.perf_counter() - started) * 1000)
    except HTTPException:
        raise
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except PastTheEnd as exc:
        raise HTTPException(status_code=416, detail=str(exc)) from exc
    except Exception as exc:
        if window and isinstance(exc, subprocess.SubprocessError):
            raise _unreadable() from exc
        raise HTTPException(status_code=500, detail=f"transcription failed: {exc}") from exc
    finally:
        if is_temp:
            _cleanup(audio)

    answer = TranscribeResponse(
        text=result.text,
        engine=engine.key,
        model=engine.model,
        latency_ms=latency_ms,
        detected_language=result.language,
        audio_duration_s=duration_s,
        cost_usd=result.cost_usd,
        segments=[
            SegmentOut(start=s.start, end=s.end, text=s.text, speaker=s.speaker)
            for s in result.segments
        ],
    )
    if window is None:
        return answer
    assert isinstance(result, WindowTranscript)
    return WindowResponse(
        **{**dict(answer), "audio_duration_s": result.audio_s},
        offset_s=window[0],
        duration_s=window[1],
        end_of_audio=result.end_of_audio,
        words=[WordOut(start=w.start, end=w.end, text=w.text) for w in result.words],
    )


def _window(req: TranscribeRequest) -> tuple[float, float] | None:
    """The window of the request, checked against the cap; None for a whole recording."""
    if req.offset_s is None and req.duration_s is None:
        return None
    # Not a pydantic validator: its error would send the whole request back, audio included.
    if req.offset_s is None or req.duration_s is None:
        raise HTTPException(status_code=422, detail="offset_s and duration_s belong together")
    if not req.audio_path or req.audio_url or req.audio_base64:
        raise HTTPException(status_code=422, detail="a window needs audio_path and no other audio")
    limit_s = _max_audio_s()
    if limit_s is not None and req.offset_s + req.duration_s > limit_s + 0.001:
        raise _too_long(limit_s)
    return req.offset_s, req.duration_s


# measured_audio_s wants a number: a year of audio stands for "no cap"
_NO_CAP_S = 365 * 24 * 3600


def _too_long(limit_s: float) -> HTTPException:
    return HTTPException(status_code=413, detail=f"audio is longer than {limit_s:g} seconds")


def _unreadable() -> HTTPException:
    # no ffmpeg text: it can quote file metadata
    return HTTPException(status_code=400, detail="cannot read the audio")


def _check_length(audio: str) -> None:
    """Refuse audio over the cap of a call before it takes an engine."""
    limit_s = _max_call_s()
    if limit_s is None:
        return
    try:
        length_s = measured_audio_s(audio, limit_s)
    except subprocess.SubprocessError as exc:  # no ffmpeg text: it can quote file metadata
        raise HTTPException(status_code=400, detail="cannot measure the audio length") from exc
    if length_s > limit_s:
        raise _too_long(limit_s)


def _local_file(path: str) -> str:
    """The real path of a recording on this machine, inside STT_AUDIO_ROOT when that is set.
    The errors do not repeat the path."""
    root = _audio_root()
    try:
        real = os.path.realpath(path)
        if root and not real.startswith(os.path.join(os.path.realpath(root), "")):
            raise HTTPException(status_code=403, detail="audio_path is outside the audio folder")
        if not stat.S_ISREG(os.stat(real).st_mode):
            raise FileNotFoundError
        with open(real, "rb"):
            pass
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail="audio_path may not be read") from exc
    except (OSError, ValueError) as exc:  # ValueError: a zero byte in the path
        raise HTTPException(status_code=404, detail="audio_path does not exist") from exc
    return real


def _resolve_audio(req: TranscribeRequest) -> tuple[str, bool]:
    """Return (path, is_temp); is_temp paths are deleted after transcription."""
    if req.audio_path:
        # without a folder set, a whole recording keeps the errors of its engine
        if req.offset_s is not None or _audio_root():
            return _local_file(req.audio_path), False
        return req.audio_path, False
    if req.audio_url:
        scheme = urlparse(req.audio_url).scheme.lower()
        if scheme in ("http", "https"):
            return _download(req.audio_url), True
        # s3:// is handled in the eval (stt_eval.audio.resolve_audio), not here yet.
        raise HTTPException(status_code=400, detail=f"unsupported audio_url scheme: {scheme!r}")
    if req.audio_base64:
        return _write_inline_audio(req.audio_base64), True
    return "<no-audio>", False  # fine for the mock engine


def _write_inline_audio(encoded: str) -> str:
    # base64 is 4 chars per 3 bytes: refuse oversized input before decoding it
    if len(encoded) > (_MAX_INLINE_AUDIO_BYTES // 3 + 1) * 4:
        raise HTTPException(status_code=413, detail="audio_base64 is larger than 32 MiB")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"audio_base64 is not valid: {exc}") from exc
    # no extension on purpose: ffmpeg detects the container from the content
    fd, path = tempfile.mkstemp(suffix=".audio")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return path


def _cleanup(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _check_public_url(url: str) -> None:
    """Block SSRF: reject audio_url hosts that resolve to non-public addresses
    (loopback, private, link-local — e.g. cloud metadata at 169.254.169.254)."""
    parsed = urlparse(url)
    host = parsed.hostname
    if not host:
        raise HTTPException(status_code=400, detail="audio_url has no host")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port)
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"cannot resolve {host!r}: {exc}") from exc
    for info in infos:
        ip = ipaddress.ip_address(str(info[4][0]).split("%")[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise HTTPException(
                status_code=400,
                detail=f"audio_url host {host!r} resolves to a non-public address",
            )


def _download(url: str) -> str:
    import requests

    _check_public_url(url)
    suffix = os.path.splitext(urlparse(url).path)[1] or ".audio"
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        with requests.get(url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            with open(path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1 << 16):
                    f.write(chunk)
    except Exception:
        _cleanup(path)
        raise
    return path
