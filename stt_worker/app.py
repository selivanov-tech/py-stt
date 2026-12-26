from __future__ import annotations

import base64
import binascii
import ipaddress
import math
import os
import socket
import subprocess
import tempfile
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from stt_engines import ENGINES, build_engine, catalog
from stt_engines.media import audio_duration_s, measured_audio_s
from stt_engines.pool import EnginePool


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Check the settings and load the engines of STT_PRELOAD. A failure stops the start:
    a worker that cannot load its model should not look healthy until the first request."""
    _max_audio_s()  # a typo in the cap must not wait for the first request
    for spec in os.getenv("STT_PRELOAD", "").split(","):
        if spec.strip():
            _pool(_spec(spec.strip()))
    yield


app = FastAPI(title="stt model worker", lifespan=_lifespan)

_MAX_INLINE_AUDIO_BYTES = 32 << 20  # matches go-stt's request cap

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
    """STT_MAX_AUDIO_SECONDS; None means no cap."""
    raw = os.getenv("STT_MAX_AUDIO_SECONDS", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"STT_MAX_AUDIO_SECONDS must be a positive number, got {raw!r}")
    return value


class TranscribeRequest(BaseModel):
    engine: str = "mock"
    model: str | None = None
    language: str | None = None
    audio_path: str | None = None
    audio_url: str | None = None
    audio_base64: str | None = None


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


@app.post("/transcribe", response_model=TranscribeResponse)
def transcribe(req: TranscribeRequest):
    try:
        spec = _spec(req.engine, req.model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        pool = _pool(spec)
    except Exception as exc:  # missing dep, unknown key, model load failure
        raise HTTPException(status_code=400, detail=f"engine '{spec}' load failed: {exc}") from exc

    audio, is_temp = _resolve_audio(req)
    try:
        _check_length(audio)
        duration_s = audio_duration_s(audio)
        with pool.lease() as engine:
            started = time.perf_counter()
            result = engine.transcribe(audio, req.language)
            latency_ms = int((time.perf_counter() - started) * 1000)
    except HTTPException:
        raise
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"transcription failed: {exc}") from exc
    finally:
        if is_temp:
            _cleanup(audio)

    return TranscribeResponse(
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


def _check_length(audio: str) -> None:
    """Refuse audio over STT_MAX_AUDIO_SECONDS before it takes an engine."""
    limit_s = _max_audio_s()
    if limit_s is None:
        return
    try:
        length_s = measured_audio_s(audio, limit_s)
    except subprocess.SubprocessError as exc:  # no ffmpeg text: it can quote file metadata
        raise HTTPException(status_code=400, detail="cannot measure the audio length") from exc
    if length_s > limit_s:
        raise HTTPException(status_code=413, detail=f"audio is longer than {limit_s:g} seconds")


def _resolve_audio(req: TranscribeRequest) -> tuple[str, bool]:
    """Return (path, is_temp); is_temp paths are deleted after transcription."""
    if req.audio_path:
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
