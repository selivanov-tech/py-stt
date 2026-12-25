from __future__ import annotations

import contextlib
import math
import os
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

# 16 kHz mono is what every speech model resamples to anyway, so re-encoding a
# call recording to it loses nothing the model would have used.
_UPLOAD_SAMPLE_RATE = 16000
_UPLOAD_BITRATE = "32k"

PCM_SAMPLE_RATE = 16000
_PCM_SAMPLE_BYTES = 4  # float32
_MEASURE_TIMEOUT_S = 600


def audio_duration_s(path: str) -> float | None:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return None
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        return round(float(out.stdout.strip()), 2)
    except (subprocess.SubprocessError, ValueError):
        return None


def pcm_command(path: str) -> list[str]:
    """ffmpeg: any audio or video → raw float32 PCM, PCM_SAMPLE_RATE mono, on stdout."""
    return [
        _ffmpeg(), "-v", "error", "-nostdin", "-i", path,
        "-ac", "1", "-ar", str(PCM_SAMPLE_RATE), "-f", "f32le", "-",
    ]  # fmt: skip


def measured_audio_s(path: str, stop_after_s: float) -> float:
    """Seconds of audio in the file: its decoded samples, counted. Not the header, which can
    be missing or wrong, and not the timestamps, which can jump. An engine that decodes
    with the same pcm_command gets exactly as many samples.

    Decoding stops one second past stop_after_s, so a very long file costs no more than
    one at the limit. Raises subprocess.SubprocessError when ffmpeg cannot decode it."""
    enough = int((stop_after_s + 1) * PCM_SAMPLE_RATE) * _PCM_SAMPLE_BYTES
    command = pcm_command(path)
    size = 0
    timed_out = threading.Event()
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        assert proc.stdout is not None

        def give_up() -> None:
            timed_out.set()
            proc.kill()

        timer = threading.Timer(_MEASURE_TIMEOUT_S, give_up)
        timer.start()
        try:
            while size < enough and (chunk := proc.stdout.read(min(1 << 16, enough - size))):
                size += len(chunk)
        finally:
            timer.cancel()
            if size >= enough:
                proc.kill()
    if timed_out.is_set():
        raise subprocess.TimeoutExpired(command, _MEASURE_TIMEOUT_S)
    if size < enough and proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, command)
    return size / _PCM_SAMPLE_BYTES / PCM_SAMPLE_RATE


@dataclass
class UploadPart:
    """One piece of audio small enough to POST, and where it starts in the original."""

    path: str
    offset_s: float


@contextlib.contextmanager
def upload_parts(path: str, max_bytes: int) -> Iterator[list[UploadPart]]:
    """Yield the audio as parts that each fit in max_bytes, deleting temporaries after.

    A file already under the limit is passed through untouched. Otherwise it is
    re-encoded to 16 kHz mono mp3, and only if that is still too large is it cut
    into equal time slices."""
    if os.path.getsize(path) <= max_bytes:
        yield [UploadPart(path, 0.0)]
        return

    with tempfile.TemporaryDirectory(prefix="stt-upload-") as tmp:
        compressed = _encode_for_upload(path, Path(tmp) / "audio.mp3")
        if os.path.getsize(compressed) <= max_bytes:
            yield [UploadPart(compressed, 0.0)]
            return
        yield _slice_to_fit(compressed, max_bytes, Path(tmp))


@contextlib.contextmanager
def time_slices(path: str, chunk_s: float) -> Iterator[list[UploadPart]]:
    """Cut the audio into fixed-length mp3 pieces, deleting temporaries after.

    Unlike upload_parts this always cuts, because the caller needs the time
    boundaries themselves — a model that returns no timestamps only gets them
    from the slice it was given. Every piece is mp3, so the caller can label it
    as such: a clip shorter than one slice is passed through only if it already
    is an mp3, anything else (m4a, wav, ogg) is re-encoded first."""
    duration = audio_duration_s(path)
    if not duration:
        raise RuntimeError(f"cannot slice {path}: ffprobe gave no duration")
    if duration <= chunk_s and Path(path).suffix.lower() == ".mp3":
        yield [UploadPart(path, 0.0)]
        return

    with tempfile.TemporaryDirectory(prefix="stt-slice-") as tmp:
        encoded = _encode_for_upload(path, Path(tmp) / "audio.mp3")
        if duration <= chunk_s:
            yield [UploadPart(encoded, 0.0)]
            return
        parts = []
        for index in range(math.ceil(duration / chunk_s)):
            start = index * chunk_s
            dst = Path(tmp) / f"slice{index:03d}.mp3"
            subprocess.run(
                [
                    _ffmpeg(), "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{chunk_s:.3f}",
                    "-i", encoded, "-c", "copy", str(dst),
                ],
                check=True,
                capture_output=True,
                timeout=3600,
            )  # fmt: skip
            parts.append(UploadPart(str(dst), round(start, 3)))
        yield parts


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError("ffmpeg is required to decode audio")
    return exe


def _encode_for_upload(src: str, dst: Path) -> str:
    subprocess.run(
        [
            _ffmpeg(), "-v", "error", "-y", "-i", src,
            "-ac", "1", "-ar", str(_UPLOAD_SAMPLE_RATE), "-b:a", _UPLOAD_BITRATE,
            str(dst),
        ],
        check=True,
        capture_output=True,
        timeout=3600,
    )  # fmt: skip
    return str(dst)


def _slice_to_fit(src: str, max_bytes: int, out_dir: Path) -> list[UploadPart]:
    duration = audio_duration_s(src)
    if not duration:
        raise RuntimeError(f"cannot split {src}: ffprobe gave no duration")
    size = os.path.getsize(src)
    # 0.9 leaves room for per-slice container overhead and a non-constant bitrate
    slice_s = max(1.0, duration * (max_bytes / size) * 0.9)
    parts: list[UploadPart] = []
    for index in range(math.ceil(duration / slice_s)):
        start = index * slice_s
        dst = out_dir / f"part{index:03d}.mp3"
        subprocess.run(
            [
                _ffmpeg(), "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{slice_s:.3f}",
                "-i", src, "-c", "copy", str(dst),
            ],
            check=True,
            capture_output=True,
            timeout=3600,
        )  # fmt: skip
        parts.append(UploadPart(str(dst), round(start, 3)))
    return parts
