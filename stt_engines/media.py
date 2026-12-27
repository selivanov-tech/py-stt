from __future__ import annotations

import array
import bisect
import contextlib
import ctypes
import functools
import math
import os
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO

# 16 kHz mono is what every speech model resamples to anyway, so re-encoding a
# call recording to it loses nothing the model would have used.
_UPLOAD_SAMPLE_RATE = 16000
_UPLOAD_BITRATE = "32k"

PCM_SAMPLE_RATE = 16000
_PCM_SAMPLE_BYTES = 4  # float32
_MEASURE_TIMEOUT_S = 600

# A step of the timestamps smaller than this is rounding.
_STEP_S = 0.005
# How far a window may lie from where it should before the seek is not trusted.
_SEEK_ERROR_S = 0.1


# With STT_AUDIO_ROOT set, only these containers are opened. The others that matter are
# playlists (concat, hls, ...): text files that make ffmpeg read the files they name, and
# next to a recording lie the recordings of others.
_FORMATS = (
    "aac,ac3,aiff,amr,amrnb,amrwb,asf,avi,caf,flac,flv,matroska,mov,mp3,mpeg,mpegts,ogg,w64,wav"
)


def _allowed_formats() -> list[str]:
    return ["-format_whitelist", _FORMATS] if os.getenv("STT_AUDIO_ROOT", "").strip() else []


def audio_duration_s(path: str) -> float | None:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return None
    try:
        out = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                *_allowed_formats(),
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                path,
            ],  # fmt: skip
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        return round(float(out.stdout.strip()), 2)
    except (subprocess.SubprocessError, ValueError):
        return None


def pcm_command(path: str, *, first_track: bool = False, start_s: float = 0) -> list[str]:
    """ffmpeg: any audio or video → raw float32 PCM, PCM_SAMPLE_RATE mono, on stdout.

    ffmpeg chooses between several sound tracks itself, first_track takes the first one.
    start_s is a timestamp of the file, not a position in its sound (see read_window)."""
    seek = ["-ss", f"{start_s:.6f}"] if start_s else []
    track = ["-map", "0:a:0"] if first_track else []
    return [
        _ffmpeg(), "-v", "error", "-nostdin", *_allowed_formats(), *seek, "-i", path, *track,
        "-ac", "1", "-ar", str(PCM_SAMPLE_RATE), "-f", "f32le", "-",
    ]  # fmt: skip


def _consume(
    command: list[str], feed: Callable[[IO[bytes]], bool], timeout_s: float = _MEASURE_TIMEOUT_S
) -> None:
    """Run a command and hand its stdout to feed, which returns True once it has enough (the
    command is killed) and False at the end of the output. Raises subprocess.SubprocessError
    when the command fails before that or takes too long."""
    timed_out = threading.Event()
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        assert proc.stdout is not None

        def give_up() -> None:
            timed_out.set()
            proc.kill()

        timer = threading.Timer(timeout_s, give_up)
        timer.start()
        enough = True  # also when feed raises: nobody reads any more
        try:
            enough = feed(proc.stdout)
        finally:
            timer.cancel()
            if enough:
                proc.kill()
    if timed_out.is_set():
        raise subprocess.TimeoutExpired(command, timeout_s)
    if not enough and proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, command)


def measured_audio_s(path: str, stop_after_s: float, *, first_track: bool = False) -> float:
    """Seconds of audio in the file: its decoded samples, counted. Not the header, which can
    be missing or wrong, and not the timestamps, which can jump. An engine that decodes
    with the same pcm_command gets exactly as many samples.

    Decoding stops one second past stop_after_s, so a very long file costs no more than
    one at the limit. Raises subprocess.SubprocessError when ffmpeg cannot decode it."""
    enough = int((stop_after_s + 1) * PCM_SAMPLE_RATE) * _PCM_SAMPLE_BYTES
    size = 0

    def count(out: IO[bytes]) -> bool:
        nonlocal size
        while size < enough and (chunk := out.read(min(1 << 16, enough - size))):
            size += len(chunk)
        return size >= enough

    _consume(pcm_command(path, first_track=first_track), count)
    return size / _PCM_SAMPLE_BYTES / PCM_SAMPLE_RATE


def read_pcm(path: str, timeout_s: float = 3600) -> ctypes.Array[ctypes.c_float]:
    """The whole recording as samples, held once."""
    data = bytearray()

    def fill(out: IO[bytes]) -> bool:
        while chunk := out.read(1 << 20):
            data.extend(chunk)
        return False

    _consume(pcm_command(path), fill, timeout_s)
    return (ctypes.c_float * (len(data) // _PCM_SAMPLE_BYTES)).from_buffer(data)


@dataclass(frozen=True)
class PacketTimes:
    """Where a position in the sound lies on the clock of the file, which ffmpeg seeks by.

    The two differ when the timestamps jump: by seconds where a recording was interrupted,
    or by a little at every piece for a recorder that writes in pieces."""

    positions: tuple[float, ...]  # seconds of sound before each jump; the first is 0
    shifts: tuple[float, ...]  # timestamp minus position from there on
    end_s: float  # seconds of sound by the packets
    seekable: bool

    def timestamp(self, position_s: float) -> float:
        return position_s + self.shifts[bisect.bisect_right(self.positions, position_s) - 1]


_NOT_SEEKABLE = PacketTimes((0.0,), (0.0,), 0.0, False)


def packet_times(path: str) -> PacketTimes:
    """Read the packet times of the first sound track, without decoding. The last few files
    are remembered, because a long recording is read window by window."""
    stat = os.stat(path)
    return _packet_times(os.path.realpath(path), stat.st_size, stat.st_mtime_ns)


@functools.lru_cache(maxsize=8)
def _packet_times(path: str, _size: int, _mtime_ns: int) -> PacketTimes:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return _NOT_SEEKABLE
    scan = _PacketScan()
    command = [
        ffprobe, "-v", "error", *_allowed_formats(), "-select_streams", "a:0",
        "-show_entries", "packet=pts_time,duration_time:stream=codec_name:format=start_time",
        "-of", "compact", path,
    ]  # fmt: skip
    try:
        _consume(command, scan.feed)
    except subprocess.SubprocessError:
        return _NOT_SEEKABLE
    return scan.result()


# Every packet of these decodes to the same number of samples, whatever length the file gives
# it: mp4 marks the packets at the end of each joined piece as shorter.
_EVEN_CODECS = {"aac", "ac3", "amr_nb", "amr_wb", "eac3", "mp2", "mp3"}


class _PacketScan:
    def __init__(self) -> None:
        self.at = array.array("d")  # when each packet starts
        self.lasts = array.array("d")  # its length by the file; 0 when the file does not say
        self.timed = True
        self.codec = ""
        self.start = 0.0  # of the file: ffmpeg counts -ss from here

    def feed(self, out: IO[bytes]) -> bool:
        for line in out:
            kind, *pairs = line.decode(errors="replace").strip().split("|")
            fields = dict(pair.partition("=")[::2] for pair in pairs)
            self.codec = fields.get("codec_name", self.codec)
            if kind == "format":
                self.start = _number(fields.get("start_time")) or 0.0
            elif kind == "packet":
                at = _number(fields.get("pts_time"))
                if at is None:
                    self.timed = False
                else:
                    self.at.append(at)
                    self.lasts.append(_number(fields.get("duration_time")) or 0.0)
        return False

    def result(self) -> PacketTimes:
        lengths = sorted(self.lasts)
        if not lengths or not lengths[-1]:
            return _NOT_SEEKABLE
        usual, longest = lengths[len(lengths) // 2], lengths[int(len(lengths) * 0.99)]
        first = self.at[0]
        positions, shifts = [0.0], [0.0]
        end = latest = first
        back = 0.0  # how much of the clock is passed twice
        for at, lasts in zip(self.at, self.lasts, strict=True):
            if abs(step := at - end) > _STEP_S:
                positions.append(end - first - shifts[-1])
                shifts.append(shifts[-1] + step)
                back = max(back, latest - at)
            # mp4 writes a gap as one very long packet
            if self.codec in _EVEN_CODECS or not lasts or lasts > 4 * longest:
                lasts = usual
            end = at + lasts
            latest = max(latest, end)
        # Sound before the start of the file is the run-up of the codec: it is not played.
        late, early = max(0.0, first - self.start), min(0.0, first - self.start)
        return PacketTimes(
            positions=(0.0, *(p + early for p in positions[1:])),
            shifts=tuple(s + late for s in shifts),
            end_s=end - first - shifts[-1] + early,
            seekable=self.timed and back <= _SEEK_ERROR_S,
        )


def _number(text: str | None) -> float | None:
    try:
        return float(text or "")
    except ValueError:
        return None


def measured_length(path: str, stop_after_s: float) -> tuple[float, bool]:
    """The decoded length of the first sound track, and whether read_window may seek in it."""
    length_s = measured_audio_s(path, stop_after_s, first_track=True)
    times = packet_times(path)
    return length_s, times.seekable and abs(times.end_s - length_s) <= _SEEK_ERROR_S


@dataclass
class Window:
    samples: ctypes.Array[ctypes.c_float]
    count: int  # samples that hold sound; fewer than asked for at the end of the recording
    ended: bool  # the recording has no sound after this window


def read_window(path: str, offset_s: float, duration_s: float, seek: bool = True) -> Window:
    """The samples [offset_s, offset_s + duration_s) of the decoded sound of the first track.

    Memory depends on duration_s only. Without a seek the file is decoded from its start and
    the sound before the window is thrown away: slow, but right for any file."""
    if seek and offset_s > 0:
        times = packet_times(path)
        if times.seekable:
            window = _read(path, offset_s, duration_s, times.timestamp(offset_s))
            missing_s = duration_s - window.count / PCM_SAMPLE_RATE
            left_s = times.end_s - offset_s - window.count / PCM_SAMPLE_RATE
            if min(missing_s, left_s) <= _SEEK_ERROR_S:
                return window
            # the packets promise more sound than the seek gave: never lose it silently
    return _read(path, offset_s, duration_s, None)


def _read(path: str, offset_s: float, duration_s: float, timestamp: float | None) -> Window:
    skip = 0 if timestamp is not None else round(offset_s * PCM_SAMPLE_RATE) * _PCM_SAMPLE_BYTES
    samples = (ctypes.c_float * max(1, round(duration_s * PCM_SAMPLE_RATE)))()
    view = memoryview(samples).cast("B")
    size = 0
    ended = True

    def fill(out: IO[bytes]) -> bool:
        nonlocal skip, size, ended
        while skip and (chunk := out.read(min(1 << 16, skip))):
            skip -= len(chunk)
        # a BufferedReader has readinto, which IO does not declare
        while size < len(view) and (n := out.readinto(view[size:])):  # type: ignore[attr-defined]
            size += n
        ended = not out.read(1)
        return not ended

    _consume(pcm_command(path, first_track=True, start_s=timestamp or 0), fill)
    view.release()
    return Window(samples, size // _PCM_SAMPLE_BYTES, ended)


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
