"""Windows of a recording against the same samples of the whole decoded recording."""

import shutil
import subprocess

import pytest

from stt_engines import media
from stt_engines.media import measured_length, packet_times, read_pcm, read_window

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")

SECONDS = 60
VIDEO = ["-f", "lavfi", "-i", f"color=c=black:s=64x64:r=5:d={SECONDS}"]
# every 250 packets (5 s) the time goes back by 37.3 ms, as recorders do that write in pieces
STEPS = ["-c:a", "libopus", "-bsf:a", "setts=ts='TS-floor(N/250)*1790'"]
GAP = ["-af", "asetpts='if(gt(T,20),PTS+15/TB,PTS)'", "-c:a", "aac"]


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *map(str, args)], check=True)


@pytest.fixture(scope="module")
def make(tmp_path_factory):
    """Build a recording of noise that never repeats, so every moment of it is unique."""
    folder = tmp_path_factory.mktemp("recordings")
    source = folder / "source.wav"
    noise = f"anoisesrc=color=pink:seed=3:sample_rate=48000:duration={SECONDS}"
    _ffmpeg("-f", "lavfi", "-i", noise, "-af", "lowpass=3000", source)

    def build(name, *options, video=False, start=None):
        out = folder / name
        if not out.exists():
            late = ["-itsoffset", start] if start else []
            _ffmpeg(*(VIDEO if video else []), *late, "-i", source, *options, out)
        return str(out)

    return build


@pytest.fixture
def chained(make):
    """Two recordings glued together: the time starts again in the middle."""
    part = make("part.ogg", "-c:a", "libopus")
    out = part.replace("part", "chained")
    with open(part, "rb") as src, open(out, "wb") as dst:
        dst.write(src.read() * 2)
    return out


def _assert_window(path, whole, offset_s, duration_s=2.0, seek=True):
    window = read_window(path, offset_s, duration_s, seek)
    assert window.count == duration_s * 16000
    # the decoder needs a moment after a seek; neighbouring windows overlap by far more
    skip, at = 1600, round(offset_s * 16000)
    want = whole[at + skip : at + window.count]
    got = window.samples[skip : window.count]
    error = sum((a - b) ** 2 for a, b in zip(want, got, strict=True))
    assert error < 0.02 * sum(a * a for a in want), f"another sound at {offset_s} s"


FORMATS = {
    "opus.ogg": ["-c:a", "libopus"],
    "vbr-no-header.mp3": ["-q:a", "5", "-write_xing", "0"],
    "aac.m4a": ["-c:a", "aac"],
    "pcm.wav": [],
    "steps.ogg": STEPS,
    "gap.m4a": GAP,
}


@pytest.mark.parametrize("name", FORMATS)
def test_a_window_is_the_same_sound_as_in_the_whole_recording(make, name):
    path = make(name, *FORMATS[name])
    assert packet_times(path).seekable  # not by decoding from the start
    whole = read_pcm(path)
    for offset_s in (0, 7.25, 31, 54.5):
        _assert_window(path, whole, offset_s)


def test_a_recording_joined_from_pieces(make, tmp_path):
    """mp4 marks the packets at the end of a piece as shorter than the sound they decode to."""
    source, names = make("pcm.wav"), []
    for i in range(SECONDS // 5):
        names.append(f"file piece{i}.m4a\n")
        _ffmpeg("-ss", 5 * i, "-t", 5, "-i", source, "-c:a", "aac", tmp_path / f"piece{i}.m4a")
    (tmp_path / "list").write_text("".join(names))
    path = str(tmp_path / "joined.mp4")
    _ffmpeg("-f", "concat", "-i", tmp_path / "list", "-c", "copy", path)

    whole = read_pcm(path)
    length_s, seek = measured_length(path, 1000)
    assert seek and length_s == len(whole) / 16000
    assert length_s > media.audio_duration_s(path) + 0.3  # the header does not know
    for offset_s in (0, 7.25, 31, 54.5):
        _assert_window(path, whole, offset_s)


@pytest.mark.parametrize("start", [None, 2.5])
def test_the_sound_track_of_a_video(make, start):
    options = ["-c:v", "mpeg4", "-g", "50", "-c:a", "aac"]
    path = make(f"video-{start}.mp4", *options, video=True, start=start)
    assert packet_times(path).seekable
    whole = read_pcm(path)
    for offset_s in (0, 31, 54.5):
        _assert_window(path, whole, offset_s)


def test_a_file_whose_time_starts_again_is_read_from_the_start(chained):
    whole = read_pcm(chained)
    assert measured_length(chained, 1000) == (pytest.approx(2 * SECONDS, abs=0.1), False)
    for seek in (True, False):  # the caller need not know
        _assert_window(chained, whole, SECONDS + 20, seek=seek)


def test_a_seek_that_finds_too_little_is_not_believed(make, monkeypatch):
    path = make("opus.ogg", "-c:a", "libopus")
    whole = read_pcm(path)
    wrong = media.PacketTimes((0.0,), (1000.0,), SECONDS, True)
    monkeypatch.setattr(media, "packet_times", lambda _path: wrong)
    _assert_window(path, whole, 31)


def test_the_end_of_the_recording(make):
    path = make("pcm.wav")

    def window(offset_s, duration_s):
        w = read_window(path, offset_s, duration_s)
        return w.count, w.ended

    assert window(0, 10) == (160_000, False)
    assert window(50, 10) == (160_000, True)  # ends exactly with the recording
    assert window(55, 10) == (80_000, True)
    assert window(61, 10) == (0, True)
    assert window(0, 100) == (SECONDS * 16000, True)


def test_length_is_the_decoded_one_and_stops_after_the_limit(make):
    gap = make("gap.m4a", *GAP)
    assert media.audio_duration_s(gap) == pytest.approx(SECONDS + 15, abs=0.1)  # the header
    assert measured_length(gap, 1000) == (pytest.approx(SECONDS, abs=0.1), True)
    assert measured_length(gap, 30)[0] == 31


def test_packet_times_are_read_once_per_file(make, monkeypatch):
    path = make("steps.ogg", *STEPS)
    media._packet_times.cache_clear()
    calls = []
    real = media._consume
    monkeypatch.setattr(
        media, "_consume", lambda command, *rest: calls.append(command[0]) or real(command, *rest)
    )
    for offset_s in (10, 20, 30):
        read_window(path, offset_s, 1)
    assert sum(command.endswith("ffprobe") for command in calls) == 1


def test_an_unreadable_file_is_an_error_and_not_silence(tmp_path):
    bad = tmp_path / "bad.ogg"
    bad.write_bytes(b"not audio")
    for offset_s in (0, 5):
        with pytest.raises(subprocess.SubprocessError):
            read_window(str(bad), offset_s, 1)
