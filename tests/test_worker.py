import base64
import io
import os
import shutil
import subprocess
import wave

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from stt_engines import tinyasr_engine
from stt_engines.media import measured_audio_s
from stt_worker import app as worker
from stt_worker.app import _check_public_url, app

client = TestClient(app)
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def _wav(seconds: float) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(bytes(2 * int(8000 * seconds)))
    return out.getvalue()


def _post_inline(audio: bytes):
    body = {"engine": "mock", "audio_base64": base64.b64encode(audio).decode()}
    return client.post("/transcribe", json=body)


@pytest.fixture
def runs(monkeypatch):
    """Paths the mock engine was asked to transcribe."""
    seen: list[str] = []
    real = worker.ENGINES["mock"].transcribe

    def transcribe(self, audio_path, language=None):
        seen.append(audio_path)
        return real(self, audio_path, language)

    monkeypatch.setattr(worker.ENGINES["mock"], "transcribe", transcribe)
    return seen


@pytest.fixture
def temp_files(monkeypatch):
    """Paths of the temporary files the worker wrote."""
    paths: list[str] = []
    real = worker._write_inline_audio
    monkeypatch.setattr(
        worker, "_write_inline_audio", lambda encoded: paths.append(real(encoded)) or paths[-1]
    )
    return paths


@needs_ffmpeg
def test_audio_over_the_cap_is_refused_before_the_engine(monkeypatch, runs, temp_files):
    monkeypatch.setenv("STT_MAX_AUDIO_SECONDS", "2")
    r = _post_inline(_wav(2.5))
    assert (r.status_code, r.json()["detail"]) == (413, "audio is longer than 2 seconds")
    assert runs == []
    assert len(temp_files) == 1 and not os.path.exists(temp_files[0])

    assert _post_inline(_wav(2)).status_code == 200  # exactly at the cap
    assert len(runs) == 1


@needs_ffmpeg
def test_audio_that_cannot_be_measured_is_refused_only_with_a_cap(monkeypatch, runs, temp_files):
    assert _post_inline(b"not audio").status_code == 200
    monkeypatch.setenv("STT_MAX_AUDIO_SECONDS", "2")
    assert _post_inline(b"not audio").status_code == 400
    assert len(runs) == 1
    assert not any(map(os.path.exists, temp_files))


@needs_ffmpeg
def test_measuring_ignores_the_header_and_stops_after_the_limit(tmp_path):
    clip = tmp_path / "streamed.wav"
    data = bytearray(_wav(30))
    data[40:44] = b"\xff\xff\xff\xff"  # the size a streamed recording declares
    clip.write_bytes(data)
    assert measured_audio_s(str(clip), 60) == pytest.approx(30, abs=0.01)
    assert measured_audio_s(str(clip), 5) == pytest.approx(6, abs=0.01)


@pytest.fixture(params=["pcm_s16le.mka", "aac.mp4"])
def gap_clip(request, tmp_path):
    """30 s of audio whose timestamps jump almost three hours ahead after the first second."""
    source, clip = tmp_path / "source.wav", tmp_path / f"gap.{request.param}"
    source.write_bytes(_wav(30))
    jump = "asetpts='if(gt(T,1),PTS+10000/TB,PTS)'"
    codec = request.param.split(".")[0]
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", source, "-af", jump, "-c:a", codec, clip], check=True
    )
    return clip


@needs_ffmpeg
def test_a_gap_in_the_timestamps_does_not_get_past_the_cap(monkeypatch, runs, gap_clip):
    monkeypatch.setenv("STT_MAX_AUDIO_SECONDS", "15")
    assert _post_inline(gap_clip.read_bytes()).status_code == 413
    assert runs == []


@needs_ffmpeg
def test_the_measured_length_is_what_tinyasr_decodes(gap_clip):
    samples = len(tinyasr_engine._decode(str(gap_clip))) / 4
    assert samples / 16000 == pytest.approx(30, abs=0.1)
    assert measured_audio_s(str(gap_clip), 60) == samples / 16000


@pytest.mark.parametrize("value", ["0", "-5", "nan", "inf", "ten"])
def test_a_wrong_cap_stops_the_start(monkeypatch, value):
    monkeypatch.setenv("STT_MAX_AUDIO_SECONDS", value)
    with pytest.raises(ValueError, match="STT_MAX_AUDIO_SECONDS"), TestClient(app):
        pass


def test_version_names_the_build(monkeypatch):
    for name in ("APP_VERSION", "BUILD_TIME"):
        monkeypatch.delenv(name, raising=False)
    assert client.get("/version").json() == {"commit": "unknown", "build_time": "unknown"}
    monkeypatch.setenv("APP_VERSION", "abc123")
    monkeypatch.setenv("BUILD_TIME", "2026-01-02T03:04:05Z")
    assert client.get("/version").json() == {
        "commit": "abc123",
        "build_time": "2026-01-02T03:04:05Z",
    }


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert "mock" in body["engines"]
    statuses = {e["key"]: e["status"] for e in body["catalog"]}
    assert statuses["mock"] == "built-in"


def test_transcribe_mock():
    r = client.post(
        "/transcribe",
        json={"engine": "mock", "audio_path": "x.wav", "language": "ru"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["engine"] == "mock"
    assert "transcript" in body["text"]
    assert body["detected_language"] == "ru"
    assert body["segments"] == []
    assert body["audio_duration_s"] is None  # x.wav does not exist


def test_inline_audio_goes_to_a_temp_file_that_is_removed():
    payload = base64.b64encode(b"RIFF not really a wav").decode()
    r = client.post("/transcribe", json={"engine": "mock", "audio_base64": payload})
    assert r.status_code == 200
    # the mock engine echoes the path it was given
    path = r.json()["text"].rsplit(" ", 1)[-1]
    assert path.endswith(".audio")
    assert not os.path.exists(path)


def test_invalid_inline_audio_returns_400():
    r = client.post("/transcribe", json={"engine": "mock", "audio_base64": "not base64!"})
    assert r.status_code == 400


def test_oversized_inline_audio_returns_413():
    r = client.post("/transcribe", json={"engine": "mock", "audio_base64": "A" * (45 << 20)})
    assert r.status_code == 413


def test_stub_engine_returns_501():
    r = client.post("/transcribe", json={"engine": "deepgram", "audio_path": "x.wav"})
    assert r.status_code == 501


def test_ssrf_blocks_loopback():
    with pytest.raises(HTTPException):
        _check_public_url("http://127.0.0.1/clip.wav")


def test_ssrf_blocks_link_local_metadata():
    with pytest.raises(HTTPException):
        _check_public_url("http://169.254.169.254/latest/meta-data/")
