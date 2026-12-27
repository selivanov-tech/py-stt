"""The contract of a window call and of /length."""

import base64
import shutil
import wave

import pytest
from fastapi.testclient import TestClient

from stt_engines.base import Segment, WindowTranscript, Word
from stt_engines.media import read_window
from stt_worker import app as worker
from stt_worker.app import app

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
client = TestClient(app)

OLD_ANSWER = {
    "text", "engine", "model", "latency_ms", "detected_language", "audio_duration_s", "cost_usd",
    "segments",
}  # fmt: skip


@pytest.fixture
def folder(tmp_path):
    out = tmp_path / "audio"
    out.mkdir()
    return out


@pytest.fixture
def clip(folder):
    """10 s of silence, without an extension as go-stt stores recordings."""
    path = folder / "clip"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(bytes(2 * 8000 * 10))
    return path


@pytest.fixture
def windows(monkeypatch):
    """The mock engine learns to recognize windows; the fixture holds the calls it got."""
    calls = []

    def transcribe_window(self, path, offset_s, duration_s, language=None, seek=True):
        calls.append((path, offset_s, duration_s, language, seek))
        window = read_window(path, offset_s, duration_s, seek)
        if not window.count:
            raise worker.PastTheEnd("past the end")
        return WindowTranscript(
            text="hi there",
            language=language,
            segments=[Segment(offset_s, offset_s + 1, "hi there")],
            words=[
                Word(offset_s, offset_s + 0.4, "hi"),
                Word(offset_s + 0.5, offset_s + 1, "there"),
            ],
            audio_s=window.count / 16000,
            end_of_audio=window.ended,
        )

    monkeypatch.setattr(worker.ENGINES["mock"], "transcribe_window", transcribe_window)
    return calls


def _post(path, **fields):
    return client.post("/transcribe", json={"engine": "mock", "audio_path": str(path), **fields})


def test_the_answer_to_a_window(clip, windows):
    r = _post(clip, offset_s=4, duration_s=5, language="ru")
    assert r.status_code == 200
    answer = r.json()
    assert set(answer) == OLD_ANSWER | {"offset_s", "duration_s", "end_of_audio", "words"}
    assert (answer["offset_s"], answer["duration_s"]) == (4, 5)
    assert (answer["audio_duration_s"], answer["end_of_audio"]) == (5, False)
    assert answer["words"] == [
        {"start": 4, "end": 4.4, "text": "hi"},
        {"start": 4.5, "end": 5, "text": "there"},
    ]
    assert windows == [(str(clip), 4, 5, "ru", True)]

    answer = _post(clip, offset_s=8, duration_s=5, seek=False).json()
    assert (answer["audio_duration_s"], answer["end_of_audio"]) == (2, True)
    assert windows[-1][-1] is False


def test_without_a_window_the_answer_is_the_old_one(clip, windows):
    answer = _post(clip)
    assert answer.status_code == 200 and set(answer.json()) == OLD_ANSWER
    assert windows == []


def test_an_engine_without_windows_answers_501(clip):
    assert _post(clip, offset_s=0, duration_s=5).status_code == 501


def test_a_window_past_the_end_answers_416(clip, windows):
    assert _post(clip, offset_s=11, duration_s=5).status_code == 416


@pytest.mark.parametrize(
    "fields",
    [
        {"offset_s": 1},
        {"duration_s": 1},
        {"offset_s": -1, "duration_s": 1},
        {"offset_s": 0, "duration_s": 0},
        {"offset_s": 0, "duration_s": 601},
        {"offset_s": 0, "duration_s": 1, "audio_url": "https://example.com/a.ogg"},
    ],
)
def test_wrong_window_fields_answer_422(clip, windows, fields):
    assert _post(clip, **fields).status_code == 422
    assert windows == []


def test_a_refused_window_does_not_send_the_audio_back(windows):
    audio = base64.b64encode(b"secret sound" * 100).decode()
    body = {"engine": "mock", "audio_base64": audio, "offset_s": 0, "duration_s": 1}
    r = client.post("/transcribe", json=body)
    assert r.status_code == 422 and audio[:40] not in r.text


def test_files_that_are_missing_or_not_audio(folder, windows):
    bad = folder / "bad"
    bad.write_bytes(b"not audio")
    for path, code in ((folder / "none", 404), (folder, 404), ("a\0b", 404), (bad, 400)):
        assert _post(path, offset_s=0, duration_s=5).status_code == code
        r = client.post("/length", json={"audio_path": str(path)})
        assert r.status_code == code
        assert "none" not in r.text and str(folder) not in r.text


def test_length(clip, monkeypatch):
    r = client.post("/length", json={"audio_path": str(clip)})
    assert (r.status_code, r.json()) == (200, {"duration_s": 10, "seek": True})
    monkeypatch.setenv("STT_MAX_AUDIO_SECONDS", "10")
    assert client.post("/length", json={"audio_path": str(clip)}).status_code == 200
    monkeypatch.setenv("STT_MAX_AUDIO_SECONDS", "9")
    r = client.post("/length", json={"audio_path": str(clip)})
    assert (r.status_code, r.json()["detail"]) == (413, "audio is longer than 9 seconds")


def test_a_window_ends_before_the_cap(clip, windows, monkeypatch):
    monkeypatch.setenv("STT_MAX_AUDIO_SECONDS", "9")
    assert _post(clip, offset_s=4, duration_s=5).status_code == 200
    assert _post(clip, offset_s=4.5, duration_s=5).status_code == 413
    assert len(windows) == 1
