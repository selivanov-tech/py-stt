import json
import os
import subprocess
import types

import pytest

from stt_engines import ENGINES, build_engine, catalog, engine_status, media
from stt_engines.media import time_slices, upload_parts


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload) if isinstance(payload, dict) else str(payload)

    def json(self):
        return self._payload


def _capture_post(monkeypatch, payload, status_code=200):
    """Stand in for requests.post and record what the engine sent."""
    calls: list[dict] = []

    def fake_post(url, headers=None, data=None, files=None, timeout=None):
        calls.append({"url": url, "headers": headers, "data": data, "timeout": timeout})
        return _FakeResponse(payload, status_code)

    monkeypatch.setitem(sys_modules_requests(monkeypatch), "post", fake_post)
    return calls


def sys_modules_requests(monkeypatch):
    import sys

    module = types.ModuleType("requests")
    monkeypatch.setitem(sys.modules, "requests", module)
    return module.__dict__


# --- ElevenLabs -------------------------------------------------------------


def _scribe_words():
    return [
        {"text": "Привет", "start": 0.0, "end": 0.5, "type": "word", "speaker_id": "speaker_0"},
        {"text": " ", "start": 0.5, "end": 0.6, "type": "spacing", "speaker_id": "speaker_0"},
        {"text": "мир.", "start": 0.6, "end": 1.2, "type": "word", "speaker_id": "speaker_0"},
        {"text": "Ага", "start": 9.0, "end": 9.4, "type": "word", "speaker_id": "speaker_1"},
    ]


def test_elevenlabs_sends_model_and_language_and_groups_words(monkeypatch, tmp_path):
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(b"\x00" * 64)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "key-123")
    calls = _capture_post(
        monkeypatch,
        {"language_code": "ru", "text": "Привет мир. Ага", "words": _scribe_words()},
    )

    out = build_engine("elevenlabs").transcribe(str(clip), "ru")

    sent = calls[0]
    assert sent["url"].endswith("/v1/speech-to-text")
    assert sent["headers"]["xi-api-key"] == "key-123"
    assert sent["data"]["model_id"] == "scribe_v2"
    assert sent["data"]["language_code"] == "ru"
    assert sent["data"]["diarize"] == "true"
    assert out.language == "ru"
    # a speaker change splits the line even mid-sentence
    assert [(s.start, s.end, s.text, s.speaker) for s in out.segments] == [
        (0.0, 1.2, "Привет мир.", "speaker_0"),
        (9.0, 9.4, "Ага", "speaker_1"),
    ]


def test_elevenlabs_estimates_cost_from_duration(monkeypatch, tmp_path):
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(b"\x00" * 64)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "key-123")
    _capture_post(monkeypatch, {"language_code": "ru", "text": "тест", "words": []})
    monkeypatch.setattr("stt_engines.elevenlabs_engine.audio_duration_s", lambda path: 3600.0)

    out = build_engine("elevenlabs").transcribe(str(clip), "ru")

    assert out.cost_usd == 0.22


def test_elevenlabs_without_a_key_fails_before_the_request(monkeypatch, tmp_path):
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(b"\x00")
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="ELEVENLABS_API_KEY is not set"):
        build_engine("elevenlabs").transcribe(str(clip), "ru")


def test_elevenlabs_reports_api_errors(monkeypatch, tmp_path):
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(b"\x00")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "key-123")
    _capture_post(monkeypatch, {"detail": "quota exceeded"}, status_code=402)

    with pytest.raises(RuntimeError, match="elevenlabs 402"):
        build_engine("elevenlabs").transcribe(str(clip), "ru")


# --- OpenAI -----------------------------------------------------------------


def test_openai_gpt_transcribe_asks_for_json_and_prices_by_seconds(monkeypatch, tmp_path):
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(b"\x00" * 64)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    calls = _capture_post(
        monkeypatch,
        {
            "text": "привет",
            "languages": [{"code": "ru"}],
            "usage": {"type": "duration", "seconds": 600},
        },
    )

    out = build_engine("openai").transcribe(str(clip), "ru")

    sent = dict(calls[0]["data"])
    assert sent["model"] == "gpt-transcribe"
    assert sent["response_format"] == "json"
    assert sent["languages[]"] == "ru"  # gpt-transcribe names the hint differently
    assert out.text == "привет"
    assert out.language == "ru"
    assert out.cost_usd == 0.045  # 10 minutes at $0.0045
    assert out.segments == []  # this model returns no timestamps


def test_openai_whisper1_asks_for_segment_timestamps(monkeypatch, tmp_path):
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(b"\x00" * 64)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    calls = _capture_post(
        monkeypatch,
        {
            "text": "привет мир",
            "language": "russian",
            "duration": 60.0,
            "segments": [{"start": 0.0, "end": 1.5, "text": " привет мир"}],
        },
    )

    out = build_engine("openai:whisper-1").transcribe(str(clip), "ru")

    sent = calls[0]["data"]
    assert ("response_format", "verbose_json") in sent
    assert ("timestamp_granularities[]", "segment") in sent
    assert ("language", "ru") in sent
    assert [(s.start, s.end, s.text) for s in out.segments] == [(0.0, 1.5, "привет мир")]
    assert out.cost_usd == 0.006


def test_openai_diarize_keeps_speakers_and_prices_by_tokens(monkeypatch, tmp_path):
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(b"\x00" * 64)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    calls = _capture_post(
        monkeypatch,
        {
            "text": "A: привет",
            "duration": 27.4,
            "segments": [{"start": 0.0, "end": 4.7, "text": "привет", "speaker": "A"}],
            "usage": {"input_tokens": 1_000_000, "output_tokens": 100_000},
        },
    )

    out = build_engine("openai:gpt-4o-transcribe-diarize").transcribe(str(clip), "ru")

    sent = calls[0]["data"]
    assert ("response_format", "diarized_json") in sent
    assert ("chunking_strategy", "auto") in sent
    assert not any(field in ("language", "languages[]") for field, _ in sent)
    assert out.segments[0].speaker == "A"
    assert out.cost_usd == 3.5  # $2.5 in + $1.0 out


def test_openai_rejects_an_unknown_model(monkeypatch, tmp_path):
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(b"\x00")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    with pytest.raises(RuntimeError, match="unknown openai model"):
        build_engine("openai:whisper-9").transcribe(str(clip), "ru")


def test_openai_merges_parts_and_shifts_their_timestamps(monkeypatch, tmp_path):
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(b"\x00" * 64)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    first, second = tmp_path / "a.mp3", tmp_path / "b.mp3"
    for part in (first, second):
        part.write_bytes(b"\x00" * 32)
    monkeypatch.setattr(
        "stt_engines.openai_engine.upload_parts",
        _fake_upload_parts([(str(first), 0.0), (str(second), 100.0)]),
    )
    payloads = iter(
        [
            {"text": "первая", "segments": [{"start": 1.0, "end": 2.0, "text": "первая"}]},
            {"text": "вторая", "segments": [{"start": 3.0, "end": 4.0, "text": "вторая"}]},
        ]
    )

    def fake_post(url, headers=None, data=None, files=None, timeout=None):
        return _FakeResponse(next(payloads))

    monkeypatch.setitem(sys_modules_requests(monkeypatch), "post", fake_post)

    out = build_engine("openai:whisper-1").transcribe(str(clip), "ru")

    assert out.text == "первая вторая"
    assert [(s.start, s.end) for s in out.segments] == [(1.0, 2.0), (103.0, 104.0)]


def _fake_upload_parts(pairs):
    import contextlib

    from stt_engines.media import UploadPart

    @contextlib.contextmanager
    def fake(path, max_bytes):
        yield [UploadPart(p, offset) for p, offset in pairs]

    return fake


# --- Nous Portal ------------------------------------------------------------


def _chat_reply(text, cost):
    return {"choices": [{"message": {"content": text}}], "usage": {"cost": cost}}


def test_nous_sends_audio_as_a_chat_message_and_takes_the_reported_cost(monkeypatch, tmp_path):
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(b"\x00" * 64)
    monkeypatch.setenv("NOUS_API_KEY", "nous-key")
    monkeypatch.setattr(
        "stt_engines.nous_engine.time_slices", _fake_time_slices([(str(clip), 0.0)])
    )
    calls: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "headers": headers, "json": json})
        return _FakeResponse(_chat_reply("привет мир", 0.002028))

    monkeypatch.setitem(sys_modules_requests(monkeypatch), "post", fake_post)

    out = build_engine("nous").transcribe(str(clip), "ru")

    sent = calls[0]
    assert sent["url"].endswith("/chat/completions")
    assert sent["headers"]["Authorization"] == "Bearer nous-key"
    assert sent["json"]["model"] == "mistralai/voxtral-small-24b-2507"
    content = sent["json"]["messages"][0]["content"]
    assert content[0]["type"] == "text" and "verbatim" in content[0]["text"]
    assert "The language is ru." in content[0]["text"]
    assert content[1]["input_audio"]["format"] == "mp3"
    assert out.text == "привет мир"
    assert out.cost_usd == 0.002028


def test_nous_dates_each_slice_by_its_position(monkeypatch, tmp_path):
    first, second = tmp_path / "a.mp3", tmp_path / "b.mp3"
    for part in (first, second):
        part.write_bytes(b"\x00" * 32)
    monkeypatch.setenv("NOUS_API_KEY", "nous-key")
    monkeypatch.setenv("NOUS_CHUNK_SECONDS", "120")
    monkeypatch.setattr(
        "stt_engines.nous_engine.time_slices",
        _fake_time_slices([(str(first), 0.0), (str(second), 120.0)]),
    )
    replies = iter([_chat_reply("первая", 0.001), _chat_reply("вторая", 0.002)])

    def fake_post(url, headers=None, json=None, timeout=None):
        return _FakeResponse(next(replies))

    monkeypatch.setitem(sys_modules_requests(monkeypatch), "post", fake_post)

    out = build_engine("nous").transcribe(str(first), "ru")

    assert out.text == "первая вторая"
    assert [(s.start, s.end, s.text) for s in out.segments] == [
        (0.0, 120.0, "первая"),
        (120.0, 240.0, "вторая"),
    ]
    assert out.cost_usd == 0.003


def test_nous_rejects_a_reply_without_choices(monkeypatch, tmp_path):
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(b"\x00" * 32)
    monkeypatch.setenv("NOUS_API_KEY", "nous-key")
    monkeypatch.setattr(
        "stt_engines.nous_engine.time_slices", _fake_time_slices([(str(clip), 0.0)])
    )

    def fake_post(url, headers=None, json=None, timeout=None):
        return _FakeResponse({"choices": []})

    monkeypatch.setitem(sys_modules_requests(monkeypatch), "post", fake_post)

    with pytest.raises(RuntimeError, match="no choices"):
        build_engine("nous").transcribe(str(clip), "ru")


def _fake_time_slices(pairs):
    import contextlib

    from stt_engines.media import UploadPart

    @contextlib.contextmanager
    def fake(path, chunk_s):
        yield [UploadPart(p, offset) for p, offset in pairs]

    return fake


# --- registry and audio preparation ---------------------------------------


def test_paid_engines_are_registered_and_not_stubs():
    for key in ("elevenlabs", "openai", "nous"):
        assert key in ENGINES
        assert not ENGINES[key].is_stub


def test_status_says_no_api_key_until_the_key_is_set(monkeypatch):
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    assert engine_status(ENGINES["elevenlabs"]) == "no api key"

    monkeypatch.setenv("ELEVENLABS_API_KEY", "key-123")
    assert engine_status(ENGINES["elevenlabs"]) == "available"
    assert {e["key"]: e["status"] for e in catalog()}["elevenlabs"] == "available"


def test_upload_parts_passes_a_small_file_through(tmp_path):
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(b"\x00" * 1024)

    with upload_parts(str(clip), max_bytes=2048) as parts:
        assert [(p.path, p.offset_s) for p in parts] == [(str(clip), 0.0)]


@pytest.mark.skipif(not os.environ.get("STT_FFMPEG_TESTS"), reason="needs ffmpeg; set to enable")
def test_upload_parts_compresses_and_slices_real_audio(tmp_path):
    src = tmp_path / "tone.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=30",
         str(src)],
        check=True,
    )  # fmt: skip

    with upload_parts(str(src), max_bytes=40_000) as parts:
        assert len(parts) > 1
        assert parts[0].offset_s == 0.0
        assert parts[1].offset_s > 0.0
        assert all(os.path.getsize(p.path) <= 40_000 for p in parts)


def test_time_slices_passes_a_short_mp3_through(monkeypatch, tmp_path):
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(b"\x00" * 1024)
    monkeypatch.setattr(media, "audio_duration_s", lambda _path: 30.0)

    def no_encode(_src, _dst):
        raise AssertionError("a short mp3 must not be re-encoded")

    monkeypatch.setattr(media, "_encode_for_upload", no_encode)

    with time_slices(str(clip), chunk_s=120.0) as parts:
        assert [(p.path, p.offset_s) for p in parts] == [(str(clip), 0.0)]


def test_time_slices_re_encodes_a_short_non_mp3_clip(monkeypatch, tmp_path):
    # nous labels every slice "mp3"; a short m4a sent as-is would carry a false label
    clip = tmp_path / "voice.m4a"
    clip.write_bytes(b"\x00" * 1024)
    monkeypatch.setattr(media, "audio_duration_s", lambda _path: 30.0)
    encoded: list[tuple[str, str]] = []

    def fake_encode(src, dst):
        encoded.append((src, str(dst)))
        dst.write_bytes(b"mp3")
        return str(dst)

    monkeypatch.setattr(media, "_encode_for_upload", fake_encode)

    with time_slices(str(clip), chunk_s=120.0) as parts:
        assert len(parts) == 1
        assert parts[0].offset_s == 0.0
        assert parts[0].path.endswith(".mp3")
        assert encoded == [(str(clip), parts[0].path)]


@pytest.mark.skipif(not os.environ.get("STT_FFMPEG_TESTS"), reason="needs ffmpeg; set to enable")
def test_time_slices_turns_a_short_m4a_into_real_mp3(tmp_path):
    src = tmp_path / "tone.m4a"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=5",
         "-c:a", "aac", str(src)],
        check=True,
    )  # fmt: skip

    with time_slices(str(src), chunk_s=120.0) as parts:
        assert len(parts) == 1
        codec = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
             "stream=codec_name", "-of", "csv=p=0", parts[0].path],
            capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
        assert codec == "mp3"
