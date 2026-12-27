import json
import shutil
import weakref
from concurrent.futures import ThreadPoolExecutor
from ctypes import c_float

import pytest
from fastapi.testclient import TestClient

from stt_engines import build_engine, engine_status
from stt_engines import tinyasr_engine as tinyasr
from stt_engines.base import PastTheEnd
from stt_engines.media import Window
from stt_engines.tinyasr_engine import TinyASREngine
from stt_worker import app as worker


class FakeLib:
    """Stands in for libtinyasr: answers file_new / file_next like the C API does."""

    def __init__(self, pieces=(), reported_lang=None, silence_text=False, load_error=None):
        self.pieces = list(pieces)
        self.reported_lang = reported_lang
        self.silence_text = silence_text
        self.load_error = load_error
        self.langs = ["en", "ru", "uk"]
        self.files: list[tuple[int, bytes, int]] = []  # (samples, langs, beam) per file_new
        self.threads = None
        self._queue: list[bytes] = []
        self._lang = b""

    def tinyasr_load(self, asr, asr_len, vad, vad_len, err, err_len):
        if self.load_error:
            err.value = self.load_error
            return None
        self.loaded = (asr, vad)
        return 1

    def tinyasr_set_threads(self, models, n):
        self.threads = n

    def tinyasr_lang_count(self, models):
        return len(self.langs)

    def tinyasr_lang(self, models, i):
        return self.langs[i].encode()

    def tinyasr_file_new(self, models, samples, n, langs, beam):
        self.files.append((n, langs, beam))
        silent = not any(samples[i] for i in range(n))
        pieces = [[{"text": "uh", "start": 0.1, "end": 0.2}]] if self.silence_text else []
        self._queue = [json.dumps(p).encode() for p in (pieces if silent else self.pieces)]
        self._lang = (self.reported_lang or langs.decode()).encode()
        return 2

    def tinyasr_file_next(self, handle):
        return self._queue.pop(0) if self._queue else None

    def tinyasr_file_lang(self, handle):
        return self._lang

    def tinyasr_file_free(self, handle):
        pass

    def tinyasr_free(self, models):
        pass


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A .tinyasr/ with placeholder files, so the engine counts as installed."""
    for name in ("lib/libtinyasr.dylib", "lib/libtinyasr.so", "models/en-ru-uk.tzf"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "models/silero_vad.onnx").write_bytes(b"vad")
    monkeypatch.setenv("TINYASR_HOME", str(tmp_path))
    for name in ("LIB", "MODEL", "VAD", "LANGS", "THREADS", "INSTANCES"):
        monkeypatch.delenv(f"TINYASR_{name}", raising=False)
    monkeypatch.setattr(tinyasr, "read_pcm", lambda path: (c_float * 4)(0.1, -0.2, 0.3, 0.0))
    return tmp_path


def _engine(monkeypatch, lib):
    monkeypatch.setattr(tinyasr, "_open_library", lambda path: lib)
    return build_engine("tinyasr")


def test_pieces_become_timed_segments(home, monkeypatch):
    def word(text, start, end):
        return {"text": text, "start": start, "end": end}

    lib = FakeLib(
        pieces=[
            [word("Hello,", 0.521, 0.9), word("world.", 0.9, 1.304)],
            [],
            [word("\n", 1.4, 1.4)],
            [word("Second", 2.0, 2.5), word("line.", 2.5, 2.9)],
        ]
    )
    out = _engine(monkeypatch, lib).transcribe("clip.wav", "en")

    assert out.text == "Hello, world. Second line."
    assert out.language == "en"
    assert [(s.start, s.end, s.text) for s in out.segments] == [
        (0.52, 1.3, "Hello, world."),
        (2.0, 2.9, "Second line."),
    ]
    assert lib.loaded == (b"x", b"vad")  # the model and the VAD go in as bytes


def test_language_comes_from_the_request_then_env(home, monkeypatch):
    monkeypatch.setenv("TINYASR_LANGS", "uk")
    monkeypatch.setenv("TINYASR_BEAM", "1")
    monkeypatch.setenv("TINYASR_THREADS", "3")
    lib = FakeLib(pieces=[[{"text": "так", "start": 0.0, "end": 0.3}]])
    engine = _engine(monkeypatch, lib)

    assert engine.transcribe("clip.wav", "RU").language == "ru"
    assert engine.transcribe("clip.wav").language == "uk"
    assert [(langs, beam) for _, langs, beam in lib.files[1:]] == [(b"ru", 1), (b"uk", 1)]
    assert lib.threads == 3


@pytest.mark.parametrize(
    ("cpus", "instances", "threads"),
    [(12, "", 4), (12, "1", 4), (12, "2", 2), (12, "3", 1), (12, "4", 1), (2, "1", 2), (1, "4", 1)],
)
def test_default_threads_are_shared_between_instances(home, monkeypatch, cpus, instances, threads):
    monkeypatch.setattr(tinyasr.os, "cpu_count", lambda: cpus)
    monkeypatch.setenv("TINYASR_INSTANCES", instances)
    lib = FakeLib()
    _engine(monkeypatch, lib)
    assert lib.threads == threads
    assert TinyASREngine.pool_size() == int(instances or 1)


def test_threads_setting_overrides_the_default(home, monkeypatch):
    monkeypatch.setenv("TINYASR_INSTANCES", "4")
    monkeypatch.setenv("TINYASR_THREADS", "3")
    lib = FakeLib()
    _engine(monkeypatch, lib)
    assert lib.threads == 3


@pytest.mark.parametrize("value", ["0", "5", "-1", "two"])
def test_instances_outside_1_to_4_are_an_error(monkeypatch, value):
    monkeypatch.setenv("TINYASR_INSTANCES", value)
    with pytest.raises(ValueError, match="TINYASR_INSTANCES"):
        TinyASREngine.pool_size()


@pytest.mark.parametrize(
    "model",
    ["./en-ru-uk", "../models/en-ru-uk", "x/../en-ru-uk", "..\\en-ru-uk", "EN-RU-UK", "a\n"],
)
def test_a_model_name_is_never_a_path(home, monkeypatch, model):
    # each of these could open the file of the default model under another cache key
    monkeypatch.setattr(tinyasr, "_open_library", lambda path: FakeLib())
    monkeypatch.setattr(worker, "_cache", {})
    client = TestClient(worker.app)
    for body in ({"engine": "tinyasr", "model": model}, {"engine": f"tinyasr:{model}"}):
        r = client.post("/transcribe", json={**body, "audio_path": "x.wav"})
        assert r.status_code == 400
        assert "is not a TinyASR model name" in r.json()["detail"]
    assert client.get("/health").json()["loaded"] == []


def test_default_language_is_english(home, monkeypatch):
    lib = FakeLib(pieces=[[{"text": "hi", "start": 0.0, "end": 0.3}]])
    assert _engine(monkeypatch, lib).transcribe("clip.wav").language == "en"
    assert lib.files[-1][1:] == (b"en", 4)


@pytest.mark.parametrize("language", ["kk", "auto", "en,ru"])
def test_language_is_checked_before_the_run(home, monkeypatch, language):
    lib = FakeLib(pieces=[[{"text": "hi", "start": 0.0, "end": 0.3}]])
    engine = _engine(monkeypatch, lib)
    runs = len(lib.files)

    with pytest.raises(ValueError):
        engine.transcribe("clip.wav", language)
    assert len(lib.files) == runs  # TinyASR never saw the request


def test_language_tinyasr_reports_is_checked_after_the_run(home, monkeypatch):
    lib = FakeLib(pieces=[[{"text": "так", "start": 0.0, "end": 0.3}]])
    engine = _engine(monkeypatch, lib)
    lib.reported_lang = "uk"

    with pytest.raises(RuntimeError, match="'uk', not 'ru'"):
        engine.transcribe("clip.wav", "ru")


def test_self_check_rejects_text_from_silence(home, monkeypatch):
    with pytest.raises(RuntimeError, match="self-check"):
        _engine(monkeypatch, FakeLib(silence_text=True))


def test_load_failure_reports_the_reason(home, monkeypatch):
    with pytest.raises(RuntimeError, match="bad magic"):
        _engine(monkeypatch, FakeLib(load_error=b"bad magic"))


def test_not_installed_without_the_built_library(tmp_path, monkeypatch):
    monkeypatch.setenv("TINYASR_HOME", str(tmp_path))
    for name in ("TINYASR_LIB", "TINYASR_MODEL", "TINYASR_VAD"):
        monkeypatch.delenv(name, raising=False)

    assert engine_status(TinyASREngine) == "not installed"
    with pytest.raises(RuntimeError, match="make tinyasr"):
        build_engine("tinyasr")


def test_installed_when_library_and_models_are_there(home):
    assert engine_status(TinyASREngine) == "available"


def _window_of(count, ended):
    samples = (c_float * 16000)(*[0.1] * 16000)
    return lambda path, offset_s, duration_s, seek: Window(samples, count, ended)


def test_a_window_counts_its_times_from_the_start_of_the_recording(home, monkeypatch):
    lib = FakeLib(
        pieces=[
            [
                {"text": "Hello,", "start": 0.52, "end": 0.9},
                {"text": " ", "start": 0.9, "end": 0.9},
                {"text": "world.", "start": 0.9, "end": 1.3},
            ],
            [{"text": "Again.", "start": 2.0, "end": 2.5}],
        ]
    )
    engine = _engine(monkeypatch, lib)
    monkeypatch.setattr(tinyasr, "read_window", _window_of(8000, ended=False))
    out = engine.transcribe_window("clip.wav", 110, 120, "ru")

    assert [(w.start, w.end, w.text) for w in out.words] == [
        (110.52, 110.9, "Hello,"),
        (110.9, 111.3, "world."),
        (112.0, 112.5, "Again."),
    ]
    assert [(s.start, s.end) for s in out.segments] == [(110.52, 111.3), (112.0, 112.5)]
    assert out.text == "Hello, world. Again."
    assert (out.audio_s, out.end_of_audio, out.language) == (0.5, False, "ru")
    assert lib.files[-1][0] == 8000  # only the samples that hold sound


def test_a_window_past_the_end_is_an_error_but_an_empty_recording_is_not(home, monkeypatch):
    engine = _engine(monkeypatch, FakeLib())
    monkeypatch.setattr(tinyasr, "read_window", _window_of(0, ended=True))
    with pytest.raises(PastTheEnd):
        engine.transcribe_window("clip.wav", 110, 120, "ru")
    out = engine.transcribe_window("clip.wav", 0, 120, "ru")
    assert (out.text, out.words, out.end_of_audio) == ("", [], True)


def test_our_copy_of_the_sound_is_gone_while_the_library_works(home, monkeypatch):
    """The library copies the sound; a second copy of a long recording would stay for minutes."""
    lib = FakeLib(pieces=[[{"text": "hi", "start": 0.0, "end": 0.3}]])
    engine = _engine(monkeypatch, lib)
    sounds, alive = [], []

    def sound(*_args):
        samples = (c_float * 4)(0.1, -0.2, 0.3, 0.0)
        sounds.append(weakref.ref(samples))
        return samples

    real_next = lib.tinyasr_file_next
    monkeypatch.setattr(
        lib, "tinyasr_file_next", lambda h: alive.append(sounds[-1]() is not None) or real_next(h)
    )
    monkeypatch.setattr(tinyasr, "read_pcm", sound)
    monkeypatch.setattr(tinyasr, "read_window", lambda *args: Window(sound(), 4, True))
    engine.transcribe("clip.wav", "ru")
    engine.transcribe_window("clip.wav", 0, 1, "ru")
    assert alive == [False] * 4


# --- real library: needs `make tinyasr` and `make tinyasr-sample`, skipped otherwise ---

_SAMPLE = tinyasr._REPO_ROOT / ".tinyasr" / "samples" / "librispeech-en.flac"


@pytest.mark.skipif(
    not (TinyASREngine.installed() and _SAMPLE.is_file() and shutil.which("ffmpeg")),
    reason="needs make tinyasr, make tinyasr-sample and ffmpeg",
)
def test_real_library_on_a_librispeech_clip():
    # LibriSpeech test-clean 1089-134686-0000, 10.4 s
    engine = build_engine("tinyasr")
    out = engine.transcribe(str(_SAMPLE), "en")

    assert out.language == "en"
    words = out.text.lower()
    for phrase in ("he hoped there would be stew for dinner", "carrots", "mutton"):
        assert phrase in words
    assert out.segments
    assert 0 <= out.segments[0].start < out.segments[-1].end <= 10.5
    with pytest.raises(ValueError):
        engine.transcribe(str(_SAMPLE), "de")


@pytest.mark.skipif(
    not (TinyASREngine.installed() and _SAMPLE.is_file() and shutil.which("ffmpeg")),
    reason="needs make tinyasr, make tinyasr-sample and ffmpeg",
)
def test_real_instances_give_the_same_text_in_parallel(monkeypatch):
    monkeypatch.setenv("TINYASR_INSTANCES", "2")
    engines = [build_engine("tinyasr") for _ in range(TinyASREngine.pool_size())]
    alone = engines[0].transcribe(str(_SAMPLE), "en")
    with ThreadPoolExecutor(2) as pool:
        together = list(pool.map(lambda e: e.transcribe(str(_SAMPLE), "en"), engines))
    assert together == [alone, alone]


@pytest.mark.skipif(
    not (TinyASREngine.installed() and _SAMPLE.is_file() and shutil.which("ffmpeg")),
    reason="needs make tinyasr, make tinyasr-sample and ffmpeg",
)
def test_real_library_times_the_words_of_a_window_like_those_of_the_whole():
    engine = build_engine("tinyasr")
    whole = engine.transcribe_window(str(_SAMPLE), 0, 60, "en")
    assert whole.end_of_audio and whole.text == engine.transcribe(str(_SAMPLE), "en").text
    late = engine.transcribe_window(str(_SAMPLE), 3, 60, "en")
    times = {w.text: w.start for w in whole.words}
    shared = [abs(w.start - times[w.text]) for w in late.words[3:] if w.text in times]
    assert len(shared) > 8 and max(shared) < 0.5
