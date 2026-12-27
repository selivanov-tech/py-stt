"""TinyASR (Telegram's on-device recognizer) through its C API, loaded with ctypes.

The library and its models are GPL-3.0-or-later and are not part of this repository:
`make tinyasr` builds libtinyasr from crates.io and downloads the pinned models into the
git-ignored .tinyasr/. Until then the engine shows as "not installed".

Two traps the engine guards against. A language the model pack lacks is silently ignored
by TinyASR, which then recognizes in all of the pack's languages; and its choice between
languages is unreliable (ru comes back as uk, or as English gibberish). So every request
names exactly one language, it is checked against the pack before the run, and the
language TinyASR reports is checked after it: a mismatch is an error, not text in the
wrong language.

The library is built with panic = "abort": a bug inside it ends the whole worker process
instead of raising an exception here."""

from __future__ import annotations

import ctypes
import json
import os
import re
import sys
from pathlib import Path

from .base import PastTheEnd, Segment, STTEngine, Transcript, WindowTranscript, Word
from .media import PCM_SAMPLE_RATE, read_pcm, read_window

_ERR_LEN = 512
_MAX_INSTANCES = 4
# A name, never a path. Lower case only: on a case-insensitive disk EN-RU-UK is the same
# file under another name, and the worker keeps one pool per name.
_MODEL_NAME = re.compile(r"[a-z0-9_-]+")
_REPO_ROOT = Path(__file__).resolve().parent.parent


def _home() -> Path:
    return Path(os.getenv("TINYASR_HOME") or _REPO_ROOT / ".tinyasr")


def _lib_path() -> Path:
    suffix = "dylib" if sys.platform == "darwin" else "so"
    return Path(os.getenv("TINYASR_LIB") or _home() / "lib" / f"libtinyasr.{suffix}")


def _model_path(model: str) -> Path:
    return Path(os.getenv("TINYASR_MODEL") or _home() / "models" / f"{model}.tzf")


def _vad_path() -> Path:
    return Path(os.getenv("TINYASR_VAD") or _home() / "models" / "silero_vad.onnx")


class TinyASREngine(STTEngine):
    key = "tinyasr"
    default_model = "en-ru-uk"
    languages = "en-ru-uk pack: en, ru, uk (exactly one per request)"
    requirements = "make tinyasr  (Rust; downloads GPL-3.0 models into .tinyasr/)"
    # each instance has its own model handle and threads; ctypes releases the GIL during a
    # call, and the library shares nothing but a mutex-guarded pool of scratch buffers
    pooled = True

    @classmethod
    def installed(cls) -> bool:
        return all(p.is_file() for p in (_lib_path(), _model_path(cls.default_model), _vad_path()))

    @classmethod
    def pool_size(cls) -> int:
        raw = os.getenv("TINYASR_INSTANCES", "").strip() or "1"
        if not raw.isdecimal() or not 1 <= int(raw) <= _MAX_INSTANCES:
            raise ValueError(f"TINYASR_INSTANCES must be 1 to {_MAX_INSTANCES}, got {raw!r}")
        return int(raw)

    def __init__(self, model: str | None = None):
        super().__init__(model)
        if not _MODEL_NAME.fullmatch(self.model):
            raise ValueError(f"{self.model!r} is not a TinyASR model name, e.g. en-ru-uk")
        paths = (_lib_path(), _model_path(self.model), _vad_path())
        for path in paths:
            if not path.is_file():
                raise RuntimeError(f"tinyasr is not installed: {path} is missing (make tinyasr)")
        lib_path, model_path, vad_path = paths

        self._lib = _open_library(lib_path)
        asr, vad = model_path.read_bytes(), vad_path.read_bytes()
        err = ctypes.create_string_buffer(_ERR_LEN)
        self._models = self._lib.tinyasr_load(asr, len(asr), vad, len(vad), err, _ERR_LEN)
        if not self._models:
            reason = err.value.decode(errors="replace")
            raise RuntimeError(f"tinyasr could not load {model_path.name}: {reason}")
        self._lib.tinyasr_set_threads(
            self._models, _env_int("TINYASR_THREADS", _default_threads(self.pool_size()))
        )
        self._beam = _env_int("TINYASR_BEAM", 4)
        self.model_languages = [
            (self._lib.tinyasr_lang(self._models, i) or b"").decode()
            for i in range(self._lib.tinyasr_lang_count(self._models))
        ]
        self._default_lang = os.getenv("TINYASR_LANGS", "en")
        self._self_check()

    def __del__(self) -> None:
        models = getattr(self, "_models", None)
        if models:
            self._lib.tinyasr_free(models)
            self._models = None

    def transcribe(self, audio_path: str, language: str | None = None) -> Transcript:
        lang = self._language(language)
        pieces, detected = self._recognize(self._open(read_pcm(audio_path), lang), lang)
        segments = [_segment(piece) for piece in pieces]
        return Transcript(
            text=" ".join(s.text for s in segments), language=detected, segments=segments
        )

    def transcribe_window(
        self,
        audio_path: str,
        offset_s: float,
        duration_s: float,
        language: str | None = None,
        seek: bool = True,
    ) -> WindowTranscript:
        lang = self._language(language)
        window = read_window(audio_path, offset_s, duration_s, seek)
        if not window.count and offset_s > 0:
            raise PastTheEnd("the window starts after the end of the recording")
        audio_s, ended = window.count / PCM_SAMPLE_RATE, window.ended
        handle = self._open(window.samples, lang, window.count)
        del window  # the library has its own copy
        pieces, detected = self._recognize(handle, lang, offset_s)
        segments = [_segment(piece) for piece in pieces]
        return WindowTranscript(
            text=" ".join(s.text for s in segments),
            language=detected,
            segments=segments,
            words=[
                Word(round(w.start, 2), round(w.end, 2), w.text) for piece in pieces for w in piece
            ],
            audio_s=round(audio_s, 3),
            end_of_audio=ended,
        )

    def _language(self, language: str | None) -> str:
        """The one language to recognize in: the request's, else TINYASR_LANGS."""
        code = (language or self._default_lang).strip().lower()
        known = [lang.lower() for lang in self.model_languages]
        if "," in code:
            # measured: given "en,ru" a Russian clip comes back as English gibberish, and
            # "ru,uk" picks uk; TinyASR's choice between languages is not usable
            raise ValueError(f"tinyasr takes one language per request, got {code!r}")
        if code not in known:
            raise ValueError(
                f"tinyasr model {self.model} has no language {code or '(none)'!r}; "
                f"it knows {', '.join(known)}. Pass one of them explicitly: TinyASR would "
                "ignore an unknown code and guess among all of its languages"
            )
        return code

    def _open(self, samples: ctypes.Array, lang: str, count: int | None = None) -> int:
        """Hand the sound to the library, which copies it: the caller need not keep it."""
        n = len(samples) if count is None else count
        handle = self._lib.tinyasr_file_new(self._models, samples, n, lang.encode(), self._beam)
        if not handle:
            raise RuntimeError("tinyasr_file_new returned NULL")
        return handle

    def _recognize(
        self, handle: int, lang: str, offset_s: float = 0
    ) -> tuple[list[list[Word]], str]:
        """The words of each piece TinyASR cuts the sound into, and the language it reports."""
        try:
            pieces = []
            while (piece := self._lib.tinyasr_file_next(handle)) is not None:
                if words := _words(json.loads(piece), offset_s):
                    pieces.append(words)
            detected = (self._lib.tinyasr_file_lang(handle) or b"").decode().lower()
        finally:
            self._lib.tinyasr_file_free(handle)
        if detected != lang:
            raise RuntimeError(f"tinyasr answered in {detected or 'no language'!r}, not {lang!r}")
        return pieces, detected

    def _self_check(self) -> None:
        """Two seconds of silence must come back empty, in the requested language."""
        lang = self._language(None)
        silence = (ctypes.c_float * (2 * PCM_SAMPLE_RATE))()
        pieces, _ = self._recognize(self._open(silence, lang), lang)
        if pieces:
            raise RuntimeError(
                f"tinyasr self-check: silence gave text {_segment(pieces[0]).text!r}"
            )


def _words(piece: list[dict], offset_s: float) -> list[Word]:
    """One piece of tinyasr_file_next without its blanks, on the clock of the recording."""
    return [
        Word(float(w["start"]) + offset_s, float(w["end"]) + offset_s, w["text"].strip())
        for w in piece
        if (w.get("text") or "").strip()
    ]


def _segment(words: list[Word]) -> Segment:
    """The words of one piece, joined, timed by the first and the last."""
    return Segment(
        start=round(words[0].start, 2),
        end=round(words[-1].end, 2),
        text=" ".join(w.text for w in words),
    )


def _default_threads(instances: int) -> int:
    # the library's own measurements: about 2x on files with 4 threads on Apple Silicon.
    # Instances share those threads, so more of them do not take more of the machine.
    return max(1, min(4, os.cpu_count() or 1) // instances)


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    return int(value) if value else default


def _open_library(path: Path) -> ctypes.CDLL:
    """Load libtinyasr and declare the C signatures used here (include/tinyasr.h)."""
    lib = ctypes.CDLL(str(path))
    p, c = ctypes.c_void_p, ctypes.c_char_p
    size, u32 = ctypes.c_size_t, ctypes.c_uint32
    lib.tinyasr_load.restype = p
    lib.tinyasr_load.argtypes = [c, size, c, size, c, size]
    lib.tinyasr_free.argtypes = [p]
    lib.tinyasr_set_threads.argtypes = [p, u32]
    lib.tinyasr_lang_count.restype = u32
    lib.tinyasr_lang_count.argtypes = [p]
    lib.tinyasr_lang.restype = c
    lib.tinyasr_lang.argtypes = [p, u32]
    lib.tinyasr_file_new.restype = p
    lib.tinyasr_file_new.argtypes = [p, ctypes.POINTER(ctypes.c_float), size, c, u32]
    lib.tinyasr_file_next.restype = c
    lib.tinyasr_file_next.argtypes = [p]
    lib.tinyasr_file_lang.restype = c
    lib.tinyasr_file_lang.argtypes = [p]
    lib.tinyasr_file_free.argtypes = [p]
    return lib
