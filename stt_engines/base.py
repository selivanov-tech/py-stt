from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Segment:
    start: float  # seconds from the start of the audio
    end: float
    text: str
    speaker: str | None = None  # only engines that diarize fill this


@dataclass
class Transcript:
    text: str
    language: str | None = None  # language the engine detected (None if it can't)
    segments: list[Segment] = field(default_factory=list)
    cost_usd: float | None = None  # what the provider billed, for paid engines


@dataclass
class Word:
    start: float  # seconds from the start of the recording
    end: float
    text: str


@dataclass
class WindowTranscript(Transcript):
    """A window of a recording. All times count from the start of the whole recording."""

    words: list[Word] = field(default_factory=list)
    audio_s: float = 0.0  # seconds of sound the window really held
    end_of_audio: bool = True  # the recording has no sound after the window


class PastTheEnd(ValueError):
    """The window starts where the recording has no sound any more."""


class STTEngine(ABC):
    """One speech-to-text model. Subclasses keep heavy imports inside
    __init__/transcribe so a missing library never breaks the whole tool."""

    key: str = ""
    default_model: str = ""
    requirements: str = ""  # how to install / enable this engine
    languages: str = "en, ru"
    probe_module: str | None = None  # import name used to check availability
    api_key_env: str | None = None  # env var a paid engine needs before it can run
    is_stub: bool = False
    # True: the worker runs pool_size() instances side by side, one request on each.
    # False: every request takes the worker's one global lock.
    pooled: bool = False

    def __init__(self, model: str | None = None):
        self.model = model or self.default_model

    @classmethod
    def installed(cls) -> bool | None:
        """Engines installed outside pip (a built library, downloaded models) report here
        whether they are; None means probe_module decides."""
        return None

    @classmethod
    def pool_size(cls) -> int:
        """Instances the worker loads, each with its own model; only pooled engines
        may answer more than 1."""
        return 1

    @abstractmethod
    def transcribe(self, audio_path: str, language: str | None = None) -> Transcript: ...

    def transcribe_window(
        self,
        audio_path: str,
        offset_s: float,
        duration_s: float,
        language: str | None = None,
        seek: bool = True,
    ) -> WindowTranscript:
        """Recognize only [offset_s, offset_s + duration_s) of the recording. The memory a call
        takes must depend on duration_s, not on the length of the recording."""
        raise NotImplementedError(f"{self.key} cannot recognize a window of a recording")

    @property
    def label(self) -> str:
        return f"{self.key}:{self.model}" if self.model else self.key
