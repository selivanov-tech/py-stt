from __future__ import annotations

import os

from .base import Segment, STTEngine, Transcript
from .media import audio_duration_s

_ENDPOINT = "https://api.elevenlabs.io/v1/speech-to-text"
_MAX_UPLOAD_BYTES = 5 << 30  # documented limit: 5 GB in one request

# Scribe returns one entry per word; group them back into readable lines.
_SEGMENT_MIN_S = 8.0
_SEGMENT_MAX_S = 30.0
_SENTENCE_END = (".", "!", "?", "…")

_PRICE_USD_PER_HOUR = {"scribe_v2": 0.22, "scribe_v2_medical": 0.22, "scribe_v1": 0.40}


class ElevenLabsEngine(STTEngine):
    key = "elevenlabs"
    default_model = "scribe_v2"
    languages = "90+ incl. en, ru"
    requirements = "set ELEVENLABS_API_KEY (Scribe v2, $0.22/hour)"
    api_key_env = "ELEVENLABS_API_KEY"

    def transcribe(self, audio_path: str, language: str | None = None) -> Transcript:
        import requests

        api_key = os.environ.get(self.api_key_env or "", "").strip()
        if not api_key:
            raise RuntimeError(f"{self.api_key_env} is not set")

        size = os.path.getsize(audio_path)
        if size > _MAX_UPLOAD_BYTES:
            raise RuntimeError(f"{audio_path} is {size} bytes, over the 5 GB upload limit")

        data: dict[str, str] = {
            "model_id": self.model,
            "timestamps_granularity": "word",
            "diarize": "true" if _env_flag("ELEVENLABS_DIARIZE", True) else "false",
        }
        if language:
            data["language_code"] = language
        speakers = os.environ.get("ELEVENLABS_NUM_SPEAKERS", "").strip()
        if speakers:
            data["num_speakers"] = speakers

        with open(audio_path, "rb") as audio:
            resp = requests.post(
                _ENDPOINT,
                headers={"xi-api-key": api_key},
                data=data,
                files={"file": (os.path.basename(audio_path), audio)},
                timeout=_timeout_s(),
            )
        if resp.status_code != 200:
            raise RuntimeError(f"elevenlabs {resp.status_code}: {resp.text[:500]}")
        body = resp.json()

        return Transcript(
            text=(body.get("text") or "").strip(),
            language=body.get("language_code"),
            segments=_segments_from_words(body.get("words") or []),
            cost_usd=_estimated_cost(audio_path, self.model),
        )


def _segments_from_words(words: list[dict]) -> list[Segment]:
    segments: list[Segment] = []
    parts: list[str] = []
    start: float | None = None
    end = 0.0
    speaker: str | None = None

    def flush() -> None:
        nonlocal parts, start, speaker
        text = "".join(parts).strip()
        if text and start is not None:
            segments.append(Segment(round(start, 2), round(end, 2), text, speaker))
        parts, start, speaker = [], None, None

    for word in words:
        text = word.get("text") or ""
        if word.get("type") == "audio_event":
            continue
        word_speaker = word.get("speaker_id")
        if start is not None and speaker is not None and word_speaker != speaker:
            flush()
        if start is None:
            start = float(word.get("start") or 0.0)
            speaker = word_speaker
        parts.append(text)
        end = float(word.get("end") or end)
        length = end - start
        if length >= _SEGMENT_MAX_S or (
            length >= _SEGMENT_MIN_S and text.strip().endswith(_SENTENCE_END)
        ):
            flush()
    flush()
    return segments


def _estimated_cost(audio_path: str, model: str) -> float | None:
    """Scribe bills per hour of audio and returns no usage field, so this is
    computed from the duration, not reported by the API."""
    rate = _PRICE_USD_PER_HOUR.get(model)
    duration = audio_duration_s(audio_path)
    if rate is None or duration is None:
        return None
    return round(duration / 3600 * rate, 4)


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().lower() in ("1", "true", "yes")


def _timeout_s() -> float:
    return float(os.getenv("STT_CLOUD_TIMEOUT_S", "900"))
