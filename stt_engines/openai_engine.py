from __future__ import annotations

import os
from dataclasses import dataclass

from .base import Segment, STTEngine, Transcript
from .media import upload_parts

_ENDPOINT = "https://api.openai.com/v1/audio/transcriptions"
_MAX_UPLOAD_BYTES = 25 << 20  # documented limit: 25 MB per request


@dataclass(frozen=True)
class _ModelSpec:
    """What one transcription model accepts and how it is billed.

    Kept explicit per model because the API rejects fields a model does not
    support: only whisper-1 returns timestamps in verbose_json, only the diarize
    model accepts diarized_json, and the language hint is named `languages[]` on
    gpt-transcribe but `language` on the older models."""

    response_format: str
    language_field: str | None
    usd_per_minute: float | None = None
    usd_per_1m_input_tokens: float | None = None
    usd_per_1m_output_tokens: float | None = None


_MODELS = {
    "gpt-transcribe": _ModelSpec("json", "languages[]", usd_per_minute=0.0045),
    "gpt-4o-transcribe": _ModelSpec("json", "language", usd_per_minute=0.006),
    "gpt-4o-mini-transcribe": _ModelSpec("json", "language", usd_per_minute=0.003),
    "whisper-1": _ModelSpec("verbose_json", "language", usd_per_minute=0.006),
    "gpt-4o-transcribe-diarize": _ModelSpec(
        "diarized_json",
        None,  # the documented form fields for this model take no language hint
        usd_per_1m_input_tokens=2.5,
        usd_per_1m_output_tokens=10.0,
    ),
}


class OpenAIEngine(STTEngine):
    key = "openai"
    default_model = "gpt-transcribe"
    languages = "multilingual incl. en, ru"
    requirements = "set OPENAI_API_KEY (gpt-transcribe, $0.0045/minute)"
    api_key_env = "OPENAI_API_KEY"

    def transcribe(self, audio_path: str, language: str | None = None) -> Transcript:
        api_key = os.environ.get(self.api_key_env or "", "").strip()
        if not api_key:
            raise RuntimeError(f"{self.api_key_env} is not set")
        spec = _MODELS.get(self.model)
        if spec is None:
            known = ", ".join(_MODELS)
            raise RuntimeError(f"unknown openai model {self.model!r}. Known: {known}")

        texts: list[str] = []
        segments: list[Segment] = []
        detected: str | None = None
        cost = 0.0
        with upload_parts(audio_path, _MAX_UPLOAD_BYTES) as parts:
            for part in parts:
                body = self._post(api_key, spec, part.path, language)
                texts.append((body.get("text") or "").strip())
                segments += _segments(body, part.offset_s)
                detected = detected or _detected_language(body)
                cost += _cost(body, spec)

        return Transcript(
            text=" ".join(t for t in texts if t),
            language=detected,
            segments=segments,
            cost_usd=round(cost, 4) or None,
        )

    def _post(self, api_key: str, spec: _ModelSpec, path: str, language: str | None) -> dict:
        import requests

        data: list[tuple[str, str]] = [
            ("model", self.model),
            ("response_format", spec.response_format),
        ]
        if spec.response_format == "verbose_json":
            data.append(("timestamp_granularities[]", "segment"))
        if spec.response_format == "diarized_json":
            data.append(("chunking_strategy", "auto"))
        if language and spec.language_field:
            data.append((spec.language_field, language))

        with open(path, "rb") as audio:
            resp = requests.post(
                _ENDPOINT,
                headers={"Authorization": f"Bearer {api_key}"},
                data=data,
                files={"file": (os.path.basename(path), audio)},
                timeout=float(os.getenv("STT_CLOUD_TIMEOUT_S", "900")),
            )
        if resp.status_code != 200:
            raise RuntimeError(f"openai {resp.status_code}: {resp.text[:500]}")
        return resp.json()


def _segments(body: dict, offset_s: float) -> list[Segment]:
    out = []
    for raw in body.get("segments") or []:
        text = (raw.get("text") or "").strip()
        if not text:
            continue
        out.append(
            Segment(
                start=round(float(raw.get("start") or 0.0) + offset_s, 2),
                end=round(float(raw.get("end") or 0.0) + offset_s, 2),
                text=text,
                speaker=raw.get("speaker"),
            )
        )
    return out


def _detected_language(body: dict) -> str | None:
    languages = body.get("languages")  # gpt-transcribe: [{"code": "ru"}, ...]
    if languages:
        return languages[0].get("code")
    return body.get("language")  # whisper-1 verbose_json, spelled out ("russian")


def _cost(body: dict, spec: _ModelSpec) -> float:
    usage = body.get("usage") or {}
    seconds = usage.get("seconds")
    if spec.usd_per_minute is not None and seconds:
        return float(seconds) / 60 * spec.usd_per_minute
    if spec.usd_per_1m_input_tokens is not None:
        input_tokens = float(usage.get("input_tokens") or 0)
        output_tokens = float(usage.get("output_tokens") or 0)
        return input_tokens / 1e6 * spec.usd_per_1m_input_tokens + output_tokens / 1e6 * (
            spec.usd_per_1m_output_tokens or 0.0
        )
    if spec.usd_per_minute is not None and body.get("duration"):
        return float(body["duration"]) / 60 * spec.usd_per_minute
    return 0.0
