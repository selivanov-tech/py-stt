"""Transcription through Nous Portal, an OpenAI-compatible LLM gateway.

The gateway has no /audio/transcriptions route — it answers 404 — so this engine
asks an audio-capable chat model to transcribe instead. That buys a wide model
catalogue and an exact per-request cost, and costs the two things a real ASR API
gives: there are no word timestamps and no speaker labels, and a chat model may
tidy up filler or paraphrase rather than transcribe verbatim. Timestamps here are
only as precise as NOUS_CHUNK_SECONDS, because each slice is dated by its own
position in the recording."""

from __future__ import annotations

import base64
import os

from .base import Segment, STTEngine, Transcript
from .media import time_slices

_DEFAULT_BASE_URL = "https://inference-api.nousresearch.com/v1"
_DEFAULT_CHUNK_S = 120.0

_PROMPT = (
    "Transcribe this audio verbatim. Output only the transcript text: no commentary, "
    "no summary, no translation, no speaker labels. Keep the original wording and language."
)


class NousEngine(STTEngine):
    key = "nous"
    default_model = "mistralai/voxtral-small-24b-2507"
    languages = "model-dependent; Voxtral and gpt-audio handle en, ru"
    requirements = "set NOUS_API_KEY (chat models with audio input; no timestamps)"
    api_key_env = "NOUS_API_KEY"

    def transcribe(self, audio_path: str, language: str | None = None) -> Transcript:
        api_key = os.environ.get(self.api_key_env or "", "").strip()
        if not api_key:
            raise RuntimeError(f"{self.api_key_env} is not set")

        chunk_s = float(os.getenv("NOUS_CHUNK_SECONDS", str(_DEFAULT_CHUNK_S)))
        segments: list[Segment] = []
        cost = 0.0
        with time_slices(audio_path, chunk_s) as parts:
            for part in parts:
                text, part_cost = self._transcribe_part(api_key, part.path, language)
                cost += part_cost
                if text:
                    segments.append(
                        Segment(
                            start=round(part.offset_s, 2),
                            end=round(part.offset_s + chunk_s, 2),
                            text=text,
                        )
                    )

        return Transcript(
            text=" ".join(s.text for s in segments),
            language=language,  # a chat model reports no detected language
            segments=segments,
            cost_usd=round(cost, 6) or None,
        )

    def _transcribe_part(self, api_key: str, path: str, language: str | None) -> tuple[str, float]:
        import requests

        prompt = os.getenv("NOUS_TRANSCRIBE_PROMPT", _PROMPT)
        if language:
            prompt = f"{prompt} The language is {language}."
        with open(path, "rb") as audio:
            encoded = base64.b64encode(audio.read()).decode()

        resp = requests.post(
            f"{_base_url()}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "input_audio",
                                "input_audio": {"data": encoded, "format": "mp3"},
                            },
                        ],
                    }
                ],
            },
            timeout=float(os.getenv("STT_CLOUD_TIMEOUT_S", "900")),
        )
        if resp.status_code != 200:
            raise RuntimeError(f"nous {resp.status_code}: {resp.text[:500]}")
        body = resp.json()
        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError(f"nous returned no choices: {str(body)[:300]}")
        text = (choices[0].get("message", {}).get("content") or "").strip()
        cost = float((body.get("usage") or {}).get("cost") or 0.0)
        return text, cost


def _base_url() -> str:
    return os.getenv("NOUS_BASE_URL", _DEFAULT_BASE_URL).rstrip("/")
