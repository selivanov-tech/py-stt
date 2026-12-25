"""Send recordings to a go-stt service at several concurrency levels and time it.

The output holds numbers only. Transcripts, file names, error texts, the service URL and
the token are never written: the recordings may be private, and an error can quote them.

STT_TOKEN, when set, is sent as `Authorization: Bearer <token>`. It is an environment
variable and not an option, so that it stays out of the process list and shell history.
"""

from __future__ import annotations

import argparse
import base64
import functools
import json
import os
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import requests

from stt_engines.media import audio_duration_s

# the service is full and says "later": expected under load, counted apart from failures
_REFUSED = {429, 503}


@dataclass
class Clip:
    audio_base64: str
    duration_s: float


@dataclass
class Reply:
    status: str  # the HTTP status, or the exception type when there was no answer
    latency_s: float
    audio_s: float

    @property
    def outcome(self) -> str:
        if self.status == "200":
            return "ok"
        return "refused" if self.status in map(str, _REFUSED) else "failed"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="stt_eval.loadtest",
        description="Measure latency and throughput of go-stt; no transcript is stored",
    )
    parser.add_argument("audio", nargs="+", help="local audio files (any format ffmpeg reads)")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="go-stt base URL")
    parser.add_argument("--levels", default="1,2,4,8", help="parallel requests, comma list")
    parser.add_argument("--repeat", type=int, default=1, help="times each level sends the list")
    parser.add_argument("--engine", default=None, help="engine spec; default: the service's own")
    parser.add_argument("--language", default=None, help="language of the recordings, e.g. ru")
    parser.add_argument("--timeout", type=float, default=600, help="seconds for one request")
    parser.add_argument("--out", default=None, help="output folder (default: runs/loadtest/...)")
    args = parser.parse_args(argv)

    try:
        levels = [int(x) for x in args.levels.split(",") if x.strip()]
    except ValueError:
        levels = []
    if not levels or min(levels) < 1 or args.repeat < 1:
        parser.error("--levels needs positive numbers, --repeat at least 1")
    clips = []
    for index, name in enumerate(args.audio, 1):
        path = Path(name).expanduser()
        duration = audio_duration_s(str(path)) if path.is_file() else None
        if not duration:
            parser.error(f"audio file {index} is missing or has no readable duration")
        clips.append(Clip(base64.b64encode(path.read_bytes()).decode(), duration))

    token = os.getenv("STT_TOKEN", "").strip()
    if not (token.isascii() and token.isprintable()):
        parser.error("STT_TOKEN has characters an HTTP header cannot carry")
    url = args.url.rstrip("/") + "/v1/transcribe"
    options = {"engine": args.engine, "language": args.language}
    fields = {key: value for key, value in options.items() if value}

    send = functools.partial(_send, url, fields=fields, timeout=args.timeout, token=token)

    # the first request may load the model: keep that out of the numbers
    warmup = send(clips[0])
    if warmup.outcome != "ok":
        print(f"warm-up request got {warmup.status}: nothing measured")
        return 1

    rows = []
    for level in levels:
        rows.append(run_level(send, clips, level, args.repeat))
        print(_line(rows[-1]), flush=True)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) if args.out else Path("runs/loadtest") / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {"clips": len(clips), "repeat": args.repeat, **fields, "levels": rows}
    (out_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(render_summary(result), encoding="utf-8")
    print(f"saved to {out_dir}")
    return 1 if any(row["failed"] for row in rows) else 0


def run_level(
    send: Callable[[Clip], Reply], clips: Sequence[Clip], level: int, repeat: int
) -> dict:
    """Keep `level` requests in flight until the list is sent `repeat` times."""
    batch = list(clips) * repeat
    while len(batch) < level:  # a short list would never reach the level
        batch += clips
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=level) as pool:
        replies = list(pool.map(send, batch))
    return summarize(level, replies, time.perf_counter() - started)


def summarize(level: int, replies: Sequence[Reply], wall_s: float) -> dict:
    ok = [r for r in replies if r.outcome == "ok"]
    outcomes = Counter(r.outcome for r in replies)
    latencies = [r.latency_s for r in ok]
    return {
        "parallel": level,
        "requests": len(replies),
        "ok": outcomes["ok"],
        "refused": outcomes["refused"],
        "failed": outcomes["failed"],
        "median_s": round(statistics.median(latencies), 3) if ok else None,
        "worst_s": round(max(latencies), 3) if ok else None,
        "wall_s": round(wall_s, 3),
        "audio_s_per_wall_s": round(sum(r.audio_s for r in ok) / wall_s, 2) if ok else 0.0,
        "statuses": dict(sorted(Counter(r.status for r in replies).items())),
    }


def render_summary(result: dict) -> str:
    lines = [
        "# STT load test",
        "",
        f"- clips: {result['clips']}, list sent {result['repeat']} time(s) per level",
        f"- engine: {result.get('engine', 'service default')}, "
        f"language: {result.get('language', 'service default')}",
        "- latency and audio per wall second count successful requests only",
        "",
        "| parallel | requests | ok | refused | failed | median s | worst s | audio s / wall s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in result["levels"]:
        lines.append(
            f"| {row['parallel']} | {row['requests']} | {row['ok']} | {row['refused']} "
            f"| {row['failed']} | {_num(row['median_s'])} | {_num(row['worst_s'])} "
            f"| {row['audio_s_per_wall_s']} |"
        )
    return "\n".join(lines) + "\n"


def _send(url: str, clip: Clip, *, fields: dict, timeout: float, token: str = "") -> Reply:
    def authorize(request: requests.PreparedRequest) -> requests.PreparedRequest:
        if token:
            request.headers["Authorization"] = f"Bearer {token}"
        return request

    body = {"audio_base64": clip.audio_base64, **fields}
    started = time.perf_counter()
    try:
        # auth=, not headers=: a matching ~/.netrc entry would replace the header
        response = requests.post(url, json=body, timeout=timeout, auth=authorize)
        status = str(response.status_code)
    except requests.RequestException as exc:
        status = type(exc).__name__  # the message would name the service
    return Reply(status, time.perf_counter() - started, clip.duration_s)


def _line(row: dict) -> str:
    return (
        f"parallel {row['parallel']}: {row['ok']} ok, {row['refused']} refused, "
        f"{row['failed']} failed, median {_num(row['median_s'])} s, "
        f"worst {_num(row['worst_s'])} s, {row['audio_s_per_wall_s']} audio s per wall s"
    )


def _num(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


if __name__ == "__main__":
    sys.exit(main())
