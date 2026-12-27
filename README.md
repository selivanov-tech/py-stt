# py-stt

The Python half of **stt-service**: speech-to-text model adapters behind one interface, a thin FastAPI model worker that the Go service ([go-stt](https://github.com/selivanov-tech/go-stt)) calls, and an offline eval harness that scores engines on your own recordings and logs to MLflow. Python owns the models; everything else (API, queue, job store, supervision) is Go.

[![CI](https://github.com/selivanov-tech/py-stt/actions/workflows/ci.yml/badge.svg)](https://github.com/selivanov-tech/py-stt/actions/workflows/ci.yml)

Python **3.11** (pinned in `.python-version`: the ML wheels — mlx, numba, ctranslate2 — have no newer builds), managed with **uv**.

## Status

**Engines, worker and eval harness are built and tested; MLX Whisper and Parakeet run on real recordings.** faster-whisper, MLX Whisper, Parakeet (MLX) and TinyASR are real local adapters, and all four return timed segments. Three paid cloud adapters are real as well — ElevenLabs Scribe, the OpenAI transcription API, and audio-capable chat models through Nous Portal — and each reports what the provider billed. `stt_eval.compare` runs several engines on one recording side by side. The scored eval on hand-transcribed EN/RU clips is still the next step. Four engines are registered as explicit stubs (they answer `501` from the worker and show as `stub` in `--list-engines`).

## Packages

```
stt_engines/   model adapters — shared by the worker and the eval
stt_worker/    FastAPI worker: POST /transcribe, GET /health, GET /version
stt_eval/      offline eval: manifest → engines → WER/CER/similarity → MLflow; compare: one recording, many engines; loadtest: go-stt under load
native/        Rust build of the TinyASR C library (make tinyasr; the library and models are not committed)
tests/         pytest, no models needed
```

### `stt_engines`

One abstract base, `STTEngine`, with `key`, `default_model`, `requirements`, `languages`, `probe_module`, `api_key_env`, `is_stub`, `installed()` (for engines installed outside pip, such as a built library with downloaded models) and `transcribe(audio_path, language) -> Transcript(text, language, segments, cost_usd)`; a `Segment` is `start`, `end` (seconds), `text` and `speaker` (only engines that diarize fill it). Heavy imports stay inside `__init__` / `transcribe`, so a missing library never breaks the whole tool. `build_engine("mlx_whisper:large-v3")` parses `key[:model]`; `catalog()` lists every engine with its status (`available`, `not installed`, `no api key`, `stub`, `built-in`) for the worker's `/health` and `--list-engines`. An engine with `api_key_env` is paid: it reads its key from the environment and reports `no api key` until that variable is set, so a missing key shows up in the catalog instead of failing mid-run.

| key | type | status | notes |
|---|---|---|---|
| `mock` | built-in | ready | echoes a fake transcript; no models, used for wiring and tests |
| `faster_whisper` | local, CPU | ready | `FASTER_WHISPER_DEVICE` / `FASTER_WHISPER_COMPUTE` (default `cpu` / `int8`), default model `large-v3` |
| `mlx_whisper` | local, Apple Silicon | ready | short names map to `mlx-community/*` repos; default `large-v3-turbo`; any HF repo accepted; one language per file (the hint, or detected from the first 30 s); `MLX_WHISPER_CONDITION_ON_PREVIOUS_TEXT=false` breaks repetition loops on long files |
| `parakeet_mlx` | local, Apple Silicon | ready | `tdt-0.6b-v3` (default; 25 European languages incl. English and Russian, detects the language itself) or `tdt-0.6b-v2` (English); files longer than `PARAKEET_CHUNK_SECONDS` (120) are chunked with `PARAKEET_OVERLAP_SECONDS` (15); `<unk>` tokens are removed from the text, and the audio gets up to 7 ms of trailing zeros so parakeet-mlx's STFT never reads past its buffer (stale `inf` there once turned whole clips into `<unk>` runs) |
| `tinyasr` | local, CPU (macOS, Linux) | ready, built separately | Telegram's TinyASR through its C API (ctypes); pack `en-ru-uk`; **exactly one language per request** (the request's `language`, else `TINYASR_LANGS`, default `en`); not part of the repo: `make tinyasr` builds and downloads it, see [TinyASR](#tinyasr) |
| `elevenlabs` | cloud, paid | ready | Scribe: `scribe_v2` (default), `scribe_v2_medical`, `scribe_v1`; $0.22/hour, 5 GB per request; word timestamps grouped back into lines, speaker labels unless `ELEVENLABS_DIARIZE=false`; the cost is computed from the duration because the API reports no usage |
| `openai` | cloud, paid | ready | `gpt-transcribe` (default, $0.0045/min, **returns no timestamps**), `whisper-1` (timed segments), `gpt-4o-transcribe-diarize` (segments with speakers, billed per audio token), `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`; 25 MB per request, so larger audio is re-encoded to 16 kHz mono mp3 and sliced only if that is still too big; the cost comes from the response's `usage` |
| `nous` | cloud, paid | ready | Nous Portal has no `/audio/transcriptions` route (it answers 404), so this asks an audio-capable **chat** model instead: `mistralai/voxtral-small-24b-2507` (default), `openai/gpt-audio`, `openai/gpt-audio-mini`. Cost is exact — the gateway reports it per request. **No word timestamps and no speakers**: the audio is cut into `NOUS_CHUNK_SECONDS` (120) slices and each slice is dated by its own position, so timestamps are only that precise. `NOUS_TRANSCRIBE_PROMPT` overrides the instruction |
| `whisper_cpp` | local | stub | |
| `apple_speech` | local, macOS | stub | needs a small Swift helper |
| `deepgram` · `assemblyai` | cloud | stub | no account yet |

The same engine code serves the worker and the eval, so the model that wins the eval is the one the worker runs.

### `stt_worker`

- `GET /health` → registered engines, which ones are loaded, `catalog` with each engine's status, and `pools`: for each pooled engine, its loaded `instances` (0 until it loads) and how many are `busy`.
- `GET /version` → `{commit, build_time}` from `APP_VERSION` and `BUILD_TIME`, which the image bakes in (`unknown` otherwise).
- `POST /transcribe` with `{engine, model?, language?, audio_path | audio_url}` → `{text, engine, model, latency_ms, detected_language, audio_duration_s, cost_usd, segments}`. `audio_duration_s` comes from `ffprobe` (`null` without it); `latency_ms` counts inference only, not the wait for the lock; `cost_usd` is `null` for local engines.
- Engines are **cached by spec**: a model loads once and is reused, however the request names it: `tinyasr`, `tinyasr` with `model: en-ru-uk` and `tinyasr:en-ru-uk` are one. Two different models in one request → `400`. **One lock covers loading and inference**: local models share one GPU and MLX is not safe to drive from several threads, so concurrent requests run one after another.
- **TinyASR is the exception**: it has a pool of `TINYASR_INSTANCES` instances (1–4, default 1), each with its own loaded model. A request takes a free instance, the others wait; the global lock is not involved. All instances load together.
- `STT_PRELOAD` (comma list, e.g. `tinyasr`) loads engines at start instead of at first use; an engine that fails to load stops the start.
- `STT_MAX_AUDIO_SECONDS` (default: no cap) is the longest recording. Longer audio is refused with `413` before any transcription. The length is the number of decoded samples, counted up to one second past the cap, because headers and timestamps can be wrong; audio that cannot be decoded gets `400`.
- `STT_MAX_CALL_SECONDS` (default: the cap above) is the longest recording a call **without a window** takes. Such a call holds the whole decoded sound in memory (230 MB per hour, twice that for a moment), so with a high `STT_MAX_AUDIO_SECONDS` set this one as well.
- `STT_AUDIO_ROOT` (default: any path) is the only folder `audio_path` may point into, after links are followed; anything else gets `403`. With it set, ffmpeg opens recordings only and no playlists: a playlist is a text file that makes ffmpeg read the files it names.
- **Long recordings** go window by window, see below.
- `audio_url` (http/https) is downloaded to a temp file and deleted after the call. An **SSRF guard** resolves the host first and rejects loopback, private, link-local, reserved and multicast addresses (cloud metadata included).
- Error mapping: engine load failure → `400`, stub engine → `501`, transcription failure → `500`.
- `audio_base64` (inline audio, up to 32 MiB decoded, the same cap as go-stt's request) is written to a temp file and deleted after the call; ffmpeg detects the format from the content. Invalid base64 → `400`, too large → `413`. This is how a live voice bot (Pipecat) sends each phrase.

#### Windows of a long recording

`POST /transcribe` recognizes a part of the recording in `audio_path` when the request holds a window. The memory of such a call depends on the window, not on the recording. TinyASR can do it; other engines answer `501`.

| Request field | |
|---|---|
| `offset_s` | start of the window, in seconds of decoded sound, 0 or more |
| `duration_s` | its length, up to 600; both fields or none |
| `seek` | what `/length` answered (default `true`); `false` decodes the file from its start |

The answer is the usual one plus `offset_s` and `duration_s` as asked, `words` (`[{start, end, text}]`) and `end_of_audio` (`true` when no sound follows the window). `words` and `segments` count time from the start of the recording; `audio_duration_s` is the sound the window really held.

`POST /length` with `{audio_path}` → `{duration_s, seek}`: the decoded length, without recognizing anything. `413` when it is over `STT_MAX_AUDIO_SECONDS`.

| Code | When |
|---|---|
| `400` | the file cannot be decoded |
| `403` | `audio_path` is outside `STT_AUDIO_ROOT`, or may not be read |
| `404` | no such file |
| `413` | the recording, or the end of the window, is over the cap |
| `416` | the window starts after the end of the recording |
| `422` | wrong fields: only one of the two, out of range, or no `audio_path` |
| `501` | the engine cannot recognize windows |

- **Let neighbours overlap** by 10 s. Words are unreliable in the first 3 s and the last second of a window. Join two windows at a word both of them have, the nearest to the middle of the overlap: the time of one word differs a little between windows (99 % by less than 0.2 s), so a cut at a fixed time loses or doubles words.
- **A window starts where its samples are.** ffmpeg seeks by timestamps, and these can jump: after an interruption, or by a few milliseconds at every piece a recorder writes. The worker reads the times of all packets once per file (the last 8 files are remembered) and corrects the seek. Where the time starts again in the middle of a file it decodes from the start.
- The first sound track of a file counts, also in a video.

### `stt_eval`

```bash
uv sync --extra eval
.venv/bin/python -m stt_eval --list-engines
.venv/bin/python -m stt_eval --manifest data/manifest.example.jsonl --engines faster_whisper,mlx_whisper:large-v3
.venv/bin/mlflow ui
```

- **Manifest**: `.jsonl` or a `.json` array of `{id, audio, reference, language?, notes?}`; `audio` is a local path, `https://` URL or `s3://` key (S3-compatible endpoints via `S3_ENDPOINT_URL`). Remote clips are cached under `.cache/audio` by URI hash.
- **Scoring** per sample: WER and CER (jiwer), word accuracy, and character similarity (rapidfuzz), after normalisation — NFKC, casefold, punctuation stripped, and `ё → е` for Russian.
- **MLflow**: one parent run per eval, one nested run per engine; params (engine, model, manifest, sample count), mean metrics, **mean WER per language**, and the full per-sample table as an artifact. Engines that fail to load are recorded as `failed_to_load`, not crashed over.
- Settings from env / `.env`: `MLFLOW_TRACKING_URI` (default `./mlruns`), `MLFLOW_EXPERIMENT`, `AUDIO_CACHE_DIR`, S3 credentials.

### `stt_eval.compare`

```bash
make compare AUDIO=~/Downloads/clip.m4a ENGINES=mlx_whisper,mlx_whisper:large-v3,parakeet_mlx STT_LANG=ru
.venv/bin/python -m stt_eval.compare clip.m4a --engines mlx_whisper,parakeet_mlx   # in process, no service
```

- Runs each engine on one recording: through go-stt's job queue with `--via <url>` (what `make compare` does, default `http://127.0.0.1:8080`), or in this process.
- Writes `runs/compare/<audio>-<time>/` (git-ignored: transcripts of private audio): `<engine>.txt`, `<engine>.timed.txt` with one `[mm:ss.s] text` line per segment (prefixed with the speaker when the engine diarizes), `results.json`, and `summary.md` — words, inference and wall time, speed as × realtime, detected language, cost, and WER / CER / similarity for every pair of engines.
- There is no hand-written reference, so the pair numbers measure agreement between engines, not accuracy. Use them to find where engines disagree, then listen to those places.
- Paid engines read their key from the environment or `.env`, which this command loads. A run that includes them spends real money, and `summary.md` shows what each one cost:

```bash
.venv/bin/python -m stt_eval.compare call.mp4 --language ru \
  --engines mlx_whisper,elevenlabs,openai,openai:gpt-4o-transcribe-diarize
```

### `stt_eval.loadtest`

```bash
make load-test FILES="a.ogg b.ogg" LEVELS=1,2,4,8 STT_LANG=ru STT_URL=http://127.0.0.1:8080
.venv/bin/python -m stt_eval.loadtest a.ogg b.ogg --levels 1,2 --repeat 3 --engine python:tinyasr
```

- Sends the files to go-stt's `/v1/transcribe` as `audio_base64`, keeping 1, 2, 4 and 8 requests in flight, after one warm-up request that is not counted. A list shorter than the level is repeated.
- Per level: median and worst latency, audio seconds processed per wall second, and counts of `ok`, `refused` (429 and 503: the service is full) and `failed` (everything else, with the statuses listed).
- Writes `results.json` and `summary.md` to `runs/loadtest/<time>/` (git-ignored). Numbers only: no transcripts, file names, error texts, service address or token.
- `STT_TOKEN` in the environment, if set, is sent as `Authorization: Bearer <token>`; it is never printed or written.

## TinyASR

[TinyASR](https://github.com/dkaraush/tinyasr) is Telegram's on-device recognizer: a small int4 model (the `en-ru-uk` pack is ~33 MB gzipped) that runs on the CPU. The `tinyasr` engine drives its C API through `ctypes`.

**The library and its models are not in this repository and are not distributed with it.** Both are GPL-3.0-or-later; `make tinyasr` builds and downloads them on your machine into the git-ignored `.tinyasr/`:

```bash
make tinyasr          # needs cargo (rustup: rust-toolchain.toml pins Rust 1.100.1) and curl
make tinyasr-sample   # the public LibriSpeech clip for the integration test
make tinyasr-check    # clean rebuild, compare the bytes with the installed library
```

- The library is the crates.io release `tinyasr = "=0.1.0"` (feature `c-api`) built as a `cdylib` by [`native/tinyasr`](native/tinyasr); `Cargo.lock` pins its checksum and the build runs with `--locked`. Build paths are remapped, and on macOS the install name is fixed, so a clean rebuild in the same folder gives the same bytes. In a different folder only `LC_UUID` and the ad-hoc signature differ: Apple's linker mixes the build path into the UUID.
- Models come from [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) at one commit ([`native/tinyasr/tinyasr.lock`](native/tinyasr/tinyasr.lock)). Each download is checked by sha256, and so is each unpacked `.gz`; a mismatch installs nothing. The recognizer and the Silero VAD are passed to the library as bytes.
- Until the library and the models are there, the engine shows as `not installed`.

License: the TinyASR library and models are GPL-3.0-or-later ([upstream LICENSE](https://github.com/dkaraush/tinyasr/blob/fcb04d3b46fde69a6f73461a75567f94d613f0f9/LICENSE); `make tinyasr` saves a copy as `.tinyasr/models/LICENSE`). This repository only holds the code that builds, downloads and calls them.

| variable | default | meaning |
|---|---|---|
| `TINYASR_LANGS` | `en` | the language when a request names none; one code of the pack (`en`, `ru`, `uk`) |
| `TINYASR_INSTANCES` | `1` | copies of the model in the worker, 1–4: how many requests run at once |
| `TINYASR_THREADS` | `max(1, min(4, CPUs) // instances)` | threads of each instance (4 is about 2× faster than 1 on Apple Silicon). `CPUs` are the machine's: under a container CPU limit set this yourself |
| `TINYASR_BEAM` | `4` | beam width; `1` is greedy |
| `TINYASR_HOME` | `.tinyasr/` | where `make tinyasr` installs; `TINYASR_LIB`, `TINYASR_MODEL`, `TINYASR_VAD` override single files |

Languages. TinyASR silently ignores a language its pack lacks and then recognizes in all of the pack's languages, and its choice between several languages is not reliable: given `en,ru`, a Russian clip came back as English gibberish, and given `ru,uk` it chose `uk`. So the engine takes exactly one language, rejects a code the pack does not have before the run, and fails if TinyASR reports another language after it. On load it transcribes two seconds of silence and expects an empty answer.

Risk: the library is built with `panic = "abort"`, as upstream builds it. A bug inside it ends the whole worker process instead of raising an exception; go-stt sees the worker drop and must restart it. The other instances of the pool and other engines in the same worker go down with it.

Measured on Apple Silicon (M-series, 12 cores), public clips only: 40 LibriSpeech test-clean utterances (276 s, EN) and 30 Golos crowd clips (133 s, RU); RTF is processing time / audio time, after one warm-up call.

| engine | lang | RTF | WER | peak RSS |
|---|---|---|---|---|
| `tinyasr` (4 threads, beam 4) | en | 0.017 | 4.7 % | ~330 MB |
| `tinyasr` (1 thread, beam 4) | en | 0.032 | 4.7 % | ~310 MB |
| `tinyasr` (4 threads, beam 1) | en | 0.015 | 4.7 % | ~350 MB |
| `parakeet_mlx` `tdt-0.6b-v3` | en | 0.025 | 2.5 % | ~1390 MB |
| `tinyasr` (4 threads, beam 4) | ru | 0.017 | 19.3 % | ~200 MB |
| `parakeet_mlx` `tdt-0.6b-v3` | ru | 0.030 | 0.9 % | ~1260 MB |

The RU WER of TinyASR is inflated: it writes numbers as digits and the Golos references spell them out, and the text is only lowercased and stripped of punctuation before scoring. Load time: ~0.1 s for TinyASR, ~2 s for Parakeet.

## Setup and run

```bash
uv sync                # base + dev: worker, tests, mock engine
make sync-local        # + MLX Whisper and Parakeet (Apple Silicon)
uv sync --extra faster-whisper
uv sync --extra eval   # + mlflow / pandas / boto3

make worker            # worker on 127.0.0.1:8090 (WORKER_PORT=… to change)
curl localhost:8090/health
curl -X POST localhost:8090/transcribe -H 'content-type: application/json' \
  -d '{"engine":"mock","audio_path":"x.wav","language":"en"}'
```

`uv sync` keeps only the extras you name, so combine them in one call (`make sync-mlx` alone removes Parakeet). With go-stt cloned next to this repo, `make up` there runs this worker in the background, and `make dev` in the foreground.

## Worker image

```bash
make image             # linux/amd64, tagged py-stt-worker:<commit>
docker run --rm -p 127.0.0.1:8090:8090 -e TINYASR_INSTANCES=2 py-stt-worker:$(git rev-parse HEAD)
```

**Build it locally and never push it to a registry.** The image holds GPL-3.0-or-later parts (the TinyASR library and models), which this repository does not distribute.

- Python dependencies come from `uv.lock` without the MLX extras, so TinyASR is the only real local engine inside. `native/tinyasr/install.sh` builds the library and fetches the models with its pins and sha256 checks. Base images are pinned by digest; `ffmpeg` is Debian's package.
- It runs as a non-root user, downloads nothing at run time, loads TinyASR at start (`STT_PRELOAD=tinyasr`) and checks its own `/health`. Uploaded audio goes to `/tmp` for the time of the request.
- **The worker has no authentication** and listens on all interfaces of its container. Do not publish the port beyond loopback: only go-stt should reach it.
- A bug inside TinyASR ends the process, so run it with a restart policy.

## Parallel sessions

`.wt.conf` prepares worktrees made by `wt` ([agent-harness](https://github.com/selivanov-tech/agent-harness)): a new worktree gets its own `.venv` through `uv sync --frozen --extra mlx --extra parakeet` (the uv cache makes it fast) and a copy of `.env`. `.venv` is not cloned from the main checkout, because its scripts hold the main checkout's absolute paths. A worker from a worktree needs its own port: `WORKER_PORT=8091 make worker`, or go-stt's `PY_STT=<worktree> WORKER_PORT=8091 ADDR=127.0.0.1:8081 make up`.

## Test and lint

```bash
make test        # pytest
make lint        # ruff check + format check
make typecheck   # mypy (check_untyped_defs)
```

Tests cover the engine pool with fake engines (requests side by side, the next one waiting, a failed request freeing its instance), the audio cap, the load test against a fake service, the engine registry, `build_engine` and `catalog` statuses (Parakeet is real, cloud engines are stubs), TinyASR with a fake library (pieces → segments, language checks before and after the run, the silence self-check, `not installed`) and against the real library on a LibriSpeech clip when `make tinyasr` and `make tinyasr-sample` have run (skipped otherwise, as in CI), Parakeet `<unk>` cleanup and the STFT tail guard (the MLX check runs only where MLX is installed), the worker (health with catalog, mock transcribe with segments and duration, stub → 501, SSRF guard), `compare` in process (transcript files, agreement table, a failing engine), manifest parsing, metrics and normalisation. CI ([`ci.yml`](.github/workflows/ci.yml)) runs ruff, mypy and pytest with `uv sync --frozen` on every push and pull request.

## Roadmap

1. Record ~15–30 EN/RU clips, transcribe by hand, run the eval, pick the default model.
2. Implement whisper.cpp if the eval justifies it.
3. Apple Speech (`SpeechAnalyzer`, macOS 26) through a small Swift helper, as the built-in local baseline.
4. Cloud engines move to Go (production profile); the Python worker stays the local, private path.

## Project

Part of **stt-service**, split into two repos cloned side by side:

| Repo | Role |
|---|---|
| [go-stt](https://github.com/selivanov-tech/go-stt) | Go service: HTTP API, queue, workers, job store, supervision |
| **py-stt** (this) | Python: STT engines, FastAPI model worker, eval harness |

## License

MIT, see [LICENSE](LICENSE). TinyASR, an optional engine, is GPL-3.0-or-later (library and models). It is not distributed with this repository: `make tinyasr` builds and downloads it separately.
