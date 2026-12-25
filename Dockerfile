# The model worker with TinyASR, for linux/amd64:  make image
#
# The image contains GPL-3.0-or-later parts (libtinyasr and its models). It is built
# locally for your own use: do not push it to a registry.

# --- libtinyasr and its models, pinned and checked by native/tinyasr/install.sh ---
# the Rust version of native/tinyasr/rust-toolchain.toml; same Debian release (glibc) as below
FROM rust:1.100.1-bookworm@sha256:ee8a3230f0354f37138a93947f3e75893448215e160623e125340aa2da114b1d AS tinyasr
WORKDIR /src
COPY native/tinyasr native/tinyasr
ENV TINYASR_HOME=/opt/tinyasr
RUN bash native/tinyasr/install.sh build
RUN bash native/tinyasr/install.sh models
# readable for the worker's user, whatever the modes in the checkout were
RUN chmod -R a+rX /opt/tinyasr/lib /opt/tinyasr/models

# --- Python dependencies from uv.lock: the base set, no MLX and no dev tools ---
# the uv version of .github/workflows/ci.yml
FROM ghcr.io/astral-sh/uv:0.11.15@sha256:e590846f4776907b254ac0f44b5b380347af5d90d668138ca7938d1b0c2f98d3 AS uv

# the Python version of .python-version
FROM python:3.11-slim-bookworm@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254 AS app
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_PYTHON=/usr/local/bin/python3.11 UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --compile-bytecode
COPY stt_engines stt_engines
COPY stt_worker stt_worker
RUN chmod -R a+rX /app

# --- runtime ---
FROM python:3.11-slim-bookworm@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin worker
COPY --from=tinyasr /opt/tinyasr/lib /opt/tinyasr/lib
COPY --from=tinyasr /opt/tinyasr/models /opt/tinyasr/models
COPY --from=app /app /app
WORKDIR /app
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STT_PRELOAD=tinyasr \
    TINYASR_HOME=/opt/tinyasr
USER worker
EXPOSE 8090
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --start-interval=2s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8090/health', timeout=4)"]
# last: they change with every build
ARG APP_VERSION=unknown
ARG BUILD_TIME=unknown
ENV APP_VERSION=$APP_VERSION BUILD_TIME=$BUILD_TIME
CMD ["python", "-m", "uvicorn", "stt_worker.app:app", "--host", "0.0.0.0", "--port", "8090"]
