# syntax=docker/dockerfile:1
# Multi-stage build: dependencies are resolved from uv.lock in a builder stage; the runtime
# image contains only the virtualenv and source, and runs as a non-root user.
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv
# Flaky networks: fewer parallel downloads, longer timeout. The cache mount below keeps every
# downloaded wheel across builds, so a failed build resumes instead of re-downloading ~1 GB.
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_CONCURRENT_DOWNLOADS=4 UV_HTTP_TIMEOUT=120
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
COPY packages/cognivex_ml/pyproject.toml packages/cognivex_ml/pyproject.toml
COPY apps/api/pyproject.toml apps/api/pyproject.toml
# 1) Third-party dependencies only: this layer depends on the lockfile alone, so code changes
#    reuse it instead of reinstalling ~1 GB of wheels.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-workspace --package cognivex-api --extra azure
# 2) Our own packages.
COPY packages/cognivex_ml/src packages/cognivex_ml/src
COPY apps/api/src apps/api/src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable --package cognivex-api --extra azure

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/data /app/models && chown app:app /app/data /app/models
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY apps/api/alembic.ini apps/api/alembic.ini
COPY apps/api/migrations apps/api/migrations
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
# The code in /app is root-owned and read-only to the app user; only these two paths are
# writable. Standalone runs get a SQLite file; Compose and Azure override the URL (PostgreSQL)
# and mount storage at /app/models.
ENV COGNIVEX_DATABASE_URL=sqlite:////app/data/cognivex.db COGNIVEX_MODEL_DIR=/app/models
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["sh", "-c", "alembic -c apps/api/alembic.ini upgrade head && uvicorn cognivex_api.main:app --host 0.0.0.0 --port 8000"]
