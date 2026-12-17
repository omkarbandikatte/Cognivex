# Multi-stage build: dependencies are resolved from uv.lock in a builder stage; the runtime
# image contains only the virtualenv and source, and runs as a non-root user.
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
COPY packages/cognivex_ml/pyproject.toml packages/cognivex_ml/pyproject.toml
COPY apps/api/pyproject.toml apps/api/pyproject.toml
COPY packages/cognivex_ml/src packages/cognivex_ml/src
COPY apps/api/src apps/api/src
RUN uv sync --locked --no-dev --no-editable --package cognivex-api --extra azure

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY apps/api/alembic.ini apps/api/alembic.ini
COPY apps/api/migrations apps/api/migrations
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["sh", "-c", "alembic -c apps/api/alembic.ini upgrade head && uvicorn cognivex_api.main:app --host 0.0.0.0 --port 8000"]
