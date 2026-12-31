# Build from the repository root: docker build --platform linux/amd64 -f infra/images/api.Dockerfile .
FROM ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 AS uv

FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS deps
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
# The runtime user cannot write .pyc files, so compile them here.
ENV UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1 UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock ./
# The project is not installed: its build backend is not covered by uv.lock.
RUN uv sync --frozen --no-default-groups --no-install-project

FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
WORKDIR /app
# The official ONNX Runtime wheel uploads usage events to Microsoft unless this is set before import.
ENV PATH=/app/.venv/bin:$PATH PYTHONPATH=/app/src PYTHONUNBUFFERED=1 ORT_DISABLE_TELEMETRY=1
COPY --from=deps /app/.venv .venv
COPY src src
USER 10001:10001
EXPOSE 8088
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8088/health/live', timeout=2)"]
# No model in the image: mount the releases directory read-only at /app/releases.
CMD ["python", "-m", "bankserve.api.server", "--host", "0.0.0.0", "--port", "8088"]
