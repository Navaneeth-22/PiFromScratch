# Lesson 82: one image that runs the same in a customer's VPC, on-prem, or air-gapped.
#   docker build -t hermes-lite .
#   docker run --rm -p 8000:8000 -e HERMES_SERVER_TOKEN=change-me -e GROQ_API_KEY=... hermes-lite
# Air-gapped with a local model: see docker-compose.yml (Ollama, no outbound traffic).
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HERMES_HOME=/data/hermes \
    HERMES_WORKSPACE=/workspace \
    PATH=/app/.venv/bin:$PATH

# uv from PyPI: works behind customer proxies that mirror PyPI but block other registries.
# Pin versions (here and the base image digest) in a real deployment so rebuilds are reproducible.
RUN pip install --no-cache-dir "uv>=0.9"

WORKDIR /app
# Dependencies first, so code changes don't invalidate this layer.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra server --no-install-project
COPY hermes_lite ./hermes_lite
RUN uv sync --frozen --no-dev --extra server

# Run as an unprivileged user; only /data and /workspace are writable.
RUN useradd --create-home --uid 10001 hermes && mkdir -p /data /workspace && chown hermes /data /workspace
USER hermes
VOLUME ["/data", "/workspace"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["/app/.venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

ENTRYPOINT ["hermes-lite"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
