# ── ORIAN Serve — Production Docker Image ──────────────────────────────────────
#
# Build:
#   docker build -f examples/docker/Dockerfile -t orian-serve .
#
# Run (proxy wrapping an upstream API):
#   docker run -p 8080:8080 orian-serve \
#     --backend https://api.openai.com \
#     --cache-threshold 0.92
#
# Run (proxy wrapping Orian Infer locally):
#   docker run -p 8080:8080 orian-serve \
#     --backend local \
#     --model gpt2 \
#     --quantize

FROM python:3.11-slim AS base

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# ── Dependencies ────────────────────────────────────────────────────────────────
FROM base AS deps

COPY pyproject.toml .

RUN pip install --no-cache-dir \
    numpy>=1.24 \
    fastapi>=0.110 \
    uvicorn>=0.29 \
    rich>=13.7 \
    psutil>=5.9 \
    httpx>=0.27 \
    matplotlib>=3.7 \
    requests>=2.31

# ── Application ──────────────────────────────────────────────────────────────────
FROM deps AS app

COPY orian_infer/ ./orian_infer/
COPY orian_serve/ ./orian_serve/

# Create a model cache directory
RUN mkdir -p /root/.cache/orian/models /root/.cache/orian/tokenizers

# ── Entrypoint ──────────────────────────────────────────────────────────────────
COPY examples/docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

ENTRYPOINT ["/entrypoint.sh"]
