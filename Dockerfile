# Cloud Run image for the API. The corpus and indexing tools are not needed at serve time;
# the service only talks to Qdrant, OpenAI (query embedding), Cohere and Anthropic.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    FASTEMBED_CACHE_PATH=/app/.fastembed PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra tracing --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --extra tracing

# Bake the BM25 query encoder into the image, so cold starts don't download it
RUN uv run python -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding('Qdrant/bm25')"

# Cloud Run injects $PORT
CMD ["sh", "-c", "uv run --no-sync uvicorn provenance.api:app --host 0.0.0.0 --port ${PORT:-8080}"]
