# TriSign API. Build context: backend/  (Render: see render.yaml at the repository root)
#   docker build -t trisign-api backend && docker run -p 8000:8000 -e OPENAI_API_KEY=... trisign-api
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TRISIGN_MODEL_CACHE=/app/.cache/models \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app

# Dependencies first, so code changes do not reinstall them.
COPY pyproject.toml ./
RUN mkdir app && touch app/__init__.py && pip install ".[rag]" && pip uninstall -y trisign-backend

# Bake the embedding model into the image: no download at startup, and the server can run
# without internet access to Hugging Face. Only loaded when TRISIGN_EMBEDDINGS=local.
COPY app ./app
RUN python -c "from pathlib import Path; from app.context import LocalEmbedder; LocalEmbedder(Path('/app/.cache/models'))"

COPY data ./data

RUN useradd --create-home --uid 10001 trisign && chown -R trisign /app
USER trisign

EXPOSE 8000
# Render sets PORT; elsewhere 8000. One worker: conversation memory lives in this process.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
