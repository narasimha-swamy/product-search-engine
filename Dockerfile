# # syntax=docker/dockerfile:1
# FROM python:3.11-slim

# WORKDIR /app

# # ── Install system deps for FAISS & torch ─────────────────────────────────
# RUN apt-get update && apt-get install -y --no-install-recommends \
#         libgomp1 \
#     && rm -rf /var/lib/apt/lists/*

# # ── Python dependencies ───────────────────────────────────────────────────
# COPY requirements.txt .
# RUN pip install --no-cache-dir -r requirements.txt

# # ── Pre-download model weights (eliminates cold-start latency) ────────────
# RUN python -c "\
# from sentence_transformers import SentenceTransformer; \
# SentenceTransformer('all-MiniLM-L6-v2')"

# # ── Copy application code ─────────────────────────────────────────────────
# COPY src/  src/
# COPY app/  app/

# # ── Copy pre-built FAISS index & embeddings ───────────────────────────────
# #    Run generate steps locally before building:
# #      python src/preprocess.py
# #      python src/embed.py
# #      python src/index.py
# COPY data/embeddings/ data/embeddings/
# COPY data/index/      data/index/

# # ── Non-root user for security ────────────────────────────────────────────
# RUN useradd -m appuser && chown -R appuser /app
# USER appuser

# # ── Cloud Run injects PORT env var (default: 8080) ───────────────────────
# EXPOSE 8080

# CMD ["gunicorn", \
#      "--workers", "2", \
#      "--threads", "4", \
#      "--bind", "0.0.0.0:8080", \
#      "--timeout", "120", \
#      "app.app:app"]




# syntax=docker/dockerfile:1
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "\
from sentence_transformers import SentenceTransformer; \
SentenceTransformer('all-MiniLM-L6-v2')"

COPY . .

RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 8080

CMD ["gunicorn", \
     "--workers", "2", \
     "--threads", "4", \
     "--bind", "0.0.0.0:8080", \
     "--timeout", "120", \
     "app.app:app"]