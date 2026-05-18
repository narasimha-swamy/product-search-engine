"""
config.py
Centralised configuration pulled from environment variables (with sensible
defaults for local development).  Import this in app.py.
"""

import os
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent.parent   # project root

INDEX_PATH    = os.getenv("INDEX_PATH",    str(BASE_DIR / "data/index/products.index"))
META_PATH     = os.getenv("META_PATH",     str(BASE_DIR / "data/embeddings/metadata.pkl"))
MODEL_NAME    = os.getenv("MODEL_NAME",    "all-MiniLM-L6-v2")

# ── Search defaults ────────────────────────────────────────────────────────
TOP_K_DEFAULT = int(os.getenv("TOP_K_DEFAULT", "10"))
TOP_K_MAX     = int(os.getenv("TOP_K_MAX",     "50"))

# ── Server ─────────────────────────────────────────────────────────────────
DEBUG         = os.getenv("FLASK_DEBUG", "false").lower() == "true"
PORT          = int(os.getenv("PORT", "8080"))
