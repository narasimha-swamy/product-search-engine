"""
embed.py
Generates sentence embeddings for every product in the cleaned CSV
and persists them as a NumPy array alongside a metadata pickle.

Usage:
    python src/embed.py \
        --input   data/processed/products_clean.csv \
        --outdir  data/embeddings \
        --model   all-MiniLM-L6-v2 \
        --batch   64
"""

import argparse
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------

def generate_embeddings(
    input_path: str,
    outdir: str,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
) -> tuple[np.ndarray, list[dict]]:
    """
    Returns
    -------
    embeddings : np.ndarray  shape (N, D), float32, L2-normalised
    metadata   : list[dict]  one dict per product
    """
    df = pd.read_csv(input_path, dtype=str)
    if "search_text" not in df.columns:
        raise ValueError("CSV must contain a 'search_text' column. Run preprocess.py first.")

    texts = df["search_text"].fillna("").tolist()
    log.info("Encoding %d products with '%s' …", len(texts), model_name)

    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,   # unit-length → cosine = dot product
        convert_to_numpy=True,
    ).astype("float32")

    log.info("Embeddings shape: %s", embeddings.shape)

    # ── Metadata ──────────────────────────────────────────────────────────
    meta_cols = ["id", "name", "brand", "category", "color",
                 "price", "currency", "url", "image_url"]
    available = [c for c in meta_cols if c in df.columns]
    metadata = df[available].to_dict(orient="records")

    # ── Persist ───────────────────────────────────────────────────────────
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    emb_path = out / "product_embeddings.npy"
    meta_path = out / "metadata.pkl"

    np.save(emb_path, embeddings)
    log.info("Saved embeddings → %s", emb_path)

    with open(meta_path, "wb") as f:
        pickle.dump(metadata, f)
    log.info("Saved metadata (%d records) → %s", len(metadata), meta_path)

    return embeddings, metadata


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate product embeddings")
    parser.add_argument("--input",   default="data/processed/products_clean.csv")
    parser.add_argument("--outdir",  default="data/embeddings")
    parser.add_argument("--model",   default="all-MiniLM-L6-v2")
    parser.add_argument("--batch",   type=int, default=64)
    args = parser.parse_args()
    generate_embeddings(args.input, args.outdir, args.model, args.batch)
