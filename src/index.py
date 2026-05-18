"""
index.py
Builds a FAISS index from pre-generated embeddings and exposes a
`search(query, top_k)` function consumed by the Flask API.

Usage (one-time index build):
    python src/index.py \
        --embeddings data/embeddings/product_embeddings.npy \
        --outdir     data/index

Runtime (imported by app.py):
    from src.index import ProductIndex
    idx = ProductIndex()
    results = idx.search("blue cotton kurta for women", top_k=10)
"""

import argparse
import logging
import pickle
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# Default paths (overridable via env / config.py)
DEFAULT_EMB_PATH  = "data/embeddings/product_embeddings.npy"
DEFAULT_META_PATH = "data/embeddings/metadata.pkl"
DEFAULT_IDX_PATH  = "data/index/products.index"
DEFAULT_MODEL     = "all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# Index builder  (run once, offline)
# ---------------------------------------------------------------------------

def build_index(embeddings_path: str, outdir: str) -> None:
    emb = np.load(embeddings_path).astype("float32")
    log.info("Loaded embeddings: %s", emb.shape)

    # Embeddings are already L2-normalised → inner product == cosine similarity
    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb)
    log.info("FAISS index built — %d vectors, dim=%d", index.ntotal, dim)

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    idx_path = out / "products.index"
    faiss.write_index(index, str(idx_path))
    log.info("Saved FAISS index → %s", idx_path)


# ---------------------------------------------------------------------------
# Runtime searcher  (loaded once at Flask startup)
# ---------------------------------------------------------------------------

class ProductIndex:
    """Thread-safe, load-once searcher used by the Flask API."""

    def __init__(
        self,
        index_path: str  = DEFAULT_IDX_PATH,
        meta_path: str   = DEFAULT_META_PATH,
        model_name: str  = DEFAULT_MODEL,
    ) -> None:
        log.info("Loading FAISS index from %s …", index_path)
        self.index = faiss.read_index(index_path)

        import math
        log.info("Loading metadata from %s …", meta_path)
        with open(meta_path, "rb") as f:
            raw_meta = pickle.load(f)
            
        self.metadata = []
        for item in raw_meta:
            clean_item = {}
            for k, v in item.items():
                if isinstance(v, float) and math.isnan(v):
                    clean_item[k] = ""
                else:
                    clean_item[k] = v
            self.metadata.append(clean_item)

        log.info("Loading sentence-transformer '%s' …", model_name)
        self.model = SentenceTransformer(model_name)

        log.info(
            "ProductIndex ready — %d products indexed", self.index.ntotal
        )

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """
        Returns top_k products most similar to *query*.

        Each result dict contains all metadata fields plus a `score` key
        (cosine similarity in [0, 1]).
        """
        if not query.strip():
            return []

        # Encode & normalise query
        q_vec = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")

        # FAISS search
        scores, indices = self.index.search(q_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:           # FAISS padding for sparse results
                continue
            item = dict(self.metadata[idx])
            item["score"] = float(round(score, 4))
            results.append(item)

        return results


# ---------------------------------------------------------------------------
# CLI — build index
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build FAISS product index")
    parser.add_argument("--embeddings", default=DEFAULT_EMB_PATH)
    parser.add_argument("--outdir",     default="data/index")
    args = parser.parse_args()
    build_index(args.embeddings, args.outdir)
