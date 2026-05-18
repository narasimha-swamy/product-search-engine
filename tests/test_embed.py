"""tests/test_embed.py"""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embed import generate_embeddings


def test_embedding_shape_and_dtype(tmp_path):
    """Embeddings must be 2D float32 with 384 dims (MiniLM-L6)."""
    raw = tmp_path / "products.csv"
    raw.write_text(
        "id,name,search_text\n"
        "1,Kurta,blue cotton kurta for women\n"
        "2,Shoes,running shoes lightweight mesh\n"
    )
    emb, meta = generate_embeddings(str(raw), str(tmp_path / "emb"), batch_size=2)

    assert emb.ndim == 2, "Embeddings must be 2D"
    assert emb.dtype == np.float32
    assert emb.shape[0] == 2, "One embedding per product"
    assert emb.shape[1] == 384, "all-MiniLM-L6-v2 produces 384-dim vectors"


def test_embeddings_are_normalised(tmp_path):
    """L2 norm of every row should be ~1.0 (unit vectors for cosine via IP)."""
    raw = tmp_path / "products.csv"
    raw.write_text(
        "id,name,search_text\n"
        "1,Shirt,white linen shirt casual\n"
    )
    emb, _ = generate_embeddings(str(raw), str(tmp_path / "emb"), batch_size=1)
    norms = np.linalg.norm(emb, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)


def test_metadata_fields_saved(tmp_path):
    raw = tmp_path / "products.csv"
    raw.write_text(
        "id,name,brand,price,search_text\n"
        "42,Kurta,FabIndia,599,blue cotton kurta\n"
    )
    _, meta = generate_embeddings(str(raw), str(tmp_path / "emb"), batch_size=1)
    assert len(meta) == 1
    assert meta[0]["id"] == "42"
    assert meta[0]["brand"] == "FabIndia"
