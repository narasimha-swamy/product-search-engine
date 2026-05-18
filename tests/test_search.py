"""tests/test_search.py"""

import sys
import pickle
from pathlib import Path
import numpy as np
import pytest
import faiss

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.index import ProductIndex, build_index


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def tiny_index(tmp_path_factory):
    """
    Builds a minimal FAISS index with 3 synthetic products and returns
    the paths so ProductIndex can be instantiated.
    """
    base = tmp_path_factory.mktemp("index_data")
    emb_dir = base / "embeddings"
    idx_dir  = base / "index"
    emb_dir.mkdir(); idx_dir.mkdir()

    # Synthetic 384-dim normalised vectors
    rng = np.random.default_rng(42)
    embs = rng.random((3, 384)).astype("float32")
    faiss.normalize_L2(embs)
    np.save(emb_dir / "product_embeddings.npy", embs)

    metadata = [
        {"id": "1", "name": "Blue Cotton Kurta", "brand": "FabIndia",
         "category": "Kurtas", "price": 599, "url": "https://example.com/1"},
        {"id": "2", "name": "Running Shoes White", "brand": "Nike",
         "category": "Shoes", "price": 3999, "url": "https://example.com/2"},
        {"id": "3", "name": "Floral Summer Dress", "brand": "Zara",
         "category": "Dresses", "price": 2499, "url": "https://example.com/3"},
    ]
    with open(emb_dir / "metadata.pkl", "wb") as f:
        pickle.dump(metadata, f)

    build_index(str(emb_dir / "product_embeddings.npy"), str(idx_dir))

    return {
        "index_path": str(idx_dir / "products.index"),
        "meta_path":  str(emb_dir / "metadata.pkl"),
    }


@pytest.fixture(scope="module")
def product_index(tiny_index):
    return ProductIndex(
        index_path=tiny_index["index_path"],
        meta_path=tiny_index["meta_path"],
        model_name="all-MiniLM-L6-v2",
    )


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_search_returns_results(product_index):
    results = product_index.search("blue kurta cotton women")
    assert isinstance(results, list)
    assert len(results) > 0


def test_search_top_k_respected(product_index):
    results = product_index.search("shoes running", top_k=2)
    assert len(results) <= 2


def test_score_in_valid_range(product_index):
    results = product_index.search("summer dress floral")
    for r in results:
        assert 0.0 <= r["score"] <= 1.0, f"Score out of range: {r['score']}"


def test_empty_query_returns_empty(product_index):
    results = product_index.search("")
    assert results == []


def test_result_contains_name(product_index):
    results = product_index.search("nike running")
    for r in results:
        assert "name" in r
