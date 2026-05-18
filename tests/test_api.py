"""tests/test_api.py"""

import sys
import pickle
from pathlib import Path
import numpy as np
import faiss
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ── Helpers ──────────────────────────────────────────────────────────────────

def _build_tiny_index(base: Path):
    """Create synthetic embeddings + FAISS index under *base*."""
    (base / "data/embeddings").mkdir(parents=True)
    (base / "data/index").mkdir(parents=True)

    rng = np.random.default_rng(0)
    embs = rng.random((4, 384)).astype("float32")
    faiss.normalize_L2(embs)
    np.save(base / "data/embeddings/product_embeddings.npy", embs)

    metadata = [
        {"id": "1", "name": "Blue Kurta", "brand": "FabIndia",
         "category": "Kurtas", "price": 599, "url": "https://ex.com/1"},
        {"id": "2", "name": "Running Shoes", "brand": "Nike",
         "category": "Shoes", "price": 3999, "url": "https://ex.com/2"},
        {"id": "3", "name": "Red Dress", "brand": "Zara",
         "category": "Dresses", "price": 2499, "url": "https://ex.com/3"},
        {"id": "4", "name": "Linen Shirt", "brand": "H&M",
         "category": "Shirts", "price": 1299, "url": "https://ex.com/4"},
    ]
    with open(base / "data/embeddings/metadata.pkl", "wb") as f:
        pickle.dump(metadata, f)

    index = faiss.IndexFlatIP(384)
    index.add(embs)
    faiss.write_index(index, str(base / "data/index/products.index"))


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client(tmp_path_factory, monkeypatch_module=None):
    """
    Creates a Flask test client backed by a tiny synthetic FAISS index.
    Monkeypatches config paths before the app is imported.
    """
    base = tmp_path_factory.mktemp("api_data")
    _build_tiny_index(base)

    # Patch env vars BEFORE importing app so config.py picks them up
    import os
    os.environ["INDEX_PATH"] = str(base / "data/index/products.index")
    os.environ["META_PATH"]  = str(base / "data/embeddings/metadata.pkl")
    os.environ["MODEL_NAME"] = "all-MiniLM-L6-v2"

    # Import fresh app  (env already set above)
    from app.app import create_app
    flask_app = create_app()
    flask_app.config["TESTING"] = True

    with flask_app.test_client() as c:
        yield c


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_health_check(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert "products_indexed" in data


def test_search_valid_query(client):
    resp = client.post("/search", json={"query": "blue cotton kurta"})
    assert resp.status_code == 200
    results = resp.get_json()
    assert isinstance(results, list)
    assert len(results) > 0


def test_search_response_schema(client):
    resp = client.post("/search", json={"query": "shoes running"})
    for item in resp.get_json():
        assert "name" in item
        assert "score" in item
        assert isinstance(item["score"], float)


def test_search_top_k(client):
    resp = client.post("/search", json={"query": "shirt", "top_k": 2})
    assert len(resp.get_json()) <= 2


def test_search_empty_query_returns_400(client):
    resp = client.post("/search", json={"query": ""})
    assert resp.status_code == 400


def test_search_missing_query_returns_400(client):
    resp = client.post("/search", json={})
    assert resp.status_code == 400


def test_filter_by_category(client):
    resp = client.post("/search/filter", json={
        "query": "casual", "category": "Shoes", "top_k": 10
    })
    assert resp.status_code == 200
    for item in resp.get_json():
        assert "shoes" in item.get("category", "").lower()
