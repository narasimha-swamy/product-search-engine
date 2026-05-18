"""
app.py
Flask REST API for semantic product search.

Endpoints
---------
POST /search
    Body : { "query": str, "top_k": int (optional) }
    Returns a JSON array of matching products with similarity scores.

GET /health
    Returns { "status": "ok" }.
"""

import sys
from pathlib import Path

# Allow `from src.index import ProductIndex` when running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flask import Flask, jsonify, request
from flask_cors import CORS

from app.config import (
    DEBUG, INDEX_PATH, META_PATH, MODEL_NAME,
    PORT, TOP_K_DEFAULT, TOP_K_MAX,
)
from src.index import ProductIndex
from app.agent import process_chat

# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

def create_app() -> Flask:
    app = Flask(__name__)
    CORS(app)  # enable cross-origin requests for frontend / Streamlit

    # ── Load index once at startup ─────────────────────────────────────────
    product_index = ProductIndex(
        index_path=INDEX_PATH,
        meta_path=META_PATH,
        model_name=MODEL_NAME,
    )

    # ── Routes ─────────────────────────────────────────────────────────────

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "products_indexed": product_index.index.ntotal})

    @app.post("/chat")
    def chat():
        body = request.get_json(silent=True) or {}
        user_message = body.get("message", "").strip()
        
        if not user_message:
            return jsonify({"error": "message is required"}), 400
            
        try:
            response_text = process_chat(user_message)
            return jsonify({"response": response_text, "status": "ok"}), 200
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.post("/search")
    def search():
        body = request.get_json(silent=True) or {}

        query = body.get("query", "").strip()
        if not query:
            return jsonify({"error": "query must be a non-empty string"}), 400

        # top_k validation
        try:
            top_k = int(body.get("top_k", TOP_K_DEFAULT))
        except (TypeError, ValueError):
            return jsonify({"error": "top_k must be an integer"}), 400

        top_k = max(1, min(top_k, TOP_K_MAX))

        results = product_index.search(query, top_k=top_k)
        return jsonify(results), 200

    # ── Optional: filter by category / price ──────────────────────────────

    @app.post("/search/filter")
    def search_with_filter():
        """
        Same as /search but applies post-retrieval hard filters.
        Body: {
            "query"    : str,
            "top_k"    : int (optional, default 10),
            "category" : str (optional),
            "min_price": float (optional),
            "max_price": float (optional)
        }
        """
        body = request.get_json(silent=True) or {}

        query = body.get("query", "").strip()
        if not query:
            return jsonify({"error": "query must be a non-empty string"}), 400

        top_k = min(int(body.get("top_k", TOP_K_DEFAULT)), TOP_K_MAX)

        # Fetch more candidates to account for filtering attrition
        candidates = product_index.search(query, top_k=top_k * 5)

        category  = (body.get("category") or "").lower().strip()
        min_price = body.get("min_price")
        max_price = body.get("max_price")

        filtered = []
        for item in candidates:
            if category and category not in str(item.get("category", "")).lower():
                continue
            price = float(item.get("price") or 0)
            if min_price is not None and price < float(min_price):
                continue
            if max_price is not None and price > float(max_price):
                continue
            filtered.append(item)
            if len(filtered) == top_k:
                break

        return jsonify(filtered), 200

    return app

app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, debug=DEBUG)
