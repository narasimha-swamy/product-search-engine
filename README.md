# Product Search 🔍

Semantic product search engine powered by **Sentence-BERT** + **FAISS**.  
Users describe what they're looking for in plain English; the system returns the most similar products by meaning — not just keyword matches.

## Architecture

```
Raw CSV → preprocess.py → embed.py → index.py → FAISS index
                                                      ↓
                                              Flask REST API  ←  User query
                                                      ↓
                                            Streamlit UI (optional)
```

---

## Quick Start

### 1. Install dependencies
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Add your product data
Place a CSV file at `data/raw/products.csv` with at minimum these columns:

| Column | Required | Description |
|---|---|---|
| `id` | ✅ | Unique product ID |
| `name` | ✅ | Product name |
| `brand` | — | Brand name |
| `category` | — | e.g. Kurtas, Shoes |
| `sub_category` | — | e.g. Running, Casual |
| `color` | — | Primary color |
| `material` | — | e.g. Cotton, Mesh |
| `description` | — | Long description |
| `price` | — | Numeric price |
| `currency` | — | e.g. INR, USD |
| `url` | — | Product page URL |
| `image_url` | — | Product image URL |

### 3. Run the pipeline (one-time setup)
```bash
# Clean & combine text fields
python src/preprocess.py --input data/raw/products.csv --output data/processed/products_clean.csv

# Generate SBERT embeddings
python src/embed.py --input data/processed/products_clean.csv --outdir data/embeddings

# Build FAISS index
python src/index.py --embeddings data/embeddings/product_embeddings.npy --outdir data/index
```

### 4. Start the API
```bash
python app/app.py
# or with gunicorn:
gunicorn -w 2 -b 0.0.0.0:8080 app.app:app
```

### 5. Start the UI (optional)
```bash
streamlit run ui/app.py
# Open http://localhost:8501
```

---

## API Reference

### `POST /search`
```json
// Request
{ "query": "red floral summer dress", "top_k": 10 }

// Response
[
  { "id": "42", "name": "Floral Maxi Dress", "brand": "Zara",
    "category": "Dresses", "price": 2499, "url": "...", "score": 0.87 }
]
```

### `POST /search/filter`
Same as `/search` but with optional hard filters:
```json
{
  "query": "running shoes",
  "top_k": 10,
  "category": "Shoes",
  "min_price": 1000,
  "max_price": 5000
}
```

### `GET /health`
```json
{ "status": "ok", "products_indexed": 12540 }
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `INDEX_PATH` | `data/index/products.index` | FAISS index path |
| `META_PATH` | `data/embeddings/metadata.pkl` | Metadata pickle |
| `MODEL_NAME` | `all-MiniLM-L6-v2` | SBERT model |
| `TOP_K_DEFAULT` | `10` | Default results count |
| `TOP_K_MAX` | `50` | Hard cap on top_k |
| `PORT` | `8080` | Server port |
| `FLASK_DEBUG` | `false` | Dev mode |

---

## Tests
```bash
pytest tests/ -v
```

---

## Docker (local)
```bash
# Build & run both API + UI
docker compose up --build

# API → http://localhost:8080
# UI  → http://localhost:8501
```

---

## Deploy to Google Cloud Run

### Prerequisites
- Google Cloud project with billing enabled
- `gcloud` CLI authenticated
- Cloud Run & Artifact Registry APIs enabled

### Steps

```bash
# 1. Set your project
export PROJECT_ID=your-gcp-project-id

# 2. Authenticate Docker to GCR
gcloud auth configure-docker

# 3. Build, push, and deploy via Cloud Build
gcloud builds submit --config deploy/cloudbuild.yaml \
  --substitutions=COMMIT_SHA=$(git rev-parse --short HEAD)
```

The pipeline will:
1. Build the Docker image (with model weights baked in)
2. Push to Google Container Registry
3. Deploy to Cloud Run (`us-central1`, 2 Gi, min 1 instance)

---

## Project Structure
```
product-search/
├── data/
│   ├── raw/                  # Input CSVs (gitignored)
│   ├── processed/            # Cleaned CSV
│   └── embeddings/           # .npy vectors + metadata.pkl
│   └── index/                # FAISS .index file
├── src/
│   ├── preprocess.py         # Data cleaning
│   ├── embed.py              # SBERT embedding generation
│   └── index.py              # FAISS build + search
├── app/
│   ├── app.py                # Flask REST API
│   └── config.py             # Environment-based config
├── ui/
│   └── app.py                # Streamlit search UI
├── tests/                    # pytest test suite
├── deploy/
│   └── cloudbuild.yaml       # GCP Cloud Build pipeline
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
└── requirements.txt
```

## Tech Stack
- **Embeddings**: `sentence-transformers` — `all-MiniLM-L6-v2`
- **Vector Search**: FAISS `IndexFlatIP` (cosine similarity on L2-normalised vectors)
- **API**: Flask + Gunicorn
- **UI**: Streamlit
- **Containerisation**: Docker
- **Cloud**: Google Cloud Run
