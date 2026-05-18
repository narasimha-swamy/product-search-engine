"""
preprocess.py
Cleans raw product CSV(s) and produces a unified cleaned CSV with a
`search_text` column ready for embedding.

Expected raw CSV columns (subset used):
    id, name, brand, category, sub_category, color, material,
    description, price, currency, url, image_url

Usage:
    python src/preprocess.py \
        --input  data/raw/products.csv \
        --output data/processed/products_clean.csv
"""

import argparse
import logging
import re
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

REQUIRED_COLUMNS = {"id", "name"}          # minimum required
TEXT_FIELDS = [                            # combined into search_text
    "brand", "name", "category", "sub_category",
    "color", "material", "description",
]


def _clean_text(text: str) -> str:
    """Lowercase, collapse whitespace, strip punctuation noise."""
    text = str(text).lower()
    text = re.sub(r"[^\w\s]", " ", text)   # keep alphanumeric + spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_search_text(row: pd.Series) -> str:
    """Concatenate available text fields into a single search string."""
    parts = []
    for col in TEXT_FIELDS:
        val = row.get(col, "")
        if pd.notna(val) and str(val).strip():
            parts.append(_clean_text(str(val)))
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def preprocess(input_path: str, output_path: str) -> pd.DataFrame:
    log.info("Loading %s", input_path)
    df = pd.read_csv(input_path, dtype=str)
    log.info("Loaded %d rows, %d columns", len(df), len(df.columns))

    # ── Validate required columns ──────────────────────────────────────────
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Raw CSV is missing required columns: {missing}")

    # ── Drop full duplicates ───────────────────────────────────────────────
    before = len(df)
    df.drop_duplicates(inplace=True)
    log.info("Dropped %d duplicate rows", before - len(df))

    # ── Drop rows with no name ─────────────────────────────────────────────
    df.dropna(subset=["name"], inplace=True)

    # ── Normalise price ────────────────────────────────────────────────────
    if "price" in df.columns:
        df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0.0)

    # ── Build search_text column ───────────────────────────────────────────
    df["search_text"] = df.apply(build_search_text, axis=1)

    # ── Reset index ───────────────────────────────────────────────────────
    df.reset_index(drop=True, inplace=True)

    # ── Save ──────────────────────────────────────────────────────────────
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    log.info("Saved %d clean rows → %s", len(df), output_path)
    return df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess raw product CSV")
    parser.add_argument("--input",  default="data/raw/products.csv")
    parser.add_argument("--output", default="data/processed/products_clean.csv")
    args = parser.parse_args()
    preprocess(args.input, args.output)
