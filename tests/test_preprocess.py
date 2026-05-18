"""tests/test_preprocess.py"""

import sys
from pathlib import Path
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocess import build_search_text, _clean_text, preprocess


# ── Unit tests ──────────────────────────────────────────────────────────────

def test_clean_text_lowercase():
    assert _clean_text("Blue COTTON Kurta!") == "blue cotton kurta"


def test_clean_text_collapses_whitespace():
    assert _clean_text("  hello   world  ") == "hello   world"


def test_build_search_text_combines_fields():
    row = pd.Series({
        "brand": "Nike",
        "name": "Air Max",
        "category": "Shoes",
        "sub_category": "Running",
        "color": "White",
        "material": "Mesh",
        "description": "Lightweight running shoe",
    })
    text = build_search_text(row)
    assert "nike" in text
    assert "air max" in text
    assert "running" in text


def test_build_search_text_handles_missing_columns():
    row = pd.Series({"name": "T-Shirt"})
    text = build_search_text(row)
    assert "t shirt" in text  # punctuation stripped


# ── Integration test (uses a temp CSV) ──────────────────────────────────────

def test_preprocess_pipeline(tmp_path):
    raw = tmp_path / "products.csv"
    raw.write_text(
        "id,name,brand,description,price\n"
        "1,Blue Kurta,FabIndia,Cotton kurta,599\n"
        "1,Blue Kurta,FabIndia,Cotton kurta,599\n"   # duplicate
        "2,,Unknown,mystery product,0\n"              # missing name
    )
    out = tmp_path / "clean.csv"
    df = preprocess(str(raw), str(out))

    # Duplicate dropped, invalid row dropped → only 1 row left
    assert len(df) == 1
    assert "search_text" in df.columns
    assert "blue" in df["search_text"].iloc[0]
