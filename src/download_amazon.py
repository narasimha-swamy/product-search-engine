"""
download_amazon.py
Downloads the `cvnberk/amazon-products` dataset from Hugging Face,
cleans it, and maps it to our expected `products.csv` schema.
"""

import logging
import pandas as pd
from pathlib import Path
from datasets import load_dataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

OUT_PATH = Path("data/raw/products.csv")

def download_and_process():
    log.info("Downloading Amazon dataset from Hugging Face ...")
    try:
        ds = load_dataset('cvnberk/amazon-products', split='train')
        log.info("Downloaded %d raw rows", len(ds))
    except Exception as e:
        log.error("Failed to download dataset: %s", e)
        return

    # Keep 10,000 items to balance speed and scale
    ds = ds.select(range(min(10000, len(ds))))
    
    processed = []
    
    for idx, row in enumerate(ds):
        try:
            # Parse Categories
            cat_string = str(row.get('Category', ''))
            parts = [p.strip() for p in cat_string.split('|')]
            main_cat = parts[0] if len(parts) > 0 else "Other"
            sub_cat = parts[1] if len(parts) > 1 else ""

            # Parse Price (remove $ and convert to float)
            price_str = str(row.get('Selling Price', '0')).replace('$', '').replace(',', '')
            try:
                price = float(price_str)
            except ValueError:
                price = 0.0

            processed.append({
                "id": str(idx),
                "name": str(row.get('Product Name', '')),
                "brand": "",
                "category": main_cat,
                "sub_category": sub_cat,
                "color": "",
                "material": "",
                "description": str(row.get('Description', '')),
                "price": price,
                "currency": "USD",
                "url": "",
                "image_url": str(row.get('Image', ''))
            })
        except Exception as e:
            continue

    out_df = pd.DataFrame(processed)
    out_df.dropna(subset=['name'], inplace=True)
    out_df.fillna("", inplace=True)
    
    # Remove rows where name is empty
    out_df = out_df[out_df['name'].str.strip() != ""]
    
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_PATH, index=False)
    log.info("Saved %d processed products to %s", len(out_df), OUT_PATH)

if __name__ == "__main__":
    download_and_process()
