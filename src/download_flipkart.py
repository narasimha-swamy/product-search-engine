"""
download_flipkart.py
Downloads the publicly available Flipkart e-commerce dataset from a reliable Github source,
cleans it, and maps it to our expected `products.csv` schema.
"""

import logging
import re
import pandas as pd
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

URL = "https://raw.githubusercontent.com/amankharwal/Website-data/master/flipkart_com-ecommerce_sample.csv"
OUT_PATH = Path("data/raw/products.csv")

def download_and_process():
    log.info("Downloading Flipkart dataset from %s ...", URL)
    try:
        df = pd.read_csv(URL)
        log.info("Downloaded %d raw rows", len(df))
    except Exception as e:
        log.error("Failed to download dataset: %s", e)
        return

    # Keep only 10,000 items to balance speed and scale
    df = df.head(10000).copy()

    processed = []
    
    for idx, row in df.iterrows():
        try:
            # Extract main category from product_category_tree
            # Format: '["Clothing >> Women's Clothing >> ..."]'
            cat_tree = str(row.get('product_category_tree', ''))
            categories = re.findall(r'\["(.*?)"\]', cat_tree)
            
            main_cat = "Other"
            sub_cat = ""
            if categories:
                parts = [p.strip() for p in categories[0].split('>>')]
                if len(parts) > 0:
                    main_cat = parts[0]
                if len(parts) > 1:
                    sub_cat = parts[1]

            # Price handling
            price = row.get('retail_price')
            if pd.isna(price):
                price = row.get('discounted_price', 0)
                
            # Image handling
            # Format: '["http://img.com/1.jpg", "http://img.com/2.jpg"]'
            images_str = str(row.get('image', ''))
            image_url = ""
            urls = re.findall(r'"([^"]+)"', images_str)
            if urls:
                image_url = urls[0]

            processed.append({
                "id": str(row.get('uniq_id', idx)),
                "name": str(row.get('product_name', '')),
                "brand": str(row.get('brand', '')).replace('None', ''),
                "category": main_cat,
                "sub_category": sub_cat,
                "color": "", # Flipkart data rarely specifies this neatly in a column
                "material": "",
                "description": str(row.get('description', '')).replace('None', ''),
                "price": price,
                "currency": "INR",
                "url": str(row.get('product_url', '')),
                "image_url": image_url
            })
        except Exception as e:
            continue

    out_df = pd.DataFrame(processed)
    out_df.dropna(subset=['name'], inplace=True)
    out_df.fillna("", inplace=True)
    
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_PATH, index=False)
    log.info("Saved %d processed products to %s", len(out_df), OUT_PATH)

if __name__ == "__main__":
    download_and_process()
