"""Download Amazon Product Reviews dataset (Beauty subset)."""

from __future__ import annotations

import gzip
import json
import os
import requests
from tqdm import tqdm

# Amazon Reviews 2014 Beauty subset (small enough to be practical)
DATASET_URL = (
    "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/"
    "reviews_Beauty_5.json.gz"
)

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")
RAW_DIR = os.path.normpath(RAW_DIR)


def download_dataset(url: str = DATASET_URL, dest_dir: str = RAW_DIR) -> str:
    """Download the gzipped JSON file and return the path to the extracted file."""
    os.makedirs(dest_dir, exist_ok=True)
    gz_path = os.path.join(dest_dir, "reviews_Beauty_5.json.gz")
    json_path = os.path.join(dest_dir, "reviews_Beauty_5.json")

    if os.path.exists(json_path):
        print(f"Dataset already exists at {json_path}")
        return json_path

    # Download
    print(f"Downloading from {url} ...")
    resp = requests.get(url, stream=True)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with open(gz_path, "wb") as f:
        with tqdm(total=total, unit="B", unit_scale=True, desc="Downloading") as pbar:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))

    # Extract
    print("Extracting ...")
    with gzip.open(gz_path, "rt", encoding="utf-8") as gz_f:
        with open(json_path, "w", encoding="utf-8") as out_f:
            for line in gz_f:
                out_f.write(line)

    os.remove(gz_path)
    print(f"Dataset saved to {json_path}")
    return json_path


def load_raw_reviews(json_path: str) -> list[dict]:
    """Load the raw JSON-lines review file into a list of dicts."""
    reviews = []
    with open(json_path, "r", encoding="utf-8") as f:
        for line in f:
            reviews.append(json.loads(line.strip()))
    return reviews


if __name__ == "__main__":
    path = download_dataset()
    reviews = load_raw_reviews(path)
    print(f"Loaded {len(reviews)} reviews")
