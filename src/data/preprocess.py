"""Preprocess Amazon reviews: filter, deduplicate, handle exposure bias, split."""

from __future__ import annotations

import os
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd

from src.data.download import download_dataset, load_raw_reviews

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
PROCESSED_DIR = os.path.normpath(PROCESSED_DIR)


def build_interaction_df(reviews: list[dict]) -> pd.DataFrame:
    """Convert raw reviews to a DataFrame with relevant columns."""
    rows = []
    for r in reviews:
        rows.append(
            {
                "user_id": r["reviewerID"],
                "item_id": r["asin"],
                "rating": r.get("overall", 0.0),
                "timestamp": r.get("unixReviewTime", 0),
            }
        )
    df = pd.DataFrame(rows)
    df["timestamp"] = (
        pd.to_numeric(df["timestamp"], errors="coerce").fillna(0).astype(int)
    )
    return df


def filter_cold(df: pd.DataFrame, min_interactions: int = 5) -> pd.DataFrame:
    """Iteratively remove users and items with fewer than min_interactions."""
    while True:
        user_counts = df["user_id"].value_counts()
        item_counts = df["item_id"].value_counts()
        valid_users = user_counts[user_counts >= min_interactions].index
        valid_items = item_counts[item_counts >= min_interactions].index
        filtered = df[df["user_id"].isin(valid_users) & df["item_id"].isin(valid_items)]
        if len(filtered) == len(df):
            break
        df = filtered
    return df.reset_index(drop=True)


def remove_duplicate_sessions(
    df: pd.DataFrame, window_seconds: int = 3600
) -> pd.DataFrame:
    """Remove duplicate interactions: same user clicking same item within window."""
    df = df.sort_values(["user_id", "item_id", "timestamp"]).reset_index(drop=True)
    keep = [True] * len(df)
    prev_user, prev_item, prev_ts = None, None, 0
    for i in range(len(df)):
        row = df.iloc[i]
        if (
            row["user_id"] == prev_user
            and row["item_id"] == prev_item
            and (row["timestamp"] - prev_ts) < window_seconds
        ):
            keep[i] = False
        else:
            prev_user, prev_item, prev_ts = (
                row["user_id"],
                row["item_id"],
                row["timestamp"],
            )
    return df[keep].reset_index(drop=True)


def build_user_sequences(df: pd.DataFrame) -> dict[str, list[str]]:
    """Build time-sorted item sequences per user."""
    df = df.sort_values(["user_id", "timestamp"])
    sequences = defaultdict(list)
    for _, row in df.iterrows():
        sequences[row["user_id"]].append(row["item_id"])
    return dict(sequences)


def compute_exposure_bias(
    df: pd.DataFrame,
) -> dict[str, set[str]]:
    """Record items never seen by each user (unexposed items).

    Returns a dict mapping user_id -> set of item_ids never interacted with.
    For large datasets, we sample a subset of negative items per user.
    """
    all_items = set(df["item_id"].unique())
    user_items = df.groupby("user_id")["item_id"].apply(set).to_dict()
    exposure_bias = {}
    for uid, seen in user_items.items():
        unseen = all_items - seen
        # Store at most 1000 unexposed items per user to save memory
        if len(unseen) > 1000:
            unseen = set(np.random.choice(list(unseen), 1000, replace=False))
        exposure_bias[uid] = unseen
    return exposure_bias


def encode_ids(
    user_sequences: dict[str, list[str]],
) -> tuple[dict[int, list[int]], dict[str, int], dict[str, int], dict[int, str]]:
    """Map string IDs to contiguous integers (0 reserved for padding)."""
    item_set = set()
    for seq in user_sequences.values():
        item_set.update(seq)

    user2idx = {u: i + 1 for i, u in enumerate(sorted(user_sequences.keys()))}
    item2idx = {it: i + 1 for i, it in enumerate(sorted(item_set))}
    idx2item = {v: k for k, v in item2idx.items()}

    encoded_seqs = {}
    for uid, seq in user_sequences.items():
        encoded_seqs[user2idx[uid]] = [item2idx[it] for it in seq]

    return encoded_seqs, user2idx, item2idx, idx2item


def time_split(
    encoded_seqs: dict[int, list[int]],
) -> tuple[dict[int, list[int]], dict[int, list[int]], dict[int, list[int]]]:
    """Split each user's sequence by time: all-but-last-2 / second-to-last / last.

    This is the standard leave-one-out evaluation for sequential recommendation.
    """
    train, val, test = {}, {}, {}
    for uid, seq in encoded_seqs.items():
        if len(seq) < 3:
            train[uid] = seq
            continue
        train[uid] = seq[:-2]
        val[uid] = seq[:-1]  # train + val_target (last item is val target)
        test[uid] = seq  # full sequence (last item is test target)
    return train, val, test


def preprocess_pipeline(min_interactions: int = 5) -> dict:
    """Run the full preprocessing pipeline and save artifacts."""
    # Download & load
    json_path = download_dataset()
    reviews = load_raw_reviews(json_path)
    print(f"Raw reviews: {len(reviews)}")

    # Build DataFrame
    df = build_interaction_df(reviews)
    print(f"Interactions after parsing: {len(df)}")

    # Filter cold users/items
    df = filter_cold(df, min_interactions)
    print(f"After cold filtering (>={min_interactions}): {len(df)}")

    # Remove duplicate sessions
    df = remove_duplicate_sessions(df)
    print(f"After dedup: {len(df)}")

    # Build sequences
    user_sequences = build_user_sequences(df)
    print(f"Users: {len(user_sequences)}")

    # Exposure bias
    exposure_bias = compute_exposure_bias(df)

    # Encode IDs
    encoded_seqs, user2idx, item2idx, idx2item = encode_ids(user_sequences)
    num_items = len(item2idx)
    num_users = len(user2idx)
    print(f"Encoded: {num_users} users, {num_items} items")

    # Time-based split
    train_seqs, val_seqs, test_seqs = time_split(encoded_seqs)
    print(f"Split: train={len(train_seqs)}, val={len(val_seqs)}, test={len(test_seqs)}")

    # Save
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    data = {
        "train_seqs": train_seqs,
        "val_seqs": val_seqs,
        "test_seqs": test_seqs,
        "user2idx": user2idx,
        "item2idx": item2idx,
        "idx2item": idx2item,
        "num_users": num_users,
        "num_items": num_items,
        "exposure_bias": exposure_bias,
    }
    save_path = os.path.join(PROCESSED_DIR, "amazon_beauty.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(data, f)
    print(f"Saved processed data to {save_path}")
    return data


if __name__ == "__main__":
    preprocess_pipeline()
