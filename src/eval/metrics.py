"""Ranking evaluation metrics: HR@K, NDCG@K, MRR."""

from __future__ import annotations

import numpy as np


def hit_at_k(ranked_list: np.ndarray, target: int, k: int = 10) -> float:
    """Hit Rate @ K: 1 if target is in top-K, else 0."""
    return 1.0 if target in ranked_list[:k] else 0.0


def ndcg_at_k(ranked_list: np.ndarray, target: int, k: int = 10) -> float:
    """Normalized Discounted Cumulative Gain @ K."""
    top_k = ranked_list[:k]
    for i, item in enumerate(top_k):
        if item == target:
            return 1.0 / np.log2(i + 2)  # position is 0-indexed, DCG uses log2(rank+1)
    return 0.0


def mrr(ranked_list: np.ndarray, target: int) -> float:
    """Mean Reciprocal Rank: 1/rank of the target item."""
    for i, item in enumerate(ranked_list):
        if item == target:
            return 1.0 / (i + 1)
    return 0.0


def compute_metrics(
    ranked_list: np.ndarray, target: int, k: int = 10
) -> dict[str, float]:
    """Compute all metrics for a single prediction."""
    return {
        f"HR@{k}": hit_at_k(ranked_list, target, k),
        f"NDCG@{k}": ndcg_at_k(ranked_list, target, k),
        "MRR": mrr(ranked_list, target),
    }


def aggregate_metrics(metric_list: list[dict[str, float]]) -> dict[str, float]:
    """Average metrics across all users."""
    if not metric_list:
        return {}
    keys = metric_list[0].keys()
    return {k: float(np.mean([m[k] for m in metric_list])) for k in keys}
