"""Unit tests for ranking metrics."""

import numpy as np
import pytest

from src.eval.metrics import (
    aggregate_metrics,
    compute_metrics,
    hit_at_k,
    mrr,
    ndcg_at_k,
)


class TestHitAtK:
    def test_hit_in_top_k(self):
        ranked = np.array([3, 7, 1, 5, 9, 2, 4, 8, 6, 10])
        assert hit_at_k(ranked, target=5, k=10) == 1.0

    def test_hit_at_first_position(self):
        ranked = np.array([5, 3, 7, 1])
        assert hit_at_k(ranked, target=5, k=1) == 1.0

    def test_miss(self):
        ranked = np.array([3, 7, 1, 5])
        assert hit_at_k(ranked, target=5, k=3) == 0.0

    def test_miss_not_in_list(self):
        ranked = np.array([3, 7, 1, 5])
        assert hit_at_k(ranked, target=99, k=10) == 0.0


class TestNDCGAtK:
    def test_perfect_ranking(self):
        ranked = np.array([5, 3, 7, 1])
        # target at position 0 -> 1/log2(2) = 1.0
        assert ndcg_at_k(ranked, target=5, k=10) == pytest.approx(1.0)

    def test_second_position(self):
        ranked = np.array([3, 5, 7, 1])
        # target at position 1 -> 1/log2(3)
        assert ndcg_at_k(ranked, target=5, k=10) == pytest.approx(1.0 / np.log2(3))

    def test_miss(self):
        ranked = np.array([3, 7, 1])
        assert ndcg_at_k(ranked, target=5, k=3) == 0.0


class TestMRR:
    def test_first_position(self):
        ranked = np.array([5, 3, 7, 1])
        assert mrr(ranked, target=5) == 1.0

    def test_third_position(self):
        ranked = np.array([3, 7, 5, 1])
        assert mrr(ranked, target=5) == pytest.approx(1.0 / 3)

    def test_not_found(self):
        ranked = np.array([3, 7, 1])
        assert mrr(ranked, target=99) == 0.0


class TestComputeMetrics:
    def test_all_metrics(self):
        ranked = np.array([3, 5, 7, 1, 9, 2, 4, 8, 6, 10])
        result = compute_metrics(ranked, target=5, k=10)
        assert result["HR@10"] == 1.0
        assert result["NDCG@10"] == pytest.approx(1.0 / np.log2(3))
        assert result["MRR"] == pytest.approx(0.5)


class TestAggregateMetrics:
    def test_average(self):
        metrics = [
            {"HR@10": 1.0, "NDCG@10": 1.0, "MRR": 1.0},
            {"HR@10": 0.0, "NDCG@10": 0.0, "MRR": 0.0},
        ]
        result = aggregate_metrics(metrics)
        assert result["HR@10"] == pytest.approx(0.5)
        assert result["NDCG@10"] == pytest.approx(0.5)
        assert result["MRR"] == pytest.approx(0.5)

    def test_empty(self):
        assert aggregate_metrics([]) == {}
