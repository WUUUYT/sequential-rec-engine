"""FAISS index for fast candidate retrieval."""

from __future__ import annotations

import time

import faiss
import numpy as np
import torch

from src.model.sasrec import SASRec


class FAISSIndex:
    """Build and query a FAISS index over item embeddings."""

    def __init__(self, hidden_size: int, use_gpu: bool = False):
        self.hidden_size = hidden_size
        self.index = faiss.IndexFlatIP(hidden_size)  # inner product similarity
        self.use_gpu = use_gpu
        if use_gpu and faiss.get_num_gpus() > 0:
            self.index = faiss.index_cpu_to_all_gpus(self.index)

    def build_from_model(self, model: SASRec):
        """Extract item embeddings from model and add to index."""
        model.eval()
        with torch.no_grad():
            item_emb = model.get_all_item_embeddings().cpu().numpy()
        # Normalize for inner product = cosine similarity
        faiss.normalize_L2(item_emb)
        self.index.add(item_emb.astype(np.float32))  # type: ignore
        print(f"FAISS index built with {self.index.ntotal} items")

    def build_from_embeddings(self, embeddings: np.ndarray):
        """Add pre-computed embeddings to the index."""
        emb = embeddings.astype(np.float32).copy()
        faiss.normalize_L2(emb)
        self.index.add(emb)  # type: ignore
        print(f"FAISS index built with {self.index.ntotal} items")

    def search(
        self, query_vectors: np.ndarray, k: int = 100
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search for top-K nearest items.

        Args:
            query_vectors: [N, H] user representation vectors
            k: number of candidates to retrieve
        Returns:
            distances: [N, K] similarity scores
            indices: [N, K] item indices (0-based, add 1 for item IDs)
        """
        q = query_vectors.astype(np.float32).copy()
        faiss.normalize_L2(q)
        distances, indices = self.index.search(q, k)  # type: ignore
        return distances, indices

    def benchmark(
        self,
        query_vectors: np.ndarray,
        k_values: list[int] = [10, 100],
        n_queries: int = 100,
    ) -> dict[int, float]:
        """Benchmark retrieval latency for different k values.

        Returns:
            Dict mapping k -> average latency in ms
        """
        n = min(n_queries, len(query_vectors))
        q = query_vectors[:n].astype(np.float32).copy()
        faiss.normalize_L2(q)

        results = {}
        for k in k_values:
            # Warmup
            self.index.search(q[:1], k)  # type: ignore

            t0 = time.time()
            for i in range(n):
                self.index.search(q[i : i + 1], k)  # type: ignore
            elapsed = (time.time() - t0) * 1000  # ms
            avg_ms = elapsed / n
            results[k] = avg_ms
            print(f"  k={k}: avg {avg_ms:.2f} ms/query ({n} queries)")

        return results


def get_user_vectors(
    model: SASRec, input_sequences: torch.Tensor, device: str = "cpu"
) -> np.ndarray:
    """Get user representation vectors from input sequences.

    Args:
        model: trained SASRec model
        input_sequences: [N, L] padded input sequences
        device: compute device
    Returns:
        user_vectors: [N, H] numpy array
    """
    model.eval()
    model.to(device)
    with torch.no_grad():
        hidden = model(input_sequences.to(device))  # [N, L, H]
        user_vectors = hidden[:, -1, :].cpu().numpy()  # last position
    return user_vectors
