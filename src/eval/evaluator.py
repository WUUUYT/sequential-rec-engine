"""Evaluation logic: full ranking and group-based analysis."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.eval.metrics import aggregate_metrics, compute_metrics
from src.model.sasrec import SASRec


def evaluate(
    model: SASRec,
    eval_loader: DataLoader,
    num_items: int,
    k: int = 10,
    device: str = "cpu",
) -> dict[str, float]:
    """Evaluate model on the eval set using full item ranking."""
    model.eval()
    all_metrics = []

    with torch.no_grad():
        for batch in tqdm(eval_loader, desc="Evaluating", leave=False):
            input_ids = batch["input_ids"].to(device)  # [B, L]
            targets = batch["target_id"]  # [B] (python ints)

            # Get user representations from last position
            hidden = model(input_ids)  # [B, L, H]
            user_repr = hidden[:, -1, :]  # [B, H]

            # Score all items
            all_item_emb = model.get_all_item_embeddings()  # [num_items, H]
            scores = torch.matmul(user_repr, all_item_emb.T)  # [B, num_items]

            # For each user, get ranked item list
            _, indices = torch.topk(scores, k=min(k, num_items), dim=-1)
            ranked = (indices + 1).cpu().numpy()  # +1 because item IDs start at 1

            for i in range(len(targets)):
                target = targets[i]
                if isinstance(target, torch.Tensor):
                    target = target.item()
                metrics = compute_metrics(ranked[i], int(target), k)
                all_metrics.append(metrics)

    return aggregate_metrics(all_metrics)


def evaluate_by_group(
    model: SASRec,
    eval_loader: DataLoader,
    num_items: int,
    k: int = 10,
    device: str = "cpu",
    group_boundaries: tuple[int, ...] = (5, 20),
) -> dict[str, dict[str, float]]:
    """Evaluate model with user grouping by interaction count.

    Groups:
        - light: seq_len < group_boundaries[0]
        - medium: group_boundaries[0] <= seq_len <= group_boundaries[1]
        - heavy: seq_len > group_boundaries[1]
    """
    model.eval()
    group_metrics: dict[str, list[dict[str, float]]] = {
        "light": [],
        "medium": [],
        "heavy": [],
        "all": [],
    }

    low, high = group_boundaries

    with torch.no_grad():
        for batch in tqdm(eval_loader, desc="Group eval", leave=False):
            input_ids = batch["input_ids"].to(device)
            targets = batch["target_id"]
            seq_lens = batch["seq_len"]

            hidden = model(input_ids)
            user_repr = hidden[:, -1, :]

            all_item_emb = model.get_all_item_embeddings()
            scores = torch.matmul(user_repr, all_item_emb.T)

            _, indices = torch.topk(scores, k=min(k, num_items), dim=-1)
            ranked = (indices + 1).cpu().numpy()

            for i in range(len(targets)):
                target = targets[i]
                if isinstance(target, torch.Tensor):
                    target = target.item()
                seq_len = seq_lens[i]
                if isinstance(seq_len, torch.Tensor):
                    seq_len = seq_len.item()

                m = compute_metrics(ranked[i], int(target), k)
                group_metrics["all"].append(m)

                if seq_len < low:
                    group_metrics["light"].append(m)
                elif seq_len <= high:
                    group_metrics["medium"].append(m)
                else:
                    group_metrics["heavy"].append(m)

    return {group: aggregate_metrics(ml) for group, ml in group_metrics.items() if ml}
