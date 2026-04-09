"""Training loop for SASRec."""

from __future__ import annotations

import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.eval.evaluator import evaluate
from src.model.sasrec import SASRec
from src.train.loss import BPRLoss


class SASRecTrainer:
    """Handles training, validation, and checkpoint saving."""

    def __init__(
        self,
        model: SASRec,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_items: int,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        device: str = "cpu",
        checkpoint_dir: str = "checkpoints",
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_items = num_items
        self.device = device
        self.checkpoint_dir = checkpoint_dir

        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.loss_fn = BPRLoss()

        os.makedirs(checkpoint_dir, exist_ok=True)
        self.train_losses: list[float] = []
        self.val_metrics_history: list[dict[str, float]] = []

    def train_epoch(self) -> float:
        """Train for one epoch, return average loss."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in tqdm(self.train_loader, desc="Training", leave=False):
            input_ids = batch["input_ids"].to(self.device)  # [B, L]
            target_ids = batch["target_ids"].to(self.device)  # [B, L]
            neg_ids = batch["neg_ids"].to(self.device)  # [B, L]

            # Forward pass
            hidden = self.model(input_ids)  # [B, L, H]

            # Compute scores for positive and negative items
            pos_emb = self.model.item_embedding(target_ids)  # [B, L, H]
            neg_emb = self.model.item_embedding(neg_ids)  # [B, L, H]

            pos_scores = (hidden * pos_emb).sum(dim=-1)  # [B, L]
            neg_scores = (hidden * neg_emb).sum(dim=-1)  # [B, L]

            # Mask out padding positions
            mask = target_ids != 0  # [B, L]

            loss = self.loss_fn(pos_scores, neg_scores, mask)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def validate(self, k: int = 10) -> dict[str, float]:
        """Run validation and return metrics."""
        return evaluate(
            self.model, self.val_loader, self.num_items, k=k, device=self.device
        )

    def save_checkpoint(self, epoch: int, metrics: dict[str, float]):
        """Save model checkpoint."""
        path = os.path.join(self.checkpoint_dir, f"sasrec_epoch{epoch}.pt")
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "metrics": metrics,
            },
            path,
        )
        return path

    def train(
        self,
        num_epochs: int = 200,
        eval_every: int = 10,
        patience: int = 20,
        k: int = 10,
    ) -> dict:
        """Full training loop with early stopping."""
        best_ndcg = 0.0
        best_epoch = 0
        no_improve = 0

        for epoch in range(1, num_epochs + 1):
            t0 = time.time()
            loss = self.train_epoch()
            elapsed = time.time() - t0
            self.train_losses.append(loss)
            print(f"Epoch {epoch}/{num_epochs} | Loss: {loss:.4f} | Time: {elapsed:.1f}s")

            if epoch % eval_every == 0:
                metrics = self.validate(k=k)
                self.val_metrics_history.append(metrics)
                ndcg_key = f"NDCG@{k}"
                print(f"  Val metrics: {metrics}")

                if metrics.get(ndcg_key, 0) > best_ndcg:
                    best_ndcg = metrics[ndcg_key]
                    best_epoch = epoch
                    no_improve = 0
                    self.save_checkpoint(epoch, metrics)
                    print(f"  New best! NDCG@{k}={best_ndcg:.4f}")
                else:
                    no_improve += eval_every

                if no_improve >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

        print(f"\nBest epoch: {best_epoch}, Best NDCG@{k}: {best_ndcg:.4f}")
        return {
            "best_epoch": best_epoch,
            "best_ndcg": best_ndcg,
            "train_losses": self.train_losses,
            "val_metrics_history": self.val_metrics_history,
        }
