"""Loss functions for sequential recommendation training."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BPRLoss(nn.Module):
    """Bayesian Personalized Ranking loss.

    Encourages positive item scores to be higher than negative item scores.
    loss = -log(sigmoid(pos_score - neg_score))
    """

    def forward(
        self,
        pos_scores: torch.Tensor,
        neg_scores: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            pos_scores: [B, L] scores for positive (target) items
            neg_scores: [B, L] scores for negative items
            mask: [B, L] boolean mask, True = valid position (not padding)
        Returns:
            Scalar loss
        """
        loss = -F.logsigmoid(pos_scores - neg_scores)
        if mask is not None:
            loss = loss * mask.float()
            return loss.sum() / mask.float().sum().clamp(min=1)
        return loss.mean()


class BCELoss(nn.Module):
    """Binary Cross Entropy loss for sequential recommendation."""

    def forward(
        self,
        pos_scores: torch.Tensor,
        neg_scores: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            pos_scores: [B, L] scores for positive items
            neg_scores: [B, L] scores for negative items
            mask: [B, L] boolean mask
        Returns:
            Scalar loss
        """
        pos_loss = -F.logsigmoid(pos_scores)
        neg_loss = -F.logsigmoid(-neg_scores)
        loss = pos_loss + neg_loss
        if mask is not None:
            loss = loss * mask.float()
            return loss.sum() / mask.float().sum().clamp(min=1)
        return loss.mean()
