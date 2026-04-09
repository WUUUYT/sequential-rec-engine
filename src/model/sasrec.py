"""SASRec: Self-Attentive Sequential Recommendation."""

import torch
import torch.nn as nn

from src.model.layers import TransformerBlock


class SASRec(nn.Module):
    """SASRec model for sequential recommendation.

    Architecture:
        Item Embedding + Positional Embedding
        -> N x TransformerBlock (causal masked self-attention + FFN)
        -> Output projection (dot product with item embeddings)
    """

    def __init__(
        self,
        num_items: int,
        hidden_size: int = 64,
        num_heads: int = 2,
        num_layers: int = 2,
        max_seq_len: int = 50,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.num_items = num_items
        self.hidden_size = hidden_size
        self.max_seq_len = max_seq_len

        # Embeddings (item 0 = padding)
        self.item_embedding = nn.Embedding(num_items + 1, hidden_size, padding_idx=0)
        self.position_embedding = nn.Embedding(max_seq_len, hidden_size)

        self.emb_dropout = nn.Dropout(dropout)
        self.final_norm = nn.LayerNorm(hidden_size)

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [TransformerBlock(hidden_size, num_heads, dropout) for _ in range(num_layers)]
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.item_embedding.weight[1:])  # skip padding
        nn.init.xavier_uniform_(self.position_embedding.weight)

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Create causal attention mask: True = masked (cannot attend)."""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)
        return mask

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: [B, L] item ID sequence (0 = padding)
        Returns:
            hidden: [B, L, H] hidden states for each position
        """
        B, L = input_ids.shape
        device = input_ids.device

        # Embeddings
        positions = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        x = self.item_embedding(input_ids) + self.position_embedding(positions)
        x = self.emb_dropout(x)

        # Mask out padding positions
        padding_mask = (input_ids == 0)  # [B, L]
        x = x * (~padding_mask).unsqueeze(-1).float()

        # Causal attention mask
        attn_mask = self._causal_mask(L, device)

        # Transformer layers
        for block in self.blocks:
            x = block(x, attn_mask)
            x = x * (~padding_mask).unsqueeze(-1).float()

        x = self.final_norm(x)
        return x

    def predict(self, input_ids: torch.Tensor, candidate_ids: torch.Tensor) -> torch.Tensor:
        """Score candidates given input sequence.

        Args:
            input_ids: [B, L] input sequence
            candidate_ids: [B, C] candidate item IDs
        Returns:
            scores: [B, C] relevance scores
        """
        hidden = self.forward(input_ids)  # [B, L, H]
        user_repr = hidden[:, -1, :]  # [B, H] — last position
        candidate_emb = self.item_embedding(candidate_ids)  # [B, C, H]
        scores = torch.bmm(candidate_emb, user_repr.unsqueeze(-1)).squeeze(-1)  # [B, C]
        return scores

    def get_all_item_embeddings(self) -> torch.Tensor:
        """Return embeddings for all items (excluding padding)."""
        return self.item_embedding.weight[1:]  # [num_items, H]
