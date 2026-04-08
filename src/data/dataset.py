"""PyTorch Dataset for sequential recommendation training."""

from __future__ import annotations

import os
import pickle
import random

import torch
from torch.utils.data import Dataset

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
PROCESSED_DIR = os.path.normpath(PROCESSED_DIR)


def load_processed_data(path: str | None = None) -> dict:
    """Load the preprocessed pickle file."""
    if path is None:
        path = os.path.join(PROCESSED_DIR, "amazon_beauty.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)


class SASRecDataset(Dataset):
    """Training dataset: for each user, sample a subsequence and a negative item."""

    def __init__(
        self,
        user_seqs: dict[int, list[int]],
        num_items: int,
        max_seq_len: int = 50,
    ):
        self.user_seqs = user_seqs
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.user_ids = list(user_seqs.keys())

    def __len__(self) -> int:
        return len(self.user_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        uid = self.user_ids[idx]
        seq = self.user_seqs[uid]

        # Pad or truncate to max_seq_len
        # Input: seq[:-1], Target: seq[1:]  (shifted by 1)
        input_ids = seq[:-1]
        target_ids = seq[1:]

        # Truncate from the left (keep most recent)
        if len(input_ids) > self.max_seq_len:
            input_ids = input_ids[-self.max_seq_len :]
            target_ids = target_ids[-self.max_seq_len :]

        # Sample negative items for each position
        item_set = set(seq)
        neg_ids = []
        for _ in range(len(target_ids)):
            neg = random.randint(1, self.num_items)
            while neg in item_set:
                neg = random.randint(1, self.num_items)
            neg_ids.append(neg)

        # Pad from the left with zeros
        pad_len = self.max_seq_len - len(input_ids)
        input_ids = [0] * pad_len + input_ids
        target_ids = [0] * pad_len + target_ids
        neg_ids = [0] * pad_len + neg_ids

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "target_ids": torch.tensor(target_ids, dtype=torch.long),
            "neg_ids": torch.tensor(neg_ids, dtype=torch.long),
        }


class SASRecEvalDataset(Dataset):
    """Evaluation dataset: full sequence, predict the last item."""

    def __init__(
        self,
        user_seqs: dict[int, list[int]],
        num_items: int,
        max_seq_len: int = 50,
    ):
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        # Only keep users with at least 3 interactions
        self.users = []
        self.inputs = []
        self.targets = []
        for uid, seq in user_seqs.items():
            if len(seq) < 3:
                continue
            self.users.append(uid)
            self.inputs.append(seq[:-1])
            self.targets.append(seq[-1])

    def __len__(self) -> int:
        return len(self.users)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        input_ids = self.inputs[idx]
        target = self.targets[idx]

        # Truncate from the left
        if len(input_ids) > self.max_seq_len:
            input_ids = input_ids[-self.max_seq_len :]

        # Pad from the left
        pad_len = self.max_seq_len - len(input_ids)
        input_ids = [0] * pad_len + input_ids

        return {
            "user_id": torch.tensor(self.users[idx], dtype=torch.long),
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "target_id": torch.tensor(target, dtype=torch.long),
            "seq_len": torch.tensor(len(self.inputs[idx]), dtype=torch.long),
        }
