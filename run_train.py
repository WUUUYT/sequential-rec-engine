"""Main training script: data prep -> train -> evaluate -> FAISS benchmark."""

import argparse
import os
import pickle

import torch
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import SASRecDataset, SASRecEvalDataset, load_processed_data
from src.data.preprocess import preprocess_pipeline
from src.eval.evaluator import evaluate, evaluate_by_group
from src.model.sasrec import SASRec
from src.retrieval.faiss_index import FAISSIndex, get_user_vectors
from src.train.trainer import SASRecTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sasrec_amazon.yaml")
    parser.add_argument("--skip-preprocess", action="store_true")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Step 1: Preprocess data
    data_path = cfg.get("data_path", "data/processed/amazon_beauty.pkl")
    if not args.skip_preprocess or not os.path.exists(data_path):
        print("\n=== Step 1: Preprocessing data ===")
        data = preprocess_pipeline()
    else:
        print("\n=== Step 1: Loading preprocessed data ===")
        data = load_processed_data(data_path)

    num_items = data["num_items"]
    print(f"Items: {num_items}, Users: {data['num_users']}")

    # Step 2: Build dataloaders
    print("\n=== Step 2: Building datasets ===")
    train_ds = SASRecDataset(data["train_seqs"], num_items, cfg["max_seq_len"])
    val_ds = SASRecEvalDataset(data["val_seqs"], num_items, cfg["max_seq_len"])
    test_ds = SASRecEvalDataset(data["test_seqs"], num_items, cfg["max_seq_len"])

    train_loader = DataLoader(
        train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=0
    )
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], num_workers=0)

    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    # Step 3: Build and train model
    print("\n=== Step 3: Training SASRec ===")
    model = SASRec(
        num_items=num_items,
        hidden_size=cfg["hidden_size"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        max_seq_len=cfg["max_seq_len"],
        dropout=cfg["dropout"],
    )
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    trainer = SASRecTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_items=num_items,
        lr=cfg["lr"],
        device=device,
        checkpoint_dir=cfg.get("checkpoint_dir", "checkpoints"),
    )

    train_results = trainer.train(
        num_epochs=cfg["epochs"],
        eval_every=cfg.get("eval_every", 10),
        patience=cfg.get("patience", 20),
        k=cfg["k"],
    )

    # Step 4: Test evaluation
    print("\n=== Step 4: Test set evaluation ===")
    # Load best checkpoint
    best_epoch = train_results["best_epoch"]
    ckpt_path = os.path.join(cfg.get("checkpoint_dir", "checkpoints"), f"sasrec_epoch{best_epoch}.pt")
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded best checkpoint from epoch {best_epoch}")

    test_metrics = evaluate(model, test_loader, num_items, k=cfg["k"], device=device)
    print(f"Test metrics: {test_metrics}")

    # Group evaluation
    print("\n=== Step 5: Group evaluation ===")
    group_boundaries = tuple(cfg.get("group_boundaries", [5, 20]))
    group_metrics = evaluate_by_group(
        model, test_loader, num_items, k=cfg["k"], device=device,
        group_boundaries=group_boundaries,
    )
    for group, metrics in group_metrics.items():
        print(f"  {group}: {metrics}")

    # Step 6: FAISS benchmark
    print("\n=== Step 6: FAISS retrieval benchmark ===")
    faiss_idx = FAISSIndex(hidden_size=cfg["hidden_size"])
    faiss_idx.build_from_model(model)

    # Get some user vectors for benchmarking
    sample_batch = next(iter(test_loader))
    user_vecs = get_user_vectors(model, sample_batch["input_ids"], device=device)
    faiss_idx.benchmark(user_vecs, k_values=[10, 100], n_queries=min(100, len(user_vecs)))

    print("\nDone!")


if __name__ == "__main__":
    main()
