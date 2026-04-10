"""FastAPI server for real-time recommendation serving."""

from __future__ import annotations

import os
import pickle
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import numpy as np
import torch
import yaml
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from src.model.sasrec import SASRec
from src.retrieval.faiss_index import FAISSIndex


class RecommendRequest(BaseModel):
    item_sequence: list[str]  # list of item IDs (strings)
    top_k: int = 10


class RecommendResponse(BaseModel):
    recommendations: list[dict]  # [{item_id, score, rank}]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load model, FAISS index, and mappings on startup; clean up on shutdown."""
    config_path = os.environ.get(
        "CONFIG_PATH", os.path.join("configs", "sasrec_amazon.yaml")
    )
    checkpoint_path = os.environ.get("CHECKPOINT_PATH", "")
    data_path = os.environ.get(
        "DATA_PATH", os.path.join("data", "processed", "amazon_beauty.pkl")
    )

    # Load config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Load data mappings
    with open(data_path, "rb") as f:
        data = pickle.load(f)

    # Build model
    model = SASRec(
        num_items=data["num_items"],
        hidden_size=config["hidden_size"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        max_seq_len=config["max_seq_len"],
        dropout=0.0,  # no dropout at inference
    )

    # Load checkpoint
    if checkpoint_path and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Build FAISS index
    faiss_idx = FAISSIndex(hidden_size=config["hidden_size"])
    faiss_idx.build_from_model(model)

    # Store in app.state
    app.state.model = model
    app.state.faiss_idx = faiss_idx
    app.state.idx2item = data["idx2item"]
    app.state.item2idx = data["item2idx"]
    app.state.config = config

    print(f"Server ready: {data['num_items']} items indexed")

    yield

    # Cleanup
    faiss_idx.index.reset()
    del app.state.model
    del app.state.faiss_idx
    print("Server shutdown: resources released")


app = FastAPI(
    title="Sequential Recommendation Engine", version="1.0.0", lifespan=lifespan
)


@app.post("/recommend", response_model=RecommendResponse)
def recommend(request: Request, req: RecommendRequest):
    """Generate top-K recommendations for an item sequence."""
    model: SASRec = request.app.state.model
    faiss_idx: FAISSIndex = request.app.state.faiss_idx
    idx2item: dict[int, str] = request.app.state.idx2item
    item2idx: dict[str, int] = request.app.state.item2idx
    config: dict = request.app.state.config

    if model is None or faiss_idx is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    max_seq_len = config.get("max_seq_len", 50)

    # Encode input sequence
    encoded = []
    for item_id in req.item_sequence:
        if item_id in item2idx:
            encoded.append(item2idx[item_id])
    if not encoded:
        raise HTTPException(status_code=400, detail="No valid items in sequence")

    # Pad/truncate
    if len(encoded) > max_seq_len:
        encoded = encoded[-max_seq_len:]
    pad_len = max_seq_len - len(encoded)
    padded = [0] * pad_len + encoded

    input_ids = torch.tensor([padded], dtype=torch.long)

    # Get user vector
    with torch.no_grad():
        hidden = model(input_ids)
        user_vec = hidden[:, -1, :].numpy()  # [1, H]

    # FAISS search
    distances, indices = faiss_idx.search(user_vec, k=req.top_k)

    # Build response
    recs = []
    for rank, (idx, score) in enumerate(zip(indices[0], distances[0])):
        item_idx = int(idx) + 1  # FAISS indices are 0-based, item IDs start at 1
        item_id = idx2item.get(item_idx, f"unknown_{item_idx}")
        recs.append({"item_id": item_id, "score": float(score), "rank": rank + 1})

    return RecommendResponse(recommendations=recs)


@app.get("/health")
def health(request: Request):
    faiss_idx: FAISSIndex | None = getattr(request.app.state, "faiss_idx", None)
    return {"status": "ok", "items_indexed": faiss_idx.index.ntotal if faiss_idx else 0}
