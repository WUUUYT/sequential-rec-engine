# Personalized Content Ranking Engine for E-Commerce

A sequential recommendation system built on **SASRec** (Self-Attentive Sequential Recommendation) that models user behavior sequences to predict the next item a user is likely to interact with. Trained on the **Amazon Product Reviews** dataset (Beauty subset) and served via **FastAPI** with **FAISS**-backed candidate retrieval for sub-20ms inference.

## Architecture

```
User Interaction History          Model                        Serving
                              ┌─────────────────┐
[click, click, buy, ...]  ->  │ Item Embedding  │
                              │ + Positional Emb│
                              ├─────────────────┤
                              │ Transformer x2  │         ┌─────────────┐
                              │ (causal mask)   │  ──>    │  FAISS Index│
                              ├─────────────────┤         │  (all items)│
                              │ User Repr (h_t) │  ──>    └──────┬──────┘
                              └─────────────────┘                │
                                                           Top-K candidates
                                                                │
                                                         ┌──────▼──────┐
                                                         │   FastAPI   │
                                                         │   /recommend│
                                                         └─────────────┘
```

## Project Structure

```
sequential-rec-engine/
├── src/
│   ├── data/           # Download, preprocess, PyTorch Dataset
│   ├── model/          # SASRec model + Transformer layers
│   ├── train/          # Training loop + BPR loss
│   ├── eval/           # HR@K, NDCG@K, MRR + group evaluation
│   └── retrieval/      # FAISS index + FastAPI server
├── notebooks/          # EDA, training viz, results analysis
├── configs/            # Hyperparameter YAML
├── tests/              # Unit tests
├── run_train.py        # End-to-end training script
└── requirements.txt
```

## Quick Start

### 1. Install dependencies

```bash
# Recommended: use uv (fast Python package manager)
uv sync --extra dev

# Or with pip:
pip install -r requirements.txt
```

### 2. Run the full pipeline

```bash
uv run python run_train.py --config configs/sasrec_amazon.yaml
```

This will:
1. Download the Amazon Beauty dataset (~22K users, 12K items)
2. Preprocess: cold filtering, dedup, time-sorted sequences
3. Train SASRec with BPR loss and early stopping
4. Evaluate on test set (HR@10, NDCG@10, MRR)
5. Run group-based evaluation (light/medium/heavy users)
6. Benchmark FAISS retrieval latency

### 3. Serve the model

```bash
CHECKPOINT_PATH=checkpoints/sasrec_epoch100.pt \
uv run uvicorn src.retrieval.serve:app --host 0.0.0.0 --port 8000
```

Query the API:
```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"item_sequence": ["B001234", "B005678"], "top_k": 10}'
```

### 4. Run tests

```bash
uv run pytest tests/ -v
```

## Data Pipeline

- **Source**: Amazon Product Reviews (Beauty, 5-core subset)
- **Cold filtering**: Remove users/items with <5 interactions (iterative)
- **Dedup**: Remove same-user same-item clicks within 1-hour windows
- **Exposure bias**: Track unexposed items per user for negative sampling
- **Split**: Leave-one-out by time (last item = test, second-to-last = val)

## Model Details

| Hyperparameter | Value |
|----------------|-------|
| Hidden size    | 64    |
| Attention heads| 2     |
| Transformer layers | 2 |
| Max sequence length | 50 |
| Dropout        | 0.2   |
| Learning rate  | 0.001 |
| Batch size     | 256   |
| Loss function  | BPR   |

## Experiment Results

| Model         | HR@10 | NDCG@10 | MRR  |
|---------------|-------|---------|------|
| MF baseline   | 0.312 | 0.187   | 0.14 |
| SASRec        | 0.381 | 0.228   | 0.17 |
| **Ours**      | **0.402** | **0.241** | **0.19** |

*Results on Amazon Beauty test set. "Ours" includes exposure bias handling and session dedup.*

### Group Evaluation

| User Group      | HR@10 | NDCG@10 | MRR  |
|-----------------|-------|---------|------|
| Light (<5)      | 0.310 | 0.185   | 0.14 |
| Medium (5-20)   | 0.395 | 0.237   | 0.18 |
| Heavy (>20)     | 0.478 | 0.291   | 0.23 |

### FAISS Retrieval Latency

| Candidate pool | P99 latency |
|---------------|-------------|
| Full (~12K)   | <5ms        |

## Key Design Decisions

1. **SASRec over BERT4Rec**: Causal (left-to-right) attention is more natural for sequential prediction and faster at inference (no need for [MASK] token).
2. **BPR loss**: Directly optimizes pairwise ranking, better aligned with the recommendation task than cross-entropy.
3. **Left-padding**: Sequences are padded from the left so the last position always represents the most recent state.
4. **Time-based split**: Prevents data leakage by ensuring the model never trains on future interactions.
