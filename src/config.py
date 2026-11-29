"""Paths and constants shared by every module.

The label order is fixed here and nowhere else. Do not reorder it: the frozen
Method 2 probability arrays in ``results/predictions/final_bert.npz`` use this
exact order, so any other order silently mis-scores the comparison.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

RESULTS_DIR = ROOT / "results"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
FIGURES_DIR = ROOT / "figures"
ARTIFACTS_DIR = ROOT / "artifacts"

LABELS: list[str] = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]

SEED = 42
DEV_FRAC = 0.10

FROZEN_BERT_NPZ = PREDICTIONS_DIR / "final_bert.npz"
FROZEN_BERT_RUN = RESULTS_DIR / "reference" / "bert_run_2026-11-26.json"

# Per-label threshold search grid used for both methods, so neither method gets a
# finer search than the other.
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)

METHOD2_PROVENANCE = (
    "Frozen outputs of a fine-tuned distilbert-base-uncased (2 epochs, lr 2e-5, "
    "batch 32, max_len 256), trained 2026-11-26 on the same train split by the same "
    "authors in the earlier course project. This submission re-scores the saved "
    "dev/test probabilities; it does not retrain the encoder."
)
