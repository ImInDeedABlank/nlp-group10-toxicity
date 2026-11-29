"""Method 2: score the *frozen* DistilBERT outputs. No training, ever.

The fine-tuned encoder was trained on 2026-11-26 by the same authors in the
earlier course project. ``results/predictions/final_bert.npz`` holds its saved
dev/test probabilities. This module only reads those arrays; it never imports
torch or transformers and never calls a training routine.

What it does, in order:

1. Load the frozen arrays (ids, gold labels, probabilities).
2. Re-derive per-label thresholds from ``dev_probs`` with
   :func:`src.metrics.tune_thresholds` and assert they agree with the
   thresholds stored in the npz (the operating point the original run picked)
   within ``TOLERANCE`` = 0.011. Both arrays are reported in the JSON.
3. Score the requested split with :func:`src.metrics.compute`.
4. Write a result JSON that follows the SPEC section 6 schema and records the
   provenance of the original run.

CLI
---
    python -m src.bert_frozen --split dev  --out results/bert_dev.json
    python -m src.bert_frozen --split test --out results/bert_test.json
    python -m src.bert_frozen --npz results/predictions/final_bert.npz \
        --out results/bert_test.json        # split inferred from the file name
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn

from .config import FROZEN_BERT_NPZ, LABELS, METHOD2_PROVENANCE, RESULTS_DIR
from .metrics import compute, summary_line, tune_thresholds

# The stored thresholds came from a coarse grid search in the original run; the
# SPEC allows a small disagreement between that search and ours.
TOLERANCE = 0.011

# Recorded provenance of the original run (SPEC section 3, and
# results/reference/bert_run_2026-11-26.json).
ORIGINAL_CREATED_AT = "2026-11-26T14:49:06Z"
ORIGINAL_MODEL = "distilbert-base-uncased"

SPLITS = ("dev", "test")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sanitize(obj):
    """Make numpy types and NaN JSON-safe (NaN -> null)."""
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize(obj.tolist())
    if isinstance(obj, np.generic):
        return _sanitize(obj.item())
    if isinstance(obj, float):
        return None if math.isnan(obj) else obj
    return obj


def _dump(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(_sanitize(payload), fh, indent=2)
        fh.write("\n")


def load_run(path: str | Path | None = None) -> dict:
    """Load the frozen Method 2 arrays and provenance.

    Returns
    -------
    dict with keys:
        path, run_name, labels_order, thresholds (6,), config (dict),
        dev:  {ids (n,), labels (n,6) int8, probs (n,6) float64},
        test: {ids (n,), labels (n,6) int8, probs (n,6) float64}

    The label order is validated against ``config.LABELS``; a mismatch raises
    instead of silently mis-scoring six labels.
    """
    npz_path = Path(path) if path is not None else FROZEN_BERT_NPZ
    if not npz_path.exists():
        raise FileNotFoundError(f"frozen Method 2 predictions not found: {npz_path}")

    with np.load(npz_path, allow_pickle=True) as data:
        missing = [k for k in ("dev_ids", "test_ids", "dev_probs", "test_probs",
                               "dev_labels", "test_labels", "thresholds", "labels")
                   if k not in data.files]
        if missing:
            raise KeyError(f"{npz_path} is missing keys {missing}; found {data.files}")

        label_order = [str(x) for x in data["labels"]]
        if label_order != LABELS:
            raise ValueError(
                f"label order mismatch in {npz_path}: npz has {label_order}, "
                f"config expects {LABELS}"
            )

        thresholds = np.asarray(data["thresholds"], dtype=float)
        if thresholds.shape != (len(LABELS),):
            raise ValueError(f"expected {len(LABELS)} thresholds, got {thresholds.shape}")

        config = json.loads(str(data["config_json"])) if "config_json" in data.files else {}
        run_name = str(data["run_name"]) if "run_name" in data.files else npz_path.stem

        run: dict = {
            "path": str(npz_path),
            "run_name": run_name,
            "labels_order": label_order,
            "thresholds": thresholds,
            "config": config,
        }
        for split in SPLITS:
            ids = np.asarray(data[f"{split}_ids"]).astype(str)
            labels = np.asarray(data[f"{split}_labels"], dtype=np.float32)
            probs = np.asarray(data[f"{split}_probs"], dtype=np.float64)
            if labels.shape != probs.shape:
                raise ValueError(
                    f"{split}: labels {labels.shape} != probs {probs.shape}"
                )
            if labels.shape[1] != len(LABELS) or len(ids) != len(labels):
                raise ValueError(f"{split}: unexpected shapes ids={ids.shape} {labels.shape}")
            if not np.isfinite(probs).all():
                raise ValueError(f"{split}: non-finite probabilities in {npz_path}")
            if not np.isin(np.unique(labels), (0.0, 1.0)).all():
                raise ValueError(f"{split}: gold labels are not binary in {npz_path}")
            run[split] = {
                "ids": ids,
                "labels": (labels > 0.5).astype(np.int8),
                "probs": probs,
            }
    return run


def check_thresholds(run: dict, tol: float = TOLERANCE) -> dict:
    """Re-derive dev thresholds and compare them with the stored ones."""
    dev = run["dev"]
    rederived = tune_thresholds(dev["labels"], dev["probs"])
    stored = run["thresholds"]
    diff = np.abs(rederived - stored)
    return {
        "stored": [float(t) for t in stored],
        "rederived": [float(t) for t in rederived],
        "abs_diff": [float(d) for d in diff],
        "max_abs_diff": float(diff.max()) if diff.size else 0.0,
        "tolerance": float(tol),
        "matched": bool(diff.max() <= tol) if diff.size else False,
        "grid": "config.THRESHOLD_GRID (0.05..0.95 step 0.01)",
        "comparison": {
            label: {"stored": float(stored[i]), "rederived": float(rederived[i]),
                    "abs_diff": float(diff[i])}
            for i, label in enumerate(LABELS)
        },
    }


def build_result(split: str, run: dict, tol: float = TOLERANCE) -> dict:
    """Score one split and return the SPEC section 6 result dict."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")

    check = check_thresholds(run, tol)
    assert check["matched"], (
        f"threshold re-derivation disagrees with the stored thresholds by "
        f"{check['max_abs_diff']:.4f} > {tol}: stored={check['stored']} "
        f"rederived={check['rederived']}"
    )

    split_data = run[split]
    metrics = compute(split_data["labels"], split_data["probs"], run["thresholds"])

    # The dev reference numbers at both operating points: the stored thresholds
    # are what the test split is scored with, the re-derived ones show the check
    # is a real re-run rather than a copy of the npz.
    dev_metrics = compute(run["dev"]["labels"], run["dev"]["probs"], run["thresholds"])
    dev_metrics_rederived = compute(
        run["dev"]["labels"], run["dev"]["probs"], np.asarray(check["rederived"])
    )

    notes = (
        f"{METHOD2_PROVENANCE} Original run: {ORIGINAL_MODEL}, created_at "
        f"{ORIGINAL_CREATED_AT}, run_name {run['run_name']!r}, "
        f"n_train={run['config'].get('n_train')}, n_dev={run['config'].get('n_dev')}, "
        f"n_test={run['config'].get('n_test')}. "
        f"Thresholds were tuned on dev (15,930 rows) with config.THRESHOLD_GRID and are "
        f"applied unchanged to test; re-deriving them here matches the stored array "
        f"within {check['max_abs_diff']:.4f} (tolerance {tol}). "
        f"The test split was scored once, with these dev-tuned thresholds. "
        f"Accuracy is subset (exact-match) accuracy; binary_accuracy_mean is the mean "
        f"per-label binary accuracy."
    )

    return {
        "run_name": f"bert_{split}",
        "method": "bert_frozen",
        "created_at": _now(),
        "split": split,
        "n": int(len(split_data["ids"])),
        "config": {
            "source_npz": run["path"],
            "source_run_name": run["run_name"],
            "original_created_at": ORIGINAL_CREATED_AT,
            "model": ORIGINAL_MODEL,
            "original_run_config": run["config"],
            "label_order": LABELS,
            "thresholds": dict(zip(LABELS, [float(t) for t in run["thresholds"]])),
            "threshold_tuning": "dev, per label, maximize F1 on config.THRESHOLD_GRID",
            "frozen": True,
            "retrained": False,
        },
        "env": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "torch": "not used",
            "transformers": "not used",
            "device": "cpu",
        },
        "metrics": metrics,
        "provenance": {
            "model": ORIGINAL_MODEL,
            "created_at": ORIGINAL_CREATED_AT,
            "method2_provenance": METHOD2_PROVENANCE,
            "threshold_check": check,
            "dev_reference": {
                "macro_f1_at_stored_thresholds": dev_metrics["macro_f1"],
                "macro_f1_at_rederived_thresholds": dev_metrics_rederived["macro_f1"],
                "macro_f1_by_label_at_stored": {
                    lab: dev_metrics["per_label"][lab]["f1"] for lab in LABELS
                },
            },
        },
        "notes": notes,
    }


def _infer_split(args: argparse.Namespace) -> str:
    if args.split:
        return args.split
    if not args.out:
        return "test"
    name = Path(args.out).stem.lower()
    for split in SPLITS:
        if split in name:
            return split
    return "test"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score the frozen Method 2 (DistilBERT) predictions."
    )
    parser.add_argument("--npz", default=str(FROZEN_BERT_NPZ),
                        help="frozen predictions npz (default: results/predictions/final_bert.npz)")
    parser.add_argument("--split", choices=SPLITS, default=None,
                        help="which split to score (default: inferred from --out, else test)")
    parser.add_argument("--out", default=None,
                        help="result JSON path (default: results/bert_<split>.json)")
    parser.add_argument("--tolerance", type=float, default=TOLERANCE,
                        help=f"max allowed |stored - rederived| threshold (default {TOLERANCE})")
    args = parser.parse_args(argv)

    split = _infer_split(args)
    out = Path(args.out) if args.out else RESULTS_DIR / f"bert_{split}.json"

    run = load_run(args.npz)
    result = build_result(split, run, tol=args.tolerance)
    _dump(out, result)

    check = result["provenance"]["threshold_check"]
    print(f"Method 2 (frozen {ORIGINAL_MODEL}) on {split}: n={result['n']:,}")
    print(f"  {summary_line(result['metrics'])}")
    print(f"  thresholds stored    {['%.2f' % t for t in check['stored']]}")
    print(f"  thresholds rederived {['%.2f' % t for t in check['rederived']]}")
    print(f"  max |diff| {check['max_abs_diff']:.4f} <= {check['tolerance']} -> matched={check['matched']}")
    print(f"  dev macro-F1 at stored thresholds: "
          f"{result['provenance']['dev_reference']['macro_f1_at_stored_thresholds']:.4f}")
    print(f"  wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
