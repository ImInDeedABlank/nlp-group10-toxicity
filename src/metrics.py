"""Metrics shared by both methods.

One implementation so that Method 1 and Method 2 cannot diverge in how they are
scored. Everything the report quotes comes from here.

Definitions
-----------
macro_f1        unweighted mean of the six per-label F1 scores (the headline metric:
                every label counts equally, so the rare classes cannot hide).
accuracy        subset accuracy - a row is correct only if all six decisions are
                right. This is the strict reading of "accuracy" for a multi-label
                task and it is what the report calls ``accuracy``.
binary_accuracy_mean
                mean of the six per-label binary accuracies. Reported alongside so
                the strict number cannot be mistaken for a per-label average.
micro_f1        F1 computed from the pooled tp/fp/fn counts over all labels.
mean_roc_auc    mean column-wise ROC-AUC, the official Jigsaw metric.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from .config import LABELS, THRESHOLD_GRID


def _as_arrays(y_true, y_prob) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true)
    p = np.asarray(y_prob, dtype=float)
    if y.ndim != 2 or p.ndim != 2:
        raise ValueError(f"expected 2-D arrays, got y={y.shape} p={p.shape}")
    if y.shape != p.shape:
        raise ValueError(f"shape mismatch: y={y.shape} p={p.shape}")
    return (y > 0.5).astype(np.int8), p


def tune_thresholds(y_true, y_prob, grid: np.ndarray | None = None) -> np.ndarray:
    """Per-label threshold that maximises binary F1 on this split.

    Ties go to the lower threshold (higher recall), which is the safer operating
    point for a moderation system.
    """
    y, p = _as_arrays(y_true, y_prob)
    grid = np.asarray(THRESHOLD_GRID if grid is None else grid, dtype=float)
    out = np.full(y.shape[1], 0.5, dtype=float)
    for i in range(y.shape[1]):
        yi = y[:, i].astype(bool)
        pos = int(yi.sum())
        if pos == 0:
            continue
        pi = p[:, i]
        best_t, best_f1 = 0.5, -1.0
        for t in grid:
            pred = pi >= t
            tp = int(np.count_nonzero(pred & yi))
            fp = int(np.count_nonzero(pred & ~yi))
            fn = pos - tp
            denom = 2 * tp + fp + fn
            f1 = (2 * tp / denom) if denom else 0.0
            if f1 > best_f1 + 1e-12 or (abs(f1 - best_f1) <= 1e-12 and t < best_t):
                best_t, best_f1 = float(t), f1
        out[i] = best_t
    return out


def compute(y_true, y_prob, thresholds, labels: list[str] = LABELS) -> dict:
    """All metrics for one method on one split."""
    y, p = _as_arrays(y_true, y_prob)
    thr = np.asarray(thresholds, dtype=float)
    if thr.ndim == 0:
        thr = np.full(y.shape[1], float(thr))
    if thr.shape[0] != y.shape[1]:
        raise ValueError(f"expected {y.shape[1]} thresholds, got {thr.shape}")

    pred = p >= thr[None, :]
    per_label: dict[str, dict] = {}
    confusion: dict[str, list[int]] = {}
    support: dict[str, int] = {}

    f1s: list[float] = []
    accs: list[float] = []
    aucs: list[float] = []
    tp_all = fp_all = fn_all = 0

    for i, label in enumerate(labels):
        yi = y[:, i].astype(bool)
        pi = pred[:, i]

        tp = int(np.count_nonzero(pi & yi))
        fp = int(np.count_nonzero(pi & ~yi))
        fn = int(np.count_nonzero(~pi & yi))
        tn = int(np.count_nonzero(~pi & ~yi))
        tp_all += tp
        fp_all += fp
        fn_all += fn

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        acc = (tp + tn) / len(y)

        try:
            auc = float(roc_auc_score(y[:, i], p[:, i])) if 0 < yi.sum() < len(y) else float("nan")
        except ValueError:
            auc = float("nan")

        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": auc,
            "accuracy": acc,
            "threshold": float(thr[i]),
        }
        confusion[label] = [tn, fp, fn, tp]
        support[label] = int(yi.sum())
        f1s.append(f1)
        accs.append(acc)
        aucs.append(auc)

    macro_f1 = float(np.mean(f1s))
    micro_denom = 2 * tp_all + fp_all + fn_all
    micro_f1 = float(2 * tp_all / micro_denom) if micro_denom else 0.0
    subset_accuracy = float(np.mean(np.all(pred == y.astype(bool), axis=1)))
    valid_aucs = [a for a in aucs if not np.isnan(a)]

    return {
        "accuracy": subset_accuracy,
        "binary_accuracy_mean": float(np.mean(accs)),
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "mean_roc_auc": float(np.mean(valid_aucs)) if valid_aucs else float("nan"),
        "thresholds": {lab: float(thr[i]) for i, lab in enumerate(labels)},
        "per_label": per_label,
        "confusion": confusion,
        "support": support,
        "n": int(len(y)),
    }


def summary_line(m: dict) -> str:
    """One-line summary for logs and notebook output."""
    return (
        f"macro-F1 {m['macro_f1']:.4f} | accuracy (subset) {m['accuracy']:.4f} | "
        f"binary acc {m['binary_accuracy_mean']:.4f} | micro-F1 {m['micro_f1']:.4f} | "
        f"ROC-AUC {m['mean_roc_auc']:.4f}"
    )


def per_label_table(m: dict) -> str:
    """Markdown table of the per-label scores, used by the report and notebook."""
    head = "| label | support | threshold | precision | recall | F1 | ROC-AUC |\n"
    head += "|---|---:|---:|---:|---:|---:|---:|\n"
    rows = []
    for label, s in m["per_label"].items():
        rows.append(
            f"| {label} | {m['support'][label]} | {s['threshold']:.2f} | "
            f"{s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} | {s['roc_auc']:.3f} |"
        )
    return head + "\n".join(rows)
