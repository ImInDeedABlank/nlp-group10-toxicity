"""Plain-assert test suite for the evaluation layer (no pytest).

    python tests/test_metrics.py

Covers

1. ``compute`` on a hand-built 4x2 case, against values computed by hand:
   label A is perfect, label B has one false positive and one false negative,
   so macro-F1 = 0.75 while subset accuracy = 0.5 and binary accuracy = 0.75 —
   the difference between the strict and the per-label reading of accuracy.
2. ``tune_thresholds`` recovers the separating threshold on a synthetic,
   perfectly separable two-label case.
3. The frozen Method 2 arrays: thresholds re-derived from ``dev_probs`` match
   the stored ones, and dev/test macro-F1 reproduce the reported 0.6866 / 0.5832
   within 1e-4.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FROZEN_BERT_NPZ, LABELS, THRESHOLD_GRID  # noqa: E402
from src.metrics import compute, tune_thresholds  # noqa: E402

TOL = 1e-12


def approx(got: float, want: float, what: str, tol: float = TOL) -> None:
    assert abs(got - want) <= tol, f"{what}: got {got!r}, want {want!r} (tol {tol})"


def test_compute_hand_case() -> None:
    # Two labels, four rows.
    #   row 0: gold (1, 0), probs (0.90, 0.90)
    #   row 1: gold (1, 1), probs (0.60, 0.35)
    #   row 2: gold (0, 1), probs (0.45, 0.60)
    #   row 3: gold (0, 0), probs (0.10, 0.10)
    # thresholds 0.50 / 0.50.
    y_true = np.array([[1, 0], [1, 1], [0, 1], [0, 0]], dtype=np.int8)
    y_prob = np.array(
        [[0.90, 0.90],
         [0.60, 0.35],
         [0.45, 0.60],
         [0.10, 0.10]],
        dtype=float,
    )
    thresholds = np.array([0.50, 0.50])
    labels = ["label_a", "label_b"]
    m = compute(y_true, y_prob, thresholds, labels=labels)

    # label_a: pred [1, 1, 0, 0] == gold -> tp=2, fp=0, fn=0, tn=2.
    # label_b: pred [1, 0, 1, 0] vs gold [0, 1, 1, 0] -> tp=1, fp=1, fn=1, tn=1.
    assert m["confusion"]["label_a"] == [2, 0, 0, 2], m["confusion"]["label_a"]
    assert m["confusion"]["label_b"] == [1, 1, 1, 1], m["confusion"]["label_b"]
    assert m["support"] == {"label_a": 2, "label_b": 2}, m["support"]

    a, b = m["per_label"]["label_a"], m["per_label"]["label_b"]
    approx(a["precision"], 1.0, "label_a precision")
    approx(a["recall"], 1.0, "label_a recall")
    approx(a["f1"], 1.0, "label_a f1")
    approx(a["accuracy"], 1.0, "label_a accuracy")
    approx(a["roc_auc"], 1.0, "label_a roc_auc")
    approx(b["precision"], 0.5, "label_b precision")
    approx(b["recall"], 0.5, "label_b recall")
    approx(b["f1"], 0.5, "label_b f1")
    approx(b["accuracy"], 0.5, "label_b accuracy")
    # label_b positives {0.35, 0.60} vs negatives {0.90, 0.10}: 2 of 4 pairs correct.
    approx(b["roc_auc"], 0.5, "label_b roc_auc")

    # macro: mean(1.0, 0.5); micro: tp=3, fp=1, fn=1 -> 6/8.
    approx(m["macro_f1"], 0.75, "macro_f1")
    approx(m["micro_f1"], 0.75, "micro_f1")
    # subset accuracy: rows 2 and 3 exact -> 2/4, the strict reading.
    approx(m["accuracy"], 0.5, "subset accuracy")
    # mean per-label binary accuracy: (1.0 + 0.5) / 2.
    approx(m["binary_accuracy_mean"], 0.75, "binary_accuracy_mean")
    approx(m["mean_roc_auc"], 0.75, "mean_roc_auc")
    assert m["n"] == 4, m["n"]
    assert m["thresholds"] == {"label_a": 0.50, "label_b": 0.50}, m["thresholds"]
    # The two accuracy readings must be distinct here, not accidentally equal.
    assert m["accuracy"] != m["binary_accuracy_mean"]
    print("ok   compute on hand-built 4x2 case")


def test_tune_thresholds_separable() -> None:
    # Two labels with a clean gap, negatives below it and positives above it.
    # label_a: negatives <= 0.349, positives >= 0.651 -> lowest separating grid
    #          point is 0.35.
    # label_b: negatives <= 0.599, positives >= 0.701 -> 0.60.
    n = 120
    neg_a = np.linspace(0.05, 0.349, n)
    pos_a = np.linspace(0.651, 0.95, n)
    neg_b = np.linspace(0.05, 0.599, n)
    pos_b = np.linspace(0.701, 0.95, n)

    y_true = np.vstack([
        np.column_stack([np.zeros(n), np.zeros(n)]),
        np.column_stack([np.ones(n), np.ones(n)]),
    ]).astype(np.int8)
    y_prob = np.vstack([np.column_stack([neg_a, neg_b]),
                        np.column_stack([pos_a, pos_b])])

    tuned = tune_thresholds(y_true, y_prob)
    assert tuned.shape == (2,), tuned.shape
    # The tie-break picks the *lowest* threshold with maximal F1, i.e. the first
    # grid point above the largest negative.
    expected_a = float(THRESHOLD_GRID[THRESHOLD_GRID > neg_a.max()].min())
    expected_b = float(THRESHOLD_GRID[THRESHOLD_GRID > neg_b.max()].min())
    approx(float(tuned[0]), expected_a, "tuned threshold label_a")
    approx(float(tuned[1]), expected_b, "tuned threshold label_b")
    approx(float(tuned[0]), 0.35, "planted threshold label_a")
    approx(float(tuned[1]), 0.60, "planted threshold label_b")

    # At those thresholds the separation is perfect on both labels: n negatives
    # and n positives per label, so tn = tp = n and fp = fn = 0.
    m = compute(y_true, y_prob, tuned, labels=["label_a", "label_b"])
    assert m["confusion"]["label_a"] == [n, 0, 0, n], m["confusion"]["label_a"]
    assert m["confusion"]["label_b"] == [n, 0, 0, n], m["confusion"]["label_b"]
    approx(m["macro_f1"], 1.0, "separable macro_f1")
    approx(m["accuracy"], 1.0, "separable subset accuracy")

    # A threshold that is obviously too high trades all recall for precision.
    m_high = compute(y_true, y_prob, np.array([0.95, 0.95]), labels=["label_a", "label_b"])
    assert m_high["macro_f1"] < 0.5, m_high["macro_f1"]
    print(f"ok   tune_thresholds recovers {tuned[0]:.2f} / {tuned[1]:.2f} on separable data")


def test_frozen_run_numbers() -> None:
    assert FROZEN_BERT_NPZ.exists(), f"missing frozen predictions: {FROZEN_BERT_NPZ}"
    with np.load(FROZEN_BERT_NPZ, allow_pickle=True) as data:
        label_order = [str(x) for x in data["labels"]]
        assert label_order == LABELS, f"label order {label_order} != {LABELS}"
        stored = np.asarray(data["thresholds"], dtype=float)
        dev_y = np.asarray(data["dev_labels"], dtype=np.float32)
        dev_p = np.asarray(data["dev_probs"], dtype=np.float64)
        test_y = np.asarray(data["test_labels"], dtype=np.float32)
        test_p = np.asarray(data["test_probs"], dtype=np.float64)
        n_dev = len(data["dev_ids"])
        n_test = len(data["test_ids"])

    assert n_dev == 15930, n_dev
    assert n_test == 63928, n_test
    assert dev_p.shape == (n_dev, len(LABELS)), dev_p.shape
    assert test_p.shape == (n_test, len(LABELS)), test_p.shape

    # 1. Re-derive dev thresholds and compare with the stored operating point.
    rederived = tune_thresholds(dev_y, dev_p)
    diff = np.abs(rederived - stored)
    assert diff.max() <= 0.011, (
        f"re-derived thresholds {rederived} differ from stored {stored} by {diff}"
    )

    # 2. The headline numbers, at the stored (dev-tuned) thresholds.
    dev_m = compute(dev_y, dev_p, stored)
    test_m = compute(test_y, test_p, stored)
    assert abs(dev_m["macro_f1"] - 0.6866) <= 1e-4, f"dev macro-F1 {dev_m['macro_f1']!r}"
    assert abs(test_m["macro_f1"] - 0.5832) <= 1e-4, f"test macro-F1 {test_m['macro_f1']!r}"
    assert abs(dev_m["mean_roc_auc"] - 0.9912) <= 1e-4, dev_m["mean_roc_auc"]
    assert abs(test_m["mean_roc_auc"] - 0.9845) <= 1e-4, test_m["mean_roc_auc"]

    # 3. Sanity: the two accuracy readings are both reported and subset accuracy
    #    is the stricter of the two.
    assert test_m["accuracy"] < test_m["binary_accuracy_mean"]
    assert test_m["n"] == n_test and dev_m["n"] == n_dev

    # 4. Scoring the dev split at the re-derived thresholds must not move the
    #    headline number either (the check is a real re-run, not a copy).
    dev_rederived = compute(dev_y, dev_p, rederived)
    assert abs(dev_rederived["macro_f1"] - dev_m["macro_f1"]) < 1e-9, (
        dev_rederived["macro_f1"], dev_m["macro_f1"]
    )

    print(
        "ok   frozen npz: thresholds "
        f"{['%.2f' % t for t in stored]} re-derived (max |diff| {diff.max():.4f}); "
        f"dev macro-F1 {dev_m['macro_f1']:.6f}, test macro-F1 {test_m['macro_f1']:.6f}"
    )


def test_support_and_confusion_consistency() -> None:
    """The confusion cells must add up to n and to the support of each label."""
    with np.load(FROZEN_BERT_NPZ, allow_pickle=True) as data:
        y = (np.asarray(data["test_labels"], dtype=np.float32) > 0.5).astype(np.int8)
        p = np.asarray(data["test_probs"], dtype=np.float64)
        thr = np.asarray(data["thresholds"], dtype=float)
    m = compute(y, p, thr)
    for label in LABELS:
        tn, fp, fn, tp = m["confusion"][label]
        assert tn + fp + fn + tp == m["n"], (label, m["confusion"][label])
        assert tp + fn == m["support"][label], (label, tp, fn, m["support"][label])
        assert tp + fp == int(np.count_nonzero(p[:, LABELS.index(label)] >= thr[LABELS.index(label)]))
    assert not any(math.isnan(v) for v in [m["macro_f1"], m["micro_f1"], m["mean_roc_auc"]])
    print("ok   confusion cells reconcile with n and per-label support")


if __name__ == "__main__":
    test_compute_hand_case()
    test_tune_thresholds_separable()
    test_frozen_run_numbers()
    test_support_and_confusion_consistency()
    print("OK test_metrics")
