"""Side-by-side comparison of Method 1 (TF-IDF + logistic regression) and
Method 2 (frozen DistilBERT) on the *same* frozen test rows.

The two methods are compared, never merged: each has its own probabilities,
its own dev-tuned thresholds, and its own metrics block. What the comparison
guarantees is that the rows are identical (same ids, element-for-element), so
the deltas are a property of the methods and not of a different test set.

Rules enforced here
-------------------
1. Both prediction npz files are loaded; nothing is scored from a JSON number.
2. The test id arrays must be identical and the row counts equal, otherwise
   this module refuses to write anything.
3. The TF-IDF artifacts must exist. If Method 1 has not produced them yet, we
   exit non-zero with a clear message: fabricating a placeholder comparison
   would be worse than writing no file.
4. Every metric is recomputed with :mod:`src.metrics` from the arrays, so the
   comparison cannot inherit a stale or hand-edited number from either result
   JSON. The JSON blocks are still cross-checked and the agreement is recorded.

CLI
---
    python -m src.evaluate --tfidf results/tfidf_test.json \
        --bert results/bert_test.json --out results/final_test.json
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

from .config import (
    FROZEN_BERT_NPZ,
    LABELS,
    METHOD2_PROVENANCE,
    PREDICTIONS_DIR,
    RESULTS_DIR,
)
from .metrics import compute, per_label_table, summary_line

TFIDF_TEST_NPZ = PREDICTIONS_DIR / "tfidf_test.npz"
TFIDF_TEST_JSON = RESULTS_DIR / "tfidf_test.json"
BERT_TEST_JSON = RESULTS_DIR / "bert_test.json"

EXPECTED_TEST_ROWS = 63_928


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def _pick_2d(data: np.lib.npyio.NpzFile, candidates: list[str]) -> np.ndarray | None:
    for key in candidates:
        if key in data.files and data[key].ndim == 2:
            return np.asarray(data[key])
    return None


def _pick_1d(data: np.lib.npyio.NpzFile, candidates: list[str]) -> np.ndarray | None:
    for key in candidates:
        if key in data.files and data[key].ndim == 1:
            return np.asarray(data[key])
    return None


def load_predictions(path: str | Path, *, kind: str) -> dict:
    """Load ``ids`` / ``probs`` (and ``labels`` when present) from a npz.

    The frozen BERT file uses ``test_ids`` / ``test_probs`` / ``test_labels``.
    Method 1's file is written by a different module, so a few plausible key
    spellings are accepted rather than hard-coding one and failing opaquely.
    A missing gold-label array is tolerated here; the caller fills it from the
    Method 2 file once the ids are proven identical.
    """
    npz_path = Path(path)
    if not npz_path.exists():
        raise FileNotFoundError(f"{kind} predictions not found: {npz_path}")
    with np.load(npz_path, allow_pickle=True) as data:
        ids = _pick_1d(data, ["test_ids", "ids", "id", "test_id"])
        probs = _pick_2d(data, ["test_probs", "probs", "prob", "test_prob", "predictions"])
        labels = _pick_2d(data, ["test_labels", "labels", "test_y", "y_true", "gold"])
        if ids is None or probs is None:
            raise KeyError(
                f"{npz_path} does not contain a usable ids/probs pair; "
                f"keys found: {sorted(data.files)}"
            )
        if labels is not None and labels.shape != probs.shape:
            raise ValueError(
                f"{npz_path}: labels {labels.shape} does not match probs {probs.shape}"
            )
    ids = ids.astype(str)
    probs = np.asarray(probs, dtype=np.float64)
    if probs.shape[1] != len(LABELS):
        raise ValueError(
            f"{npz_path}: expected {len(LABELS)} probability columns, got {probs.shape[1]}"
        )
    if not np.isfinite(probs).all():
        raise ValueError(f"{npz_path}: non-finite probabilities")
    return {
        "path": str(npz_path),
        "ids": ids,
        "probs": probs,
        "labels": (np.asarray(labels) > 0.5).astype(np.int8) if labels is not None else None,
    }


def thresholds_from_json(obj: dict, source: str) -> np.ndarray:
    """Read a per-label threshold dict/list out of a result JSON."""
    candidates = [
        obj.get("metrics", {}).get("thresholds") if isinstance(obj.get("metrics"), dict) else None,
        obj.get("thresholds"),
        obj.get("config", {}).get("thresholds") if isinstance(obj.get("config"), dict) else None,
    ]
    for cand in candidates:
        if cand is None:
            continue
        if isinstance(cand, dict):
            missing = [lab for lab in LABELS if lab not in cand]
            if missing:
                raise ValueError(f"{source}: threshold dict is missing labels {missing}")
            return np.asarray([float(cand[lab]) for lab in LABELS], dtype=float)
        arr = np.asarray(cand, dtype=float)
        if arr.shape == (len(LABELS),):
            return arr
    raise ValueError(f"{source}: no per-label thresholds found (looked in metrics.thresholds, thresholds, config.thresholds)")


def _read_json(path: str | Path, label: str) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{label} result JSON not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def _json_metrics(result_json: dict) -> dict:
    m = result_json.get("metrics")
    return m if isinstance(m, dict) else {}


def _agreement(recomputed: dict, reported: dict) -> dict:
    """Per-scalar |recomputed - reported| for the headline metrics."""
    out: dict = {}
    worst = 0.0
    for key in ("accuracy", "binary_accuracy_mean", "macro_f1", "micro_f1", "mean_roc_auc"):
        if key not in reported or reported[key] is None:
            out[key] = None
            continue
        diff = abs(float(recomputed[key]) - float(reported[key]))
        out[key] = diff
        worst = max(worst, diff)
    return {"abs_diff": out, "max_abs_diff": worst, "matches": worst <= 1e-9}


def score_methods(
    tfidf_json: str | Path,
    bert_json: str | Path,
    *,
    tfidf_preds: str | Path | None = None,
    bert_preds: str | Path | None = None,
) -> dict:
    """Load both methods' arrays, prove the rows align, and build the comparison.

    Raises (and writes nothing) when the rows differ or when an artifact is
    missing; the CLI turns that into a non-zero exit code.
    """
    tfidf_json_p = Path(tfidf_json)
    bert_json_p = Path(bert_json)
    tfidf_npz_p = Path(tfidf_preds) if tfidf_preds else TFIDF_TEST_NPZ
    bert_npz_p = Path(bert_preds) if bert_preds else FROZEN_BERT_NPZ

    missing = [str(p) for p in (tfidf_json_p, tfidf_npz_p, bert_json_p, bert_npz_p)
               if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(
            "cannot build the comparison, missing artifact(s): " + ", ".join(missing)
        )

    tfidf_json_obj = _read_json(tfidf_json_p, "TF-IDF")
    bert_json_obj = _read_json(bert_json_p, "BERT")
    tfidf_preds_d = load_predictions(tfidf_npz_p, kind="TF-IDF")
    bert_preds_d = load_predictions(bert_npz_p, kind="BERT")

    # --- the row-alignment contract --------------------------------------
    n_tfidf, n_bert = len(tfidf_preds_d["ids"]), len(bert_preds_d["ids"])
    if n_tfidf != n_bert:
        raise ValueError(
            f"row-count mismatch: TF-IDF npz has {n_tfidf} rows, "
            f"BERT npz has {n_bert}; refusing to compare different test sets"
        )
    if not np.array_equal(tfidf_preds_d["ids"], bert_preds_d["ids"]):
        first = int(np.argmax(tfidf_preds_d["ids"] != bert_preds_d["ids"]))
        raise ValueError(
            "test id mismatch between methods at row "
            f"{first}: tfidf={str(tfidf_preds_d['ids'][first])!r} "
            f"bert={str(bert_preds_d['ids'][first])!r}; refusing to compare different rows"
        )
    if n_bert != EXPECTED_TEST_ROWS:
        raise ValueError(
            f"expected the frozen test split to have {EXPECTED_TEST_ROWS:,} rows, "
            f"got {n_bert:,}; the split is canonical and must not change"
        )
    gold = bert_preds_d["labels"]
    if gold is None:
        raise ValueError(f"{bert_npz_p}: gold test labels missing")
    if tfidf_preds_d["labels"] is not None and not np.array_equal(tfidf_preds_d["labels"], gold):
        raise ValueError(
            "the two npz files carry different gold labels for the same ids; "
            "one of them is not aligned to the canonical test split"
        )

    # --- thresholds and metrics ------------------------------------------
    tfidf_thr = thresholds_from_json(tfidf_json_obj, str(tfidf_json_p))
    bert_thr = thresholds_from_json(bert_json_obj, str(bert_json_p))

    tfidf_metrics = compute(gold, tfidf_preds_d["probs"], tfidf_thr)
    bert_metrics = compute(gold, bert_preds_d["probs"], bert_thr)

    # The split must agree with what each method claimed it scored.
    for name, obj, n in (("tfidf", tfidf_json_obj, n_tfidf), ("bert", bert_json_obj, n_bert)):
        claimed = obj.get("n")
        if claimed is not None and int(claimed) != n:
            raise ValueError(
                f"{name} JSON says n={claimed} but its npz has {n} rows"
            )
        if obj.get("split") not in (None, "test"):
            raise ValueError(f"{name} JSON is not a test-split result (split={obj.get('split')!r})")

    # --- per-label deltas (TF-IDF minus BERT) ------------------------------
    delta_keys = ("f1", "precision", "recall", "roc_auc", "accuracy")
    per_label_delta: dict = {}
    for label in LABELS:
        per_label_delta[label] = {
            key: float(tfidf_metrics["per_label"][label][key]
                       - bert_metrics["per_label"][label][key])
            for key in delta_keys
        }

    headline_keys = ("macro_f1", "accuracy", "binary_accuracy_mean", "micro_f1", "mean_roc_auc")
    headline = {
        "tfidf": {k: float(tfidf_metrics[k]) for k in headline_keys},
        "bert": {k: float(bert_metrics[k]) for k in headline_keys},
        "delta": {k: float(tfidf_metrics[k] - bert_metrics[k]) for k in headline_keys},
    }

    worse_or_better = "TF-IDF is higher" if headline["delta"]["macro_f1"] > 0 else "frozen BERT is higher"

    notes = (
        f"Both methods were scored on the same {n_bert:,} test rows (identical ids, "
        "element-for-element, asserted at write time) with dev-tuned thresholds; the "
        "test labels were touched once, for this single scoring pass. "
        "Per-label delta = TF-IDF minus frozen BERT, per metric, so a positive F1 delta "
        "means TF-IDF is better on that label (macro-F1 delta: "
        f"{headline['delta']['macro_f1']:+.4f}; {worse_or_better} on macro-F1). "
        "Accuracy is subset (exact-match across all six labels) accuracy; "
        "binary_accuracy_mean is the mean per-label binary accuracy and is the looser "
        "reading. "
        f"Method 2 provenance: {METHOD2_PROVENANCE} "
        "All metrics were recomputed from the two probability arrays with src.metrics; "
        "the numbers already stored in the input JSONs were cross-checked, not trusted."
    )

    return {
        "run_name": "final_test",
        "method": "comparison: tfidf_logreg vs bert_frozen",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": "test",
        "n": int(n_bert),
        "config": {
            "label_order": LABELS,
            "tfidf_json": str(tfidf_json_p),
            "bert_json": str(bert_json_p),
            "tfidf_npz": str(tfidf_npz_p),
            "bert_npz": str(bert_npz_p),
            "tfidf_thresholds": dict(zip(LABELS, [float(t) for t in tfidf_thr])),
            "bert_thresholds": dict(zip(LABELS, [float(t) for t in bert_thr])),
            "threshold_protocol": "per label, tuned on dev, applied unchanged to test",
            "delta_convention": "tfidf minus bert",
        },
        "env": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "torch": "not used",
            "transformers": "not used",
            "device": "cpu",
        },
        "methods": {
            "tfidf_logreg": {
                "run_name": tfidf_json_obj.get("run_name", "tfidf_test"),
                "source_json": str(tfidf_json_p),
                "source_npz": str(tfidf_npz_p),
                "metrics": tfidf_metrics,
            },
            "bert_frozen": {
                "run_name": bert_json_obj.get("run_name", "bert_test"),
                "source_json": str(bert_json_p),
                "source_npz": str(bert_npz_p),
                "metrics": bert_metrics,
            },
        },
        "metrics": bert_metrics,
        "metrics_reflect": "bert_frozen",
        "per_label_delta": per_label_delta,
        "headline": headline,
        "checks": {
            "ids_identical": True,
            "same_n": True,
            "n_expected": EXPECTED_TEST_ROWS,
            "gold_identical": True,
            "json_agreement": {
                "tfidf": _agreement(tfidf_metrics, _json_metrics(tfidf_json_obj)),
                "bert": _agreement(bert_metrics, _json_metrics(bert_json_obj)),
            },
        },
        "notes": notes,
    }


def _sanitize(obj):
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


def write_result(payload: dict, out: str | Path) -> Path:
    out_p = Path(out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as fh:
        json.dump(_sanitize(payload), fh, indent=2)
        fh.write("\n")
    return out_p


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Side-by-side test comparison: TF-IDF vs frozen DistilBERT."
    )
    parser.add_argument("--tfidf", default=str(TFIDF_TEST_JSON),
                        help="Method 1 test result JSON (default results/tfidf_test.json)")
    parser.add_argument("--bert", default=str(BERT_TEST_JSON),
                        help="Method 2 test result JSON (default results/bert_test.json)")
    parser.add_argument("--out", default=str(RESULTS_DIR / "final_test.json"),
                        help="output JSON (default results/final_test.json)")
    parser.add_argument("--tfidf-preds", default=str(TFIDF_TEST_NPZ),
                        help="Method 1 test probability npz (default results/predictions/tfidf_test.npz)")
    parser.add_argument("--bert-preds", default=str(FROZEN_BERT_NPZ),
                        help="Method 2 frozen npz (default results/predictions/final_bert.npz)")
    args = parser.parse_args(argv)

    missing = [p for p in (args.tfidf, args.tfidf_preds) if not Path(p).exists()]
    if missing:
        print(
            "ERROR: the TF-IDF test artifacts are not available yet:\n"
            + "".join(f"  missing: {p}\n" for p in missing)
            + "Method 1 has not produced its final test predictions, so the comparison\n"
            "cannot be computed. Run `python -m src.tfidf --mode final` first (or pass\n"
            "--tfidf/--tfidf-preds). Refusing to write results/final_test.json: this\n"
            "module never fabricates comparison numbers.",
            file=sys.stderr,
        )
        return 2

    try:
        payload = score_methods(
            args.tfidf, args.bert,
            tfidf_preds=args.tfidf_preds, bert_preds=args.bert_preds,
        )
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print("Refusing to write results/final_test.json.", file=sys.stderr)
        return 2

    out = write_result(payload, args.out)

    tfidf_m = payload["methods"]["tfidf_logreg"]["metrics"]
    bert_m = payload["methods"]["bert_frozen"]["metrics"]
    print(f"Same {payload['n']:,} test rows for both methods (ids identical).")
    print(f"  TF-IDF (logreg) : {summary_line(tfidf_m)}")
    print(f"  Frozen BERT     : {summary_line(bert_m)}")
    print(f"  delta macro-F1 (tfidf - bert): {payload['headline']['delta']['macro_f1']:+.4f}")
    agreement = payload["checks"]["json_agreement"]
    for name in ("tfidf", "bert"):
        if not agreement[name]["matches"]:
            print(f"  WARNING: {name} JSON metrics disagree with the recomputation by "
                  f"{agreement[name]['max_abs_diff']:.3g}; the recomputed values were written.",
                  file=sys.stderr)
    print("\nPer-label F1 (tfidf | bert | delta)")
    for label in LABELS:
        d = payload["per_label_delta"][label]["f1"]
        print(f"  {label:14s} {tfidf_m['per_label'][label]['f1']:.4f} | "
              f"{bert_m['per_label'][label]['f1']:.4f} | {d:+.4f}")
    print(f"\nwrote {out}")
    print()
    print("TF-IDF per-label table")
    print(per_label_table(tfidf_m))
    return 0


if __name__ == "__main__":
    sys.exit(main())
