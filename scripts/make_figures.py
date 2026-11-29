"""Figures for the report: confusion matrices, per-label F1, ROC curves.

Reads the two frozen prediction arrays and ``results/final_test.json`` (the
side-by-side comparison) and writes PNGs into ``figures/`` at 160 dpi.

    python scripts/make_figures.py

Only Method 2's arrays are strictly required for ``confusion_bert.png``; the
comparison figures need Method 1's ``results/predictions/tfidf_test.npz``. If
that file is missing the script writes what it honestly can (the Method 2
confusion grid), says what is missing, and exits non-zero rather than drawing a
"comparison" against a placeholder.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import auc, roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FIGURES_DIR, FROZEN_BERT_NPZ, LABELS, PREDICTIONS_DIR, RESULTS_DIR  # noqa: E402
from src.metrics import compute  # noqa: E402

DPI = 160
TFIDF_NPZ = PREDICTIONS_DIR / "tfidf_test.npz"
FINAL_JSON = RESULTS_DIR / "final_test.json"
BERT_JSON = RESULTS_DIR / "bert_test.json"
TFIDF_JSON = RESULTS_DIR / "tfidf_test.json"

COLORS = {"bert": "#1f77b4", "tfidf": "#e07b00"}
NAMES = {"bert": "Method 2: frozen DistilBERT", "tfidf": "Method 1: TF-IDF + LR"}


def _label_order(data: np.lib.npyio.NpzFile) -> list[str]:
    if "labels" in data.files:
        order = [str(x) for x in data["labels"]]
        if order != LABELS:
            raise ValueError(f"npz label order {order} != config.LABELS {LABELS}")
    return LABELS


def _load_npz(path: Path, kind: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{kind} predictions not found: {path}")
    with np.load(path, allow_pickle=True) as data:
        order = _label_order(data)
        ids_key = "test_ids" if "test_ids" in data.files else ("ids" if "ids" in data.files else None)
        probs_key = next((k for k in ("test_probs", "probs") if k in data.files), None)
        labels_key = next((k for k in ("test_labels", "labels") if k in data.files and data[k].ndim == 2), None)
        if ids_key is None or probs_key is None:
            raise KeyError(f"{path} has no test ids/probs; keys: {sorted(data.files)}")
        out = {
            "ids": np.asarray(data[ids_key]).astype(str),
            "probs": np.asarray(data[probs_key], dtype=np.float64),
            "labels": np.asarray(data[labels_key], dtype=np.int8) if labels_key else None,
            "label_order": order,
        }
    return out


def _thresholds(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8") as fh:
        obj = json.load(fh)
    thr = obj.get("metrics", {}).get("thresholds") or obj.get("thresholds") or {}
    if isinstance(thr, dict):
        return np.asarray([float(thr[lab]) for lab in LABELS], dtype=float)
    return np.asarray(thr, dtype=float)


def _metrics_from_json(final: dict) -> dict:
    methods = final.get("methods", {})
    return {
        "tfidf": methods.get("tfidf_logreg", {}).get("metrics", {}),
        "bert": methods.get("bert_frozen", {}).get("metrics", {}),
    }


def plot_confusion_grid(metrics: dict, kind: str, out: Path) -> Path:
    """2x3 grid: one 2x2 confusion matrix per label."""
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.4), dpi=DPI, layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.93))  # room for the two-line suptitle
    for ax, label in zip(axes.ravel(), LABELS):
        tn, fp, fn, tp = metrics["confusion"][label]
        mat = np.array([[tn, fp], [fn, tp]], dtype=int)
        total = mat.sum()
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=max(1, mat.max() * 1.08))
        for (r, c), count in np.ndenumerate(mat):
            share = count / total if total else 0.0
            dark = count > 0.55 * mat.max()
            ax.text(
                c, r, f"{count:,}\n({share:.1%})",
                ha="center", va="center", fontsize=10,
                color="white" if dark else "#1a1a1a",
                fontweight="bold",
            )
        f1 = metrics["per_label"][label]["f1"]
        ax.set_title(f"{label.replace('_', ' ')}  (F1 {f1:.3f})", fontsize=11)
        ax.set_xticks([0, 1], ["pred 0", "pred 1"])
        ax.set_yticks([0, 1], ["gold 0", "gold 1"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("gold")
        ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", bottom=False, left=False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    m = metrics
    fig.suptitle(
        f"Per-label confusion matrices — {NAMES[kind]}\n"
        f"n = {m['n']:,} test rows   macro-F1 {m['macro_f1']:.4f}   "
        f"subset accuracy {m['accuracy']:.4f}   ROC-AUC {m['mean_roc_auc']:.4f}",
        fontsize=13,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_f1_bars(tfidf_m: dict, bert_m: dict, out: Path) -> Path:
    x = np.arange(len(LABELS))
    width = 0.38
    tfidf_f1 = [tfidf_m["per_label"][lab]["f1"] for lab in LABELS]
    bert_f1 = [bert_m["per_label"][lab]["f1"] for lab in LABELS]

    fig, ax = plt.subplots(figsize=(12.0, 5.8), dpi=DPI)
    b1 = ax.bar(x - width / 2, tfidf_f1, width, label=NAMES["tfidf"], color=COLORS["tfidf"])
    b2 = ax.bar(x + width / 2, bert_f1, width, label=NAMES["bert"], color=COLORS["bert"])
    for bars in (b1, b2):
        for rect in bars:
            ax.annotate(
                f"{rect.get_height():.3f}",
                xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.5,
            )
    ax.set_xticks(x, [lab.replace("_", "\n") for lab in LABELS])
    ax.set_ylabel("F1")
    ax.set_xlabel("label")
    ax.set_ylim(0, 1.0)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.set_title(
        f"Per-label F1 on the same {bert_m['n']:,} test rows "
        f"(macro-F1: TF-IDF {tfidf_m['macro_f1']:.4f} vs DistilBERT {bert_m['macro_f1']:.4f})",
        fontsize=12.5,
    )
    ax.legend(loc="upper right", framealpha=0.95)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_roc(gold: np.ndarray, bert_probs: np.ndarray, tfidf_probs: np.ndarray,
             tfidf_m: dict, bert_m: dict, out: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.6), dpi=DPI, layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.93))  # room for the two-line suptitle
    for ax, j, label in zip(axes.ravel(), range(len(LABELS)), LABELS):
        for kind, probs in (("tfidf", tfidf_probs), ("bert", bert_probs)):
            fpr, tpr, _ = roc_curve(gold[:, j], probs[:, j])
            score = float(auc(fpr, tpr))
            ax.plot(fpr, tpr, color=COLORS[kind], linewidth=1.8,
                    label=f"{NAMES[kind].split(':')[0]} (AUC {score:.4f})")
        ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", linewidth=1)
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_xlabel("false positive rate")
        ax.set_ylabel("true positive rate")
        support = bert_m["support"][label]
        ax.set_title(f"{label.replace('_', ' ')}  (positives {support:,})", fontsize=11)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)

    fig.suptitle(
        "Per-label ROC curves — TF-IDF vs frozen DistilBERT\n"
        f"one panel per label, both methods, same {bert_m['n']:,} test rows "
        f"(mean ROC-AUC: TF-IDF {tfidf_m['mean_roc_auc']:.4f} vs "
        f"DistilBERT {bert_m['mean_roc_auc']:.4f})",
        fontsize=13,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _cross_check(final_path: Path, pairs: list[tuple[str, dict]],
                 *, quiet_missing: bool = False) -> None:
    """Compare recomputed macro-F1 against results/final_test.json, the record."""
    if not final_path.exists():
        if not quiet_missing:
            print(f"note: {final_path} not found; figures are recomputed from the npz arrays")
        return
    reported = _metrics_from_json(json.loads(final_path.read_text(encoding="utf-8")))
    for kind, mine in pairs:
        ref = reported.get(kind, {}).get("macro_f1")
        if ref is None:
            print(f"cross-check: {final_path} has no {kind} macro-F1 to compare")
        elif abs(ref - mine["macro_f1"]) > 1e-9:
            print(f"cross-check: WARNING {final_path} {kind} macro-F1 {ref:.6f} "
                  f"!= recomputed {mine['macro_f1']:.6f}", file=sys.stderr)
        else:
            print(f"cross-check: {final_path} {kind} macro-F1 matches "
                  f"recomputation ({mine['macro_f1']:.4f})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the report figures.")
    parser.add_argument("--bert-preds", default=str(FROZEN_BERT_NPZ))
    parser.add_argument("--tfidf-preds", default=str(TFIDF_NPZ))
    parser.add_argument("--final-json", default=str(FINAL_JSON))
    parser.add_argument("--bert-json", default=str(BERT_JSON))
    parser.add_argument("--tfidf-json", default=str(TFIDF_JSON))
    parser.add_argument("--figures-dir", default=str(FIGURES_DIR))
    args = parser.parse_args(argv)

    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    bert = _load_npz(Path(args.bert_preds), "BERT")
    if bert["labels"] is None:
        print(f"ERROR: {args.bert_preds} has no gold test labels", file=sys.stderr)
        return 2
    gold = bert["labels"]

    bert_thr = _thresholds(Path(args.bert_json)) if Path(args.bert_json).exists() else None
    if bert_thr is None:
        with np.load(args.bert_preds, allow_pickle=True) as data:
            bert_thr = np.asarray(data["thresholds"], dtype=float)
    bert_m = compute(gold, bert["probs"], bert_thr)

    # final_test.json is the comparison of record; check that the figures agree
    # with it instead of drawing a third, subtly different set of numbers.
    _cross_check(Path(args.final_json), [("bert", bert_m)])

    written = [plot_confusion_grid(bert_m, "bert", figures_dir / "confusion_bert.png")]
    print(f"wrote {written[-1]}")

    if not Path(args.tfidf_preds).exists():
        print(
            f"\nERROR: Method 1 predictions are missing: {args.tfidf_preds}\n"
            "The comparison figures (confusion_tfidf.png, f1_comparison.png, roc_curves.png)\n"
            "need them; writing a one-method 'comparison' would be misleading, so it was\n"
            "skipped. Only confusion_bert.png was written. Re-run this script once\n"
            "`python -m src.tfidf --mode final` has produced results/predictions/tfidf_test.npz.",
            file=sys.stderr,
        )
        return 2

    tfidf = _load_npz(Path(args.tfidf_preds), "TF-IDF")
    if not np.array_equal(tfidf["ids"], bert["ids"]):
        print("ERROR: the two npz files are not row-aligned; refusing to plot a comparison.",
              file=sys.stderr)
        return 2
    if tfidf["labels"] is not None and not np.array_equal(tfidf["labels"], gold):
        print("ERROR: the two npz files disagree on gold labels; refusing to plot.",
              file=sys.stderr)
        return 2
    tfidf_thr = _thresholds(Path(args.tfidf_json)) if Path(args.tfidf_json).exists() else None
    if tfidf_thr is None:
        print(f"ERROR: {args.tfidf_json} is needed for Method 1's dev-tuned thresholds.",
              file=sys.stderr)
        return 2
    tfidf_m = compute(gold, tfidf["probs"], tfidf_thr)
    _cross_check(Path(args.final_json), [("tfidf", tfidf_m)], quiet_missing=True)

    written.append(plot_confusion_grid(tfidf_m, "tfidf", figures_dir / "confusion_tfidf.png"))
    written.append(plot_f1_bars(tfidf_m, bert_m, figures_dir / "f1_comparison.png"))
    written.append(plot_roc(gold, bert["probs"], tfidf["probs"], tfidf_m, bert_m,
                            figures_dir / "roc_curves.png"))
    for p in written[1:]:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
