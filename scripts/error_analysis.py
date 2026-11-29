"""Build ``results/errors.md``: concrete test-split errors plus near-misses.

What is selected (deterministic, from the frozen arrays):

* 3 false positives for ``identity_hate`` (gold 0, BERT says 1) — the most
  confident ones, i.e. highest probability first;
* 3 false negatives for ``identity_hate`` (gold 1, BERT says 0) — lowest
  probability first;
* the same for ``threat``;
* 2 "hard but correct" rows: every one of the six decisions matches gold under
  both methods, picked by the smallest |probability - threshold| margin, so the
  examples show where the model was close to breaking.

For each case the file lists the comment text, the gold labels, the predicted
labels and per-label probabilities for both methods, then a literal
``Why: <TBD — author to explain>`` line. The human explanation is the students'
analysis and is deliberately left blank: this script does not invent it.

    python scripts/error_analysis.py

The file is still produced when Method 1's test predictions are absent; the
header then says the analysis is Method 2 only.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    FROZEN_BERT_NPZ,
    LABELS,
    METHOD2_PROVENANCE,
    PREDICTIONS_DIR,
    PROCESSED_DIR,
    RESULTS_DIR,
)
from src.metrics import compute  # noqa: E402

RARE_LABELS = ("identity_hate", "threat")
TFIDF_NPZ = PREDICTIONS_DIR / "tfidf_test.npz"
TFIDF_JSON = RESULTS_DIR / "tfidf_test.json"
TEST_PARQUET = PROCESSED_DIR / "test.parquet"
OUT = RESULTS_DIR / "errors.md"


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def load_bert(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as data:
        order = [str(x) for x in data["labels"]]
        if order != LABELS:
            raise ValueError(f"label order {order} != config.LABELS {LABELS}")
        return {
            "ids": np.asarray(data["test_ids"]).astype(str),
            "labels": (np.asarray(data["test_labels"]) > 0.5).astype(np.int8),
            "probs": np.asarray(data["test_probs"], dtype=np.float64),
            "thresholds": np.asarray(data["thresholds"], dtype=float),
        }


def load_tfidf(npz_path: Path, json_path: Path, bert_ids: np.ndarray) -> dict | None:
    """Method 1's test predictions, or None when they do not exist yet."""
    if not (npz_path.exists() and json_path.exists()):
        return None
    import json

    with np.load(npz_path, allow_pickle=True) as data:
        ids_key = next((k for k in ("test_ids", "ids") if k in data.files), None)
        probs_key = next((k for k in ("test_probs", "probs") if k in data.files), None)
        if ids_key is None or probs_key is None:
            raise KeyError(f"{npz_path} has no test ids/probs; keys: {sorted(data.files)}")
        ids = np.asarray(data[ids_key]).astype(str)
        probs = np.asarray(data[probs_key], dtype=np.float64)
    if not np.array_equal(ids, bert_ids):
        raise ValueError(
            f"{npz_path} is not row-aligned with {FROZEN_BERT_NPZ}; refusing to mix rows"
        )
    obj = json.loads(json_path.read_text(encoding="utf-8"))
    thr = obj.get("metrics", {}).get("thresholds") or obj.get("thresholds") or {}
    if isinstance(thr, dict):
        thresholds = np.asarray([float(thr[lab]) for lab in LABELS], dtype=float)
    else:
        thresholds = np.asarray(thr, dtype=float)
    if thresholds.shape != (len(LABELS),):
        raise ValueError(f"{json_path}: expected {len(LABELS)} thresholds, got {thresholds.shape}")
    return {"ids": ids, "probs": probs, "thresholds": thresholds}


def load_texts(ids: np.ndarray) -> np.ndarray:
    df = pd.read_parquet(TEST_PARQUET, columns=["id", "text"])
    parquet_ids = df["id"].astype(str).to_numpy()
    if not np.array_equal(parquet_ids, ids):
        raise ValueError(
            f"{TEST_PARQUET} ids do not match the frozen predictions; refusing to quote "
            "text for the wrong rows"
        )
    return df["text"].astype(str).to_numpy()


# --------------------------------------------------------------------------- #
# selection
# --------------------------------------------------------------------------- #
def select_failures(gold: np.ndarray, probs: np.ndarray, thresholds: np.ndarray,
                    label: str, direction: str, k: int = 3) -> list[int]:
    """Indices of the k most confident FPs or FNs for one label."""
    j = LABELS.index(label)
    yi, pi = gold[:, j] == 1, probs[:, j]
    if direction == "fp":
        pool = np.flatnonzero(~yi & (pi >= thresholds[j]))
        order = np.lexsort((np.arange(pool.size), -pi[pool]))
    elif direction == "fn":
        pool = np.flatnonzero(yi & (pi < thresholds[j]))
        order = np.lexsort((np.arange(pool.size), pi[pool]))
    else:
        raise ValueError(f"direction must be 'fp' or 'fn', got {direction!r}")
    chosen = pool[order][:k]
    if chosen.size < k:
        raise ValueError(f"only {chosen.size} {direction.upper()} cases for {label}, need {k}")
    return [int(i) for i in chosen]


def select_hard_correct(gold: np.ndarray, probs: np.ndarray, thresholds: np.ndarray,
                        tfidf: dict | None, k: int = 2) -> list[int]:
    """Rows where every decision is right but at least one is near the threshold."""
    pred = probs >= thresholds[None, :]
    correct = np.all(pred == gold.astype(bool), axis=1)
    if tfidf is not None:
        tf_pred = tfidf["probs"] >= tfidf["thresholds"][None, :]
        correct &= np.all(tf_pred == gold.astype(bool), axis=1)
    margin = np.min(np.abs(probs - thresholds[None, :]), axis=1)
    pool = np.flatnonzero(correct)
    if pool.size < k:
        raise ValueError(f"only {pool.size} fully-correct rows, need {k}")
    order = np.lexsort((pool, margin[pool]))
    return [int(i) for i in pool[order][:k]]


# --------------------------------------------------------------------------- #
# markdown
# --------------------------------------------------------------------------- #
def _names(gold_row: np.ndarray) -> str:
    names = [lab for lab, v in zip(LABELS, gold_row) if v]
    return ", ".join(f"`{n}`" for n in names) if names else "none"


def _pred_names(vec: np.ndarray) -> str:
    names = [lab for lab, v in zip(LABELS, vec) if v]
    return ", ".join(f"`{n}`" for n in names) if names else "none"


def _quote(text: str) -> str:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    body = "\n".join(f"> {ln}".rstrip() for ln in lines) if lines else "> (empty)"
    return body + "\n>"


def _probability_table(bert_p: np.ndarray, bert_thr: np.ndarray, gold_row: np.ndarray,
                       tfidf_p: np.ndarray | None, tfidf_thr: np.ndarray | None) -> str:
    head = "| label | gold | BERT p | BERT says |"
    sep = "|---|---:|---:|---|"
    if tfidf_p is not None:
        head += " TF-IDF p | TF-IDF says |"
        sep += "---:|---|"
    rows = [head, sep]
    for j, lab in enumerate(LABELS):
        bert_on = "on" if bert_p[j] >= bert_thr[j] else "off"
        row = f"| `{lab}` | {int(gold_row[j])} | {bert_p[j]:.4f} | {bert_on} |"
        if tfidf_p is not None:
            tf_on = "on" if tfidf_p[j] >= tfidf_thr[j] else "off"
            row += f" {tfidf_p[j]:.4f} | {tf_on} |"
        rows.append(row)
    return "\n".join(rows)


def build_markdown(bert: dict, texts: np.ndarray, tfidf: dict | None) -> str:
    gold, probs, thresholds = bert["labels"], bert["probs"], bert["thresholds"]
    bert_m = compute(gold, probs, thresholds)
    tfidf_m = compute(gold, tfidf["probs"], tfidf["thresholds"]) if tfidf else None

    cases: list[dict] = []
    for label in RARE_LABELS:
        j = LABELS.index(label)
        pos = int(gold[:, j].sum())
        for direction in ("fp", "fn"):
            for idx in select_failures(gold, probs, thresholds, label, direction):
                verb = "false positive" if direction == "fp" else "false negative"
                p = float(probs[idx, j])
                if direction == "fp":
                    why = (f"gold 0 but predicted 1; this is the highest BERT "
                           f"`{label}` probability among that label's false positives "
                           f"(p = {p:.4f} >= threshold {thresholds[j]:.2f})")
                else:
                    why = (f"gold 1 but predicted 0; this is the lowest BERT "
                           f"`{label}` probability among that label's false negatives "
                           f"(p = {p:.4f} < threshold {thresholds[j]:.2f})")
                cases.append({"kind": "failure", "label": label, "direction": direction,
                              "verb": verb, "idx": idx, "why": why,
                              "support": pos})
    for idx in select_hard_correct(gold, probs, thresholds, tfidf):
        margins = np.abs(probs[idx] - thresholds)
        j = int(np.argmin(margins))
        cases.append({
            "kind": "hard", "label": LABELS[j], "direction": "correct",
            "verb": "hard case, correctly classified by both methods"
                    if tfidf is not None else "hard case, correctly classified by Method 2",
            "idx": idx,
            "why": (f"all six decisions match gold, but the closest call is "
                    f"`{LABELS[j]}` with BERT p = {probs[idx, j]:.4f} against a "
                    f"threshold of {thresholds[j]:.2f} (margin {margins[j]:.4f})"),
            "support": None,
        })

    lines: list[str] = []
    lines.append("# Error analysis — frozen Method 2 (DistilBERT) on the test split")
    lines.append("")
    lines.append(f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}  ")
    lines.append(f"Source of probabilities: `{FROZEN_BERT_NPZ.relative_to(ROOT).as_posix()}`  ")
    lines.append(f"Test rows: {len(gold):,}  ")
    lines.append(
        "Thresholds (dev-tuned, applied unchanged to test): "
        + ", ".join(f"`{lab}` {thresholds[j]:.2f}" for j, lab in enumerate(LABELS))
        + "  "
    )
    lines.append(
        f"Method 2 headline (test): macro-F1 {bert_m['macro_f1']:.4f}, "
        f"subset accuracy {bert_m['accuracy']:.4f}, ROC-AUC {bert_m['mean_roc_auc']:.4f}  "
    )
    lines.append(f"Method 2 provenance: {METHOD2_PROVENANCE}")
    lines.append("")
    if tfidf is None:
        lines.append(
            "**Method 1 (TF-IDF + logistic regression) test predictions were not available "
            f"when this file was generated** (`{TFIDF_NPZ.relative_to(ROOT).as_posix()}` is absent), so "
            "this analysis uses Method 2 only and the TF-IDF probability columns are omitted. "
            "The two \"hard case\" rows were therefore only checked for Method 2 correctness. "
            "Re-run `python scripts/error_analysis.py` once Method 1 has produced its test "
            "predictions to get the side-by-side probabilities."
        )
    else:
        lines.append(
            f"Both methods are shown: Method 1 (TF-IDF + logistic regression, macro-F1 "
            f"{tfidf_m['macro_f1']:.4f}) and Method 2 (frozen DistilBERT, macro-F1 "
            f"{bert_m['macro_f1']:.4f}). Probabilities are the stored model outputs; "
            "the decision columns apply each method's own dev-tuned thresholds."
        )
    lines.append("")
    lines.append("## How these cases were selected")
    lines.append("")
    lines.append(
        "* 3 false positives and 3 false negatives for each rare label "
        "(`identity_hate`, `threat`), taken from the frozen test probabilities: "
        "false positives in descending probability (most confident first), false "
        "negatives in ascending probability (most confidently missed first). Ties "
        "broken by dataset order, so the selection is reproducible."
    )
    lines.append(
        "* 2 hard cases that both methods classify correctly end to end, ranked by the "
        "smallest |probability - threshold| margin across the six labels."
        if tfidf is not None else
        "* 2 hard cases that Method 2 classifies correctly end to end, ranked by the "
        "smallest |probability - threshold| margin across the six labels. TF-IDF "
        "correctness could not be checked because Method 1's predictions are absent."
    )
    lines.append("* Test positives for the rare labels: "
                 + ", ".join(f"`{lab}` {int(gold[:, LABELS.index(lab)].sum()):,}"
                             for lab in RARE_LABELS)
                 + ".")
    lines.append("")
    lines.append(
        "Each case ends with a `Why:` line left as `<TBD — author to explain>`: the "
        "explanation is the students' analysis of the case, not something this script "
        "should invent."
    )
    lines.append("")

    for n, case in enumerate(cases, start=1):
        idx = case["idx"]
        label = case["label"]
        gold_row = gold[idx]
        bert_pred = probs[idx] >= thresholds
        lines.append("---")
        lines.append("")
        heading = f"## Case {n} — `{label}`: {case['verb']}"
        lines.append(heading)
        lines.append("")
        lines.append(f"- **id:** `{bert['ids'][idx]}`")
        lines.append(f"- **gold labels:** {_names(gold_row)}")
        lines.append(
            "- **predicted labels (frozen DistilBERT):** "
            f"{_pred_names(bert_pred)}"
        )
        if tfidf is not None:
            tfidf_pred = tfidf["probs"][idx] >= tfidf["thresholds"]
            lines.append(
                "- **predicted labels (TF-IDF + LR):** "
                f"{_pred_names(tfidf_pred)}"
            )
        lines.append(f"- **why this case:** {case['why']}")
        lines.append("")
        lines.append("**Comment text**")
        lines.append("")
        lines.append(_quote(texts[idx]))
        lines.append("")
        lines.append("**Per-label probabilities**")
        lines.append("")
        lines.append(
            _probability_table(
                probs[idx], thresholds, gold_row,
                tfidf["probs"][idx] if tfidf is not None else None,
                tfidf["thresholds"] if tfidf is not None else None,
            )
        )
        lines.append("")
        lines.append("Why: <TBD — author to explain>")
        lines.append("")

    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write results/errors.md.")
    parser.add_argument("--bert-preds", default=str(FROZEN_BERT_NPZ))
    parser.add_argument("--tfidf-preds", default=str(TFIDF_NPZ))
    parser.add_argument("--tfidf-json", default=str(TFIDF_JSON))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    bert = load_bert(Path(args.bert_preds))
    texts = load_texts(bert["ids"])
    tfidf = load_tfidf(Path(args.tfidf_preds), Path(args.tfidf_json), bert["ids"])
    md = build_markdown(bert, texts, tfidf)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    n_cases = md.count("\n## Case ")
    print(f"wrote {out} ({n_cases} cases, "
          f"{'with' if tfidf else 'without'} TF-IDF probabilities)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
