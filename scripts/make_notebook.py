"""Build ``notebooks/Group10_NLP.ipynb``.

The notebook is generated from strings in this file so that it is reviewable and
rebuildable instead of being an opaque binary blob.  It only *reads* saved
artefacts: no data downloading, no TF-IDF fitting and -- under any circumstance
-- no transformer training.  Method 2 is represented by the frozen probability
arrays in ``results/predictions/final_bert.npz``.

Usage
-----
    python scripts/make_notebook.py              # build, do not execute
    python scripts/make_notebook.py --execute    # build, execute with nbclient, save outputs

``--execute`` refuses to start if any of the result files the notebook reads is
missing, and exits non-zero if a cell raises, so a broken notebook can never be
mistaken for a working one.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "Group10_NLP.ipynb"

#: Files every executing notebook needs. Missing ones are reported by name.
REQUIRED_INPUTS = {
    "data statistics": ROOT / "data" / "stats.json",
    "frozen Method 2 arrays": ROOT / "results" / "predictions" / "final_bert.npz",
    "Method 1 dev result": ROOT / "results" / "tfidf_dev.json",
    "Method 2 test result": ROOT / "results" / "bert_test.json",
    "side-by-side test result": ROOT / "results" / "final_test.json",
    "Method 1 joblib artifact": ROOT / "artifacts" / "tfidf_lr.joblib",
}


class _Builder:
    """Collect cells with stable ids, so rebuilding does not churn the file."""

    def __init__(self) -> None:
        self.cells: list = []

    def _cell_id(self) -> str:
        return f"c{len(self.cells) + 1:02d}"

    def markdown(self, source: str) -> None:
        self.cells.append(new_markdown_cell(source.strip("\n"), id=self._cell_id()))

    def code(self, source: str) -> None:
        self.cells.append(new_code_cell(source.strip("\n"), id=self._cell_id()))


# --------------------------------------------------------------------------- #
# Cell sources
# --------------------------------------------------------------------------- #

TITLE = """
# Multi-label toxicity detection on Jigsaw

**Course:** Natural Language Processing (NLP) · **2026–2027, first semester** · **Section 9MA1** · **Group 10**

## Team and module ownership

| Student | ID | Modules and notebook sections |
|---|---|---|
| Saleh Alnabbat | 2230002430 | Data pipeline and canonical splits (`src/data.py`, `scripts/check_split_alignment.py`); inference API (`src/inference.py`); Setup, Data and Try-it sections |
| Mahdi Alkhamis | 2230006859 | Method 1 — TF-IDF + logistic regression (`src/tfidf.py`); Method 1 section |
| Ammar Bunajmah | 2230006622 | Method 2 — frozen fine-tuned DistilBERT (`src/bert_frozen.py`); evaluation (`src/evaluate.py`); Method 2 and Results sections |

**Section owners** are named on every header below. This notebook is generated from `scripts/make_notebook.py`
and only loads saved artefacts; it does not fit, tune or train anything.

Six labels, always in this fixed order: `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`.
Each label is an independent binary decision; headline metrics are **macro-F1** and **accuracy** (subset /
exact match, with the mean per-label binary accuracy reported alongside it).

## ⚠ PROVENANCE DISCLOSURE — Method 2 is **not** trained here

> ### The DistilBERT model behind Method 2 was **not** trained, fine-tuned or even loaded in this notebook or in this submission.
>
> `results/predictions/final_bert.npz` contains the **frozen** dev/test probabilities that the group's
> earlier course project produced on **2026-11-26**, using a fine-tuned `distilbert-base-uncased`
> (2 epochs, lr 2e-5, batch size 32, max length 256). That model was trained on the same 143,364-row
> training split by the same authors.
>
> This submission only **re-scores those saved arrays** on CPU: threshold re-derivation on dev, metrics on
> test, comparison with Method 1. No `Trainer`, no `model.train()`, no GPU code and no transformer import
> appears anywhere in this notebook. Method 2's numbers are therefore a re-evaluation of an existing run,
> not a new result.
>
> Both methods were scored on the **same 63,928 labelled test rows**, element-for-element, with thresholds
> tuned on the dev split only.
"""

SETUP_MD = """
## 1. Setup — owner: Saleh Alnabbat

Imports, library versions and every path the notebook reads. Each cell resolves files from
`ROOT = Path.cwd()`, so the notebook must run with the **repository root as the working directory**
(`scripts/make_notebook.py --execute` does exactly that). This cell trains nothing and downloads nothing.
"""

SETUP_CODE = """
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

import nbclient
import nbformat
from IPython.display import Markdown, display

# The notebook is written for "repo root as cwd"; fail with instructions, not a mystery.
ROOT = Path.cwd()
assert (ROOT / "src" / "config.py").is_file(), (
    f"Run this notebook from the repository root: {ROOT / 'src' / 'config.py'} not found. "
    "Open it from the repo root, or use `python scripts/make_notebook.py --execute`."
)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    ARTIFACTS_DIR,
    FROZEN_BERT_NPZ,
    LABELS,
    METHOD2_PROVENANCE,
    PREDICTIONS_DIR,
    RESULTS_DIR,
)
from src.metrics import per_label_table, summary_line, tune_thresholds


def md_table(headers, rows, aligns=None):
    \"\"\"Markdown table (tabulate is not installed, and this is all we need).\"\"\"
    aligns = aligns or ["---"] * len(headers)
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(aligns) + "|"]
    for row in rows:
        lines.append("| " + " | ".join("" if c is None else str(c) for c in row) + " |")
    return "\\n".join(lines)


def show(markdown):
    display(Markdown(markdown))


def rel(path):
    return Path(path).relative_to(ROOT).as_posix()


VERSIONS = [
    ("python", platform.python_version()),
    ("numpy", np.__version__),
    ("pandas", pd.__version__),
    ("scikit-learn", sklearn.__version__),
    ("scipy", scipy.__version__),
    ("nbformat", nbformat.__version__),
    ("nbclient", nbclient.__version__),
]
show(md_table(["library", "version"], VERSIONS, ["---", "---"]))
print("platform:", platform.platform())
print("device: cpu only - this notebook never imports torch or transformers.")

INPUTS = [
    ("data statistics", ROOT / "data" / "stats.json"),
    ("frozen Method 2 arrays", FROZEN_BERT_NPZ),
    ("Method 1 dev result", RESULTS_DIR / "tfidf_dev.json"),
    ("Method 2 test result", RESULTS_DIR / "bert_test.json"),
    ("side-by-side test result", RESULTS_DIR / "final_test.json"),
    ("Method 1 joblib artifact", ARTIFACTS_DIR / "tfidf_lr.joblib"),
]
show(md_table(
    ["file", "purpose", "present"],
    [[f"`{rel(path)}`", purpose, "yes" if path.exists() else "**missing**"] for purpose, path in INPUTS],
    ["---", "---", "---"],
))
"""

DATA_MD = """
## 2. Data — owner: Saleh Alnabbat

The canonical splits were built once by `src/data.py` from the official Kaggle Jigsaw CSVs (mirrored on
the Hugging Face Hub). This notebook only reads `data/stats.json`; it does not touch the parquet files and
never re-splits, re-shuffles or re-samples.

### Cleaning rules (applied identically to train and test)

- URLs (`http(s)://…` or `www.…`) → ` __url__ `; IP addresses (IPv4 and validated IPv6) → ` __ip__ `
- whitespace collapsed to single spaces, then stripped
- rows whose cleaned text is empty are dropped (0 in train, 0 in test)
- rows whose cleaned text duplicates an earlier row are dropped, **keeping the first**
  (277 removed from the 159,571 official train rows; 50 removed from the 63,978 labelled test rows)
- **case is preserved on purpose** — DistilBERT is uncased and normalises inside its own tokenizer,
  while the TF-IDF vectoriser folds case internally; keeping the original case makes both work
- `raw_text` keeps the original comment, `text` is the cleaned one

### Splits and the no-leak statement

| split | rows | origin |
|---|---:|---|
| train | 143,364 | official train, deduplicated (159,294 rows), 90% |
| dev | 15,930 | 10% of the deduplicated train, stratified on `any_toxic`, `seed=42` |
| test | 63,928 | official test rows whose labels are not `-1`, deduplicated (63,978 → 63,928) |

**No leakage:** the dev split is used only to tune thresholds; the test labels were touched once, for the
single final scoring pass. Duplicates were removed within each split *before* splitting, and the test split
was never fitted on. Both methods consume the identical frozen rows below.
"""

DATA_CODE = """
stats_path = ROOT / "data" / "stats.json"
assert stats_path.is_file(), f"missing {stats_path}"
stats = json.loads(stats_path.read_text(encoding="utf-8"))

split_rows = []
for split in ("train", "dev", "test"):
    c = stats["counts"][split]
    split_rows.append([
        split,
        f"{c['rows']:,}",
        f"{c['any_toxic']:,}",
        f"{c['any_toxic_pct']:.2f}%",
        f"{c['clean']:,}",
        f"{c['clean_pct']:.2f}%",
    ])
show(md_table(
    ["split", "rows", "any toxic", "any-toxic %", "clean", "clean %"],
    split_rows,
    ["---", "---:", "---:", "---:", "---:", "---:"],
))

label_rows = []
for label in LABELS:
    row = [label]
    for split in ("train", "dev", "test"):
        entry = stats["counts"][split]["per_label"][label]
        row += [f"{entry['count']:,}", f"{entry['pct']:.2f}%"]
    label_rows.append(row)
show(md_table(
    ["label", "train count", "train %", "dev count", "dev %", "test count", "test %"],
    label_rows,
    ["---"] + ["---:"] * 6,
))
print(f"generated_at: {stats['generated_at']} | source: {stats['source']['dataset_id']}")
print(f"label counts verified against the proposal's Table 2: {stats['table2']['all_ok']}")
"""

METHOD1_MD = """
## 3. Method 1 — TF-IDF + logistic regression (owner: Mahdi Alkhamis)

A classical sparse-text baseline, deliberately simple and fully reproducible on a CPU:

- **Features:** TF-IDF weights over the cleaned comment text (`TfidfVectorizer`), fitted on the training
  rows only. The exact n-gram settings are recorded in `results/tfidf_dev.json` under `config`.
- **Classifier:** logistic regression producing six independent binary decisions (one per label). There is
  no softmax across labels — a comment may carry several labels at once, or none.
- **Thresholds:** tuned per label on the **dev** split to maximise binary F1 (`src.metrics.tune_thresholds`),
  and then frozen. `--mode dev` never looks at test labels; `--mode final` refits on train with the chosen
  configuration, applies the dev thresholds to test and scores it once.
- **Scoring:** both methods go through the same `src.metrics.compute`, so a difference between methods is a
  difference in predictions, never in metric code.

The dev numbers below are **loaded** from `results/tfidf_dev.json`; nothing is refitted in this notebook.
"""

METHOD1_CODE = """
TFIDF_DEV = RESULTS_DIR / "tfidf_dev.json"
assert TFIDF_DEV.is_file(), (
    "missing results/tfidf_dev.json - build it from the repo root with: "
    "python -m src.tfidf --mode dev --out results/tfidf_dev.json"
)
tfidf_dev = json.loads(TFIDF_DEV.read_text(encoding="utf-8"))
m1_dev = tfidf_dev["metrics"]
assert tfidf_dev["split"] == "dev", f"expected dev result, got split={tfidf_dev['split']!r}"
assert tfidf_dev["n"] == 15930, f"expected 15,930 dev rows, got {tfidf_dev['n']}"

print(f"run: {tfidf_dev['run_name']} | method: {tfidf_dev['method']} | created: {tfidf_dev['created_at']}")
cfg1 = tfidf_dev.get("config", {})
print(f"model: {cfg1.get('model', 'n/a')}")
print(f"features: {cfg1.get('feature_set', 'n/a')}")
print(f"C: {cfg1.get('C', 'n/a')} | vocabulary: {cfg1.get('n_features', 'n/a')} features")
print(f"thresholds tuned on: {cfg1.get('thresholds_tuned_on', 'n/a')}")
print("env:", json.dumps(tfidf_dev.get("env", {})))

show(md_table(
    ["metric", "dev value"],
    [
        ["macro-F1", f"{m1_dev['macro_f1']:.4f}"],
        ["accuracy (subset / exact match)", f"{m1_dev['accuracy']:.4f}"],
        ["binary accuracy (mean over labels)", f"{m1_dev['binary_accuracy_mean']:.4f}"],
        ["micro-F1", f"{m1_dev['micro_f1']:.4f}"],
        ["ROC-AUC (mean)", f"{m1_dev['mean_roc_auc']:.4f}"],
        ["rows", f"{m1_dev['n']:,}"],
    ],
    ["---", "---:"],
))
show(per_label_table(m1_dev))
print(summary_line(m1_dev))
"""

METHOD1_RETRAIN_MD = """
### Optional: rebuild the Method 1 dev result (off by default)

The cell below is **guarded by `RETRAIN = False`**. Flipping it to `True` would call the Method 1 CLI
(`python -m src.tfidf --mode dev …`), which fits TF-IDF + logistic regression on the train split and tunes
thresholds on dev — a few minutes on CPU. It writes `results/tfidf_dev.json`; the cell above must then be
re-run to reload the numbers. It is left off so that opening this notebook never starts a training job.
"""

METHOD1_RETRAIN_CODE = """
RETRAIN = False  # deliberately off: the committed result file is what we report

if RETRAIN:
    import subprocess

    cmd = [
        sys.executable, "-m", "src.tfidf",
        "--mode", "dev",
        "--out", "results/tfidf_dev.json",
    ]
    print("running:", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)
    print("done - re-run the cell above to reload results/tfidf_dev.json")
else:
    print("RETRAIN = False - using the committed results/tfidf_dev.json; nothing was trained.")
"""

METHOD2_MD = """
## 4. Method 2 — frozen fine-tuned DistilBERT (owner: Ammar Bunajmah)

Method 2 is a **pretrained language model**: `distilbert-base-uncased`, a 6-layer distilled BERT encoder
with a six-logit classification head. During its one original training run the encoder and head were
fine-tuned together with a binary cross-entropy loss over the six labels (multi-label, not multi-class).

**Provenance — the encoder was fine-tuned once, on 2026-11-26, by the same authors in their earlier course
project.** It was not trained, fine-tuned, loaded or even imported in this submission. What we load is
`results/predictions/final_bert.npz`, a frozen archive of the dev/test probabilities that run produced,
plus the dev-tuned thresholds it stored. Training configuration recorded in that archive: 2 epochs,
lr 2e-5, batch size 32, max length 256, 143,364 train / 15,930 dev / 63,928 test rows.

Two checks follow: (1) re-derive the per-label thresholds from the saved dev probabilities with
`src.metrics.tune_thresholds` and compare them with the stored ones (tolerance 0.011, per SPEC §3);
(2) load the test metrics from `results/bert_test.json`, which scores the frozen test probabilities.
"""

METHOD2_CODE = """
BERT_NPZ = PREDICTIONS_DIR / "final_bert.npz"
assert BERT_NPZ.is_file(), (
    f"missing {rel(BERT_NPZ)} - the frozen Method 2 arrays are required and cannot be regenerated here"
)

bert = np.load(BERT_NPZ, allow_pickle=True)
label_order = [str(x) for x in bert["labels"]]
assert label_order == LABELS, f"label order mismatch in npz: {label_order}"

dev_probs = np.asarray(bert["dev_probs"], dtype=float)
dev_labels = np.asarray(bert["dev_labels"], dtype=float)
test_probs = np.asarray(bert["test_probs"], dtype=float)
test_labels = np.asarray(bert["test_labels"], dtype=float)
stored_thresholds = np.asarray(bert["thresholds"], dtype=float)

assert dev_probs.shape == (15930, 6), f"dev_probs shape {dev_probs.shape}"
assert test_probs.shape == (63928, 6), f"test_probs shape {test_probs.shape}"
assert dev_labels.shape == dev_probs.shape and test_labels.shape == test_probs.shape
assert stored_thresholds.shape == (6,), f"thresholds shape {stored_thresholds.shape}"
assert len(bert["dev_ids"]) == 15930 and len(bert["test_ids"]) == 63928

print(f"loaded {rel(BERT_NPZ)}")
print(f"dev: {dev_probs.shape[0]:,} rows | test: {test_probs.shape[0]:,} rows | 6 labels")
print(f"stored thresholds: { {label: float(t) for label, t in zip(LABELS, stored_thresholds)} }")

rederived = tune_thresholds(dev_labels, dev_probs)
diff = np.abs(rederived - stored_thresholds)
max_diff = float(diff.max())
assert max_diff <= 0.011, (
    f"threshold re-derivation drifted by {max_diff:.3f} (tolerance 0.011): "
    f"stored={stored_thresholds}, rederived={rederived}"
)

show(md_table(
    ["label", "stored threshold", "re-derived on dev", "|difference|"],
    [[label, f"{stored_thresholds[i]:.2f}", f"{rederived[i]:.2f}", f"{diff[i]:.3f}"]
     for i, label in enumerate(LABELS)],
    ["---", "---:", "---:", "---:"],
))
print(f"max |stored - re-derived| = {max_diff:.4f} <= 0.011  ->  threshold check OK")
"""

METHOD2_PROVENANCE_CODE = """
meta = json.loads(str(bert["config_json"]))
show(md_table(
    ["original run", "value"],
    [
        ["model", meta["model_name"]],
        ["epochs", meta["epochs"]],
        ["learning rate", meta["lr"]],
        ["batch size", meta["batch_size"]],
        ["max length", meta["max_len"]],
        ["optimizer", f"{meta['optimizer']} (weight decay {meta['weight_decay']})"],
        ["train / dev / test rows", f"{meta['n_train']:,} / {meta['n_dev']:,} / {meta['n_test']:,}"],
        ["original device", meta.get("env", {}).get("device", "unknown")],
        ["saved run name", meta.get("run_name", "unknown")],
    ],
    ["---", "---"],
))
print(METHOD2_PROVENANCE)
print("The device above belongs to the ORIGINAL 2026-11-26 run, kept as provenance;")
print("this notebook performs no model computation and runs entirely on CPU.")
"""

METHOD2_TEST_CODE = """
BERT_TEST = RESULTS_DIR / "bert_test.json"
assert BERT_TEST.is_file(), (
    "missing results/bert_test.json - build it from the frozen arrays with: "
    "python -m src.bert_frozen --npz results/predictions/final_bert.npz --out results/bert_test.json"
)
bert_test = json.loads(BERT_TEST.read_text(encoding="utf-8"))
m2_test = bert_test["metrics"]
assert bert_test.get("split") == "test", f"expected test result, got {bert_test.get('split')!r}"
assert bert_test["n"] == 63928 == m2_test["n"], (
    f"expected 63,928 test rows, got file n={bert_test['n']}, metrics n={m2_test['n']}"
)
print(f"run: {bert_test['run_name']} | method: {bert_test['method']} | created: {bert_test['created_at']}")

show(md_table(
    ["metric", "test value"],
    [
        ["macro-F1", f"{m2_test['macro_f1']:.4f}"],
        ["accuracy (subset / exact match)", f"{m2_test['accuracy']:.4f}"],
        ["binary accuracy (mean over labels)", f"{m2_test['binary_accuracy_mean']:.4f}"],
        ["micro-F1", f"{m2_test['micro_f1']:.4f}"],
        ["ROC-AUC (mean)", f"{m2_test['mean_roc_auc']:.4f}"],
        ["rows", f"{m2_test['n']:,}"],
    ],
    ["---", "---:"],
))
show(per_label_table(m2_test))
print(summary_line(m2_test))
"""

RESULTS_MD = """
## 5. Results — side by side (owner: Ammar Bunajmah)

`results/final_test.json` is written by `src/evaluate.py`, which refuses to write unless both methods were
scored on the **same number of rows with identical ids element-for-element**. Both columns below therefore
come from the same **63,928 labelled test rows**, using thresholds tuned on dev. The test labels were
touched once, for this single scoring pass.

Remember how to read the two accuracy columns: **subset accuracy** is the strict one — a row counts as
correct only if all six decisions are right — while **binary accuracy (mean)** is the average per-label
accuracy and is much higher.

The metric families can also disagree in direction, and here they do: TF-IDF is marginally ahead on both
accuracy readings, while DistilBERT leads on macro-F1 and ROC-AUC. Because about 90% of the rows are clean,
accuracy is dominated by the easy negatives; macro-F1 weights every label equally and is the headline for
exactly that reason, so the macro-F1/ROC-AUC ordering is the more informative one.
"""

RESULTS_CODE = """
FINAL_TEST = RESULTS_DIR / "final_test.json"
assert FINAL_TEST.is_file(), (
    "missing results/final_test.json - build it from the two method results with: "
    "python -m src.evaluate --tfidf results/tfidf_test.json --bert results/bert_test.json "
    "--out results/final_test.json"
)
final = json.loads(FINAL_TEST.read_text(encoding="utf-8"))
methods = final["methods"]

ALIASES = {"tfidf_logreg": ("tfidf_logreg", "tfidf"), "bert_frozen": ("bert_frozen", "bert")}


def method_metrics(doc, canonical):
    for name in ALIASES[canonical]:
        if name in doc:
            entry = doc[name]
            return entry["metrics"] if "metrics" in entry else entry
    raise KeyError(f"no metrics block for {canonical!r} in {sorted(doc)}")


m1 = method_metrics(methods, "tfidf_logreg")
m2 = method_metrics(methods, "bert_frozen")
n_rows = int(final["n"])
assert n_rows == 63928, f"expected 63,928 test rows, got {n_rows}"
assert m1["n"] == m2["n"] == n_rows, f"row counts differ: {m1['n']} vs {m2['n']} vs {n_rows}"
checks = final.get("checks", {})
if "ids_identical" in checks:
    assert checks["ids_identical"] is True, "evaluate.py reported non-identical test ids"
print(f"run: {final['run_name']} | method: {final['method']} | created: {final['created_at']}")
print(f"metrics mirror: {final.get('metrics_reflect', 'n/a')}")

ROWS = [
    ("macro-F1", "macro_f1"),
    ("accuracy (subset / exact match)", "accuracy"),
    ("binary accuracy (mean over labels)", "binary_accuracy_mean"),
    ("ROC-AUC (mean)", "mean_roc_auc"),
]
show(md_table(
    ["metric", "Method 1 · TF-IDF + LR", "Method 2 · DistilBERT", "Δ (M1 − M2)"],
    [[name, f"{m1[key]:.4f}", f"{m2[key]:.4f}", f"{m1[key] - m2[key]:+.4f}"] for name, key in ROWS],
    ["---", "---:", "---:", "---:"],
))
print(f"Both methods were scored on the same {n_rows:,} test rows; "
      f"ids_identical={checks.get('ids_identical')} | same_n={checks.get('same_n')} | "
      f"gold_identical={checks.get('gold_identical')}")
"""

RESULTS_PER_LABEL_CODE = """
delta_doc = final.get("per_label_delta", {})
rows = []
for label in LABELS:
    a = m1["per_label"][label]
    b = m2["per_label"][label]
    delta_f1 = a["f1"] - b["f1"]
    if label in delta_doc:
        assert abs(delta_doc[label]["f1"] - delta_f1) < 1e-4, (
            f"{label}: per_label_delta.f1={delta_doc[label]['f1']} but per-label f1 difference is {delta_f1}"
        )
    rows.append([
        label,
        f"{a['f1']:.3f}",
        f"{b['f1']:.3f}",
        f"{delta_f1:+.3f}",
        f"{a['roc_auc']:.3f}",
        f"{b['roc_auc']:.3f}",
    ])
show(md_table(
    ["label", "M1 F1", "M2 F1", "ΔF1 (M1 − M2)", "M1 ROC-AUC", "M2 ROC-AUC"],
    rows,
    ["---"] + ["---:"] * 5,
))
print("ΔF1 > 0 means TF-IDF (Method 1) is better on that label; ΔF1 < 0 means DistilBERT (Method 2).")
print(final.get("notes", ""))
"""

TRY_MD = """
## 6. Try it — classify new comments (owner: Saleh Alnabbat)

This section loads the saved Method 1 artifact `artifacts/tfidf_lr.joblib` with `src.inference.Predictor`
and classifies three comments that were never part of any split. **It does not retrain anything**: the
artifact already contains the fitted TF-IDF vectoriser, the logistic-regression weights and the six
dev-tuned thresholds, and `Predictor` only applies them.

For each label the table shows `p` (the model's probability, three decimals) and whether the label is
**on** — meaning `p` reached that label's threshold. A comment may trigger several labels, or none.
"""

TRY_LOAD_CODE = """
from src.inference import EMPTY_MESSAGE, Predictor

ARTIFACT = ARTIFACTS_DIR / "tfidf_lr.joblib"
try:
    predictor = Predictor.load(ARTIFACT)
except FileNotFoundError as exc:
    predictor = None
    print(exc)
    print("SKIP: the Try-it section will do nothing until the artifact exists.")
else:
    print(f"loaded {rel(ARTIFACT)}")
    print("thresholds:", ", ".join(
        f"{lab}={float(t):.2f}" for lab, t in zip(LABELS, predictor.thresholds)))
    print("threshold source:", predictor.threshold_source)
"""

TRY_PREDICT_CODE = """
NEW_COMMENTS = {
    "clearly toxic": "You are a worthless idiot and your whole family should be ashamed of you.",
    "clean": "Thanks for the edit - the explanation is clear and it helped me fix my code.",
    "borderline": "That is a dumb take, but I have seen worse on this page.",
}

if predictor is None:
    print("SKIP: no artifact loaded - build it with "
          "`python -m src.tfidf --mode fit --save artifacts/tfidf_lr.joblib`")
else:
    predictions = []
    for name, text in NEW_COMMENTS.items():
        out = predictor.predict(text)
        predictions.append((name, text, out))

    rows = []
    for name, text, out in predictions:
        row = [f"**{name}**"]
        for label in LABELS:
            p = out["labels"][label]["p"]
            row.append(f"**{p:.3f}**" if out["labels"][label]["on"] else f"{p:.3f}")
        row.append(", ".join(out["flagged"]) if out["flagged"] else "—")
        rows.append(row)
    show(md_table(
        ["comment", *LABELS, "flagged"],
        rows,
        ["---"] + ["---:"] * 6 + ["---"],
    ))
    for name, text, out in predictions:
        verdict = "flagged: " + ", ".join(out["flagged"]) if out["flagged"] else "no label above threshold"
        print(f"{name}: {text!r}")
        print(f"  -> {verdict}")
"""

TRY_EMPTY_CODE = """
if predictor is None:
    print("SKIP: no artifact loaded.")
else:
    for bad_input in ("", "   "):
        try:
            predictor.predict(bad_input)
        except ValueError as exc:
            assert str(exc) == EMPTY_MESSAGE
            print(f"predict({bad_input!r}) -> ValueError: {exc}")
        else:
            raise AssertionError(f"predict({bad_input!r}) should have raised ValueError")
    print("Empty and whitespace-only input are rejected with a friendlier message, not a traceback.")
"""

SOURCES_MD = """
## 7. Sources — owner: Group 10 (compiled by Saleh Alnabbat)

**Data**
- Jigsaw Toxic Comment Classification Challenge (Kaggle, 2018):
  <https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge>
- The exact CSV mirror used by `src/data.py`:
  <https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge>
  (file URLs and SHA-256 digests are recorded in `data/stats.json`)

**Method 2 — DistilBERT**
- Sanh, Debut, Chaumond & Wolf, *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and
  lighter*, 2019: <https://arxiv.org/abs/1910.01108>
- Model card, `distilbert-base-uncased`: <https://huggingface.co/distilbert-base-uncased>
- Original fine-tuning run by the same authors, 2026-11-26, recorded in
  `results/predictions/final_bert.npz` (`config_json`) and `results/reference/bert_run_2026-11-26.json`;
  only its **frozen probabilities** are re-scored here.

**Method 1 — TF-IDF and logistic regression**
- scikit-learn, *Feature extraction — TF-IDF term weighting*:
  <https://scikit-learn.org/stable/modules/feature_extraction.html#tfidf-term-weighting>
- Salton & Buckley, *Term-weighting approaches in automatic text retrieval*, Information Processing &
  Management, 1988.
- scikit-learn, *Logistic regression*:
  <https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression>
- Cox, *The regression analysis of binary sequences*, JRSS-B, 1958.

**AI assistance**
- AI coding assistants (DeepSeek Harness) were used to draft and review code, notebook text and this
  generated notebook. Every number shown is produced by running the code on the saved arrays/results, not
  typed by hand; the group reviewed the output and owns the analysis.

**Reproducibility**
- Rebuild this notebook with `python scripts/make_notebook.py`; execute it with
  `python scripts/make_notebook.py --execute`. Results it reads are produced by `python -m src.tfidf`,
  `python -m src.bert_frozen` and `python -m src.evaluate` (see `SPEC.md` §5).
"""


def build_notebook() -> nbformat.NotebookNode:
    """Assemble the notebook in the required section order."""
    b = _Builder()

    # 1. Title and metadata, with the Method 2 provenance disclosure up front.
    b.markdown(TITLE)

    # 2. Setup.
    b.markdown(SETUP_MD)
    b.code(SETUP_CODE)

    # 3. Data.
    b.markdown(DATA_MD)
    b.code(DATA_CODE)

    # 4. Method 1.
    b.markdown(METHOD1_MD)
    b.code(METHOD1_CODE)
    b.markdown(METHOD1_RETRAIN_MD)
    b.code(METHOD1_RETRAIN_CODE)

    # 5. Method 2 (frozen arrays only).
    b.markdown(METHOD2_MD)
    b.code(METHOD2_CODE)
    b.code(METHOD2_PROVENANCE_CODE)
    b.code(METHOD2_TEST_CODE)

    # 6. Results.
    b.markdown(RESULTS_MD)
    b.code(RESULTS_CODE)
    b.code(RESULTS_PER_LABEL_CODE)

    # 7. Try it.
    b.markdown(TRY_MD)
    b.code(TRY_LOAD_CODE)
    b.code(TRY_PREDICT_CODE)
    b.code(TRY_EMPTY_CODE)

    # 8. Sources.
    b.markdown(SOURCES_MD)

    nb = new_notebook(
        cells=b.cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": platform_version(),
                "mimetype": "text/x-python",
                "file_extension": ".py",
                "pygments_lexer": "ipython3",
                "codemirror_mode": {"name": "ipython", "version": 3},
            },
        },
    )
    nb.nbformat = 4
    nb.nbformat_minor = 5
    return nb


def platform_version() -> str:
    import platform

    return platform.python_version()


def write_notebook(nb: nbformat.NotebookNode, path: Path = NOTEBOOK_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, str(path))


def select_kernel_name() -> str:
    """Pick the installed kernelspec that runs *this* Python interpreter.

    Jupyter's ``python3`` spec frequently points at a different installation on
    Windows (here it is Python 3.13 without the project dependencies), so a
    notebook executed through it would fail on imports that work from the
    command line.  Prefer a spec whose ``argv[0]`` resolves to ``sys.executable``
    and fall back to ``python3`` if none does.
    """
    fallback = "python3"
    try:
        from jupyter_client.kernelspec import KernelSpecManager

        specs = KernelSpecManager().get_all_specs()
    except Exception:  # jupyter_client missing/broken: let nbclient report it
        return fallback

    target = Path(sys.executable).resolve()
    for name, entry in specs.items():
        argv = (entry.get("spec") or {}).get("argv") or []
        if not argv:
            continue
        try:
            candidate = Path(argv[0]).expanduser().resolve()
        except OSError:
            continue
        if candidate == target:
            return name
    return fallback


def execute_notebook(nb: nbformat.NotebookNode, timeout: int) -> bool:
    """Run the notebook in a fresh kernel with the repo root as cwd."""
    try:
        from nbclient import NotebookClient
        from nbclient.exceptions import CellExecutionError
    except ImportError:
        print(
            "error: nbclient is required for --execute but is not importable in this Python",
            file=sys.stderr,
        )
        return False

    kernel_name = select_kernel_name()
    print(f"executing with kernel {kernel_name!r} ({sys.executable})")

    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name=kernel_name,
        allow_errors=False,
        resources={"metadata": {"path": str(ROOT)}},
    )
    started = time.perf_counter()
    try:
        client.execute()
    except CellExecutionError as exc:
        elapsed = time.perf_counter() - started
        # Keep whatever ran before the failure so the failing cell is inspectable.
        write_notebook(nb)
        print(
            f"NOTEBOOK EXECUTION FAILED after {elapsed:.1f}s - "
            f"partial outputs saved to {NOTEBOOK_PATH.relative_to(ROOT)}",
            file=sys.stderr,
        )
        print(str(exc), file=sys.stderr)
        return False
    elapsed = time.perf_counter() - started

    failed = [
        (i, output)
        for i, cell in enumerate(nb.cells)
        if cell.cell_type == "code"
        for output in cell.get("outputs", [])
        if output.get("output_type") == "error"
    ]
    if failed:
        write_notebook(nb)
        print(f"NOTEBOOK EXECUTION FAILED: {len(failed)} error output(s)", file=sys.stderr)
        for index, output in failed:
            print(f"  cell {index}: {output.get('ename')}: {output.get('evalue')}", file=sys.stderr)
        return False

    print(f"executed in {elapsed:.1f}s")
    return True


def missing_inputs() -> list[tuple[str, Path]]:
    return [(name, path) for name, path in REQUIRED_INPUTS.items() if not path.exists()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python scripts/make_notebook.py",
        description="Build (and optionally execute) notebooks/Group10_NLP.ipynb.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="execute the notebook with nbclient after building it and save outputs",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="per-cell execution timeout in seconds for --execute (default: 600)",
    )
    args = parser.parse_args(argv)

    started = time.perf_counter()
    nb = build_notebook()
    nbformat.validate(nb)
    write_notebook(nb)

    n_md = sum(1 for cell in nb.cells if cell.cell_type == "markdown")
    n_code = sum(1 for cell in nb.cells if cell.cell_type == "code")
    print(
        f"built {NOTEBOOK_PATH.relative_to(ROOT).as_posix()}: "
        f"{len(nb.cells)} cells ({n_md} markdown, {n_code} code)"
    )

    if not args.execute:
        print(
            f"not executed (pass --execute to run it); build took "
            f"{time.perf_counter() - started:.2f}s"
        )
        return 0

    missing = missing_inputs()
    if missing:
        print("cannot execute - required inputs are missing:", file=sys.stderr)
        for name, path in missing:
            print(f"  - {name}: {path.relative_to(ROOT).as_posix()}", file=sys.stderr)
        print("build succeeded; execution was refused so no fake outputs are saved.", file=sys.stderr)
        return 1

    if not execute_notebook(nb, args.timeout):
        return 1

    write_notebook(nb)
    print(
        f"total runtime {time.perf_counter() - started:.2f}s; "
        f"outputs saved to {NOTEBOOK_PATH.relative_to(ROOT).as_posix()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
