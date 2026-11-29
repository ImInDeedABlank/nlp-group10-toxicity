# Run log - fresh-session reproducibility

The brief asks for a restart-and-run-every-cell check before uploading (page 5,
"Check before uploading"), and grades "Setup and Run all work from a fresh
session" as 2 of the 4 reproducibility marks. This file records that check as it
was actually performed, with the commands and the observed output.

## Environment

| Item | Value |
|---|---|
| Date | 2026-11-29, Asia/Riyadh |
| Machine | Windows, CPU only (no GPU used for anything in this repository) |
| Python | 3.14.3 |
| Key packages | numpy 2.4.2, pandas 3.0.5, scikit-learn 1.9.1, scipy 1.17.1, pyarrow 26.0.1, matplotlib 3.10.8, joblib 1.6.0, nbformat 5.10.4, nbclient 0.11.0 |
| Not required | torch, transformers - Method 2 is scored from saved probabilities, no model is loaded |
| Kernel | Jupyter (`ipykernel`), not Colab; `scripts/make_notebook.py` picks the kernelspec that runs the active interpreter |

## Test 1 - clean clone, no dataset, no local state

```
git clone https://github.com/ImInDeedABlank/nlp-group10-toxicity.git <temp>
cd <temp>            # 50 tracked files, no data/ directory at all
```

```
python tests/test_metrics.py     -> OK test_metrics
python tests/test_tfidf.py       -> OK test_tfidf
python tests/test_inference.py   -> OK test_inference
```

```
python -m src.bert_frozen --npz results/predictions/final_bert.npz --out results/bert_test.json
  thresholds rederived [0.56, 0.35, 0.41, 0.27, 0.36, 0.22]
  max |diff| 0.0000 <= 0.011  -> matched=True
  dev macro-F1 at stored thresholds: 0.6866
```

```
python -m src.evaluate --tfidf results/tfidf_test.json --bert results/bert_test.json --out results/final_test.json
  tfidf {'macro_f1': 0.5521, 'accuracy': 0.8708, 'binary_accuracy_mean': 0.9677, 'mean_roc_auc': 0.9746}
  bert  {'macro_f1': 0.5832, 'accuracy': 0.8686, 'binary_accuracy_mean': 0.9666, 'mean_roc_auc': 0.9845}
  ids identical: True | n: 63928
```

This reproduces both reported methods **without the dataset**, because Method 2
needs only the committed probability array and Method 1's test scores and model
are committed too. The dataset is needed only to retrain Method 1 from scratch.

## Test 2 - notebook, from the same clone

```
python scripts/make_notebook.py --execute
  built notebooks/Group10_NLP.ipynb: 21 cells (9 markdown, 12 code)
  executed in 5.1 s
  code cells 12 | outputs 12 | errors 0
```

The saved notebook in the repository carries the same 12 outputs and execution
counts 1-12, so the output cells visible on GitHub are real.

## Test 3 - full retrain path (needs the data)

```
python -m src.data                     # downloads ~130 MB once, then cleans and splits
python scripts/check_split_alignment.py # dev 15,930 / test 63,928 ids match the frozen arrays
python -m src.tfidf --mode dev          # ~81 s
python -m src.tfidf --mode final        # ~47 s
python -m src.tfidf --mode fit --save artifacts/tfidf_lr.joblib
```

Method 1 is deterministic under the fixed seed: a fresh `--mode fit` reproduced
the committed test probabilities with maximum absolute difference 0.0.

## What this log does not cover

- **Method 2 is not retrained** and cannot be reproduced by training here. Its
  probabilities are the output of a fine-tuning run on 2026-11-26; this log
  verifies only that the committed arrays re-score to the reported numbers.
- No Colab run is recorded, because nothing in this submission requires a GPU.
- The three members must each re-run their own module on their own machine
  before the appendix sign-off; those runs are not recorded here and should be
  added as dated entries in `docs/contributions/<name>.md`.
