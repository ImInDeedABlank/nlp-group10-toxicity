# Multi-Label Toxicity Classification on Jigsaw Wikipedia Talk Comments

**Natural Language Processing (NLP) course project** | Academic year 2026-2027, first semester | **Section 9MA1** | **Group 10**

This repository compares two methods for multi-label toxicity classification on
the Jigsaw Wikipedia-talk corpus, where each comment is labelled independently on
`toxic`, `severe_toxic`, `obscene`, `threat`, `insult` and `identity_hate`. Both
methods are scored on the same frozen test rows with thresholds tuned on dev,
using macro-F1 and two readings of accuracy: strict subset accuracy and mean
per-label binary accuracy.

## Group

| Member | Student ID | GitHub | Module ownership |
|---|---|---|---|
| Saleh Alnabbat | 2230002430 | [@Lal7-91](https://github.com/Lal7-91) | data pipeline, splits, Try-it notebook |
| Mahdi Alkhamis | 2230006859 | [@Psycodem](https://github.com/Psycodem) | Method 1: TF-IDF + logistic regression |
| Ammar Bunajmah | 2230006622 | [@ImInDeedABlank](https://github.com/ImInDeedABlank) | Method 2: pretrained language model, evaluation and comparison |

Repository: <https://github.com/ImInDeedABlank/nlp-group10-toxicity>

## Data and splits

Source: the official Kaggle Jigsaw Toxic Comment Classification Challenge CSVs
(2018), obtained from the Hugging Face mirror
`thesofakillers/jigsaw-toxic-comment-classification-challenge` at revision
`main`. Full source URLs, SHA-256 digests, cleaning rules and label statistics
are in [`docs/DATA.md`](docs/DATA.md) and [`data/stats.json`](data/stats.json).

| Split | Rows | How it was made |
|---|---:|---|
| train | 143,364 | 90% of the cleaned official training file |
| dev | 15,930 | 10%, stratified on `any_toxic`, seed 42 |
| test | 63,928 | official test rows whose labels are not `-1` |

The split is canonical and must not be changed. The dev and test ids match
`results/predictions/final_bert.npz` element-for-element and in order; verify
with `python scripts/check_split_alignment.py`. The final frames contain no
duplicate cleaned texts within a split and none between train and dev; the
official test split does contain 30 texts that also appear in train and 2 that
also appear in dev (32 rows out of 63,928), a property of the official Kaggle
split kept deliberately for comparability. Raw and processed data are
git-ignored and are not redistributed.

## Methods

**Method 1 - TF-IDF + logistic regression (CPU).** A sparse TF-IDF
representation with one logistic-regression model per label. It is fitted on
train, tuned on dev, refitted on train with the chosen configuration, and scored
on test once. The fitted configuration and the dev-tuned thresholds are written
to `results/tfidf_dev.json` and `results/tfidf_test.json`.

**Method 2 - fine-tuned DistilBERT, re-scored from frozen probabilities
(CPU).** A `distilbert-base-uncased` model with six output logits, fine-tuned in
an earlier Deep Learning course project (ARTI502), is **not** trained here. The
saved dev/test probabilities in `results/predictions/final_bert.npz` are loaded,
the dev thresholds are re-derived and checked against the stored thresholds
(tolerance 0.011), and the test metrics are computed. `src/bert_frozen.py`
contains no training call.

> ### Method 2 provenance - not retrained for this submission
>
> **Method 2 was not trained for this submission.** The fine-tuned
> `distilbert-base-uncased` probabilities in
> `results/predictions/final_bert.npz` were produced on **2026-11-26** by the
> same authors in an **earlier Deep Learning course project (ARTI502)** (2 epochs, lr 2e-5, batch 32,
> max_len 256, 63,928 test rows) and are **re-scored** here from the saved
> arrays. No training, fine-tuning or gradient step is performed by this
> repository. The reference run is recorded in
> [`results/reference/bert_run_2026-11-26.json`](results/reference/bert_run_2026-11-26.json).
>
> **The data pipeline is also reused from that earlier Deep Learning course
> project (ARTI502)** and is disclosed in [`docs/DATA.md`](docs/DATA.md) and
> report Section IV. A reader should treat the Method 2 scores as the scores of the
> 2026-11-26 model, not of a model trained during this submission.

## Results

The comparison of record is `results/final_test.json`, written by
`src/evaluate.py` only after it has checked that both methods were scored on the
same number of rows and the same ids. Every number below is copied from that
file; both methods are scored on the same **n = 63,928** test rows, and the dev
split (**n = 15,930**) was used only to tune thresholds.

| Method | Macro-F1 | Accuracy (subset) | Mean binary accuracy | Micro-F1 | Mean ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Method 1: TF-IDF + LR | 0.5521 | 0.8708 | 0.9677 | 0.6365 | 0.9746 |
| Method 2: frozen DistilBERT | **0.5832** | 0.8686 | 0.9666 | **0.6572** | **0.9845** |
| Difference (M1 - M2) | -0.0311 | +0.0022 | +0.0011 | -0.0207 | -0.0100 |

Method 2 wins macro-F1, micro-F1 and ROC-AUC; Method 1 is marginally ahead on
both accuracy readings. The reversal is an operating-point effect: Method 2 fires
more labels per row, which fails whole rows on the clean majority under subset
accuracy. The report (Section VI-B) argues that macro-F1 is the headline here and that
the 0.22-point accuracy edge should be described as a tie.

Subset accuracy is the strict reading of "accuracy" for a multi-label task: a
row counts as correct only if all six decisions are right. Mean per-label binary
accuracy is reported alongside it and is inflated by the clean majority, so the
two must not be conflated. The report explains the metric choice in Section VI-A.

## Repository layout

```
|-- SPEC.md                     binding contract for the parallel workstreams
|-- requirements.txt            pinned environment (no torch/transformers needed)
|-- src/
|   |-- config.py               paths, fixed label order, seed, threshold grid
|   |-- data.py                 download, cleaning, split, stats
|   |-- tfidf.py                Method 1: fit, tune, score, save/load
|   |-- bert_frozen.py          Method 2: load frozen npz, threshold check, score
|   |-- evaluate.py             same-rows comparison -> results/final_test.json
|   |-- inference.py            Try-it Predictor and CLI
|   `-- metrics.py              one metrics implementation for both methods
|-- scripts/
|   |-- check_split_alignment.py
|   |-- make_figures.py
|   |-- make_notebook.py        builds/executes notebooks/Group10_NLP.ipynb
|   `-- error_analysis.py       writes results/errors.md
|-- tests/                      plain assert scripts (no pytest)
|-- notebooks/Group10_NLP.ipynb Try-it notebook
|-- data/                       raw + processed (git-ignored); stats.json committed
|-- results/                    result JSONs, predictions, reference run
|-- figures/                    generated figures
|-- report/report.md            8-page report (numbers filled from results/)
|-- slides/outline.md           8-slide outline, every member speaks
|-- docs/
|   |-- DATA.md                 data card
|   |-- EVIDENCE.md             claim -> artefact map
|   |-- contributions/          dated per-member journals
|   `-- evidence/               filed screenshots and exports
`-- examples/                   two original labelled examples per member
```

## How to run

Run from the repository root in PowerShell. The commands are ordered; later
steps consume files written by earlier ones.

```powershell
# 1. Data: download (cached), clean, split, write data/stats.json
python -m src.data
# proves dev/test ids equal the frozen prediction ids, element-for-element
python scripts/check_split_alignment.py
# split sizes, int8 labels, disjoint ids, duplicate counts, cleaning tokens
python tests/test_data.py

# 2. Method 1: fit on train, tune thresholds on dev, then score test once
python -m src.tfidf --mode dev   --out results/tfidf_dev.json
python -m src.tfidf --mode final --out results/tfidf_test.json

# 3. Method 2: re-score the frozen DistilBERT probabilities (no training)
python -m src.bert_frozen --npz results/predictions/final_bert.npz --out results/bert_test.json

# 4. Comparison on identical test rows; refuses mismatched ids
python -m src.evaluate --tfidf results/tfidf_test.json --bert results/bert_test.json --out results/final_test.json

# 5. Figures and error analysis for the report
python scripts/make_figures.py
python scripts/error_analysis.py

# 6. Try-it notebook: build and execute, outputs saved in the .ipynb
python scripts/make_notebook.py --execute
```

To save the fitted Method 1 model on its own (needed by the inference CLI and by
the notebook):

```powershell
python -m src.tfidf --mode fit --save artifacts/tfidf_lr.joblib
python -m src.inference --text "your comment here"
```

To check the code:

```powershell
python tests/test_data.py
python tests/test_tfidf.py
python tests/test_metrics.py
python tests/test_inference.py
```

The notebook is `notebooks/Group10_NLP.ipynb`; open it in Jupyter after
execution if you want to read the saved outputs, or edit it through
`scripts/make_notebook.py` and rebuild. No GPU, no Colab call and no package
install is required. `torch` and `transformers` are not needed: Method 2 is
scored from frozen probabilities.

## AI assistance

Parts of the repository scaffold, code and documentation were drafted with an AI
coding assistant (DeepSeek Harness). The group is responsible for reviewing every
generated file before submission and for being able to explain the parts they
present.

**Per-member review statements.** Ammar Bunajmah, 2026-11-29: I reviewed and
merged PR #11 (`feat/data-saleh`, merge commit `df9b6f2`) and PR #10
(`feat/tfidf-mahdi`, merge commit `d67fabb`), approving each one, and I am
responsible for the documentation and code I merged. The per-member review
statements for Saleh Alnabbat and Mahdi Alkhamis are still pending.

AI assistance was not used to produce result numbers - those are computed by the
committed code from arrays and written to JSON - and it must not be used to write
the two original labelled examples in `examples/`, which must be each member's
own work. In the current repository those examples, and the prose in
`docs/errors/`, are AI-assisted stopgaps written by Ammar Bunajmah on 2026-11-29
and disclosed as such in each file; all three members must still rewrite or adopt
their own material before submission. All citations in the report point to real,
checkable sources; no reference or result was generated to fill a gap.

## Documentation

- Data card: [`docs/DATA.md`](docs/DATA.md)
- Evidence map: [`docs/EVIDENCE.md`](docs/EVIDENCE.md) and [`docs/evidence/README.md`](docs/evidence/README.md)
- Contribution journals: [`docs/contributions/`](docs/contributions/)
- Report: [`report/report.md`](report/report.md)
- Slides: [`slides/outline.md`](slides/outline.md)
- Binding contract: [`SPEC.md`](SPEC.md)
