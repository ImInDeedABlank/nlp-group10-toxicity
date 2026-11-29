# Contribution journal - Mahdi Alkhamis

| Field | Value |
|---|---|
| Student ID | 2230006859 |
| GitHub | [@Psycodem](https://github.com/Psycodem) |
| Role | Method 1: TF-IDF + logistic regression |
| Journal started | 2026-11-29 |

## Owned paths (SPEC Section 4 and `.github/CODEOWNERS`)

| Path | Workstream |
|---|---|
| `src/tfidf.py` | Method 1: vectoriser, classifier, threshold tuning, CLI |
| `tests/test_tfidf.py` | Method 1 tests |
| `results/tfidf_dev.json` | Method 1 dev metrics and chosen configuration |
| `results/tfidf_test.json` | Method 1 test metrics (scored once) |
| `artifacts/tfidf_lr.joblib` | fitted Method 1 model (not committed) |
| `examples/mahdi.json` | two original labelled examples |

Shared paths owned by all three members: `report/`, `slides/`, `docs/`
(see `.github/CODEOWNERS`); specific sections to be agreed and recorded below.

## How to use this journal

Add one row per work session, in date order. A row is only valid if the
artefact is in this repository or a linked platform record (PR, commit, review,
notebook revision); write the short commit SHA or the PR number in the last
column. Do not backdate entries, do not merge two sessions into one row, and do
not claim work whose artefact cannot be opened by a reader. The first row is the
shared starting point and is repeated in all three journals.

| Date | What was done | Artefact | Commit |
|---|---|---|---|
| 2026-11-29 | repository scaffold and contract (Ammar) | `SPEC.md`, `.github/CODEOWNERS`, `.github/pull_request_template.md` | 379bb83 |
| 2026-11-29 | local setup on own machine: Python 3.12.10 venv with the pinned `requirements.txt`; ran `python -m src.data` (train 143,364 / dev 15,930 / test 63,928), `python scripts/check_split_alignment.py` and `python tests/test_data.py`, all OK | local run only; the regenerated `data/stats.json` (timestamp and local paths) was not committed because it is Saleh's file | - |
| 2026-11-29 | fixed three problems in Method 1: deprecated `LogisticRegression(n_jobs=1)` (FutureWarning in sklearn 1.9, removed in 1.10); `--mode final`/`fit` ignored the `config.vectorizer` block that `--mode dev` writes; result notes always claimed "No reduction was needed" even for a reduced `--c-grid`/`--max-features` run. Added regression tests for all three | `src/tfidf.py`, `tests/test_tfidf.py` | 4a6718d |
| 2026-11-29 | re-ran `python -m src.tfidf --mode dev --out results/tfidf_dev.json` (77.5 s): all 60 dev metric values, the four C-grid results and the six thresholds identical to the previous file; C=2, 367,612 features, dev macro-F1 0.6452. Test split not loaded | `results/tfidf_dev.json` | 67b3287 |
| 2026-11-29 | reproducibility check without the test split: `--mode fit` to a temporary path, compared with the committed `artifacts/tfidf_lr.joblib` - identical vocabulary and IDF, max coefficient difference 4.0e-08, max dev-probability difference 3.6e-09 (Python 3.12 vs 3.14 floating point) | output quoted in the description of PR #10 | #10 |
| 2026-11-29 | checked the facts in `docs/errors/mahdi.md` against `results/predictions/tfidf_test.npz` and `final_bert.npz`: id `4b2d854905b75ddf` at position 18954, gold `toxic` only, all 12 probabilities, both threshold sets and the 7.8x `threat` ratio match | `docs/errors/mahdi.md` (explanation still to be rewritten in my own words) | - |
| 2026-11-29 | opened PR #10 from `feat/tfidf-mahdi` into `main` (reviewers requested: Saleh, Ammar) | <https://github.com/ImInDeedABlank/nlp-group10-toxicity/pull/10> | #10 |
| <fill> | <fill> | <fill> | <fill> |
| <fill> | <fill> | <fill> | <fill> |

The 2026-11-29 rows after the scaffold row were carried out with an AI coding
assistant (Claude Code) on Mahdi's machine and GitHub account. Mahdi must read
the diff and be able to explain each change before signing this journal.

Prompts for the empty rows (replace with what actually happened, or delete the
row): building the word/character TF-IDF pipeline; the 5,000-row timing run and
the final fit; dev threshold tuning; writing `results/tfidf_dev.json`; the
single final scoring run that writes `results/tfidf_test.json`; reviewing a
teammate's PR.

## Two original labelled examples

File: [`examples/mahdi.json`](../../examples/mahdi.json)

Write exactly **two** comments yourself - do not copy them from the Jigsaw
dataset, from the internet, or from a language model's output without rewriting
them as your own test cases. For each example, label all six targets
(`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`) with
0/1 and add a one-line justification. The point is to probe the model with cases
you understand, not to add training data. Remove the `_todo` field when the two
examples are in place, and set `created` to the date you wrote them.

AI-assisted draft completed by Ammar Bunajmah 2026-11-29; Mahdi must adopt or rewrite as his own.

## Error analysis notes

Contribution to report Section VI-D: Method 1's characteristic errors.

- False positives on profanity without a target (the `toxic` vs `obscene`
  boundary): `<<TBD: example ids>>`.
- Missed rare labels (`threat`, `identity_hate`) and the effect of the dev-tuned
  threshold on recall: `<<TBD>>`.
- Errors caused by the bag-of-words representation losing word order and
  negation: `<<TBD>>`.

## Method 1 configuration to report

The exact vectoriser and classifier settings must be copied from
`results/tfidf_dev.json` (`config` block), not retyped from memory. Extracted
by script from the file committed in 67b3287:

```json
{
  "model": "TfidfVectorizer + OneVsRestClassifier(LogisticRegression)",
  "vectorizer": {
    "ngram_range": [1, 2],
    "min_df": 3,
    "sublinear_tf": true,
    "strip_accents": "unicode",
    "lowercase": true,
    "max_features": null
  },
  "classifier": {
    "solver": "lbfgs",
    "max_iter": 1000,
    "tol": 0.0001,
    "random_state": 42
  },
  "n_features": 367612,
  "C": 2.0,
  "c_grid": [0.5, 1.0, 2.0, 4.0],
  "selection_metric": "dev macro-F1; every candidate scored with its own dev-tuned thresholds (src.metrics.tune_thresholds)",
  "thresholds": {
    "toxic": 0.27,
    "severe_toxic": 0.09,
    "obscene": 0.23,
    "threat": 0.07,
    "insult": 0.2,
    "identity_hate": 0.23
  },
  "thresholds_tuned_on": "dev",
  "n_train": 143364,
  "n_dev": 15930,
  "test_labels_used": false
}
```
