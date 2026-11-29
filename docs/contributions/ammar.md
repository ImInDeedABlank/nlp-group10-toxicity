# Contribution journal - Ammar Bunajmah

| Field | Value |
|---|---|
| Student ID | 2230006622 |
| GitHub | [@ImInDeedABlank](https://github.com/ImInDeedABlank) |
| Role | Method 2 (frozen pretrained language model), evaluation and comparison |
| Journal started | 2026-11-29 |

## Owned paths (SPEC Section 4 and `.github/CODEOWNERS`)

| Path | Workstream |
|---|---|
| `src/bert_frozen.py` | loads `results/predictions/final_bert.npz`, re-derives thresholds, scores - **no training** |
| `src/evaluate.py` | side-by-side comparison on identical test rows |
| `scripts/error_analysis.py` | error analysis export |
| `scripts/make_figures.py` | report/slide figures |
| `tests/test_metrics.py` | metrics and comparison tests |
| `results/bert_test.json` | Method 2 dev threshold check + test metrics |
| `results/final_test.json` | comparison result (headline numbers) |
| `figures/` | figure files assigned by the evaluation workstream |
| `examples/ammar.json` | two original labelled examples |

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
| <fill> | <fill> | <fill> | <fill> |
| <fill> | <fill> | <fill> | <fill> |
| <fill> | <fill> | <fill> | <fill> |
| <fill> | <fill> | <fill> | <fill> |
| <fill> | <fill> | <fill> | <fill> |
| <fill> | <fill> | <fill> | <fill> |
| <fill> | <fill> | <fill> | <fill> |

Prompts for the empty rows (replace with what actually happened, or delete the
row): writing `src/bert_frozen.py`; checking that the re-derived thresholds match
the stored ones within 0.011; writing `src/evaluate.py` and its same-rows
assertion; the single comparison run that writes `results/final_test.json`;
figures; the error analysis; reviewing a teammate's PR.

## Method 2 provenance (must stay attached to every result)

The fine-tuned DistilBERT probabilities were produced on **2026-11-26** in the
authors' earlier Deep Learning course project (ARTI502) and are **re-scored**
here from `results/predictions/final_bert.npz`; Method 2 is **not retrained** for
this submission. Reference run: `distilbert-base-uncased`, 2 epochs, lr 2e-5,
batch 32, max_len 256, trained on the same 143,364-row train split. The full
record is `results/reference/bert_run_2026-11-26.json`.

## Two original labelled examples

File: [`examples/ammar.json`](../../examples/ammar.json)

Write exactly **two** comments yourself - do not copy them from the Jigsaw
dataset, from the internet, or from a language model's output without rewriting
them as your own test cases. For each example, label all six targets
(`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`) with
0/1 and add a one-line justification. The point is to probe the model with cases
you understand, not to add training data. Remove the `_todo` field when the two
examples are in place, and set `created` to the date you wrote them.

`<<TBD: two examples and their labels - Ammar>>`

## Error analysis notes

Contribution to report Section VI-D: comparison-level and Method 2 errors.

- Cases where Method 2 is confident but wrong (calibration vs threshold):
  `<<TBD: example ids>>`.
- Cases where Method 1 and Method 2 disagree, grouped by label: `<<TBD: from
  results/final_test.json / error-analysis export>>`.
- Identity-hate and threat false negatives, including whether the comment was
  short or lacked an explicit slur: `<<TBD>>`.

## Evaluation artefacts to check

`<<TBD: from results/final_test.json - macro-F1, subset accuracy, mean binary
accuracy, micro-F1, mean ROC-AUC, threshold comparison delta>>`
