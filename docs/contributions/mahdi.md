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
| <fill> | <fill> | <fill> | <fill> |
| <fill> | <fill> | <fill> | <fill> |
| <fill> | <fill> | <fill> | <fill> |
| <fill> | <fill> | <fill> | <fill> |
| <fill> | <fill> | <fill> | <fill> |
| <fill> | <fill> | <fill> | <fill> |
| <fill> | <fill> | <fill> | <fill> |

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

`<<TBD: two examples and their labels - Mahdi>>`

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
`results/tfidf_dev.json` (`config` block), not retyped from memory:

`<<TBD: from results/tfidf_dev.json>>`
