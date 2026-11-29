# Contribution journal - Saleh Alnabbat

| Field | Value |
|---|---|
| Student ID | 2230002430 |
| GitHub | [@Lal7-91](https://github.com/Lal7-91) |
| Role | Data pipeline, splits, Try-it notebook |
| Journal started | 2026-11-29 |

## Owned paths (SPEC Section 4 and `.github/CODEOWNERS`)

| Path | Workstream |
|---|---|
| `src/data.py` | data pipeline: download, cleaning, split, stats |
| `src/text.py` | tokenisation / vocabulary helpers (not created: cleaning lives in `src/data.py`, tokenisation in each method) |
| `scripts/check_split_alignment.py` | split-alignment check |
| `tests/test_data.py` | data invariants |
| `src/inference.py` | Try-it predictor |
| `scripts/make_notebook.py` | Try-it notebook builder |
| `tests/test_inference.py` | Try-it tests |
| `notebooks/` | Try-it notebook (CODEOWNERS: @Lal7-91) |
| `examples/saleh.json` | two original labelled examples |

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
| 2026-11-29 | local setup on own machine (macOS): Python 3.14.4 venv with the pinned `requirements.txt`, repository-local git identity, branch `feat/data-saleh` | local setup only | - |
| 2026-11-29 | ran `python -m src.data` from a fresh download. The first attempt failed with `CERTIFICATE_VERIFY_FAILED` (python.org Python on macOS has no CA bundle until "Install Certificates.command" is run); re-ran with `SSL_CERT_FILE=/etc/ssl/cert.pem`. SHA-256 digests, raw rows (159,571 / 153,164 / 153,164), drops (277 / 50) and split (143,364 / 15,930 / 63,928) identical to the committed file; `scripts/check_split_alignment.py` and `tests/test_data.py` OK | `data/stats.json` | 8e722f3 |
| 2026-11-29 | fixed `src/data.py`: `stats.json` recorded the builder's absolute `D:\...` paths (now repo-relative); `lowercase_note` and `clean()` said "BERT needs case" and referred to an LSTM (Method 2 is uncased DistilBERT); the dev-share sanity check ignored `dev_frac`; `LABELS`/paths/seed now come from `src.config`; a TLS failure prints the fix. Added a `tests/test_data.py` check for repo-relative paths. Parquet files byte-identical before and after | `src/data.py`, `tests/test_data.py` | a2c13e0 |
| 2026-11-29 | checked the facts in `docs/errors/saleh.md` against `final_bert.npz`, `tfidf_test.npz`, `test.parquet` and `data/raw/test_labels.csv`: id `a448568aa783a5d7` at position 41187, gold `toxic`+`threat`+`insult`, all 12 probabilities, both threshold sets, the 0.5614 insult-threat gap, 211 `threat` positives (0.33%) and Method 2 `threat` recall 0.569 match. The trailing "for" is in the official `test.csv`, not produced by cleaning | `docs/errors/saleh.md` (explanation still to be rewritten in my own words) | - |
| <fill> | <fill> | <fill> | <fill> |
| <fill> | <fill> | <fill> | <fill> |
| <fill> | <fill> | <fill> | <fill> |

The 2026-11-29 rows after the scaffold row were carried out with an AI coding
assistant (Claude Code) on Saleh's machine and GitHub account. Saleh must read
the diff and be able to explain each change before signing this journal.

Prompts for the empty rows (replace with what actually happened, or delete the
row): writing `src/data.py`; running the download and checking `data/stats.json`;
the 90/10 split and `scripts/check_split_alignment.py`; `src/text.py` and its
checks; the Try-it notebook and its empty-input handling; reviewing a teammate's
PR.

## Two original labelled examples

File: [`examples/saleh.json`](../../examples/saleh.json)

Write exactly **two** comments yourself - do not copy them from the Jigsaw
dataset, from the internet, or from a language model's output without rewriting
them as your own test cases. For each example, label all six targets
(`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`) with
0/1 and add a one-line justification. The point is to probe the model with cases
you understand, not to add training data. Remove the `_todo` field when the two
examples are in place, and set `created` to the date you wrote them.

AI-assisted draft completed by Ammar Bunajmah 2026-11-29; Saleh must adopt or rewrite as his own.

## Error analysis notes

Contribution to report Section VI-D: data-level errors, not model-level ones.

- Ambiguous or sarcastic comments where the six labels do not capture the
  intended meaning: `<<TBD: example ids from results/errors.md>>`.
- The 32 test texts that share cleaned text with the training pool (30 with
  train, 2 with dev; asserted by `tests/test_data.py`): `<<TBD: effect on the
  reported test scores, if any>>`.
- Effect of URL/IP normalisation on false positives: `<<TBD>>`.

## Try-it walkthrough

The notebook demonstrates `src.inference.Predictor` on hand-typed text, including
the empty-input path that must print a friendly message rather than a traceback.
Reviewed at: `<<TBD: notebook path and revision/PR>>`.
