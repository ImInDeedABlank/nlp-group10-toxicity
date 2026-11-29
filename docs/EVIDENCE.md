# Evidence map - who can be checked for what

This page answers one question for an assessor: *where can I verify each claim
the group makes?* It is deliberately a map, not a narrative. Every row points to
a file in this repository, a command that reproduces it, or a platform record
that still has to be exported. Empty cells are work to do, not claims.

## 1. Members and accounts

| Member | Student ID | GitHub | Primary workstream |
|---|---|---|---|
| Saleh Alnabbat | 2230002430 | [@Lal7-91](https://github.com/Lal7-91) | data pipeline, splits, Try-it notebook |
| Mahdi Alkhamis | 2230006859 | [@Psycodem](https://github.com/Psycodem) | Method 1: TF-IDF + logistic regression |
| Ammar Bunajmah | 2230006622 | [@ImInDeedABlank](https://github.com/ImInDeedABlank) | Method 2: frozen pretrained LM, evaluation, comparison |

Repository: <https://github.com/ImInDeedABlank/nlp-group10-toxicity>

## 2. Verifiable artefacts per member

| Member | Code / tests | Branch | PR | Examples file | Error analysis |
|---|---|---|---|---|---|
| Saleh | `src/data.py`, `src/text.py`, `scripts/check_split_alignment.py`, `tests/test_data.py`, `src/inference.py`, `scripts/make_notebook.py`, `tests/test_inference.py` | `feat/data-saleh` | [#11](https://github.com/ImInDeedABlank/nlp-group10-toxicity/pull/11) | [`examples/saleh.json`](../examples/saleh.json) | data-level note in [`docs/contributions/saleh.md`](contributions/saleh.md); export `results/errors.md` -> report Section VI-D |
| Mahdi | `src/tfidf.py`, `tests/test_tfidf.py`, `results/tfidf_dev.json`, `results/tfidf_test.json` | `feat/tfidf-mahdi` | [#10](https://github.com/ImInDeedABlank/nlp-group10-toxicity/pull/10) | [`examples/mahdi.json`](../examples/mahdi.json) | Method 1 note in [`docs/contributions/mahdi.md`](contributions/mahdi.md); export `results/errors.md` -> report Section VI-D |
| Ammar | `src/bert_frozen.py`, `src/evaluate.py`, `scripts/error_analysis.py`, `scripts/make_figures.py`, `tests/test_metrics.py`, `results/bert_test.json`, `results/final_test.json` | `main (direct commits)` | — | [`examples/ammar.json`](../examples/ammar.json) | comparison note in [`docs/contributions/ammar.md`](contributions/ammar.md); export `results/errors.md` -> report Section VI-D |

### What to run

| Check | Command | Expected |
|---|---|---|
| Data invariants | `python tests/test_data.py` | prints `OK test_data` |
| Split alignment with frozen Method 2 arrays | `python scripts/check_split_alignment.py` | exits 0, reports matching dev/test ids |
| Method 1 thresholds + dev metrics | `python -m src.tfidf --mode dev --out results/tfidf_dev.json` | writes dev metrics; test labels untouched |
| Method 1 final scoring | `python -m src.tfidf --mode final --out results/tfidf_test.json` | writes test metrics once |
| Method 2 re-scoring (no training) | `python -m src.bert_frozen --npz results/predictions/final_bert.npz --out results/bert_test.json` | writes dev threshold check + test metrics |
| Head-to-head comparison | `python -m src.evaluate --tfidf results/tfidf_test.json --bert results/bert_test.json --out results/final_test.json` | refuses mismatched row ids |
| Method 1 tests | `python tests/test_tfidf.py` | `OK test_tfidf` |
| Metrics/comparison tests | `python tests/test_metrics.py` | `OK test_metrics` |
| Inference tests | `python tests/test_inference.py` | `OK test_inference` |
| Figures | `python scripts/make_figures.py` | writes the figure files assigned in SPEC Section 4 |
| Error analysis | `python scripts/error_analysis.py` | writes `results/errors.md`, cited in report Section VI-D |

### Claims that need a pointer before they go in the report

- "Method 2 was not retrained for this submission": `SPEC.md` Section 3, the `notes`
  field of `results/bert_test.json`, and the absence of any training call in
  `src/bert_frozen.py`. The provenance date (2026-11-26), model, and
  hyper-parameters are in `results/reference/bert_run_2026-11-26.json`.
- "The data pipeline is reused from the earlier Deep Learning course project
  (ARTI502)": the provenance block in `README.md`, `docs/DATA.md` Section 1 and report
  Section IV-A, plus the frozen reference run's `created_at` (2026-11-26) in
  `results/reference/bert_run_2026-11-26.json`. The external earlier-project
  record still has to be filed as platform evidence: `<<date / link>>`.
- Any score: only `results/final_test.json` (and the two method JSONs it is
  built from). Numbers typed by hand from logs are not evidence.
- Any work date: only a journal row backed by a commit, PR, or platform export.

## 3. Platform evidence still to harvest

Fill every `<<date / link>>` cell with the capture date and a link to the filed
export (see [`docs/evidence/README.md`](evidence/README.md)). A row without both
is not evidence yet.

| Platform | What it proves | Owner | Date / link |
|---|---|---|---|
| Colab revision history | notebook edit timeline and run timestamps - **only if Colab was actually used**; the frozen Method 2 reference records a Modal run on an NVIDIA A10 (`modal_mode`, `device`, `gpu` in the JSON), so do not attribute that run to Colab | `<<TBD: member>>` | `<<date / link>>` |
| Google Docs version history | report drafting timeline and which member edited which section; export as PDF with the version history visible | `<<TBD: member>>` | `<<date / link>>` |
| Team chat export | coordination, division of work, decisions taken between meetings; redact phone numbers before filing | `<<TBD: member>>` | `<<date / link>>` |
| PR reviews | review ownership and technical discussion on each merged branch | Ammar | 2026-11-29 — PR #10 and PR #11 (one approval each; second member review pending) |
| GitHub commit history | code timeline per member; the `git log`/blame view is the source of truth | `<<TBD: member>>` | https://github.com/ImInDeedABlank/nlp-group10-toxicity/commits/main — 2026-11-29 |
| Modal run log / checkpoint metadata | provenance of the 2026-11-26 Method 2 run (config, GPU, checkpoint SHA-256) | `<<TBD: member>>` | `<<date / link>>` |

## 4. Filing status

| Evidence group | Filed? | Location |
|---|---|---|
| GitHub PR / review screenshots | no | `<<TBD: docs/evidence/...>>` |
| Test-run console output | no | `<<TBD>>` |
| Report draft version history | no | `<<TBD>>` |
| Chat / meeting record | no | `<<TBD>>` |
| Method 2 provenance (run log, checkpoint hash) | partial: reference JSON committed at `results/reference/bert_run_2026-11-26.json` | `<<TBD: platform export>>` |

Nothing in this table may be marked "yes" until the file exists in
`docs/evidence/` and is named according to the convention in that folder's
README.
