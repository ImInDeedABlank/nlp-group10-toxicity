# Team Appendix - NLP Group 10

Natural Language Processing - Section 9MA1

| Field | Value |
|---|---|
| Course and section | Natural Language Processing - Section 9MA1 |
| Group number | 10 |
| Project option | Option 4 - Student-Proposed |
| Project title | Multi-Label Toxicity Classification on Jigsaw Wikipedia Talk Comments (Week-7 proposal title: Hate Speech vs Offensive Language Detection) |
| Experimental question recorded in the Week-7 proposal (Section 3; report Section II reports the proposal as approved) | "Which method separates hate speech from merely offensive language more reliably, measured by macro F1 and hate-class recall on the same test set?" |
| Repository | https://github.com/ImInDeedABlank/nlp-group10-toxicity |

**Deviation disclosure.** The submission does not run that experiment. It uses the Jigsaw Wikipedia-talk corpus with six independent labels instead of the Davidson et al. corpus with three classes, and compares TF-IDF + logistic regression with a re-scored fine-tuned DistilBERT instead of TF-IDF against Sentence-BERT. The change is disclosed in report Section II and is not claimed to have been approved in advance.

**Repository record and dated evidence.** The repository was created and first pushed on 2026-11-29; every work date below is 2026-11-29. The twelve pre-PR commits on `main`, all 2026-11-29, are: `379bb83` "chore: repository skeleton, CODEOWNERS and PR template"; `bd47236` "data: canonical Jigsaw pipeline, split and alignment check"; `e5319a9` "method1: TF-IDF + logistic regression baseline"; `f972862` "method2+eval: re-score frozen DistilBERT, identical-row comparison"; `606289c` "notebook: Try-it inference and executed NLP notebook"; `db045a6` "docs: README, data card, report, slides and evidence pack"; `7d6d8b2` "fix: track the frozen Method 2 probabilities and the package marker"; `3f31c91` "docs: fill results tables from the JSONs and correct the row-gap arithmetic"; `53614f9` "slides: 8-slide deck, 12-minute speaker script, refreshed slide plan"; `5e6d00b` "report: 8-page Word and PDF from the print source"; `2f9cf23` "submission: include the report and slide builders in the ZIP"; `b80f120` "submission: include slides/ in the ZIP (builders and plan)". Issues #1-#9 were opened on 2026-11-29 and are still open, so an issue is a task record, not proof of completion. Two member pull requests are merged into `main`, both on 2026-11-29: PR #11 from `feat/data-saleh` (Saleh Alnabbat, @Lal7-91), merge commit `df9b6f2`, adding branch commits `a2c13e0`, `8e722f3` and `c467ddf`; and PR #10 from `feat/tfidf-mahdi` (Mahdi Alkhamis, @Psycodem), merge commit `d67fabb`, adding branch commits `4a6718d`, `67b3287`, `a97cec6` and `bedd1c7`. Each PR has exactly one approval review, from @ImInDeedABlank; the review requested from the other member was not submitted, so the second-member review is still pending. Two AI-assisted stopgap commits by Ammar Bunajmah, both 2026-11-29, complete prose and examples on the members' behalf: `4148bac` (Saleh's examples and error-analysis prose) and `c4e2065` (Mahdi's examples and error-analysis prose); they are disclosed stopgaps, not member writing, and Saleh and Mahdi must adopt or rewrite them. The twelve pre-PR commits were authored by the GitHub account @ImInDeedABlank, so the git history shows one author for that groundwork; the PR branch commits are authored by Saleh and Mahdi respectively; individual ownership is recorded in the commit messages, `SPEC.md` Section 4 and `.github/CODEOWNERS`.

- Reproduction run: the commands in README Section "How to run" are the run of record. The committed outputs carry their own timestamps (UTC, 2026-11-29): `data/stats.json` 18:10:08, `results/tfidf_dev.json` 17:43:19, `results/tfidf_test.json` 15:36:33, `results/bert_test.json` 15:37:47, `results/bert_dev.json` 15:37:49, `results/errors.md` 15:38:03, `results/final_test.json` 15:38:43. The first two files were refreshed by the member re-runs (`data/stats.json` on Saleh's machine in `8e722f3`; `results/tfidf_dev.json` on Mahdi's machine in `67b3287`). The fresh-session reproduction from a clean clone (test results, Method 2 threshold re-derivation, the rebuilt comparison, and the executed notebook) is recorded with its commands and observed output in `docs/RUN_LOG.md`.

## Team Leader

**Name:** Saleh Alnabbat
**Student ID:** 2230002430

### Technical contribution and dated evidence of work

- **Owned module:** data acquisition, cleaning, deduplication and the frozen 90/10 train/dev split; the split-alignment check; the Try-it inference path and notebook.
- **Code and artefacts:** `src/data.py`, `scripts/check_split_alignment.py`, `tests/test_data.py`, `src/inference.py`, `scripts/make_notebook.py`, `tests/test_inference.py`, `notebooks/Group10_NLP.ipynb`, `data/stats.json`.
- **Commits:** `bd47236` "data: canonical Jigsaw pipeline, split and alignment check" and `606289c` "notebook: Try-it inference and executed NLP notebook" (2026-11-29) on `main`; on his PR branch `feat/data-saleh`, merged as PR #11 (`df9b6f2`), he additionally authored `a2c13e0` "fix(data): repo-relative stats paths, correct case note, clearer TLS error", `8e722f3` "data: rebuild stats.json on Saleh's machine" and `c467ddf` "docs(saleh): journal rows for setup, data re-run, src/data.py fixes and fact check" (2026-11-29).
- **Issues:** #1 "Data: download Jigsaw CSVs and record checksums"; #2 "Data: clean, dedupe, stratified 90/10 split"; #3 "Data: assert split ids match the frozen prediction ids"; #4 "Try it: inference API and empty-input handling". Opened 2026-11-29; #1-#4 are assigned to @Lal7-91.
- **Dated run:** `data/stats.json` `generated_at` 2026-11-29T18:10:08+00:00 (`8e722f3`), recording SHA-256 digests, 159,571 / 153,164 / 153,164 raw rows, 277 and 50 duplicate rows removed, and the 143,364 / 15,930 / 63,928 split; the executed notebook was rebuilt by `python scripts/make_notebook.py --execute` (README step 6).
- **Original labelled examples:** `examples/saleh.json` - two examples (a conditional threat labelled `toxic` and `threat`; a direct insult labelled `toxic` and `insult`). **Status: AI-assisted draft completed by Ammar Bunajmah 2026-11-29** - Saleh must adopt or rewrite both examples as his own writing.
- **Error analysis:** `docs/errors/saleh.md` - Case 10 in `results/errors.md` (id `a448568aa783a5d7`): a `threat` false negative on "smack them upside the head", an indirect threat inside a conditional that both methods miss, with an extra Method 1 `obscene` false positive. **Status: AI-assisted stopgap by Ammar Bunajmah 2026-11-29**; the facts are checked against the case data, and Saleh must adopt or rewrite the analysis in his own words.

### Skills learned and how I helped the team

Building a reproducible corpus pipeline: URL and IP normalisation, within-file deduplication, a stratified split, and machine-checkable statistics written to JSON rather than reported by hand. Learning that the split is the contract for everything else, because `scripts/check_split_alignment.py` proves that the dev and test ids equal the frozen Method 2 arrays element-for-element. Packaging the user-facing prediction path, including the empty-input message, in a notebook generated by a committed script and executed before submission.
As the named team leader he delivered the frozen splits and the alignment check that the other two modules read, and the executed notebook prepared for the live demonstration.

## Team Member 2

**Name:** Mahdi Alkhamis
**Student ID:** 2230006859

### Technical contribution and dated evidence of work

- **Owned module:** Method 1 - word 1-2 TF-IDF features with a one-vs-rest logistic regression, selection of `C` on dev, per-label threshold tuning on dev, and the single scoring pass on test.
- **Code and artefacts:** `src/tfidf.py`, `tests/test_tfidf.py`, `results/tfidf_dev.json`, `results/tfidf_test.json`, `results/predictions/tfidf_test.npz`, `artifacts/tfidf_lr.joblib`.
- **Commits:** `e5319a9` "method1: TF-IDF + logistic regression baseline" (2026-11-29) on `main`; on his PR branch `feat/tfidf-mahdi`, merged as PR #10 (`d67fabb`), he additionally authored `4a6718d` "fix(method1): drop deprecated n_jobs, rebuild final/fit from the dev config, derive notes", `67b3287` "results(method1): re-run --mode dev on Mahdi's machine", `a97cec6` "docs(mahdi): journal rows for setup, Method 1 fixes, dev re-run and checks" and `bedd1c7` "docs(mahdi): record PR #10 in the journal and the evidence map" (2026-11-29).
- **Issues:** #5 "Method 1: TF-IDF word 1-2 + logistic regression"; #6 "Method 1: choose C on dev, single-shot test score"; #7 "Method 1: one error analysis case". Opened 2026-11-29; each issue body records Mahdi Alkhamis as owner.
- **Dated run:** `results/tfidf_dev.json` `created_at` 2026-11-29T17:43:19+00:00 (`67b3287`; fit on train, `C` selected from {0.5, 1, 2, 4}, thresholds tuned on dev); `results/tfidf_test.json` 2026-11-29T15:36:33+00:00 (test scored once with those thresholds). Test macro-F1 0.5521 and subset accuracy 0.8708 are the values in `results/final_test.json`.
- **Original labelled examples:** `examples/mahdi.json` - two examples (a sarcastic "genius" put-down labelled `toxic` and `insult`; a hostile wish labelled `toxic`). **Status: AI-assisted draft completed by Ammar Bunajmah 2026-11-29** - Mahdi must adopt or rewrite both examples as his own writing.
- **Error analysis:** `docs/errors/mahdi.md` - Case 8 in `results/errors.md` (id `4b2d854905b75ddf`): a row of ten "I hope ..." death wishes where Method 1 false-positives `threat` (0.5448 against its 0.07 threshold) and `insult` (0.3295 against 0.20), while Method 2 fires only `threat`. **Status: AI-assisted stopgap by Ammar Bunajmah 2026-11-29**; the facts are checked against the case data, and Mahdi must adopt or rewrite the analysis in his own words.

### Skills learned and how I helped the team

Sparse text classification with word n-gram TF-IDF, `min_df`, sublinear term frequency and a one-vs-rest logistic regression giving one binary decision per label. Separating model selection from final scoring: `C` is chosen on dev by macro-F1, thresholds are tuned on dev only, and test is scored exactly once, with the chosen configuration written to JSON. Persisting the fitted pipeline as a joblib bundle that carries its own thresholds, so the inference module and the notebook use the exact model that produced the test scores.
He supplied the Method 1 result files that the report and the head-to-head comparison read, and the saved model behind the Try-it `Predictor`.

## Team Member 3

**Name:** Ammar Bunajmah
**Student ID:** 2230006622

### Technical contribution and dated evidence of work

- **Owned module:** Method 2 re-scoring from frozen arrays (no training), the evaluation and head-to-head comparison, the figures, and the error-analysis export.
- **Code and artefacts:** `src/bert_frozen.py`, `src/evaluate.py`, `scripts/error_analysis.py`, `scripts/make_figures.py`, `tests/test_metrics.py`, `results/bert_dev.json`, `results/bert_test.json`, `results/final_test.json`, `results/errors.md`, and the four PNGs in `figures/`.
- **Commits:** `f972862` "method2+eval: re-score frozen DistilBERT, identical-row comparison" and `7d6d8b2` "fix: track the frozen Method 2 probabilities and the package marker" (2026-11-29), plus the two AI-assisted stopgap commits `4148bac` (Saleh's examples and error-analysis prose) and `c4e2065` (Mahdi's examples and error-analysis prose) (2026-11-29).
- **Review and merge record:** @ImInDeedABlank approved and merged PR #11 (`feat/data-saleh`, merge commit `df9b6f2`) and PR #10 (`feat/tfidf-mahdi`, merge commit `d67fabb`) on 2026-11-29; the review requested from the other member on each PR was not submitted.
- **Issues:** #8 "Method 2: re-score frozen DistilBERT and verify thresholds"; #9 "Evaluation: side-by-side comparison, figures, error cases". Opened 2026-11-29 and assigned to @ImInDeedABlank.
- **Dated run:** `results/bert_test.json` `created_at` 2026-11-29T15:37:47+00:00 and `results/bert_dev.json` 2026-11-29T15:37:49+00:00; thresholds re-derived from `dev_probs` match the stored thresholds with maximum absolute difference 0.0 (tolerance 0.011 per `SPEC.md` Section 3); `results/errors.md` 2026-11-29T15:38:03+00:00; `results/final_test.json` 2026-11-29T15:38:43+00:00. Method 2 was **not** trained for this submission: the model was trained 2026-11-26 in the earlier ARTI502 project, as recorded in `results/reference/bert_run_2026-11-26.json`.
- **Original labelled examples:** `examples/ammar.json` - two examples (a build-idiom comment with no labels; a group-directed hostile comment labelled `toxic` and `identity_hate`). **Status: AI-assisted draft completed for Ammar Bunajmah 2026-11-29** (AI use disclosed in README Section "AI assistance"); Ammar must rewrite or adopt both examples as his own writing.
- **Error analysis:** `docs/errors/ammar.md` - Case 9 in `results/errors.md` (id `cfa08645911b219b`): a Method 2 `threat` false positive at 0.7509 against its 0.27 threshold on "kill you off my Screen Name", where Method 1 keeps `threat` off at 0.0557 against 0.07. **Status: AI-assisted stopgap completed by Ammar Bunajmah 2026-11-29**; the facts are checked against the case data, and Ammar must rewrite or adopt the analysis in his own words per the README AI rule.

### Skills learned and how I helped the team

Re-scoring a pretrained model without training: loading saved probabilities, re-deriving per-label thresholds from dev, asserting that they match the stored ones within a fixed tolerance, and scoring test once. Designing an auditable comparison: recomputing both methods' metrics from the probability arrays with one shared metrics module and refusing to write `results/final_test.json` unless the two methods cover identical test ids and row counts. Turning predictions into evidence (figures and a deterministic error-case export) while leaving the explanations of individual errors to the named authors.
He produced `results/final_test.json`, the single source for every headline number in report Section VI, plus the figures and the error-case export; committing the frozen probability arrays (`7d6d8b2`) is what lets Method 2 be reproduced from a fresh clone.

## Shared work (all three members)

| Work | Members involved | Artefact and evidence |
|---|---|---|
| Evaluation and head-to-head comparison | Ammar owns `src/evaluate.py` and `results/final_test.json`; all three use the numbers | `results/final_test.json` records `ids_identical: true`, `same_n: true` and `gold_identical: true`; it is written only after the two methods' test ids match |
| Branch, pull request and review record | Saleh owns `feat/data-saleh` (PR #11); Mahdi owns `feat/tfidf-mahdi` (PR #10); Ammar reviews and merges | PR #11 merge commit `df9b6f2` and PR #10 merge commit `d67fabb`, both 2026-11-29, each with exactly one approval review from @ImInDeedABlank; the second-member review requested on each PR was not submitted - **Status: merged; second-member reviews pending.** |
| Original labelled examples (two per member) | Saleh, Mahdi, Ammar | `examples/saleh.json`, `examples/mahdi.json` and `examples/ammar.json` each hold two AI-assisted stopgap examples drafted by Ammar Bunajmah on 2026-11-29, and each file records that the named member must adopt or rewrite them - **Status: AI-assisted stopgap; member adoption pending.** |
| Report, sections I-VII | all three | `report/report.md`, rendered as `report/Group10_Report.docx` and `report/Group10_Report.pdf`; Section II records the deviation and every result number is copied from `results/final_test.json`; section-by-section ownership is not yet recorded in `docs/contributions/*.md` - **Status: pending member confirmation.** |
| Slides (8 slides; every member is assigned a speaking part) | all three; per-slide speakers in the outline (Saleh 3, Mahdi 2, Ammar 3) | `slides/outline.md`, `slides/Group10_Slides.pptx`, `slides/speaker_notes.md` |
| Planned live demo (Try-it notebook) | Saleh owns `src/inference.py` and the notebook; all three are assigned a speaking part | `notebooks/Group10_NLP.ipynb`, `src/inference.py`, README Section "How to run" step 6; the demo speaking order is not yet recorded - **Status: pending member confirmation.** |
| Error analysis (one case per member) | Saleh, Mahdi, Ammar | `docs/errors/README.md` lists the selected cases; `docs/errors/saleh.md`, `docs/errors/mahdi.md` and `docs/errors/ammar.md` hold AI-assisted stopgap analyses written by Ammar Bunajmah on 2026-11-29, each recording that its named member must adopt or rewrite it - **Status: AI-assisted stopgap; member adoption pending.** |

## AI-use disclosure

Parts of the repository scaffold, code and documentation were drafted with an AI coding assistant (DeepSeek Harness), as disclosed in README Section "AI assistance" and in every commit message ("Drafted with AI assistance (disclosed in README)"). Result numbers are computed by the committed code from the probability arrays, not typed in by hand (README Section "Results"; report Section V-E). The group's stated rule is that each member verifies and can explain the module they present, and that the two original labelled examples and the written error explanations are each member's own writing. That rule is not yet met in the repository: the examples and error analyses now exist, but as AI-assisted stopgaps written by Ammar Bunajmah on 2026-11-29 (commits `4148bac` and `c4e2065`), and `examples/saleh.json`, `examples/mahdi.json`, `examples/ammar.json` and the three `docs/errors/*.md` files all record that their named member must adopt or rewrite them. README Section "AI assistance" now carries Ammar Bunajmah's review statement dated 2026-11-29 for the two merged pull requests; the per-member review statements for Saleh Alnabbat and Mahdi Alkhamis are still pending. **Status: AI-assisted stopgaps disclosed; member adoption and two member review statements pending.**

## Sign-off

By submitting, each member confirms that the contributions above are accurate. Ammar Bunajmah has signed his row below as of 2026-11-29; the rows for Saleh Alnabbat and Mahdi Alkhamis remain honest placeholders, not claims that those members reviewed or approved the text.

| Name | Student ID | Status | Signature and date |
|---|---|---|---|
| Saleh Alnabbat | 2230002430 | Status: pending member confirmation | pending |
| Mahdi Alkhamis | 2230006859 | Status: pending member confirmation | pending |
| Ammar Bunajmah | 2230006622 | Status: signed by Ammar Bunajmah 2026-11-29 (AI-assisted completion disclosed) | Ammar Bunajmah, 2026-11-29 |

Compiled 2026-11-29 from the artefacts listed above; updated 2026-11-29 after PR #10 and PR #11 were merged. Every claim in this appendix points to a path in the repository, a commit subject and SHA, an issue number, or a dated field in a committed JSON.
