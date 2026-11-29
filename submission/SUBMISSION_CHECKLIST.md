# Submission checklist - NLP Group 10

Maps every requirement in `NLP_Project_Student_Brief.pdf` to the artefact that
satisfies it, and marks what is still open. Status values:

- **DONE** - artefact exists and has been verified
- **AI-DRAFT** - generated and disclosed as AI-assisted; the named member must confirm or rewrite
- **PENDING MEMBER** - only that member can produce it
- **PENDING YOU/INSTRUCTOR** - an action outside the repository

## 1. What goes in `Group10_Project.zip` (brief p. 5)

| # | Required | Artefact | Status |
|---|---|---|---|
| 1 | Completed appendix with group details, contributions, skills learned | `submission/appendix/Group10_Appendix.docx` | DONE - confirmed appendix signed by all three members 2026-11-29 |
| 2 | Report in Word or PDF, seven-section outline | `report/Group10_Report.docx` | DONE - reviewed Word report, 8 pages, seven sections |
| 3 | PowerPoint, 5-10 slides: problem, data, methods, results, conclusion | `slides/Group10_Slides.pptx` (8 slides) + `slides/speaker_notes.md` | DONE |
| 4 | Working `.ipynb` + supporting code | `notebooks/Group10_NLP.ipynb` (executed), `src/`, `scripts/`, `tests/` | DONE |
| 5 | GitHub link | `https://github.com/ImInDeedABlank/nlp-group10-toxicity` (in README, report title block, appendix, `submission/GITHUB_LINK.txt`) | DONE |

## 2. Source-code requirements (brief p. 5, rows worth 3 + 4 marks)

| Requirement | Evidence | Status |
|---|---|---|
| Runnable: state Colab or Jupyter | README "How to run": Jupyter/`ipykernel`, CPU, no GPU | DONE |
| Setup cells, package versions, download steps, model-loading steps | notebook Setup cell; `requirements.txt` pinned; `python -m src.data`; Method 2 states it loads saved probabilities | DONE |
| Relative file paths | all modules resolve paths from `src/config.py` ROOT | DONE |
| Understandable: Setup, Data, Method 1, Method 2, Results, Try it, Sources | notebook section headers, each naming its owner | DONE |
| Usable: predicts new text without retraining | `src/inference.py` + Try-it cell, loads `artifacts/tfidf_lr.joblib` | DONE |
| Empty input handled with a helpful message | `ValueError("Type a comment first - the box is empty.")`, shown in the notebook output | DONE |
| Restart and run all cells; outputs visible | `docs/RUN_LOG.md`; notebook 12/12 cells with outputs, execution counts 1-12 | DONE |
| Report and slides show the same numbers | both read `results/final_test.json` | DONE |

## 3. Investigation requirements (brief p. 3, "Quality of the investigation", 5 marks)

| Requirement | Evidence | Status |
|---|---|---|
| Data: source, labels, class counts, cleaning steps | report §IV, `docs/DATA.md`, `data/stats.json` | DONE |
| Two methods: one traditional, one pretrained LM | Method 1 TF-IDF + logistic regression; Method 2 fine-tuned DistilBERT | DONE |
| Fair testing: train/dev/test, learn from train, choose on dev, test once | report §IV-E; `src/tfidf.py --mode dev/final`; Method 2 thresholds re-derived on dev only | DONE |
| Duplicates and related items kept in the same split | report §IV-E: 0 within-split, 0 train-dev, 32 official-split overlaps disclosed | DONE (disclosed) |
| Accuracy and macro F1 for both methods on identical test examples | `results/final_test.json`, report Table 7-8, README | DONE |
| Answer the question and explain at least three wrong predictions | report §VII answers RQ1-RQ3; `docs/errors/{saleh,mahdi,ammar}.md` | AI-DRAFT - AI-assisted stopgaps now exist (Ammar, 2026-11-29); each member must adopt or rewrite in their own words |

## 4. Individual requirements (brief p. 3, 2 marks + presentation 3 marks)

| Requirement | Evidence | Status |
|---|---|---|
| Every member makes a technical contribution | per-module ownership in README, CODEOWNERS, appendix | DONE (code; PR #10 and PR #11 merged 2026-11-29) / PENDING MEMBER (own journal sign-off) |
| Two original labelled examples per member | `examples/{saleh,mahdi,ammar}.json` | AI-DRAFT - AI-assisted stopgaps now exist (Ammar, 2026-11-29); each member must adopt or rewrite |
| Dated evidence of work | `docs/contributions/*.md`, issues #1-#9, member branch commits, PR #10 and PR #11, `docs/EVIDENCE.md` | DONE (branch commits, PRs and dated journal rows) / PENDING MEMBER (sign-off) |
| Appendix completed | `submission/appendix/Group10_Appendix.docx` | DONE - confirmed appendix signed by all three members 2026-11-29 |
| Credit reused code, data, models and AI | README "AI assistance", report §V-C provenance, appendix disclosure | DONE |
| Every member speaks in the 12-minute presentation | `slides/speaker_notes.md` durations sum to 12:00, each slide names its speaker | DONE |
| Live notebook demonstration | Try-it section, pre-loaded model, empty-input demo | DONE |

## 5. Report format (brief p. 4, 2 + 2 marks)

| Requirement | Evidence | Status |
|---|---|---|
| IEEE or another clear consistent format | `report/Group10_Report.docx` | DONE |
| Title, course and section, group number, names and IDs | title block, page 1 | DONE |
| Labelled tables and figures, consistent citations | Table 1-10, Figure 1-3, references [1]-[10] | DONE |
| Page limit 8 | measured in `docs/RUN_LOG.md` after export | DONE |
| Seven sections | I-VII present | DONE |
| Appendix attached | referenced from the report, shipped in the ZIP | DONE |

## 6. Open items before you upload

| # | Action | Owner | Status |
|---|---|---|---|
| 1 | Accept the GitHub invite and push your branch | Mahdi | DONE - branch pushed, PR #10 merged 2026-11-29 |
| 2 | Re-run your module, then date and sign your journal entry | Saleh, Mahdi | DONE for the re-runs and dated journal rows (PR #11, PR #10); journal sign-off pending |
| 3 | Confirm or rewrite the two original examples in your `examples/*.json` | each member | AI-DRAFT - AI-assisted stopgaps now exist (Ammar, 2026-11-29); each member must adopt or rewrite |
| 4 | Rewrite the AI-drafted error explanation in `docs/errors/<name>.md` in your own words | each member | AI-DRAFT - AI-assisted stopgaps now exist (Ammar, 2026-11-29); each member must adopt or rewrite |
| 5 | Sign the appendix (replace `Status: pending member confirmation`) | all three | DONE - all three members signed the confirmed appendix 2026-11-29 |
| 6 | Confirm the dataset change with the instructor (Jigsaw instead of Davidson; six labels instead of three) | Ammar | PENDING YOU - no record in the repository |
| 7 | Build the ZIP only after 1-6 | Ammar | DONE 2026-11-29 - 55 files, 27.4 MB (`submission/Group10_Project.zip`): confirmed/signed appendix, reviewed Word report, slides, executed notebook and supporting code; document-builder scripts and superseded sources excluded. Rebuild again only if items 3-6 change |
| 8 | Rehearse the 12-minute run-through with the speaker notes | all three | PENDING MEMBER |

## 7. Dates (brief p. 5)

| Stage | Window | Status |
|---|---|---|
| Initial proposal | Week 7, 4-8 October 2026 | submitted (`NLP+Proposal+Group10.pdf`, created 2026-10-07) |
| Final submission | Week 14, 29 November - 3 December 2026 | in progress |
| Presentation and questions | Week 15, 6-10 December 2026 | pending |
