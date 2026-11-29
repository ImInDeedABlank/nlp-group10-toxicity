# Slide outline - 8 slides

**Group 10 | Section 9MA1 | NLP course project**
Target length: 10 minutes of speaking plus questions (about 70 seconds per
slide). Every member speaks: Saleh 3 slides, Mahdi 2, Ammar 3.

> **Before rehearsal:** every `<<TBD>>` below is a results placeholder. Fill it
> from `results/final_test.json` (and the figure files produced by
> `scripts/make_figures.py`); never read a number from a terminal log. A slide
> that still shows `<<TBD>>` must not be presented.

---

## Slide 1 - Title and the task

**Speaker:** Saleh Alnabbat | **Time:** 1 min

- Multi-label toxicity classification on Jigsaw Wikipedia talk comments: six
  independent labels (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`,
  `identity_hate`), so each comment gets six binary decisions.
- Why it is hard: labels overlap, `threat` and `identity_hate` are rare, and
  context changes whether a word is abusive.
- Two methods, one protocol: TF-IDF + logistic regression vs. a frozen
  fine-tuned DistilBERT, scored on identical test rows with dev-tuned thresholds.

**Uses:** none (title slide).

---

## Slide 2 - One dataset, one canonical split

**Speaker:** Saleh Alnabbat | **Time:** 1.5 min

- 159,571 official training comments; after cleaning 159,294 are split 90/10
  into 143,364 train and 15,930 dev, stratified on `any_toxic` with seed 42.
- 63,928 labelled test comments are sealed: no re-split, no shuffle, no test
  label used for fitting or tuning.
- `scripts/check_split_alignment.py` proves the dev/test ids match the frozen
  Method 2 arrays element-for-element.

**Uses:** Table 2 (split sizes), `docs/DATA.md`.

---

## Slide 3 - Cleaning and leakage control

**Speaker:** Saleh Alnabbat | **Time:** 1.5 min

- URLs and validated IPv4/IPv6 addresses become `__url__` / `__ip__`;
  whitespace is normalised; empty comments and within-file duplicates are
  dropped; handles are **not** masked and case is preserved.
- 277 training and 50 test within-file duplicates removed; the final frames have
  0 duplicate cleaned texts within any split and 0 between train and dev.
- Disclosed limitation: 30 test texts also appear in train and 2 in dev (32 rows
  out of 63,928); the official split is kept for comparability and the exact
  counts are asserted by `tests/test_data.py`.

**Uses:** Table 1 (cleaning attrition), `src/data.py`.

---

## Slide 4 - Method 1: sparse lexical baseline

**Speaker:** Mahdi Alkhamis | **Time:** 1.5 min

- TF-IDF representation with one logistic-regression model per label: cheap,
  CPU-only, and every decision can be traced to n-grams.
- Fitted on train, tuned on dev; the test run refits on train with the chosen
  configuration and scores test exactly once.
- Strength: explicit lexical cues for `obscene` and `insult`. Weakness: no word
  order, negation or quotation, so context-dependent comments are expected to
  fail.

**Uses:** Table 4 (configuration; all cells from `results/tfidf_dev.json`).

---

## Slide 5 - Method 1: dev behaviour and thresholds

**Speaker:** Mahdi Alkhamis | **Time:** 1 min

- Dev macro-F1 at the tuned thresholds: `<<TBD: from results/tfidf_dev.json>>`;
  the per-label thresholds themselves: `<<TBD>>`.
- Largest threshold shift and its label: `<<TBD: from results/tfidf_dev.json>>`;
  say whether it favours recall or precision.
- Subset accuracy `<<TBD>>` and mean binary accuracy `<<TBD>>` on dev; use the
  contrast to explain why the two are not interchangeable.

**Uses:** `results/tfidf_dev.json` (dev metrics and chosen configuration).

---

## Slide 6 - Method 2: frozen DistilBERT, re-scored

**Speaker:** Ammar Bunajmah | **Time:** 1.5 min

- **Not trained for this submission.** The fine-tuned `distilbert-base-uncased`
  probabilities were produced on **2026-11-26** in the authors' earlier Deep
  Learning course project (ARTI502) and are re-scored from
  `results/predictions/final_bert.npz`.
- No `Trainer`, no `model.train()`, no GPU code: `src/bert_frozen.py` loads
  arrays, re-derives the dev thresholds, checks them against the stored values
  within 0.011, and computes metrics.
- Why the disclosure matters: the Method 2 scores describe the 2026-11-26 model,
  not a model trained during this submission; the data pipeline is reused and
  disclosed too.

**Uses:** Table 5 (reference configuration), provenance block in report Section V-C.

---

## Slide 7 - Head-to-head on the same 63,928 test rows

**Speaker:** Ammar Bunajmah | **Time:** 2 min

- Test macro-F1: Method 1 `<<TBD>>` vs. Method 2 `<<TBD>>`; subset accuracy
  `<<TBD>>` vs. `<<TBD>>`; mean binary accuracy `<<TBD>>` vs. `<<TBD>>`.
- The per-label picture is not uniform: `<<TBD: which labels Method 2 wins or
  loses, and by how much; whether rare labels remain the weak point>>`.
- Interpretation guard: this is a comparison of two saved systems, not an
  architecture ablation; Method 2 was not retrained.

**Uses:** Table 9 (headline results), Table 10 (per-label), Figure 1 (per-label
F1), Figure 2 (ROC).

---

## Slide 8 - Errors, limits, conclusion

**Speaker:** Ammar Bunajmah | **Time:** 2 min

- Dominant error categories: `<<TBD: from the error-analysis export>>`; at
  least one redacted example with gold and predicted labels.
- Limits: re-scored Method 2, the 32-row test overlap (30 with train, 2 with
  dev), noisy labels, small dev support for `threat`/`identity_hate`, one split
  and no confidence intervals.
- Takeaway: `<<TBD: one sentence answering RQ1 from results/final_test.json>>`;
  future work is retraining under the current pipeline, calibration, uncertainty
  estimates and a targeted rare-label audit.

**Uses:** Table 11 (error categories), Figure 3 (confusion matrices),
report Section VI-E and Section VII.

---

## Backup slides (not presented unless asked)

- Per-label threshold check for Method 2 (Table 6).
- Metric definitions (Table 7).
- Full evidence map: `docs/EVIDENCE.md`.
