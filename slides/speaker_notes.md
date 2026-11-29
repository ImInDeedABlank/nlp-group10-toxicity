# Speaker notes — Group 10, Section 9MA1

**Deck:** `slides/Group10_Slides.pptx` — exactly 8 slides, 16:9 white theme.
**Talk:** multi-label toxicity classification on Jigsaw Wikipedia talk comments.
**Clock:** the eight slide talks below sum to **12:00** exactly, and that total **includes** the live Try-it demo: it is part of slide 8's 1:15 (about 0:30 takeaway + about 0:30 demo).

## 1. Timing plan (sums to 12 minutes, demo included)

| # | Slide | Speaker | Duration | Running total |
|---|---|---|---:|---:|
| 1 | Multi-label toxicity classification on Jigsaw comments | Saleh Alnabbat | 0:45 | 0:45 |
| 2 | The problem: six decisions on one comment | Saleh Alnabbat | 1:15 | 2:00 |
| 3 | Data: one canonical split, test sealed | Saleh Alnabbat | 1:30 | 3:30 |
| 4 | Two methods, one evaluation protocol | Mahdi Alkhamis | 2:00 | 5:30 |
| 5 | Results on 63,928 identical test rows | Mahdi Alkhamis | 2:00 | 7:30 |
| 6 | Rare labels separate the methods | Ammar Bunajmah | 1:45 | 9:15 |
| 7 | Error analysis: what the models get wrong | Ammar Bunajmah | 1:30 | 10:45 |
| 8 | Takeaway and live demo | Ammar Bunajmah | 1:15 | 12:00 |

**Total: 12:00**, which **includes** the live demo inside slide 8 (about 0:30 takeaway + about 0:30 demo, inside that slide's 1:15). Saleh Alnabbat 3:30 · Mahdi Alkhamis 4:00 · Ammar Bunajmah 4:30. Every member speaks.

## 2. Numbers we are allowed to quote

Every performance number below is read at build time from `results/final_test.json`, except the slide-7 error-case probabilities, which are pinned to `results/errors.md`; the data facts are the ones the brief allows and are read from `data/stats.json`, `results/bert_test.json` and `tests/test_data.py`. Nothing is quoted from a terminal log, and no other metric, probability or row count appears in the talk.

| Number | Source |
|---|---|
| macro-F1: 0.5521 (Method 1) / 0.5832 (Method 2) | `results/final_test.json → methods.tfidf_logreg.metrics.macro_f1, methods.bert_frozen.metrics.macro_f1` |
| subset accuracy: 0.8708 (Method 1) / 0.8686 (Method 2) | `results/final_test.json → methods.*.metrics.accuracy` |
| micro-F1: 0.6365 (Method 1) / 0.6572 (Method 2) | `results/final_test.json → methods.*.metrics.micro_f1` |
| mean ROC-AUC: 0.9746 (Method 1) / 0.9845 (Method 2) | `results/final_test.json → methods.*.metrics.mean_roc_auc` |
| per-label F1 changes, Method 2 − Method 1: identity_hate +0.086, severe_toxic +0.067, obscene −0.023, threat +0.001 | `results/final_test.json → methods.*.metrics.per_label.*.f1 (rounded once at 3 dp); cross-checked against per_label_delta` |
| error-case probabilities on slide 7: Case 10 threat 0.0048 (DistilBERT) / 0.0057 (TF-IDF), TF-IDF obscene 0.3709; Case 9 DistilBERT toxic 0.8931 and threat 0.7509, TF-IDF toxic 0.6510 and threat 0.0557 | `results/errors.md → Case 10 and Case 9 per-label probability tables; cross-checked against docs/errors/saleh.md and docs/errors/ammar.md` |
| n = 63,928 test rows | `results/final_test.json → n (and methods.*.metrics.n)` |
| 15,930 dev rows — thresholds tuned on dev | `results/bert_test.json → config.original_run_config.n_dev; data/stats.json → split.dev_rows` |
| 143,364 train rows | `results/bert_test.json → config.original_run_config.n_train; data/stats.json → split.train_rows` |
| threat ≈ 0.3% of comments | `data/stats.json → full_train.per_label.threat.pct (rounds to 0.3% at one decimal)` |
| 32 test texts overlap the training pool (30 train + 2 dev) | `tests/test_data.py → EXPECTED_TEST_OVERLAP; report/report.md §IV-E` |
| 2026-11-26 — date of the original Method 2 run | `results/bert_test.json → config.original_created_at; report/report.md §V-C` |

## 3. Per-slide script

### Slide 1 — Multi-label toxicity classification on Jigsaw comments

**Speaker:** Saleh Alnabbat  ·  **Duration:** 0:45  ·  **Cumulative after this slide:** 0:45

**Key sentence (must be said):** “On exactly the same frozen test rows, with thresholds tuned only on dev, how do TF-IDF + logistic regression and a fine-tuned DistilBERT compare across six independent toxicity labels?”

**Numbers on this slide:** none (title / no numbers)

**Script (spoken):**

> Good morning everyone. We are Group 10 from section 9MA1. I am Saleh Alnabbat, and with me are Mahdi Alkhamis and Ammar Bunajmah. Our project compares two very different ways to flag toxic comments: a classical TF-IDF plus logistic-regression baseline, and a fine-tuned DistilBERT. Our question is simple. On exactly the same frozen test rows, with decision thresholds tuned on a dev split, how do the two methods compare across six independent toxicity labels? In the next twelve minutes we will walk through the data, the protocol, the results and the errors, and then we will run the demo live.

**Cue:** Hold on the title slide; names, IDs and the research question are on screen. Advance when you say “walk through the data”.

### Slide 2 — The problem: six decisions on one comment

**Speaker:** Saleh Alnabbat  ·  **Duration:** 1:15  ·  **Cumulative after this slide:** 2:00

**Key sentence (must be said):** “Macro-F1 is the headline because threat is only about 0.3% of comments, so a model can look accurate overall while ignoring the label that matters most for safety.”

**Numbers on this slide:** threat ≈ 0.3% of comments

**Script (spoken):**

> Why does this matter? Platforms receive far more comments than any human moderation team can read, so the realistic job for a model is triage: decide which comments deserve a human review. That is why we treat toxicity as six independent binary decisions: toxic, severe_toxic, obscene, threat, insult and identity_hate. A comment can carry several labels at once, or none at all. Most comments are clean, which makes a naive model that predicts “fine” for everything look good on accuracy. The distribution is also severely imbalanced: threat is only about 0.3 percent of comments. So a model can be very accurate overall and still be useless on the label that matters most for safety. That is why macro-F1 is our headline metric: it gives every label equal weight, and it makes failures on the rare labels visible instead of hiding them behind the clean majority. Our users are moderators, and for them a missed threat is the expensive error.

**Cue:** Point at the 0.3% card when you say “threat is only about 0.3 percent”.

### Slide 3 — Data: one canonical split, test sealed

**Speaker:** Saleh Alnabbat  ·  **Duration:** 1:30  ·  **Cumulative after this slide:** 3:30

**Key sentence (must be said):** “The test split is sealed — no test label is used for fitting or tuning — and the only cross-split overlap is the disclosed 32 test texts.”

**Numbers on this slide:** 143,364 train rows, 15,930 dev rows, 63,928 test rows, 32 test texts also in train/dev (30 train + 2 dev)

**Script (spoken):**

> The data are the Jigsaw Toxic Comment Classification Challenge: Wikipedia talk-page comments, each labelled on the six targets. We build one canonical split and never touch it again. Cleaning is applied identically to train and test: URLs become a __url__ token, validated IP addresses become __ip__, whitespace is normalised, and exact duplicate texts inside a file are dropped. Handles are deliberately not masked and case is preserved, because the frozen DistilBERT run consumed case-preserving text and both methods must see the same input. The result is 143,364 training rows, 15,930 dev rows and 63,928 test rows. The dev split is stratified on any-toxic with seed 42, and the test split is sealed: no test label is used for fitting or for tuning. One honest disclosure: 32 test texts also appear in the training pool, 30 in train and 2 in dev. We keep the official split for comparability, and our tests assert those exact counts. At this scale the overlap cannot overturn the comparison, but it does mean the test score is not a perfectly clean estimate of generalisation.

**Cue:** Point at the split table for the three row counts, then at the disclosure bullet.

### Slide 4 — Two methods, one evaluation protocol

**Speaker:** Mahdi Alkhamis  ·  **Duration:** 2:00  ·  **Cumulative after this slide:** 5:30

**Key sentence (must be said):** “Method 2 was not retrained for this submission: we only re-score the frozen 2026-11-26 probabilities on CPU.”

**Numbers on this slide:** 15,930 dev rows (thresholds tuned on dev), 2026-11-26 (Method 2 original run date)

**Script (spoken):**

> Now the two methods. Method 1 is deliberately simple and cheap. We turn each comment into TF-IDF features over one- and two-word n-grams, and fit one logistic regression per label. It runs on a CPU, it is reproducible, and every decision can be traced back to n-grams, which is exactly what we want from a baseline. Method 2 is contextual: a distilbert-base-uncased encoder with six logits through one shared output head, so all six decisions share one representation of the whole comment. Both methods use the same per-label threshold grid, tuned once on the 15,930-row dev split to maximise per-label F1, then frozen for the test run. And here is the sentence you should remember from this slide: Method 2 was not retrained for this submission. The fine-tuned DistilBERT probabilities date from the twenty-sixth of November and come from the same authors' earlier Deep Learning course project. What we do here is re-score those frozen arrays on a CPU. There is no Trainer, no model dot train, no gradient step and no GPU code in this repository. So the comparison is between two saved systems under one protocol, not an architecture ablation. That is still a valid comparison because both were scored on the same rows with the same metric code, but we will not claim that a newly trained transformer would show the same gap.

**Cue:** Point at the dark “NOT RETRAINED” card when you say the key sentence; slow down for that line.

### Slide 5 — Results on 63,928 identical test rows

**Speaker:** Mahdi Alkhamis  ·  **Duration:** 2:00  ·  **Cumulative after this slide:** 7:30

**Key sentence (must be said):** “Method 2 wins macro-F1, micro-F1 and ROC-AUC, while Method 1 wins subset accuracy — so the ranking depends on which error you care about.”

**Numbers on this slide:** macro-F1 0.5521 vs 0.5832, subset accuracy 0.8708 vs 0.8686, micro-F1 0.6365 vs 0.6572, mean ROC-AUC 0.9746 vs 0.9845, n = 63,928 test rows

**Script (spoken):**

> Here is the headline. Both methods are scored on exactly the same 63,928 test rows, and the test labels were touched once, for this single scoring pass. On macro-F1, Method 2 is ahead: 0.5832 against 0.5521. It also leads on micro-F1, 0.6572 against 0.6365, and on mean ROC-AUC, 0.9845 against 0.9746. So the ranking survives both the choice of F1 aggregation and the removal of thresholding for ROC-AUC. Subset accuracy points the other way, by a small margin: Method 1 is right on 87.08 percent of rows and Method 2 on 86.86 percent. The reason is the operating point, not the representation. Method 2 fires more labels per row; on a clean comment, one extra false positive fails the whole row under subset accuracy, while under the per-label reading it costs only one of six decisions. So which method is better depends on which error is expensive. If missing a rare toxicity is the dangerous error, macro-F1 is the right headline and Method 2 wins it. If a false alarm on an acceptable comment is the dangerous error, Method 1's small accuracy edge should be called a tie rather than a win, because we do not report confidence intervals. The chart on the right shows the per-label F1 picture behind these aggregates.

**Cue:** Read the macro-F1 row first; point at the figure when you say “per-label F1 picture”.

### Slide 6 — Rare labels separate the methods

**Speaker:** Ammar Bunajmah  ·  **Duration:** 1:45  ·  **Cumulative after this slide:** 9:15

**Key sentence (must be said):** “Method 2 gains most where positives are rarest — identity_hate +0.086 and severe_toxic +0.067 — while Method 1 keeps a small precision-driven edge on obscene.”

**Numbers on this slide:** identity_hate F1 Δ +0.086, severe_toxic F1 Δ +0.067, obscene F1 Δ −0.023, threat F1 Δ +0.001

**Script (spoken):**

> Macro-F1 hides a lot, so let us open it up. The overall gap is not spread evenly across the six labels. Method 2 gains most where positives are rarest. On identity_hate it gains 0.086 F1, and almost all of that is recall: Method 1 misses far more identity_hate positives than Method 2 does. On severe_toxic it gains 0.067 F1, again the rare-positive label where the lexical baseline has the least evidence per class. Method 1 keeps one label: obscene, by 0.023 F1, and that gain is driven by precision. That makes sense, because profanity is largely a lexical phenomenon. The bag-of-words model fires on the word, while the transformer also sees the word being quoted or discussed, so it produces more false positives. threat is a near-tie at 0.001, and it is the weakest label for both methods: indirect phrasing means neither representation resolves it. The ROC curves on the right make the same point without any threshold: ranking quality is better for Method 2 on most labels, and the two curves are closest on obscene and threat.

**Cue:** Point at the delta table, then at the ROC curves when you say “without any threshold”.

### Slide 7 — Error analysis: what the models get wrong

**Speaker:** Ammar Bunajmah  ·  **Duration:** 1:30  ·  **Cumulative after this slide:** 10:45

**Key sentence (must be said):** “Both cases are threat errors: an indirect threat that both methods miss, and a figurative “kill” that Method 2 over-reads — the same label failing in opposite directions.”

**Numbers on this slide:** Case 10: threat 0.0048 BERT / 0.0057 TF-IDF; TF-IDF obscene 0.3709, Case 9: BERT toxic 0.8931, threat 0.7509; TF-IDF toxic 0.6510, threat 0.0557

**Script (spoken):**

> Numbers only get us so far, so here are two real test cases from our error export, both on threat, the rarest label. Case 10 is a shared false negative. The comment is generic advice: if someone is arguing a fact, smack them upside the head and call them an idiot. The gold labels are toxic, threat and insult. Both methods miss threat: DistilBERT puts it at 0.0048 and TF-IDF at 0.0057, far below either method's threat threshold, so this is a representation failure, not a tuning mistake. TF-IDF also fires obscene at 0.3709, an extra false positive. The violence is an idiom inside a conditional, so both models read the row as name-calling rather than as an endorsement of violence. Case 9 is a Method 2 false positive. The comment says I want to kill you off my Screen Name. The gold label set is empty: the anger is aimed at a pop-up that interferes with the space bar, not at a person. DistilBERT fires toxic at 0.8931 and threat at 0.7509, well above its threat threshold. TF-IDF also fires toxic at 0.6510 but keeps threat off at 0.0557. So the same label fails in opposite directions: the baseline under-reads an indirect threat, while the transformer over-reads a figurative kill. That is also why we do not claim the rare-label scores are stable; a handful of decisions can move them.

**Cue:** Point at Case 10 first, then Case 9; the confusion grid on the right is Method 2's.

### Slide 8 — Takeaway and live demo

**Speaker:** Ammar Bunajmah  ·  **Duration:** 1:15  ·  **Cumulative after this slide:** 12:00

**Key sentence (must be said):** “Under one frozen protocol, DistilBERT is the better system on macro-F1 and on the rare labels, while TF-IDF is slightly ahead on subset accuracy and far cheaper — and the demo is a saved Method 1 model, not a retrained one.”

**Numbers on this slide:** macro-F1 0.5832 vs 0.5521, subset accuracy 0.8708 vs 0.8686, identity_hate +0.086, severe_toxic +0.067 F1, 32-row test overlap

**Script (spoken):**

> To conclude. Under one frozen split and one scoring protocol, the fine-tuned DistilBERT is the better system on macro-F1, 0.5832 against 0.5521, and it gains most on the rare labels that moderators care about: identity_hate plus 0.086 and severe_toxic plus 0.067. The TF-IDF baseline is slightly ahead on subset accuracy, 0.8708 against 0.8686, and it is far cheaper to run, so the honest reading is that the ranking depends on which error you care about. We are explicit about the limits: Method 2 is re-scored, not retrained; 32 test texts overlap the training pool; labels are noisy; and this is one split with no confidence intervals. Finally, the live demo is the last part of this slide's one minute fifteen: Saleh will open the Try-it section of the notebook, which loads our saved TF-IDF model and classifies new comments live. If you type nothing, it shows a friendly message instead of a traceback. Thank you, and we are happy to take questions.

**Cue:** Spend about 0:30 on the takeaway, then hand over: “Saleh will drive the demo.” The demo runs about 0:30 and is inside this slide's 1:15. Do not describe BERT inference — the demo is Method 1 only.

## 4. The live demo (inside slide 8 — counted in the 12 minutes)

**When:** slide 8, “Takeaway and live demo”, 1:15 in total: about 0:30 of takeaway from Ammar, then about 0:30 of live demo driven by Saleh. The demo is part of the 12:00, not an extra slot after it.

**Who:** Saleh Alnabbat, who built the Try-it section.

**What actually happens:**

- Open `notebooks/Group10_NLP.ipynb`, section 6, **Try it**.
- The cell loads the saved Method 1 artifact `artifacts/tfidf_lr.joblib` with `src.inference.Predictor`. The artifact already contains the fitted TF-IDF vectoriser, the logistic-regression weights and the six dev-tuned thresholds; the notebook does not retrain anything.
- It classifies three new comments that were never in any split and prints, for each label, the probability and whether that label is on.
- It also demonstrates empty and whitespace-only input: instead of a traceback the notebook shows the friendly message “Type a comment first — the box is empty.”

**Do not claim:** no DistilBERT inference is shown, no model is trained live, and the demo does not call the test set. It is a saved Method 1 model predicting new text.

## 5. Rebuilding this deck

```powershell
& "C:\Users\ammar\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe" slides/build_slides.py
```

The script regenerates `slides/Group10_Slides.pptx` **and** this file from `results/final_test.json` and the other committed result files, and fails loudly if a number no longer matches the deck.
