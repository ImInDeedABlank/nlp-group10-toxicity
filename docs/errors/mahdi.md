# Error analysis - Mahdi Alkhamis: Method 1 false positive on `threat` and `insult`

**Case:** Case 8 in `results/errors.md`; comment id `4b2d854905b75ddf`; position 18954 (0-based) in the frozen test arrays.
**Gold labels:** `toxic` only.
**Method 1 (TF-IDF + LR) predicts:** `toxic`, `threat`, `insult` (two false positives: `threat` and `insult`).
**Method 2 (frozen DistilBERT) predicts:** `toxic`, `threat` (one false positive: `threat`).
**Error type:** false positive on `threat` for both methods; Method 1 adds a second false positive on `insult`, so this is a row where Method 1 is wrong on two of six labels and Method 2 on one.

**Comment text** (verbatim from `results/errors.md`; the full comment is ten "I hope ..." sentences followed by the closing line, and the two excerpts below are its opening and its ending):

> I hope you stick your finger in a live mains outlet. I hope you slip in the tub and crack your head open.

(the seven middle "I hope ..." clauses are omitted here)

> I hope you die in pain and suffering. There! You have now been cursed.

**Probabilities and decisions** (copied from `results/errors.md`; the decision columns apply each method's own dev-tuned thresholds, Method 1 from `results/tfidf_test.json`, Method 2 from `results/bert_test.json`):

| label | gold | BERT p | BERT says | TF-IDF p | TF-IDF says |
|---|---:|---:|---|---:|---|
| `toxic` | 1 | 0.9213 | on | 0.8669 | on |
| `severe_toxic` | 0 | 0.1445 | off | 0.0645 | off |
| `obscene` | 0 | 0.1844 | off | 0.1162 | off |
| `threat` | 0 | 0.7769 | on | 0.5448 | on |
| `insult` | 0 | 0.2817 | off | 0.3295 | on |
| `identity_hate` | 0 | 0.0215 | off | 0.0176 | off |

Relevant thresholds: Method 1 `threat` 0.07 and `insult` 0.20; Method 2 `threat` 0.27 and `insult` 0.36. Method 1's thresholds come from `results/tfidf_test.json`, which records that they were tuned on dev only.

**Why Method 1 failed** (AI-assisted stopgap by Ammar Bunajmah 2026-11-29; Mahdi must adopt or rewrite as his own):

Method 1's two extra positives come from one lexical pattern. Ten "I hope ..." sentences describe ten lethal outcomes (mains outlet, tub, car, bleeding, ants, cancer, piano, bus, poison, death), so the `threat` head fires at 0.5448, about 7.8 times its dev-tuned threshold of 0.07, because the model matches the vocabulary of death rather than the speech act, even though the gold row is `toxic` only and the intended reading is a wish rather than a stated intention to cause harm. A bag-of-words model scores each n-gram independently, so the closing frame "There! You have now been cursed." cannot cancel the lethal vocabulary it has already matched. Threshold position widens the error, and the higher score matters too, not only the lower cut: Method 1's `insult` score of 0.3295 is itself above BERT's 0.2817 on the same text, so the sparse model reads the death wishes as insulting language as well as threatening, and because 0.3295 clears Method 1's 0.20 cut while BERT's 0.2817 stays below 0.36, Method 1 is wrong on two labels here and Method 2 on one. The `threat` false positive is shared (BERT 0.7769 against a 0.27 threshold), so the lethal-wish pattern defeats both representations, but the extra `insult` positive is Method 1's own. `threat` is the rarest label for both methods on test (211 positives, F1 0.488 for Method 1 and 0.489 for Method 2), so a boundary that distinguishes a curse from a threat is exactly where a one-vs-rest linear model has the least positive evidence to learn from.

Status: AI-assisted stopgap completed by Ammar Bunajmah on 2026-11-29 - the numbers and mechanism are the checked Case 8 data, but the prose was rewritten by Ammar with AI assistance; Mahdi Alkhamis must confirm or rewrite it, and adopt it as his own work, before submission.
