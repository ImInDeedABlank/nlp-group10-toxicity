# Error analysis - Saleh Alnabbat: `threat` false negative

**Case:** Case 10 in `results/errors.md`; comment id `a448568aa783a5d7`; position 41187 (0-based) in the frozen test arrays.
**Gold labels:** `toxic`, `threat`, `insult`.
**Method 1 (TF-IDF + LR) predicts:** `toxic`, `obscene`, `insult` (so `threat` is the missed label, and `obscene` is an extra false positive).
**Method 2 (frozen DistilBERT) predicts:** `toxic`, `insult` (so `threat` is the only missed label).
**Error type:** false negative on `threat` for both methods; one extra false positive (`obscene`) for Method 1 only.

**Comment text** (verbatim from `results/errors.md`):

> You're still here? Oh and if someone is arguing a FACT, smack them upside the head and call them an idiot. for

**Probabilities and decisions** (copied from `results/errors.md`; the decision columns apply each method's own dev-tuned thresholds, Method 1 from `results/tfidf_test.json`, Method 2 from `results/bert_test.json`):

| label | gold | BERT p | BERT says | TF-IDF p | TF-IDF says |
|---|---:|---:|---|---:|---|
| `toxic` | 1 | 0.9181 | on | 0.9497 | on |
| `severe_toxic` | 0 | 0.0066 | off | 0.0119 | off |
| `obscene` | 0 | 0.1764 | off | 0.3709 | on |
| `threat` | 1 | 0.0048 | off | 0.0057 | off |
| `insult` | 1 | 0.5662 | on | 0.9040 | on |
| `identity_hate` | 0 | 0.0049 | off | 0.0156 | off |

Relevant thresholds: Method 1 `threat` 0.07 (and `obscene` 0.23); Method 2 `threat` 0.27. The shared dev-tuned threshold grid is 0.05 to 0.95 in steps of 0.01 (reported in Section V-D of the report).

**Why the models failed** (AI-assisted stopgap by Ammar Bunajmah 2026-11-29; Saleh must adopt or rewrite as his own):

The only physical-violence cue in the comment is the idiom "smack them upside the head", and it sits inside a conditional piece of advice ("if someone is arguing a FACT") whose object is the indefinite "someone", so the comment never states that the writer or the addressee will harm a named person. The same clause supplies "call them an idiot", and the `insult` score is 0.5662 against a 0.36 threshold while `threat` is 0.0048 against 0.27, a gap of 0.5614 that shows the model reading the sentence as name-calling rather than as an endorsement of violence; this is the `insult` versus `threat` label overlap deciding the row the wrong way. The `threat` score of 0.0048 is below the lowest value on the shared dev-tuned grid (0.05), so no threshold inside the protocol could have flipped this row: the error is in the probability, not in the operating point. The comment also ends mid-sentence on the word "for" with no closing punctuation, so the clause that would have completed or qualified the advice is not available to either method. Class imbalance makes this the hard case for the rare label: `threat` has only 211 positives in the 63,928 test rows (0.33%), and Method 2's `threat` recall is 0.569, so an indirectly phrased threat that scores 0.0048 is simply not recovered by the head. Method 1 misses `threat` as well (0.0057 against its own 0.07 cut) and additionally fires `obscene` at 0.3709, so the false negative is shared by both methods while the extra false positive belongs to Method 1 alone.

Status: AI-assisted draft completed by Ammar Bunajmah 2026-11-29 - Saleh must confirm every figure and adopt or replace this analysis as his own work before submission.
