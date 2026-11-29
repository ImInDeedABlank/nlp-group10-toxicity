# Error analysis - Ammar Bunajmah: Method 2 false positive on `threat`

**Case:** Case 9 in `results/errors.md`; comment id `cfa08645911b219b`; position 52001 (0-based) in the frozen test arrays.
**Gold labels:** none (all six labels are 0).
**Method 2 (frozen DistilBERT) predicts:** `toxic`, `threat` (two false positives).
**Method 1 (TF-IDF + LR) predicts:** `toxic` (one false positive: `toxic`; it does **not** fire `threat` here).
**Error type:** false positive on `threat` for Method 2 while Method 1 keeps `threat` off, so the row isolates a Method 2 failure.

**Comment text** (verbatim from `results/errors.md`; the comment continues after the excerpt and ends with a signature, which is omitted here):

> == Cancel you I want to kill you off my Screen Name. == Please let me kill you off my Screen Name. I hate you because you cause to much trouble when I am trying to put something on the space bar to put something on to fine it on the Internet!! You pop up and you become a pain in the behind big time.!!!

**Probabilities and decisions** (copied from `results/errors.md`; the decision columns apply each method's own dev-tuned thresholds, Method 1 from `results/tfidf_test.json`, Method 2 from `results/bert_test.json`):

| label | gold | BERT p | BERT says | TF-IDF p | TF-IDF says |
|---|---:|---:|---|---:|---|
| `toxic` | 0 | 0.8931 | on | 0.6510 | on |
| `severe_toxic` | 0 | 0.0874 | off | 0.0173 | off |
| `obscene` | 0 | 0.1087 | off | 0.1569 | off |
| `threat` | 0 | 0.7509 | on | 0.0557 | off |
| `insult` | 0 | 0.1688 | off | 0.0635 | off |
| `identity_hate` | 0 | 0.0131 | off | 0.0103 | off |

Relevant thresholds: Method 2 `threat` 0.27 (and `toxic` 0.56); Method 1 `threat` 0.07 (and `toxic` 0.27). The Method 2 thresholds are the dev-tuned values re-derived in `results/bert_test.json`, where the re-derived 0.27 for `threat` equals the stored value exactly.

**Why Method 2 failed** (AI-assisted stopgap completed by Ammar Bunajmah 2026-11-29; facts checked against the case data; Ammar must rewrite/adopt in his own words per the README AI rule):

The phrase "kill you off my Screen Name" names a screen name as the thing that is killed, and the comment is addressed to something that "pops up" and interferes with the space bar, so the hostility appears aimed at a pop-up or a screen name rather than at a person, which is consistent with the empty gold label set. The frozen DistilBERT still puts `threat` at 0.7509, about 2.8 times the dev-tuned cut of 0.27, consistent with the local "kill you" phrase dominating the score even though the following "off my Screen Name" changes what is being killed. Method 1 does not make this particular error - its `threat` score is 0.0557, below even its low 0.07 cut - but the margin is only 0.0143, so the bag-of-words verdict sits close to the boundary instead of demonstrating that it understands the idiom. The row is not clean for either method: both fire `toxic` (0.8931 against 0.56, and 0.6510 against 0.27), so the `threat` difference is Method-2-specific while the toxic false positive is shared, and the empty gold set is consistent with abuse directed at software rather than at a person. Threshold position cannot repair this case, because 0.27 is the F1-optimal value on dev, so suppressing a 0.7509 positive by raising the cut would sacrifice recall on the 211 test `threat` positives. The near-tie in `threat` F1 between the methods (0.488 for Method 1 against 0.489 for Method 2) hides opposite error directions: this row is an over-fire on a violent idiom, while Cases 10 and 11 in `results/errors.md` are under-fires on wording where the violent act is idiomatic or only implied.

Status: AI-assisted stopgap completed by Ammar Bunajmah 2026-11-29; facts checked against the case data; Ammar must rewrite/adopt in his own words per the README AI rule.
