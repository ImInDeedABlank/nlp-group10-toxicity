# Slide plan - NLP Group 10 (12 minutes)

**This supersedes the earlier 10-minute draft of this file.** The deck is built
by `slides/build_slides.py`, the spoken script is `slides/speaker_notes.md`, and
the delivered file is `slides/Group10_Slides.pptx` (8 slides, 16:9).

Every slide carries a footer naming who prepared and presents it, so the
"every member must speak" requirement is visible on the slides themselves.

| # | Title | Speaker | Time | Visual |
|---|---|---|---:|---|
| 1 | Multi-label toxicity classification on Jigsaw comments | Saleh Alnabbat | 0:45 | title, group, names, IDs |
| 2 | The problem: six decisions on one comment | Saleh Alnabbat | 1:15 | class imbalance (threat 0.3%) |
| 3 | Data: one canonical split, test sealed | Saleh Alnabbat | 1:30 | 143,364 / 15,930 / 63,928, 32-row overlap disclosure |
| 4 | Two methods, one evaluation protocol | Mahdi Alkhamis | 2:00 | TF-IDF + LR vs frozen DistilBERT |
| 5 | Results on 63,928 identical test rows | Mahdi Alkhamis | 2:00 | `figures/f1_comparison.png` |
| 6 | Rare labels separate the methods | Ammar Bunajmah | 1:45 | `figures/roc_curves.png` |
| 7 | Error analysis: what the models get wrong | Ammar Bunajmah | 1:30 | `figures/confusion_bert.png` + Case 10 and Case 9 |
| 8 | Takeaway and live demo | Ammar Bunajmah | 1:15 | takeaway + live demo inside the 1:15 (~0:30 + ~0:30) |

Totals: Saleh 3:30, Mahdi 4:00, Ammar 4:30 = **12:00**. The live demo is inside
slide 8's 1:15, so it is counted in the 12:00 rather than added after it.

## Numbers allowed on the slides

Everything is read from `results/final_test.json` by the builder, which asserts
the values before writing:

- macro-F1 0.5521 (Method 1) vs 0.5832 (Method 2)
- subset accuracy 0.8708 vs 0.8686
- micro-F1 0.6365 vs 0.6572
- mean ROC-AUC 0.9746 vs 0.9845
- n = 63,928 test rows; thresholds tuned on dev (15,930)
- per-label F1 difference (Method 2 minus Method 1): `identity_hate` +0.086,
  `severe_toxic` +0.067, `obscene` -0.023, `threat` +0.001

## Demo rules (slide 8)

The live demo is part of slide 8's 1:15 — about 0:30 takeaway, then about 0:30
demo — so it stays inside the 12-minute limit. It loads the saved Method 1 model
and labels new comments; empty input prints the friendly message instead of a
traceback. Do not claim BERT inference, retraining, or any test-set call during
the demo - none of those happen. The full script and a "do not claim" list are in
`slides/speaker_notes.md`.
