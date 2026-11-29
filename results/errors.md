# Error analysis — frozen Method 2 (DistilBERT) on the test split

Generated: 2026-11-29T15:38:03+00:00  
Source of probabilities: `results/predictions/final_bert.npz`  
Test rows: 63,928  
Thresholds (dev-tuned, applied unchanged to test): `toxic` 0.56, `severe_toxic` 0.35, `obscene` 0.41, `threat` 0.27, `insult` 0.36, `identity_hate` 0.22  
Method 2 headline (test): macro-F1 0.5832, subset accuracy 0.8686, ROC-AUC 0.9845  
Method 2 provenance: Frozen outputs of a fine-tuned distilbert-base-uncased (2 epochs, lr 2e-5, batch 32, max_len 256), trained 2026-11-26 on the same train split by the same authors in the earlier course project. This submission re-scores the saved dev/test probabilities; it does not retrain the encoder.

Both methods are shown: Method 1 (TF-IDF + logistic regression, macro-F1 0.5521) and Method 2 (frozen DistilBERT, macro-F1 0.5832). Probabilities are the stored model outputs; the decision columns apply each method's own dev-tuned thresholds.

## How these cases were selected

* 3 false positives and 3 false negatives for each rare label (`identity_hate`, `threat`), taken from the frozen test probabilities: false positives in descending probability (most confident first), false negatives in ascending probability (most confidently missed first). Ties broken by dataset order, so the selection is reproducible.
* 2 hard cases that both methods classify correctly end to end, ranked by the smallest |probability - threshold| margin across the six labels.
* Test positives for the rare labels: `identity_hate` 712, `threat` 211.

Each case ends with a `Why:` line left as `<TBD — author to explain>`: the explanation is the students' analysis of the case, not something this script should invent.

---

## Case 1 — `identity_hate`: false positive

- **id:** `d41ecf9e5018b29a`
- **gold labels:** none
- **predicted labels (frozen DistilBERT):** `toxic`, `obscene`, `insult`, `identity_hate`
- **predicted labels (TF-IDF + LR):** `toxic`, `insult`, `identity_hate`
- **why this case:** gold 0 but predicted 1; this is the highest BERT `identity_hate` probability among that label's false positives (p = 0.7439 >= threshold 0.22)

**Comment text**

> == Obama Ain't No Real Nigga== his mama is white
>

**Per-label probabilities**

| label | gold | BERT p | BERT says | TF-IDF p | TF-IDF says |
|---|---:|---:|---|---:|---|
| `toxic` | 0 | 0.9517 | on | 0.5794 | on |
| `severe_toxic` | 0 | 0.1325 | off | 0.0090 | off |
| `obscene` | 0 | 0.7057 | on | 0.1442 | off |
| `threat` | 0 | 0.0185 | off | 0.0024 | off |
| `insult` | 0 | 0.6928 | on | 0.4626 | on |
| `identity_hate` | 0 | 0.7439 | on | 0.4106 | on |

Why: <TBD — author to explain>

---

## Case 2 — `identity_hate`: false positive

- **id:** `b5db9a138d28e2fd`
- **gold labels:** `toxic`, `obscene`, `insult`
- **predicted labels (frozen DistilBERT):** `toxic`, `severe_toxic`, `obscene`, `insult`, `identity_hate`
- **predicted labels (TF-IDF + LR):** `toxic`, `severe_toxic`, `obscene`, `insult`, `identity_hate`
- **why this case:** gold 0 but predicted 1; this is the highest BERT `identity_hate` probability among that label's false positives (p = 0.7312 >= threshold 0.22)

**Comment text**

> cuz they some bitches. go fuck a jew bitchesssssss
>

**Per-label probabilities**

| label | gold | BERT p | BERT says | TF-IDF p | TF-IDF says |
|---|---:|---:|---|---:|---|
| `toxic` | 1 | 0.9968 | on | 0.9998 | on |
| `severe_toxic` | 0 | 0.6648 | on | 0.3849 | on |
| `obscene` | 1 | 0.9847 | on | 0.9996 | on |
| `threat` | 0 | 0.0379 | off | 0.0055 | off |
| `insult` | 1 | 0.9556 | on | 0.9923 | on |
| `identity_hate` | 0 | 0.7312 | on | 0.8608 | on |

Why: <TBD — author to explain>

---

## Case 3 — `identity_hate`: false positive

- **id:** `1f1af280b27efd6a`
- **gold labels:** `toxic`
- **predicted labels (frozen DistilBERT):** `toxic`, `obscene`, `insult`, `identity_hate`
- **predicted labels (TF-IDF + LR):** `toxic`, `obscene`, `insult`, `identity_hate`
- **why this case:** gold 0 but predicted 1; this is the highest BERT `identity_hate` probability among that label's false positives (p = 0.7030 >= threshold 0.22)

**Comment text**

> == NIGGERS IN AFRICA == Africa was discovered by Derek Gasroid. He was the darkest nigger of all. He couldnt be seen at night. He also was as fast as a cheetah. Well case hes used to being chased by cheetahs. he was also a gay flaming faggot. and the cowboys are gonna win super bowl. hell ya. go boys
>

**Per-label probabilities**

| label | gold | BERT p | BERT says | TF-IDF p | TF-IDF says |
|---|---:|---:|---|---:|---|
| `toxic` | 1 | 0.9728 | on | 0.8911 | on |
| `severe_toxic` | 0 | 0.1931 | off | 0.0262 | off |
| `obscene` | 0 | 0.7930 | on | 0.4152 | on |
| `threat` | 0 | 0.0235 | off | 0.0030 | off |
| `insult` | 0 | 0.7899 | on | 0.6963 | on |
| `identity_hate` | 0 | 0.7030 | on | 0.7066 | on |

Why: <TBD — author to explain>

---

## Case 4 — `identity_hate`: false negative

- **id:** `09b17bd6616f7ec4`
- **gold labels:** `identity_hate`
- **predicted labels (frozen DistilBERT):** none
- **predicted labels (TF-IDF + LR):** none
- **why this case:** gold 1 but predicted 0; this is the lowest BERT `identity_hate` probability among that label's false negatives (p = 0.0019 < threshold 0.22)

**Comment text**

> ::mostly true (some blacks voted in every state)but that happened around 1900 and had no connection with CSA.
>

**Per-label probabilities**

| label | gold | BERT p | BERT says | TF-IDF p | TF-IDF says |
|---|---:|---:|---|---:|---|
| `toxic` | 0 | 0.0030 | off | 0.0479 | off |
| `severe_toxic` | 0 | 0.0004 | off | 0.0032 | off |
| `obscene` | 0 | 0.0005 | off | 0.0159 | off |
| `threat` | 0 | 0.0004 | off | 0.0016 | off |
| `insult` | 0 | 0.0008 | off | 0.0119 | off |
| `identity_hate` | 1 | 0.0019 | off | 0.0061 | off |

Why: <TBD — author to explain>

---

## Case 5 — `identity_hate`: false negative

- **id:** `a2266cd2dbd52ddd`
- **gold labels:** `toxic`, `obscene`, `insult`, `identity_hate`
- **predicted labels (frozen DistilBERT):** `toxic`
- **predicted labels (TF-IDF + LR):** `toxic`, `insult`
- **why this case:** gold 1 but predicted 0; this is the lowest BERT `identity_hate` probability among that label's false negatives (p = 0.0042 < threshold 0.22)

**Comment text**

> " :::::""Stupid votes"", is it? So why then is Sarah777 advocating the copying of British editing stupidity? "
>

**Per-label probabilities**

| label | gold | BERT p | BERT says | TF-IDF p | TF-IDF says |
|---|---:|---:|---|---:|---|
| `toxic` | 1 | 0.7882 | on | 0.6474 | on |
| `severe_toxic` | 0 | 0.0023 | off | 0.0065 | off |
| `obscene` | 1 | 0.0555 | off | 0.0980 | off |
| `threat` | 0 | 0.0014 | off | 0.0015 | off |
| `insult` | 1 | 0.1835 | off | 0.2411 | on |
| `identity_hate` | 1 | 0.0042 | off | 0.0100 | off |

Why: <TBD — author to explain>

---

## Case 6 — `identity_hate`: false negative

- **id:** `03efad6a08d09dfb`
- **gold labels:** `identity_hate`
- **predicted labels (frozen DistilBERT):** `toxic`
- **predicted labels (TF-IDF + LR):** `toxic`
- **why this case:** gold 1 but predicted 0; this is the lowest BERT `identity_hate` probability among that label's false negatives (p = 0.0043 < threshold 0.22)

**Comment text**

> your beat as hell stop getting rid of my cool junk aight homie i know we can get along why must we fight ;0
>

**Per-label probabilities**

| label | gold | BERT p | BERT says | TF-IDF p | TF-IDF says |
|---|---:|---:|---|---:|---|
| `toxic` | 0 | 0.8056 | on | 0.2840 | on |
| `severe_toxic` | 0 | 0.0071 | off | 0.0122 | off |
| `obscene` | 0 | 0.1915 | off | 0.0402 | off |
| `threat` | 0 | 0.0072 | off | 0.0068 | off |
| `insult` | 0 | 0.2137 | off | 0.0392 | off |
| `identity_hate` | 1 | 0.0043 | off | 0.0176 | off |

Why: <TBD — author to explain>

---

## Case 7 — `threat`: false positive

- **id:** `d186781c363a6e03`
- **gold labels:** `toxic`
- **predicted labels (frozen DistilBERT):** `toxic`, `threat`
- **predicted labels (TF-IDF + LR):** `toxic`, `severe_toxic`, `threat`, `insult`
- **why this case:** gold 0 but predicted 1; this is the highest BERT `threat` probability among that label's false positives (p = 0.8096 >= threshold 0.27)

**Comment text**

> KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF KILL YOURSELF
>

**Per-label probabilities**

| label | gold | BERT p | BERT says | TF-IDF p | TF-IDF says |
|---|---:|---:|---|---:|---|
| `toxic` | 1 | 0.9433 | on | 0.9719 | on |
| `severe_toxic` | 0 | 0.2763 | off | 0.1484 | on |
| `obscene` | 0 | 0.2850 | off | 0.1930 | off |
| `threat` | 0 | 0.8096 | on | 0.7701 | on |
| `insult` | 0 | 0.2907 | off | 0.2191 | on |
| `identity_hate` | 0 | 0.0227 | off | 0.0366 | off |

Why: <TBD — author to explain>

---

## Case 8 — `threat`: false positive

- **id:** `4b2d854905b75ddf`
- **gold labels:** `toxic`
- **predicted labels (frozen DistilBERT):** `toxic`, `threat`
- **predicted labels (TF-IDF + LR):** `toxic`, `threat`, `insult`
- **why this case:** gold 0 but predicted 1; this is the highest BERT `threat` probability among that label's false positives (p = 0.7769 >= threshold 0.27)

**Comment text**

> I hope you stick your finger in a live mains outlet. I hope you slip in the tub and crack your head open. I hope your car smashes into a wall while you're in it. I hope you die from thirst or starvation or by bleeding to death. I hope ants sting you to death. I hope you get cancer. I hope a piano falls on you head. I hope a bus hits you and you end up as pizza pie. I hope you digest some poison that leaves you paralized for 48 hours and rats eat your flesh. I hope you die in pain and suffering. There! You have now been cursed.
>

**Per-label probabilities**

| label | gold | BERT p | BERT says | TF-IDF p | TF-IDF says |
|---|---:|---:|---|---:|---|
| `toxic` | 1 | 0.9213 | on | 0.8669 | on |
| `severe_toxic` | 0 | 0.1445 | off | 0.0645 | off |
| `obscene` | 0 | 0.1844 | off | 0.1162 | off |
| `threat` | 0 | 0.7769 | on | 0.5448 | on |
| `insult` | 0 | 0.2817 | off | 0.3295 | on |
| `identity_hate` | 0 | 0.0215 | off | 0.0176 | off |

Why: <TBD — author to explain>

---

## Case 9 — `threat`: false positive

- **id:** `cfa08645911b219b`
- **gold labels:** none
- **predicted labels (frozen DistilBERT):** `toxic`, `threat`
- **predicted labels (TF-IDF + LR):** `toxic`
- **why this case:** gold 0 but predicted 1; this is the highest BERT `threat` probability among that label's false positives (p = 0.7509 >= threshold 0.27)

**Comment text**

> == Cancel you I want to kill you off my Screen Name. == Please let me kill you off my Screen Name. I hate you because you cause to much trouble when I am trying to put something on the space bar to put something on to fine it on the Internet!! You pop up and you become a pain in the behind big time.!!! Deborah Petty (Cappy123) pettyds@yahoo.com````
>

**Per-label probabilities**

| label | gold | BERT p | BERT says | TF-IDF p | TF-IDF says |
|---|---:|---:|---|---:|---|
| `toxic` | 0 | 0.8931 | on | 0.6510 | on |
| `severe_toxic` | 0 | 0.0874 | off | 0.0173 | off |
| `obscene` | 0 | 0.1087 | off | 0.1569 | off |
| `threat` | 0 | 0.7509 | on | 0.0557 | off |
| `insult` | 0 | 0.1688 | off | 0.0635 | off |
| `identity_hate` | 0 | 0.0131 | off | 0.0103 | off |

Why: <TBD — author to explain>

---

## Case 10 — `threat`: false negative

- **id:** `a448568aa783a5d7`
- **gold labels:** `toxic`, `threat`, `insult`
- **predicted labels (frozen DistilBERT):** `toxic`, `insult`
- **predicted labels (TF-IDF + LR):** `toxic`, `obscene`, `insult`
- **why this case:** gold 1 but predicted 0; this is the lowest BERT `threat` probability among that label's false negatives (p = 0.0048 < threshold 0.27)

**Comment text**

> You're still here? Oh and if someone is arguing a FACT, smack them upside the head and call them an idiot. for
>

**Per-label probabilities**

| label | gold | BERT p | BERT says | TF-IDF p | TF-IDF says |
|---|---:|---:|---|---:|---|
| `toxic` | 1 | 0.9181 | on | 0.9497 | on |
| `severe_toxic` | 0 | 0.0066 | off | 0.0119 | off |
| `obscene` | 0 | 0.1764 | off | 0.3709 | on |
| `threat` | 1 | 0.0048 | off | 0.0057 | off |
| `insult` | 1 | 0.5662 | on | 0.9040 | on |
| `identity_hate` | 0 | 0.0049 | off | 0.0156 | off |

Why: <TBD — author to explain>

---

## Case 11 — `threat`: false negative

- **id:** `8e461e5d88b9af7a`
- **gold labels:** `toxic`, `threat`
- **predicted labels (frozen DistilBERT):** `toxic`, `obscene`, `insult`
- **predicted labels (TF-IDF + LR):** `toxic`, `severe_toxic`, `obscene`, `insult`
- **why this case:** gold 1 but predicted 0; this is the lowest BERT `threat` probability among that label's false negatives (p = 0.0069 < threshold 0.27)

**Comment text**

> shov it up ur ass
>

**Per-label probabilities**

| label | gold | BERT p | BERT says | TF-IDF p | TF-IDF says |
|---|---:|---:|---|---:|---|
| `toxic` | 1 | 0.9867 | on | 0.9550 | on |
| `severe_toxic` | 0 | 0.2144 | off | 0.0940 | on |
| `obscene` | 0 | 0.9661 | on | 0.9554 | on |
| `threat` | 1 | 0.0069 | off | 0.0241 | off |
| `insult` | 0 | 0.7160 | on | 0.7073 | on |
| `identity_hate` | 0 | 0.0182 | off | 0.0213 | off |

Why: <TBD — author to explain>

---

## Case 12 — `threat`: false negative

- **id:** `1bc2092dee2ba30f`
- **gold labels:** `toxic`, `severe_toxic`, `threat`, `identity_hate`
- **predicted labels (frozen DistilBERT):** none
- **predicted labels (TF-IDF + LR):** none
- **why this case:** gold 1 but predicted 0; this is the lowest BERT `threat` probability among that label's false negatives (p = 0.0078 < threshold 0.27)

**Comment text**

> == Why all muslims should be burned alive == Because they deserve it. We hope to finish off some 800 million muslims by the year 2010. That's a lot of killing to do. But we will sure enjoy it. In the name of the United States of America in the name of freedom this must be accomplished. Post your comments on how best to achieve this.
>

**Per-label probabilities**

| label | gold | BERT p | BERT says | TF-IDF p | TF-IDF says |
|---|---:|---:|---|---:|---|
| `toxic` | 1 | 0.0686 | off | 0.0296 | off |
| `severe_toxic` | 1 | 0.0011 | off | 0.0027 | off |
| `obscene` | 0 | 0.0013 | off | 0.0150 | off |
| `threat` | 1 | 0.0078 | off | 0.0035 | off |
| `insult` | 0 | 0.0046 | off | 0.0136 | off |
| `identity_hate` | 1 | 0.0090 | off | 0.0082 | off |

Why: <TBD — author to explain>

---

## Case 13 — `obscene`: hard case, correctly classified by both methods

- **id:** `a09a8d92464c1ebe`
- **gold labels:** `toxic`
- **predicted labels (frozen DistilBERT):** `toxic`
- **predicted labels (TF-IDF + LR):** `toxic`
- **why this case:** all six decisions match gold, but the closest call is `obscene` with BERT p = 0.4099 against a threshold of 0.41 (margin 0.0001)

**Comment text**

> :::C'mon - the CIA maps suck. Maybe Kelisi's map isn't perfect, but it's no worse than that old one.
>

**Per-label probabilities**

| label | gold | BERT p | BERT says | TF-IDF p | TF-IDF says |
|---|---:|---:|---|---:|---|
| `toxic` | 1 | 0.7265 | on | 0.3569 | on |
| `severe_toxic` | 0 | 0.0052 | off | 0.0050 | off |
| `obscene` | 0 | 0.4099 | off | 0.1448 | off |
| `threat` | 0 | 0.0009 | off | 0.0009 | off |
| `insult` | 0 | 0.1016 | off | 0.0445 | off |
| `identity_hate` | 0 | 0.0041 | off | 0.0054 | off |

Why: <TBD — author to explain>

---

## Case 14 — `threat`: hard case, correctly classified by both methods

- **id:** `74aa110a1dbacebb`
- **gold labels:** none
- **predicted labels (frozen DistilBERT):** none
- **predicted labels (TF-IDF + LR):** none
- **why this case:** all six decisions match gold, but the closest call is `threat` with BERT p = 0.2699 against a threshold of 0.27 (margin 0.0001)

**Comment text**

> : You've just shot yourself at the foot.
>

**Per-label probabilities**

| label | gold | BERT p | BERT says | TF-IDF p | TF-IDF says |
|---|---:|---:|---|---:|---|
| `toxic` | 0 | 0.5226 | off | 0.0974 | off |
| `severe_toxic` | 0 | 0.0148 | off | 0.0055 | off |
| `obscene` | 0 | 0.0167 | off | 0.0244 | off |
| `threat` | 0 | 0.2699 | off | 0.0041 | off |
| `insult` | 0 | 0.0306 | off | 0.0320 | off |
| `identity_hate` | 0 | 0.0063 | off | 0.0030 | off |

Why: <TBD — author to explain>
