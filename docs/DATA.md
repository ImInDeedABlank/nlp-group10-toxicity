# Data card - Jigsaw toxic comment classification

A short data card describing the data this repository trains and evaluates on.
Every figure below is taken from `data/stats.json` (generated
2026-11-29T18:10:08+00:00) and is reproducible with `python -m src.data`.

> **Provenance.** The acquisition, cleaning and split pipeline described here is
> **reused from the authors' earlier Deep Learning course project (ARTI502)**, the same project that
> produced the frozen Method 2 probabilities on 2026-11-26. It is re-run here to
> produce and verify the frozen parquet files, and the rules are documented in
> full below so the reuse is auditable. The Method 2 model itself is also
> re-scored, not retrained (see `SPEC.md` Section 3 and the README).

## 1. Source

| Field | Value |
|---|---|
| Dataset | Jigsaw Toxic Comment Classification Challenge (Kaggle, 2018) |
| Mirror used | `thesofakillers/jigsaw-toxic-comment-classification-challenge` on the Hugging Face Hub, revision `main` |
| Dataset page | <https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge> |
| File base URL | `https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge/resolve/main` (append `/train.csv`, `/test.csv` or `/test_labels.csv`) |
| Files | `train.csv`, `test.csv`, `test_labels.csv` (the three original competition CSVs, original column names) |
| Size on disk | 68,802,655 + 60,354,593 + 4,976,930 bytes |
| SHA-256 | `train.csv` `bd408461...c429d`, `test.csv` `c2513ce4...86e8`, `test_labels.csv` `2a56dcbe...0f49` (full digests in `data/stats.json`) |

The mirror is used because it needs no Kaggle credentials and preserves the
official semantics of `test_labels.csv`, where a row whose six labels are all
`-1` is unlabelled. Raw files are downloaded once into `data/raw/` and cached.

## 2. Licence and redistribution

- The raw CSVs are **not** redistributed in this repository: `data/raw/` and
  `data/processed/` are listed in `.gitignore`, and only derived aggregate
  statistics (`data/stats.json`) are committed.
- The Kaggle competition rules and the Hugging Face dataset card govern use of
  the data. `<<TBD: state the exact licence/terms confirmed from the Kaggle
  competition rules and the Hugging Face dataset card before submission>>`.
- Comments are public Wikipedia talk-page text, but they may still contain
  personal information. Do not copy raw comments into the report, slides or
  examples; quote only short spans when an error analysis requires it, and
  redact usernames, URLs and IP addresses.

## 3. Raw counts

| File | Rows | What happens |
|---|---:|---|
| `train.csv` | 159,571 | official labelled training data |
| `test.csv` | 153,164 | official test comments (unlabelled in this file) |
| `test_labels.csv` | 153,164 | labels for the test comments; `-1` means unlabelled |
| labelled test rows | 63,978 | rows kept after dropping the 89,186 unlabelled ones |

Raw label counts in the official training file (before cleaning; labels overlap):
`toxic` 15,294 | `severe_toxic` 1,595 | `obscene` 8,449 | `threat` 478 |
`insult` 7,877 | `identity_hate` 1,405; 16,225 comments carry at least one label.
These counts match the proposal's Table 2 exactly (`raw.label_counts_match_table2`
in `data/stats.json`), and the cleaned counts agree within the stated tolerance
(`table2.all_ok = true`).

## 4. Cleaning rules (implemented in `src/data.py`)

Applied identically to the training and test files:

1. `comment_text` NaN values are filled with the empty string and cast to `str`.
2. URLs (`http://...`, `https://...`, `www....`) are replaced by the token
   `__url__` (space-padded).
3. IPv4 addresses are replaced by `__ip__` only when all four octets are valid
   (0-255), so version strings such as `1.2.3.4.5` are not clipped.
4. IPv6 candidates are parsed with Python's `ipaddress.IPv6Address` before being
   replaced by `__ip__`; this keeps clock times such as `12:34:56` and
   `user:pass` text intact.
5. Runs of whitespace are collapsed to one space and the result is stripped.
6. Rows whose cleaned text is empty are dropped.
7. Rows whose cleaned text duplicates an earlier row are dropped, keeping the
   first occurrence. The comparison is case-sensitive on the cleaned text.

Text is **not** lower-cased, because the frozen Method 2 run consumed
case-preserving text (the uncased tokenizer applies its own lower-casing at
tokenisation time) and case can carry emphasis. `raw_text` keeps the original
comment; `text` is the cleaned one.

**Handles are deliberately not masked.** There is no `@handle` rule and no
`__user__` token in `src/data.py`. Masking handles would change the text on which
the frozen Method 2 probabilities were computed, and both methods must see
identical preprocessing, so `@name` mentions survive in `text`. This is verified
by `tests/test_data.py`. Names and usernames therefore remain in the data and are
a reason not to quote raw comments without redaction.

| Split | Rows in | Empty dropped | Duplicate dropped | Rows out |
|---|---:|---:|---:|---:|
| official train | 159,571 | 0 | 277 | 159,294 |
| labelled official test | 63,978 | 0 | 50 | 63,928 |

## 5. Split rule

The cleaned official train file (159,294 rows) is split once into train/dev with
`sklearn.model_selection.train_test_split(test_size=0.10, random_state=42,
stratify=any_toxic)`, where `any_toxic = 1` iff at least one of the six labels is
1. The official test rows are never re-split, shuffled or subsampled.

| Split | Rows | Share of train+dev | Any-toxic | Any-toxic % |
|---|---:|---:|---:|---:|
| train | 143,364 | 90.00% | 14,563 | 10.158 |
| dev | 15,930 | 10.00% | 1,618 | 10.157 |
| test | 63,928 | n/a | 6,241 | 9.763 |

Positive rate per label (%), showing that stratification held:

| Split | toxic | severe_toxic | obscene | threat | insult | identity_hate |
|---|---:|---:|---:|---:|---:|---:|
| train | 9.574 | 0.997 | 5.296 | 0.291 | 4.934 | 0.893 |
| dev | 9.586 | 1.023 | 5.217 | 0.364 | 4.896 | 0.747 |
| test | 9.523 | 0.574 | 5.771 | 0.330 | 5.358 | 1.114 |

The largest train/dev absolute difference is 0.001458 (identity_hate), well below
the 0.005 sanity threshold in `src/data.py`.

## 6. Labels

Fixed order, never reordered: `toxic`, `severe_toxic`, `obscene`, `threat`,
`insult`, `identity_hate`. Each is an independent binary target; a comment may
carry several labels at once. The table gives counts and percentages for the
full training pool (train + dev) and for the test split.

| Label | Full pool count (n=159,294) | Full pool % | Test count (n=63,928) | Test % |
|---|---:|---:|---:|---:|
| toxic | 15,252 | 9.575 | 6,088 | 9.523 |
| severe_toxic | 1,592 | 0.999 | 367 | 0.574 |
| obscene | 8,423 | 5.288 | 3,689 | 5.771 |
| threat | 475 | 0.298 | 211 | 0.330 |
| insult | 7,853 | 4.930 | 3,425 | 5.358 |
| identity_hate | 1,399 | 0.878 | 712 | 1.114 |
| any label | 16,181 | 10.158 | 6,241 | 9.763 |
| no label (clean) | 143,113 | 89.842 | 57,687 | 90.237 |

The label distribution is strongly imbalanced: `threat` and `identity_hate` are
more than an order of magnitude rarer than `toxic`, which is why macro-F1 (every
label weighted equally) and per-label thresholds are used instead of plain
accuracy.

## 7. No-leak statement

- **No test labels are used for fitting or tuning.** Method 1 fits its vectoriser
  and classifier on the train split only; Method 2's encoder was trained on the
  same train split in the original run; both sets of thresholds are tuned on dev;
  the test split is scored once, after the configuration is frozen.
- **No resampling or re-splitting.** The parquet files are canonical. The ids in
  `results/predictions/final_bert.npz` match `data/processed/dev.parquet` and
  `test.parquet` element-for-element and in order; verify with
  `python scripts/check_split_alignment.py`.
- **Cross-split duplicates are disclosed, not claimed away.** Cleaning removes
  duplicate cleaned texts within each source file (277 in train, 50 in test).
  After the split, the final frames contain **0 duplicate cleaned texts within
  train, dev or test, and 0 between train and dev**. They are **not** free of
  cross-split overlap: the official test split contains **30 texts that also
  appear in train and 2 that also appear in dev** (32 rows out of 63,928). This
  is a property of the official Kaggle split, kept deliberately so that the test
  set stays the official one. The overlap is disclosed as a limitation; at this
  scale it cannot overturn the comparison, but it means the test score is not a
  perfectly clean estimate of generalisation. `tests/test_data.py` asserts the
  exact 30/2 counts.

## 8. Rebuild and verify

```powershell
python -m src.data                        # download (cached), clean, split, write stats
python scripts/check_split_alignment.py   # ids align with the frozen Method 2 arrays
python tests/test_data.py                 # data invariants
```

`python -m src.data` rewrites `data/processed/*.parquet` and `data/stats.json`
deterministically from the cached raw CSVs. Do not run it against a different
mirror revision if the goal is to reproduce these numbers.
