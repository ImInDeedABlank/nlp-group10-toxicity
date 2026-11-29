# Multi-Label Toxicity Classification on Jigsaw Wikipedia Talk Comments

**Natural Language Processing (NLP) course project - Section 9MA1, Group 10**
Academic year 2026-2027, first semester

| Member | Student ID | Contribution |
|---|---|---|
| Saleh Alnabbat | 2230002430 | data pipeline, splits, Try-it notebook |
| Mahdi Alkhamis | 2230006859 | Method 1: TF-IDF + logistic regression |
| Ammar Bunajmah | 2230006622 | Method 2: pretrained language model, evaluation and comparison |

> **Draft status and length target.** This is the report draft. The target is
> **8 pages** when rendered in the course's IEEE-style format (A4, 11 pt); the
> final page count is `<<TBD: measured after results, figures and appendix are
> inserted>>`. Sections I-IV and the descriptive parts of V are real prose.
> Headline, dev, per-label, threshold and delta tables are filled from
> `results/final_test.json`, `results/tfidf_test.json`, `results/bert_test.json`,
> `results/tfidf_dev.json` and `results/bert_dev.json`; the remaining
> result-dependent text (error analysis and appendix) is marked `<<TBD>>`.
> Dataset figures in Section IV come from `data/stats.json` and are reproducible
> with `python -m src.data`.

## I. Introduction

Online platforms receive far more user-generated text than any human moderation
team can read. Toxicity detection therefore treats moderation as a text
classification problem: given a comment, decide which kinds of abusive content it
contains so that it can be reviewed, down-ranked or removed. The task is difficult
for both linguistic and statistical reasons. Toxicity is often implicit
(sarcasm, dog whistles, reclaimed slurs), it depends on context that a single
comment does not contain, and human annotators disagree about borderline cases.
At the same time, the class distribution is extremely skewed: most comments are
harmless, while the most serious categories are rare.

This project studies the task on the Jigsaw Toxic Comment Classification
Challenge corpus [1], a set of Wikipedia talk-page comments released for the 2018
Kaggle competition. Each comment is labelled on six independent binary targets:
`toxic`, `severe_toxic`, `obscene`, `threat`, `insult` and `identity_hate`. The
labels overlap, so a comment can be `toxic` and `insult` at once, and a comment
can be abusive without being a threat. Following the competition, we treat the
six decisions as independent rather than as a single multi-class problem.

We compare two methods under one evaluation protocol. Method 1 is a sparse
lexical model: TF-IDF features with a logistic-regression classifier per label.
Method 2 is a contextual neural model: a fine-tuned `distilbert-base-uncased`
encoder [6] that produces six probabilities through one shared output head. The
two methods are scored on exactly the same frozen test rows, with per-label
decision thresholds tuned on a held-out dev split, and are compared on macro-F1
and accuracy. Accuracy is reported twice: subset accuracy (a row is correct only
if all six decisions are right) is the strict headline reading, and mean per-label
binary accuracy is reported alongside it so that the strict number is not
mistaken for an average over labels.

**Method 2 is not retrained for this submission.** The fine-tuned DistilBERT
probabilities were produced on **2026-11-26** by the same authors in an earlier
Deep Learning course project (ARTI502) and are re-scored here from the frozen
arrays in `results/predictions/final_bert.npz`. No training, fine-tuning or
gradient step is performed anywhere in this repository; `src/bert_frozen.py`
only loads arrays and computes metrics. The data pipeline is likewise reused
from that earlier Deep Learning course project (ARTI502) and is disclosed in
Section IV. This provenance is repeated in the README and in every Method 2
result file because a reader must not mistake the reported Method 2 scores for
the output of a model trained during this submission.

The contributions of the work are:

1. A reproducible, leakage-controlled data pipeline: one canonical stratified
   train/dev split, a sealed test split, and an alignment check against the
   frozen Method 2 arrays.
2. An open, CPU-only TF-IDF + logistic-regression baseline whose configuration
   and thresholds are written to JSON rather than kept in a notebook.
3. A transparent re-scoring of a previously fine-tuned DistilBERT, with the
   stored thresholds re-derived from dev and compared against the reference run.
4. A common evaluation path that refuses to compare methods scored on different
   rows, and that reports macro-F1 plus both readings of accuracy.
5. An evidence pack that maps each member and each claim to a verifiable file,
   commit or export.

The rest of the report is organised as follows. Section II states the goals and
research questions. Section III positions the work relative to related work.
Section IV describes the data and preprocessing. Section V describes the two
methods, the threshold-tuning protocol and the implementation. Section VI
defines the metrics, reports the results and analyses errors and limitations.
Section VII concludes and lists future work.

## II. Project Goals and Objectives

The goal of the project is to measure, under a single and auditable protocol,
how a sparse lexical classifier and a contextual pretrained language model
compare on six-label toxicity classification, and to explain the difference in
terms of per-label behaviour rather than a single aggregate score.

The project is guided by three research questions:

- **RQ1 - Overall comparison.** On identical test rows with dev-tuned
  thresholds, how do Method 1 and Method 2 compare in macro-F1, subset accuracy,
  mean per-label binary accuracy, micro-F1 and mean ROC-AUC?
- **RQ2 - Thresholding.** Does per-label threshold tuning on dev change the
  ranking of the methods or mainly shift their operating points, and what does
  it cost in subset accuracy?
- **RQ3 - Difficult labels.** Which of the six labels remain difficult for each
  method, and what kinds of errors dominate for the rare categories
  (`threat`, `identity_hate`) compared with the frequent ones (`toxic`,
  `obscene`, `insult`)?

These questions translate into the following objectives:

- **O1.** Build and verify the canonical splits, with no test label used for
  fitting or tuning.
- **O2.** Implement Method 1 as a reproducible CPU pipeline whose fitted
  configuration is recorded in `results/tfidf_dev.json`.
- **O3.** Re-score the frozen Method 2 probabilities without loading a model or
  calling any training routine, and verify that the thresholds re-derived on dev
  agree with the stored thresholds within the tolerance fixed in `SPEC.md`.
- **O4.** Score both methods on the same test rows and produce one comparison
  file, `results/final_test.json`, from which every reported number is copied.
- **O5.** Analyse errors and limitations, and document the evidence trail for
  each member's contribution.

**Scope and non-goals.** The project is limited to English Wikipedia talk-page
comments and to the six Jigsaw labels. It does not attempt a new
state-of-the-art result, a deployment system, a new annotation study, a
multilingual model, or a causal explanation of model behaviour. Method 2 is
re-scored, not retrained, so no claim is made about how a newly trained
transformer would perform under the current pipeline. The comparison is best
read as a carefully controlled benchmark of two existing systems, not as an
architecture ablation.

### Deviation from the approved proposal

The approved Week-7 proposal specified a different submission: the Davidson et
al. corpus, a three-class label space (Hate speech / Offensive / Neither), and
TF-IDF against Sentence-BERT. What is reported here keeps the Jigsaw corpus
rather than switching to Davidson, keeps the six independent Jigsaw labels rather
than collapsing them to three classes, and compares TF-IDF + logistic regression
against a fine-tuned DistilBERT that is not retrained here, only re-scored from
frozen probabilities. The reason was continuity and time: the code, split and
frozen Method 2 probabilities already existed for Jigsaw, and the submission
deadline did not allow a defensible rebuild and retraining on a new corpus. The
six-label formulation is also harder in the respect that matters here, because a
model can look accurate while ignoring `threat` and `identity_hate`, which is
what makes the macro-F1 analysis meaningful. The cost is that the Davidson
dataset is not evaluated and the experimental question is about six Jigsaw labels
rather than the hate-versus-offensive boundary. The change is disclosed here for
the instructor's review and is not claimed to have been approved in advance.

## III. Related Works

**Datasets and the task.** The Jigsaw Toxic Comment Classification Challenge
released 159,571 labelled Wikipedia talk-page comments for six overlapping
targets [1]. The corpus is drawn from the same Wikipedia talk-page domain
studied at scale by Wulczyn et al. [2], who highlighted both the prevalence of
personal attacks and the difficulty of defining them consistently.
Davidson et al. [3] showed on Twitter data that offensive language and hate
speech are related but distinct categories, and that a classifier trained to
detect one can mislabel the other; their error analysis is a useful reminder that
an aggregate toxicity score hides category-specific behaviour. Schmidt and
Wiegand [4] survey hate-speech detection and note the field's dependence on
lexical cues, small and imbalanced datasets, and inconsistent annotation
guidelines. These observations motivate our per-label reporting and our
attention to the `toxic` / `obscene` / `insult` boundaries.

**Sparse lexical models.** Bag-of-words and TF-IDF representations with linear
classifiers remain strong, cheap baselines for text classification. They are
interpretable, train on a CPU in seconds to minutes, and expose exactly which
n-grams drive a decision. Their weakness is equally well known: word order,
negation, quotation and context are lost, and a comment can contain a slur
without being directed at anyone. We include such a baseline deliberately, as a
reference point against which the value of contextual representations can be
judged, and because a sparse model is a realistic option for a moderation team
with limited compute. The implementation uses scikit-learn [8].

**Contextual neural models.** Transformer encoders [7] represent a token in the
context of the whole comment. BERT [5] introduced bidirectional pre-training with
masked language modelling and became the standard starting point for
classification fine-tuning. DistilBERT [6] distils BERT into a smaller student
with roughly half the parameters while retaining most of its accuracy on standard
benchmarks, which makes it attractive for a course project with modest hardware.
Fine-tuning adds a task-specific head; for multi-label classification the head
has one logit per label and the six decisions share the encoder. The main costs
are compute, memory and reduced interpretability, and the main risk on a small
imbalanced corpus is overfitting the frequent labels.

**Multi-label decisions and thresholds.** Multi-label classification differs
from multi-class classification in two ways that matter here. First, the sigmoid
outputs are independent, so the decision threshold is a free parameter per label.
Second, the default 0.5 threshold is rarely optimal under class imbalance: a
lower threshold raises recall for a rare label at the cost of precision. We
therefore tune one threshold per label on the held-out dev split and apply the
same grid to both methods, so that neither method receives a finer search than
the other. Macro-F1 is the primary aggregate because it weights the six labels
equally and therefore exposes failures on rare labels that micro-F1 and accuracy
would hide.

**Positioning.** This report does not attempt to compete on a leaderboard. Its
contribution is methodological: a small, reproducible comparison in which the
data split, the threshold grid and the scoring code are shared, and in which the
provenance of the pretrained model is stated explicitly rather than implied.

## IV. Data Acquisition and Preprocessing

### A. Source

The acquisition, cleaning and split pipeline described in this section is
**reused from the authors' earlier Deep Learning course project (ARTI502)**, the same project that
produced the frozen Method 2 probabilities. It is re-run here to produce and
verify the frozen parquet files; the rules are documented in full so that the
reuse is auditable. The data are the official Kaggle competition CSVs, obtained
from the Hugging Face Hub mirror
`thesofakillers/jigsaw-toxic-comment-classification-challenge` at revision `main`
[1]. The mirror is used because it requires no Kaggle credentials and preserves
the original column names and the official `-1` convention in `test_labels.csv`:
a test row whose six labels are all `-1` is unlabelled. The three files are
downloaded once into `data/raw/`, cached, and identified by SHA-256 in
`data/stats.json`; `train.csv` has 159,571 rows, `test.csv` 153,164 rows and
`test_labels.csv` 153,164 rows. Filtering the unlabelled test rows leaves 63,978
labelled test comments.

The raw data are not redistributed with this repository. `data/raw/` and
`data/processed/` are git-ignored, and only aggregate statistics are committed.
The exact licence and terms of use are `<<TBD: confirm from the Kaggle
competition rules and the Hugging Face dataset card>>`; until they are confirmed,
the data are used only for this course project and no raw comment is reproduced
in the report or slides.

### B. Cleaning

Cleaning is implemented once, in `src/data.py`, and applied identically to the
training and test files:

1. URLs (`http://...`, `https://...`, `www....`) are replaced by the space-padded
   token `__url__`.
2. IPv4 addresses with valid octets (0-255) are replaced by `__ip__`; the
   octet check prevents version-like strings such as `1.2.3.4.5` from being
   partially rewritten.
3. IPv6 candidates are validated with Python's `ipaddress.IPv6Address` before
   replacement, so clock times such as `12:34:56` survive.
4. Runs of whitespace are collapsed to one space and the result is stripped.
5. Rows whose cleaned text is empty are dropped.
6. Rows whose cleaned text duplicates an earlier row are dropped, keeping the
   first occurrence; the comparison is case-sensitive.

Text is deliberately **not** lower-cased, because the frozen DistilBERT run
consumed case-preserving text and because case can carry emphasis in abusive
comments. The original comment is preserved in `raw_text` and the cleaned text in
`text`.

The URL/IP normalisation reduces the chance that a model memorises a particular
link or address, and it removes some personally identifying material. Handles
are **deliberately not masked**: `src/data.py` has no `@handle` rule and no
`__user__` token. Masking them would change the text on which the frozen Method 2
probabilities were computed, and both methods must see identical preprocessing.
Names and usernames therefore remain in the text; that is a reason not to quote
raw comments without redaction. Cleaning removes duplicates within each source
file (277 in train, 50 in test); it does not remove texts that straddle splits.

**Table 1.** Cleaning attrition on the official files.

| Split | Rows in | Empty dropped | Duplicate dropped | Rows out |
|---|---:|---:|---:|---:|
| official train | 159,571 | 0 | 277 | 159,294 |
| labelled official test | 63,978 | 0 | 50 | 63,928 |

### C. Splits

The cleaned official training file is split once into train and dev with
`sklearn.model_selection.train_test_split`, `test_size=0.10`,
`random_state=42` and stratification on `any_toxic`, where `any_toxic` is 1 if
at least one of the six labels is 1. The official test rows are neither
re-split nor subsampled. The resulting sizes are 143,364 train rows, 15,930 dev
rows and 63,928 test rows. The dev share is 10.0004%, and the largest absolute
train/dev difference in any label's positive rate is 0.001458
(`identity_hate`), which passes the 0.005 sanity threshold in `src/data.py`.

The split is canonical: `data/processed/{train,dev,test}.parquet` are frozen,
and `scripts/check_split_alignment.py` verifies that the dev and test ids match
`results/predictions/final_bert.npz` element-for-element and in order. No code
in this repository re-splits, re-shuffles or re-samples the data. This matters
because the two methods must be compared on the same rows, and because a
re-split would silently invalidate the frozen Method 2 probabilities.

**Table 2.** Split sizes and any-toxic prevalence.

| Split | Rows | Share of train+dev | Any-toxic rows | Any-toxic % |
|---|---:|---:|---:|---:|
| train | 143,364 | 90.00% | 14,563 | 10.158 |
| dev | 15,930 | 10.00% | 1,618 | 10.157 |
| test | 63,928 | n/a | 6,241 | 9.763 |

### D. Labels and imbalance

**Table 3.** Per-label counts and prevalence. "Full pool" is train + dev
(n = 159,294); test is n = 63,928. Labels overlap, so the rows are not
exhaustive.

| Label | Full-pool count | Full-pool % | Test count | Test % |
|---|---:|---:|---:|---:|
| toxic | 15,252 | 9.575 | 6,088 | 9.523 |
| severe_toxic | 1,592 | 0.999 | 367 | 0.574 |
| obscene | 8,423 | 5.288 | 3,689 | 5.771 |
| threat | 475 | 0.298 | 211 | 0.330 |
| insult | 7,853 | 4.930 | 3,425 | 5.358 |
| identity_hate | 1,399 | 0.878 | 712 | 1.114 |
| any label | 16,181 | 10.158 | 6,241 | 9.763 |
| no label | 143,113 | 89.842 | 57,687 | 90.237 |

About nine in ten comments carry no label at all, and `threat` is roughly
thirty times rarer than `toxic`. This distribution has two consequences for the
rest of the report. A classifier that predicts "clean" for every row would score
about 90% on mean per-label binary accuracy for most labels, so that number
alone is uninformative; and macro-F1 will be dominated by the rare labels, where
the dev support is small (58 `threat` and 119 `identity_hate` rows in dev) and a
handful of decisions can move the score.

Every figure in this report is generated by `scripts/make_figures.py` from the
committed prediction arrays, so a reader can regenerate it without retraining
anything: **Figure 1** is the per-label F1 comparison, **Figure 2** the per-label
ROC curves, and **Figure 3** the two confusion-matrix grids.

### E. Leakage control and known overlap

No test label is used for fitting or tuning. Method 1 fits its vectoriser and
classifier on the train split only; Method 2's encoder was trained on the same
train split in the original run; both sets of thresholds are tuned on dev; the
test split is scored once, after the configuration is frozen. The dev mode of
Method 1 never reads test labels, and the comparison code refuses to write a
result if the two methods were scored on a different number of rows or different
ids.

The final frames contain **0 duplicate cleaned texts within train, dev or test,
and 0 between train and dev**. They do contain cross-split overlap, and this is
disclosed rather than hidden: the official test split contains **30 texts that
also appear in train and 2 that also appear in dev** (32 rows out of 63,928).
This is a property of the official Kaggle split, kept deliberately so that the
test set stays the official one. At this scale the overlap cannot overturn the
comparison, but it means the test score is not a perfectly clean estimate of
generalisation. `tests/test_data.py` asserts these exact counts.

## V. Model Development and Training

### A. Problem formulation

Let a comment be represented by its cleaned text and let
`y = (y_1, ..., y_6) in {0,1}^6` be its labels in the fixed order
`toxic, severe_toxic, obscene, threat, insult, identity_hate`. A method outputs
probabilities `p = (p_1, ..., p_6) in [0,1]^6`. The decision rule is
`y-hat_j = 1` iff `p_j >= t_j`, with one threshold `t_j` per label. This independence
assumption is a modelling choice, not a claim that the labels are statistically
independent; it matches the competition's scoring and keeps the six decisions
auditable.

For a neural encoder, the natural training objective is binary cross-entropy
applied to the six logits. For the linear baseline, the natural analogue is one
logistic-regression classifier per label. Both produce scores on the same
`[0,1]` scale, which is why a single threshold grid can be applied to both.

### B. Method 1 - TF-IDF + logistic regression

Method 1 represents a comment as a sparse TF-IDF vector and fits one
logistic-regression classifier per label. The representation is intended to
capture lexical evidence: a small number of words and short phrases are highly
predictive of `obscene` and `insult`, and the sparse weights make those cues
inspectable. The model is trained on the 143,364 training rows, tuned on dev, and
then refitted on train with the chosen configuration before the single test
scoring run. The exact feature and optimiser settings are not reproduced here
from memory; they are read from the `config` block of
`results/tfidf_dev.json` and summarised in Table 4.

**Table 4.** Method 1 configuration. All cells are copied from
`results/tfidf_dev.json`; none may be typed by hand.

| Setting | Value |
|---|---|
| Word n-gram range | 1-2 grams |
| Character n-gram range | none (character features were never used) |
| `min_df` / `max_features` | `min_df=3` / no cap - 367,612 features on train |
| Sublinear TF / normalisation | `sublinear_tf=True`, L2 normalisation (scikit-learn default) |
| Classifier | logistic regression, one binary model per label (`OneVsRestClassifier`) |
| Regularisation `C` | 2.0, selected on dev from {0.5, 1, 2, 4} |
| Class weight | none (scikit-learn default) |
| Solver / `max_iter` | `lbfgs` / 1000 |

Method 1 has two practical advantages that are relevant to the comparison. It
runs on a CPU in a time that makes repeated experiments feasible, and its errors
are easy to attribute to specific n-grams. Its corresponding disadvantage is the
bag-of-words assumption: it cannot represent negation, quotation or the
difference between a slur used as an insult and the same word discussed
analytically. We therefore expect its errors to concentrate on comments whose
label depends on context, although the size of that effect is an empirical
question answered in Section VI.

### C. Method 2 - fine-tuned DistilBERT (frozen, re-scored)

Method 2 is a `distilbert-base-uncased` encoder [6] with a six-logit output
head, fine-tuned with a per-label binary objective. The encoder reads up to 256
WordPiece tokens and produces a contextual representation of the whole comment;
the six logits share that representation. The resulting probabilities are stored
in `results/predictions/final_bert.npz` together with the ids, gold labels and
the thresholds chosen in the original run.

> **Provenance disclosure - Method 2 is not trained in this submission.** The
> fine-tuned DistilBERT probabilities were produced on **2026-11-26** by the same
> authors in an **earlier Deep Learning course project (ARTI502)** and are
> **re-scored here from frozen arrays**. No training, fine-tuning, `Trainer`,
> `model.train()` or gradient step occurs in this repository;
> `src/bert_frozen.py` loads arrays and computes metrics. The scores reported in
> Section VI are therefore the scores of the 2026-11-26 model, not of a model
> trained for this submission. The data pipeline is also reused from that
> earlier Deep Learning course project (ARTI502) and is disclosed in Section IV.

The reference run is documented in
`results/reference/bert_run_2026-11-26.json`; its configuration is summarised in
Table 5. The run trained for two epochs, selected the checkpoint at epoch 1, and
used a single NVIDIA A10 in fp32. The re-scoring path does not depend on that
hardware: it runs on a CPU and reads only the saved arrays.

**Table 5.** Method 2 reference configuration, copied from
`results/reference/bert_run_2026-11-26.json`.

| Setting | Value |
|---|---|
| Base checkpoint | `distilbert-base-uncased` |
| Parameters | 66,367,494 |
| Epochs | 2 (checkpoint selected at epoch 1) |
| Learning rate | 2e-5 |
| Batch size | 32 |
| Maximum sequence length | 256 tokens |
| Optimiser | AdamW, weight decay 0.01, gradient clipping 1.0 |
| Precision / hardware | fp32, NVIDIA A10 (reference run) |
| Seed | 42 |
| Training date | 2026-11-26 |
| Train / dev / test rows | 143,364 / 15,930 / 63,928 |

The optimiser is AdamW [10], the decoupled-weight-decay variant of Adam [9].

### D. Threshold tuning and scoring protocol

Both methods use the same per-label threshold grid, `0.05, 0.06, ..., 0.95`.
For each label, the threshold that maximises binary F1 on the dev split is
selected; ties go to the lower threshold, which is the higher-recall operating
point and the safer choice for moderation. Thresholds are tuned once on dev and
then frozen for the test run. The test split is scored once per method, after
the configuration is fixed; no test label influences the threshold or any other
choice.

For Method 2, the thresholds are not simply copied from the reference run. The
re-scoring code re-derives them from `dev_probs` with the shared
`src.metrics.tune_thresholds` function and asserts that the re-derived values
match the stored thresholds within 0.011, the tolerance fixed in `SPEC.md`. The
comparison is written into `results/bert_test.json` and must be reported in
Section VI. This check catches a silent label-order or probability-array mistake
before any test score is quoted.

**Table 6.** Threshold check for Method 2. The last two columns come from the
re-scoring run; the tolerance is 0.011.

| Label | Stored threshold (2026-11-26) | Re-derived threshold | Absolute difference | Within tolerance |
|---|---:|---:|---:|:---:|
| toxic | 0.56 | 0.56 | 0.00 | yes |
| severe_toxic | 0.35 | 0.35 | 0.00 | yes |
| obscene | 0.41 | 0.41 | 0.00 | yes |
| threat | 0.27 | 0.27 | 0.00 | yes |
| insult | 0.36 | 0.36 | 0.00 | yes |
| identity_hate | 0.22 | 0.22 | 0.00 | yes |

### E. Implementation and reproducibility

All code is Python 3.14.3. Method 1 uses scikit-learn 1.9.1, scipy 1.17.1,
pandas 3.0.5 and numpy 2.4.2; the frozen Method 2 re-scoring uses numpy and
scikit-learn only. torch and transformers are not required for this submission,
because no model is loaded. Everything runs on a CPU. Tests are plain
assert-based scripts (`python tests/test_x.py`), not pytest, and print
`OK <name>` on success. The result JSON files record the environment, the
configuration and a free-text `notes` field so that a reader can see what was
actually run. No number in this report is hand-typed: each one is copied from a
committed JSON whose producing command is listed in the README.

Two implementation details protect the comparison. First, both methods are
scored by the same `src.metrics.compute` function, so differences cannot come
from two different definitions of F1 or accuracy. Second, `src/evaluate.py`
asserts that the two method files cover the same `n` and the same ids and
refuses to write `results/final_test.json` otherwise. The comparison file is the
only source for the headline table in Section VI.

## VI. Evaluation and Analysis

### A. Metrics

All metrics are computed on the same frozen test rows (n = 63,928) with the
dev-tuned thresholds. Let `TP_j`, `FP_j`, `FN_j` and `TN_j` be the confusion
counts for label `j`, and let `N` be the number of rows.

**Table 7.** Metric definitions used throughout the report.

| Metric | Definition | Reading |
|---|---|---|
| Macro-F1 | unweighted mean of the six per-label F1 scores | headline; every label counts equally, so rare-label failures are visible |
| Accuracy (subset) | fraction of rows where all six decisions are correct | the strict reading of "accuracy"; a single wrong label fails the row |
| Mean binary accuracy | mean of the six per-label `(TP_j + TN_j) / N` values | per-label average; inflated by the clean majority, reported for contrast only |
| Micro-F1 | F1 from the pooled `TP`, `FP`, `FN` over all labels | weights frequent labels more; useful as a secondary view |
| Mean ROC-AUC | mean of the six per-label ROC-AUC values | threshold-free ranking quality; the official Jigsaw metric |

Subset accuracy is the headline accuracy because it is the only reading under
which a multi-label prediction is wholly right. Mean binary accuracy is
reported next to it so that a high per-label average cannot be presented as if
it were the strict number. Macro-F1 is the headline aggregate because the six
labels are not equally frequent and a model that ignores `threat` and
`identity_hate` can still look good on micro-F1 and accuracy.

### B. Headline results

**Table 8.** Dev-set headline results at the dev-tuned thresholds (n = 15,930),
copied from `results/tfidf_dev.json` and `results/bert_dev.json`. The dev split
was used for threshold tuning and is shown for reference; the test table below
is the comparison of record.

| Method | n | Macro-F1 | Accuracy (subset) | Mean binary accuracy | Micro-F1 | Mean ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Method 1: TF-IDF + LR | 15,930 | 0.6452 | 0.9141 | 0.9810 | 0.7417 | 0.9789 |
| Method 2: frozen DistilBERT | 15,930 | 0.6866 | 0.9262 | 0.9842 | 0.7921 | 0.9912 |
| Difference (M1 - M2) | - | -0.0415 | -0.0121 | -0.0032 | -0.0504 | -0.0123 |

Method 2 leads all five metrics on dev, with a macro-F1 gap of 0.0415, which is
wider than the 0.0311 test gap. The test comparison is therefore not flattered by
tuning on dev; the two methods rank the same way in both splits.

**Table 9.** Test-set headline results on the 63,928 identical rows. Every cell
is copied from `results/final_test.json`; the file is written only after
`src/evaluate.py` has checked that both methods cover the same ids.

| Method | n | Macro-F1 | Accuracy (subset) | Mean binary accuracy | Micro-F1 | Mean ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Method 1: TF-IDF + LR | 63,928 | 0.5521 | 0.8708 | 0.9677 | 0.6365 | 0.9746 |
| Method 2: frozen DistilBERT | 63,928 | 0.5832 | 0.8686 | 0.9666 | 0.6572 | 0.9845 |
| Difference (M1 - M2) | - | -0.0311 | +0.0022 | +0.0011 | -0.0207 | -0.0100 |

Method 2 has the higher macro-F1, 0.5832 against 0.5521 - a gap of 3.1 points. It
also leads on micro-F1 (0.6572 against 0.6365) and on mean ROC-AUC (0.9845
against 0.9746), so the ranking survives both the choice of F1 aggregation and,
for ROC-AUC, the removal of thresholding altogether. The transformer's advantage
is therefore not an artefact of one particular summary statistic.

Subset accuracy points the other way, by a small margin: Method 1 is right on
87.08% of rows and Method 2 on 86.86%, a difference of 141 rows out of 63,928
(0.22 percentage points). Mean binary accuracy agrees with subset accuracy in
direction, favouring Method 1 by 0.11 points. The reason is the operating point
rather than the representation: Method 2 fires more labels per row. On a clean
comment - about 90% of the test set - one extra false positive fails the entire
row under subset accuracy, while it costs only one of six decisions under the
binary reading. Subset accuracy thus rewards the conservative classifier, and
Method 1 is the conservative one.

The two aggregates answer different questions, and the report does not choose
between them silently. If missing a rare toxicity is the expensive error, which
is the moderation argument in Section I, macro-F1 is the right headline and
Method 2 wins it. If a false alarm on an otherwise acceptable comment is the
expensive error, Method 1's 0.22-point edge is small and, with no confidence
interval reported (Section VI-E), should be described as a tie rather than a
win.

### C. Per-label behaviour

**Table 10.** Per-label test results on the same rows. Support is the number of
positives in the test split; P, R and F are precision, recall and F1 at the
dev-tuned threshold.

| Label | Support | M1 precision | M1 recall | M1 F1 | M2 precision | M2 recall | M2 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| toxic | 6,088 | 0.552 | 0.807 | 0.656 | 0.542 | 0.907 | 0.679 |
| severe_toxic | 367 | 0.223 | 0.711 | 0.339 | 0.277 | 0.757 | 0.406 |
| obscene | 3,689 | 0.645 | 0.736 | 0.688 | 0.557 | 0.824 | 0.665 |
| threat | 211 | 0.420 | 0.583 | 0.488 | 0.429 | 0.569 | 0.489 |
| insult | 3,425 | 0.566 | 0.731 | 0.638 | 0.562 | 0.831 | 0.671 |
| identity_hate | 712 | 0.573 | 0.451 | 0.505 | 0.534 | 0.660 | 0.590 |

Three patterns stand out. First, Method 2 gains most on `identity_hate` (+0.085
F1, 0.505 to 0.590), almost entirely through recall (0.451 to 0.660) at a small
cost in precision (0.573 to 0.534); at its dev-tuned threshold Method 1 misses
about half of the positives, Method 2 about one third. Second, `severe_toxic`
gains +0.067 F1 (0.339 to 0.406) on only 367 positives, so the transformer's
advantage is concentrated where the lexical baseline has the least evidence per
class. Third, `obscene` is the one label Method 1 wins (+0.023, 0.688 against
0.665), driven by precision (0.645 against 0.557): profanity is largely a
lexical phenomenon, and a bag-of-words model fires on the word rather than on the
discourse context in which the transformer sees it being quoted or discussed.
`threat` is a near-tie (0.488 against 0.489) and the weakest label for both
methods: with 211 positives and indirect phrasing, neither representation
resolves it.

The thresholds themselves are not comparable across methods and should be read
only as operating points. Method 1's tuned thresholds are far lower (0.07 for
`threat`, 0.09 for `severe_toxic`) than Method 2's (0.27 and 0.35). Both sets
maximise the same criterion - per-label F1 on dev - so the difference reflects
how confident each model's probabilities are on rare classes, not a difference
in thresholding policy.

> **Figure 1.** Per-label F1 for both methods on the test split, with support
> annotated. Source: `figures/f1_comparison.png`.

> **Figure 2.** ROC curves per label for both methods.
> Source: `figures/roc_curves.png`.

### D. Error analysis

The error analysis will use the export from `scripts/error_analysis.py`, not
anecdotes selected by hand. For each method it will compare false positives,
false negatives and the rows where the two methods disagree, and it will group
the cases into the categories in Table 11. Examples must be quoted briefly and
redacted; they must not be invented.

**Table 11.** Planned error categories. Counts and example ids are
`<<TBD: from the error-analysis export>>`.

| Category | What it covers | Count | Example ids |
|---|---|---:|---|
| Context-dependent abuse | a slur quoted, discussed or reclaimed rather than used as an attack | `<<TBD>>` | `<<TBD>>` |
| Implicit threat | threat expressed indirectly, e.g. as a wish or a "joke" | `<<TBD>>` | `<<TBD>>` |
| Identity hate without a slur | hostility to a group expressed without a lexical trigger | `<<TBD>>` | `<<TBD>>` |
| Boundary confusion | `toxic` vs `obscene` vs `insult` disagreements | `<<TBD>>` | `<<TBD>>` |
| Label noise / ambiguity | annotators could reasonably disagree with the gold label | `<<TBD>>` | `<<TBD>>` |
| Duplicate overlap | the 32 test comments that share cleaned text with train (30) or dev (2) | `<<TBD>>` | `<<TBD>>` |

`<<TBD: error discussion - which category dominates for each method, whether
the errors are shared or method-specific, and at least two redacted examples
with their predicted and gold labels. This text must be written after the
export exists; do not invent examples.>>`

> **Figure 3.** Confusion matrices for the six labels, one panel per method.
> Sources: `figures/confusion_tfidf.png` (Method 1) and
> `figures/confusion_bert.png` (Method 2).

### E. Limitations and threats to validity

Several limitations bound what the results can support.

**Method 2 is re-scored, not retrained.** This is the most important
qualification. The Method 2 scores belong to a model trained on 2026-11-26 under
the earlier Deep Learning course project's pipeline. A newly trained model under
the current code might score differently, and no claim is made that the reported
gap is the gap between the two architectures in general. Because the training
data and the frozen split are the same, the comparison of predictions is still
meaningful, but it is a comparison of two saved systems rather than a controlled
ablation of representations.

**The data pipeline is reused.** The splits and cleaning rules come from the
earlier Deep Learning course project (ARTI502) and are documented here, but they
were not designed for this submission. The test split shares 32 cleaned texts
with the training pool (30 with train, 2 with dev); the official split is kept
for comparability. The overlap is a disclosed limitation, not a hidden one, and
at this scale it cannot overturn the comparison, but it does mean the test score
is not a perfectly clean estimate of generalisation.

**Label noise.** The six labels are aggregated from crowd annotations of
Wikipedia talk pages. "Toxic" is broad, and annotators can disagree about
sarcasm, reclaimed language and whether a comment is an insult or an attack on a
group. Some test errors will be label noise rather than model error, and the
error analysis must say so when the evidence supports it.

**Small dev support for rare labels.** The dev split contains 58 `threat` and
119 `identity_hate` positives. A per-label threshold chosen on so few positives
is unstable, and a one-comment change can move F1 by several points. The
threshold check in Table 6 is therefore a check of implementation consistency,
not a guarantee that the thresholds are optimal for test.

**Single split, single seed, no uncertainty estimates.** The comparison uses one
stratified train/dev split and one training run per method (Method 2's run is
inherited). No confidence intervals, cross-validation or significance test are
reported yet: `<<TBD: add bootstrap confidence intervals or a paired test if the
schedule allows, and report them here>>`. Differences smaller than the
uncertainty should not be interpreted.

**Metrics have different audiences.** Subset accuracy is strict but dominated
by the clean majority; mean binary accuracy is per-label but inflated by the
majority class; micro-F1 favours frequent labels; macro-F1 gives rare labels
equal weight but is high-variance when support is small. Reporting all of them is
a deliberate hedge against a single flattering number, not a claim that they
agree.

**Domain and language.** The corpus is English Wikipedia talk pages from 2018.
Moderation on another platform, in another language, or on a different time
period is a different distribution, and no generalisation claim is made.

**No deployment claim.** Thresholds are tuned to maximise F1 on dev, not to
minimise a specific moderation cost. A deployed system would need a policy that
sets the relative cost of false positives and false negatives, and probably a
human review queue for the positive decisions.

## VII. Conclusion and Future Work

This report set out to compare a sparse TF-IDF + logistic-regression classifier
with a fine-tuned DistilBERT on the six-label Jigsaw toxicity task, under one
frozen split, one threshold grid and one scoring implementation. The engineering
result is a reproducible pipeline: the data are cleaned and split once, the test
set is sealed, both methods are scored on the same 63,928 rows, and every number
is written by code into a JSON file rather than transcribed by hand. The
methodological result is a comparison whose provenance is explicit: Method 2 is
a re-scored 2026-11-26 model, not a model trained for this submission, and the
data pipeline is inherited from the same earlier Deep Learning course project
(ARTI502).

The empirical answer to RQ1 is that the pretrained model is better on macro-F1,
micro-F1 and mean ROC-AUC, and worse on both accuracy readings. Method 2 reaches
macro-F1 0.5832 against 0.5521 for Method 1 (+3.1 points), micro-F1 0.6572
against 0.6365, and mean ROC-AUC 0.9845 against 0.9746; Method 1 is ahead on
subset accuracy by 0.22 points (0.8708 against 0.8686) and on mean binary
accuracy by 0.11 points. The answer to RQ2 is
that the dev-tuned thresholds differ sharply between methods (0.07-0.27 for
Method 1, 0.22-0.56 for Method 2) and the test ranking is metric-dependent:
Method 2 leads macro-F1, micro-F1 and ROC-AUC while Method 1 leads the two
accuracy readings. A default-0.5 ablation was not run, so the size of the
thresholding effect on subset accuracy is not separated from the model
difference. The answer to RQ3 is that the rare labels separate the methods:
Method 2 gains most on `identity_hate` (+0.085 F1, almost entirely recall) and
`severe_toxic` (+0.067 F1), while Method 1 keeps a small advantage on `obscene`
(+0.023 F1, precision-driven) and `threat` is a tie and the weakest label for
both.

Future work follows from the limitations in Section VI-E:

- **Retrain Method 2 under the current pipeline.** A fresh fine-tuning run would
  turn the comparison into a true same-pipeline benchmark instead of a re-scoring
  of an earlier artefact. It is deliberately out of scope for this submission.
- **Quantify uncertainty.** Bootstrap confidence intervals over test rows and a
  paired test between methods would show whether the observed gap is larger than
  sampling noise, especially for `threat` and `identity_hate`.
- **Calibrate and cost-weight the thresholds.** Per-label thresholds could be
  chosen against an explicit false-positive/false-negative cost rather than F1,
  and calibrated probabilities would make a review queue easier to prioritise.
- **Improve the rare-label analysis.** A targeted annotation or audit of
  `threat` and `identity_hate` errors would separate model failures from label
  noise, which the current data cannot do at scale.
- **Test robustness and fairness.** Perturbation tests (obfuscated slurs,
  negation, quotation) and per-group error rates would probe whether the models
  rely on brittle lexical cues, provided the data support a defensible group
  analysis.
- **Extend the interface.** The Try-it notebook is a demonstration, not a
  product; a moderated interface would need abstention, explanations and an
  audit log.

In short, the project delivers an auditable comparison and a clear statement of
what it can and cannot support. The remaining empirical claims are deferred to
the result files rather than anticipated here.

## References

[1] Google Jigsaw, "Toxic Comment Classification Challenge," Kaggle, 2018.
[Online]. Available: <https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge>

[2] C. Wulczyn, N. Thain, and L. Dixon, "Ex Machina: Personal Attacks Seen at
Scale," in *Proceedings of the 26th International Conference on World Wide Web
(WWW '17)*, 2017.

[3] T. Davidson, D. Warmsley, M. Macy, and I. Weber, "Automated Hate Speech
Detection and the Problem of Offensive Language," in *Proceedings of the 11th
International AAAI Conference on Web and Social Media (ICWSM)*, 2017.

[4] A. Schmidt and M. Wiegand, "A Survey on Hate Speech Detection using Natural
Language Processing," in *Proceedings of the Fifth International Workshop on
Natural Language Processing for Social Media*, 2017.

[5] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of Deep
Bidirectional Transformers for Language Understanding," in *Proceedings of
NAACL-HLT*, 2019, pp. 4171-4186.

[6] V. Sanh, L. Debut, J. Chaumond, and T. Wolf, "DistilBERT, a distilled version
of BERT: smaller, faster, cheaper and lighter," *arXiv:1910.01108*, 2019.

[7] A. Vaswani et al., "Attention Is All You Need," in *Advances in Neural
Information Processing Systems (NeurIPS)*, 2017.

[8] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of
Machine Learning Research*, vol. 12, pp. 2825-2830, 2011.

[9] D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," in
*International Conference on Learning Representations (ICLR)*, 2015.

[10] I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization," in
*International Conference on Learning Representations (ICLR)*, 2019.

## Appendix A - Supplementary material

Pointer, not yet written: the appendix will hold the full per-label confusion
matrices, the threshold sweep curves, the complete error-analysis export and the
redacted example ids that back Section VI. The underlying files are
`results/errors.md` (written by `scripts/error_analysis.py`) and
`<<TBD: figure files under figures/>>`; the appendix itself is
`<<TBD: appendix file/section and page range>>`. Do not add material to the
appendix that is not generated by a committed script.
