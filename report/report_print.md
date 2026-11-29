## I. Introduction

Online platforms receive far more user-generated text than any human moderation team can read, so toxicity detection is usually framed as text classification: given a comment, decide which kinds of abusive content it contains so that it can be reviewed, down-ranked or removed. The task is hard for both linguistic and statistical reasons. Toxicity is often implicit (sarcasm, dog whistles, reclaimed slurs), it depends on context a single comment does not contain, and annotators disagree about borderline cases; at the same time the class distribution is extremely skewed, with most comments harmless and the most serious categories rare.

We study the task on the Jigsaw Toxic Comment Classification Challenge corpus [1], Wikipedia talk-page comments released for the 2018 Kaggle competition, where each comment is labelled on six independent binary targets: toxic, severe_toxic, obscene, threat, insult and identity_hate. The labels overlap, so a comment can be toxic and insult at once, and a comment can be abusive without being a threat; following the competition we treat the six decisions as independent rather than as one multi-class problem.

We compare two methods under one protocol. Method 1 is a sparse lexical model: TF-IDF features with a logistic-regression classifier per label. Method 2 is a contextual neural model: a fine-tuned distilbert-base-uncased encoder [6] producing six probabilities through one shared output head. Both are scored on the same frozen test rows, with per-label thresholds tuned on a held-out dev split, and compared on macro-F1 and accuracy. Accuracy is reported twice: subset accuracy (a row is correct only if all six decisions are right) is the strict headline reading, and mean per-label binary accuracy is reported beside it so that the strict number is not mistaken for an average over labels.

**Method 2 is not retrained for this submission.** Its probabilities were produced on **2026-11-26** by the same authors in an earlier Deep Learning course project (ARTI502) and are re-scored here from the frozen arrays in results/predictions/final_bert.npz; no training, fine-tuning or gradient step occurs anywhere in this repository, src/bert_frozen.py only loads arrays and computes metrics, and the data pipeline is likewise reused from that project (Section IV). This provenance is repeated in the README and in every Method 2 result file so that a reader cannot mistake these scores for those of a model trained for this submission.

The work contributes a leakage-controlled data pipeline (one canonical stratified split, a sealed test split, an alignment check against the frozen arrays); a CPU-only TF-IDF + logistic-regression baseline whose configuration and thresholds are written to JSON; a transparent re-scoring of the frozen DistilBERT with its thresholds re-derived from dev; a shared evaluation path that refuses to compare methods scored on different rows; and an evidence pack mapping each claim to a file. Sections II-VII state the goals, related work, data, methods, results and conclusion. The selected project option is **Option 4 - Student-Proposed NLP project**.

## II. Project Goals and Objectives

The goal is to measure, under a single auditable protocol, how a sparse lexical classifier and a contextual pretrained language model compare on six-label toxicity classification, and to explain the difference in per-label behaviour rather than a single aggregate score. Three research questions guide the work:

- **RQ1 - Overall comparison.** On identical test rows with dev-tuned thresholds, how do the methods compare in macro-F1, subset accuracy, mean per-label binary accuracy, micro-F1 and mean ROC-AUC?
- **RQ2 - Thresholding.** Does per-label threshold tuning on dev change the ranking of the methods or mainly shift their operating points, and what does it cost in subset accuracy?
- **RQ3 - Difficult labels.** Which labels remain difficult for each method, and what kinds of errors dominate for the rare categories (threat, identity_hate) compared with the frequent ones (toxic, obscene, insult)?

The objectives are: **O1** build and verify the canonical splits, with no test label used for fitting or tuning; **O2** implement Method 1 as a reproducible CPU pipeline whose fitted configuration is recorded in results/tfidf_dev.json; **O3** re-score the frozen Method 2 probabilities without loading a model or calling a training routine, and verify that the thresholds re-derived on dev agree with the stored thresholds within the tolerance fixed in SPEC.md; **O4** score both methods on the same test rows and produce one comparison file, results/final_test.json, from which every reported number is copied; and **O5** analyse errors and limitations and document the evidence trail for each member's contribution.

**Scope and non-goals.** The project is limited to English Wikipedia talk-page comments and the six Jigsaw labels. It does not attempt a new state-of-the-art result, a deployment system, an annotation study, a multilingual model, or a causal explanation of model behaviour. Method 2 is re-scored, not retrained, so no claim is made about how a newly trained transformer would perform under the current pipeline; the comparison is best read as a controlled benchmark of two existing systems, not an architecture ablation.

### Deviation from the approved proposal

The approved Week-7 proposal specified a different submission: the Davidson et al. corpus, a three-class label space (Hate speech / Offensive / Neither), and TF-IDF against Sentence-BERT. What is reported here keeps the Jigsaw corpus and its six independent labels, and compares TF-IDF + logistic regression against a fine-tuned DistilBERT that is only re-scored from frozen probabilities. The reason was continuity and time: the code, split and frozen Method 2 probabilities already existed for Jigsaw, and the submission deadline did not allow a defensible rebuild and retraining on a new corpus. The six-label formulation is also harder in the respect that matters here, because a model can look accurate while ignoring threat and identity_hate, which is what makes the macro-F1 analysis meaningful. The cost is that the Davidson dataset is not evaluated; the change is disclosed for the instructor's review and is not claimed to have been approved in advance.

## III. Related Works

**Datasets and the task.** The Jigsaw challenge released 159,571 labelled Wikipedia talk-page comments for six overlapping targets [1], drawn from the same domain studied at scale by Wulczyn et al. [2], who highlighted the prevalence of personal attacks and the difficulty of defining them consistently. Davidson et al. [3] showed that offensive language and hate speech are related but distinct, and that a classifier trained on one can mislabel the other - a reminder that an aggregate toxicity score hides category-specific behaviour. Schmidt and Wiegand [4] survey hate-speech detection and note its dependence on lexical cues, small imbalanced datasets and inconsistent annotation guidelines. These observations motivate our per-label reporting.

**Models and thresholds.** TF-IDF with linear classifiers remains a strong, cheap baseline: it is interpretable, trains on a CPU in seconds, and exposes the n-grams that drive a decision, but it loses word order, negation and context, so it can fire on a slur that is quoted rather than used. Transformer encoders [7] represent tokens in context; BERT [5] introduced bidirectional masked pre-training and became the standard fine-tuning starting point, and DistilBERT [6] distils it to roughly half the parameters while retaining most of its accuracy, which suits modest hardware. The cost is compute and reduced interpretability, and the risk on a small imbalanced corpus is overfitting the frequent labels. Because sigmoid outputs are independent, the threshold is a free per-label parameter and 0.5 is rarely optimal under imbalance; we therefore tune one threshold per label on dev and apply the same grid to both methods, and report macro-F1 because it weights the six labels equally and exposes rare-label failures. The sparse baseline uses scikit-learn [8], and the contribution here is not a leaderboard attempt but a small reproducible comparison with a shared split, threshold grid and scoring code, plus an explicit statement of the pretrained model's provenance.

## IV. Data Acquisition and Preprocessing

### A. Source

The acquisition, cleaning and split pipeline is **reused from the authors' earlier Deep Learning course project (ARTI502)**, which also produced the frozen Method 2 probabilities; it is re-run here to produce and verify the frozen parquet files and is documented in full so that the reuse is auditable. The data are the official Kaggle CSVs from the Hugging Face mirror thesofakillers/jigsaw-toxic-comment-classification-challenge at revision main [1], used because it needs no Kaggle credentials and preserves the original columns and the official -1 convention (a test row whose six labels are all -1 is unlabelled). train.csv has 159,571 rows and test.csv and test_labels.csv have 153,164 each; filtering unlabelled test rows leaves 63,978 labelled comments. Raw data are not redistributed: data/raw/ and data/processed/ are git-ignored and only aggregate statistics are committed, and no raw comment is reproduced in this report.

### B. Cleaning

Cleaning is implemented once, in src/data.py, and applied identically to train and test: URLs become __url__; IPv4 addresses with valid octets become __ip__ (so version-like strings such as 1.2.3.4.5 stay intact); IPv6 candidates are validated with Python's ipaddress.IPv6Address, so clock times such as 12:34:56 survive; whitespace runs are collapsed and stripped; rows with empty cleaned text are dropped; and duplicate cleaned texts are dropped case-sensitively, keeping the first occurrence. Text is deliberately **not** lower-cased, because the frozen DistilBERT run consumed case-preserving text and case can carry emphasis in abusive comments. Handles are **deliberately not masked** - there is no @handle rule - because masking would change the text the frozen probabilities were computed on, and both methods must see identical preprocessing; names therefore remain in the text, which is a reason not to quote raw comments without redaction. Cleaning removes 277 duplicates in train and 50 in test; it does not remove texts that straddle splits.

**Table 1.** Cleaning attrition on the official files.

| Split | Rows in | Empty dropped | Duplicate dropped | Rows out |
|---|---:|---:|---:|---:|
| official train | 159,571 | 0 | 277 | 159,294 |
| labelled official test | 63,978 | 0 | 50 | 63,928 |

### C. Splits

The cleaned official training file is split once into train and dev with train_test_split (test_size=0.10, random_state=42, stratified on any_toxic, where any_toxic is 1 if any of the six labels is 1); the official test rows are neither re-split nor subsampled. The result is 143,364 train, 15,930 dev and 63,928 test rows; the dev share is 10.0004% and the largest absolute train/dev difference in any label's positive rate is 0.001458 (identity_hate), within the 0.005 sanity threshold in src/data.py. The split is canonical: data/processed/{train,dev,test}.parquet are frozen and scripts/check_split_alignment.py verifies that the dev and test ids match results/predictions/final_bert.npz element-for-element and in order; no code here re-splits, re-shuffles or re-samples, because a re-split would silently invalidate the frozen Method 2 probabilities.

**Table 2.** Split sizes and any-toxic prevalence.

| Split | Rows | Share of train+dev | Any-toxic rows | Any-toxic % |
|---|---:|---:|---:|---:|
| train | 143,364 | 90.00% | 14,563 | 10.158 |
| dev | 15,930 | 10.00% | 1,618 | 10.157 |
| test | 63,928 | n/a | 6,241 | 9.763 |

### D. Labels and imbalance

**Table 3.** Per-label counts and prevalence. "Full pool" is train + dev (n = 159,294); test is n = 63,928. Labels overlap, so the rows are not exhaustive.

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

About nine in ten comments carry no label at all, and threat is roughly thirty times rarer than toxic. Two consequences follow: a classifier that predicts "clean" for every row would score about 90% on mean per-label binary accuracy for most labels, so that number alone is uninformative; and macro-F1 is dominated by the rare labels, where dev support is small (58 threat and 119 identity_hate rows) and a handful of decisions can move the score. Every figure is generated by scripts/make_figures.py from the committed prediction arrays: **Figure 1** is the per-label F1 comparison and **Figure 2** the Method 2 confusion grid.

### E. Leakage control and known overlap

No test label is used for fitting or tuning. Method 1 fits its vectoriser and classifiers on train only; Method 2's encoder was trained on the same train split in the original run; both threshold sets are tuned on dev; test is scored once after the configuration is frozen, and the comparison code refuses to write a result if the methods were scored on a different number of rows or ids. The final frames contain **0 duplicate cleaned texts within train, dev or test, and 0 between train and dev**, but the official test split contains **30 texts that also appear in train and 2 that also appear in dev** (32 rows out of 63,928). This property of the official Kaggle split is kept deliberately so that the test set stays the official one; at this scale the overlap cannot overturn the comparison, but the test score is not a perfectly clean estimate of generalisation, and tests/test_data.py asserts these exact counts.

## V. Model Development and Training

### A. Problem formulation

Let a comment be represented by its cleaned text and y = (y_1, ..., y_6) in {0,1}^6 be its labels in the fixed order toxic, severe_toxic, obscene, threat, insult, identity_hate. A method outputs p = (p_1, ..., p_6) in [0,1]^6 and the decision rule is y-hat_j = 1 iff p_j >= t_j, with one threshold t_j per label. The independence assumption is a modelling choice that matches the competition's scoring, not a claim that the labels are statistically independent. A neural encoder trains with binary cross-entropy on the six logits; the linear baseline uses one logistic regression per label; both produce scores on the same [0,1] scale, so one threshold grid applies to both.

### B. Method 1 - TF-IDF + logistic regression

Method 1 represents a comment as a sparse TF-IDF vector and fits one logistic-regression classifier per label, intended to capture lexical evidence: a few words and short phrases are highly predictive of obscene and insult, and the sparse weights keep those cues inspectable. It is trained on the 143,364 training rows, tuned on dev, then refitted on train with the chosen configuration before the single test run; the feature and optimiser settings are read from results/tfidf_dev.json and summarised in Table 4. Its practical advantages are CPU speed and attributable errors; its disadvantage is the bag-of-words assumption, which cannot represent negation, quotation or the difference between a slur used as an insult and the same word discussed analytically, so we expect its errors to concentrate on context-dependent comments.

**Table 4.** Method 1 configuration. All cells are copied from results/tfidf_dev.json; none may be typed by hand.

| Setting | Value |
|---|---|
| Word n-gram range | 1-2 grams |
| Character n-gram range | none (character features were never used) |
| min_df / max_features | min_df=3 / no cap - 367,612 features on train |
| Sublinear TF / normalisation | sublinear_tf=True, L2 normalisation (scikit-learn default) |
| Classifier | logistic regression, one binary model per label (OneVsRestClassifier) |
| Regularisation C | 2.0, selected on dev from {0.5, 1, 2, 4} |
| Class weight | none (scikit-learn default) |
| Solver / max_iter | lbfgs / 1000 |

### C. Method 2 - fine-tuned DistilBERT (frozen, re-scored)

Method 2 is a distilbert-base-uncased encoder [6] with a six-logit output head, fine-tuned with a per-label binary objective on up to 256 WordPiece tokens; the six logits share the contextual representation of the whole comment, and the resulting probabilities are stored in results/predictions/final_bert.npz with the ids, gold labels and original thresholds.

**Provenance disclosure - Method 2 is not trained in this submission.** The probabilities were produced on **2026-11-26** by the same authors in an **earlier Deep Learning course project (ARTI502)** and are **re-scored here from frozen arrays**; no training, fine-tuning, Trainer, model.train() or gradient step occurs in this repository, and src/bert_frozen.py only loads arrays and computes metrics. The scores in Section VI are therefore those of the 2026-11-26 model, not of a model trained for this submission. The reference run's configuration is summarised in Table 5: it trained for two epochs, selected the checkpoint at epoch 1, and used a single NVIDIA A10 in fp32; the re-scoring path runs on a CPU and reads only the saved arrays.

**Table 5.** Method 2 reference configuration, copied from results/reference/bert_run_2026-11-26.json.

| Setting | Value |
|---|---|
| Base checkpoint | distilbert-base-uncased |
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

Both methods use the same per-label grid, 0.05, 0.06, ..., 0.95. For each label the threshold that maximises binary F1 on dev is selected, ties going to the lower threshold, the higher-recall and safer operating point for moderation; thresholds are tuned once and frozen for test, which is scored once per method. For Method 2 the thresholds are not copied from the reference run: the re-scoring code re-derives them from dev_probs with src.metrics.tune_thresholds and asserts that they match the stored values within 0.011, the tolerance fixed in SPEC.md, then writes the comparison to results/bert_test.json (Table 6). This catches a silent label-order or probability-array mistake before any test score is quoted.

**Table 6.** Threshold check for Method 2. The last two columns come from the re-scoring run; the tolerance is 0.011.

| Label | Stored threshold (2026-11-26) | Re-derived threshold | Absolute difference | Within tolerance |
|---|---:|---:|---:|:---:|
| toxic | 0.56 | 0.56 | 0.00 | yes |
| severe_toxic | 0.35 | 0.35 | 0.00 | yes |
| obscene | 0.41 | 0.41 | 0.00 | yes |
| threat | 0.27 | 0.27 | 0.00 | yes |
| insult | 0.36 | 0.36 | 0.00 | yes |
| identity_hate | 0.22 | 0.22 | 0.00 | yes |

### E. Implementation and reproducibility

The original pipeline, notebook and reported test score ran on Python 3.14.3 (results/tfidf_test.json); the Method 1 dev re-run in results/tfidf_dev.json ran on Python 3.12.10, so the test file matches the reported numbers. Method 1 uses scikit-learn 1.9.1, scipy 1.17.1, pandas 3.0.5 and numpy 2.4.2; the frozen Method 2 re-scoring uses numpy and scikit-learn only, and everything runs on a CPU because no model is loaded. Tests are assert-based scripts (python tests/test_x.py) that print OK <name>; no number in this report is hand-typed, and each is copied from a committed JSON whose producing command is listed in the README. Parts of the code and documentation were drafted with an AI coding assistant (DeepSeek Harness), disclosed in the README and the appendix; all result numbers come from the committed code. Both methods use the same src.metrics.compute, and src/evaluate.py refuses to write results/final_test.json unless both files cover the same n and ids, so that file is the only source for the Section VI headline table.

## VI. Evaluation and Analysis

### A. Metrics

All metrics are computed on the same frozen test rows (n = 63,928) with dev-tuned thresholds; for label j let TP_j, FP_j, FN_j and TN_j be its confusion counts and N the number of rows. Subset accuracy is the headline accuracy because it is the only reading under which a multi-label prediction is wholly right; mean binary accuracy is reported beside it so that a high per-label average cannot pass for the strict number; macro-F1 is the headline aggregate because the six labels are not equally frequent and a model that ignores threat and identity_hate can still look good on micro-F1 and accuracy.

**Table 7.** Metric definitions used throughout the report.

| Metric | Definition | Reading |
|---|---|---|
| Macro-F1 | unweighted mean of the six per-label F1 scores | headline; every label counts equally, so rare-label failures are visible |
| Accuracy (subset) | fraction of rows where all six decisions are correct | the strict reading of "accuracy"; a single wrong label fails the row |
| Mean binary accuracy | mean of the six per-label (TP_j + TN_j) / N values | per-label average; inflated by the clean majority, reported for contrast only |
| Micro-F1 | F1 from the pooled TP, FP, FN over all labels | weights frequent labels more; useful as a secondary view |
| Mean ROC-AUC | mean of the six per-label ROC-AUC values | threshold-free ranking quality; the official Jigsaw metric |

### B. Headline results

Method 2 leads all five metrics on dev (Table 8), with a macro-F1 gap of 0.0415 that is wider than the 0.0311 test gap, so the test comparison is not flattered by tuning on dev and the ranking is the same in both splits.

**Table 8.** Dev-set headline results at the dev-tuned thresholds (n = 15,930), copied from results/tfidf_dev.json and results/bert_dev.json; the test table is the comparison of record.

| Method | n | Macro-F1 | Accuracy (subset) | Mean binary accuracy | Micro-F1 | Mean ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Method 1: TF-IDF + LR | 15,930 | 0.6452 | 0.9141 | 0.9810 | 0.7417 | 0.9789 |
| Method 2: frozen DistilBERT | 15,930 | 0.6866 | 0.9262 | 0.9842 | 0.7921 | 0.9912 |
| Difference (M1 - M2) | - | -0.0415 | -0.0121 | -0.0032 | -0.0504 | -0.0123 |

On test (Table 9), Method 2 has the higher macro-F1, 0.5832 against 0.5521 - a gap of 3.1 points - and also leads micro-F1 (0.6572 against 0.6365) and mean ROC-AUC (0.9845 against 0.9746), so the ranking survives both the choice of F1 aggregation and, for ROC-AUC, the removal of thresholding altogether. Subset accuracy points the other way by a small margin: Method 1 is right on 87.08% of rows and Method 2 on 86.86%, 141 rows out of 63,928 (0.22 points), and mean binary accuracy agrees in direction, favouring Method 1 by 0.11 points. The reason is the operating point, not the representation: Method 2 fires more labels per row, and on a clean comment - about 90% of the test set - one extra false positive fails the entire row under subset accuracy while it costs only one of six decisions under the binary reading; subset accuracy rewards the conservative classifier, and Method 1 is the conservative one.

**Table 9.** Test-set headline results on the 63,928 identical rows, copied from results/final_test.json, which is written only after src/evaluate.py has checked that both methods cover the same ids.

| Method | n | Macro-F1 | Accuracy (subset) | Mean binary accuracy | Micro-F1 | Mean ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Method 1: TF-IDF + LR | 63,928 | 0.5521 | 0.8708 | 0.9677 | 0.6365 | 0.9746 |
| Method 2: frozen DistilBERT | 63,928 | 0.5832 | 0.8686 | 0.9666 | 0.6572 | 0.9845 |
| Difference (M1 - M2) | - | -0.0311 | +0.0022 | +0.0011 | -0.0207 | -0.0100 |

The two aggregates answer different questions. If missing a rare toxicity is the expensive error, the moderation argument of Section I, macro-F1 is the right headline and Method 2 wins it; if a false alarm on an otherwise acceptable comment is the expensive error, Method 1's 0.22-point edge is small and, with no confidence interval reported, should be called a tie rather than a win.

### C. Per-label behaviour

**Table 10.** Per-label test results on the same rows. Support is the number of positives in the test split; P, R and F are precision, recall and F1 at the dev-tuned threshold.

| Label | Support | M1 precision | M1 recall | M1 F1 | M2 precision | M2 recall | M2 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| toxic | 6,088 | 0.552 | 0.807 | 0.656 | 0.542 | 0.907 | 0.679 |
| severe_toxic | 367 | 0.223 | 0.711 | 0.339 | 0.277 | 0.757 | 0.406 |
| obscene | 3,689 | 0.645 | 0.736 | 0.688 | 0.557 | 0.824 | 0.665 |
| threat | 211 | 0.420 | 0.583 | 0.488 | 0.429 | 0.569 | 0.489 |
| insult | 3,425 | 0.566 | 0.731 | 0.638 | 0.562 | 0.831 | 0.671 |
| identity_hate | 712 | 0.573 | 0.451 | 0.505 | 0.534 | 0.660 | 0.590 |

Table 10 splits the aggregate by label. Method 2 gains most on identity_hate (+0.086 F1, 0.505 to 0.590), almost entirely through recall (0.451 to 0.660) at a small cost in precision (0.573 to 0.534); at its dev-tuned threshold Method 1 misses about half of the positives, Method 2 about one third. It gains +0.067 on severe_toxic (0.339 to 0.406) from only 367 positives, so the transformer's advantage is concentrated where the lexical baseline has the least evidence per class. Method 1 wins the one label where profanity is largely lexical, obscene (+0.023, 0.688 against 0.665), driven by precision (0.645 against 0.557): a bag-of-words model fires on the word rather than on the discourse context in which the transformer sees it quoted or discussed. threat is a near-tie (0.488 against 0.489) and the weakest label for both methods: with 211 positives and indirect phrasing, neither representation resolves it. Figure 1 shows the comparison with support annotated.

The thresholds are not comparable across methods and are operating points only: Method 1's are far lower (0.07 for threat, 0.09 for severe_toxic) than Method 2's (0.27 and 0.35) because both maximise the same criterion, per-label F1 on dev, and the difference reflects how confident each model's probabilities are on rare classes.

![Figure 1. Per-label F1 for both methods on the test split, with support annotated (figures/f1_comparison.png).](figures/f1_comparison.png)

### D. Error analysis

**An indirect threat both methods miss (Saleh, Case 10).** Case a448568aa783a5d7 is labelled toxic, threat and insult, but its only violence cue is the idiom "smack them upside the head" inside conditional advice. Method 2 puts threat at 0.0048 and fires insult at 0.5662; Method 1 puts threat at 0.0057 and fires insult at 0.9040, so both read the row as name-calling, and Method 1 adds an obscene false positive at 0.3709. Threat 0.0048 is below the lowest grid point (0.05), so no threshold in the protocol recovers the row: the failure is in the probability, not the operating point.

**A curse read as a threat (Mahdi, Case 8).** Case 4b2d854905b75ddf is gold toxic only, but its ten "I hope ..." death wishes drive threat to 0.7769 for Method 2 (cut 0.27) and 0.5448 for Method 1 (cut 0.07), a false positive shared by both. Method 1 is wrong twice because it also fires insult at 0.3295 against a 0.20 cut, where Method 2 keeps insult off at 0.2817 against 0.36; the lexical death vocabulary defeats both, but only the bag-of-words model reads the curse as an insult.

**A violent idiom aimed at software (Ammar, Case 9).** Case cfa08645911b219b is gold clean, yet Method 2 fires threat at 0.7509, about 2.8 times its 0.27 cut, because "kill you" dominates even though the object is a screen name; Method 1 keeps threat off at 0.0557, below even its 0.07 cut. Both methods fire toxic (0.8931 for Method 2 against 0.56, 0.6510 for Method 1 against 0.27), so only the threat error belongs to Method 2. The three cases show the two directions of threat error - over-firing on a curse and an idiom, under-firing on a conditional - so the near-tie in threat F1 (0.488 against 0.489) is a tie in aggregate only. Figure 2 gives Method 2's per-label confusion matrices; the full export with every selected case and both methods' probabilities is in the appendix.

![Figure 2. Per-label confusion matrices for Method 2, frozen DistilBERT (figures/confusion_bert.png).](figures/confusion_bert.png)

### E. Limitations and threats to validity

Several limitations bound the results. **Method 2 is re-scored, not retrained**: its scores belong to a 2026-11-26 model from the earlier pipeline, a newly trained model might differ, and this compares two saved systems, not an architecture ablation. **The pipeline is reused**, and the test split shares 32 cleaned texts with the training pool (30 train, 2 dev); the official split is kept for comparability, but the test score is not perfectly clean. **Label noise**: annotators can disagree about sarcasm, reclaimed language and the insult-versus-group boundary, so some errors are label noise. **Small dev support for rare labels**: 58 threat and 119 identity_hate positives, so a one-comment change can move F1 and Table 6 checks consistency, not optimality. **No uncertainty estimates**: no confidence intervals or significance test are reported, so the 0.22-point accuracy edge is best called a tie. **Metrics differ in audience**: subset accuracy is dominated by the clean majority, mean binary accuracy is inflated by it, micro-F1 favours frequent labels and macro-F1 is high-variance, so reporting all hedges against one flattering number. **Domain and deployment**: the corpus is 2018 English Wikipedia talk pages, so other platforms, languages or periods are different distributions, and F1-tuned thresholds are not a moderation policy, which needs explicit error costs and a human review queue.

### F. New input from the notebook

The Try-it section of the executed notebook (cell 18) loads the saved Method 1 artifact and classifies three comments that were never part of any split; nothing is retrained. The saved output is below, with a label bolded when its probability reached the dev-tuned threshold: "clearly toxic" flags toxic, obscene and insult, "clean" flags nothing, and "borderline" illustrates the boundary because its toxic score of 0.273 only just clears 0.27. Empty or whitespace-only input is rejected with "Type a comment first - the box is empty." (cell 19), not a traceback.

**Table 11.** Try-it output for the three new comments, copied from the saved output of notebook cell 18.

| Comment | toxic | severe_toxic | obscene | threat | insult | identity_hate | Flagged |
|---|---:|---:|---:|---:|---:|---:|---|
| clearly toxic | **0.989** | 0.026 | **0.573** | 0.024 | **0.973** | 0.023 | toxic, obscene, insult |
| clean | 0.030 | 0.002 | 0.007 | 0.001 | 0.004 | 0.001 | none |
| borderline | **0.273** | 0.008 | 0.057 | 0.001 | 0.186 | 0.009 | toxic |

## VII. Conclusion and Future Work

This report compared TF-IDF + logistic regression with a fine-tuned DistilBERT on six-label Jigsaw toxicity classification under one frozen split, threshold grid and scoring implementation. The engineering result is a reproducible pipeline: data cleaned and split once, a sealed test set, both methods scored on the same 63,928 rows, and every number written by code into JSON. The methodological result is a comparison whose provenance is explicit: Method 2 is a re-scored 2026-11-26 model, not one trained for this submission, and the data pipeline is inherited from the earlier project (ARTI502).

The empirical answer to RQ1 is that the pretrained model is better on macro-F1, micro-F1 and mean ROC-AUC and worse on both accuracy readings: macro-F1 0.5832 against 0.5521 (+3.1 points), micro-F1 0.6572 against 0.6365, mean ROC-AUC 0.9845 against 0.9746, subset accuracy 0.8686 against 0.8708 (Method 1 ahead by 0.22 points) and mean binary accuracy behind by 0.11 points. The answer to RQ2 is that the dev-tuned thresholds differ sharply (0.07-0.27 for Method 1, 0.22-0.56 for Method 2) and the test ranking is metric-dependent; a default-0.5 ablation was not run, so the size of the thresholding effect on subset accuracy is not separated from the model difference. The answer to RQ3 is that the rare labels separate the methods: Method 2 gains most on identity_hate (+0.086 F1, almost entirely recall) and severe_toxic (+0.067), Method 1 keeps a small precision-driven advantage on obscene (+0.023), and threat is a tie and the weakest label for both.

Future work follows from these limitations: retrain Method 2 under the current pipeline to make the benchmark same-pipeline; quantify uncertainty with bootstrap intervals and a paired test; choose thresholds against explicit false-positive/false-negative costs rather than F1; audit threat and identity_hate errors to separate model failure from label noise; test robustness and fairness with perturbation tests and per-group error rates where the data support them; and extend the Try-it notebook from a demonstration into an interface with abstention, explanations and an audit log. In short, the project delivers an auditable comparison and a clear statement of what it can and cannot support.

## References

[1] Google Jigsaw, "Toxic Comment Classification Challenge," Kaggle, 2018. [Online]. Available: https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge

[2] C. Wulczyn, N. Thain, and L. Dixon, "Ex Machina: Personal Attacks Seen at Scale," in Proceedings of the 26th International Conference on World Wide Web (WWW '17), 2017.

[3] T. Davidson, D. Warmsley, M. Macy, and I. Weber, "Automated Hate Speech Detection and the Problem of Offensive Language," in Proceedings of the 11th International AAAI Conference on Web and Social Media (ICWSM), 2017.

[4] A. Schmidt and M. Wiegand, "A Survey on Hate Speech Detection using Natural Language Processing," in Proceedings of the Fifth International Workshop on Natural Language Processing for Social Media, 2017.

[5] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," in Proceedings of NAACL-HLT, 2019, pp. 4171-4186.

[6] V. Sanh, L. Debut, J. Chaumond, and T. Wolf, "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter," arXiv:1910.01108, 2019.

[7] A. Vaswani et al., "Attention Is All You Need," in Advances in Neural Information Processing Systems (NeurIPS), 2017.

[8] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011.

[9] D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," in International Conference on Learning Representations (ICLR), 2015.

[10] I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization," in International Conference on Learning Representations (ICLR), 2019.

## Appendix A - Supplementary material

Supplementary material ships with this submission in the source repository and in the submitted ZIP, not in this document: the per-label confusion matrices for both methods (`figures/confusion_tfidf.png`, `figures/confusion_bert.png`), the ROC curves (`figures/roc_curves.png`), and the complete error-analysis export with every selected case and both methods' probabilities (`results/errors.md`, written by `scripts/error_analysis.py`). Nothing in them is hand-typed: each file is produced by a committed script from the committed result files, and `docs/RUN_LOG.md` records the commands and the observed output of a reproduction run from a clean clone. The team appendix (individual contributions, dated evidence and skills learned) is submitted separately as `Group10_Appendix.docx`.
