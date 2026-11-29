# SPEC — integrated contract

Everything below is binding for the parallel workstreams. If a module needs something that is not
here, it must not invent it: report the gap instead.

## 1. Task

Multi-label toxicity classification over the Jigsaw Wikipedia-talk corpus.

- Labels, fixed order, never reordered: `toxic, severe_toxic, obscene, threat, insult, identity_hate`
- Each label is an independent binary decision (six sigmoids, one shared head).
- Headline metrics for the NLP report: **macro F1** and **accuracy**, both computed on the same
  frozen test rows with dev-tuned thresholds. Accuracy is reported twice and always both ways:
  `accuracy` (subset / exact match across all six labels) and `binary_accuracy_mean` (mean per-label
  binary accuracy). The report must explain that subset accuracy is the strict one.

## 2. Data (already built, do not change the split)

| Split | Rows | Source |
|---|---:|---|
| train | 143,364 | official train, 277 duplicate/empty rows removed, 90% |
| dev | 15,930 | 10%, stratified on `any_toxic`, `seed=42` |
| test | 63,928 | official test rows whose labels are not `-1` |

Files: `data/processed/{train,dev,test}.parquet`, `data/stats.json`.
Columns: `id` (str), `text` (str, cleaned), `raw_text` (str), then the six label columns as `int8`.

**The split is canonical and already verified.** `src/data.py` reproduces it exactly; the ids match
`results/predictions/final_bert.npz` element-for-element, in order, for both dev and test. Do not
re-split, re-shuffle, re-sample or re-order. Verify with `scripts/check_split_alignment.py`.

## 3. Method 2 is frozen — no training, ever

`results/predictions/final_bert.npz` holds the fine-tuned DistilBERT outputs:

| Key | Shape | Meaning |
|---|---|---|
| `dev_ids`, `test_ids` | 15,930 / 63,928 | alignment keys |
| `dev_probs`, `test_probs` | n × 6 | probabilities, label order = the six labels |
| `dev_labels`, `test_labels` | n × 6 | gold |
| `thresholds` | 6 | thresholds tuned on dev in the original run |
| `labels` | 6 | sanity check on label order |
| `config_json` | – | provenance of the original run |

Rules:

- **Never call any training or fine-tuning routine.** No `Trainer`, no `model.train()`, no GPU code.
- The Method 2 module loads arrays and computes metrics. That is its whole job.
- Re-derive thresholds from `dev_probs` with `src.metrics.tune_thresholds` and assert they match the
  stored `thresholds` within 0.011; report the comparison in the result JSON.
- Provenance to record in every Method 2 result: trained 2026-11-26, fine-tuned DistilBERT
  (`distilbert-base-uncased`), 2 epochs, lr 2e-5, batch 32, max_len 256, 63,928 test rows.

## 4. Module ownership (do not write files owned by someone else)

| Path | Owner |
|---|---|
| `src/config.py`, `src/metrics.py`, `SPEC.md` | core (already written, read-only) |
| `src/data.py`, `src/text.py`, `scripts/check_split_alignment.py`, `tests/test_data.py` | data agent |
| `src/tfidf.py`, `tests/test_tfidf.py` | method1 agent |
| `src/bert_frozen.py`, `src/evaluate.py`, `scripts/error_analysis.py`, `scripts/make_figures.py`, `tests/test_metrics.py` | evaluation agent |
| `src/inference.py`, `scripts/make_notebook.py`, `tests/test_inference.py` | notebook agent |
| `README.md`, `requirements.txt`, `docs/**`, `report/**`, `slides/**`, `examples/**` | docs agent |

`results/` and `figures/` are shared: write only the filenames assigned to you.

## 5. APIs

### `src/config.py` (fixed)
```python
ROOT, DATA_DIR, RAW_DIR, PROCESSED_DIR, RESULTS_DIR, FIGURES_DIR, PREDICTIONS_DIR
LABELS: list[str]                 # the six, fixed order
SEED: int = 42
DEV_FRAC: float = 0.10
FROZEN_BERT_NPZ: Path             # results/predictions/final_bert.npz
THRESHOLD_GRID                   # np.arange(0.05, 0.96, 0.01)
```

### `src/metrics.py` (fixed)
```python
tune_thresholds(y_true, y_prob, grid=THRESHOLD_GRID) -> np.ndarray  # per-label, maximize F1
compute(y_true, y_prob, thresholds, labels=LABELS) -> dict
# dict keys: accuracy, binary_accuracy_mean, macro_f1, micro_f1, mean_roc_auc,
#            thresholds: {label: float}, per_label: {label: {...}}, confusion: {label: [tn,fp,fn,tp]},
#            support: {label: int}, n: int
```

### `src/tfidf.py` (method1 agent)
```python
class TfidfToxicity:
    def fit(self, df: pd.DataFrame) -> "TfidfToxicity"
    def predict_proba(self, texts: Sequence[str]) -> np.ndarray   # (n, 6)
    def save(self, path: Path) -> None
    @classmethod
    def load(cls, path: Path) -> "TfidfToxicity"
```
CLI:
```
python -m src.tfidf --mode dev   --out results/tfidf_dev.json
python -m src.tfidf --mode final --out results/tfidf_test.json
python -m src.tfidf --mode fit   --save artifacts/tfidf_lr.joblib
```
`--mode dev` fits on train, tunes thresholds on dev, writes dev metrics + chosen config.
`--mode final` refits on train with the chosen config, applies the dev thresholds to test, scores once,
writes test metrics. Never look at test labels in `--mode dev`.

### `src/bert_frozen.py` (evaluation agent)
```python
load_run(path) -> dict          # ids, labels, probs, thresholds, config, labels_order
CLI: python -m src.bert_frozen --npz results/predictions/final_bert.npz --out results/bert_test.json
```
Writes dev metrics (threshold check) and test metrics from the frozen arrays only.

### `src/evaluate.py` (evaluation agent)
```python
score_methods(tfidf_json, bert_json) -> dict      # side-by-side on identical rows
CLI: python -m src.evaluate --tfidf results/tfidf_test.json --bert results/bert_test.json \
         --out results/final_test.json
```
Asserts the two methods were scored on the same `n` and the same ids; refuses to write if not.

### `src/inference.py` (notebook agent)
```python
class Predictor:
    @classmethod
    def load(cls, path: Path) -> "Predictor"
    def predict(self, text: str) -> dict
# returns {"text": str, "labels": {label: {"p": float, "on": bool}}, "flagged": [labels]}
# empty / whitespace-only input: raise ValueError("Type a comment first ...") — caller-friendly text,
# and the notebook must catch it and print the message instead of a traceback.
```
CLI: `python -m src.inference --text "..."`.

## 6. Result JSON schema (every file in `results/`)

```json
{
  "run_name": "tfidf_dev",
  "method": "tfidf_logreg | bert_frozen",
  "created_at": "2026-11-29T18:00:00+00:00",
  "split": "dev | test",
  "n": 15930,
  "config": {"...": "what was fitted and with which settings"},
  "env": {"python": "3.14", "sklearn": "1.9.1", "torch": "not used", "device": "cpu"},
  "metrics": { "accuracy": 0.0, "binary_accuracy_mean": 0.0, "macro_f1": 0.0,
               "micro_f1": 0.0, "mean_roc_auc": 0.0,
               "thresholds": {}, "per_label": {}, "confusion": {} },
  "notes": "free text, provenance, anything a reader must know"
}
```

Numbers are written by code from arrays, never typed by hand.

## 7. Constraints

- **CPU only.** No GPU, no `torch.cuda`, no Modal, no Colab calls.
- **No package installs.** Available: numpy, pandas, sklearn 1.9, scipy, pyarrow, matplotlib,
  nbformat, torch 2.10 (unused for Method 2), transformers 5.19 (unused).
- **No `pytest`.** Tests are plain scripts: `python tests/test_x.py`, `assert`-based, exit non-zero on
  failure, print `OK <name>` on success.
- **No git commands.** The integrating agent commits.
- **No training of Method 2.** Restated because it is the one rule that cannot be undone.
- Keep runtime sane: measure on a 5,000-row subsample first, then run the full fit. If a step exceeds
  ~15 minutes, reduce it (fewer features, no char n-grams) and record the reduction in the result
  JSON `notes` and in your report.
