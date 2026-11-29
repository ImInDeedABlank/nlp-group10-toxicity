"""Method 1 - traditional baseline: TF-IDF features + logistic regression.

Design
------
Each of the six labels is an independent binary decision, so the classifier is a
one-vs-rest logistic regression over the same TF-IDF feature space.  ``scikit-learn``
1.9's ``LogisticRegression`` only accepts a 1-D target, so the six one-vs-rest
problems are fitted by ``OneVsRestClassifier`` (the sklearn-native OvR wrapper): one
shared ``LogisticRegression`` specification, six binary fits, ``predict_proba``
returns the ``(n, 6)`` matrix in the fixed ``src.config.LABELS`` order.

Thresholds are *not* part of fitting.  They are tuned on the dev split with
``src.metrics.tune_thresholds`` and stored in ``thresholds_`` (default 0.5), so the
saved artifact carries the exact operating point that scored the test split.

CLI
---
    python -m src.tfidf --mode dev   --out results/tfidf_dev.json
    python -m src.tfidf --mode final --out results/tfidf_test.json
    python -m src.tfidf --mode fit   --save artifacts/tfidf_lr.joblib

``dev`` never loads, let alone reads, the test split.  ``final`` reads the chosen
configuration and dev-tuned thresholds from ``results/tfidf_dev.json``, refits on
train, applies those thresholds to test and scores it exactly once.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from .config import (
    ARTIFACTS_DIR,
    LABELS,
    PREDICTIONS_DIR,
    PROCESSED_DIR,
    RESULTS_DIR,
    ROOT,
    SEED,
)
from .metrics import compute, summary_line, tune_thresholds

# --------------------------------------------------------------------------- #
# Fixed paths and experiment defaults
# --------------------------------------------------------------------------- #

TFIDF_DEV_JSON = RESULTS_DIR / "tfidf_dev.json"
TFIDF_TEST_JSON = RESULTS_DIR / "tfidf_test.json"
TFIDF_TEST_NPZ = PREDICTIONS_DIR / "tfidf_test.npz"
TFIDF_ARTIFACT = ARTIFACTS_DIR / "tfidf_lr.joblib"

#: The artifact is loaded by the "Try it" demo, so it must stay small.
MAX_ARTIFACT_BYTES = 25 * 1024 * 1024

#: Small grid for the inverse regularisation strength.  The dev run evaluates every
#: candidate with its own dev-tuned thresholds; the best dev macro-F1 wins.
DEFAULT_C_GRID: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)

#: ``None`` keeps the full ``min_df=3`` word 1-2 gram vocabulary (367,612 terms on
#: train, ~21 MB compressed artifact).  Only lowered if the size/time budget is hit.
DEFAULT_MAX_FEATURES: int | None = None

NGRAM_RANGE: tuple[int, int] = (1, 2)
MIN_DF = 3
SUBLINEAR_TF = True
STRIP_ACCENTS = "unicode"
LOWERCASE = True
MAX_ITER = 1000
TOL = 1e-4
SOLVER = "lbfgs"


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _rel(path: Path) -> str:
    """Path as written in result JSON: relative to the repository root when possible."""
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _env() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": "not used",
        "device": "cpu",
    }


def _as_texts(texts: Sequence[str]) -> list[str]:
    """Normalise an arbitrary sequence of strings (Series/list) for the vectoriser."""
    if isinstance(texts, str):
        raise TypeError(
            "predict_proba expects a sequence of strings, not a single string; "
            "pass [text] for one document."
        )
    out: list[str] = []
    for value in texts:
        if value is None:
            out.append("")
            continue
        try:
            if pd.isna(value):
                out.append("")
                continue
        except (TypeError, ValueError):
            pass
        out.append(str(value))
    return out


def _load_split(name: str, columns: list[str]) -> pd.DataFrame:
    """Read one frozen split.  Only the requested columns are loaded."""
    path = PROCESSED_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"processed split not found: {path}. Run `python -m src.data` first."
        )
    return pd.read_parquet(path, columns=columns)


def _read_json(path: Path, *, hint: str) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"required file not found: {path}. {hint}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=True)
    path.write_text(text + "\n", encoding="utf-8")


def _artefact_megabytes(path: Path) -> float:
    return Path(path).stat().st_size / 1e6


def _feature_set_note(model: "TfidfToxicity") -> str:
    """Describe the feature set from the model's own settings, not from constants."""
    lo, hi = model.ngram_range
    cap = (
        "no cap (full vocabulary)"
        if model.max_features is None
        else f"max_features={model.max_features:,}"
    )
    size = "unknown" if model.n_features_ is None else f"{model.n_features_:,}"
    return (
        f"word {lo}-{hi} grams (TfidfVectorizer ngram_range=({lo}, {hi})), "
        f"min_df={model.min_df}, sublinear_tf={model.sublinear_tf}, "
        f"strip_accents={model.strip_accents!r}, lowercase={model.lowercase}, "
        f"{cap}; {size} features on train. No character n-grams (never used)."
    )


#: SPEC Section 7: a step over ~15 minutes must be reduced and the reduction recorded.
RUNTIME_BUDGET_SECONDS = 15 * 60


def _scope_note(max_features: int | None, c_grid: Sequence[float] | None) -> str:
    """State whether this run used the full setup or a reduced one (SPEC Section 7)."""
    grid = None if c_grid is None else [float(c) for c in c_grid]
    full_grid = grid is None or tuple(grid) == DEFAULT_C_GRID
    if max_features is None and full_grid:
        return (
            "No reduction: full min_df vocabulary and the default "
            f"{len(DEFAULT_C_GRID)}-point C grid {list(DEFAULT_C_GRID)}; "
            "no features or candidates were dropped."
        )
    parts = []
    if max_features is not None:
        parts.append(f"vocabulary capped at max_features={max_features:,}")
    if not full_grid:
        parts.append(f"C grid {grid} instead of the default {list(DEFAULT_C_GRID)}")
    return "Reduced run: " + "; ".join(parts) + "."


def _budget_note(total_seconds: float) -> str:
    inside = total_seconds <= RUNTIME_BUDGET_SECONDS
    return (
        f"Total {total_seconds:.1f}s, "
        + ("inside" if inside else "OVER")
        + f" the {RUNTIME_BUDGET_SECONDS // 60}-minute budget."
    )


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #


class TfidfToxicity:
    """TF-IDF + one-vs-rest logistic regression for the six Jigsaw labels.

    ``predict_proba`` returns raw per-label probabilities ``(n, 6)`` in the fixed
    ``LABELS`` order; thresholding is the caller's job (``thresholds_`` holds the
    dev-tuned operating point of a fitted/saved model).
    """

    def __init__(
        self,
        C: float = 1.0,
        *,
        max_features: int | None = DEFAULT_MAX_FEATURES,
        ngram_range: tuple[int, int] = NGRAM_RANGE,
        min_df: int = MIN_DF,
        sublinear_tf: bool = SUBLINEAR_TF,
        strip_accents: str = STRIP_ACCENTS,
        lowercase: bool = LOWERCASE,
        max_iter: int = MAX_ITER,
        tol: float = TOL,
        solver: str = SOLVER,
    ) -> None:
        self.C = float(C)
        self.max_features = max_features
        self.ngram_range = tuple(ngram_range)
        self.min_df = int(min_df)
        self.sublinear_tf = bool(sublinear_tf)
        self.strip_accents = strip_accents
        self.lowercase = bool(lowercase)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.solver = solver

        self.vectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            sublinear_tf=self.sublinear_tf,
            strip_accents=self.strip_accents,
            lowercase=self.lowercase,
            max_features=self.max_features,
        )
        # One shared LogisticRegression specification; OneVsRestClassifier fits the
        # six binary problems internally and predict_proba returns (n, 6).
        # LogisticRegression gets no n_jobs: it has no effect since sklearn 1.8, warns
        # in 1.9 and is removed in 1.10. Parallelism (none) is set on the wrapper.
        self.classifier = OneVsRestClassifier(
            LogisticRegression(
                C=self.C,
                solver=self.solver,
                max_iter=self.max_iter,
                tol=self.tol,
                random_state=SEED,
            ),
            n_jobs=1,
        )
        self.thresholds_ = np.full(len(LABELS), 0.5, dtype=float)
        self.n_features_: int | None = None

    # -- sklearn-friendly config -------------------------------------------------

    def get_config(self) -> dict[str, Any]:
        return {
            "C": self.C,
            "max_features": self.max_features,
            "ngram_range": list(self.ngram_range),
            "min_df": self.min_df,
            "sublinear_tf": self.sublinear_tf,
            "strip_accents": self.strip_accents,
            "lowercase": self.lowercase,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "solver": self.solver,
            "n_features": self.n_features_,
            "labels": list(LABELS),
        }

    @property
    def thresholds(self) -> np.ndarray:
        """Alias for ``thresholds_``."""
        return self.thresholds_

    # -- core API ----------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "TfidfToxicity":
        """Vectorise ``df['text']`` and fit the six one-vs-rest logistic regressions."""
        missing = [c for c in ("text", *LABELS) if c not in df.columns]
        if missing:
            raise ValueError(f"fit() needs columns {missing}; got {list(df.columns)}")
        if len(df) == 0:
            raise ValueError("fit() received an empty DataFrame")

        texts = _as_texts(df["text"])
        y = np.asarray(df.loc[:, LABELS].to_numpy(), dtype=np.int8)
        if y.shape != (len(texts), len(LABELS)):
            raise ValueError(f"unexpected label matrix shape: {y.shape}")
        if not np.isin(y, (0, 1)).all():
            raise ValueError("label columns must be binary 0/1")

        X = self.vectorizer.fit_transform(texts)
        if X.shape[1] == 0:
            raise ValueError(
                "TF-IDF vocabulary is empty; check the text column (or lower min_df)."
            )
        self.classifier.fit(X, y)
        self.n_features_ = int(X.shape[1])
        return self

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Per-label probability matrix ``(n, 6)`` in ``LABELS`` order."""
        rows = _as_texts(texts)
        if not rows:
            return np.zeros((0, len(LABELS)), dtype=float)
        X = self.vectorizer.transform(rows)
        proba = np.asarray(self.classifier.predict_proba(X), dtype=float)
        if proba.shape != (len(rows), len(LABELS)):
            raise ValueError(
                f"predict_proba returned {proba.shape}, expected {(len(rows), len(LABELS))}"
            )
        return np.clip(proba, 0.0, 1.0)

    # -- persistence -------------------------------------------------------------

    def save(self, path: Path) -> None:
        """Persist the whole fitted object (vectoriser + classifier + thresholds).

        The artifact is a pickled :class:`TfidfToxicity`, so both
        ``TfidfToxicity.load(path)`` and a plain ``joblib.load(path)`` return a
        ready-to-use model with ``thresholds_`` restored.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.saved_at_ = _now_iso()
        joblib.dump(self, path, compress=3)

    @classmethod
    def load(cls, path: Path) -> "TfidfToxicity":
        """Inverse of :meth:`save`; predictions match the saved model exactly."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"model artifact not found: {path}. Run `python -m src.tfidf --mode final` "
                "(or `--mode fit`) first."
            )
        bundle = joblib.load(path)
        if isinstance(bundle, cls):
            bundle.thresholds_ = np.asarray(bundle.thresholds_, dtype=float)
            if bundle.thresholds_.shape != (len(LABELS),):
                raise ValueError(
                    f"artifact thresholds have shape {bundle.thresholds_.shape}, "
                    f"expected {(len(LABELS),)}"
                )
            return bundle
        if not isinstance(bundle, dict) or "vectorizer" not in bundle:
            raise ValueError(f"{path} is not a TfidfToxicity artifact")
        # Backward compatibility with the early dict bundle format.
        cfg = bundle.get("config", {})
        obj = cls(
            C=float(cfg.get("C", 1.0)),
            max_features=cfg.get("max_features"),
            ngram_range=tuple(cfg.get("ngram_range", NGRAM_RANGE)),
            min_df=int(cfg.get("min_df", MIN_DF)),
            sublinear_tf=bool(cfg.get("sublinear_tf", SUBLINEAR_TF)),
            strip_accents=str(cfg.get("strip_accents", STRIP_ACCENTS)),
            lowercase=bool(cfg.get("lowercase", LOWERCASE)),
            max_iter=int(cfg.get("max_iter", MAX_ITER)),
            tol=float(cfg.get("tol", TOL)),
            solver=str(cfg.get("solver", SOLVER)),
        )
        obj.vectorizer = bundle["vectorizer"]
        obj.classifier = bundle["classifier"]
        obj.thresholds_ = np.asarray(
            bundle.get("thresholds", np.full(len(LABELS), 0.5)), dtype=float
        )
        if obj.thresholds_.shape != (len(LABELS),):
            raise ValueError(
                f"artifact thresholds have shape {obj.thresholds_.shape}, "
                f"expected {(len(LABELS),)}"
            )
        obj.n_features_ = bundle.get("n_features")
        if obj.n_features_ is None:
            obj.n_features_ = int(bundle["vectorizer"].transform(["x"]).shape[1])
        return obj


# --------------------------------------------------------------------------- #
# Fitting/experiment plumbing shared by the CLI modes
# --------------------------------------------------------------------------- #


def _model_from_config(cfg: dict[str, Any]) -> TfidfToxicity:
    """Rebuild the exact model that ``--mode dev`` selected.

    ``run_dev`` records the vectoriser settings under ``config.vectorizer`` and the
    classifier settings under ``config.classifier``.  Those nested blocks win, then
    any top-level key (older files), then the module default.  Reading only the top
    level (as before) silently fell back to the module constants, so a change to a
    constant between the dev and final runs would have refitted a different model
    than the one whose thresholds were tuned.
    """
    vec = cfg.get("vectorizer") or {}
    clf = cfg.get("classifier") or {}

    def pick(block: dict[str, Any], key: str, default: Any) -> Any:
        if key in block:
            return block[key]
        return cfg.get(key, default)

    return TfidfToxicity(
        C=float(cfg["C"]),
        max_features=pick(vec, "max_features", DEFAULT_MAX_FEATURES),
        ngram_range=tuple(pick(vec, "ngram_range", NGRAM_RANGE)),
        min_df=int(pick(vec, "min_df", MIN_DF)),
        sublinear_tf=bool(pick(vec, "sublinear_tf", SUBLINEAR_TF)),
        strip_accents=pick(vec, "strip_accents", STRIP_ACCENTS),
        lowercase=bool(pick(vec, "lowercase", LOWERCASE)),
        max_iter=int(pick(clf, "max_iter", MAX_ITER)),
        tol=float(pick(clf, "tol", TOL)),
        solver=str(pick(clf, "solver", SOLVER)),
    )


def _thresholds_from_config(
    payload: dict[str, Any], source: Path
) -> tuple[dict[str, Any], np.ndarray]:
    """Validate a dev result file and return its config plus thresholds array."""
    cfg = payload.get("config")
    if not isinstance(cfg, dict) or "C" not in cfg:
        raise ValueError(
            f"{source} does not look like a `--mode dev` result "
            "(missing config.C). Re-run `python -m src.tfidf --mode dev`."
        )
    threshold_map = cfg.get("thresholds")
    if not isinstance(threshold_map, dict):
        raise ValueError(
            f"{source} has no config.thresholds. Re-run `python -m src.tfidf --mode dev`."
        )
    missing = [lab for lab in LABELS if lab not in threshold_map]
    if missing:
        raise ValueError(f"{source} config.thresholds is missing labels {missing}")
    thresholds = np.asarray([float(threshold_map[lab]) for lab in LABELS], dtype=float)
    if not np.all((thresholds > 0.0) & (thresholds < 1.0)):
        raise ValueError(f"{source} has thresholds outside (0, 1): {thresholds}")
    return cfg, thresholds


# --------------------------------------------------------------------------- #
# CLI modes
# --------------------------------------------------------------------------- #


def run_dev(
    out_path: Path = TFIDF_DEV_JSON,
    *,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    max_features: int | None = DEFAULT_MAX_FEATURES,
) -> dict[str, Any]:
    """Fit on train, select C and tune thresholds on dev only, write dev metrics."""
    t_start = time.perf_counter()
    grid = [float(c) for c in c_grid]
    if not grid:
        raise ValueError("c_grid must not be empty")

    # Only train and dev are loaded: the test split is never touched in dev mode.
    train_df = _load_split("train", ["text", *LABELS])
    dev_df = _load_split("dev", ["text", *LABELS])
    y_train = train_df[LABELS].to_numpy(dtype=np.int8)
    y_dev = dev_df[LABELS].to_numpy(dtype=np.int8)

    # One fitted feature space shared by every C candidate, so the comparison is
    # purely about the regularisation constant.
    base = TfidfToxicity(C=grid[0], max_features=max_features)
    t0 = time.perf_counter()
    X_train = base.vectorizer.fit_transform(_as_texts(train_df["text"]))
    n_features = int(X_train.shape[1])
    base.n_features_ = n_features
    vectorize_seconds = time.perf_counter() - t0

    candidates: list[dict[str, Any]] = []
    for C in grid:
        model = TfidfToxicity(C=C, max_features=max_features)
        model.vectorizer = base.vectorizer  # same fitted feature space
        model.n_features_ = n_features

        t0 = time.perf_counter()
        model.classifier.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        dev_proba = model.predict_proba(dev_df["text"])
        predict_seconds = time.perf_counter() - t0

        # Same procedure for every candidate: thresholds on dev, score on dev.
        thresholds = tune_thresholds(y_dev, dev_proba)
        metrics = compute(y_dev, dev_proba, thresholds)
        candidates.append(
            {
                "C": C,
                "thresholds": thresholds,
                "metrics": metrics,
                "fit_seconds": fit_seconds,
                "predict_seconds": predict_seconds,
            }
        )
        print(
            f"  C={C:<4g} dev {summary_line(metrics)} | "
            f"fit {fit_seconds:.1f}s | thresholds "
            + ", ".join(f"{t:.2f}" for t in thresholds)
        )

    # Highest dev macro-F1 wins; exact ties go to the smaller C (simpler model).
    best = sorted(candidates, key=lambda c: (-c["metrics"]["macro_f1"], c["C"]))[0]
    thresholds = np.asarray(best["thresholds"], dtype=float)
    threshold_map = {lab: float(thresholds[i]) for i, lab in enumerate(LABELS)}
    metrics = best["metrics"]
    total_seconds = time.perf_counter() - t_start

    grid_results = [
        {
            "C": c["C"],
            "macro_f1": c["metrics"]["macro_f1"],
            "micro_f1": c["metrics"]["micro_f1"],
            "accuracy": c["metrics"]["accuracy"],
            "binary_accuracy_mean": c["metrics"]["binary_accuracy_mean"],
            "mean_roc_auc": c["metrics"]["mean_roc_auc"],
            "thresholds": {lab: float(c["thresholds"][i]) for i, lab in enumerate(LABELS)},
            "fit_seconds": round(c["fit_seconds"], 2),
        }
        for c in candidates
    ]

    config = {
        "model": "TfidfVectorizer + OneVsRestClassifier(LogisticRegression)",
        "feature_set": _feature_set_note(base),
        "vectorizer": {
            "ngram_range": list(base.ngram_range),
            "min_df": base.min_df,
            "sublinear_tf": base.sublinear_tf,
            "strip_accents": base.strip_accents,
            "lowercase": base.lowercase,
            "max_features": base.max_features,
        },
        "classifier": {
            "solver": base.solver,
            "max_iter": base.max_iter,
            "tol": base.tol,
            "random_state": SEED,
        },
        "max_features": max_features,
        "n_features": n_features,
        "C": float(best["C"]),
        "c_grid": grid,
        "selection_metric": (
            "dev macro-F1; every candidate scored with its own dev-tuned thresholds "
            "(src.metrics.tune_thresholds)"
        ),
        "thresholds": threshold_map,
        "thresholds_tuned_on": "dev",
        "labels": list(LABELS),
        "n_train": int(len(train_df)),
        "n_dev": int(len(dev_df)),
        "grid_results": grid_results,
        "timings_seconds": {
            "vectorizer_fit": round(vectorize_seconds, 2),
            "total": round(total_seconds, 2),
        },
        "test_labels_used": False,
    }

    notes = (
        "Method 1 baseline. Feature set: "
        + _feature_set_note(base)
        + f" Classifier: one-vs-rest logistic regression, solver={base.solver}, "
        f"max_iter={base.max_iter}, tol={base.tol:g}, C chosen by dev macro-F1 from C in "
        + str(grid)
        + f"; chosen C={best['C']:g}. Thresholds were tuned on the dev split only "
        "(src.metrics.tune_thresholds, per label, THRESHOLD_GRID); every C candidate "
        "was evaluated with its own dev-tuned thresholds. The test split was never "
        "loaded or read in --mode dev. "
        f"Timings: vectorizer fit {vectorize_seconds:.1f}s, six-label fits "
        + ", ".join(f"C={c['C']:g}:{c['fit_seconds']:.1f}s" for c in candidates)
        + ", dev scoring included. "
        + _budget_note(total_seconds)
        + " "
        + _scope_note(max_features, grid)
    )

    payload = {
        "run_name": "tfidf_dev",
        "method": "tfidf_logreg",
        "created_at": _now_iso(),
        "split": "dev",
        "n": int(len(dev_df)),
        "config": config,
        "env": _env(),
        "metrics": metrics,
        "notes": notes,
    }
    _write_json(out_path, payload)
    print(f"wrote {_rel(out_path)}")
    return payload


def run_final(
    out_path: Path = TFIDF_TEST_JSON,
    *,
    dev_results_path: Path = TFIDF_DEV_JSON,
    artifact_path: Path = TFIDF_ARTIFACT,
    npz_path: Path = TFIDF_TEST_NPZ,
) -> dict[str, Any]:
    """Refit on train with the dev-chosen C, score test once, save model + predictions."""
    t_start = time.perf_counter()
    dev_payload = _read_json(
        dev_results_path,
        hint="Run `python -m src.tfidf --mode dev` first to choose C and tune thresholds.",
    )
    cfg, thresholds = _thresholds_from_config(dev_payload, Path(dev_results_path))

    train_df = _load_split("train", ["text", *LABELS])
    test_df = _load_split("test", ["id", "text", *LABELS])

    model = _model_from_config(cfg)
    t0 = time.perf_counter()
    model.fit(train_df)
    fit_seconds = time.perf_counter() - t0
    model.thresholds_ = thresholds

    t0 = time.perf_counter()
    test_proba = model.predict_proba(test_df["text"])
    predict_seconds = time.perf_counter() - t0

    # The one and only look at the test labels: score the frozen predictions once.
    y_test = test_df[LABELS].to_numpy(dtype=np.int8)
    metrics = compute(y_test, test_proba, thresholds)

    # Save the exact object that produced the scores, then prove the round-trip.
    model.save(artifact_path)
    artifact_mb = _artefact_megabytes(artifact_path)
    if artifact_mb > MAX_ARTIFACT_BYTES / 1e6:
        raise RuntimeError(
            f"artifact {artifact_path} is {artifact_mb:.2f} MB, over the 25 MB limit; "
            "lower max_features in a fresh dev+final run so the saved model and the "
            "reported scores stay identical."
        )
    reloaded = TfidfToxicity.load(artifact_path)
    np.testing.assert_array_equal(
        reloaded.predict_proba(test_df["text"]),
        test_proba,
        err_msg="saved artifact does not reproduce the scored test probabilities",
    )

    npz_path = Path(npz_path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        test_ids=np.asarray(test_df["id"].astype(str), dtype=str),
        test_probs=np.asarray(test_proba, dtype=float),
        labels=np.asarray(LABELS, dtype=str),
        thresholds=np.asarray(thresholds, dtype=float),
    )

    total_seconds = time.perf_counter() - t_start
    threshold_map = {lab: float(thresholds[i]) for i, lab in enumerate(LABELS)}
    config = {
        "model": "TfidfVectorizer + OneVsRestClassifier(LogisticRegression)",
        "feature_set": _feature_set_note(model),
        "vectorizer": {
            "ngram_range": list(model.ngram_range),
            "min_df": model.min_df,
            "sublinear_tf": model.sublinear_tf,
            "strip_accents": model.strip_accents,
            "lowercase": model.lowercase,
            "max_features": model.max_features,
        },
        "classifier": {
            "solver": model.solver,
            "max_iter": model.max_iter,
            "tol": model.tol,
            "random_state": SEED,
        },
        "max_features": model.max_features,
        "n_features": model.n_features_,
        "C": float(cfg["C"]),
        "thresholds": threshold_map,
        "thresholds_source": _rel(Path(dev_results_path)),
        "thresholds_tuned_on": "dev (never on test)",
        "labels": list(LABELS),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "artifact": _rel(Path(artifact_path)),
        "artifact_mb": round(artifact_mb, 2),
        "predictions_npz": _rel(npz_path),
        "timings_seconds": {
            "fit": round(fit_seconds, 2),
            "predict": round(predict_seconds, 2),
            "total": round(total_seconds, 2),
        },
    }

    notes = (
        "Method 1 baseline: TF-IDF word n-grams + one-vs-rest logistic regression. "
        + _feature_set_note(model)
        + f" Chosen C={cfg['C']:g} (selected on dev macro-F1 in --mode dev). "
        "Thresholds were tuned on dev only and applied unchanged to test; the test split "
        "was scored once with src.metrics.compute. "
        "The saved artifact is the exact fitted object that produced these probabilities "
        "(same C, same vectoriser); it was reloaded and its test probabilities asserted "
        "equal to the scored ones. "
        f"Timings: fit {fit_seconds:.1f}s, test predict {predict_seconds:.1f}s. "
        + _budget_note(total_seconds)
        + f" Artifact {artifact_mb:.2f} MB compressed (< 25 MB). "
        + _scope_note(model.max_features, cfg.get("c_grid"))
    )

    payload = {
        "run_name": "tfidf_test",
        "method": "tfidf_logreg",
        "created_at": _now_iso(),
        "split": "test",
        "n": int(len(test_df)),
        "config": config,
        "env": _env(),
        "metrics": metrics,
        "notes": notes,
    }
    _write_json(out_path, payload)

    print(f"artifact {_rel(Path(artifact_path))} ({artifact_mb:.2f} MB)")
    print(f"predictions {_rel(npz_path)}")
    print(f"wrote {_rel(out_path)}")
    return payload


def run_fit(
    artifact_path: Path = TFIDF_ARTIFACT,
    *,
    dev_results_path: Path = TFIDF_DEV_JSON,
) -> Path:
    """Fit on train with the dev-chosen C and save the artifact (no test access)."""
    dev_payload = _read_json(
        dev_results_path,
        hint="Run `python -m src.tfidf --mode dev` first to choose C and tune thresholds.",
    )
    cfg, thresholds = _thresholds_from_config(dev_payload, Path(dev_results_path))

    train_df = _load_split("train", ["text", *LABELS])
    model = _model_from_config(cfg)
    model.fit(train_df)
    model.thresholds_ = thresholds
    model.save(artifact_path)

    artifact_mb = _artefact_megabytes(artifact_path)
    if artifact_mb > MAX_ARTIFACT_BYTES / 1e6:
        raise RuntimeError(
            f"artifact {artifact_path} is {artifact_mb:.2f} MB, over the 25 MB limit; "
            "lower max_features and re-run dev+final."
        )
    print(
        f"fit: C={model.C:g}  features={model.n_features_}  "
        f"thresholds={', '.join(f'{t:.2f}' for t in model.thresholds_)}"
    )
    print(f"artifact {_rel(Path(artifact_path))} ({artifact_mb:.2f} MB)")
    return Path(artifact_path)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _parse_c_grid(value: str) -> list[float]:
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("--c-grid needs at least one value")
    return [float(p) for p in parts]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.tfidf",
        description="Method 1 baseline: TF-IDF + one-vs-rest logistic regression.",
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=("dev", "final", "fit"),
        help="dev: fit+tune on dev | final: refit, score test once | fit: save artifact",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="result JSON path (default: results/tfidf_dev.json or results/tfidf_test.json)",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=TFIDF_ARTIFACT,
        help="artifact path for --mode fit/final (default: artifacts/tfidf_lr.joblib)",
    )
    parser.add_argument(
        "--dev-results",
        type=Path,
        default=TFIDF_DEV_JSON,
        help="dev result JSON that holds the chosen C and thresholds",
    )
    parser.add_argument(
        "--npz",
        type=Path,
        default=TFIDF_TEST_NPZ,
        help="test prediction npz for --mode final",
    )
    parser.add_argument(
        "--c-grid",
        type=_parse_c_grid,
        default=None,
        help="comma-separated C candidates for --mode dev (default: 0.5,1,2,4)",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=DEFAULT_MAX_FEATURES,
        help="TF-IDF vocabulary cap (default: full min_df=3 vocabulary)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.mode == "dev":
            payload = run_dev(
                args.out or TFIDF_DEV_JSON,
                c_grid=args.c_grid or DEFAULT_C_GRID,
                max_features=args.max_features,
            )
            print(
                f"dev: C={payload['config']['C']:g}  "
                f"features={payload['config']['n_features']}  "
                + summary_line(payload["metrics"])
            )
        elif args.mode == "final":
            payload = run_final(
                args.out or TFIDF_TEST_JSON,
                dev_results_path=args.dev_results,
                artifact_path=args.save,
                npz_path=args.npz,
            )
            print("test: " + summary_line(payload["metrics"]))
        else:
            run_fit(args.save, dev_results_path=args.dev_results)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
