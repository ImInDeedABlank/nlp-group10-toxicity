"""Plain assert tests for Method 1 (TF-IDF + one-vs-rest logistic regression).

Run with:  python tests/test_tfidf.py
No pytest, no real data: a small synthetic DataFrame is enough to check the API,
persistence and the graceful-failure paths.
"""

from __future__ import annotations

import sys
import tempfile
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.tfidf as tfidf_module  # noqa: E402
from src.config import LABELS  # noqa: E402
from src.tfidf import (  # noqa: E402
    DEFAULT_C_GRID,
    TfidfToxicity,
    _model_from_config,
    main,
    run_dev,
    run_final,
    run_fit,
)

N_ROWS = 200


def synthetic_frame(n: int = N_ROWS, seed: int = 0) -> pd.DataFrame:
    """~200 varied rows with both classes present in every label column."""
    rng = np.random.default_rng(seed)
    vocab = [f"token{i}" for i in range(40)]
    texts = [
        " ".join(rng.choice(vocab, size=int(rng.integers(3, 9)), replace=True).tolist())
        for _ in range(n)
    ]
    labels = rng.integers(0, 2, size=(n, len(LABELS))).astype(np.int8)
    labels[0, :] = 0
    labels[1, :] = 1
    frame = pd.DataFrame({"id": [f"s{i}" for i in range(n)], "text": texts})
    for j, label in enumerate(LABELS):
        frame[label] = labels[:, j]
    return frame


def main_test() -> None:
    frame = synthetic_frame()
    texts = frame["text"].tolist()

    # Every label column really is binary with both classes.
    for label in LABELS:
        assert set(np.unique(frame[label].to_numpy())) == {0, 1}, label

    model = TfidfToxicity(C=1.0)
    # No sklearn FutureWarning: LogisticRegression(n_jobs=...) has no effect since
    # 1.8, warns in 1.9 and is removed in 1.10, so it must not be passed.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert model.fit(frame) is model
    future = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
    assert not future, future
    assert model.n_features_ is not None and model.n_features_ > 0
    assert model.thresholds_.shape == (len(LABELS),)

    proba = model.predict_proba(texts)
    assert proba.shape == (N_ROWS, len(LABELS)), proba.shape
    assert np.isfinite(proba).all(), "non-finite probabilities"
    assert float(proba.min()) >= 0.0 and float(proba.max()) <= 1.0, (
        proba.min(),
        proba.max(),
    )

    # predict_proba accepts a pandas Series as well as a list.
    assert model.predict_proba(frame["text"]).shape == (N_ROWS, len(LABELS))

    # Empty input: (0, 6), no exception.
    empty = model.predict_proba([])
    assert empty.shape == (0, len(LABELS)), empty.shape

    # predict_proba rejects a bare string (a Sequence[str] is required).
    try:
        model.predict_proba("just one document")
    except TypeError:
        pass
    else:  # pragma: no cover - only on regression
        raise AssertionError("predict_proba should reject a bare string")

    # --mode final/fit rebuild the model from the nested blocks that --mode dev
    # writes (config.vectorizer, config.classifier), not from module constants.
    rebuilt = _model_from_config(
        {
            "C": 0.5,
            "vectorizer": {"ngram_range": [1, 1], "min_df": 1, "max_features": 50},
            "classifier": {"solver": "saga", "max_iter": 77, "tol": 1e-3},
        }
    )
    assert rebuilt.C == 0.5
    assert rebuilt.ngram_range == (1, 1), rebuilt.ngram_range
    assert rebuilt.min_df == 1 and rebuilt.max_features == 50
    assert rebuilt.solver == "saga" and rebuilt.max_iter == 77 and rebuilt.tol == 1e-3
    # Older files with settings at the top level still load.
    legacy = _model_from_config({"C": 2.0, "min_df": 2, "max_iter": 300})
    assert legacy.min_df == 2 and legacy.max_iter == 300

    # fit() gives a clear error when a label column is missing.
    try:
        TfidfToxicity().fit(frame.drop(columns=["threat"]))
    except ValueError as exc:
        assert "threat" in str(exc), exc
    else:  # pragma: no cover - only on regression
        raise AssertionError("fit() should reject a frame without all six labels")

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)

        # Save/load round-trip reproduces predictions and thresholds exactly.
        model.thresholds_ = np.array([0.31, 0.42, 0.53, 0.24, 0.65, 0.46], dtype=float)
        artifact = tmpdir / "tfidf_lr.joblib"
        model.save(artifact)
        assert artifact.exists() and artifact.stat().st_size > 0

        # The artifact is a pickled TfidfToxicity: plain joblib.load also works.
        raw = joblib.load(artifact)
        assert isinstance(raw, TfidfToxicity)
        assert raw.thresholds_.shape == (len(LABELS),)

        loaded = TfidfToxicity.load(artifact)
        assert isinstance(loaded, TfidfToxicity)
        assert loaded.C == model.C
        assert loaded.n_features_ == model.n_features_
        np.testing.assert_array_equal(loaded.thresholds_, model.thresholds_)
        np.testing.assert_array_equal(loaded.predict_proba(texts), proba)
        assert loaded.predict_proba([]).shape == (0, len(LABELS))

        # Missing files are rejected with FileNotFoundError, not an obscure crash.
        missing_json = tmpdir / "absent_dev.json"
        try:
            run_final(
                out_path=tmpdir / "x.json",
                dev_results_path=missing_json,
                artifact_path=tmpdir / "x.joblib",
                npz_path=tmpdir / "x.npz",
            )
        except FileNotFoundError as exc:
            assert "absent_dev.json" in str(exc), exc
        else:  # pragma: no cover - only on regression
            raise AssertionError("run_final should reject a missing dev result file")

        try:
            run_fit(artifact_path=tmpdir / "x.joblib", dev_results_path=missing_json)
        except FileNotFoundError as exc:
            assert "absent_dev.json" in str(exc), exc
        else:  # pragma: no cover - only on regression
            raise AssertionError("run_fit should reject a missing dev result file")

        try:
            TfidfToxicity.load(tmpdir / "absent.joblib")
        except FileNotFoundError as exc:
            assert "absent.joblib" in str(exc), exc
        else:  # pragma: no cover - only on regression
            raise AssertionError("load should reject a missing artifact")

        # The CLI reports the missing file as a clean error (exit code 2), no traceback.
        code = main(
            [
                "--mode",
                "final",
                "--dev-results",
                str(missing_json),
                "--out",
                str(tmpdir / "x.json"),
                "--save",
                str(tmpdir / "x.joblib"),
            ]
        )
        assert code == 2, code

        # --mode dev end-to-end on synthetic splits: it must never load test, and
        # its notes must state a reduction when the grid or vocabulary is reduced
        # (SPEC Section 7) instead of claiming the full setup.
        splits = {"train": synthetic_frame(seed=1), "dev": synthetic_frame(seed=2)}

        def fake_load(name: str, columns: list[str]) -> pd.DataFrame:
            assert name in splits, f"--mode dev must not load the {name!r} split"
            return splits[name].loc[:, columns]

        real_load = tfidf_module._load_split
        tfidf_module._load_split = fake_load
        try:
            reduced = run_dev(tmpdir / "dev_reduced.json", c_grid=[1.0], max_features=30)
            full = run_dev(tmpdir / "dev_full.json")
        finally:
            tfidf_module._load_split = real_load

        cfg = reduced["config"]
        assert cfg["c_grid"] == [1.0] and cfg["max_features"] == 30, cfg
        assert cfg["vectorizer"]["max_features"] == 30
        assert cfg["classifier"]["solver"] == "lbfgs", cfg["classifier"]
        assert cfg["test_labels_used"] is False
        assert "Reduced run" in reduced["notes"], reduced["notes"]
        assert "max_features=30" in reduced["notes"], reduced["notes"]
        assert "No reduction" not in reduced["notes"], reduced["notes"]
        assert "inside the 15-minute budget" in reduced["notes"], reduced["notes"]

        assert full["config"]["c_grid"] == list(DEFAULT_C_GRID)
        assert "No reduction" in full["notes"] and "Reduced run" not in full["notes"]

        # The dev file feeds --mode fit, which must rebuild the same settings.
        refit_path = run_fit(tmpdir / "refit.joblib", dev_results_path=tmpdir / "dev_reduced.json")
        refit = TfidfToxicity.load(refit_path)
        assert refit.max_features == 30 and refit.C == 1.0
        expected = [reduced["config"]["thresholds"][lab] for lab in LABELS]
        np.testing.assert_array_equal(refit.thresholds_, np.asarray(expected))


if __name__ == "__main__":
    main_test()
    print("OK test_tfidf")
