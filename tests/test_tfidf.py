"""Plain assert tests for Method 1 (TF-IDF + one-vs-rest logistic regression).

Run with:  python tests/test_tfidf.py
No pytest, no real data: a small synthetic DataFrame is enough to check the API,
persistence and the graceful-failure paths.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import LABELS  # noqa: E402
from src.tfidf import TfidfToxicity, main, run_final, run_fit  # noqa: E402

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
    assert model.fit(frame) is model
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


if __name__ == "__main__":
    main_test()
    print("OK test_tfidf")
