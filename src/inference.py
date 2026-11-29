"""User-facing inference: load a fitted Method 1 model and classify one comment.

This is the only place that turns a saved model into labels a person can read.
It deliberately does **no** training, no threshold search and no file writing:
it loads ``artifacts/tfidf_lr.joblib`` (the saved :class:`src.tfidf.TfidfToxicity`
bundle) and applies the thresholds that were tuned on the dev split and stored
inside that bundle.

Every decision is per label and independent, exactly as in ``src.metrics``:
``on = p >= threshold[label]``.  The six labels always come out in the fixed
order from :mod:`src.config`.

Command line
------------
>>> python -m src.inference --text "you are an idiot"
>>> python -m src.inference --text "have a nice day" --path artifacts/tfidf_lr.joblib

The command prints one row per label with the probability rounded to three
decimals, then the flagged labels -- or ``no label above threshold`` when the
comment is clean.  Empty input prints the caller-friendly message instead of a
traceback and exits with status 2.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .config import ARTIFACTS_DIR, LABELS

#: Exact message the notebook and CLI show for empty / whitespace-only input.
EMPTY_MESSAGE = "Type a comment first - the box is empty."

#: Where ``python -m src.tfidf --mode fit --save artifacts/tfidf_lr.joblib`` puts the model.
DEFAULT_ARTIFACT = ARTIFACTS_DIR / "tfidf_lr.joblib"

#: Attribute names checked in order for the model's six dev-tuned thresholds.
_THRESHOLD_ATTRS = ("thresholds_", "thresholds", "thr_", "thr")


def _load_model(path: Path) -> Any:
    """Read the joblib artifact, translating load failures into clear messages.

    ``TfidfToxicity.save`` writes a *bundle dict* (vectoriser, classifier,
    config, thresholds), so the loaded object is normally a dict rather than an
    instance.  Rebuilding it is delegated to :meth:`src.tfidf.TfidfToxicity.load`,
    the canonical inverse of ``save`` -- duplicating that logic here would let
    the two drift apart.  A directly pickled model object is also accepted.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"model artifact not found: {path}\n"
            "Build it with:\n"
            "    python -m src.tfidf --mode fit --save artifacts/tfidf_lr.joblib"
        )

    try:
        import joblib  # imported lazily so importing this module stays cheap
    except ImportError as exc:  # pragma: no cover - joblib ships with the project env
        raise RuntimeError("joblib is required to load the inference artifact") from exc

    try:
        loaded = joblib.load(path)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"could not load {path.name}: the artifact references a module that is "
            f"not importable here ({exc.name!r}). Run from the repository root, e.g.\n"
            "    python -m src.inference --text \"...\""
        ) from exc

    if hasattr(loaded, "predict_proba"):
        return loaded

    if isinstance(loaded, dict) and "vectorizer" in loaded and "classifier" in loaded:
        try:
            from .tfidf import TfidfToxicity
        except ImportError as exc:  # pragma: no cover - src/tfidf.py is part of the repo
            raise RuntimeError(
                f"could not rebuild {path.name}: src.tfidf is not importable ({exc}). "
                "Run from the repository root."
            ) from exc
        return TfidfToxicity.load(path)

    if isinstance(loaded, dict):
        kind = "a dict with keys " + str(sorted(loaded))
    else:
        kind = type(loaded).__name__
    raise TypeError(
        f"{path.name} is not a usable Method 1 artifact ({kind}); expected the bundle "
        "written by TfidfToxicity.save or a TfidfToxicity object"
    )


def _resolve_thresholds(model: Any) -> tuple[np.ndarray, str]:
    """Return (six thresholds, human-readable source) from the stored model."""
    for name in _THRESHOLD_ATTRS:
        if not hasattr(model, name):
            continue
        values = np.asarray(getattr(model, name), dtype=float).ravel()
        if values.size != len(LABELS):
            raise ValueError(
                f"artifact attribute {name!r} has {values.size} thresholds, "
                f"expected {len(LABELS)} (one per label)"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"artifact attribute {name!r} contains non-finite thresholds")
        return values, name

    # A model saved before dev tuning has no threshold vector: fall back to the
    # neutral 0.5 cut-off and report that clearly through ``threshold_source``.
    return (
        np.full(len(LABELS), 0.5, dtype=float),
        "no stored thresholds in artifact - falling back to 0.5",
    )


def _require_text(text: Any) -> str:
    """Validate one comment and return its stripped form."""
    if text is None:
        raise ValueError(EMPTY_MESSAGE)
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    stripped = text.strip()
    if not stripped:
        raise ValueError(EMPTY_MESSAGE)
    return stripped


class Predictor:
    """A loaded Method 1 model plus the thresholds it was tuned with.

    >>> p = Predictor.load("artifacts/tfidf_lr.joblib")
    >>> out = p.predict("thanks, that helps a lot")
    >>> out["flagged"]
    []
    """

    def __init__(
        self,
        model: Any,
        thresholds: np.ndarray,
        source: Path | str | None = None,
        threshold_source: str = "",
    ) -> None:
        self.model = model
        self.thresholds = np.asarray(thresholds, dtype=float).ravel()
        if self.thresholds.size != len(LABELS):
            raise ValueError(f"expected {len(LABELS)} thresholds, got {self.thresholds.size}")
        self.labels = list(LABELS)
        self.source = Path(source) if source is not None else None
        self.threshold_source = threshold_source

    @classmethod
    def load(cls, path: Path | str | None = None) -> "Predictor":
        """Load the joblib artifact written by Method 1.

        Raises
        ------
        FileNotFoundError
            With the command that builds the artifact, so a missing file is a
            one-line fix rather than a stack trace.
        RuntimeError, TypeError, ValueError
            If the artifact exists but is not a usable ``TfidfToxicity``.
        """
        model = _load_model(DEFAULT_ARTIFACT if path is None else Path(path))
        thresholds, threshold_source = _resolve_thresholds(model)
        return cls(
            model,
            thresholds,
            source=DEFAULT_ARTIFACT if path is None else Path(path),
            threshold_source=threshold_source,
        )

    def predict(self, text: str) -> dict:
        """Classify one comment.

        Returns
        -------
        dict
            ``{"text": str, "labels": {label: {"p": float, "on": bool}},
            "flagged": [label, ...]}`` with the six labels in the fixed order.
            ``on`` is ``p >= threshold[label]``.

        Raises
        ------
        ValueError
            For ``None``, empty or whitespace-only text, with
            :data:`EMPTY_MESSAGE` as the message.
        """
        stripped = _require_text(text)

        proba = np.asarray(self.model.predict_proba([stripped]), dtype=float)
        if proba.ndim != 2 or proba.shape[0] != 1 or proba.shape[1] != len(self.labels):
            raise ValueError(
                "model.predict_proba returned an unexpected shape "
                f"{proba.shape}; expected (1, {len(self.labels)})"
            )
        row = np.clip(proba[0], 0.0, 1.0)

        labels: dict[str, dict] = {}
        for i, label in enumerate(self.labels):
            p = float(row[i])
            # bool(...) matters: comparing a float with a numpy threshold returns
            # np.bool_, which is not JSON-serialisable and fails isinstance(x, bool).
            labels[label] = {"p": p, "on": bool(p >= self.thresholds[i])}
        flagged = [label for label in self.labels if labels[label]["on"]]
        return {"text": stripped, "labels": labels, "flagged": flagged}


def _shorten(text: str, limit: int = 88) -> str:
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def format_result(result: dict) -> str:
    """Render one prediction as a readable plain-text table (3 decimals)."""
    width = max(len(label) for label in LABELS)
    lines = [f'Comment: "{_shorten(result["text"])}"']
    lines.append(f"  {'label':<{width}}  {'p':>5}  on")
    for label in LABELS:
        item = result["labels"][label]
        lines.append(f"  {label:<{width}}  {item['p']:>5.3f}  {'YES' if item['on'] else 'no'}")
    if result["flagged"]:
        lines.append("Flagged: " + ", ".join(result["flagged"]))
    else:
        lines.append("no label above threshold")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.inference",
        description="Classify one comment with the Method 1 TF-IDF + logistic-regression model.",
    )
    parser.add_argument("--text", help="comment to classify (omit to read piped stdin)")
    parser.add_argument(
        "--path",
        type=Path,
        default=DEFAULT_ARTIFACT,
        help=f"joblib artifact to load (default: {DEFAULT_ARTIFACT})",
    )
    args = parser.parse_args(argv)

    # Comments are UTF-8; make Windows consoles print them instead of crashing.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):  # pragma: no cover - stdout may be a pipe
        pass

    text = args.text
    if text is None and not sys.stdin.isatty():
        text = sys.stdin.read()

    try:
        predictor = Predictor.load(args.path)
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if "falling back" in predictor.threshold_source:
        print(f"note: {predictor.threshold_source}", file=sys.stderr)

    try:
        result = predictor.predict(text if text is not None else "")
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    print(format_result(result))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through the CLI
    raise SystemExit(main())
