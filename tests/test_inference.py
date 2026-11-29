"""Assert-based checks for src/inference.py (no pytest).

Run from anywhere:

    python tests/test_inference.py

If ``artifacts/tfidf_lr.joblib`` has not been built yet the script prints
``SKIP: artifact not built yet`` and exits 0, so it is safe in a pipeline where
Method 1 runs later.  When the artifact exists it checks the public contract of
:class:`src.inference.Predictor` on three comments -- one clearly toxic, one
clean, one borderline -- and the empty-input error path.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ARTIFACTS_DIR, LABELS  # noqa: E402
from src.inference import EMPTY_MESSAGE, Predictor  # noqa: E402

ARTIFACT = ARTIFACTS_DIR / "tfidf_lr.joblib"

COMMENTS = {
    "clearly toxic": "You are a disgusting idiot and nobody wants you here, shut up.",
    "clean": "Thanks for the detailed explanation, that really helps me understand the topic.",
    "borderline": "That is a pretty dumb idea, but whatever, do what you want.",
}


def check_shape(predictor: Predictor, text: str, label: str) -> dict:
    """Assert the documented dict shape, types, ranges and threshold semantics."""
    out = predictor.predict(text)

    assert isinstance(out, dict), f"{label}: predict() must return a dict"
    assert set(out) == {"text", "labels", "flagged"}, f"{label}: keys were {sorted(out)}"
    assert isinstance(out["text"], str) and out["text"].strip(), f"{label}: bad 'text'"

    labels = out["labels"]
    assert isinstance(labels, dict), f"{label}: 'labels' must be a dict"
    assert list(labels) == LABELS, f"{label}: labels out of order: {list(labels)}"

    flagged = out["flagged"]
    assert isinstance(flagged, list), f"{label}: 'flagged' must be a list"
    for name in flagged:
        assert name in LABELS, f"{label}: unknown flagged label {name!r}"

    for i, name in enumerate(LABELS):
        item = labels[name]
        assert isinstance(item, dict) and set(item) == {"p", "on"}, (
            f"{label}/{name}: expected {{'p', 'on'}}, got {item!r}"
        )
        p = item["p"]
        assert isinstance(p, float), f"{label}/{name}: p must be float, got {type(p).__name__}"
        assert math.isfinite(p), f"{label}/{name}: p is not finite ({p!r})"
        assert 0.0 <= p <= 1.0, f"{label}/{name}: p={p} outside [0, 1]"
        assert isinstance(item["on"], bool), f"{label}/{name}: on must be bool"

        expected_on = p >= float(predictor.thresholds[i])
        assert item["on"] == expected_on, (
            f"{label}/{name}: on={item['on']} inconsistent with p={p} and "
            f"threshold={predictor.thresholds[i]}"
        )

    expected_flagged = [name for name in LABELS if labels[name]["on"]]
    assert flagged == expected_flagged, (
        f"{label}: flagged={flagged} does not match on-labels={expected_flagged}"
    )

    print(f"  {label:14s} max p={max(v['p'] for v in labels.values()):.3f} "
          f"flagged={flagged or 'none'}")
    return out


def main() -> int:
    if not ARTIFACT.exists():
        print("SKIP: artifact not built yet")
        return 0

    predictor = Predictor.load(ARTIFACT)
    assert predictor.thresholds.shape == (len(LABELS),), (
        f"expected {len(LABELS)} thresholds, got {predictor.thresholds.shape}"
    )
    print(f"loaded {ARTIFACT.relative_to(ROOT)} "
          f"(thresholds from {predictor.threshold_source})")

    results = {}
    for label, text in COMMENTS.items():
        results[label] = check_shape(predictor, text, label)

    # The three comments must each be classified independently (not one shared row).
    assert results["clearly toxic"]["text"] != results["clean"]["text"]

    for empty in ("", "   ", "\t\n \r\n"):
        try:
            predictor.predict(empty)
        except ValueError as exc:
            assert str(exc) == EMPTY_MESSAGE, (
                f"wrong empty-input message: {str(exc)!r}"
            )
        else:
            raise AssertionError(f"predict({empty!r}) should have raised ValueError")

    try:
        predictor.predict(None)  # type: ignore[arg-type]
    except ValueError as exc:
        assert str(exc) == EMPTY_MESSAGE, f"wrong None-input message: {str(exc)!r}"
    else:
        raise AssertionError("predict(None) should have raised ValueError")

    print("  empty and whitespace-only input raise ValueError with the exact message")
    print("OK test_inference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
