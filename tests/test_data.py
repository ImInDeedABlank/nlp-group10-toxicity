"""Assert that the frozen splits are intact and match the frozen BERT run.

Covers row counts and columns, ``int8`` label columns, id disjointness, cleaned
text duplicates, the URL/IP placeholder contract, and element-wise alignment
with ``results/predictions/final_bert.npz``.

Two facts about the canonical data are pinned as-is rather than "fixed":
``src.data.clean`` masks URLs and IPs but has no ``@handle`` rule, and the
official test split intentionally shares 30 cleaned texts with train and 2 with
dev.  Changing either would alter the frozen split that both methods are scored
on.

Run from the repository root::

    python tests/test_data.py

Plain ``assert`` script: exits non-zero on the first failure and prints
``OK test_data`` on success.
"""

from __future__ import annotations

import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FROZEN_BERT_NPZ, LABELS, PROCESSED_DIR
from src.data import IP_TOKEN, URL_TOKEN, _URL_RE, clean

EXPECTED_ROWS: dict[str, int] = {
    "train": 143_364,
    "dev": 15_930,
    "test": 63_928,
}
ALIGNMENT_ROWS: dict[str, int] = {"dev": 15_930, "test": 63_928}
COLUMNS = ["id", "text", "raw_text", *LABELS]

# Duplicate cleaned texts that the official Jigsaw test split shares with
# train/dev.  They are preserved on purpose (SPEC section 2), so the test
# pins the documented counts instead of pretending the splits are disjoint.
EXPECTED_TEST_OVERLAP = {"train": 30, "dev": 2}


def _hash_text(text: str) -> bytes:
    """Cheap hash of the cleaned text, used for cross-split duplicate checks."""
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def _load_frames() -> dict[str, pd.DataFrame]:
    return {
        name: pd.read_parquet(PROCESSED_DIR / f"{name}.parquet")
        for name in EXPECTED_ROWS
    }


def main() -> int:
    frames = _load_frames()

    # Row counts and public column order.
    for name, expected in EXPECTED_ROWS.items():
        frame = frames[name]
        assert len(frame) == expected, f"{name}: {len(frame):,} rows != {expected:,}"
        assert list(frame.columns) == COLUMNS, f"{name}: columns {list(frame.columns)}"
        assert frame["id"].is_unique, f"{name}: duplicate ids"
        assert not frame[["id", "text", "raw_text"]].isna().any().any(), (
            f"{name}: NaN in id/text/raw_text"
        )
    print(
        "rows: train {:,} / dev {:,} / test {:,}".format(
            *(len(frames[name]) for name in ("train", "dev", "test"))
        )
    )

    # Labels are int8 and strictly binary.
    for name, frame in frames.items():
        for label in LABELS:
            assert str(frame[label].dtype) == "int8", (
                f"{name}.{label}: dtype {frame[label].dtype} != int8"
            )
            assert set(frame[label].unique()) <= {0, 1}, f"{name}.{label}: non-binary"
    print("labels: int8 and binary in all splits")

    # No id is shared by any two splits.
    for left, right in combinations(frames, 2):
        shared = set(frames[left]["id"]) & set(frames[right]["id"])
        assert not shared, f"{left}/{right}: {len(shared)} shared ids"
    print("ids: disjoint across all splits")

    # No cleaned-text duplicates within a split; across splits, only the
    # official test-split artefact is allowed.
    hashes = {
        name: set(frame["text"].map(_hash_text)) for name, frame in frames.items()
    }
    for name, frame in frames.items():
        assert frame["text"].is_unique, f"{name}: duplicate cleaned text within split"
    assert not (hashes["train"] & hashes["dev"]), "train/dev share cleaned text"
    for other in ("train", "dev"):
        overlap = len(hashes[other] & hashes["test"])
        assert overlap == EXPECTED_TEST_OVERLAP[other], (
            f"{other}/test: {overlap} duplicate texts, "
            f"expected {EXPECTED_TEST_OVERLAP[other]}"
        )
    print(
        "duplicates: none within splits, none train/dev; "
        f"official test overlap train {EXPECTED_TEST_OVERLAP['train']}, "
        f"dev {EXPECTED_TEST_OVERLAP['dev']}"
    )

    # src.data masks URLs and IPs only: __url__ and __ip__.  It defines no
    # @handle rule, so @name mentions survive in text and no __user__ token
    # exists.  Assert the actual contract, not an imagined one.
    assert URL_TOKEN.strip() == "__url__"
    assert IP_TOKEN.strip() == "__ip__"
    for name, frame in frames.items():
        assert not frame["text"].str.contains(_URL_RE, regex=True).any(), (
            f"{name}: raw URL left in cleaned text"
        )
        assert not frame["text"].str.contains("__user__", regex=False).any(), (
            f"{name}: unexpected __user__ token"
        )
    assert frames["train"]["text"].str.contains("__url__", regex=False).any()
    assert frames["train"]["text"].str.contains("__ip__", regex=False).any()
    sample = clean("ping @alice, see https://example.com/x or 10.0.0.1")
    assert URL_TOKEN.strip() in sample and IP_TOKEN.strip() in sample
    assert not _URL_RE.search(sample)
    assert "@alice" in sample, "src.data has no @handle rule; handles are preserved"
    print("cleaning: no raw URLs; __url__/__ip__ tokens; no __user__ token")

    # data/stats.json is committed, so it must not record the builder's machine
    # paths (an earlier build wrote D:\... paths into it).
    stats = json.loads((ROOT / "data" / "stats.json").read_text(encoding="utf-8"))
    recorded = [
        stats["paths"]["raw_dir"],
        stats["paths"]["stats"],
        *stats["paths"]["processed"].values(),
    ]
    for path in recorded:
        assert path.startswith("data/") and "\\" not in path, (
            f"stats.json: machine-specific path {path!r}"
        )
    assert stats["sanity"]["ok"], f"stats.json sanity issues: {stats['sanity']['issues']}"
    print("stats.json: repo-relative paths, sanity ok")

    # Alignment with the frozen Method 2 arrays, in exact order.
    with np.load(FROZEN_BERT_NPZ, allow_pickle=False) as run:
        assert list(run["labels"]) == LABELS, "npz label order changed"
        for split, expected in ALIGNMENT_ROWS.items():
            frame = frames[split]
            assert len(frame) == expected, f"{split}: {len(frame):,} rows != {expected:,}"
            assert list(frame["id"]) == list(run[f"{split}_ids"]), (
                f"{split}: id order differs from final_bert.npz"
            )
            assert np.array_equal(
                frame[LABELS].to_numpy(dtype=np.int8),
                run[f"{split}_labels"].astype(np.int8),
            ), f"{split}: labels differ from final_bert.npz"
        assert not (
            set(frames["dev"]["id"]) & set(frames["test"]["id"])
        ), "dev/test id overlap"
    print("alignment: dev 15,930 and test 63,928 ids/labels match final_bert.npz")

    print("OK test_data")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
