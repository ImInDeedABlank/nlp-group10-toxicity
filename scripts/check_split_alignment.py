"""Check that the frozen splits line up with the frozen BERT prediction arrays.

For ``dev`` and ``test`` this verifies, in order:

* the expected row count (15,930 / 63,928);
* ``list(df["id"]) == list(npz["<split>_ids"])`` element-for-element;
* the six label columns equal ``npz["<split>_labels"]``;

and that no id appears in both dev and test.  Labels in the npz are float32
0.0/1.0, so they are cast to int8 before the comparison.

Run from the repository root::

    python scripts/check_split_alignment.py

Prints a compact table and exits non-zero on any mismatch.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FROZEN_BERT_NPZ, LABELS, PROCESSED_DIR

EXPECTED_ROWS: dict[str, int] = {"dev": 15_930, "test": 63_928}


def _ok(flag: bool) -> str:
    return "OK" if flag else "FAIL"


def _first_id_mismatch(parquet_ids: list[str], npz_ids: list[str]) -> str:
    """Describe the first differing position, or the length mismatch."""
    for index, (left, right) in enumerate(zip(parquet_ids, npz_ids)):
        if left != right:
            return f"index {index}: parquet {left!r} != npz {right!r}"
    return f"length {len(parquet_ids)} != {len(npz_ids)}"


def main() -> int:
    failures: list[str] = []

    with np.load(FROZEN_BERT_NPZ, allow_pickle=False) as run:
        label_order_ok = list(run["labels"]) == LABELS
        if not label_order_ok:
            failures.append(f"npz label order {list(run['labels'])} != {LABELS}")

        frames: dict[str, pd.DataFrame] = {}
        table: list[tuple[str, str, str, str, str]] = []

        for split, expected in EXPECTED_ROWS.items():
            frame = pd.read_parquet(PROCESSED_DIR / f"{split}.parquet")
            frames[split] = frame

            parquet_ids = list(frame["id"])
            npz_ids = list(run[f"{split}_ids"])

            count_ok = len(frame) == expected
            ids_ok = parquet_ids == npz_ids
            labels_ok = np.array_equal(
                frame[LABELS].to_numpy(dtype=np.int8),
                run[f"{split}_labels"].astype(np.int8),
            )

            table.append(
                (
                    split,
                    f"{len(frame):,}",
                    f"{expected:,}",
                    _ok(count_ok),
                    f"{_ok(ids_ok)} / {_ok(labels_ok)}",
                )
            )

            if not count_ok:
                failures.append(f"{split}: {len(frame):,} rows, expected {expected:,}")
            if not ids_ok:
                failures.append(
                    f"{split}: id order mismatch at "
                    f"{_first_id_mismatch(parquet_ids, npz_ids)}"
                )
            if not labels_ok:
                actual = frame[LABELS].to_numpy(dtype=np.int8)
                expected_labels = run[f"{split}_labels"].astype(np.int8)
                differing = np.argwhere(actual != expected_labels)
                detail = (
                    f"{len(differing)} differing cells, first at row "
                    f"{int(differing[0][0])}, label {LABELS[int(differing[0][1])]}"
                    if len(differing)
                    else "same shape but values differ"
                )
                failures.append(f"{split}: label mismatch ({detail})")

    overlap = set(frames["dev"]["id"]) & set(frames["test"]["id"])
    overlap_ok = not overlap

    print("split  rows    expected  rows-ok  ids/labels")
    print("-----  ------  --------  -------  ----------")
    for split, rows, expected, count_ok, match in table:
        print(f"{split:<5}  {rows:>6}  {expected:>8}  {count_ok:<7}  {match}")
    print()
    print(f"label order: {_ok(label_order_ok)}")
    print(f"dev/test id overlap: {len(overlap):,} ({_ok(overlap_ok)})")

    if failures:
        print()
        for failure in failures:
            print(f"FAIL: {failure}")
        print("FAILED split alignment")
        return 1

    print()
    print(f"OK split alignment (dev {len(frames['dev']):,}, test {len(frames['test']):,})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
