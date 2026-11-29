"""Build Group10_Project.zip for Blackboard submission.

Packages exactly what the brief asks for (page 5): the appendix, the report in
Word and PDF, the slides, the executed notebook and the supporting code, plus a
file containing the GitHub link. Deliberately excluded: the raw and processed
datasets (~130 MB, rebuilt by ``python -m src.data``; only the small committed
``data/stats.json`` is packaged) and anything under ``.git``. The fitted Method 1
artifact is packaged because the notebook's Try-it cell loads it.

    python submission/build_zip.py
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission" / "Group10_Project.zip"

# Explicit list, so a missing deliverable fails loudly instead of silently
# producing a zip that is missing a graded item.
REQUIRED = [
    "submission/appendix/Group10_Appendix.docx",
    "submission/appendix/Group10_Appendix.md",
    "report/Group10_Report.docx",
    "report/Group10_Report.pdf",
    "slides/Group10_Slides.pptx",
    "slides/speaker_notes.md",
    "notebooks/Group10_NLP.ipynb",
    "submission/GITHUB_LINK.txt",
    "README.md",
    "requirements.txt",
    "docs/RUN_LOG.md",
    "docs/DATA.md",
    "docs/EVIDENCE.md",
    "results/final_test.json",
    "results/errors.md",
    "examples/saleh.json",
    "examples/mahdi.json",
    "examples/ammar.json",
    # The notebook's Setup cell checks these two and the Try-it cell loads the
    # artifact; without them "Restart and Run All" fails (or silently skips the
    # demo), so the ZIP would not be self-contained.
    "data/stats.json",
    "artifacts/tfidf_lr.joblib",
]

DIRS = [
    "src",
    "scripts",
    "tests",
    "docs",
    "figures",
    "report",
    "slides",
    "results",
    "examples",
    "submission",
]

SKIP_NAMES = {".DS_Store", "Thumbs.db"}
SKIP_DIRS = {"__pycache__", ".git", ".ipynb_checkpoints"}
# report.md is the long working draft with intentional placeholder markers; the
# print source (report_print.md), the DOCX and the PDF are the submitted paths.
# The document builders are development tooling: they are kept in the repo but
# excluded from the upload, which only needs the finished artefacts and the
# code the notebook runs.
SKIP_REL = {
    "report/report.md",
    "report/build_report_docx.py",
    "slides/build_slides.py",
    "submission/appendix/build_appendix_docx.py",
}


def iter_dir(path: Path):
    for item in sorted(path.rglob("*")):
        if any(part in SKIP_DIRS for part in item.parts):
            continue
        if item.is_file() and item.name not in SKIP_NAMES:
            yield item


def main() -> int:
    missing = [rel for rel in REQUIRED if not (ROOT / rel).is_file()]
    if missing:
        print("missing required deliverables:", file=sys.stderr)
        for rel in missing:
            print(f"  - {rel}", file=sys.stderr)
        return 2

    entries: dict[str, Path] = {}
    for rel in REQUIRED:
        entries[rel] = ROOT / rel
    for d in DIRS:
        for item in iter_dir(ROOT / d):
            rel = item.relative_to(ROOT).as_posix()
            if rel.endswith("Group10_Project.zip") or rel == "submission/build_zip.py":
                continue
            if rel in SKIP_REL:
                continue
            entries.setdefault(rel, item)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in sorted(entries):
            zf.write(entries[rel], arcname=f"Group10_Project/{rel}")

    size_mb = OUT.stat().st_size / 1_048_576
    print(f"wrote {OUT}")
    print(f"  {len(entries)} files, {size_mb:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
