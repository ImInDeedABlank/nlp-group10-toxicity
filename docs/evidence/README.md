# Evidence folder — how to file proof

Put screenshots and exported records here. The written evidence map is
[`docs/EVIDENCE.md`](../EVIDENCE.md); this folder holds the files it points to.
A file that is not referenced from `EVIDENCE.md`, or that cannot be understood
without a caption, is not evidence.

## Layout

```
docs/evidence/
  README.md
  alnabbat/      # Saleh Alnabbat
  alkhamis/      # Mahdi Alkhamis
  bunajmah/      # Ammar Bunajmah
```

Create the member folder when the first file is added. Do not put evidence for
one member in another member's folder; shared evidence (e.g. a team meeting
record) goes in `docs/evidence/shared/`.

## Naming convention

```
YYYY-MM-DD_<platform>_<member>-<slug>.<ext>
```

- `YYYY-MM-DD`: the date the evidence was **captured**, not the date of the
  activity it shows.
- `<platform>`: one of `github`, `colab`, `gdocs`, `chat`, `modal`, `local`.
- `<member>`: `saleh`, `mahdi`, `ammar`, or `shared`.
- `<slug>`: two to five lowercase words joined by hyphens, describing the claim
  (e.g. `pr-14-review`, `dev-set-metrics`, `version-history`).
- `<ext>`: `.png`, `.pdf`, `.txt`, `.json`, `.eml`. Prefer PDF for multi-page
  exports and PNG for screenshots.

Illustrative names (they describe the convention; no such files are filed yet):

```
docs/evidence/alkhamis/YYYY-MM-DD_github_mahdi-pr-review.png
docs/evidence/alnabbat/YYYY-MM-DD_local_saleh-test-data-ok.txt
docs/evidence/bunajmah/YYYY-MM-DD_modal_ammar-run-log.pdf
docs/evidence/shared/YYYY-MM-DD_chat_shared-division-of-work.pdf
```

Never rename a filed file afterwards: the filename is the citation. If a
correction is needed, add a new file and note the supersession in
`docs/EVIDENCE.md`.

## What each kind of evidence proves

| Evidence | What it proves | What it does **not** prove |
|---|---|---|
| GitHub PR page with review comments | who wrote and who reviewed a change, and when | that the code is correct |
| GitHub commit list / blame for a path | which account changed which file, and when | the amount of thinking behind a line |
| Test-run console (`OK test_data`, etc.) | that the check passed on the captured machine and date | that it passes on every machine |
| Colab revision history | notebook edit timeline and run timestamps — **only if Colab was used** | that the Method 2 run in `results/reference/` was done on Colab (it records Modal/A10) |
| Google Docs version history | who drafted/edited which report section, and when | that the text is accurate |
| Chat export | coordination, decisions, division of work | authorship of a specific file |
| Modal run log / checkpoint metadata | provenance of the 2026-11-26 Method 2 run | permission to re-run training in this submission (there is none) |
| Notebook output with a printed message on empty input | the Try-it error path works as specified | model quality |

## Filing procedure

1. Capture the evidence so that the **URL, account name, repository path and
   date** are visible. A cropped screenshot without those is not usable.
2. Redact secrets and unrelated personal data: tokens, passwords, email
   addresses, phone numbers, unrelated names. Keep the member's own GitHub
   handle visible — it is the point of the evidence.
3. Save it under the correct member folder with the naming convention above.
4. Add a row to the relevant table in [`docs/EVIDENCE.md`](../EVIDENCE.md):
   what it proves, the claim it supports, and the relative path.
5. Keep the original file untouched; do not re-encode a PNG to save space.
6. For chat exports, file only the pages that support a claim; a full dump is a
   privacy risk, not better evidence.

## Manifest

Add one row per file as it is filed. This table is the index, not a substitute
for the caption in `EVIDENCE.md`.

| File | Member | Captured | Supports |
|---|---|---|---|
| `<fill>` | `<fill>` | `<fill>` | `<fill>` |
| `<fill>` | `<fill>` | `<fill>` | `<fill>` |
| `<fill>` | `<fill>` | `<fill>` | `<fill>` |
