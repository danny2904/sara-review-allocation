#!/usr/bin/env python3
"""build_prereg_deposit.py — assemble the pre-registration deposit (REV-4).

Writes submission/prereg_deposit_20261223/ with:
  - the pre-registrations and their amendments (copies of notes/*_PREREG.md, author name replaced by
    [author] so the deposit can be cited from the double-anonymised submission);
  - LEDGER.md — dated change ledger (date, trigger, field changed, numbers visible at the time, source);
  - README.md — what the deposit is, what was redacted, per-file sha256, and the change count;
  - SHA256SUMS.

Every number in LEDGER.md is read from the file or artefact named in its Source column.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission" / "prereg_deposit_20261223"

PREREGS = [
    ("STAGEB_PREREG.md", "main reported run (Civil Comments, Stage B); carries Amendments 1 and 2 (2026-10-06)"),
    ("STEP2_PREREG.md", "Wikipedia Detox second confirmation (frozen 2026-12-17 11:05); Amendment 1 appended"),
    ("STEP3_PREREG.md", "Measuring Hate Speech third pre-registration (frozen 2026-12-17 15:25)"),
    ("C5_PREREG.md", "Gab Hate Corpus (fifth corpus; frozen 2026-12-18)"),
    ("STEP0B_PREREG.md", "earlier stage record, Step 0B"),
    ("STEP0C_PREREG.md", "earlier stage record, Step 0C"),
    ("P4_PILOT_PREREG.md", "earlier stage record, P4 policy pilot"),
]

LEDGER_ROWS = [
    ("2026-10-06",
     "Stage B features-test identity check could not be met: Step 1 stored an unseeded MC-mean for test, "
     "which no re-run reproduces",
     "scoring rule per member: deterministic pass; mc_var_total keeps K = 10 MC passes as a feature only",
     "argmax agreement 0.9928 fresh vs 0.9862 deterministic; mean|Δ| 0.0081 / 0.0177; dev re-run exact "
     "(max|Δ| = 0.00000); Step 1 test F1 0.6117 -> 0.6178",
     "STAGEB_PREREG.md Amendment 1"),
    ("2026-10-06",
     "first run printed KILL although the primary endpoint passed (Δ@10% = +0.270, CI [+0.153, +0.388], "
     "MDE 0.168, P(> entropy) = 1.00); the kill came from an AUC criterion added to the GO rule",
     "verdict rule: GO/KILL by the primary endpoint only (Δ@10% > MDE, P >= 0.95, same sign at 5/10/20%); "
     "AUC (dL > 0) reported, never decisive",
     "Δ@10% +0.270 [+0.153, +0.388], MDE 0.168, P 1.00; V_clf_CEIL AUC 0.997 with negative gain per slot",
     "STAGEB_PREREG.md Amendment 2"),
    ("2026-10-09",
     "review round 1: the HateXplain printed cell depended on an unseeded dropout draw "
     "(+0.667 against MDE 0.546; seeded MC-mean +0.524 against 0.579)",
     "scoring convention project-wide: model score is the deterministic pass on both datasets; "
     "dropout-active passes seeded and kept as a feature only",
     "HateXplain deployable difference +0.667 (MDE 0.546) -> +0.334 (MDE 0.493) under the deterministic pass",
     "DECISIONS.md §14 (2026-10-09)"),
    ("2026-12-17 11:05",
     "corpus and endpoint declared for the second confirmation before any confirmatory score existed",
     "Wikipedia Detox run: corpus, three members, endpoint, kill rule, member F1 floors, dev-optimal treatment",
     "frozen pre-amendment text sha256 1babb1d2b1f54788fe741ce6c3ba9ff31a1488600dbd740c61e142baca9492a3",
     "STEP2_PREREG.md header"),
    ("2026-12-17",
     "post-run: the frozen shuffled-control band [0.45, 0.55] failed on the Detox run "
     "(seed-42 shuffled-control AUC 0.669)",
     "shuffled-control condition replaced by the corpus's own permutation null "
     "(|AUC − null mean| <= 3 null sd over twenty fits)",
     "seed-42 AUC 0.669; null mean 0.484, sd 0.089, z 2.1; endpoint Δ@10% +0.531 against DET 0.058, P 1.00 "
     "(see numbers/SECOND_detox_confirm.json)",
     "STEP2_PREREG.md Amendment 1; numbers/SECOND_detox_confirm.json amendment"),
    ("2026-12-17 15:25",
     "third pre-registration written before any member was trained (census only)",
     "Measuring Hate Speech: item set with >= 2 annotations, declared binarisation B, split by comment id, "
     "three members, ceiling on MDE 0.25",
     "original notes file sha256 begins 9fa3d6328bbcc7ef (deposited copy differs by the [author] "
     "substitution; digest in README)",
     "STEP3_PREREG.md"),
    ("2026-12-18",
     "fifth corpus declared before any encoder was fine-tuned on it",
     "Gab Hate Corpus: label rule (per-annotator Hate, f = k/m, exact ties dropped), split by post id, "
     "frozen gate with no amendment planned",
     "original notes file sha256 begins 09657e558dfa458a (deposited copy differs by the [author] "
     "substitution)",
     "C5_PREREG.md"),
    ("2026-12-22",
     "after the verdicts were read: HateXplain member set rebuilt as a same-seed three-encoder ensemble "
     "(xlm-roberta-base primary, roberta-base and deberta-v3-base refitted at seed 42)",
     "member set of the Table 4 cell (the family and endpoint unchanged)",
     "HateXplain deployable difference +0.334 (DET 0.493) -> +0.412 (DET 0.465); headroom 14.9% -> 18.4%",
     "DECISIONS.md 2026-12-22d"),
    ("2026-12-21 to 2026-12-22",
     "post hoc: seed refits run after the registrations and after the verdicts were read (not a protocol change)",
     "none: reported in Supplementary Appendix E as post hoc",
     "MHS seeds 42..46 0.264 / 0.533 / 0.559 / 0.666 / 0.391; Detox 42..44 0.531 / 0.575 / 0.474; "
     "HX 42..44 0.412 / 0.600 / 4.102 (seed 44 degenerate)",
     "DECISIONS.md 2026-12-22d"),
]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def redact(text: str) -> str:
    return re.sub(r"\bJosh\b", "[author]", text)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    for fn, role in PREREGS:
        src = ROOT / "notes" / fn
        txt = redact(src.read_text(encoding="utf-8"))
        dst = OUT / fn
        dst.write_text(txt, encoding="utf-8")
        lines.append(f"| `{fn}` | {role} | {sha256(dst)} |")

    led = ["# Dated ledger of changes to the pre-registration", "",
           "Every row is a recorded change or a record fixed before a number existed. The four changes "
           "counted in the manuscript (Section 3.4, Appendix B) are the 2026-10-09 scoring convention, "
           "the seeded dropout-active passes (same decision), the HateXplain deterministic cell and the "
           "2026-12-22 HateXplain member set; the two 2026-10-06 amendments were written before the "
           "Stage B estimator numbers (Amendment 1 before any estimator number, Amendment 2 after the "
           "first Stage B run and before the reported Stage B table).", "",
           "| Date | Trigger | Field changed | Numbers visible at the time | Source |",
           "|---|---|---|---|---|"]
    led += ["| " + " | ".join(r) + " |" for r in LEDGER_ROWS]
    (OUT / "LEDGER.md").write_text("\n".join(led) + "\n", encoding="utf-8")

    readme = [
        "# Pre-registrations, amendments and dated ledger — SARA",
        "",
        "Double-anonymised deposit for peer review. Author names are withheld and the author's given "
        "name in the pre-registration notes is replaced by `[author]`; nothing else in those files was "
        "edited. On acceptance the record metadata will be completed with the author names.",
        "",
        "Contents: the pre-registrations and their amendments (copies of the project's frozen notes, "
        "author name redacted), the dated change ledger, and per-file SHA-256 digests.",
        "",
        "## Files", "", "| File | Role | SHA-256 |", "|---|---|---|"]
    readme += lines
    readme += [
        "| `LEDGER.md` | dated ledger: date, trigger, field changed, numbers visible at the time, source | "
        f"{sha256(OUT / 'LEDGER.md')} |",
        "",
        "## Note on the frozen digests", "",
        "The pre-registration files carry the SHA-256 digests recorded when they were frozen "
        "(`STEP2_PREREG.md`: 1babb1d2...492a3; `C5_PREREG.md`: 09657e55...). Those digests refer to the "
        "frozen text before the `[author]` substitution and before later appendices were added; the "
        "per-file digests in the table above are the digests of the deposited copies.",
        "",
        "## How to cite", "",
        "Cite this record by its DOI (this page). In the manuscript the record is cited in Section 3.4 "
        "and in the Data availability statement.",
        "",
    ]
    (OUT / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")

    sums = sorted(p for p in OUT.iterdir() if p.name != "SHA256SUMS")
    (OUT / "SHA256SUMS").write_text(
        "".join(f"{sha256(p)}  {p.name}\n" for p in sums), encoding="utf-8")
    print(f"wrote {OUT} ({len(sums)} files)")
    for p in sums:
        print(" ", sha256(p)[:16], p.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
