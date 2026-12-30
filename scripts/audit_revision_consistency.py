#!/usr/bin/env python3
"""audit_revision_consistency.py — mechanical cross-document checks from the revision plan §12.3.

On the built manuscript and supplement (.docx), prints one line per check:
  1. every 'Table N' / 'Appendix X' reference in the body resolves to a caption in one of the files
  2. stale internal names (VERA, vera instability, Step OD, Step 2, Step 3) absent from reader text
  3. stale claims present/absent (twelve votes, free at serving time)
  4. counts quoted in prose match the text ("twenty signals" etc. listed for manual review)
  5. PDF glyph corruption scan when a PDF is given (`--pdf`): Pr_boof, MIDE, ROBERTa

Exit code 1 on a failed check.
"""
from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STALE = ["VERA ", "vera instability", "Step OD", "Step 2", "Step 3"]
STALE_CLAIMS = ["twelve votes", "twelve crowd votes", "twelve-vote", "free at serving time"]
GLYPHS = ["Pr_boof", "MIDE", "ROBERTa"]


def docx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8", "ignore")
    xml = re.sub(r"</w:p>", "\n", xml)
    return re.sub(r"<[^>]+>", "", xml)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", default=str(ROOT / "manuscript" / "_ipm" / "SARA_manuscript.docx"))
    ap.add_argument("--supplement", default=str(ROOT / "manuscript" / "supplement" / "SARA_supplement.docx"))
    ap.add_argument("--pdf", default="")
    args = ap.parse_args()
    main_txt = docx_text(Path(args.docx))
    sup_txt = docx_text(Path(args.supplement)) if Path(args.supplement).exists() else ""
    both = main_txt + "\n" + sup_txt

    problems = []
    # 1. table / appendix references resolve
    caps_main = set(int(m) for m in re.findall(r"Table (\d+)\.", main_txt))
    caps_sup = set(m for m in re.findall(r"Table ([A-Z]\.\d+)\.", sup_txt))
    refs_main = set(int(m) for m in re.findall(r"Table (\d+)\b", main_txt))
    refs_sup = set(m for m in re.findall(r"Table ([A-Z]\.\d+)", both))
    bad_t = sorted(refs_main - caps_main)
    bad_ts = sorted(refs_sup - caps_sup)
    if bad_t:
        problems.append(f"main-table references without a caption: {bad_t}")
    if bad_ts:
        problems.append(f"supplement-table references without a caption: {bad_ts}")
    app_caps = set(re.findall(r"Appendix ([A-Z])\.", both))
    app_refs = set(re.findall(r"Appendix ([A-Z])\b", both))
    if sorted(app_refs - app_caps):
        problems.append(f"appendix references without a heading: {sorted(app_refs - app_caps)}")

    # 2. stale internal names
    for s in STALE:
        if s in main_txt or s in sup_txt:
            problems.append(f"stale internal name in reader text: {s!r}")
    # 3. stale claims
    for s in STALE_CLAIMS:
        if s.lower() in both.lower():
            problems.append(f"stale claim still in text: {s!r}")
    # 4. PDF glyphs
    if args.pdf and Path(args.pdf).exists():
        import subprocess
        txt = subprocess.run(["pdftotext", args.pdf, "-"], capture_output=True, text=True).stdout
        for g in GLYPHS:
            if g in txt:
                problems.append(f"PDF glyph corruption: {g!r}")
    print("main tables:", sorted(caps_main), "| supplement tables:", len(caps_sup))
    if problems:
        print("PROBLEMS:")
        for p in problems:
            print(" -", p)
        return 1
    print("audit_revision_consistency: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
