#!/usr/bin/env python3
"""Post-sync audit of the two IP&M files against the harmonized v2 (Civil Comments 5-seed) state.

Checks, on the text of both .docx files (paragraphs + table cells):
  1. em-dash count;
  2. appendix / table letters above S (the supplement compacts to A-S);
  3. the CC old-arm numbers the sync purged, with the counted allow-list of the remaining
     legitimate occurrences (other corpora / other metrics), each reason named;
  4. the "three of five corpora" D + pred claim recomputed from Table 6 and Table P.3.
Run: python3 scripts/audit_harmonized_sync.py
"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document

ROOT = Path(__file__).resolve().parent.parent
FILES = {"MS": ROOT / "manuscript/_ipm/SARA_manuscript.docx",
         "SUPP": ROOT / "manuscript/supplement/SARA_supplement.docx"}

OLD_TOKENS = ["0.684", "+0.257", "24.5%", "29.2%", "0.306", "0.376", "47.0%", "0.697",
              "72.3 points", "0.618", "0.646"]

# (file, token, count, why the surviving occurrences are not the old Civil Comments arm)
ALLOW = [
    ("MS", "0.646", 1, "Table 6, DETOX D-only AUC(> 0) cell"),
    ("MS", "0.684", 1, "§5.4 post hoc: K-MHaS error-risk AUC (Korean, seed 42)"),
    ("SUPP", "0.646", 5, "Table C.2 Ensemble p(toxic) std gain; Table M.1/M.3 PT language cells"),
    ("SUPP", "0.684", 2, "Appendix M language error-risk AUC; Table C.2 V reg ceiling gain"),
    ("SUPP", "+0.257", 1, "Table C.4 Wikipedia Detox alpha = 1.0 cell"),
    ("SUPP", "24.5%", 1, "Table N.7 group-composition row (African)"),
    ("SUPP", "29.2%", 1, "Table I.1 HateXplain plug-in row"),
    ("SUPP", "47.0%", 1, "Table I.1 Wikipedia Detox MC-dropout row"),
    ("SUPP", "0.697", 1, "Table P.3 Wikipedia Detox L2D row"),
]


def text_of(path: Path) -> str:
    d = Document(path)
    parts = [p.text for p in d.paragraphs]
    for t in d.tables:
        for row in t.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    return "\n".join(parts)


def _table_rows(path: Path, needle: str) -> list[list[str]]:
    d = Document(path)
    for t in d.tables:
        rows = [[c.text.strip() for c in r.cells] for r in t.rows]
        if any(needle in " | ".join(r) for r in rows):
            return rows
    return []


def main() -> int:
    texts = {k: text_of(v) for k, v in FILES.items()}
    bad = 0

    print("1) em-dash (U+2014)")
    for k, t in texts.items():
        n = t.count("\u2014")
        print(f"   {k}: {n}")
        bad += (n != 0)

    print("2) Appendix / Table letters above S")
    for k, t in texts.items():
        hits = sorted(set(re.findall(r"Appendix\s+([T-Z])(?![a-z])", t)) |
                      set(re.findall(r"Table\s+([T-Z])\.\d", t)))
        print(f"   {k}: {hits or 'none'}")
        bad += len(hits)

    print("3) old Civil Comments tokens (count vs allow-list)")
    for token in OLD_TOKENS:
        for k, t in texts.items():
            n = t.count(token)
            if not n:
                continue
            allowed = sum(c for f, tok, c, _ in ALLOW if f == k and tok == token)
            why = "; ".join(w for f, tok, c, w in ALLOW if f == k and tok == token)
            ok = n == allowed
            print(f"   {k:4s} {token:12s} found={n} allowed={allowed} -> {'allowed: ' + why if ok else 'UNEXPLAINED'}")
            if not ok:
                for m in re.finditer(re.escape(token), t):
                    print("        ..." + t[max(0, m.start() - 70):m.start() + 60].replace("\n", " / ") + "...")
                bad += 1

    print("4) D + pred vs U + D, recomputed from the printed tables")
    t6 = _table_rows(FILES["MS"], "D + pred")
    per = {}
    for row in t6[1:]:
        if len(row) >= 6 and row[1] in ("D + pred", "U + D"):
            per.setdefault(row[0], {})[row[1]] = float(row[5].replace("+", ""))
    ge = [c for c, v in per.items() if "D + pred" in v and "U + D" in v and v["D + pred"] >= v["U + D"]]
    print(f"   Table 6: D + pred >= U + D on {len(ge)} of {len(per)} corpora: {ge}")
    for c, v in per.items():
        print(f"      {c:4s} D + pred {v.get('D + pred')}  U + D {v.get('U + D')}")
    p3 = _table_rows(FILES["SUPP"], "D + pred (cheap block)")
    hdr = p3[0]
    dp = next(r for r in p3 if r[0].startswith("D + pred"))
    ud = next(r for r in p3 if r[0].startswith("V regressor"))
    ge3 = [hdr[i] for i in range(3, len(hdr)) if dp[i] != "n/a" and float(dp[i]) >= float(ud[i])]
    print(f"   Table P.3: D + pred >= V reg U + D on {len(ge3)} of 5 corpora: {ge3}")
    claims = sum(len(re.findall(r"three of (?:the )?five corpora", t)) for t in texts.values())
    print(f"   prose claims 'three of (the) five corpora': {claims}")
    ok = len(ge) == 3 and len(ge3) == 3
    bad += (not ok)

    print("\nRESULT:", "PASS" if bad == 0 else f"FAIL ({bad})")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
