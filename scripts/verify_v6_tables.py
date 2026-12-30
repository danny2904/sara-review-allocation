#!/usr/bin/env python3
"""Verify the V6 language block against the artefact: read the built .docx back and compare every
cell of Table 7 / Table 8, and every numeric token in the section's prose, with an independent
recomputation from `numbers/GML_PILOT.json`.

The recomputation below deliberately does NOT import `manuscript/content_v6_language.py`: a verifier
that reuses the producer's code proves only that the code is deterministic, not that the numbers are
the artefact's.

Run:  python3 scripts/verify_v6_tables.py --docx manuscript/_ipm/VERA_manuscript.docx
Exit 1 on any mismatch.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "numbers" / "GML_PILOT.json"
SECTION = "4.11"


def f3(x):
    return f"{x:.3f}"


def f1p(x):
    return f"{100.0 * x:.1f}"


def expected_tables(d):
    rows = d["languages"]
    en = [r for r in rows if r["language"] == "EN"][0]
    vi = [r for r in rows if r["language"] == "VI"][0]
    mhc = [r for r in rows if r["language"] != "VI"]
    second = [r for r in mhc if r["language"] != "EN"]
    name = {"EN": "EN (control)", "VI": "VI"}
    kind = {"VI": "natural distribution"}
    t7 = []
    for r in sorted(rows, key=lambda x: -x["auc_risk_error"]):
        t7.append([name.get(r["language"], r["language"]), kind.get(r["language"], "functional test"),
                   f"{r['n']:,}", f"{r['positives']:,}", f1p(r["base_rate"]), f1p(r["error_rate"]),
                   f3(r["auc_risk_error"]), f3(r["auc_p1"])])

    groups = [("HateCheck, English (control)", [en]),
              ("HateCheck, ten secondary languages", second),
              ("ViHSD, Vietnamese (natural distribution)", [vi]),
              ("All twelve (gate input)", [en] + second + [vi])]
    t8 = []
    for label, g in groups:
        rks = [x["auc_risk_error"] for x in g]
        med = statistics.median(rks)
        cell = f3(med) if len(rks) == 1 else f"{f3(med)} [{f3(min(rks))}–{f3(max(rks))}]"
        t8.append([label, str(len(g)), f"{sum(x['n'] for x in g):,}",
                   f1p(statistics.median(x["base_rate"] for x in g)),
                   f1p(statistics.median(x["error_rate"] for x in g)), cell,
                   f3(statistics.median(x["brier"] for x in g))])
    return {"Table 7": t7, "Table 8": t8}


def caption_tables(doc):
    """[(caption, table), ...] — the caption that precedes each table in print order."""
    out, last = [], None
    body = doc.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            txt = "".join(t.text or "" for t in child.iter(qn("w:t")))
            if txt.strip().startswith("Table "):
                last = txt.strip()
        elif child.tag == qn("w:tbl"):
            if last:
                out.append((last, child))
            last = None
    return out


def table_cells(tbl):
    rows = []
    for tr in tbl.iterchildren(qn("w:tr")):
        rows.append(["".join(t.text or "" for t in tc.iter(qn("w:t"))).strip()
                     for tc in tr.iterchildren(qn("w:tc"))])
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", required=True)
    a = ap.parse_args()

    d = json.loads(ART.read_text(encoding="utf-8"))
    exp = expected_tables(d)
    doc = Document(a.docx)
    pairs = {cap.split(".")[0].strip(): (cap, tbl) for cap, tbl in caption_tables(doc)}
    bad = 0
    for key, rows_exp in exp.items():
        if key not in pairs:
            print(f"FAIL {key}: no such table in the build")
            bad += 1
            continue
        cap, tbl = pairs[key]
        got = table_cells(tbl)
        body_got = got[1:]
        if len(body_got) != len(rows_exp):
            print(f"FAIL {key}: {len(body_got)} data rows against {len(rows_exp)}")
            bad += 1
            continue
        for i, (row_g, row_e) in enumerate(zip(body_got, rows_exp), 1):
            if row_g != row_e:
                print(f"FAIL {key} row {i}: build={row_g} artefact={row_e}")
                bad += 1
        print(f"{'PASS' if bad == 0 else 'CHECK'} {key}: {len(body_got)} rows x "
              f"{len(rows_exp[0])} cells compared cell-by-cell")

    # --- prose audit: every numeric token in the section must be a value the artefact produces
    allowed = set()
    for r in d["languages"]:
        allowed |= {f3(r["auc_risk_error"]), f3(r["auc_p1"]), f1p(r["base_rate"]), f1p(r["error_rate"]),
                    f"{r['n']:,}", f"{r['positives']:,}"}
    for v in (d["median_auc_risk_error"], d["p25_auc_risk_error"], d["p75_auc_risk_error"]):
        allowed.add(f3(v))
    mhc = [r for r in d["languages"] if r["language"] != "VI"]
    second = [r for r in mhc if r["language"] != "EN"]
    for v in (statistics.median(r["auc_risk_error"] for r in second),
              statistics.median(r["base_rate"] for r in mhc),
              statistics.median(r["error_rate"] for r in mhc)):
        allowed.add(f3(v) if v < 1.5 else f1p(v))
    allowed |= {f1p(statistics.median(r["base_rate"] for r in mhc)),
                f"{sum(r['n'] for r in d['languages']):,}", str(d["n_languages"])}
    # gate thresholds and section pointers are protocol constants, not measurements
    protocol = {"0.60", "0.55", "4.5", "4.11", "3.5", "4.2", "0.5", "4", "7", "8"}
    sec_text, seen = [], False
    for p in doc.paragraphs:
        t = p.text.strip()
        if t.startswith(SECTION + " "):
            seen = True
        elif seen and t.startswith("5. "):
            break
        elif seen:
            sec_text.append(t)
    import re
    unknown = []
    prose = re.sub(r"\[\d+(?:,\s*\d+)*\]", " ", "\n".join(sec_text))   # [n] are render-time ref numbers
    for tok in re.finditer(r"\d+(?:[.,]\d+)?", prose):
        s = tok.group(0)
        if s in allowed or s in protocol:
            continue
        unknown.append(s)
    print(f"prose audit: {len(sec_text)} paragraphs in §{SECTION}, "
          f"{len(unknown)} numeric token(s) not traceable to the artefact: {sorted(set(unknown))[:12]}")
    if unknown:
        bad += 1
    print("RESULT:", "PASS" if bad == 0 else f"FAIL ({bad})")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
