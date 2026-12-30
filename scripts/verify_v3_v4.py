#!/usr/bin/env python3
"""Verify Appendix D (reviewer regimes and direction checks) against the artefacts.

Reads the built .docx back and compares every cell of Tables 11, 12 and 13 with an independent
recomputation from `results/hx_sweep_r{2,10}.json`, `results/hx_two_tier.json`,
`results/cc/sweep_cc_r{2,10}.json`, `results/cc/stageb.json`, the two primary-swap runs and `numbers/D2_DIRECTION_CURRENT.json`.

The recomputation deliberately does NOT import `manuscript/content_v3_v4.py`: a verifier that reuses the
producer's code proves only that the code is deterministic. It re-declares the file map, the row key and the
formatting, then compares strings against the printed cells.

It also re-derives the two counts Section 4.10 prints for the 2:1 end of the sweep (clearance at two of three
budgets on Civil Comments, one of three on HateXplain) and fails if the sentence stops matching them.

Run:  python3 scripts/verify_v3_v4.py --docx manuscript/_ipm/VERA_manuscript.docx
Exit 1 on any mismatch.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
BUDGETS = ("0.05", "0.1", "0.2")
ROW = "V_reg_UD_linear"
REC = {"linear": "linear", "reg": "regressor", "clf": "classifier"}
RATIOS = (2, 5, 10)
FILES = {
    "HateXplain": {2: "hx_sweep_r2.json", 5: "hx_two_tier.json", 10: "hx_sweep_r10.json"},
    "Civil Comments": {2: "cc/sweep_cc_r2.json", 5: "cc/stageb.json", 10: "cc/sweep_cc_r10.json"},
}
SWAP = (("Reported primary", "cc/stageb.json"),
        ("DeBERTa-v3", "cc/swap_deberta-v3-base/stageb.json"),
        ("RoBERTa", "cc/swap_roberta-base/stageb.json"))
CHECKS = (("A_dev_to_test_pluralistic", "Registered direction (dev to test)"),
          ("B_swapfold_test_to_dev", "Swapped fold (test to dev)"),
          ("C1_dev_to_test_consensus_target", "Consensus target"),
          ("C2_dev_to_test_cost_5to1", "Alternate cost matrix (10 to 5)"))
BLABEL = {"0.05": "5%", "0.1": "10%", "0.2": "20%"}

HEADER11 = ["Regime", "Dev-CV choice", "AUC(ΔL>0) entropy", "AUC(V̂)", "Δ 5%",
            "Δ 10% [95% CI]", "Δ 20%", "P(> entropy) at 10%"]
HEADER12 = ["Check", "Budget", "Δ vs entropy [95% CI]", "MDE", "Verdict"]
HEADER13 = ["Primary member", "Gain per slot", "Δ vs entropy [95% CI]", "MDE", "AUC(ΔL>0)", "P"]


def load(rel):
    return json.loads((RES / rel).read_text(encoding="utf-8"))


def bud(blob, b):
    return blob["targets"]["pluralistic"]["budgets"][b]


def cell(blob, b, key=ROW):
    return bud(blob, b).get(key) or {}


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def fs(x):
    return "—" if x is None else f"{x:+.3f}"


def fci(c):
    if not c or c.get("diff_vs_ref") is None:
        return "—"
    return f"{c['diff_vs_ref']:+.3f} [{c['diff_ci_low']:+.3f}, {c['diff_ci_high']:+.3f}]"


def rows11():
    out = []
    for name, files in FILES.items():
        for r in RATIOS:
            d = load(files[r])
            c10 = cell(d, "0.1")
            out.append([f"{name}, {r}:1",
                        REC.get((d.get("dev_cv") or {}).get("estimator_of_record"), "—"),
                        f3(d["auc"]["pluralistic"].get("entropy")),
                        f3(d["auc"]["pluralistic"].get(ROW)),
                        fs(cell(d, "0.05").get("diff_vs_ref")), fci(c10),
                        fs(cell(d, "0.2").get("diff_vs_ref")),
                        "—" if c10.get("p_gt_ref") is None else f"{c10['p_gt_ref']:.2f}"])
    return out


def rows12():
    d2 = json.loads((ROOT / "numbers" / "D2_DIRECTION_CURRENT.json").read_text())
    out = []
    for key, label in CHECKS:
        for b in BUDGETS:
            g = (d2["cells"].get(key) or {}).get(b) or {}
            ok = bool((g.get("diff_vs_ref") or 0) > 0 and (g.get("diff_vs_ref") or 0) > (g.get("mde") or 0))
            out.append([label, BLABEL[b],
                        fci({"diff_vs_ref": g.get("diff_vs_ref"), "diff_ci_low": g.get("diff_ci_low"),
                             "diff_ci_high": g.get("diff_ci_high")}),
                        f"{g['mde']:.3f}", "clears" if ok else "below"])
    return out


def rows13():
    out = []
    for name, rel in SWAP:
        d = load(rel)
        c = cell(d, "0.1")
        out.append([name, fs(c.get("gain")), fci(c),
                    "—" if c.get("mde") is None else f"{c['mde']:.3f}",
                    f3(d["auc"]["pluralistic"].get(ROW)),
                    "—" if c.get("p_gt_ref") is None else f"{c['p_gt_ref']:.2f}"])
    return out


def caption_tables(doc):
    out, last = [], None
    for child in doc.element.body.iterchildren():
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
    return [["".join(t.text or "" for t in tc.iter(qn("w:t"))).strip()
             for tc in tr.iterchildren(qn("w:tc"))]
            for tr in tbl.iterchildren(qn("w:tr"))]


def section_text(doc, start, stops):
    out, seen = [], False
    for p in doc.paragraphs:
        t = p.text.strip()
        if not seen:
            if t.startswith(start):
                seen = True
            continue
        if any(t.startswith(s) for s in stops):
            break
        out.append(t)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", required=True)
    a = ap.parse_args()
    doc = Document(a.docx)
    pairs = {cap.split(".")[0].strip(): (cap, tbl) for cap, tbl in caption_tables(doc)}
    bad = 0

    for key, header, exp, ncol in (("Table 11", HEADER11, rows11(), 8),
                                   ("Table 12", HEADER12, rows12(), 5),
                                   ("Table 13", HEADER13, rows13(), 6)):
        if key not in pairs:
            print(f"FAIL {key}: no such table in the build")
            bad += 1
            continue
        got = table_cells(pairs[key][1])
        row_bad = 0
        if got[0] != header:
            print(f"FAIL {key}: header {got[0]} != {header}")
            row_bad += 1
        body = got[1:]
        if len(body) != len(exp):
            print(f"FAIL {key}: {len(body)} data rows against {len(exp)}")
            row_bad += 1
        for i, (g, e) in enumerate(zip(body, exp), 1):
            if g != e:
                print(f"FAIL {key} row {i}: build={g} artefact={e}")
                row_bad += 1
        bad += row_bad
        print(f"{'PASS' if row_bad == 0 else 'FAIL'} {key}: {len(body)} rows x {ncol} cells "
              f"compared cell-by-cell")

    # --- the counts Section 4.10 prints for the 2:1 end of the sweep ------------------------------------
    def clears(name, ratio):
        d = load(FILES[name][ratio])
        return sum(1 for b in BUDGETS if (cell(d, b).get("diff_ci_low") or -1) > 0)

    cc2, hx2 = clears("Civil Comments", 2), clears("HateXplain", 2)
    main_prose = " ".join(p.text for p in doc.paragraphs if "the interval clears zero in" in p.text)
    m = re.search(r"clears zero in (\d+) of the three budgets on Civil Comments and in (\d+) on HateXplain",
                  main_prose)
    if not m:
        print("FAIL the Section 4.10 sentence about the 2:1 sweep was not found")
        bad += 1
    elif (int(m.group(1)), int(m.group(2))) != (cc2, hx2):
        print(f"FAIL Section 4.10 prints {m.group(1)}/{m.group(2)} clear budgets at 2:1, "
              f"the artefacts give {cc2}/{hx2}")
        bad += 1
    else:
        print(f"PASS Section 4.10 claim: at 2:1 the interval clears at {cc2}/3 budgets on Civil Comments "
              f"and {hx2}/3 on HateXplain")

    # --- prose audit: every numeric token in Appendix D must be an artefact value -----------------------
    allowed = set()
    toks = lambda v: {f3(v), fs(v), f3(abs(v)), fs(abs(v))}  # noqa: E731
    for name, files in FILES.items():
        for r in RATIOS:
            d = load(files[r])
            allowed |= {f"{d['n_test']:,}", f"{d['n_dev']:,}", str(d["n_test"]), str(d["n_dev"])}
            for b in BUDGETS:
                for k in ("entropy", ROW, "V_reg_UD"):
                    c = bud(d, b).get(k) or {}
                    for fld in ("gain", "diff_vs_ref", "diff_ci_low", "diff_ci_high", "mde", "p_gt_ref"):
                        if c.get(fld) is not None:
                            allowed |= toks(c[fld])
                allowed.add(f3(d["auc"]["pluralistic"].get("entropy") or 0))
                allowed.add(f3(d["auc"]["pluralistic"].get(ROW) or 0))
            allowed |= {str(len(BUDGETS)), str(len(RATIOS)), str(len(FILES))}
    d2 = json.loads((ROOT / "numbers" / "D2_DIRECTION_CURRENT.json").read_text())
    for key in d2["cells"]:
        for b in BUDGETS:
            g = (d2["cells"].get(key) or {}).get(b) or {}
            for fld in ("gain", "diff_vs_ref", "diff_ci_low", "diff_ci_high", "mde", "p_gt_ref"):
                if g.get(fld) is not None:
                    allowed |= toks(g[fld])
    for name, rel in SWAP:
        d = load(rel)
        for k in ("entropy", ROW):
            if d["auc"]["pluralistic"].get(k) is not None:
                allowed.add(f3(d["auc"]["pluralistic"][k]))
        c = cell(d, "0.1")
        for fld in ("gain", "diff_vs_ref", "diff_ci_low", "diff_ci_high", "mde", "p_gt_ref"):
            if c.get(fld) is not None:
                allowed |= toks(c[fld])
    # counts the prose derives from the artefacts
    n_cells = len(FILES) * len(RATIOS) * len(BUDGETS)
    n_clear = sum(1 for name, files in FILES.items() for r in RATIOS for b in BUDGETS
                  if (cell(load(files[r]), b).get("diff_ci_low") or -1) > 0)
    n_pos = sum(1 for name, files in FILES.items() for r in RATIOS for b in BUDGETS
                if (cell(load(files[r]), b).get("diff_vs_ref") or 0) > 0)
    conf_pass = {k: sum(1 for b in BUDGETS
                        if ((d2["cells"].get(k) or {}).get(b) or {}).get("diff_vs_ref", 0)
                        > ((d2["cells"].get(k) or {}).get(b) or {}).get("mde", 0))
                 for k in d2["cells"]}
    spread = (max(cell(load(rel), "0.1")["diff_vs_ref"] for _n, rel in SWAP)
              - min(cell(load(rel), "0.1")["diff_vs_ref"] for _n, rel in SWAP))
    halfw = min((cell(load(rel), "0.1")["diff_ci_high"] - cell(load(rel), "0.1")["diff_ci_low"]) / 2.0
                for _n, rel in SWAP)
    allowed |= {str(n_cells), str(n_clear), str(n_cells - n_clear), str(n_pos),
                str(sum(conf_pass.values())), str(len(d2["cells"]) * len(BUDGETS)),
                str(len(CHECKS) * len(BUDGETS)), f3(spread), f3(halfw)}
    for k in conf_pass.values():
        allowed.add(str(k))
    protocol = {"5", "10", "20", "11", "12", "13", "2", "1", "3", "0.1", "4", "6", "7", "8", "9", "B", "C"}

    prose = " ".join(section_text(doc, "Appendix D.", ["References", "7. Future work"]))
    prose = re.sub(r"Table[s]? \d+", " ", prose)
    prose = re.sub(r"Section \d+(?:\.\d+)?", " ", prose)
    prose = re.sub(r"Appendix [A-Z]", " ", prose)
    unknown = sorted({t.group(0) for t in re.finditer(r"\d+(?:[.,]\d+)?", prose)
                      if t.group(0) not in allowed and t.group(0) not in protocol})
    print(f"prose audit: {len(unknown)} numeric token(s) not traceable to an artefact: {unknown[:12]}")
    if unknown:
        bad += 1

    main = " ".join(section_text(doc, "1. Introduction", ["Appendix"]))
    app = " ".join(section_text(doc, "Appendix", ["References"]))
    print(f"words: main text (1. Introduction -> before Appendix) {len(main.split())} | "
          f"appendix block {len(app.split())} | paragraphs {len(doc.paragraphs)} | "
          f"tables {len(doc.tables)}")
    print("RESULT:", "PASS" if bad == 0 else f"FAIL ({bad})")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
