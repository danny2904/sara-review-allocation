#!/usr/bin/env python3
"""Consistency audit (modules 2-4 of `kiem-tra-nhat-quan`) against the built manuscript.

The manuscript is generated from the Python content modules, so the audit runs on the built .docx and the
fixes go into the modules. Covers: term/notation variants, model and dataset name casing, the two spelling
conventions, and the notation the paper defines (so a symbol used two ways shows up).

    python3 scripts/audit_consistency.py --docx <built.docx>
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

from docx import Document

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def blocks(path: Path) -> list[str]:
    """Paragraph and table-cell text in true document order."""
    doc = Document(str(path))
    out = []
    for el in doc.element.body.iterchildren():
        tag = el.tag.split("}")[1]
        if tag == "p":
            out.append("".join(n.text or "" for n in el.iter(f"{W}t")))
        elif tag == "tbl":
            for tr in el.iter(f"{W}tr"):
                out.append(" | ".join("".join(n.text or "" for n in tc.iter(f"{W}t")) for tc in tr))
    return out


# (family, {label: regex}) — a finding is a family with >1 variant, each with its own count
FAMILIES = {
    "F1": {"F1": r"\bF1\b", "F-1": r"\bF-1\b", "F_1": r"\bF_1\b", "F1-score": r"\bF1-score\b"},
    "AUC": {"AUC": r"\bAUC\b", "AUROC": r"\bAUROC\b", "AUC-ROC": r"\bAUC-ROC\b"},
    "slot value": {"ΔL": r"ΔL", "dL": r"\bdL\b", "delta L": r"\bdelta L\b"},
    "estimate": {"V̂": r"V̂", "V-hat": r"\bV-hat\b", "Vreg": r"\bV_reg\b"},
    "cost": {"c_FN": r"c_FN", "cFN": r"\bcFN\b", "c_FP": r"c_FP"},
    "threshold": {"f*": r"f\*", "f star": r"\bf star\b"},
    "dropout": {"MC-dropout": r"MC-dropout", "mc_dropout": r"\bmc_dropout\b", "Monte-Carlo dropout": r"Monte-Carlo dropout"},
    "reviewer": {"pluralistic": r"\bpluralistic\b", "consensus": r"\bconsensus\b"},
    "gain": {"gain per slot": r"gain per slot", "gain/slot": r"gain/slot"},
    "headroom": {"headroom closed": r"headroom closed", "oracle-minus-entropy headroom": r"oracle-minus-entropy headroom"},
}
NAMES = {
    "RoBERTa": [r"\bRoBERTa\b", r"\bRoberta\b", r"\broberta\b"],
    "DeBERTa": [r"\bDeBERTa-v3\b", r"\bDeBERTa\b", r"\bdeberta\b"],
    "XLM-R": [r"\bXLM-R\b", r"\bXLMR\b", r"\bXLM-r\b"],
    "HateXplain": [r"\bHateXplain\b", r"\bHatexplain\b", r"\bhatexplain\b"],
    "Civil Comments": [r"\bCivil Comments\b", r"\bcivil_comments\b"],
    "SARA": [r"\bSARA\b", r"\bSvra\b"],
}
GB_US = {
    "normalis/ze": [r"\bnormalis", r"\bnormaliz"],
    "modell/ed": [r"\bmodelled\b|\bmodelling\b", r"\bmodeled\b|\bmodeling\b"],
    "generalis/ze": [r"\bgeneralis", r"\bgeneraliz"],
    "analys/ze": [r"\banalys", r"\banalyz"],
    "labell/ing": [r"\blabell", r"\blabeling\b|\blabeled\b"],
    "behaviour/behavior": [r"\bbehaviour", r"\bbehavior"],
    "centre/center": [r"\bcentre", r"\bcenter"],
    "optimis/ze": [r"\boptimis", r"\boptimiz"],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", required=True)
    args = ap.parse_args()
    text = "\n\n".join(blocks(Path(args.docx)))
    problems = 0

    print("== notation/term variants")
    for fam, variants in FAMILIES.items():
        counts = {lab: len(re.findall(rx, text)) for lab, rx in variants.items()}
        live = {k: v for k, v in counts.items() if v}
        if len(live) > 1:
            print(f"  VARIANT {fam}: {live}")
            problems += 1
        else:
            print(f"  ok      {fam}: {live}")

    print("== model/dataset names")
    for name, pats in NAMES.items():
        counts = {p: len(re.findall(p, text)) for p in pats}
        live = {k: v for k, v in counts.items() if v}
        variants = [k for k in live if k != pats[0]]
        if variants and live.get(pats[0], 0) == 0:
            print(f"  MISSING canonical {name}: {live}")
            problems += 1
        elif variants:
            print(f"  VARIANT {name}: {live}")
            problems += 1
        else:
            print(f"  ok      {name}: {live}")

    print("== spelling convention (pick one side)")
    for fam, (gb, us) in GB_US.items():
        a, b = len(re.findall(gb, text, re.I)), len(re.findall(us, text, re.I))
        if a and b:
            print(f"  MIXED   {fam}: GB={a} US={b}")
            problems += 1
        else:
            print(f"  ok      {fam}: GB={a} US={b}")

    print("== absolute/comparative claims worth a second look")
    for pat, label in ((r"\b(best|highest|lowest|strongest|weakest|worst)\b", "superlative"),
                       (r"\bboth datasets\b", "both-datasets claim"),
                       (r"\bnever\b|\balways\b", "absolute"),
                       (r"P\(> entropy\) = 1\.00", "P = 1.00 claim")):
        hits = re.findall(pat, text)
        print(f"  {label}: {len(hits)}")

    print(f"\n{problems} variant/consistency problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
