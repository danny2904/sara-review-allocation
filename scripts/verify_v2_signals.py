#!/usr/bin/env python3
"""Verify Appendix C (the signal inventory) against the artefacts.

Reads the built .docx back and compares every cell of Tables 9 and 10, and every numeric token in the
appendix prose, with an independent recomputation from `results/hx_two_tier.json` and
`results/cc/stageb.json` — the two artefacts the results section itself is built from.

The recomputation below deliberately does NOT import `manuscript/content_v2_signals.py`, and re-declares
the label-to-key mapping: a verifier that reuses the producer's labels proves only that the code is
deterministic, not that the printed rows are the artefact's.

It also guards the one claim Section 4.10 now makes about the inventory — that the validation-selected
linear estimator is the only deployable row clearing its own interval at every budget on both corpora —
so the sentence cannot go stale silently.

Run:  python3 scripts/verify_v2_signals.py --docx manuscript/_ipm/VERA_manuscript.docx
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
HX_PATH = ROOT / "results" / "hx_two_tier.json"
CC_PATH = ROOT / "results" / "cc" / "stageb.json"
S0B_PATH = ROOT / "results" / "step0b.json"
S0C_PATH = ROOT / "results" / "step0c.json"

BUDGETS = ("0.05", "0.1", "0.2")
HEADER = ["Signal", "Family", "AUC(ΔL>0)", "Gain 5%", "Gain 10%", "Gain 20%",
          "Δ vs entropy at 10% [95% CI]", "P(> entropy)"]

# label -> (artefact key, family) — re-declared here on purpose (see the docstring).
HX_SPEC = [
    ("Entropy (reference)", "entropy", "uncertainty"),
    ("Margin", "margin_low", "uncertainty"),
    ("MC-dropout", "mc_dropout", "uncertainty"),
    ("Ensemble JSD, mean", "ens_js_mean", "ensemble"),
    ("Ensemble mean p_max", "ens_mean_pmax_low", "ensemble"),
    ("Round-trip divergence", "rt_js_mean", "localisation"),
    ("kNN disagreement", "knn_agree_10_low", "localisation"),
    ("V̂ regressor, U only", "V_reg_U", "learned value"),
    ("V̂ regressor, D only", "V_reg_D", "learned value"),
    ("V̂ regressor, U+D", "V_reg_UD", "learned value"),
    ("V̂ linear, U+D", "V_reg_UD_linear", "learned value"),
    ("V̂ classifier, U+D", "V_clf_UD", "learned value"),
    ("V̂ regressor, U+D+R+K", "V_reg_ALL", "learned value"),
    ("V̂ linear, U+D+R+K", "V_reg_ALL_linear", "learned value"),
    ("Annotation disagreement", "ambiguity_ceiling", "annotation-informed"),
    ("flip_prob", "flip_prob_ceiling", "annotation-informed"),
    ("V̂ regressor, ceiling", "V_reg_CEIL", "annotation-informed"),
    ("V̂ classifier, ceiling", "V_clf_CEIL", "annotation-informed"),
    ("Shuffled control", "V_shuffled_control", "control"),
    ("Random", "random", "control"),
    ("Oracle", "oracle_dL", "control"),
]
CC_SPEC = [
    ("Entropy (reference)", "entropy", "uncertainty"),
    ("Margin", "margin_low", "uncertainty"),
    ("MC-dropout", "mc_dropout", "uncertainty"),
    ("Ensemble JSD, mean", "ens_js_mean", "ensemble"),
    ("Ensemble JSD, max", "ens_js_max", "ensemble"),
    ("Ensemble vote entropy", "ens_vote_entropy", "ensemble"),
    ("Ensemble agreement, primary", "ens_agree_primary_low", "ensemble"),
    ("Ensemble p(toxic) std", "ens_prob_toxic_std", "ensemble"),
    ("Ensemble mean p_max", "ens_mean_pmax_low", "ensemble"),
    ("V̂ regressor, U only", "V_reg_U", "learned value"),
    ("V̂ regressor, D only", "V_reg_D", "learned value"),
    ("V̂ regressor, U+D", "V_reg_UD", "learned value"),
    ("V̂ linear, U+D", "V_reg_UD_linear", "learned value"),
    ("V̂ classifier, U+D", "V_clf_UD", "learned value"),
    ("Annotation disagreement", "ambiguity_ceiling", "annotation-informed"),
    ("flip_prob", "flip_prob_ceiling", "annotation-informed"),
    ("V̂ regressor, ceiling", "V_reg_CEIL", "annotation-informed"),
    ("V̂ classifier, ceiling", "V_clf_CEIL", "annotation-informed"),
    ("Shuffled control", "V_shuffled_control", "control"),
    ("Random", "random", "control"),
    ("Oracle", "oracle_dL", "control"),
]
DEPLOYABLE = {"uncertainty", "ensemble", "localisation", "learned value"}


def f3(x):
    return f"{x:.3f}"


def fs(x):
    return f"{x:+.3f}"


def fnum(x):
    return "—" if x is None else f"{x:.3f}"


def expected_rows(blob, spec):
    b = blob["targets"]["pluralistic"]["budgets"]
    auc = blob["auc"]["pluralistic"]
    rows = []
    for label, key, fam in spec:
        cells = [b[x].get(key) or {} for x in BUDGETS]
        ref = cells[1] or {}
        delta = "—" if ref.get("diff_vs_ref") is None else \
            f"{fs(ref['diff_vs_ref'])} [{fs(ref['diff_ci_low'])}, {fs(ref['diff_ci_high'])}]"
        p = "—" if ref.get("p_gt_ref") is None else f"{ref['p_gt_ref']:.2f}"
        rows.append([label, fam, fnum(auc.get(key)),
                     *["—" if c.get("gain") is None else fs(c["gain"]) for c in cells], delta, p])
    return rows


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
    rows = []
    for tr in tbl.iterchildren(qn("w:tr")):
        rows.append(["".join(t.text or "" for t in tc.iter(qn("w:t"))).strip()
                     for tc in tr.iterchildren(qn("w:tc"))])
    return rows


def section_text(doc, start, stops):
    """Paragraphs from the one starting with `start` up to the first that starts with a stop prefix."""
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

    hx = json.loads(HX_PATH.read_text(encoding="utf-8"))
    cc = json.loads(CC_PATH.read_text(encoding="utf-8"))
    s0b = json.loads(S0B_PATH.read_text(encoding="utf-8"))
    s0c = json.loads(S0C_PATH.read_text(encoding="utf-8"))
    doc = Document(a.docx)
    pairs = {cap.split(".")[0].strip(): (cap, tbl) for cap, tbl in caption_tables(doc)}
    bad = 0

    for key, spec, blob in (("Table 9", HX_SPEC, hx), ("Table 10", CC_SPEC, cc)):
        if key not in pairs:
            print(f"FAIL {key}: no such table in the build")
            bad += 1
            continue
        got = table_cells(pairs[key][1])
        exp = expected_rows(blob, spec)
        if got[0] != HEADER:
            print(f"FAIL {key}: header {got[0]} != {HEADER}")
            bad += 1
        body = got[1:]
        if len(body) != len(exp):
            print(f"FAIL {key}: {len(body)} data rows against {len(exp)}")
            bad += 1
            continue
        row_bad = 0
        for i, (g, e) in enumerate(zip(body, exp), 1):
            if g != e:
                print(f"FAIL {key} row {i}: build={g} artefact={e}")
                row_bad += 1
        bad += row_bad
        print(f"{'PASS' if row_bad == 0 else 'FAIL'} {key}: {len(body)} rows x {len(exp[0])} cells "
              f"compared cell-by-cell")

    # --- the claim Section 4.10 makes about this appendix -----------------------------------------------
    def clear_set(blob, spec):
        b = blob["targets"]["pluralistic"]["budgets"]
        return {key for label, key, fam in spec
                if fam in DEPLOYABLE and key != "entropy"
                and all(b[x][key]["diff_ci_low"] > 0 for x in BUDGETS)}

    only = clear_set(hx, HX_SPEC) & clear_set(cc, CC_SPEC)
    if only != {"V_reg_UD_linear"}:
        print(f"FAIL the §4.10 claim: rows clearing every budget on both corpora = {sorted(only)}, "
              f"expected ['V_reg_UD_linear']")
        bad += 1
    else:
        print("PASS §4.10 claim: V_reg_UD_linear is the only deployable row clearing its interval at "
              "5/10/20% on both corpora")

    # --- prose audit: every numeric token must be a value an artefact produces --------------------------
    allowed = set()
    for blob, spec in ((hx, HX_SPEC), (cc, CC_SPEC)):
        b = blob["targets"]["pluralistic"]["budgets"]
        auc = blob["auc"]["pluralistic"]
        for label, key, fam in spec:
            for x in BUDGETS:
                c = b[x].get(key) or {}
                if c.get("gain") is not None:
                    allowed |= {fs(c["gain"]), f3(abs(c["gain"]))}
                if c.get("diff_vs_ref") is not None:
                    allowed |= {fs(c["diff_vs_ref"]), f3(abs(c["diff_vs_ref"]))}
            if auc.get(key) is not None:
                allowed.add(f3(auc[key]))
        allowed |= {str(len(spec)), f"{blob['n_test']:,}", f"{blob['n_dev']:,}", str(blob['n_test']),
                    str(blob['n_dev'])}
        allowed.add(str(sum(1 for _, _, fam in spec if fam in DEPLOYABLE)))
        for x in BUDGETS:
            ent_auc = auc["entropy"]
            inv = [1 for label, key, fam in spec
                   if fam in DEPLOYABLE and key != "entropy" and auc.get(key) is not None
                   and auc[key] > ent_auc and b[x][key]["gain"] < b[x]["entropy"]["gain"]]
            allowed.add(str(len(inv)))
    # the Step 0 feasibility numbers the prose quotes, each read from its own artefact
    for v in (s0b["aucs"]["annotator_disagreement"], s0b["aucs"]["V_cls_ALL"], s0b["aucs"]["V_reg_E"],
              s0c["aucs"]["ens_vote_entropy"], s0c["aucs"]["V_clf_ALL"]):
        allowed.add(f3(v))
    for v in (s0b["gains"]["0.1"]["annotator_disagreement"]["gain"], s0b["gains"]["0.1"]["entropy"]["gain"]):
        allowed |= {fs(v), f3(abs(v))}
    # protocol constants and section/table pointers, not measurements
    protocol = {"5", "10", "20", "9", "10", "18", "5.2", "B", "13", "0.1"}

    prose = " ".join(section_text(doc, "Appendix C.", ["Appendix D.", "7. Future work", "References"]))
    prose = re.sub(r"\[\d+(?:,\s*\d+)*\]", " ", prose)             # [n] are render-time ref numbers
    prose = re.sub(r"Table[s]? \d+", " ", prose)
    unknown = [tok.group(0) for tok in re.finditer(r"\d+(?:[.,]\d+)?", prose)
               if tok.group(0) not in allowed and tok.group(0) not in protocol]
    print(f"prose audit: {len(unknown)} numeric token(s) not traceable to an artefact: "
          f"{sorted(set(unknown))[:12]}")
    if unknown:
        bad += 1

    # --- word split, so the block's size is on the record ------------------------------------------------
    main = " ".join(section_text(doc, "1. Introduction", ["Appendix"]))
    app = " ".join(section_text(doc, "Appendix", ["References"]))
    print(f"words: main text (1. Introduction -> before Appendix) {len(main.split())} | "
          f"appendix block {len(app.split())} | paragraphs {len(doc.paragraphs)} | "
          f"tables {len(doc.tables)}")

    print("RESULT:", "PASS" if bad == 0 else f"FAIL ({bad})")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
