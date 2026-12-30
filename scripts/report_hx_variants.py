#!/usr/bin/env python3
"""Print the HateXplain cells the manuscript prints, for each scoring variant that was produced.

Variant F = the frozen artefact (the numbers the manuscript currently carries; produced by an unseeded
K-pass MC-mean score, so it is not reproducible).
Variant A = the same convention with the dropout passes seeded.
Variant B = the paper's stated convention (deterministic pass as the score, seeded passes only for the
dropout-variance feature).

    python3 scripts/report_hx_variants.py --frozen <path> --a <path> --b <path>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROWS = [
    ("pluralistic", "entropy", "gain", "entropy gain/slot"),
    ("pluralistic", "V_reg_UD", "gain", "deployable gain/slot"),
    ("pluralistic", "V_reg_UD", "diff_vs_ref", "deployable delta vs entropy"),
    ("pluralistic", "V_reg_UD", "mde", "its MDE (>= delta is required)"),
    ("pluralistic", "V_reg_UD", "p_gt_ref", "P(> entropy) (>= 0.95 required)"),
    ("pluralistic", "V_reg_UD", "headroom_closed_vs_entropy", "headroom closed"),
    ("pluralistic", "V_reg_UD_linear", "headroom_closed_vs_entropy", "pre-registered-linear variant"),
    ("pluralistic", "V_clf_UD", "headroom_closed_vs_entropy", "classifier variant"),
    ("pluralistic", "V_reg_CEIL", "headroom_closed_vs_entropy", "annotation ceiling"),
    ("pluralistic", "oracle_dL", "gain", "oracle"),
    ("pluralistic", "V_shuffled_control", "gain", "shuffled control"),
    ("consensus", "V_reg_UD_cons", "headroom_closed_vs_entropy", "consensus reviewer"),
    ("consensus", "V_reg_CEIL_cons", "headroom_closed_vs_entropy", "consensus ceiling"),
]


def get(doc, group, bud, sig, field):
    return (doc.get("targets", {}).get(group, {}).get("budgets", {}).get(bud, {}) or {}).get(sig, {}).get(field)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--a", default="")
    ap.add_argument("--b", default="")
    args = ap.parse_args()
    variants = {"F": json.loads(Path(args.frozen).read_text())}
    for tag, path in (("A", args.a), ("B", args.b)):
        if path:
            variants[tag] = json.loads(Path(path).read_text())

    for bud in ("0.05", "0.1", "0.2"):
        print(f"\n=== budget {bud}")
        print(f"{'cell':32s} " + " ".join(f"{t:>10}" for t in variants))
        for group, sig, field, label in ROWS:
            vals = []
            for tag, doc in variants.items():
                v = get(doc, group, bud, sig, field)
                vals.append("         -" if v is None else f"{v:>10.3f}")
            print(f"{label:32s} " + " ".join(vals))
    print("\ngate check (delta > MDE and P >= 0.95), pluralistic deployable:")
    for bud in ("0.05", "0.1", "0.2"):
        for tag, doc in variants.items():
            d = get(doc, "pluralistic", bud, "V_reg_UD", "diff_vs_ref")
            m = get(doc, "pluralistic", bud, "V_reg_UD", "mde")
            p = get(doc, "pluralistic", bud, "V_reg_UD", "p_gt_ref")
            if None in (d, m, p):
                continue
            print(f"  {tag} @{bud}: delta {d:+.3f} vs MDE {m:.3f} -> {'PASS' if d > m else 'FAIL'}; "
                  f"P {p:.3f} -> {'PASS' if p >= 0.95 else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
