#!/usr/bin/env python3
"""Compare the printed HateXplain cells (frozen artefact vs a re-run) and state whether each still holds.

    python3 scripts/compare_hx_cells.py --old <frozen hx_two_tier.json> --new <new hx_two_tier.json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PLUR = [("entropy", "gain"), ("V_reg_UD", "gain"), ("V_reg_UD", "diff_vs_ref"), ("V_reg_UD", "mde"),
        ("V_reg_UD", "p_gt_ref"), ("V_reg_UD", "headroom_closed_vs_entropy"),
        ("V_reg_UD_linear", "headroom_closed_vs_entropy"), ("V_clf_UD", "headroom_closed_vs_entropy"),
        ("V_reg_UD", "headroom_closed_vs_entropy"), ("V_reg_CEIL", "headroom_closed_vs_entropy"),
        ("oracle_dL", "gain"), ("V_shuffled_control", "gain"),
        ("ens_js_mean", "p_gt_ref"), ("ens_mean_pmax_low", "p_gt_ref"), ("mc_dropout", "p_gt_ref"),
        ("rt_js_mean", "gain"), ("ambiguity_ceiling", "gain"), ("flip_prob_ceiling", "gain")]
CONS = [("entropy", "gain"), ("V_reg_UD_cons", "headroom_closed_vs_entropy"),
        ("V_clf_UD_cons", "headroom_closed_vs_entropy")]
GROUP = {"V_reg_UD_cons": "consensus", "V_clf_UD_cons": "consensus"}


def cell(doc, group, bud, sig, field):
    return (doc.get("targets", {}).get(group, {}).get("budgets", {}).get(bud, {}) or {}).get(sig, {}).get(field)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    args = ap.parse_args()
    o = json.loads(Path(args.old).read_text())
    n = json.loads(Path(args.new).read_text())

    changed = same = 0
    for bud in ("0.05", "0.1", "0.2"):
        for sig, field in PLUR:
            g = GROUP.get(sig, "pluralistic")
            a, b = cell(o, g, bud, sig, field), cell(n, g, bud, sig, field)
            if a is None or b is None:
                continue
            ok = f"{a:.3f}" == f"{b:.3f}"
            changed += 0 if ok else 1
            same += 1 if ok else 0
            print(f"{g[:4]}@{bud:4s} {sig:18s} {field:26s} {a:>9.4f} -> {b:>9.4f}  "
                  f"{'same' if ok else 'CHANGED'}")
    print(f"\n{changed} of {changed + same} printed cells change at 3 decimals")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
