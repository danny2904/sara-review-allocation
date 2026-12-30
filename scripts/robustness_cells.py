#!/usr/bin/env python3
"""Print the robustness cells the new §5 material needs: cost-ratio sweep, primary swap, Step 0D configs."""
from __future__ import annotations

import json
from pathlib import Path


def bud(doc, group, b, sig):
    return ((doc.get("targets") or {}).get(group, {}).get("budgets", {}) or {}).get(b, {}).get(sig) or {}


def show(tag, cell):
    if not cell:
        print(f"  {tag:34s} (missing)")
        return
    print(f"  {tag:34s} gain {cell.get('gain', float('nan')):+.3f}  delta {cell.get('diff_vs_ref', float('nan')):+.3f} "
          f"CI [{cell.get('ci', [float('nan'), float('nan')])[0]:+.3f},{cell.get('ci', [float('nan'), float('nan')])[1]:+.3f}] "
          f"MDE {cell.get('mde', float('nan')):.3f} P {cell.get('p_gt_ref', float('nan')):.3f} "
          f"headroom {cell.get('headroom_closed_vs_entropy', float('nan')):.1f}")


print("=== cost-ratio sweep on Civil Comments (deployable row, 10% budget; 5:1 is the headline)")
for tag, f in (("2:1", "results/cc/sweep_cc_r2.json"), ("5:1 (headline)", "results/cc/stageb.json"),
               ("10:1", "results/cc/sweep_cc_r10.json")):
    d = json.loads(Path(f).read_text())
    show(f"CC {tag} V_reg_UD @10%", bud(d, "pluralistic", "0.1", "V_reg_UD"))
    show(f"CC {tag} entropy @10%", bud(d, "pluralistic", "0.1", "entropy"))

print("\n=== cost-ratio sweep on HateXplain (deployable row, 10%)")
for tag, f in (("2:1", "results/hx_sweep_r2.json"), ("5:1 (headline)", "results/hx_two_tier.json"),
               ("10:1", "results/hx_sweep_r10.json")):
    d = json.loads(Path(f).read_text())
    show(f"HX {tag} V_reg_UD @10%", bud(d, "pluralistic", "0.1", "V_reg_UD"))
    show(f"HX {tag} entropy @10%", bud(d, "pluralistic", "0.1", "entropy"))

print("\n=== primary-member swap on Civil Comments (10%)")
base = json.loads(Path("results/cc/stageb.json").read_text())
show("primary xlm-roberta (headline)", bud(base, "pluralistic", "0.1", "V_reg_UD"))
for s in ("deberta-v3-base", "roberta-base"):
    d = json.loads(Path(f"results/cc/swap_{s}/stageb.json").read_text())
    print(f"  -- primary {s}: estimator of record {d.get('dev_cv', {}).get('estimator_of_record')} "
          f"(dev CV {json.dumps(d.get('dev_cv', {}).get('gains_at_10pct'))})")
    for sig in ("V_reg_UD", "V_reg_UD_linear", "V_clf_UD"):
        show(f"    {s} {sig} @10%", bud(d, "pluralistic", "0.1", sig))

print("\n=== Step 0D robustness configs (HateXplain, ALL feature blocks)")
s = json.loads(Path("results/step0d.json").read_text())
for cfg in s["results"]:
    g = cfg["gains"]["0.1"]["V_reg_ALL"]
    print(f"  {cfg['config']:34s} n={cfg['n']} delta {g['diff_vs_entropy']:+.3f} MDE {g['mde']:.3f} "
          f"P {g['p_gt_ref']:.3f} pass@5/10/20 = {cfg['primary_endpoint_pass']}")
