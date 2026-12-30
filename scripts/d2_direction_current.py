#!/usr/bin/env python3
"""d2_direction_current.py — REV-17: regenerate the four directional-check cells on the current pipeline.

Table D.2 (Supplement) printed the four configuration cells of the pre-registered directional-check run
of 18 September — the all-feature regressor on the old scoring convention. The panel noted that these
numbers are from a superseded pipeline. This script re-runs the same four cells on the pipeline the
tables use (pre-registered regressor on U+D, deterministic scoring convention, HistGB 400/0.05/31/L2 1.0
seed 42, paired bootstrap 4,000 resamples seed 42, DET = 2.8 sd of the paired difference), HateXplain:

  A  registered direction    fit on dev, evaluate on test, pluralistic target (the Table 4 cell)
  B  swapped fold            fit on test, evaluate on dev, pluralistic target
  C  consensus target        fit on dev, evaluate on test, the annotation-consensus target
  D  alternate cost matrix   fit on dev, evaluate on test, ratio 10:5 (configs/sweep_hx_r2.json: the
                             missed-harm side scaled by 0.4, the false-flag side fixed — the Table
                             D.1 regime), which is the hx_sweep_r2.json cell

Checks inside the script: cell A must reproduce hx_two_tier.json's V_reg_UD and cell D must reproduce
hx_sweep_r2.json's V_reg_UD at every budget (same fits, same seed).

  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -u scripts/d2_direction_current.py \
      --out numbers/D2_DIRECTION_CURRENT.json --bootstrap-iters 4000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import d3_baselines as D  # noqa: E402
from vera import metrics as mt  # noqa: E402
from vera import review as rv  # noqa: E402

BUDGETS = ("0.05", "0.1", "0.2")
CELLS = ("A_dev_to_test_pluralistic", "B_swapfold_test_to_dev",
         "C1_dev_to_test_consensus_target", "C2_dev_to_test_cost_5to1")


def _fit_eval(y_fit, X_fit, y_eval, X_eval, ent_eval, iters):
    reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                        l2_regularization=1.0, random_state=42)
    reg.fit(X_fit, y_fit)
    v = reg.predict(X_eval)
    out = {}
    for b in BUDGETS:
        res = mt.bootstrap_gain(y_eval, {"entropy": ent_eval, "V_reg_UD": v},
                                budget_frac=float(b), iters=iters, seed=42)
        out[b] = res["V_reg_UD"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "D2_DIRECTION_CURRENT.json"))
    ap.add_argument("--bootstrap-iters", type=int, default=4000)
    args = ap.parse_args()

    splits = D.load_hx()
    dev, test = splits["dev"], splits["test"]
    ent = {"dev": np.array([r["entropy"] for r in dev["rows"]], float),
           "test": np.array([r["entropy"] for r in test["rows"]], float)}
    cells = {}

    # A: registered direction; B: swapped fold
    cells["A_dev_to_test_pluralistic"] = _fit_eval(dev["y"], dev["X"]["UD"], test["y"], test["X"]["UD"],
                                                   ent["test"], args.bootstrap_iters)
    cells["B_swapfold_test_to_dev"] = _fit_eval(test["y"], test["X"]["UD"], dev["y"], dev["X"]["UD"],
                                                ent["dev"], args.bootstrap_iters)

    # C: consensus target (annotation consensus; majority label, tie towards the harm-ordered label)
    import hx_ceiling as hc  # noqa: E402
    cfg = D._read(ROOT / "configs" / "killtest.json")
    cost = rv.cost_matrix(cfg)
    yc = {}
    for split_name in ("dev", "test"):
        d = hc.load_split(split_name)
        yc[split_name] = rv.review_value(d["probs"], d["annotators"], cost, draws=0, seed=42)["dL_consensus"]
    cells["C1_dev_to_test_consensus_target"] = _fit_eval(yc["dev"], dev["X"]["UD"], yc["test"],
                                                         test["X"]["UD"], ent["test"], args.bootstrap_iters)

    # D: alternate cost matrix (ratio 10:5, configs/sweep_hx_r2.json)
    cfg2 = D._read(ROOT / "configs" / "sweep_hx_r2.json")
    cost2 = rv.cost_matrix(cfg2)
    y2 = {}
    for nm, s in (("dev", dev), ("test", test)):
        p_ann, pred = s["p_ann"], s["pred"]
        lm = (cost2[pred] * p_ann).sum(axis=1)
        lr = np.einsum("ni,ij,nj->n", p_ann, cost2, p_ann)
        y2[nm] = lm - lr
    cells["C2_dev_to_test_cost_5to1"] = _fit_eval(y2["dev"], dev["X"]["UD"], y2["test"], test["X"]["UD"],
                                                  ent["test"], args.bootstrap_iters)

    # checks: A against hx_two_tier.json, D against hx_sweep_r2.json (same cell, same protocol)
    def _old(rel, key="V_reg_UD"):
        blob = json.loads((ROOT / "results" / rel).read_text())
        return blob["targets"]["pluralistic"]["budgets"]

    worst, n = 0.0, 0
    for rel, cname in (("hx_two_tier.json", "A_dev_to_test_pluralistic"),
                       ("hx_sweep_r2.json", "C2_dev_to_test_cost_5to1")):
        old = _old(rel)
        for b in BUDGETS:
            o = old[b][ "V_reg_UD" ]
            n_ = cells[cname][b]
            for k_ in ("gain", "diff_vs_ref", "mde"):
                worst = max(worst, abs(o[k_] - n_[k_]))
                n += 1
    print(f"check vs hx_two_tier / hx_sweep_r2: {n} cells, max abs diff {worst:.3e}", flush=True)
    if worst > 1e-6:
        raise SystemExit("regenerated cell disagrees with the stored artefact — stop")

    out = {"stage": "review2-REV17-D2-current", "corpus": "hx", "n_dev": int(len(dev["y"])),
           "n_test": int(len(test["y"])), "bootstrap_iters": args.bootstrap_iters,
           "check_max_abs_diff_vs_stored": worst, "cells": cells}
    for k, v in cells.items():
        print(k, " ".join(f"{b}: Δ {v[b]['diff_vs_ref']:+.3f} [{v[b]['diff_ci_low']:+.3f}, "
                          f"{v[b]['diff_ci_high']:+.3f}] DET {v[b]['mde']:.3f} "
                          f"clear={bool(v[b]['diff_vs_ref'] > v[b]['mde'])}" for b in BUDGETS), flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
