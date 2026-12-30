#!/usr/bin/env python3
"""m4_ablation_ci.py — REV-21: paired-bootstrap intervals for the Table 5 ablation blocks.

m4_ablation.py prints point gains per block. The panel noted that Table 5 carries no interval for any
ablation block though the bootstrap exists elsewhere. This script refits the same five blocks that
Table 5 prints (pred_only, U_only, D_only, D_plus_pred, U_plus_D) with the same protocol as
m4_ablation.py (HistGB, 400 iters / 0.05 / 31 leaves / L2 1.0, seed 42, fit on dev, read once on test)
and runs the paired bootstrap of vera.metrics over test items at the 10% budget:

  * per block: gain, gain CI, the paired difference against entropy with its 95% interval, DET (2.8 sd
    of the paired difference), Pr(Delta > 0), headroom closed;
  * the inter-block comparison the text makes (D + pred against U + D): paired difference with its
    interval and Pr(Delta > 0).

The point gains reproduce M4_ABLATION.json block gains exactly (checked inside the script).

  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -u scripts/m4_ablation_ci.py \
      --out numbers/M4_ABLATION_CI.json --bootstrap-iters 4000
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

from vera import metrics as mt  # noqa: E402
import d3_baselines as d3  # noqa: E402

BLOCKS = ("pred_only", "U_only", "D_only", "D_plus_pred", "U_plus_D")
BUDGET = 0.1


def run(name: str, iters: int) -> dict:
    splits = d3.load_hx() if name == "hx" else d3.load_binary(name)
    dev, test = splits["dev"], splits["test"]
    U = d3.U_HX if name == "hx" else d3.U_BIN
    D = d3.D_HX if name == "hx" else d3.D_BIN

    def mat(sp, names):
        if name == "hx":
            import hx_ceiling as hc  # noqa: E402
            return hc.matrix(sp["rows"], names)
        return np.column_stack([np.array([r[c] for r in sp["rows"]], float) for c in names])

    pred_d = dev["pred"].astype(float)[:, None]
    pred_t = test["pred"].astype(float)[:, None]
    mats = {
        "pred_only": (pred_d, pred_t),
        "U_only": (mat(dev, U), mat(test, U)),
        "D_only": (mat(dev, D), mat(test, D)),
        "D_plus_pred": (np.column_stack([mat(dev, D), pred_d]), np.column_stack([mat(test, D), pred_t])),
        "U_plus_D": (dev["X"]["UD"], test["X"]["UD"]),
    }
    y_d, y_t = dev["y"], test["y"]
    signals = {"entropy": np.array([r["entropy"] for r in test["rows"]], float)}
    for bname in BLOCKS:
        Xd, Xt = mats[bname]
        reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                            l2_regularization=1.0, random_state=42).fit(Xd, y_d)
        signals[bname] = reg.predict(Xt)
    print(f"[{name}] bootstrap over entropy + {len(BLOCKS)} blocks ({iters} resamples)", flush=True)
    res = mt.bootstrap_gain(y_t, signals, budget_frac=BUDGET, iters=iters, seed=42)
    oracle = float(np.sort(y_t)[::-1][: mt.budget_items(len(y_t), BUDGET)].mean())
    eg = res["entropy"]["gain"]
    out = {"n_dev": int(len(y_d)), "n_test": int(len(y_t)), "k": int(mt.budget_items(len(y_t), BUDGET)),
           "oracle": oracle, "entropy": res["entropy"], "blocks": {}}
    for bname in BLOCKS:
        r = dict(res[bname])
        r["headroom_closed_vs_entropy"] = (
            float((r["gain"] - eg) / (oracle - eg)) if abs(oracle - eg) > 1e-9 else float("nan"))
        out["blocks"][bname] = r
    # inter-block comparison the text makes: D + pred against U + D
    res2 = mt.bootstrap_gain(y_t, {"U_plus_D": signals["U_plus_D"], "D_plus_pred": signals["D_plus_pred"]},
                             budget_frac=BUDGET, iters=iters, seed=42)
    out["D_plus_pred_vs_U_plus_D"] = res2["D_plus_pred"]
    v = out["blocks"]["D_plus_pred"]
    print(f"[{name}] D+pred {v['gain']:+.3f} Δ_ent {v['diff_vs_ref']:+.3f} "
          f"[{v['diff_ci_low']:+.3f}, {v['diff_ci_high']:+.3f}] | vs U+D "
          f"{out['D_plus_pred_vs_U_plus_D']['diff_vs_ref']:+.3f} "
          f"[{out['D_plus_pred_vs_U_plus_D']['diff_ci_low']:+.3f}, "
          f"{out['D_plus_pred_vs_U_plus_D']['diff_ci_high']:+.3f}]", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "M4_ABLATION_CI.json"))
    ap.add_argument("--corpora", default="cc,hx,detox,mhs")
    ap.add_argument("--bootstrap-iters", type=int, default=4000)
    args = ap.parse_args()
    out = {"stage": "review2-REV21-ablation-ci", "budget": "0.1",
           "bootstrap_iters": args.bootstrap_iters, "corpora": {}}
    for name in [c.strip() for c in args.corpora.split(",")]:
        out["corpora"][name] = run(name, args.bootstrap_iters)
    # the point gains must reproduce numbers/M4_ABLATION.json (same fits, same seed)
    ref = ROOT / "numbers" / "M4_ABLATION.json"
    if ref.exists():
        old = json.loads(ref.read_text())["corpora"]
        worst = 0.0
        for name, blk in out["corpora"].items():
            for b in BLOCKS:
                g_old = ((old.get(name) or {}).get("blocks") or {}).get(b, {}).get("gain_10")
                if g_old is not None:
                    worst = max(worst, abs(blk["blocks"][b]["gain"] - g_old))
        out["reproduces_M4_ABLATION_max_abs_diff"] = worst
        print(f"max |gain - M4_ABLATION.gain_10| = {worst:.3e}")
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
