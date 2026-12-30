#!/usr/bin/env python3
"""Bootstrap intervals for the GHC feature-block ablation from the archived GHC member predictions.

Rebuilds the same HistGB ablation blocks of c5_ghc_analysis_v2.py / m4_ablation.py (seed 42) from
results/ghc_c5/member_*.json and the frozen GHC split, verifies the point gains against
numbers/C5_GHC_v2.json, and computes the paired bootstrap against entropy and D+pred vs U+D.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import c5_ghc_analysis_v2 as c5  # noqa: E402
from vera import metrics as mt  # noqa: E402
from vera.review_cc import cost_matrix_cc  # noqa: E402

SEED = 42
BUDGET = 0.10
cfg = json.loads((ROOT / "configs/step1_cc.json").read_text())
cost = cost_matrix_cc(cfg)

arts = c5.load_members()
rows = {}
for split in ("dev", "test"):
    items = c5.load_items(split)
    rows[split], _ = c5.build_features(items, arts, split)
U, D = c5.U_FEATURES, c5.D_FEATURES
def mat(s, names):
    return np.column_stack([np.array([r[c] for r in rows[s]], dtype=float) for c in names])
p = {s: np.array([r["prob_toxic"] for r in rows[s]], dtype=float) for s in ("dev", "test")}
f = {s: np.array([r["f"] for r in rows[s]], dtype=float) for s in ("dev", "test")}
t_star, _thr = c5.dev_optimal_threshold(p["dev"], f["dev"], cost)
pred = {s: (p[s] >= t_star).astype(float) for s in ("dev", "test")}
y = {s: c5.slot_target(pred[s].astype(int), f[s], cost) for s in ("dev", "test")}
blocks = {
    "D_plus_pred": (np.column_stack([mat("dev", D), pred["dev"]]), np.column_stack([mat("test", D), pred["test"]])),
    "U_plus_D": (mat("dev", U + D), mat("test", U + D)),
}
ent = np.array([r["entropy"] for r in rows["test"]], dtype=float)
sig = {"entropy": ent}
for name, (Xd, Xt) in blocks.items():
    reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                        l2_regularization=1.0, random_state=SEED).fit(Xd, y["dev"])
    sig[name] = reg.predict(Xt)
res = mt.bootstrap_gain(y["test"], sig, budget_frac=BUDGET, iters=4000, seed=SEED)
res2 = mt.bootstrap_gain(y["test"], {"U_plus_D": sig["U_plus_D"], "D_plus_pred": sig["D_plus_pred"]},
                         budget_frac=BUDGET, iters=4000, seed=SEED)

# verify against frozen points
frozen = json.loads((ROOT / "numbers/C5_GHC_v2.json").read_text())["ablation"]["blocks"]
out = {
    "stage": "c5-ghc-ablation-ci-2026-12-24",
    "n_dev": len(y["dev"]), "n_test": len(y["test"]), "k": int(mt.budget_items(len(y["test"]), BUDGET)),
    "entropy": res["entropy"], "blocks": {},
    "D_plus_pred_vs_U_plus_D": res2["D_plus_pred"],
    "point_check": {},
}
for name in ("D_plus_pred", "U_plus_D"):
    out["blocks"][name] = res[name]
    out["point_check"][name] = {
        "computed": float(res[name]["gain"]), "frozen": float(frozen[name]["gain_10"]),
        "abs_diff": abs(float(res[name]["gain"]) - float(frozen[name]["gain_10"])),
    }
out["point_check"]["entropy"] = {
    "computed": float(res["entropy"]["gain"]),
    "frozen": float(json.loads((ROOT / "numbers/C5_GHC_v2.json").read_text())["ablation"]["entropy_reference_gain_10"]),
}
print("entropy gain", round(res["entropy"]["gain"], 4))
for n in ("D_plus_pred", "U_plus_D"):
    x = res[n]
    print(n, round(x["gain"], 4), "d_ent", round(x["diff_vs_ref"], 4),
          "[%.4f,%.4f]" % (x["diff_ci_low"], x["diff_ci_high"]),
          "frozen", round(frozen[n]["gain_10"], 4))
p = res2["D_plus_pred"]
print("D+pred vs U+D", round(p["diff_vs_ref"], 4), "[%.4f,%.4f]" % (p["diff_ci_low"], p["diff_ci_high"]))
(ROOT / "numbers/C5_GHC_ABLATION_CI.json").write_text(json.dumps(out, indent=1))
