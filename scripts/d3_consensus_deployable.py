#!/usr/bin/env python3
"""d3_consensus_deployable.py — deployable tier (U+D, no f) under the annotation-consensus target,
for the binary corpora that lacked a consensus row in Table 6 (Detox, Measuring Hate Speech)."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import d3_baselines as D
import d3_ceiling_consensus as C
from vera import metrics as mt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "D3_CONSENSUS_DEPLOY.json"))
    ap.add_argument("--bootstrap-iters", type=int, default=4000)
    a = ap.parse_args()
    out = {"stage": "review2-D3-consensus-deploy", "budget": "0.1", "corpora": {}}
    for name in ("detox", "mhs"):
        sp = D.load_binary(name); dev, test = sp["dev"], sp["test"]
        y_dev = C.dl_consensus_binary(dev["f"], dev["pred"], dev["cost"], dev["loss_model"])
        y_test = C.dl_consensus_binary(test["f"], test["pred"], test["cost"], test["loss_model"])
        reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                            l2_regularization=1.0, random_state=42)
        reg.fit(dev["X"]["UD"], y_dev)
        pred = reg.predict(test["X"]["UD"])
        ent = np.array([r["entropy"] for r in test["rows"]], dtype=float)
        res = mt.bootstrap_gain(y_test, {"entropy": ent, "V_reg_cons": pred}, budget_frac=0.1,
                                iters=a.bootstrap_iters, seed=42)
        oracle = float(np.sort(y_test)[::-1][: mt.budget_items(len(y_test), 0.1)].mean())
        eg = res["entropy"]["gain"]
        v = res["V_reg_cons"]
        v["headroom_closed_vs_entropy"] = float((v["gain"] - eg) / (oracle - eg)) if abs(oracle - eg) > 1e-9 else float("nan")
        res["oracle"] = {"gain": oracle}
        out["corpora"][name] = {"mean_dL_consensus": float(y_test.mean()), "res": res}
        print(name, {"gain": round(v["gain"],3), "delta": round(v["diff_vs_ref"],3), "mde": round(v["mde"],3), "head": round(v["headroom_closed_vs_entropy"],3), "p": round(v.get("p_gt_ref", float("nan")),2), "ci": [round(v["diff_ci_low"],3), round(v["diff_ci_high"],3)]}, flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1)); print("wrote", a.out)

if __name__ == "__main__":
    main()
