#!/usr/bin/env python3
"""m4_ablation.py — feature-block ablation matrix, feature importance and inference-pass accounting
(revision plan §9, M4-03 / M4-04).

Ablation rows, every one with the same estimator family (HistGB, 400 iters / 0.05 / 31 leaves /
L2 1.0, seed 42) fitted on dev and read once on the test split:
  U_only, D_only, D_plus_pred, U_plus_D, ens_mean_prob_only, disagreement_only, dropout_var_only,
  pred_only
For each: gain per slot at 10 %, AUC over 1[dL > 0], share of negative slots inside the top-10 %
(burner composition), and mean slot value.

Feature importance: standardised Ridge coefficients on U+D (the linear family, which is the
validation-selected family on Civil Comments and Measuring Hate Speech), and a dev-side permutation
importance for the HistGB regressor.

Inference cost: forward passes per item at queue time — 1 deterministic pass for the primary, 10
dropout passes for the MC-dropout variance feature (K = 10), 1 pass for each of the two further
members; the estimator itself is a table lookup. Reported as pass counts and as a ratio to a single
deterministic scoring pass.

  python scripts/m4_ablation.py --out numbers/M4_ABLATION.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from vera import metrics as mt  # noqa: E402
import d3_baselines as d3  # noqa: E402


def run(name: str) -> dict:
    print(f"[{name}]", flush=True)
    splits = d3.load_hx() if name == "hx" else d3.load_binary(name)
    dev, test = splits["dev"], splits["test"]
    U = d3.U_HX if name == "hx" else d3.U_BIN
    D = d3.D_HX if name == "hx" else d3.D_BIN

    def mat(sp, names):
        if name == "hx":
            import hx_ceiling as hc  # noqa: E402
            return hc.matrix(sp["rows"], names)
        return np.column_stack([np.array([r[c] for r in sp["rows"]], float) for c in names])

    rows_d, rows_t = dev["rows"], test["rows"]
    pred_d = dev["pred"].astype(float)[:, None]
    pred_t = test["pred"].astype(float)[:, None]
    std_col = "ens_prob_hs_std" if name == "hx" else "ens_prob_toxic_std"

    blocks = {
        "U_only": (mat(dev, U), mat(test, U)),
        "D_only": (mat(dev, D), mat(test, D)),
        "D_plus_pred": (np.column_stack([mat(dev, D), pred_d]), np.column_stack([mat(test, D), pred_t])),
        "U_plus_D": (dev["X"]["UD"], test["X"]["UD"]),
        "ens_mean_prob_only": (mat(dev, ["ens_mean_pmax"]), mat(test, ["ens_mean_pmax"])),
        "ens_prob_std_only": (mat(dev, [std_col]), mat(test, [std_col])),
        "disagreement_only": (mat(dev, ["ens_js_mean"]), mat(test, ["ens_js_mean"])),
        "dropout_var_only": (mat(dev, ["mc_var_total"]), mat(test, ["mc_var_total"])),
        "pred_only": (pred_d, pred_t),
    }
    y_d, y_t = dev["y"], test["y"]
    k10 = mt.budget_items(len(y_t), 0.1)
    out = {"n_dev": len(y_d), "n_test": len(y_t), "budget": 0.1, "k": k10, "blocks": {}}
    for bname, (Xd, Xt) in blocks.items():
        reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                            l2_regularization=1.0, random_state=42).fit(Xd, y_d)
        v = reg.predict(Xt)
        idx = np.argsort(-v, kind="stable")[:k10]
        out["blocks"][bname] = {
            "n_features": int(Xt.shape[1]), "gain_10": float(y_t[idx].mean()),
            "auc": float(mt.auc(v, (y_t > 0).astype(int))),
            "share_negative_top10": float((y_t[idx] < 0).mean()),
            "share_zero_top10": float((y_t[idx] == 0).mean()),
        }
    # entropy reference and oracle
    ent_t = np.array([r["entropy"] for r in rows_t], float)
    out["entropy_reference_gain_10"] = float(y_t[np.argsort(-ent_t)[:k10]].mean())
    out["oracle_gain_10"] = float(np.sort(y_t)[::-1][:k10].mean())

    # feature importance on U+D
    names = U + D
    lin = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(dev["X"]["UD"], y_d)
    coef = lin[-1].coef_
    out["linear_coefficients"] = {n: float(c) for n, c in zip(names, coef)}
    reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                        l2_regularization=1.0, random_state=42).fit(dev["X"]["UD"], y_d)
    pi = permutation_importance(reg, dev["X"]["UD"], y_d, n_repeats=5, random_state=42, scoring="neg_mean_squared_error")
    out["permutation_importance_dev"] = {n: float(m) for n, m in zip(names, pi.importances_mean)}
    out["pred_is_direct_feature"] = {"U_plus_D": False, "D_plus_pred": True,
                                     "note": "pred enters D_plus_pred as a feature; no post-ranking filter applied"}
    out["inference_cost"] = {
        "deterministic_primary_passes": 1, "mc_dropout_passes": 10, "further_member_passes": 2,
        "total_forward_passes_per_item": 13, "ratio_vs_single_pass": 13.0,
        "estimator": "histogram gradient boosting on 12 features (table lookup at serving time)",
        "note": "K = 10 dropout passes produce the mc_var_total feature; D needs two more member passes",
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "M4_ABLATION.json"))
    ap.add_argument("--corpora", default="cc,hx,detox,mhs")
    args = ap.parse_args()
    rep = {"stage": "revision-20261218-M4-ablation", "corpora": {}}
    for name in [c.strip() for c in args.corpora.split(",")]:
        rep["corpora"][name] = run(name)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
