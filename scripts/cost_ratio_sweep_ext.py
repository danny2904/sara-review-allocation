#!/usr/bin/env python3
"""cost_ratio_sweep_ext.py — extend the cost-ratio robustness axis to 1:1, 2:1, 5:1, 10:1, 20:1
on Civil Comments and Wikipedia Detox (post hoc follow-up; does not alter the registered 5:1 run).

Fits the same HistGB U+D estimator on the dev split against dL under each cost matrix (the deployed
per-item decision pred is held fixed at the corpus's stored feature artefact; only the cost matrix
changes), scores the top 10% budget on test, and computes the paired bootstrap against entropy.
Also records queue composition (share negative / zero / positive) for the whole test split and the
entropy-selected top-k queue.

Usage: python scripts/cost_ratio_sweep_ext.py --out numbers/COST_RATIO_SWEEP.json --corpora cc,detox
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import d3_baselines as d3  # noqa: E402
from vera import metrics as mt  # noqa: E402

RATIOS = {"1:1": (2.0, 2.0), "2:1": (4.0, 2.0), "5:1": (10.0, 2.0),
          "10:1": (20.0, 2.0), "20:1": (40.0, 2.0)}  # cFP fixed at 2 as in the frozen 5:1 costs
BUDGET = 0.10


def _comp(v: np.ndarray) -> dict:
    return {"share_negative": float((v < 0).mean()), "share_zero": float((v == 0).mean()),
            "share_positive": float((v > 0).mean()), "mean_slot_value": float(v.mean()),
            "k": int(v.size)}


def run(name: str, iters: int = 4000) -> dict:
    sp = d3.load_binary(name)
    dev, test = sp["dev"], sp["test"]
    f_d, f_t = dev["f"], test["f"]
    pred_d, pred_t = dev["pred"], test["pred"]
    ent = np.array([r["entropy"] for r in test["rows"]], float)
    Xd, Xt = dev["X"]["UD"], test["X"]["UD"]
    out = {"n_dev": int(len(f_d)), "n_test": int(len(f_t)), "ratios": {}}
    for lab, (cfn, cfp) in RATIOS.items():
        cost = np.array([[0.0, cfn], [cfp, 0.0]], dtype=float)
        dl_d = d3._dl_binary(f_d, pred_d, cost)["dL"]
        dl_t = d3._dl_binary(f_t, pred_t, cost)["dL"]
        reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                            l2_regularization=1.0, random_state=42)
        reg.fit(Xd, dl_d)
        v_reg = reg.predict(Xt)
        lin = Ridge(alpha=1.0).fit(Xd, dl_d)
        v_lin = lin.predict(Xt)
        sig = {"entropy": ent, "V_reg": v_reg, "V_lin": v_lin}
        res = mt.bootstrap_gain(dl_t, sig, budget_frac=BUDGET, iters=iters, seed=42)
        k = mt.budget_items(len(dl_t), BUDGET)
        idx_e = np.argsort(-ent, kind="stable")[:k]
        idx_r = np.argsort(-v_reg, kind="stable")[:k]
        oracle = float(np.sort(dl_t)[::-1][:k].mean())
        ent_gain = res["entropy"]["gain"]
        head = max(oracle - ent_gain, 1e-12)
        for tgt in ("V_reg", "V_lin"):
            res[tgt]["headroom_closed_vs_entropy"] = float((res[tgt]["gain"] - ent_gain) / head)
        out["ratios"][lab] = {
            "cost": cost.tolist(), "f_star": float(cfp / (cfn + cfp)), "k": int(k),
            "oracle": oracle,
            "queue": _comp(dl_t), "entropy_top_k": _comp(dl_t[idx_e]),
            "V_reg_top_k": _comp(dl_t[idx_r]),
            "entropy": res["entropy"], "V_reg": res["V_reg"], "V_lin": res["V_lin"],
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "COST_RATIO_SWEEP.json"))
    ap.add_argument("--corpora", default="cc,detox")
    ap.add_argument("--iters", type=int, default=4000)
    a = ap.parse_args()
    rep = {"stage": "cost-ratio-sweep-ext-2026-12-24", "budget": str(BUDGET), "corpora": {}}
    for name in [c.strip() for c in a.corpora.split(",")]:
        print(f"[{name}] running", flush=True)
        rep["corpora"][name] = run(name, a.iters)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
