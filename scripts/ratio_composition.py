#!/usr/bin/env python3
"""ratio_composition.py — queue composition at the 2:1, 5:1 and 10:1 cost ratios (REV-34).

For the binary corpora, re-derives the slot value dL under each cost ratio
(cost = [[0, c_FN], [c_FP, 0]] with c_FN : c_FP = ratio : 1), selects the top-k at the 10% budget
by the entropy signal and by a refitted pre-registered regressor (U+D -> dL), and reports the
composition of the selected set (share negative / zero / positive) and the queue-wide shares.
The 5:1 row must reproduce numbers/QUEUE_COMPOSITION.json (entropy rule, 10% budget).

  python scripts/ratio_composition.py --out numbers/RATIO_COMPOSITION.json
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

import d3_baselines as d3  # noqa: E402
from vera import metrics as mt  # noqa: E402

RATIOS = {"2:1": (2.0, 1.0), "5:1": (10.0, 2.0), "10:1": (10.0, 1.0)}
BUDGET = 0.10


def _comp(v: np.ndarray) -> dict:
    return {"share_negative": float((v < 0).mean()), "share_zero": float((v == 0).mean()),
            "share_positive": float((v > 0).mean()), "mean_slot_value": float(v.mean()),
            "k": int(v.size)}


def run(name: str) -> dict:
    splits = d3.load_binary(name)
    dev, test = splits["dev"], splits["test"]
    rows = test["rows"]
    f_t, pred_t = test["f"], test["pred"]
    f_d, pred_d = dev["f"], dev["pred"]
    ent = np.array([r["entropy"] for r in rows], float)
    out = {"n_test": int(len(f_t)), "n_dev": int(len(f_d)), "ratios": {}}
    for lab, (cfn, cfp) in RATIOS.items():
        cost = np.array([[0.0, cfn], [cfp, 0.0]])
        dl_t = d3._dl_binary(f_t, pred_t, cost)["dL"]
        dl_d = d3._dl_binary(f_d, pred_d, cost)["dL"]
        reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                            l2_regularization=1.0, random_state=42)
        reg.fit(dev["X"]["UD"], dl_d)
        v = reg.predict(test["X"]["UD"])
        k = mt.budget_items(len(dl_t), BUDGET)
        idx_ent = np.argsort(-ent, kind="stable")[:k]
        idx_reg = np.argsort(-v, kind="stable")[:k]
        out["ratios"][lab] = {
            "cost": cost.tolist(), "f_star": float(cfp / (cfn + cfp)), "k": int(k),
            "queue": _comp(dl_t),
            "entropy_top_k": _comp(dl_t[idx_ent]),
            "fitted_regressor_top_k": _comp(dl_t[idx_reg]),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "RATIO_COMPOSITION.json"))
    ap.add_argument("--corpora", default="cc,detox,mhs")
    args = ap.parse_args()
    report = {"stage": "review3-REV34-ratio-composition", "budget": str(BUDGET), "corpora": {}}
    for name in [c.strip() for c in args.corpora.split(",")]:
        print(f"[{name}] running", flush=True)
        report["corpora"][name] = run(name)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
