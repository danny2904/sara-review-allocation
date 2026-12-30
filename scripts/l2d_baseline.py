#!/usr/bin/env python3
"""l2d_baseline.py — the two-expert deferral baseline used in Table 4 (revision plan §8, M4-02).

This module is the implementation of record for the row the manuscript calls "L2D (U+D)".
It is a **loss-regression** deferral baseline, not the consistent Learning-to-Defer (L2D)
estimator of Mozannar & Sontag (2020), and the manuscript names it accordingly.

Method card (also in docs/L2D_METHOD_CARD.md)

  object          two experts on every item: the deployed detector (expert 0) and the human
                  reviewer (expert 1). The baseline estimates which expert would incur the lower
                  expected cost and defers when the reviewer is expected to be better.
  action space    {act on the model decision d_i, send the item to review}; there is no
                  third action and no abstention.
  surrogate       two squared-loss regressors on the deployable features x_i (blocks U + D):
                      g_model(x) ~ L_model(d_i; p_ann,i),   g_rev(x) ~ L_review(p_ann,i)
                  fitted separately on the dev split; the score is g_model(x) - g_rev(x), i.e.
                  the expected advantage of a review.
  cost matrix     enters through the two expert losses, which are the same cost-weighted losses
                  the target uses (10:2 binary; the 3-class matrix on HateXplain).
  architecture    sklearn HistGradientBoostingRegressor, max_iter 400, learning_rate 0.05,
                  max_leaf_nodes 31, l2_regularization 1.0.
  features        blocks U + D of the corpus (primary model state, MC-dropout variance,
                  ensemble disagreement), dev- and test-standardised by construction (trees).
  fitting split   fitted on dev; the test split is read once. No early stopping, no tuning.
  seeds           42, 43, 44 — the three fits are averaged item by item.
  budget          not part of the fit; the score ranks the queue and the budget cuts the top k.
  ties            ranking uses a stable descending sort (ties keep item order).
  what it predicts  the expected advantage of review over the model decision, not a probability.

  python scripts/l2d_baseline.py --verify            # reproduce the Table 4 L2D rows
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

SEEDS = (42, 43, 44)
HYPER = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0)


def l2d_score(X_dev: np.ndarray, loss_model_dev: np.ndarray, loss_review_dev: np.ndarray,
              X_test: np.ndarray, seeds: tuple[int, ...] = SEEDS) -> np.ndarray:
    """Expected deferral advantage g_model(x) - g_rev(x), averaged over the fitting seeds."""
    scores = []
    for s in seeds:
        g0 = HistGradientBoostingRegressor(random_state=s, **HYPER).fit(X_dev, loss_model_dev)
        g1 = HistGradientBoostingRegressor(random_state=s, **HYPER).fit(X_dev, loss_review_dev)
        scores.append(g0.predict(X_test) - g1.predict(X_test))
    return np.mean(scores, axis=0)


def verify() -> dict:
    """Recompute the L2D row on all four corpora and compare with numbers/D3_BASELINES.json."""
    import d3_baselines as d3
    from vera import metrics as mt

    ref = json.loads((ROOT / "numbers" / "D3_BASELINES.json").read_text())
    out = {}
    for name in ("cc", "hx", "detox", "mhs"):
        splits = d3.load_hx() if name == "hx" else d3.load_binary(name)
        dev, test = splits["dev"], splits["test"]
        v = l2d_score(dev["X"]["UD"], dev["loss_model"], dev["loss_review"], test["X"]["UD"])
        k = mt.budget_items(len(test["y"]), 0.1)
        gain = float(test["y"][np.argsort(-v, kind="stable")[:k]].mean())
        ref_gain = ref["corpora"][name]["budgets"]["0.1"]["l2d_ud"]["gain"]
        out[name] = {"gain_10": gain, "d3_reference_gain_10": ref_gain,
                     "abs_diff": abs(gain - ref_gain), "reproduced": abs(gain - ref_gain) < 5e-4}
        print(f"[{name}] gain@10 {gain:.4f} vs D3 {ref_gain:.4f} -> reproduced {out[name]['reproduced']}",
              flush=True)
    (ROOT / "numbers" / "L2D_VERIFY.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.verify:
        verify()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
