#!/usr/bin/env python3
"""reviewer_sensitivity.py — REV-24: bounded reviewer-accuracy (noisy-channel) sensitivity.

The paper prices a review slot under a reviewer who returns one draw from the item's annotation
distribution, and Table 6 prints the consensus reviewer beside it. The panel asked for the bounded
cells in between: a reviewer whose label is the true label with probability q (q = 0.5 chance,
0.65 mild, 0.8 high), so that the sign structure and the negative-slot share can be read off as
accuracy moves. q = 1 is the anchor cell (a reviewer who always returns the true label) and q = 0.5
a coin flip.

Reviewer channel (one parameter q). The truth of an item is the label y distributed as its
annotation distribution p_ann, the same expectation Section 3.2 takes the loss over.
  binary corpora (CC, Detox, Measuring Hate Speech): the reviewer returns y with probability q and
      1 - y with probability 1 - q, so its label is a Bernoulli draw; L_review(i; q) =
      (1 - q) * [f cost(0, 1) + (1 - f) cost(1, 0)].
  HateXplain (three classes): y with probability q and, with probability 1 - q, one of the two
      other labels drawn uniformly; L_review(i; q) = (1 - q)/2 * sum_y p_ann(y) sum_{a != y} cost(a, y).
The deployed decision is unchanged (the detector's argmax), so L_model(i) is the item's loss now and
  dL(i; q) = L_model(i) - L_review(i; q).
The estimator is the pre-registered regressor on U+D, refitted on the dev split against dL(q) for
every (corpus, q), as the alpha scan of d3_baselines.py refits it; the test comparison against
entropy is the paired bootstrap at the 10% budget (re-ranking inside every resample).

For every (corpus, q): mean dL, share of slots with dL < 0, entropy gain, V_reg gain, the paired
difference with its 95% interval, Pr(Delta > 0) and the headroom closed. The q = 1 anchor must
reproduce the argmax total harm of Table 9 as its mean dL (every review removes the harm).

  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -u scripts/reviewer_sensitivity.py \
      --out numbers/REVIEWER_ACCURACY_SENSITIVITY.json --bootstrap-iters 4000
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

QS = {"chance": 0.5, "mild": 0.65, "high": 0.8}
Q_ANCHOR = 1.0
BUDGET = 0.1


def dL_q(split: dict, q: float) -> np.ndarray:
    """dL(i; q) for a binary or three-class split loaded by d3_baselines."""
    cost = split["cost"]
    if "p_ann" in split:                       # HateXplain: p_ann (n, 3)
        p_ann = split["p_ann"]
        k = p_ann.shape[1]
        # the wrong label is uniform over the other k-1 labels, so for each y the expected wrong-label
        # cost is the mean of the k-1 costs of the labels other than y (each weighted by p_ann(y))
        l_rev_wrong = np.zeros(p_ann.shape[0])
        for y in range(k):
            others = [a for a in range(k) if a != y]
            l_rev_wrong += p_ann[:, y] * cost[others, y].mean()
        return split["loss_model"] - (1.0 - q) * l_rev_wrong
    f = split["f"]
    wrong = f * cost[0, 1] + (1.0 - f) * cost[1, 0]      # E_y cost(1 - y, y)
    return split["loss_model"] - (1.0 - q) * wrong


def run(name: str, q: float, iters: int) -> dict:
    splits = D.load_hx() if name == "hx" else D.load_binary(name)
    dev, test = splits["dev"], splits["test"]
    reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                        l2_regularization=1.0, random_state=42)
    reg.fit(dev["X"]["UD"], dL_q(dev, q))
    y = dL_q(test, q)
    v = reg.predict(test["X"]["UD"])
    ent = np.array([r["entropy"] for r in test["rows"]], dtype=float)
    res = mt.bootstrap_gain(y, {"entropy": ent, "V_reg_ud": v}, budget_frac=BUDGET,
                            iters=iters, seed=42)
    oracle = float(np.sort(y)[::-1][: mt.budget_items(len(y), BUDGET)].mean())
    eg = res["entropy"]["gain"]
    vr = res["V_reg_ud"]
    vr["headroom_closed_vs_entropy"] = (
        float((vr["gain"] - eg) / (oracle - eg)) if abs(oracle - eg) > 1e-9 else float("nan"))
    return {
        "q": q,
        "mean_dL": float(y.mean()),
        "share_negative": float((y < 0).mean()),
        "share_zero": float((y == 0).mean()),
        "share_positive": float((y > 0).mean()),
        "oracle": oracle,
        "res": res,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "REVIEWER_ACCURACY_SENSITIVITY.json"))
    ap.add_argument("--corpora", default="cc,detox,mhs,hx")
    ap.add_argument("--bootstrap-iters", type=int, default=4000)
    args = ap.parse_args()
    out = {
        "stage": "review2-REV24-accuracy-sensitivity",
        "budget": "0.1",
        "bootstrap_iters": args.bootstrap_iters,
        "channel": ("reviewer returns the true label with probability q and a wrong label otherwise "
                    "(with probability 1-q; binary: the other label; HateXplain: one of the other two, "
                    "uniform); the truth y is distributed as the item's annotation distribution p_ann; "
                    "estimator (U+D regressor) refitted on dev against dL(q) for every q"),
        "qs": dict(QS, anchor=Q_ANCHOR),
        "corpora": {},
    }
    for name in [c.strip() for c in args.corpora.split(",")]:
        block = {"cells": {}}
        for label, q in list(QS.items()) + [("anchor", Q_ANCHOR)]:
            cell = run(name, q, args.bootstrap_iters)
            block["cells"][label] = cell
            vr = cell["res"]["V_reg_ud"]
            print(f"[{name}] q={q:.2f} ({label:6s}) share_neg {cell['share_negative']:.3f} "
                  f"mean {cell['mean_dL']:+.3f} ent {cell['res']['entropy']['gain']:+.3f} "
                  f"V {vr['gain']:+.3f} Δ {vr['diff_vs_ref']:+.3f} "
                  f"[{vr['diff_ci_low']:+.3f}, {vr['diff_ci_high']:+.3f}] "
                  f"Pr {vr['p_gt_ref']:.2f} head {vr['headroom_closed_vs_entropy']:+.3f}",
                  flush=True)
        out["corpora"][name] = block
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
