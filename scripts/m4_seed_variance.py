#!/usr/bin/env python3
"""m4_seed_variance.py — training-seed variance of the headline endpoint (revision plan §9.4, M4-05).

The reported endpoint Δ(10%) = gain(V_reg) − gain(entropy) is conditional on the saved checkpoints.
Three seed-replication ensembles exist for Civil Comments (seeds 42 / 43 / 44, 9 member fits in
all); one of the nine members (XLM-R at seed 44) is a degenerate fit. This script reports, on that
corpus:

  per seed        point Δ and item-level paired-bootstrap 95% interval (2,000 resamples, re-ranking
                  inside every resample), with the degenerate seed flagged
  seed level      mean, sd, min, max over the three seeds, a t interval on 2 df, and the same
                  summary with seed 44 dropped
  two-way         hierarchical bootstrap: draw a seed, then an item-level bootstrap draw of that
                  seed; the 95 % percentile interval carries both levels
  member spread   test F1 of the nine member fits, which is where the degenerate fit shows

  python scripts/m4_seed_variance.py --out numbers/M4_SEED_VARIANCE.json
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
from vera import review_cc as rcc  # noqa: E402
import d3_multiseed_cc as ms  # noqa: E402

SEEDS = (42, 43, 44)
DEGENERATE_SEED = 44


def _delta_draws(y: np.ndarray, sig_v: np.ndarray, sig_e: np.ndarray, budget: float, iters: int,
                 seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(y)
    k = mt.budget_items(n, budget)
    out = np.zeros(iters)
    for it in range(iters):
        idx = rng.integers(0, n, size=n)
        yy = y[idx]
        gv = yy[np.argsort(-sig_v[idx], kind="stable")[:k]].mean()
        ge = yy[np.argsort(-sig_e[idx], kind="stable")[:k]].mean()
        out[it] = gv - ge
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "M4_SEED_VARIANCE.json"))
    ap.add_argument("--iters", type=int, default=2000)
    args = ap.parse_args()

    cfg = json.loads((ROOT / "configs" / "step1_cc.json").read_text())
    cost = rcc.cost_matrix_cc(cfg)
    per_seed, draws = {}, {}
    member_f1 = {}
    for seed in SEEDS:
        d = ms.load_seed(seed)
        y_dev = rcc.review_value_cc(d["dev"]["p_primary"], d["dev"]["tox"], cost=cost)["dL"]
        y_test = rcc.review_value_cc(d["test"]["p_primary"], d["test"]["tox"], cost=cost)["dL"]
        reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                            l2_regularization=1.0, random_state=seed).fit(d["dev"]["UD"], y_dev)
        v = reg.predict(d["test"]["UD"])
        e = d["test"]["entropy"]
        k = mt.budget_items(len(y_test), 0.1)
        point = float(y_test[np.argsort(-v)[:k]].mean() - y_test[np.argsort(-e)[:k]].mean())
        dr = _delta_draws(y_test, v, e, 0.1, args.iters, seed=seed)
        draws[seed] = dr
        per_seed[str(seed)] = {
            "delta_at_10": point, "ci_low": float(np.percentile(dr, 2.5)),
            "ci_high": float(np.percentile(dr, 97.5)), "mean_draw": float(dr.mean()),
            "median_draw": float(np.median(dr)), "skew": float(((dr - dr.mean()) ** 3).mean() / (dr.std() ** 3 + 1e-12)),
            "p_delta_gt0": float((dr > 0).mean()),
            "degenerate_member": seed == DEGENERATE_SEED,
            "member_f1": {m: float(json.loads((ROOT / "numbers" / "seeds" / f"seed{seed}" /
                                               f"member_{m}.json").read_text())["metrics"]["test_"]["f1_toxic"])
                          for m in ms.MEMBERS},
        }
        member_f1[str(seed)] = per_seed[str(seed)]["member_f1"]

    deltas = np.array([per_seed[str(s)]["delta_at_10"] for s in SEEDS])
    mean, sd = float(deltas.mean()), float(deltas.std(ddof=1))
    # t(0.975, df=2) = 4.303
    out = {"stage": "revision-20261218-M4-seed-variance", "corpus": "cc", "budget": "0.1",
           "per_seed": per_seed,
           "seed_level": {"mean": mean, "sd": sd, "min": float(deltas.min()), "max": float(deltas.max()),
                          "t_interval_2df": [float(mean - 4.303 * sd / np.sqrt(3)),
                                             float(mean + 4.303 * sd / np.sqrt(3))],
                          "n_seeds": 3},
           "drop_degenerate_seed": {"seeds": [42, 43],
                                    "deltas": [float(per_seed["42"]["delta_at_10"]), float(per_seed["43"]["delta_at_10"])],
                                    "mean": float(np.mean(deltas[:2])), "sd": float(np.std(deltas[:2], ddof=1))},
           "member_f1_by_seed": member_f1}
    # two-way hierarchical bootstrap: seed drawn uniformly, then that seed's item bootstrap draw
    rng = np.random.default_rng(42)
    two = np.array([draws[SEEDS[int(rng.integers(0, len(SEEDS)))]][int(rng.integers(0, args.iters))]
                    for _ in range(4000)])
    out["two_way"] = {"ci_low": float(np.percentile(two, 2.5)), "ci_high": float(np.percentile(two, 97.5)),
                      "mean": float(two.mean()), "p_delta_gt0": float((two > 0).mean()),
                      "note": "seed drawn uniformly then one item-bootstrap draw of that seed (4,000 draws)"}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("seed_level", "drop_degenerate_seed", "two_way")}, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
