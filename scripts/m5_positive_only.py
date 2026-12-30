#!/usr/bin/env python3
"""m5_positive_only.py — reviewer-2026-12-30 D-1: Fixed-budget vs Positive-only vs Cost-aware review.

For every corpus of the paper (cc, detox, mhs, hx, ghc) and on the same test split used by the
main tables, fit the deployable estimator V_reg(U+D) on the dev split and score the test split.
Then compare three policies at budgets 5 / 10 / 20 %:

  fixed-budget   review the top-k items by V_hat, regardless of sign (the protocol of the paper);
  positive-only  review only the items in the top-k whose V_hat > 0 (unused slots are left empty);
  cost-aware     review only the items in the top-k whose V_hat > c, with a per-review cost c in
                 the harm units of the corpus cost matrix (c = 0.10; sensitivity c = 0.05, 0.20).

Metrics per (corpus, budget, policy): actual review rate, expected total harm after review
(mean over all test items of L_model - 1[reviewed] * dL), expected total objective including the
review cost c * rate, negative-value review rate (share of reviewed items with dL < 0; realized
on the annotation distribution), and the share of the budget left unused. 96% CIs come from a
paired item bootstrap (2,000 resamples, seed 42) that recomputes the whole policy per resample.

  python scripts/m5_positive_only.py --out numbers/M5_POSITIVE_ONLY.json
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

BUDGETS = ("0.05", "0.1", "0.2")
C_DEFAULT = 0.10
C_SENS = (0.05, 0.20)


def load_corpus(name: str):
    if name in ("cc", "detox", "mhs"):
        s = d3.load_binary(name)
        return s["dev"], s["test"], s["cost"]
    if name == "hx":
        sx = d3.load_hx()
        return sx["dev"], sx["test"], sx["cost"]
    if name == "ghc":
        import c5_ghc_analysis_v2 as c5
        from vera.review_cc import cost_matrix_cc

        cfg = json.loads(c5.CFG.read_text())
        cost = cost_matrix_cc(cfg)
        arts = c5.load_members()
        rows_dev, _ = c5.build_features(c5.load_items("dev"), arts, "dev")
        rows_te, _ = c5.build_features(c5.load_items("test"), arts, "test")
        p_dev = np.array([r["prob_toxic"] for r in rows_dev], dtype=float)
        p_te = np.array([r["prob_toxic"] for r in rows_te], dtype=float)
        f_dev = np.array([r["f"] for r in rows_dev], dtype=float)
        f_te = np.array([r["f"] for r in rows_te], dtype=float)
        y_dev = np.array([r["y"] for r in rows_dev], dtype=int)
        y_te = np.array([r["y"] for r in rows_te], dtype=int)
        t_star, _ = c5.dev_optimal_threshold(p_dev, f_dev, cost)
        pred_dev = (p_dev >= t_star).astype(int)
        pred_te = (p_te >= t_star).astype(int)
        dl_dev = c5.slot_target(pred_dev, f_dev, cost)
        dl_te = c5.slot_target(pred_te, f_te, cost)
        cfn, cfp = float(cost[0, 1]), float(cost[1, 0])
        ud = c5.U_FEATURES + c5.D_FEATURES

        def mk(rows, pred, dl, pb):
            return {"rows": rows, "f": None, "pred": pred, "probs": None,
                    "X": {"UD": c5.matrix(rows, ud)}, "y": dl, "majority": None,
                    "loss_model": np.where(pred == 0, cfn * np.array([r["f"] for r in rows]),
                                           cfp * (1.0 - np.array([r["f"] for r in rows]))),
                    "loss_review": (cfn + cfp) * np.array([r["f"] for r in rows]) *
                                   (1.0 - np.array([r["f"] for r in rows])),
                    "cost": cost}

        def pbar(arts, split):
            return np.mean([np.array(arts[s][split]["p"], dtype=float) for s in sorted(arts)], axis=0)

        dev = mk(rows_dev, pred_dev, dl_dev, pbar(arts, "dev"))
        test = mk(rows_te, pred_te, dl_te, pbar(arts, "test"))
        return dev, test, cost
    raise ValueError(name)


def policy_sets(v: np.ndarray, k: int, c: float):
    order = np.argsort(-v, kind="stable")
    top = order[:k]
    fixed = top
    pos = top[v[top] > 0.0]
    caw = top[v[top] > c]
    return {"fixed_budget": fixed, "positive_only": pos, "cost_aware": caw}


def eval_policy(S, dl, lm, n, c, k):
    if len(S) == 0:
        harm = float(lm.mean())
        return {"review_rate": 0.0, "total_harm": harm, "total_objective": harm,
                "neg_review_rate": float("nan"), "budget_unused": 0.0, "n_rev": 0}
    harm = float(lm.mean() - dl[S].sum() / n)
    rate = len(S) / n
    return {"review_rate": float(rate), "total_harm": harm,
            "total_objective": float(harm + c * rate),
            "neg_review_rate": float((dl[S] < 0).mean()),
            "budget_unused": float(max(0.0, 1.0 - rate / max(k / n, 1e-12))), "n_rev": int(len(S))}


def boot_ci(v, dl, lm, k, c, policy, idx_list, seed=42):
    rng = np.random.default_rng(seed)
    n = len(dl)
    vals = []
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        S = policy_sets(v[idx], k, c)[policy]
        dls, lms = dl[idx], lm[idx]
        if len(S) == 0:
            vals.append(lms.mean())
        else:
            vals.append(lms.mean() - dls[S].sum() / n)
    return [float(np.percentile(vals, 2)), float(np.percentile(vals, 98))]


def run(name: str) -> dict:
    dev, test, cost = load_corpus(name)
    Xd, Xt = dev["X"]["UD"], test["X"]["UD"]
    y_dev, y_test = dev["y"], test["y"]
    lm = test["loss_model"]
    dl = y_test
    n = len(dl)
    reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                        l2_regularization=1.0, random_state=42).fit(Xd, y_dev)
    v = reg.predict(Xt)
    out = {"n": int(n), "base_harm_no_review": float(lm.mean()), "mean_dL": float(dl.mean()),
           "share_dL_negative": float((dl < 0).mean()), "share_vhat_positive": float((v > 0).mean()),
           "c_default": C_DEFAULT, "c_sensitivity": list(C_SENS), "budgets": {}}
    for b in BUDGETS:
        k = mt.budget_items(n, float(b))
        block = {}
        for c in (C_DEFAULT,) + C_SENS:
            sets = policy_sets(v, k, c)
            entry = {}
            for pol in ("fixed_budget", "positive_only", "cost_aware"):
                S = sets[pol]
                m = eval_policy(S, dl, lm, n, c, k)
                m["total_harm_ci96"] = boot_ci(v, dl, lm, k, c, pol, None) if c == C_DEFAULT else None
                entry[pol] = m
            block["c=%.2f" % c] = entry
        out["budgets"][b] = block
        e = block["c=%.2f" % C_DEFAULT]
        print(f"[{name}] b={b} n={n} | fixed rate {e['fixed_budget']['review_rate']:.3f} "
              f"harm {e['fixed_budget']['total_harm']:.3f} neg {e['fixed_budget']['neg_review_rate']:.3f} | "
              f"pos rate {e['positive_only']['review_rate']:.3f} harm {e['positive_only']['total_harm']:.3f} "
              f"neg {e['positive_only']['neg_review_rate']:.3f} | cost rate "
              f"{e['cost_aware']['review_rate']:.3f} harm {e['cost_aware']['total_harm']:.3f} "
              f"obj {e['cost_aware']['total_objective']:.3f}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "M5_POSITIVE_ONLY.json"))
    ap.add_argument("--corpora", default="cc,detox,mhs,hx,ghc")
    args = ap.parse_args()
    report = {"stage": "reviewer-2026-12-30-D1-positive-only", "corpora": {}}
    for name in [x.strip() for x in args.corpora.split(",") if x.strip()]:
        print(f"[{name}] start", flush=True)
        report["corpora"][name] = run(name)
        print(f"[{name}] done", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
