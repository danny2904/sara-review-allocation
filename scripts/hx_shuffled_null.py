#!/usr/bin/env python3
"""hx_shuffled_null.py — 20-permutation null for the HateXplain shuffled-control statistic (harmonized v2).

The frozen two-tier table reports a shuffled-control AUC of 0.514 for HateXplain (results/hx_two_tier.json,
distrust.shuffled_control_auc) with no permutation null behind it. This script calibrates that same statistic
on 20 fresh label permutations (seeds 1000 to 1019) exactly as scripts/hx_ceiling.py defines it:

  statistic = AUC(1[Delta > 0] on test) of the HistGradientBoostingRegressor fitted to a permuted dev Delta
              target, ALL feature block = U + D + R + K (features_<split>.json + features_c_<split>.json)

The seed-42 draw is recomputed beside the null. A U + D only variant is recorded for cross-check.
Writes numbers/HX_SHUFFLED_NULL.json. Prior artefacts are only read, never written.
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

from vera import data as hx  # noqa: E402
from vera import metrics as mt  # noqa: E402
from vera import review as rv  # noqa: E402

U_FEATURES = ["entropy", "margin", "p_max", "mc_var_total", "prob_normal", "prob_offensive", "prob_hatespeech"]
D_FEATURES = ["ens_js_mean", "ens_js_max", "ens_vote_entropy", "ens_agree_primary", "ens_prob_hs_std",
              "ens_mean_pmax"]
R_FEATURES = ["rt_js_mean", "rt_js_max", "rt_pred_match", "rt_entropy_delta", "rt_pmax_delta", "rt_len_ratio"]
K_FEATURES = ["knn_sim_top1", "knn_agree_10", "knn_agree_25", "knn_agree_50",
              "knn_margin_10", "knn_margin_25", "knn_margin_50"]
SEED = 42
NULL_SEEDS = list(range(1000, 1020))


def load_split(split: str) -> dict:
    base = json.loads((ROOT / "results" / f"features_{split}.json").read_text())
    fam = json.loads((ROOT / "results" / f"features_c_{split}.json").read_text())
    items = hx.load_split(split)
    ok_base = [r["post_id"] for r in base["items"]] == [it["post_id"] for it in items]
    ok_fam = [r["post_id"] for r in fam["items"]] == [it["post_id"] for it in items]
    if not (ok_base and ok_fam):
        raise SystemExit(f"feature artefacts for {split} are not aligned with the raw split")
    rows = []
    for b, c in zip(base["items"], fam["items"]):
        row = dict(b)
        row.update({k: v for k, v in c.items() if k != "post_id"})
        rows.append(row)
    return {"rows": rows, "items": items, "annotators": [it["annotators"] for it in items],
            "probs": np.array([r["probs"] for r in base["items"]], dtype=float)}


def matrix(rows: list[dict], names: list[str]) -> np.ndarray:
    cols = []
    for name in names:
        if name.startswith("prob_"):
            cols.append(np.array([r["probs"][hx.LABELS.index(name[5:])] for r in rows], dtype=float))
        else:
            cols.append(np.array([r[name] for r in rows], dtype=float))
    return np.column_stack(cols)


def _run_block(Xd: np.ndarray, Xt: np.ndarray, y_dev: np.ndarray, pos: np.ndarray) -> dict:
    def fit_auc(s: int) -> float:
        rng = np.random.default_rng(s)
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=SEED)
        m.fit(Xd, rng.permutation(y_dev))
        return float(mt.auc(m.predict(Xt), pos))

    seed42 = fit_auc(SEED)
    null = [fit_auc(s) for s in NULL_SEEDS]
    a = np.array(null)
    sd = float(a.std(ddof=1))
    return {
        "seed42_auc": seed42,
        "null_seeds": NULL_SEEDS,
        "null_auc": null,
        "null_mean": float(a.mean()), "null_sd": sd,
        "null_min": float(a.min()), "null_max": float(a.max()),
        "z_of_seed42_vs_null": float((seed42 - a.mean()) / sd),
        "null_mean_plus_minus_3sd": [float(a.mean() - 3 * sd), float(a.mean() + 3 * sd)],
        "seed42_within_3sd": bool(abs(seed42 - a.mean()) <= 3 * sd),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "HX_SHUFFLED_NULL.json"))
    args = ap.parse_args()

    cfg = json.loads((ROOT / "configs" / "killtest.json").read_text())
    seed = int(cfg["seed"])
    cost = rv.cost_matrix(cfg)

    dev, test = load_split("dev"), load_split("test")
    dev_r = rv.review_value(dev["probs"], dev["annotators"], cost, draws=0, seed=seed)
    test_r = rv.review_value(test["probs"], test["annotators"], cost, draws=0, seed=seed)
    y_dev, y_test = dev_r["dL"], test_r["dL"]
    pos = (y_test > 0).astype(int)

    all_names = U_FEATURES + D_FEATURES + R_FEATURES + K_FEATURES
    ud_names = U_FEATURES + D_FEATURES
    Xd_all, Xt_all = matrix(dev["rows"], all_names), matrix(test["rows"], all_names)
    Xd_ud, Xt_ud = matrix(dev["rows"], ud_names), matrix(test["rows"], ud_names)

    rec = json.loads((ROOT / "results" / "hx_two_tier.json").read_text())
    recorded = float(rec["distrust"]["shuffled_control_auc"])

    out = {
        "why": "20-permutation null for the HateXplain shuffled-control statistic (harmonized v2)",
        "statistic": "AUC(1[Delta > 0] on test) of the HistGB regressor fitted to a permuted dev Delta target",
        "recorded_shuffled_control_auc": recorded,
        "blocks": {
            "ALL": {"features": all_names, **_run_block(Xd_all, Xt_all, y_dev, pos)},
            "UD": {"features": ud_names, **_run_block(Xd_ud, Xt_ud, y_dev, pos)},
        },
        "n_dev": int(len(y_dev)), "n_test": int(len(y_test)),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    for k in ("ALL", "UD"):
        b = out["blocks"][k]
        print(f"[{k}] seed42 {b['seed42_auc']:.4f} | null mean {b['null_mean']:.4f} sd {b['null_sd']:.4f} "
              f"[{b['null_min']:.4f}, {b['null_max']:.4f}] z {b['z_of_seed42_vs_null']:+.2f} "
              f"| within 3sd {b['seed42_within_3sd']}", flush=True)
    print(f"recorded {recorded:.4f}; wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
