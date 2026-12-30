#!/usr/bin/env python3
"""ghc_d3_baselines.py — the review-2 D-3 baseline rows (calibrated plug-in, ensemble plug-in, L2D)
for the Gab Hate Corpus, the fifth corpus, on its own frozen protocol.

The D3 block (numbers/D3_BASELINES.json) covers cc / hx / detox / mhs only; the Gab Hate Corpus was
evaluated under the C5 protocol (scripts/c5_ghc_analysis_v2.py, numbers/C5_GHC_v2.json), which never
computed the L2D baseline or the pairing-based plug-in rows that make up Table 5's baseline rows.

This script reproduces the D3 recipe on the C5 split:
  * features and members exactly as c5_ghc_analysis_v2.build_features (U + D blocks, 3 members);
  * decision = the C5 dev-optimal threshold on the primary's raw p (t* from dev);
  * target = the signed slot value of that decision (c5_ghc_analysis_v2.slot_target);
  * signals = d3_baselines.build_signals (same temperature calibration, plug-in closed forms,
    L2D over three fitting seeds 42-44, p_bar = mean of the three members);
  * paired bootstrap (4,000 resamples, seed 42, reference entropy), DET = 2.8 sd, headroom closed.

  python scripts/ghc_d3_baselines.py --out numbers/GHC_BASELINES.json --bootstrap-iters 4000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import c5_ghc_analysis_v2 as c5          # noqa: E402
import d3_baselines as d3                 # noqa: E402
from vera import metrics as mt            # noqa: E402
from vera.review_cc import cost_matrix_cc  # noqa: E402

BUDGETS = ("0.05", "0.1", "0.2")


def _cols(rows: list[dict], key: str) -> np.ndarray:
    return np.array([r[key] for r in rows], dtype=float)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "numbers" / "GHC_BASELINES.json"))
    ap.add_argument("--bootstrap-iters", type=int, default=4000)
    args = ap.parse_args()

    cfg = json.loads(c5.CFG.read_text())
    cost = cost_matrix_cc(cfg)
    arts = c5.load_members()
    dev_items, test_items = c5.load_items("dev"), c5.load_items("test")
    rows_dev, _ = c5.build_features(dev_items, arts, "dev")
    rows_test, _ = c5.build_features(test_items, arts, "test")

    p_dev, p_te = _cols(rows_dev, "prob_toxic"), _cols(rows_test, "prob_toxic")
    f_dev, f_te = _cols(rows_dev, "f"), _cols(rows_test, "f")
    y_dev = np.array([r["y"] for r in rows_dev], dtype=int)
    y_te = np.array([r["y"] for r in rows_test], dtype=int)
    t_star, _ = c5.dev_optimal_threshold(p_dev, f_dev, cost)
    pred_dev = (p_dev >= t_star).astype(int)
    pred_te = (p_te >= t_star).astype(int)
    dl_dev = c5.slot_target(pred_dev, f_dev, cost)
    dl_te = c5.slot_target(pred_te, f_te, cost)

    cfn, cfp = float(cost[0, 1]), float(cost[1, 0])
    ud = c5.U_FEATURES + c5.D_FEATURES

    # member probabilities per split, in the item order of the split jsonl (build_features checked it)
    def pbar(split: str) -> np.ndarray:
        ps = [np.array(arts[s][split]["p"], dtype=float) for s in sorted(arts)]
        return np.mean(ps, axis=0)

    pb_dev, pb_te = pbar("dev"), pbar("test")

    def as_d3(split: str, p: np.ndarray, f: np.ndarray, y: np.ndarray, pred: np.ndarray,
              rows: list[dict], dl: np.ndarray, pb: np.ndarray) -> dict:
        return {
            "rows": rows,
            "f": f,
            "pred": pred,
            "probs": np.column_stack([1.0 - p, p]),
            "p_bar": np.column_stack([1.0 - pb, pb]),
            "X": {"UD": c5.matrix(rows, ud)},
            "y": dl,
            "loss_model": np.where(pred == 0, cfn * f, cfp * (1.0 - f)),
            "loss_review": (cfn + cfp) * f * (1.0 - f),
            "majority": y,
            "cost": cost,
        }

    dev = as_d3("dev", p_dev, f_dev, y_dev, pred_dev, rows_dev, dl_dev, pb_dev)
    test = as_d3("test", p_te, f_te, y_te, pred_te, rows_test, dl_te, pb_te)

    sig, calib = d3.build_signals(dev, test, seed=42)
    signals = {"entropy": _cols(rows_test, "entropy")}
    signals.update(sig)

    block: dict = {"n_dev": int(len(rows_dev)), "n_test": int(len(rows_test)),
                   "mean_dL": float(dl_te.mean()), "share_neg": float((dl_te < 0).mean()),
                   "t_star": float(t_star), "calibration": calib, "budgets": {}}
    for b in BUDGETS:
        res = mt.bootstrap_gain(dl_te, signals, budget_frac=float(b),
                                iters=args.bootstrap_iters, seed=42)
        oracle = float(np.sort(dl_te)[::-1][: mt.budget_items(len(dl_te), float(b))].mean())
        eg = res["entropy"]["gain"]
        for _, v in res.items():
            v["headroom_closed_vs_entropy"] = float((v["gain"] - eg) / (oracle - eg))
        res["oracle"] = {"gain": oracle}
        block["budgets"][b] = res
        print(f"[ghc] b={b}: entropy {eg:+.3f} | V_reg {res['V_reg_ud']['gain']:+.3f} "
              f"(Δ {res['V_reg_ud']['diff_vs_ref']:+.3f} [{res['V_reg_ud']['diff_ci_low']:+.3f}, "
              f"{res['V_reg_ud']['diff_ci_high']:+.3f}] DET {res['V_reg_ud']['mde']:.3f}) | "
              f"plugin_calib {res['plugin_calib']['gain']:+.3f} | plugin_ens {res['plugin_ens']['gain']:+.3f} "
              f"| l2d {res['l2d_ud']['gain']:+.3f} | oracle {oracle:+.3f}", flush=True)

    out = {"stage": "c5-ghc-d3-baselines-20261229", "f_star": cfp / (cfn + cfp),
           "bootstrap_iters": args.bootstrap_iters, "t_star": float(t_star),
           "corpora": {"ghc": block}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
