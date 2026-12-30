#!/usr/bin/env python3
"""queue_composition.py — what each rule spends a review budget on (revision plan §7, M4-01).

One schema for every rule on every corpus. At budgets 5 / 10 / 20 % of the test split, for the
top-k items a rule selects:

  share_negative    share of slots with ΔL < 0   (a review that is an expected loss increase)
  share_zero        share with ΔL == 0
  share_positive    share with ΔL > 0
  mean_slot_value   gain per slot (the paper's endpoint)
  positive_captured_abs    sum of ΔL over the selected positive items
  positive_captured_share  that sum over the total positive ΔL in the queue
  fn_share, fp_share, correct_share, wrong_share   against the majority label
  topk_hash         sha1 of the sorted selected item ids (audit handle)

Rules: SARA V_reg (U+D), SARA V_linear (U+D, ridge), L_model(pred) calibrated, plug-in ΔL
calibrated, plug-in ΔL ensemble, L2D (U+D), ceiling (U+D, f), entropy, margin, MC-dropout variance,
ensemble disagreement (mean JSD), random, oracle.

  python scripts/queue_composition.py --out numbers/QUEUE_COMPOSITION.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from vera import metrics as mt  # noqa: E402
import d3_baselines as d3  # noqa: E402

BUDGETS = ("0.05", "0.1", "0.2")


def _hash(rows, idx, id_key):
    return hashlib.sha1("|".join(sorted(str(rows[i][id_key]) for i in idx)).encode()).hexdigest()[:16]


def run(name: str) -> dict:
    print(f"[{name}] loading", flush=True)
    splits = d3.load_hx() if name == "hx" else d3.load_binary(name)
    dev, test = splits["dev"], splits["test"]
    sig, calib = d3.build_signals(dev, test, seed=42)
    rows = test["rows"]
    y = test["y"]
    id_key = "post_id" if "post_id" in rows[0] else "rev_id"
    if name == "hx":
        Xd = np.column_stack([dev["X"]["UD"]])
        Xt = test["X"]["UD"]
    else:
        Xd, Xt = dev["X"]["UD"], test["X"]["UD"]
    lin = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xd, dev["y"])
    signals = {"entropy": np.array([r["entropy"] for r in rows], float),
               "SARA_V_reg": sig["V_reg_ud"], "SARA_V_linear": lin.predict(Xt),
               "lmodel_calib": sig["lmodel_calib"], "plugin_calib": sig["plugin_calib"],
               "plugin_ens": sig["plugin_ens"], "L2D": sig["l2d_ud"], "ceiling_udf": sig["ceiling_udf"],
               "margin": -np.array([r["margin"] for r in rows], float),
               "mc_dropout": np.array([r["mc_var_total"] for r in rows], float),
               "ens_js_mean": np.array([r["ens_js_mean"] for r in rows], float),
               "random": np.random.default_rng(42).random(len(y))}
    maj = test["majority"]
    pred = test["pred"]
    fn = (pred == 0) & (maj == 1)
    fp = (pred == 1) & (maj == 0)
    wrong = pred != maj
    pos_total = float(y[y > 0].sum())

    out = {"n_test": int(len(y)), "mean_dL": float(y.mean()), "share_negative": float((y < 0).mean()),
           "share_zero": float((y == 0).mean()), "share_positive": float((y > 0).mean()),
           "positive_total": pos_total, "calibration": calib, "budgets": {}}
    for b in BUDGETS:
        k = mt.budget_items(len(y), float(b))
        blk = {"k": k, "budget": b, "rules": {}}
        for sname, s in signals.items():
            idx = np.argsort(-s, kind="stable")[:k]
            v = y[idx]
            blk["rules"][sname] = {
                "share_negative": float((v < 0).mean()), "share_zero": float((v == 0).mean()),
                "share_positive": float((v > 0).mean()), "mean_slot_value": float(v.mean()),
                "positive_captured_abs": float(v[v > 0].sum()),
                "positive_captured_share": float(v[v > 0].sum() / pos_total) if pos_total > 0 else float("nan"),
                "fn_share": float(fn[idx].mean()), "fp_share": float(fp[idx].mean()),
                "wrong_share": float(wrong[idx].mean()), "correct_share": float((~wrong[idx]).mean()),
                "topk_hash": _hash(rows, idx, id_key)}
        # oracle = the k highest targets; random expectation = the queue average
        idx = np.argsort(-y, kind="stable")[:k]
        v = y[idx]
        blk["rules"]["oracle"] = {
            "share_negative": 0.0, "share_zero": float((v == 0).mean()),
            "share_positive": float((v > 0).mean()), "mean_slot_value": float(v.mean()),
            "positive_captured_abs": float(v[v > 0].sum()),
            "positive_captured_share": float(v[v > 0].sum() / pos_total),
            "fn_share": float(fn[idx].mean()), "fp_share": float(fp[idx].mean()),
            "wrong_share": float(wrong[idx].mean()), "correct_share": float((~wrong[idx]).mean()),
            "topk_hash": _hash(rows, idx, id_key)}
        out["budgets"][b] = blk
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "QUEUE_COMPOSITION.json"))
    ap.add_argument("--corpora", default="cc,hx,detox,mhs")
    args = ap.parse_args()
    report = {"stage": "revision-20261218-M4", "corpora": {}}
    for name in [c.strip() for c in args.corpora.split(",")]:
        report["corpora"][name] = run(name)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
