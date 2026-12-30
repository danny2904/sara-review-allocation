#!/usr/bin/env python3
"""p4_policy_pilot.py — method-direction pilot (decision gate for the "policy" question).

Question this script answers (single, pre-stated):
  Can a simple *policy-flavoured* arm beat BOTH the calibrated plug-in and the fitted
  V_reg regressor on the frozen endpoint (mean slot value at the 10% budget, paired over items)?

Arms (all fitted on dev only, read once on test):
  A1   top-B weighted fit: same HistGB recipe as SARA V_reg, dev items inside the top-10% of the
       dev target get weight 5 (a direct top-B / listwise surrogate on the value target)
  B    risk-aware LCB: 10-subsample bootstrap of the same regressor; score = mean - sd
  B_skip  same LCB but the rule refuses any slot whose LCB <= 0 (budget <= B; fewer slots spent)
  C_skip  V_reg with refusal: items whose V_reg score <= 0 are not queued (budget <= B)

Reference rules (unchanged, from d3_build_signals): entropy, V_reg_ud (SARA), plugin_calib,
lmodel_calib, l2d_ud.

Endpoint & gate (frozen before running, written in notes/P4_PILOT_PREREG.md):
  - primary endpoint: mean slot value of the top-k selection at budget 0.10
  - paired bootstrap over items (n=2000, re-ranking inside each resample, seed 42), 95% percentile CI
  - arm is a "win" on a corpus if its paired difference against BOTH plugin_calib and V_reg_ud has
    CI lower bound > 0
  - gate: keep the method direction only if >= 2 of 4 corpora show a win for the same arm and no
    corpus shows a CI whose upper bound < 0 against V_reg_ud

  python scripts/p4_policy_pilot.py --out numbers/P4_POLICY_PILOT.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from vera import metrics as mt  # noqa: E402
import d3_baselines as d3  # noqa: E402

BUDGETS = (0.05, 0.10, 0.20)
SEED = 42
HGB = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
           random_state=SEED, early_stopping=False)
NBOOT = 10
NBOOT_TEST = 2000
TOPB_WEIGHT = 5.0


def hgb():
    return HistGradientBoostingRegressor(**HGB)


def select(score: np.ndarray, k: int, skip_neg: bool) -> np.ndarray:
    order = np.argsort(-score, kind="stable")
    if skip_neg:
        order = order[score[order] > 0]
    return order[:k]


def stats(scores: dict, y: np.ndarray, k: int, skip: dict) -> dict:
    out = {}
    pos_total = float(y[y > 0].sum())
    for name, s in scores.items():
        idx = select(s, k, skip.get(name, False))
        v = y[idx]
        out[name] = {
            "k_selected": int(len(idx)),
            "budget_used": float(len(idx) / max(k, 1)),
            "mean_slot_value": float(v.mean()) if len(v) else 0.0,
            "share_negative": float((v < 0).mean()) if len(v) else 0.0,
            "share_zero": float((v == 0).mean()) if len(v) else 0.0,
            "share_positive": float((v > 0).mean()) if len(v) else 0.0,
            "positive_captured_share": float(v[v > 0].sum() / pos_total) if pos_total > 0 else float("nan"),
        }
    return out


def boot_diff(sa: np.ndarray, sb: np.ndarray, y: np.ndarray, frac: float,
              skip_a: bool = False, skip_b: bool = False, n: int = NBOOT_TEST,
              seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    n_items = len(y)
    k = mt.budget_items(n_items, frac)
    diffs = np.empty(n, float)
    for r in range(n):
        idx = rng.integers(0, n_items, n_items)
        ya = y[idx]
        ia = select(sa[idx], k, skip_a)
        ib = select(sb[idx], k, skip_b)
        va = ya[ia].mean() if len(ia) else 0.0
        vb = ya[ib].mean() if len(ib) else 0.0
        diffs[r] = va - vb
    return {"diff": float(diffs.mean()),
            "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)),
            "p_gt_zero": float((diffs > 0).mean())}


def run(name: str) -> dict:
    t0 = time.time()
    print(f"[{name}] loading", flush=True)
    splits = d3.load_hx() if name == "hx" else d3.load_binary(name)
    dev, test = splits["dev"], splits["test"]
    sig, _ = d3.build_signals(dev, test, seed=SEED)
    Xd, Xt = dev["X"]["UD"], test["X"]["UD"]
    yd, yt = np.asarray(dev["y"], float), np.asarray(test["y"], float)

    ref = hgb().fit(Xd, yd)
    s_ref = ref.predict(Xt)

    # A1 — top-B weighted fit (direct top-B surrogate)
    k_dev = mt.budget_items(len(yd), 0.10)
    thr = np.sort(yd)[::-1][k_dev - 1]
    w = np.where(yd >= thr, TOPB_WEIGHT, 1.0)
    s_topb = hgb().fit(Xd, yd, sample_weight=w).predict(Xt)

    # B — risk-aware LCB from a subsample bootstrap of the same recipe
    preds = []
    rng = np.random.default_rng(SEED + 1)
    for b in range(NBOOT):
        sub = rng.choice(len(yd), size=int(0.8 * len(yd)), replace=False)
        m = hgb().fit(Xd[sub], yd[sub])
        preds.append(m.predict(Xt))
    P = np.vstack(preds)
    mean_b, sd_b = P.mean(axis=0), P.std(axis=0, ddof=1)
    s_lcb = mean_b - sd_b

    scores = {
        "entropy": np.array([r["entropy"] for r in test["rows"]], float),
        "V_reg_ud": np.asarray(sig["V_reg_ud"], float),
        "plugin_calib": np.asarray(sig["plugin_calib"], float),
        "lmodel_calib": np.asarray(sig["lmodel_calib"], float),
        "l2d_ud": np.asarray(sig["l2d_ud"], float),
        "A1_topB_weighted": s_topb,
        "B_lcb": s_lcb,
        "B_lcb_skip": mean_b - sd_b,
        "C_skip_Vreg": s_ref,
    }
    skip = {"B_lcb_skip": True, "C_skip_Vreg": True}
    out = {"n_dev": int(len(yd)), "n_test": int(len(yt)),
           "config": {"HGB": HGB, "NBOOT": NBOOT, "TOPB_WEIGHT": TOPB_WEIGHT, "SEED": SEED,
                      "budget_dev_topB": 0.10}}
    for frac in BUDGETS:
        k = mt.budget_items(len(yt), frac)
        out[f"budget_{frac:.2f}"] = stats(scores, yt, k, skip)
    # paired bootstrap at the primary budget only
    pb = {}
    for arm in ("A1_topB_weighted", "B_lcb", "B_lcb_skip", "C_skip_Vreg"):
        pb[arm] = {
            "vs_V_reg_ud": boot_diff(scores[arm], scores["V_reg_ud"], yt, 0.10,
                                     skip_a=skip.get(arm, False)),
            "vs_plugin_calib": boot_diff(scores[arm], scores["plugin_calib"], yt, 0.10,
                                         skip_a=skip.get(arm, False)),
        }
    out["paired_bootstrap_10"] = pb
    out["wall_seconds"] = round(time.time() - t0, 1)
    print(f"[{name}] done {out['wall_seconds']}s", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers/P4_POLICY_PILOT.json"))
    ap.add_argument("--corpora", default="cc,hx,detox,mhs")
    args = ap.parse_args()
    res = {"endpoint": "mean slot value at budget 0.10, paired bootstrap over items (n=2000, seed 42)",
           "arms": {"A1": "top-B weighted HistGB (w=5 inside dev top-10%)",
                    "B_lcb": "10-subsample bootstrap mean - sd",
                    "B_lcb_skip": "LCB rule that refuses slots with LCB<=0",
                    "C_skip_Vreg": "V_reg refusing slots with score<=0"},
           "corpora": {}}
    for name in args.corpora.split(","):
        res["corpora"][name] = run(name.strip())
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
