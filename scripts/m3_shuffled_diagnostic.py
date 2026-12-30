#!/usr/bin/env python3
"""m3_shuffled_diagnostic.py — root-cause diagnostic for the Detox shuffled-control statistic
(revision plan §6, M3-01).

Frozen check (notes/STEP2_PREREG.md): fit the HistGB regressor on the dev split with the `dL > 0`
target permuted, predict the test split, and require AUC(dL > 0) in [0.45, 0.55]. On Civil Comments
the frozen draw is 0.495; on Wikipedia Detox the seed-42 draw is 0.669 and a 20-permutation null
gives mean 0.484, sd 0.089 — an order of magnitude wider than CC (sd 0.016). This script asks which
of a list of candidate mechanisms produces that dispersion:

  frozen             permutation seed 42, model seed 42 (the published draw)
  null20             twenty permutation seeds, model seed 42 (the published null)
  model_seed         permutation seed and model random_state varied together
  winsorised         dev target clipped to +-2 (removes leverage of the heavy tail)
  binarised_target   HistGBClassifier on 1[dL > 0]
  stratified_pred    permutation within pred strata (keeps the label/decision coupling)
  stratified_f       permutation within annotation-fraction bins
  dedup_train        drop test items whose text duplicates a training text
  kfold              permute the target inside dev (5-fold), predict held-out dev items
  continuous_spearman  AUC on the signed continuous test target instead of 1[dL > 0]
  tie_audit          number of distinct predictions and the tied share of the test trial

Every variant records the mean and sd of the null AUC, the seed-42 draw of the frozen definition
(where it applies), and the mechanism the numbers support.

  python scripts/m3_shuffled_diagnostic.py --out numbers/M3_SHUFFLED_DIAGNOSTIC.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from vera import metrics as mt  # noqa: E402
import d3_baselines as d3  # noqa: E402

NULL_SEEDS = list(range(1000, 1020))


def _fit_auc(Xd, yd, Xt, yt_pos, seed=42, permutation_seed=42, model_seed=None, winsor=None,
             classifier=False, cont=False):
    rng = np.random.default_rng(permutation_seed)
    y_perm = rng.permutation(yd)
    if winsor is not None:
        y_perm = np.clip(y_perm, -winsor, winsor)
    rs = seed if model_seed is None else model_seed
    if classifier:
        m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=rs)
        m.fit(Xd, (y_perm > 0).astype(int))
    else:
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=rs)
        m.fit(Xd, y_perm)
    pred = m.predict(Xt) if not classifier else m.predict_proba(Xt)[:, 1]
    if cont:
        return mt.spearman(pred, yt_pos)
    return float(mt.auc(pred, yt_pos))


def _summary(a) -> dict:
    a = np.asarray(a, float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)), "min": float(a.min()),
            "max": float(a.max()), "values": [float(x) for x in a]}


def run_corpus(name: str) -> dict:
    splits = d3.load_binary(name)
    dev, test = splits["dev"], splits["test"]
    rows_d, rows_t = dev["rows"], test["rows"]
    names = d3.U_BIN + d3.D_BIN
    Xd = np.column_stack([np.array([r[c] for r in rows_d], float) for c in names])
    Xt = np.column_stack([np.array([r[c] for r in rows_t], float) for c in names])
    yd, yt = dev["y"], test["y"]
    pos = (yt > 0).astype(int)
    out = {"n_dev": len(yd), "n_test": len(yt),
           "target": {"dev_mean": float(yd.mean()), "dev_sd": float(yd.std()),
                      "dev_min": float(yd.min()), "dev_max": float(yd.max()),
                      "share_abs_gt_2_dev": float((np.abs(yd) > 2).mean()),
                      "share_abs_gt_5_dev": float((np.abs(yd) > 5).mean()),
                      "test_pos_share": float(pos.mean())}}

    # --- frozen + published null
    out["frozen_seed42"] = _fit_auc(Xd, yd, Xt, pos, permutation_seed=42)
    out["null20"] = _summary([_fit_auc(Xd, yd, Xt, pos, permutation_seed=s) for s in NULL_SEEDS])
    out["model_seed"] = _summary([_fit_auc(Xd, yd, Xt, pos, permutation_seed=s, model_seed=s)
                                  for s in NULL_SEEDS])
    out["winsor2"] = _summary([_fit_auc(Xd, yd, Xt, pos, permutation_seed=s, winsor=2.0) for s in NULL_SEEDS])
    out["binarised_target"] = _summary([_fit_auc(Xd, yd, Xt, pos, permutation_seed=s, classifier=True)
                                        for s in NULL_SEEDS])
    out["winsor2_binarised"] = _summary([_fit_auc(Xd, yd, Xt, pos, permutation_seed=s, winsor=2.0, classifier=True)
                                         for s in NULL_SEEDS])

    # --- stratified permutations (within pred, within f bins)
    pred = np.asarray([int(r["pred"]) for r in rows_d])
    strata_pred = []
    for s in NULL_SEEDS:
        rng = np.random.default_rng(s)
        yp = np.empty_like(yd)
        for p in (0, 1):
            idx = np.where(pred == p)[0]
            yp[idx] = yd[idx][rng.permutation(len(idx))]
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=42).fit(Xd, yp)
        strata_pred.append(float(mt.auc(m.predict(Xt), pos)))
    out["stratified_pred"] = _summary(strata_pred)

    f = dev["f"]
    bins = np.quantile(f, [0, 0.5, 0.8, 0.95, 1.0])
    strata_f = []
    for s in NULL_SEEDS:
        rng = np.random.default_rng(s)
        yp = np.empty_like(yd)
        for lo, hi in zip(bins[:-1], bins[1:]):
            idx = np.where((f >= lo) & (f <= hi))[0]
            yp[idx] = yd[idx][rng.permutation(len(idx))]
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=42).fit(Xd, yp)
        strata_f.append(float(mt.auc(m.predict(Xt), pos)))
    out["stratified_f"] = _summary(strata_f)

    # --- dedup / leakage strata
    if name == "detox":
        dup_t = np.asarray([bool(r.get("dup_train_text", False)) for r in rows_t])
        out["dedup_train"] = {"n_after": int((~dup_t).sum()), "n_dropped": int(dup_t.sum())}
        keep = ~dup_t
        out["dedup_train"]["frozen_on_subset"] = _fit_auc(
            Xd, yd, Xt[keep], pos[keep], permutation_seed=42)
        out["dedup_train"]["null20_subset"] = _summary(
            [_fit_auc(Xd, yd, Xt[keep], pos[keep], permutation_seed=s) for s in NULL_SEEDS])
    else:
        dup_t = None

    # --- K-fold inside dev (permute target, 5-fold CV)
    kf_auc = []
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for s in NULL_SEEDS[:5]:
        rng = np.random.default_rng(s)
        yp = rng.permutation(yd)
        preds = np.zeros(len(yd))
        for tr, te in kf.split(Xd):
            m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                              l2_regularization=1.0, random_state=42).fit(Xd[tr], yp[tr])
            preds[te] = m.predict(Xd[te])
        kf_auc.append(float(mt.auc(preds, (yd > 0).astype(int))))
    out["kfold_dev"] = _summary(kf_auc)

    # --- continuous target AUC (Spearman) under the same permutations
    out["continuous_spearman"] = _summary(
        [_fit_auc(Xd, yd, Xt, yt, permutation_seed=s, cont=True) for s in NULL_SEEDS])

    # --- tie audit of the frozen draw
    rng = np.random.default_rng(42)
    m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                      l2_regularization=1.0, random_state=42).fit(Xd, rng.permutation(yd))
    pt = m.predict(Xt)
    uniq, counts = np.unique(np.round(pt, 10), return_counts=True)
    out["tie_audit"] = {"n_distinct_predictions": int(len(uniq)), "max_block": int(counts.max()),
                        "share_in_largest_block": float(counts.max() / len(pt)),
                        "p95_block": float(np.percentile(counts, 95))}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "M3_SHUFFLED_DIAGNOSTIC.json"))
    args = ap.parse_args()
    rep = {"stage": "revision-20261218-M3",
           "statistic": "AUC(1[dL > 0] on test) of HistGB fitted on a permuted dev dL target, U+D features"}
    for name in ("cc", "detox", "mhs"):
        print(f"[{name}]", flush=True)
        rep[name] = run_corpus(name)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(f"wrote {args.out}")
    for name in ("cc", "detox", "mhs"):
        r = rep[name]
        print(f"{name:6s} frozen {r['frozen_seed42']:.3f} | null20 sd {r['null20']['sd']:.3f} | "
              f"winsor sd {r['winsor2']['sd']:.3f} | bin sd {r['binarised_target']['sd']:.3f} | "
              f"modelseed sd {r['model_seed']['sd']:.3f} | stratA sd {r['stratified_f']['sd']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
