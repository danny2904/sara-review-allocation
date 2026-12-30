#!/usr/bin/env python3
"""m7_leave_one_out.py — reviewer-2026-12-30 D-3: leave-one-annotator-out validity check.

On the corpora that release every annotator's label (HateXplain, 3 labels/item; AfriHate-Amharic,
up to 4 labels/item) the pluralistic reviewer is replaced by a real held-out annotator:

  reference distribution  p^{(-j)} = empirical distribution of the item's other annotations;
  predicted slot value    dL_hat_i = L(d; p^{(-j)}) - sum_a p^{(-j)}(a) L(a; p^{(-j)});
  realised slot value     dL_real_i = L(d; y_j) - sum_a p^{(-j)}(a) L(a; y_j),

where d is the primary model's decision on the test split and y_j the held-out label, averaged
over the j folds.  The script reports the mean predicted vs realised slot value, their Pearson
and Spearman correlations, and the realised slot value of the top-10 % queue ranked by the
deployable V_reg(U+D) estimator (fitted on dev) against entropy and the all-item mean.

  python scripts/m7_leave_one_out.py --out numbers/M7_LEAVE_ONE_OUT.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import d3_baselines as d3  # noqa: E402
import hx_ceiling as hc  # noqa: E402


def _loss(x: int, p: np.ndarray, cost: np.ndarray) -> float:
    return float(p @ cost[x])


def _loo_block(annot: list[list[int]], pred: np.ndarray, cost: np.ndarray):
    n = len(annot)
    pred_v = np.full(n, np.nan)
    real_v = np.full(n, np.nan)
    for i, labs in enumerate(annot):
        labs = [int(x) for x in labs]
        if len(labs) < 2:
            continue
        ps, rs = [], []
        for j in range(len(labs)):
            rest = labs[:j] + labs[j + 1:]
            cnt = np.bincount(np.asarray(rest, dtype=int), minlength=cost.shape[0]).astype(float)
            p_minus = cnt / cnt.sum()
            d = int(pred[i])
            ps.append(_loss(d, p_minus, cost) - sum(p_minus[a] * _loss(a, p_minus, cost)
                                                     for a in range(cost.shape[0]) if p_minus[a] > 0))
            yj = labs[j]
            rs.append(float(cost[d, yj]) - sum(p_minus[a] * float(cost[a, yj])
                                               for a in range(cost.shape[0]) if p_minus[a] > 0))
        pred_v[i] = float(np.mean(ps))
        real_v[i] = float(np.mean(rs))
    return pred_v, real_v


def _rank(signal: np.ndarray, values: np.ndarray, frac: float = 0.1) -> float:
    ok = ~np.isnan(values)
    s = signal[ok]
    v = values[ok]
    k = max(1, int(round(frac * len(v))))
    idx = np.argsort(-s, kind="stable")[:k]
    return float(v[idx].mean())


def corr(x, y):
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3:
        return {"pearson": None, "spearman": None}
    return {"pearson": float(pearsonr(x[ok], y[ok])[0]),
            "spearman": float(spearmanr(x[ok], y[ok])[0])}


def run_hx() -> dict:
    from vera import data as hxdata
    sx = d3.load_hx()
    dev, test = sx["dev"], sx["test"]
    items = hxdata.load_split("test")
    annot = [[hxdata.LABELS.index(x) for x in it["annotators"]] for it in items]
    pred = test["pred"]
    cost = test["cost"]
    pv, rv = _loo_block(annot, pred, cost)
    v_reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=42).fit(dev["X"]["UD"], dev["y"])
    vt = v_reg.predict(test["X"]["UD"])
    ent = np.asarray([r["entropy"] for r in test["rows"]], dtype=float)
    return {"n": int(len(items)), "mean_predicted": float(np.nanmean(pv)),
            "mean_realised": float(np.nanmean(rv)), "corr": corr(pv, rv),
            "top10_realised_V_reg": _rank(vt, rv), "top10_realised_entropy": _rank(ent, rv),
            "all_realised": float(np.nanmean(rv)),
            "V_reg_vs_real": _rank(vt, rv), "pred_vs_real_top10": float(rv[np.argsort(-vt, kind="stable")[:max(1, int(0.1 * len(rv)))]].mean())}


def run_afri() -> dict:
    from datasets import load_dataset
    import afrihate_external as af

    ds = load_dataset(af.DS_NAME, af.DS_CFG)
    ann_cols = ["anno1", "anno2", "anno3", "anno4"]
    split_map = {"dev": "validation", "test": "test"}
    out = {}
    for split in ("dev", "test"):
        feats = json.loads((ROOT / "results" / "multiseed" / "afrihate" / "seed42" /
                            f"features_{split}.json").read_text())["items"]
        items, annot = [], []
        for r in ds[split_map[split]]:
            labs = [af.LAB[r[c]] for c in ann_cols if r.get(c) in af.LAB]
            if len(labs) < 2:
                continue
            items.append(str(r["id"]))
            annot.append(labs)
        ids = [str(r["post_id"]) for r in feats]
        if ids != items:
            raise SystemExit("afrihate: feature rows and annotated items are not aligned")
        out[split] = (feats, annot)
    feats_dev, annot_dev = out["dev"]
    feats_test, annot_test = out["test"]

    def X_of(rows):
        return np.column_stack([np.asarray([float(r[n]) for r in rows], dtype=float) for n in
                                ["entropy", "margin", "p_max", "prob_normal", "prob_offensive",
                                 "prob_hatespeech", "mc_var_total", "ens_js_mean", "ens_js_max",
                                 "ens_vote_entropy", "ens_agree_primary", "ens_prob_hs_std",
                                 "ens_mean_pmax"]])

    def y_of(rows):
        y = []
        for r in rows:
            p = np.asarray(r["p_ann"], dtype=float)
            cost = np.array([[0.0, 1.5, 10.0], [1.0, 0.0, 4.0], [2.0, 1.0, 0.0]])  # killtest cost
            d = int(r["pred"])
            y.append(float(p @ cost[d] - (p * (p @ cost.T)).sum()))
        return np.asarray(y, dtype=float)

    cost = np.array([[0.0, 1.5, 10.0], [1.0, 0.0, 4.0], [2.0, 1.0, 0.0]])
    pred = np.asarray([int(r["pred"]) for r in feats_test], dtype=int)
    pv, rv = _loo_block(annot_test, pred, cost)
    v_reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=42).fit(X_of(feats_dev), y_of(feats_dev))
    vt = v_reg.predict(X_of(feats_test))
    ent = np.asarray([float(r["entropy"]) for r in feats_test], dtype=float)
    return {"n": int(len(feats_test)), "mean_predicted": float(np.nanmean(pv)),
            "mean_realised": float(np.nanmean(rv)), "corr": corr(pv, rv),
            "top10_realised_V_reg": _rank(vt, rv), "top10_realised_entropy": _rank(ent, rv),
            "all_realised": float(np.nanmean(rv))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "M7_LEAVE_ONE_OUT.json"))
    args = ap.parse_args()
    rep = {"stage": "reviewer-2026-12-30-D3-leave-one-annotator-out", "corpora": {}}
    for name, fn in (("hx", run_hx), ("afrihate", run_afri)):
        try:
            rep["corpora"][name] = fn()
            print(f"[{name}] done", flush=True)
        except Exception as e:  # report a missing corpus without losing the other
            rep["corpora"][name] = {"error": repr(e)}
            print(f"[{name}] ERROR {e!r}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
