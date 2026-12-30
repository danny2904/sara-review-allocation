#!/usr/bin/env python3
"""p5_package_m2.py — Mức-2 package, first cheap legs (2026-12-18 evening).

Two new pieces, both fit on dev and read the test split once:

  (1) RISK-AWARE VALUE: quantile-LCB. HistGB regressor with loss="quantile" (alpha=0.10)
      fitted on the dev value target; the queue ranks by the predicted 10th percentile of ΔL.
      Evaluated on the same frozen endpoint as the pilot (mean slot value at budget 0.10,
      paired bootstrap over items, n=2000, seed 42) against V_reg_ud and plugin_calib,
      plus share of negative slots inside the top-10%.

  (2) TRANSFER WITHOUT REFIT: the V_reg recipe (HistGB on U+D) fitted on corpus A's dev,
      applied unchanged to corpus B's test (both binary corpora share the feature schema);
      reported as Spearman, AUC(ΔL>0) and mean slot value at 10% on B, against B's own
      within-corpus fit as the reference ceiling.

  python scripts/p5_package_m2.py --out numbers/P5_PACKAGE_M2.json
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
import p4_policy_pilot as p4  # noqa: E402

SEED = 42
BIN = ("cc", "detox", "mhs")


def load(name):
    splits = d3.load_hx() if name == "hx" else d3.load_binary(name)
    dev, test = splits["dev"], splits["test"]
    return dev, test


def quantile_arm(name):
    dev, test = load(name)
    sig, _ = d3.build_signals(dev, test, seed=SEED)
    Xd, Xt = dev["X"]["UD"], test["X"]["UD"]
    yd, yt = np.asarray(dev["y"], float), np.asarray(test["y"], float)
    q = HistGradientBoostingRegressor(loss="quantile", quantile=0.10, max_iter=400,
                                      learning_rate=0.05, max_leaf_nodes=31,
                                      l2_regularization=1.0, random_state=SEED,
                                      early_stopping=False)
    sq = q.fit(Xd, yd).predict(Xt)
    scores = {"V_reg_ud": np.asarray(sig["V_reg_ud"], float),
              "plugin_calib": np.asarray(sig["plugin_calib"], float),
              "entropy": np.array([r["entropy"] for r in test["rows"]], float),
              "Q_lcb": sq}
    k = mt.budget_items(len(yt), 0.10)
    out = {"n_test": int(len(yt)), "budget_0.10": p4.stats(scores, yt, k, {}),
           "paired_10": {
               "Q_lcb_vs_V_reg": p4.boot_diff(sq, scores["V_reg_ud"], yt, 0.10),
               "Q_lcb_vs_plugin": p4.boot_diff(sq, scores["plugin_calib"], yt, 0.10),
               "entropy_vs_V_reg": p4.boot_diff(scores["entropy"], scores["V_reg_ud"], yt, 0.10)}}
    print(f"[quantile {name}] done", flush=True)
    return out


def transfer_all():
    store = {}
    for c in BIN:
        dev, test = load(c)
        store[c] = {"Xd": dev["X"]["UD"], "yd": np.asarray(dev["y"], float),
                    "Xt": test["X"]["UD"], "yt": np.asarray(test["y"], float)}
    def hgb_default():
        """The paper's V_reg recipe exactly: sklearn defaults (early_stopping='auto')."""
        return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                             l2_regularization=1.0, random_state=SEED)
    preds = {}
    for a in BIN:
        m = hgb_default().fit(store[a]["Xd"], store[a]["yd"])
        for b in BIN:
            preds[f"{a}->{b}"] = m.predict(store[b]["Xt"])
    rows = {}
    for key, pred in preds.items():
        a, b = key.split("->")
        yt = store[b]["yt"]
        k = mt.budget_items(len(yt), 0.10)
        rows[key] = {
            "spearman": float(mt.spearman(pred, yt)),
            "auc_dl_pos": float(mt.auc(pred, (yt > 0).astype(int))),
            "mean_slot_value_10": float(yt[np.argsort(-pred)[:k]].mean()),
            "self_fit": a == b,
        }
    # paired bootstrap: transfer (a->b) minus self-fit (b->b) on b's test split
    for key, pred in preds.items():
        a, b = key.split("->")
        if a == b:
            continue
        yt = store[b]["yt"]
        d = p4.boot_diff(pred, preds[f"{b}->{b}"], yt, 0.10)
        selfv = rows[f"{b}->{b}"]["mean_slot_value_10"]
        rows[key]["ratio_vs_self"] = float(rows[key]["mean_slot_value_10"] / selfv) if selfv else None
        rows[key]["vs_self"] = d
    rows["_ratio_definition"] = ("ratio_vs_self = mean_slot_value_10(transfer a->b) / "
                                 "mean_slot_value_10(self-fit b->b), both fitted with the paper's "
                                 "V_reg recipe (HistGB 400/0.05/31/L2 1.0, seed 42, sklearn default "
                                 "early_stopping); vs_self is the paired bootstrap difference on b's "
                                 "test items, n=2000, seed 42")
    # reconciliation: effect of sklearn's default early_stopping='auto' on the self-fit (hgb() pins it off)
    diag = {}
    for c in BIN:
        dev, test = load(c)
        yt = np.asarray(test["y"], float)
        k = mt.budget_items(len(yt), 0.10)
        m_auto = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                               l2_regularization=1.0, random_state=SEED)
        s_auto = m_auto.predict(dev["X"]["UD"]) if False else m_auto.fit(dev["X"]["UD"], np.asarray(dev["y"], float)).predict(test["X"]["UD"])
        diag[c] = {"self_es_false": rows[f"{c}->{c}"]["mean_slot_value_10"],
                   "self_default_auto": float(yt[np.argsort(-s_auto)[:k]].mean()),
                   "n_dev": int(len(dev["y"]))}
    rows["_early_stopping_reconciliation"] = diag
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers/P5_PACKAGE_M2.json"))
    args = ap.parse_args()
    t0 = time.time()
    res = {"quantile_lcb": {}, "transfer": None, "config": {"SEED": SEED, "quantile": 0.10,
                                                           "boot": {"n": 2000, "seed": SEED}}}
    for c in ("cc", "hx", "detox", "mhs"):
        res["quantile_lcb"][c] = quantile_arm(c)
    res["transfer"] = transfer_all()
    res["wall_seconds"] = round(time.time() - t0, 1)
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
