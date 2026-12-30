#!/usr/bin/env python3
"""p9_transfer_multiseed.py — multi-seed spread of the cross-corpus transfer (2026-12-18).

Same protocol as p5's transfer block (V_reg recipe: HistGB 400/0.05/31/L2 1.0, paper default), but
each fit is repeated for five random_state values (42..46). Reports per pair: mean slot value @10%
per seed, ratio vs the target's own self-fit per seed, and the min/max/mean across seeds.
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

SEEDS = (42, 43, 44, 45, 46)
BIN = ("cc", "detox", "mhs")


def hgb(seed: int):
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                         l2_regularization=1.0, random_state=seed)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers/P9_TRANSFER_MULTISEED.json"))
    args = ap.parse_args()
    t0 = time.time()
    store = {}
    for c in BIN:
        sp = d3.load_binary(c)
        dev, test = sp["dev"], sp["test"]
        store[c] = {"Xd": dev["X"]["UD"], "yd": np.asarray(dev["y"], float),
                    "Xt": test["X"]["UD"], "yt": np.asarray(test["y"], float)}
    res = {"seeds": list(SEEDS), "pairs": {}}
    for seed in SEEDS:
        fits = {}
        for a in BIN:
            m = hgb(seed).fit(store[a]["Xd"], store[a]["yd"])
            for b in BIN:
                pred = m.predict(store[b]["Xt"])
                yt = store[b]["yt"]
                k = mt.budget_items(len(yt), 0.10)
                fits[f"{a}->{b}"] = float(yt[np.argsort(-pred)[:k]].mean())
        for pair, v in fits.items():
            res["pairs"].setdefault(pair, {})[str(seed)] = v
        print(f"[seed {seed}] done", flush=True)
    # per-pair summary + ratio vs self-fit of the same seed
    summary = {}
    for pair in res["pairs"]:
        if "->" not in pair:
            continue
        a, b = pair.split("->")
        vals = list(res["pairs"][pair].values())
        self_vals = list(res["pairs"][f"{b}->{b}"].values())
        ratios = [v / s if s else None for v, s in zip(vals, self_vals)]
        summary[pair] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)),
                         "max": float(np.max(vals)),
                         "ratio_mean": float(np.mean(ratios)) if a != b else 1.0,
                         "ratio_min": float(np.min(ratios)) if a != b else 1.0,
                         "ratio_max": float(np.max(ratios)) if a != b else 1.0}
    res["summary"] = summary
    res["wall_seconds"] = round(time.time() - t0, 1)
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
