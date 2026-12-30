#!/usr/bin/env python3
"""c5_ghc_analysis.py — C5 (GHC) estimator + endpoint + gate per notes/C5_PREREG.md.

Reads results/ghc_c5/member_*.json (dev/test probs + MC var) and the frozen split jsonl.
Fits the V_reg recipe (HistGB) on dev against the per-item signed slot value
    dL_i = c_s*f_i*(f_i - f*)  if primary predicts 0
           c_s*(1-f_i)*(f* - f_i)  if primary predicts 1
with c_s = 12, f* = 1/6, then evaluates the paired difference in mean slot value at the
10% budget against entropy, plus the frozen gate.
"""
from __future__ import annotations
import json, sys, itertools
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "ghc_c5"
DATA = Path.home() / "datasets" / "processed" / "ghc_c5"
PRIMARY = "member_xlm-roberta-base.json"
CS = 12.0
FSTAR = 1.0 / 6.0
SEED = 42
BOOT = 4000


def js_div(p, q):
    m = 0.5 * (p + q)
    def kl(a, b):
        return a * np.log(np.clip(a, 1e-12, 1) / np.clip(b, 1e-12, 1)) + (1 - a) * np.log(
            np.clip(1 - a, 1e-12, 1) / np.clip(1 - b, 1e-12, 1))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def H(p):
    return -(p * np.log(np.clip(p, 1e-12, 1)) + (1 - p) * np.log(np.clip(1 - p, 1e-12, 1)))


def load_split(split):
    items = {json.loads(l)["id"]: json.loads(l) for l in open(DATA / f"{split}.jsonl")}
    mem = {}
    for f in sorted(RES.glob("member_*.json")):
        if f.name.startswith("_bad"):
            continue
        d = json.load(open(f))
        mem[f.stem.replace("member_", "")] = d[split]
    ids = mem[PRIMARY.replace("member_", "").replace(".json", "")]["ids"]
    y = np.array([items[i]["y"] for i in ids])
    fr = np.array([items[i]["f"] for i in ids])
    return ids, y, fr, mem


def features(mem):
    pri = mem["xlm-roberta-base"]
    p = np.array(pri["p"]); var = np.array(pri["var"])
    names = [k for k in mem if k != "xlm-roberta-base"]
    P = np.stack([np.array(mem[k]["p"]) for k in names])  # 2 x n
    mean_p = P.mean(0)
    cols = {"u_entropy": H(p), "u_margin": np.abs(2 * p - 1), "u_pmax": np.maximum(p, 1 - p),
            "u_mc_var": var}
    cols["d_js_mean"] = np.mean([js_div(np.array(mem[k]["p"]), mean_p) for k in names], 0)
    cols["d_js_max"] = np.max([js_div(np.array(mem[k]["p"]), mean_p) for k in names], 0)
    vote = np.stack([(np.array(mem[k]["p"]) >= 0.5).astype(float) for k in names + ["xlm-roberta-base"]])
    pv = vote.mean(0)
    cols["d_vote_entropy"] = -(pv * np.log(np.clip(pv, 1e-12, 1)) + (1 - pv) * np.log(np.clip(1 - pv, 1e-12, 1)))
    cols["d_agree_primary"] = np.mean([(np.array(mem[k]["p"]) >= 0.5) == (p >= 0.5) for k in names], 0).astype(float)
    cols["d_prob_std"] = P.std(0)
    cols["d_mean_pmax"] = np.maximum(mean_p, 1 - mean_p)
    return p, np.column_stack([cols[k] for k in sorted(cols)]), sorted(cols)


def target(p, fr):
    pred1 = p >= 0.5
    return np.where(pred1, CS * (1 - fr) * (FSTAR - fr), CS * fr * (fr - FSTAR))


def gain(sel_vals, k):
    return float(np.mean(sel_vals[np.argsort(-sel_vals)[:k]])) if False else None


def topk_mean(score, val, k):
    return float(np.mean(val[np.argsort(-score)[:k]]))


def main():
    ids_d, yd, frd, memd = load_split("dev")
    ids_t, yt, frt, memt = load_split("test")
    pd, Xd, names = features(memd)
    pt, Xt, _ = features(memt)
    dl_d = target(pd, frd); dl_t = target(pt, frt)
    m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                      l2_regularization=1.0, random_state=SEED).fit(Xd, dl_d)
    vhat = m.predict(Xt)
    ent = H(pt)
    n = len(dl_t)
    def endpoint(sel, val, k):
        return topk_mean(sel, val, k)
    out = {"corpus": "ghc", "n_dev": int(len(yd)), "n_test": int(n), "features": names,
           "dev_f1": {k: float(0) for k in []}, "budgets": {}}
    rng = np.random.default_rng(SEED)
    for frac in (0.05, 0.10, 0.20):
        k = int(round(frac * n))
        g_est = endpoint(vhat, dl_t, k); g_ent = endpoint(ent, dl_t, k)
        diffs = []
        for _ in range(BOOT):
            idx = rng.integers(0, n, n)
            diffs.append(topk_mean(vhat[idx], dl_t[idx], k) - topk_mean(ent[idx], dl_t[idx], k))
        d = np.array(diffs)
        out["budgets"][f"{frac:.2f}"] = {"gain_estimator": g_est, "gain_entropy": g_ent,
                                         "delta": float(g_est - g_ent), "sd_boot": float(d.std()),
                                         "pr_boot_pos": float((d > 0).mean()),
                                         "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    # F1 per member on test at 0.5
    f1s = {}
    for k2 in ("xlm-roberta-base", "roberta-base", "deberta-v3-base"):
        p = np.array(memt[k2]["p"]); pred = (p >= 0.5).astype(int)
        tp = ((pred == 1) & (yt == 1)).sum(); fp = ((pred == 1) & (yt == 0)).sum(); fn = ((pred == 0) & (yt == 1)).sum()
        f1s[k2] = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    out["member_test_f1"] = f1s
    out["gate"] = {"f1_floor_0.70_ok": all(v >= 0.70 for v in f1s.values())}
    b10 = out["budgets"]["0.10"]
    det = 2.8 * b10["sd_boot"]
    out["gate"].update({"det": det, "delta_gt_det": bool(b10["delta"] > det),
                        "pr_boot_ge_0.95": bool(b10["pr_boot_pos"] >= 0.95),
                        "sign_5_20_ok": bool(out["budgets"]["0.05"]["delta"] > 0 and out["budgets"]["0.20"]["delta"] > 0)})

    # shuffled control: permute the dev target 20 times, refit, record delta@10%
    rng2 = np.random.default_rng(SEED + 1)
    k10 = int(round(0.10 * n))
    null = []
    for _ in range(20):
        m2 = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=SEED).fit(Xd, rng2.permutation(dl_d))
        v2 = m2.predict(Xt)
        null.append(topk_mean(v2, dl_t, k10) - topk_mean(ent, dl_t, k10))
    nl = np.array(null)
    out["shuffled_control"] = {"n": 20, "mean": float(nl.mean()), "sd": float(nl.std()),
                               "min": float(nl.min()), "max": float(nl.max()),
                               "ratio_delta_over_sd": float(b10["delta"] / max(nl.std(), 1e-12)) if False else None}
    out["gate"]["shuffled_ok"] = bool(abs(b10["delta"] - nl.mean()) > 2 * nl.std())
    out["gate"]["resolved_positive"] = bool(all([out["gate"]["delta_gt_det"], out["gate"]["pr_boot_ge_0.95"],
                                                  out["gate"]["sign_5_20_ok"], out["gate"]["f1_floor_0.70_ok"],
                                                  out["gate"]["shuffled_ok"]]))
    Path(__file__).resolve().parents[1].joinpath("numbers").mkdir(exist_ok=True)
    (ROOT / "numbers" / "C5_GHC.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("budgets", "member_test_f1", "gate")}, indent=1)[:1200])


if __name__ == "__main__":
    main()
