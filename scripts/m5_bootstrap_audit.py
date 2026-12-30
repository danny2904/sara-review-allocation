#!/usr/bin/env python3
"""m5_bootstrap_audit.py — audit of the paired bootstrap behind the reported cells (revision plan
§10, M5-02).

1. For every corpus, re-run the 10 % paired bootstrap of the deployable estimator against entropy
   with the bootstrap draws stored (4,000 resamples, seed 42, re-ranking inside every resample) and
   report: resampling unit, mean / median / sd / skew of the difference draws, the percentile
   interval, the win proportion, the share of exactly-zero draws, and the comparison with the
   published point and interval (reproduction check).
2. For the Measuring Hate Speech platform strata, re-run the same bootstrap inside each stratum so
   that the cell with Δ < 0 and win proportion > 0.5 (platform 2, Δ = -0.026, P = 0.53) is
   explained by the skew of its distribution rather than by a sign error.

  python scripts/m5_bootstrap_audit.py --out numbers/M5_BOOTSTRAP_AUDIT.json
"""
from __future__ import annotations

import argparse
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

ITERS = 4000


def _draws(y, sv, se, budget, iters, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    k = mt.budget_items(n, budget)
    out = np.zeros(iters)
    for it in range(iters):
        idx = rng.integers(0, n, size=n)
        yy = y[idx]
        out[it] = yy[np.argsort(-sv[idx], kind="stable")[:k]].mean() - yy[np.argsort(-se[idx], kind="stable")[:k]].mean()
    return out


def _stats(d: np.ndarray) -> dict:
    sd = float(d.std(ddof=1))
    return {"mean": float(d.mean()), "median": float(np.median(d)), "sd": sd,
            "skew": float(((d - d.mean()) ** 3).mean() / (sd ** 3 + 1e-12)),
            "ci_low": float(np.percentile(d, 2.5)), "ci_high": float(np.percentile(d, 97.5)),
            "p_gt0": float((d > 0).mean() + 0.5 * (d == 0).mean()), "share_zero": float((d == 0).mean())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "M5_BOOTSTRAP_AUDIT.json"))
    args = ap.parse_args()
    d3ref = json.loads((ROOT / "numbers" / "D3_BASELINES.json").read_text())
    rep = {"stage": "revision-20261218-M5-bootstrap", "resampling_unit": "test item (paired), "
           "re-ranking inside each resample", "iters": ITERS, "seed": 42, "corpora": {}}
    for name in ("cc", "hx", "detox", "mhs"):
        splits = d3.load_hx() if name == "hx" else d3.load_binary(name)
        dev, test = splits["dev"], splits["test"]
        sig, _ = d3.build_signals(dev, test, seed=42)
        e = np.array([r["entropy"] for r in test["rows"]], float)
        y = test["y"]
        dr = _draws(y, sig["V_reg_ud"], e, 0.1, ITERS)
        ref = d3ref["corpora"][name]["budgets"]["0.1"]["V_reg_ud"]
        rep["corpora"][name] = {
            "n_test": int(len(y)), "k10": mt.budget_items(len(y), 0.1),
            "audit": _stats(dr),
            "published": {"diff_vs_ref": ref["diff_vs_ref"], "ci": [ref["diff_ci_low"], ref["diff_ci_high"]],
                          "p_gt_ref": ref["p_gt_ref"]},
            "reproduced": bool(abs(float(dr.mean()) - ref["diff_vs_ref"]) < 0.02),
        }
        print(f"[{name}] audit mean {dr.mean():+.3f} median {np.median(dr):+.3f} "
              f"p>0 {(dr > 0).mean():.3f} | published {ref['diff_vs_ref']:+.3f} p {ref['p_gt_ref']:.3f}",
              flush=True)

    # ---- MHS platform strata: same estimator as MHS_CONFIRM (V_reg_UD, HistGB on U+D)
    splits = d3.load_binary("mhs")
    dev, test = splits["dev"], splits["test"]
    sig_ms, _ = d3.build_signals(dev, test, seed=42)
    v_reg = sig_ms["V_reg_ud"]
    plat = np.array([str(r.get("platform", r.get("n_ann", ""))) for r in test["rows"]])
    e = np.array([r["entropy"] for r in test["rows"]], float)
    ref_mhs = json.loads((ROOT / "numbers" / "MHS_CONFIRM.json").read_text())["robustness"]
    out = {}
    for p in sorted(set(plat)):
        m = plat == p
        if m.sum() < 20:
            out[p] = {"n": int(m.sum()), "skipped": "n < 20"}
            continue
        d = _draws(test["y"][m], v_reg[m], e[m], 0.1, ITERS)
        point = float(test["y"][m][np.argsort(-v_reg[m])[: mt.budget_items(int(m.sum()), 0.1)]].mean()
                      - test["y"][m][np.argsort(-e[m])[: mt.budget_items(int(m.sum()), 0.1)]].mean())
        out[p] = {"n": int(m.sum()), "point_delta": point, "audit": _stats(d),
                  "published": ref_mhs.get(f"platform_{p}")}
        print(f"[mhs platform {p}] n={int(m.sum())} point {point:+.4f} median {np.median(d):+.4f} "
              f"p>0 {out[p]['audit']['p_gt0']:.3f} skew {out[p]['audit']['skew']:.2f}", flush=True)
    rep["mhs_platform_strata"] = out
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
