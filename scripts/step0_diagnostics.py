#!/usr/bin/env python3
"""Step 0 diagnostics: where the review budget actually goes, and whether the evidence-instability
signal is an artefact of text length.

Read-only over existing artefacts (no GPU): reads the detector JSON + the cached instability
scores, rebuilds p_ann / loss_model / review value, and writes results/step0_diagnostics.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vera import data as hx  # noqa: E402
from vera import metrics as mt  # noqa: E402
from vera import review as rv  # noqa: E402


def partial_spearman(x, y, z):
    """Spearman of x,y after removing the rank-linear effect of z from both."""

    def rank(a):
        return mt._rankdata(np.asarray(a))

    def resid(a, b):
        A = np.vstack([np.ones_like(b), b]).T
        coef, *_ = np.linalg.lstsq(A, a, rcond=None)
        return a - A @ coef

    rx, ry, rz = rank(x), rank(y), rank(z)
    u, v = resid(rx, rz), resid(ry, rz)
    denom = np.sqrt((u * u).sum() * (v * v).sum())
    return float((u * v).sum() / denom) if denom else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", type=Path, default=ROOT / "results" / "detector_seed42.json")
    ap.add_argument("--instability", type=Path, default=ROOT / "results" / "instability_seed42.json")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "killtest.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "step0_diagnostics.json")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text())
    det = json.loads(args.detector.read_text())
    inst = np.array(json.loads(args.instability.read_text())["instability"], dtype=float)

    items = hx.load_split("test")[: len(inst)]
    annotators = [it["annotators"] for it in items]
    probs = np.array(det["test"]["probs"], dtype=float)[: len(inst)]
    cost = rv.cost_matrix(cfg)

    r = rv.review_value(probs, annotators, cost, draws=0, seed=cfg["seed"])
    dL = r["dL"]
    ent = np.array(det["test"]["entropy_norm"], dtype=float)[: len(inst)]
    kern = np.array([len(it["tokens"]) for it in items], dtype=float)
    amb = rv.ambiguity(r["p_ann"])
    low_amb = amb <= np.median(amb)
    correct = r["pred"] == r["majority"]
    groups = {
        "low_amb_correct": low_amb & correct,
        "low_amb_wrong": low_amb & ~correct,
        "high_amb_correct": ~low_amb & correct,
        "high_amb_wrong": ~low_amb & ~correct,
    }

    out: dict = {
        "n": int(len(inst)),
        "length_confound": {
            "spearman_instability_vs_ntokens": mt.spearman(inst, kern),
            "spearman_dL_vs_ntokens": mt.spearman(dL, kern),
            "partial_spearman_instability_vs_dL_given_ntokens": partial_spearman(inst, dL, kern),
            "spearman_instability_vs_dL": mt.spearman(inst, dL),
            "auc_dL_positive_instability": mt.auc(inst, dL > 0),
            "auc_dL_positive_entropy": mt.auc(ent, dL > 0),
            "auc_dL_positive_ambiguity": mt.auc(-amb, dL > 0),
        },
        "positive_value_share_by_group": {
            name: {
                "items": int(m.sum()),
                "share_items": float(m.mean()),
                "positive_dL_sum": float(np.clip(dL[m], 0, None).sum()),
                "share_of_all_positive_dL": float(
                    np.clip(dL[m], 0, None).sum() / max(np.clip(dL, 0, None).sum(), 1e-9)
                ),
            }
            for name, m in groups.items()
        },
        "routing": {},
    }

    total_pos = float(np.clip(dL, 0, None).sum())
    for name, sig in (
        ("entropy", ent),
        ("vera_instability", inst),
        ("annotator_disagreement", amb),
        ("oracle_dL", dL),
        ("random", None),
    ):
        sig = np.random.default_rng(cfg["seed"]).random(len(inst)) if sig is None else sig
        out["routing"][name] = {}
        for budget in cfg["budgets"]:
            b = max(1, int(round(budget * len(inst))))
            order = np.argsort(-np.asarray(sig, dtype=float))[:b]
            sel = np.zeros(len(inst), dtype=bool)
            sel[order] = True
            g = float(dL[order].sum() / b)
            out["routing"][name][f"b{int(budget*100)}"] = {
                "slots": int(b),
                "gain_per_slot": g,
                "mean_dL_selected": float(dL[order].mean()),
                "wasted_slots_share": float((dL[order] <= 0).mean()),
                "captured_positive_share": float(np.clip(dL[order], 0, None).sum() / max(total_pos, 1e-9)),
                "group_mix": {k: float(v[order].mean()) for k, v in groups.items()},
            }

    args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("n", "length_confound")}, indent=2))
    print("\npositive-value share by group:")
    for k, v in out["positive_value_share_by_group"].items():
        print(f"  {k:20s} n={v['items']:5d} ({v['share_items']:.1%})  pos_dL={v['positive_dL_sum']:8.1f}"
              f"  share_of_all_positive={v['share_of_all_positive_dL']:.1%}")
    print("\nrouting @10%:")
    for name in out["routing"]:
        r10 = out["routing"][name]["b10"]
        mix = " ".join(f"{k.split('_')[0][0]}{k.split('_')[2][0]}={v:.2f}" for k, v in r10["group_mix"].items())
        print(f"  {name:18s} gain/slot={r10['gain_per_slot']:+.3f} wasted={r10['wasted_slots_share']:.1%}"
              f" captured={r10['captured_positive_share']:.1%}  [{mix}]")
    print(f"\n[done] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
