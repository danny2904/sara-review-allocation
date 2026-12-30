#!/usr/bin/env python3
"""group_composition_hx.py — REV-31: who the reviewed set is made of.

The panel asked for a group-composition audit of the reviewed set for the entropy-ranked and the
estimator-ranked 10% budgets. What the releases expose decides how much can be done:

  HateXplain: every annotator entry carries a target group list (raw splits, target != "None"); the
      union over the three annotators is the item's target set. Audited here.
  Civil Comments: the streamed google/civil_comments release used by cc_prepare.py carries no identity
      columns, so n_identity is 0 for every item on every split and no group audit is possible from
      the data of this study. Checked and recorded here, not worked around.

On HateXplain, for the test split at the 10% budget, the reviewed set is taken three ways —
entropy, the pre-registered regressor on U+D (fit on dev), and the oracle (top-10% by ΔL) — and its
composition is reported beside the base split: share of items with any target group, per-group share
(a group is counted once per item even when several annotators named it), and the total-variation
distance of the reviewed-set group profile from the base profile.

  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -u scripts/group_composition_hx.py \
      --out numbers/GROUP_COMPOSITION.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import d3_baselines as d3  # noqa: E402
from vera import metrics as mt  # noqa: E402

HX_RAW = Path("/home/ubuntu/datasets/raw/hatexplain/splits")
MAIN_GROUPS = ("African", "Other", "Women", "Islam", "Homosexual", "Jewish", "Arab",
               "Caucasian", "Refugee", "Men", "Asian", "Hispanic")


def target_sets(split: str) -> dict[str, set[str]]:
    out = {}
    with (HX_RAW / f"{split}.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            ts = set()
            for a in r.get("annotators") or []:
                for t in (a.get("target") or []):
                    if t and t != "None":
                        ts.add(t)
            out[str(r["post_id"])] = ts
    return out


def composition(ids: np.ndarray, groups: list[set[str]], base_share: dict[str, float]) -> dict:
    sel = [groups[i] for i in ids]
    cnt = Counter(g for ts in sel for g in ts)
    n = len(sel)
    per = {g: cnt.get(g, 0) / n for g in MAIN_GROUPS}
    tv = 0.5 * sum(abs(per.get(g, 0.0) - base_share.get(g, 0.0)) for g in MAIN_GROUPS)
    return {
        "n": int(n),
        "share_any_target": float(np.mean([bool(ts) for ts in sel])) if n else float("nan"),
        "mean_targets_per_item": float(np.mean([len(ts) for ts in sel])) if n else float("nan"),
        "group_share": per,
        "tv_distance_from_base": float(tv),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "GROUP_COMPOSITION.json"))
    ap.add_argument("--budget", type=float, default=0.1)
    args = ap.parse_args()
    out = {"stage": "review2-REV31-group-composition", "budget": str(args.budget), "corpora": {}}

    # ---- Civil Comments: the streamed release carries no identity column
    cc_test = ROOT / "data" / "cc" / "test.jsonl"
    cc_dev = ROOT / "data" / "cc" / "dev.jsonl"
    if cc_test.exists():
        n = 0
        nonzero = 0
        for path in (cc_dev, cc_test):
            if not path.exists():
                continue
            for line in path.open(encoding="utf-8"):
                r = json.loads(line)
                n += 1
                nonzero += int(r.get("n_identity", 0) > 0)
        out["corpora"]["cc"] = {
            "available": False,
            "n_checked": n,
            "n_items_with_identity": nonzero,
            "reason": "n_identity is 0 on every item of every split: the streamed "
                      "google/civil_comments release exposes no identity columns, so no group attribute "
                      "exists for the Civil Comments sample used here",
        }

    # ---- HateXplain: audit on the target groups of the raw annotators
    splits = d3.load_hx()
    dev, test = splits["dev"], splits["test"]
    gm = target_sets("test")
    groups = [gm[str(r["post_id"])] for r in test["rows"]]
    reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                        l2_regularization=1.0, random_state=42)
    reg.fit(dev["X"]["UD"], dev["y"])
    v = reg.predict(test["X"]["UD"])
    ent = np.array([r["entropy"] for r in test["rows"]], float)
    y = test["y"]
    k = mt.budget_items(len(y), args.budget)
    base_cnt = Counter(g for ts in groups for g in ts)
    base_share = {g: base_cnt.get(g, 0) / len(groups) for g in MAIN_GROUPS}
    sets = {
        "base": np.arange(len(y)),
        "entropy": np.argsort(-ent, kind="stable")[:k],
        "V_reg_ud": np.argsort(-v, kind="stable")[:k],
        "oracle": np.argsort(-y, kind="stable")[:k],
    }
    out["corpora"]["hx"] = {
        "available": True,
        "k": int(k),
        "n_test": int(len(y)),
        "base": {"share_any_target": float(np.mean([bool(ts) for ts in groups])),
                 "mean_targets_per_item": float(np.mean([len(ts) for ts in groups])),
                 "group_share": base_share},
        "sets": {name: composition(ids, groups, base_share) for name, ids in sets.items()},
        "group_counts_base": dict(base_cnt.most_common()),
    }
    print(f"[hx] k={k}  entropy any_target {out['corpora']['hx']['sets']['entropy']['share_any_target']:.3f} "
          f"V_reg_ud {out['corpora']['hx']['sets']['V_reg_ud']['share_any_target']:.3f} "
          f"base {out['corpora']['hx']['base']['share_any_target']:.3f}", flush=True)
    for g in MAIN_GROUPS:
        e = out["corpora"]["hx"]["sets"]["entropy"]["group_share"][g]
        vv = out["corpora"]["hx"]["sets"]["V_reg_ud"]["group_share"][g]
        print(f"  {g:12s} base {base_share[g]:.3f}  entropy {e:.3f}  V_reg {vv:.3f}", flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
