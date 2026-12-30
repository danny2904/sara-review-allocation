#!/usr/bin/env python3
"""d3_ceiling_consensus.py — the annotation-informed ceiling (U+D, f) on the CONSENSUS reviewer target.

Table 6 (reviewer-model sensitivity) prints the ceiling row beside the deployable tier for two reviewer
models: one annotator draw (pluralistic) and the annotation consensus. The ceiling is defined once, with
inputs (U, D, f); the pluralistic version is `d3_baselines.py`'s `ceiling_udf`; this script produces the
consensus version so the two reviewer rows of Table 6 use the same definition.

  python scripts/d3_ceiling_consensus.py --out numbers/D3_CEILING_CONSENSUS.json --bootstrap-iters 4000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import d3_baselines as D  # noqa: E402
from vera import metrics as mt  # noqa: E402


def dl_consensus_binary(f: np.ndarray, pred: np.ndarray, cost: np.ndarray, loss_model: np.ndarray) -> np.ndarray:
    maj = (f >= 0.5).astype(int)
    L_rev = np.where(maj == 0, cost[0, 1] * f, cost[1, 0] * (1.0 - f))
    return loss_model - L_rev


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "D3_CEILING_CONSENSUS.json"))
    ap.add_argument("--bootstrap-iters", type=int, default=4000)
    args = ap.parse_args()
    out = {"stage": "review2-D3-ceiling-consensus", "budget": "0.1", "corpora": {}}
    for name in ("cc", "hx", "detox", "mhs"):
        splits = D.load_hx() if name == "hx" else D.load_binary(name)
        dev, test = splits["dev"], splits["test"]
        if test["probs"].shape[1] == 2:
            y_dev = dl_consensus_binary(dev["f"], dev["pred"], dev["cost"], dev["loss_model"])
            y_test = dl_consensus_binary(test["f"], test["pred"], test["cost"], test["loss_model"])
        else:
            import hx_ceiling as hc  # noqa: E402
            from vera import review as rv  # noqa: E402
            cfg = D._read(ROOT / "configs" / "killtest.json")
            cost = rv.cost_matrix(cfg)
            y_dev = None
            both = {}
            for split, dst in (("dev", "dev"), ("test", "test")):
                d = hc.load_split(split)
                both[dst] = rv.review_value(d["probs"], d["annotators"], cost, draws=0, seed=42)["dL_consensus"]
            y_dev, y_test = both["dev"], both["test"]
        reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                            l2_regularization=1.0, random_state=42)
        Xd = np.column_stack([dev["X"]["UD"], dev["f"]])
        Xt = np.column_stack([test["X"]["UD"], test["f"]])
        reg.fit(Xd, y_dev)
        pred = reg.predict(Xt)
        ent = np.array([r["entropy"] for r in test["rows"]], dtype=float)
        res = mt.bootstrap_gain(y_test, {"entropy": ent, "ceiling_udf_cons": pred},
                                budget_frac=0.1, iters=args.bootstrap_iters, seed=42)
        oracle = float(np.sort(y_test)[::-1][: mt.budget_items(len(y_test), 0.1)].mean())
        eg = res["entropy"]["gain"]
        res["ceiling_udf_cons"]["headroom_closed_vs_entropy"] = (
            float((res["ceiling_udf_cons"]["gain"] - eg) / (oracle - eg)) if abs(oracle - eg) > 1e-9 else float("nan"))
        res["oracle"] = {"gain": oracle}
        out["corpora"][name] = {"mean_dL_consensus": float(y_test.mean()), "res": res}
        print(f"[{name}] consensus: entropy {eg:+.3f} ceiling(U+D,f) {res['ceiling_udf_cons']['gain']:+.3f} "
              f"Δ {res['ceiling_udf_cons']['diff_vs_ref']:+.3f} head {res['ceiling_udf_cons']['headroom_closed_vs_entropy']:+.3f}",
              flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
