#!/usr/bin/env python3
"""d3_multiseed_cc.py — the Civil Comments leg of review-2 D-3 (v): the deployable estimator run
end-to-end on each of the three seed-replication ensembles of Appendix E (seeds 42/43/44).

The seed-replication artefacts (`numbers/seeds/seed{42,43,44}/member_*.json`) hold, for every member
and split, the deterministic probabilities plus the primary's MC-dropout variance, so the whole Stage B
pipeline (U from the seed's XLM-R, D from the seed's three members, estimator fitted on dev, paired
bootstrap on test) can be re-run per seed with no GPU. Seed 44's XLM-R is the degenerate fit reported in
Appendix E, so the seed-level spread includes a failed member by construction.

Every convention is `cc_estimator.py`'s (200-each tolerance: identical formulas, same cost matrix,
reference key entropy, 4000-resample paired bootstrap, MDE = 2.8 sd).

  python scripts/d3_multiseed_cc.py --out numbers/D3_MULTISEED_CC.json --bootstrap-iters 4000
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

from vera import metrics as mt  # noqa: E402
from vera import review_cc as rcc  # noqa: E402
from vera.model import margin as _margin, normalised_entropy as _nent  # noqa: E402

SEEDS = (42, 43, 44)
MEMBERS = ("xlm-roberta-base", "roberta-base", "deberta-v3-base")
U_FEATURES = ["entropy", "margin", "p_max", "prob_normal", "prob_toxic", "mc_var_total"]
D_FEATURES = ["ens_js_mean", "ens_js_max", "ens_vote_entropy", "ens_agree_primary",
              "ens_prob_toxic_std", "ens_mean_pmax"]
EPS = 1e-12


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, None); p = p / p.sum(-1, keepdims=True)
    q = np.clip(np.asarray(q, float), EPS, None); q = q / q.sum(-1, keepdims=True)
    m = 0.5 * (p + q)
    kl = lambda a, b: (a * np.log2(a / b)).sum(-1)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def load_seed(seed: int) -> dict:
    base = ROOT / "numbers" / "seeds" / f"seed{seed}"
    out = {}
    for split in ("dev", "test"):
        blobs = {m: json.loads((base / f"member_{m}.json").read_text()) for m in MEMBERS}
        ids = blobs[MEMBERS[0]][split]["post_ids"]
        for m in MEMBERS:
            if blobs[m][split]["post_ids"] != ids:
                raise SystemExit(f"seed{seed} {m} {split}: item order mismatch")
        tox = np.array(blobs[MEMBERS[0]][split]["tox_frac"], dtype=float)
        probs = {m: np.array(blobs[m][split]["probs"], dtype=float) for m in MEMBERS}
        primary = blobs["xlm-roberta-base"][split]
        p_primary = probs["xlm-roberta-base"]
        mc_var = np.array(primary["mc_var"], dtype=float)
        mc_total = mc_var.sum(1) if mc_var.ndim == 2 else mc_var
        names = list(MEMBERS)
        p_all = {m: probs[m] for m in MEMBERS}
        pair_js = np.array([js_divergence(p_all[a], p_all[b])
                            for i, a in enumerate(names) for b in names[i + 1:]])
        votes = np.stack([p_all[k].argmax(1) for k in names], axis=1)
        vc = np.stack([(votes == c).sum(1) for c in range(2)], axis=1).astype(float)
        vp = vc / vc.sum(1, keepdims=True)
        vote_ent = -(np.clip(vp, EPS, None) * np.log(np.clip(vp, EPS, None))).sum(1) / np.log(2)
        pred = p_primary.argmax(1)
        U = np.column_stack([
            np.array([r for r in primary["entropy_norm"]], dtype=float),
            np.array([r for r in primary["margin"]], dtype=float),
            p_primary.max(1), p_primary[:, 0], p_primary[:, 1], mc_total,
        ])
        D = np.column_stack([
            pair_js.mean(0), pair_js.max(0), vote_ent,
            (votes == pred[:, None]).mean(1),
            np.stack([p_all[k][:, 1] for k in names], axis=1).std(1),
            np.stack([p_all[k].max(1) for k in names], axis=1).mean(1),
        ])
        out[split] = {"ids": ids, "tox": tox, "pred": pred, "p_primary": p_primary, "probs": probs,
                      "U": U, "D": D, "UD": np.column_stack([U, D]),
                      "entropy": np.array(primary["entropy_norm"], dtype=float)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "D3_MULTISEED_CC.json"))
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--bootstrap-iters", type=int, default=4000)
    args = ap.parse_args()
    global SEEDS
    SEEDS = tuple(int(x) for x in args.seeds.split(",") if x.strip())

    cfg = json.loads((ROOT / "configs" / "step1_cc.json").read_text())
    cost = rcc.cost_matrix_cc(cfg)
    report = {"stage": "review2-D3-multiseed-cc", "seeds": list(SEEDS), "budgets": ["0.05", "0.1", "0.2"],
              "per_seed": {}, "summary": {}}
    rows10 = []
    for seed in SEEDS:
        d = load_seed(seed)
        y_dev = rcc.review_value_cc(d["dev"]["p_primary"], d["dev"]["tox"], cost=cost)["dL"]
        y_test = rcc.review_value_cc(d["test"]["p_primary"], d["test"]["tox"], cost=cost)["dL"]
        reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                            l2_regularization=1.0, random_state=seed)
        reg.fit(d["dev"]["UD"], y_dev)
        v = reg.predict(d["test"]["UD"])
        ceil = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                             l2_regularization=1.0, random_state=seed)
        ceil.fit(np.column_stack([d["dev"]["UD"], d["dev"]["tox"]]), y_dev)
        vc = ceil.predict(np.column_stack([d["test"]["UD"], d["test"]["tox"]]))
        sig = {"entropy": d["test"]["entropy"], "V_reg": v, "ceiling_udf": vc}
        block = {"mean_dL": float(y_test.mean()), "share_neg": float((y_test < 0).mean()),
                 "member_metrics": {m: {k: json.loads((ROOT / "numbers" / "seeds" / f"seed{seed}" /
                                                       f"member_{m}.json").read_text())["metrics"]["test_"][k]
                                        for k in ("f1_toxic", "fpr")} for m in MEMBERS},
                 "budgets": {}}
        for b in ("0.05", "0.1", "0.2"):
            res = mt.bootstrap_gain(y_test, sig, budget_frac=float(b), iters=args.bootstrap_iters, seed=seed)
            oracle = float(np.sort(y_test)[::-1][: mt.budget_items(len(y_test), float(b))].mean())
            eg = res["entropy"]["gain"]
            for k in ("V_reg", "ceiling_udf"):
                res[k]["headroom_closed_vs_entropy"] = (
                    float((res[k]["gain"] - eg) / (oracle - eg)) if abs(oracle - eg) > 1e-9 else float("nan"))
            res["oracle"] = {"gain": oracle}
            block["budgets"][b] = res
        report["per_seed"][str(seed)] = block
        r10 = block["budgets"]["0.1"]
        rows10.append((r10["V_reg"]["diff_vs_ref"], r10["V_reg"]["diff_ci_low"], r10["V_reg"]["diff_ci_high"]))
        print(f"[seed {seed}] V_reg@10 {r10['V_reg']['gain']:+.3f} Δ {r10['V_reg']['diff_vs_ref']:+.3f} "
              f"[{r10['V_reg']['diff_ci_low']:+.3f}, {r10['V_reg']['diff_ci_high']:+.3f}] "
              f"head {r10['V_reg']['headroom_closed_vs_entropy']:+.3f} | ceiling {r10['ceiling_udf']['gain']:+.3f}",
              flush=True)
    deltas = [float(x[0]) for x in rows10]
    report["summary"] = {"delta_at_10pct": deltas, "mean": float(np.mean(deltas)),
                         "sd": float(np.std(deltas, ddof=1)), "min": float(np.min(deltas)),
                         "max": float(np.max(deltas))}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}  delta@10 mean {np.mean(deltas):+.3f} sd {np.std(deltas, ddof=1):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
