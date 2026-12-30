#!/usr/bin/env python3
"""m8_rethreshold_baselines.py — reviewer-2026-12-30 (7.6/10), priority 3: the five-seed comparison
of V_reg(U+D), L2D and the ensemble plug-in on the COST-AWARE RE-THRESHOLDED decision.

Table 11 compares the review selectors on the decisions the policies produce, and Table 6 /
Appendix T.3 compare them on the argmax decision. This script answers the question those two
tables leave open: after the decision is moved to the dev-optimal cost threshold (binary corpora
and GHC) or to the expected-loss rule on the temperature-calibrated three-class distribution
(HateXplain), how do the three reviewer signals stand against entropy, per seed 42-46?

For each corpus and seed it rebuilds from that seed's own artefacts (the loaders of
`m6_baseline_seeds.py`):
  * the decision `d` under the cost-aware threshold selected on the seed's dev split,
  * loss_model, loss_review and the signed slot value dL under that decision,
  * V_reg(U+D): HistGB on dev dL (random_state = seed),
  * L2D: two loss regressors per fitting seed 42/43/44, difference averaged,
  * the annotation-free ensemble plug-in on the member-mean probability under the same decision,
  * entropy (unchanged);
then writes per (corpus, seed, budget) the gain per slot, total harm after review, the difference
against entropy, and a five-seed summary with pairwise spreads against V_reg.

Run on ubuntu-2:
  python scripts/m8_rethreshold_baselines.py --out numbers/M8_RETHRESHOLD.json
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

import d3_baselines as d3  # noqa: E402
import multiseed_corpus as ms  # noqa: E402
from vera import metrics as mt  # noqa: E402
from vera import review_cc as rcc  # noqa: E402

SEEDS = (42, 43, 44, 45, 46)
BUDGETS = ("0.05", "0.1", "0.2")
L2D_SEEDS = (42, 43, 44)
EPS = 1e-12


def _hgb(seed):
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                         l2_regularization=1.0, random_state=seed)


def _xm(rows, names):
    return np.column_stack([np.asarray([float(r[n]) for r in rows], dtype=float) for n in names])


def _pbar(probs):
    return np.mean(probs, axis=0)


def dev_optimal_threshold(p_dev: np.ndarray, f_dev: np.ndarray, cost: np.ndarray):
    """Threshold on raw p chosen on dev to minimise mean L_model(d_t; p_ann).

    Same grid and criterion as m2_decision_policy.py and c5_ghc_analysis_v2.dev_optimal_threshold.
    """
    cfn, cfp = float(cost[0, 1]), float(cost[1, 0])
    grid = np.unique(np.quantile(p_dev, np.linspace(0.5, 0.999, 200)))
    harms = np.array([float(np.where((p_dev >= t).astype(int) == 0, cfn * f_dev,
                                     cfp * (1.0 - f_dev)).mean()) for t in grid])
    i = int(np.argmin(harms))
    t = float(grid[i])
    return t, {"raw_threshold": t, "grid_size": int(len(grid)), "dev_harm_at_t": float(harms[i]),
               "dev_harm_at_0.5": float(np.where((p_dev >= 0.5).astype(int) == 0, cfn * f_dev,
                                                 cfp * (1.0 - f_dev)).mean()),
               "criterion": "argmin over 200 dev quantiles in [0.5, 0.999] of mean L_model(d_t; p_ann)"}


def temp_k(P: np.ndarray, T: float) -> np.ndarray:
    z = np.log(np.clip(P, EPS, 1.0)) / T
    z -= z.max(axis=1, keepdims=True)
    return np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)


def load_corpus(name: str, seed: int):
    """Same loaders as m6_baseline_seeds.load_corpus, but the target is left to the threshold."""
    cfg1 = json.loads((ROOT / "configs" / "step1_cc.json").read_text())
    cost = rcc.cost_matrix_cc(cfg1)
    if name == "cc":
        import d3_multiseed_cc as dcc
        d = dcc.load_seed(seed)
        out = {}
        for sp in ("dev", "test"):
            x = d[sp]
            out[sp] = {"X": x["UD"], "f": x["tox"], "p_primary": x["p_primary"],
                       "p_bar": _pbar([x["probs"][m] for m in dcc.MEMBERS]),
                       "entropy": x["entropy"], "pred_argmax": x["pred"], "cost": cost}
        return out["dev"], out["test"], 2
    if name in ("detox", "mhs"):
        blocks = ms.load_member_blocks(name, seed)
        outdir = ms.msdir(name, seed)
        out = {}
        for sp in ("dev", "test"):
            blob = json.loads((outdir / f"features_{sp}.json").read_text())
            rows = blob["items"]
            ids = [str(r["rev_id"]) for r in rows]
            for m in ("xlm-roberta-base", "roberta-base", "deberta-v3-base"):
                if [str(i) for i in blocks[m][sp]["ids"]] != ids:
                    raise SystemExit(f"{name} seed{seed} {sp}: member {m} ids misaligned")
            probs = [np.asarray(blocks[m][sp]["probs"], dtype=float) for m in
                     ("xlm-roberta-base", "roberta-base", "deberta-v3-base")]
            out[sp] = {"X": _xm(rows, ms.U_BIN + ms.D_BIN),
                       "f": np.asarray([r["f"] for r in rows], dtype=float),
                       "p_primary": probs[0], "p_bar": _pbar(probs),
                       "entropy": np.asarray([r["entropy"] for r in rows], dtype=float),
                       "pred_argmax": np.asarray([r["pred"] for r in rows], dtype=int), "cost": cost}
        return out["dev"], out["test"], 2
    if name == "hx":
        from vera import review as rv
        cfgk = json.loads((ROOT / "configs" / "killtest.json").read_text())
        cost = rv.cost_matrix(cfgk)
        blocks = ms.load_member_blocks("hx", seed)
        outdir = ms.msdir("hx", seed)
        out = {}
        for sp in ("dev", "test"):
            blob = json.loads((outdir / f"features_{sp}.json").read_text())
            rows = blob["items"]
            ids = [str(r["post_id"]) for r in rows]
            for m in ("xlm-roberta-base", "roberta-base", "deberta-v3-base"):
                if [str(i) for i in blocks[m][sp]["ids"]] != ids:
                    raise SystemExit(f"hx seed{seed} {sp}: member {m} ids misaligned")
            P = np.asarray([[r["prob_normal"], r["prob_offensive"], r["prob_hatespeech"]] for r in rows],
                           dtype=float)
            mems = [np.asarray(blocks[m][sp]["probs"], dtype=float) for m in
                    ("roberta-base", "deberta-v3-base")]
            p_ann = np.asarray([r["p_ann"] for r in rows], dtype=float)
            out[sp] = {"X": _xm(rows, ms.U_HX + ms.D_HX), "p_ann": p_ann,
                       "f": 1.0 - p_ann[:, 0], "p_primary": P, "p_bar": _pbar([P] + mems),
                       "entropy": np.asarray([r["entropy"] for r in rows], dtype=float),
                       "pred_argmax": np.asarray([int(r["pred"]) for r in rows], dtype=int),
                       "cost": cost}
        return out["dev"], out["test"], 3
    if name == "ghc":
        import c5_ghc_analysis_v2 as c5
        cfg = json.loads(c5.CFG.read_text())
        cost = rcc.cost_matrix_cc(cfg)
        if seed == 42:
            arts = c5.load_members()
        else:
            base = ROOT / "results" / "ghc_harmonized_v2" / f"seed{seed}"
            arts = {short: json.loads((base / f"member_{short}.json").read_text())
                    for short in c5.ALL_SHORTS}
        out = {}
        for sp in ("dev", "test"):
            rows, _ = c5.build_features(c5.load_items(sp), arts, sp)
            P = np.column_stack([1.0 - np.asarray([r["prob_toxic"] for r in rows], dtype=float),
                                 np.asarray([r["prob_toxic"] for r in rows], dtype=float)])
            p_bar = _pbar([np.column_stack([1.0 - np.asarray(arts[s][sp]["p"], dtype=float),
                                            np.asarray(arts[s][sp]["p"], dtype=float)])
                           for s in c5.ALL_SHORTS])
            out[sp] = {"X": c5.matrix(rows, c5.U_FEATURES + c5.D_FEATURES),
                       "f": np.asarray([r["f"] for r in rows], dtype=float),
                       "p_primary": P, "p_bar": p_bar,
                       "entropy": np.asarray([r["entropy"] for r in rows], dtype=float),
                       "pred_argmax": (np.asarray([r["prob_toxic"] for r in rows], dtype=float) >= 0.5).astype(int),
                       "cost": cost}
        return out["dev"], out["test"], 2
    raise ValueError(name)


def build_targets(dev, test, kind):
    """Decisions at the cost-aware threshold and the signed slot value dL under that decision."""
    cost = test["cost"]
    meta = {}
    if kind == 2:
        t_star, tinfo = dev_optimal_threshold(dev["p_primary"][:, 1], dev["f"], cost)
        cfn, cfp = float(cost[0, 1]), float(cost[1, 0])
        d_dev = (dev["p_primary"][:, 1] >= t_star).astype(int)
        d_te = (test["p_primary"][:, 1] >= t_star).astype(int)
        for sp in (dev, test):
            d = d_dev if sp is dev else d_te
            sp["loss_model"] = np.where(d == 0, cfn * sp["f"], cfp * (1.0 - sp["f"]))
            sp["loss_review"] = (cfn + cfp) * sp["f"] * (1.0 - sp["f"])
            sp["y"] = sp["loss_model"] - sp["loss_review"]
            sp["pred"] = d
        meta["threshold"] = dict(tinfo, rule="dev-optimal cost threshold on raw probability")
    else:
        maj_dev = np.argmax(dev["p_ann"] + 1e-9 * np.arange(3), axis=1)
        T = d3.fit_temperature_kclass(dev["p_primary"], maj_dev)
        for sp in (dev, test):
            cal = temp_k(sp["p_primary"], T)
            d = np.argmin(cal @ cost.T, axis=1).astype(int)
            sp["loss_model"] = (sp["p_ann"] @ cost.T)[np.arange(len(d)), d]
            sp["loss_review"] = np.einsum("ni,ij,nj->n", sp["p_ann"], cost, sp["p_ann"])
            sp["y"] = sp["loss_model"] - sp["loss_review"]
            sp["pred"] = d
            sp["cal"] = cal
        meta["threshold"] = {"temperature": float(T),
                             "rule": "expected-loss rule on the temperature-calibrated 3-class distribution"}
    # no-review harm under the recorded argmax decision, for the reference column
    for sp in (dev, test):
        if kind == 2:
            cfn, cfp = float(cost[0, 1]), float(cost[1, 0])
            sp["loss_model_argmax"] = np.where(sp["pred_argmax"] == 0, cfn * sp["f"],
                                               cfp * (1.0 - sp["f"]))
        else:
            sp["loss_model_argmax"] = (sp["p_ann"] @ cost.T)[np.arange(len(sp["pred_argmax"])),
                                                              sp["pred_argmax"]]
    return meta


def signals(dev, test, seed, kind):
    Xd, Xt = dev["X"], test["X"]
    v = _hgb(seed).fit(Xd, dev["y"]).predict(Xt)
    l2d = []
    for ls in L2D_SEEDS:
        g0 = _hgb(ls).fit(Xd, dev["loss_model"])
        g1 = _hgb(ls).fit(Xd, dev["loss_review"])
        l2d.append(g0.predict(Xt) - g1.predict(Xt))
    l2d = np.mean(l2d, axis=0)
    cost = test["cost"]
    if kind == 2:
        cfn, cfp = float(cost[0, 1]), float(cost[1, 0])
        fstar = cfp / (cfn + cfp)
        p = test["p_bar"][:, 1]
        plugin = np.where(test["pred"] == 0, p * (cfn + cfp) * (p - fstar),
                          (1.0 - p) * (cfn + cfp) * (fstar - p))
    else:
        plugin = d3.plugin_delta(test["p_bar"], test["pred"], cost)
    return {"entropy": test["entropy"], "V_reg_ud": v, "l2d_ud": l2d, "plugin_ens": plugin}


def run(name: str) -> dict:
    per_seed = {}
    for seed in SEEDS:
        dev, test, kind = load_corpus(name, seed)
        meta = build_targets(dev, test, kind)
        sig = signals(dev, test, seed, kind)
        y, lm = test["y"], test["loss_model"]
        n = len(y)
        base = float(lm.mean())
        if kind == 2:
            dec = {"pred_pos_rate": float(test["pred"].mean()),
                   "pred_pos_rate_argmax": float(test["pred_argmax"].mean())}
        else:
            dec = {"decision_class_share": [float((test["pred"] == c).mean()) for c in range(3)],
                   "decision_class_share_argmax": [float((test["pred_argmax"] == c).mean())
                                                   for c in range(3)]}
        blk = {"n": int(n), "mean_dL": float(y.mean()), "share_dL_negative": float((y < 0).mean()),
               "base_harm_no_review": base,
               "argmax_no_review_harm": float(test["loss_model_argmax"].mean()),
               **dec, "threshold": meta["threshold"], "budgets": {}}
        for b in BUDGETS:
            k = mt.budget_items(n, float(b))
            ent = float(y[np.argsort(-sig["entropy"], kind="stable")[:k]].mean())
            e = {"entropy": {"gain": ent, "total_harm": base - k / n * ent}}
            for sn in ("V_reg_ud", "l2d_ud", "plugin_ens"):
                g = float(y[np.argsort(-sig[sn], kind="stable")[:k]].mean())
                e[sn] = {"gain": g, "total_harm": base - k / n * g, "diff_vs_entropy": g - ent}
            e["oracle"] = {"gain": float(np.sort(y)[::-1][:k].mean())}
            blk["budgets"][b] = e
        per_seed[str(seed)] = blk
        e10 = blk["budgets"]["0.1"]
        print(f"[{name} seed {seed}] harm {blk['argmax_no_review_harm']:.3f}->{base:.3f} | b=0.1 "
              f"V_reg {e10['V_reg_ud']['gain']:+.3f} L2D {e10['l2d_ud']['gain']:+.3f} "
              f"plug {e10['plugin_ens']['gain']:+.3f} entropy {e10['entropy']['gain']:+.3f}", flush=True)
    summary = {}
    for b in BUDGETS:
        summary[b] = {}
        for sn in ("entropy", "V_reg_ud", "l2d_ud", "plugin_ens", "oracle"):
            vals = [per_seed[str(s)]["budgets"][b][sn]["gain"] for s in SEEDS]
            dlt = [per_seed[str(s)]["budgets"][b][sn].get("diff_vs_entropy") for s in SEEDS]
            abs_h = [per_seed[str(s)]["budgets"][b][sn]["total_harm"] for s in SEEDS
                     if sn != "oracle"]
            summary[b][sn] = {"gain_mean": float(np.mean(vals)), "gain_sd": float(np.std(vals, ddof=1)),
                              "n_positive_vs_entropy": int(sum(1 for x in dlt if x is not None and x > 0)),
                              "diff_vs_entropy_mean": float(np.mean(dlt)) if all(x is not None for x in dlt) else None,
                              "total_harm_mean": float(np.mean(abs_h)) if abs_h else None,
                              "total_harm_sd": float(np.std(abs_h, ddof=1)) if abs_h else None}
        # pairwise spreads against V_reg(U+D), per seed
        pw = {}
        for sn in ("l2d_ud", "plugin_ens"):
            d = [per_seed[str(s)]["budgets"][b][sn]["gain"]
                 - per_seed[str(s)]["budgets"][b]["V_reg_ud"]["gain"] for s in SEEDS]
            pw[sn] = {"minus_V_reg_ud_mean": float(np.mean(d)),
                      "minus_V_reg_ud_sd": float(np.std(d, ddof=1)),
                      "n_sn_ahead_of_V_reg": int(sum(1 for x in d if x > 0))}
        summary[b]["spread_vs_V_reg_ud"] = pw
    ah = [per_seed[str(s)]["argmax_no_review_harm"] for s in SEEDS]
    rh = [per_seed[str(s)]["base_harm_no_review"] for s in SEEDS]
    summary["no_review"] = {
        "argmax_harm_mean": float(np.mean(ah)), "argmax_harm_sd": float(np.std(ah, ddof=1)),
        "rethreshold_harm_mean": float(np.mean(rh)), "rethreshold_harm_sd": float(np.std(rh, ddof=1)),
        "threshold_reduction_mean": float(np.mean(np.subtract(ah, rh))),
    }
    return {"seeds": list(SEEDS), "per_seed": per_seed, "summary": summary}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "M8_RETHRESHOLD.json"))
    ap.add_argument("--corpora", default="cc,detox,mhs,hx,ghc")
    ap.add_argument("--seeds", default="42,43,44,45,46")
    args = ap.parse_args()
    global SEEDS
    SEEDS = tuple(int(x) for x in args.seeds.split(",") if x.strip())
    rep = {"stage": "reviewer-2026-12-30-priority3-rethreshold-baselines", "corpora": {}}
    for name in [c.strip() for c in args.corpora.split(",") if c.strip()]:
        print(f"[{name}] start", flush=True)
        rep["corpora"][name] = run(name)
        print(f"[{name}] done", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
