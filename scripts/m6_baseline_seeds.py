#!/usr/bin/env python3
"""m6_baseline_seeds.py — reviewer-2026-12-30 A-3/D-2: five-seed re-computation of the L2D and
plug-in ensemble baselines beside V_reg(U+D), per corpus, with absolute harm as well as the
difference against entropy.

For each corpus (cc, detox, mhs, hx, ghc) and seed 42..46 it rebuilds from that seed's own
test/dev artefacts:
  * primary decision and annotation-fraction target dL (per-seed protocol of the corpus),
  * V_reg(U+D) fitted on the seed's dev split (HistGB, random_state = seed),
  * L2D (two loss regressors per member, averaged over fitting seeds 42/43/44),
  * the annotation-free ensemble plug-in (closed form on the member-mean probability),
  * entropy (baseline);
then writes, per (corpus, seed, budget): gain, absolute harm after review, and Δ vs entropy for
each signal, plus a per-corpus five-seed summary.

  python scripts/m6_baseline_seeds.py --out numbers/M6_BASELINE_SEEDS.json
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


def _hgb(seed):
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                         l2_regularization=1.0, random_state=seed)


def _xm(rows, names):
    return np.column_stack([np.asarray([float(r[n]) for r in rows], dtype=float) for n in names])


def _pbar(probs):
    return np.mean(probs, axis=0)


def load_corpus(name: str, seed: int):
    cfg1 = json.loads((ROOT / "configs" / "step1_cc.json").read_text())
    cost = rcc.cost_matrix_cc(cfg1)
    if name == "cc":
        import d3_multiseed_cc as dcc
        d = dcc.load_seed(seed)
        out = {}
        for sp in ("dev", "test"):
            x = d[sp]
            p_primary = x["p_primary"]
            rv = rcc.review_value_cc(p_primary, x["tox"], cost=cost)
            p_bar = _pbar([x["probs"][m] for m in dcc.MEMBERS])
            out[sp] = {"X": x["UD"], "y": rv["dL"], "loss_model": rv["loss_model"],
                       "loss_review": rv["loss_review"], "pred": x["pred"], "p_primary": p_primary,
                       "p_bar": p_bar, "entropy": x["entropy"], "cost": cost}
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
            p_primary = probs[0]
            p_bar = _pbar(probs)
            f = np.asarray([r["f"] for r in rows], dtype=float)
            pred = np.asarray([r["pred"] for r in rows], dtype=int)
            rv = rcc.review_value_cc(p_primary, f, cost=cost)
            out[sp] = {"X": _xm(rows, ms.U_BIN + ms.D_BIN), "y": rv["dL"],
                       "loss_model": rv["loss_model"], "loss_review": rv["loss_review"],
                       "pred": pred, "p_primary": p_primary, "p_bar": p_bar,
                       "entropy": np.asarray([r["entropy"] for r in rows], dtype=float), "cost": cost}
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
            p_bar = _pbar([P] + mems)
            p_ann = np.asarray([r["p_ann"] for r in rows], dtype=float)
            pred = np.asarray([int(r["pred"]) for r in rows], dtype=int)
            loss_model = (np.stack([cost[p] for p in pred]) * p_ann).sum(1)
            loss_review = np.einsum("ni,ij,nj->n", p_ann, cost, p_ann)
            out[sp] = {"X": _xm(rows, ms.U_HX + ms.D_HX), "y": loss_model - loss_review,
                       "loss_model": loss_model, "loss_review": loss_review, "pred": pred,
                       "p_primary": P, "p_bar": p_bar,
                       "entropy": np.asarray([r["entropy"] for r in rows], dtype=float), "cost": cost}
        return out["dev"], out["test"], 3
    if name == "ghc":
        import c5_ghc_analysis_v2 as c5
        from vera.review_cc import cost_matrix_cc
        cfg = json.loads(c5.CFG.read_text())
        cost = cost_matrix_cc(cfg)
        if seed == 42:
            arts = c5.load_members()
        else:
            base = ROOT / "results" / "ghc_harmonized_v2" / f"seed{seed}"
            arts = {short: json.loads((base / f"member_{short}.json").read_text())
                    for short in c5.ALL_SHORTS}
        rows_dev, _ = c5.build_features(c5.load_items("dev"), arts, "dev")
        rows_te, _ = c5.build_features(c5.load_items("test"), arts, "test")
        p_dev = np.asarray([r["prob_toxic"] for r in rows_dev], dtype=float)
        p_te = np.asarray([r["prob_toxic"] for r in rows_te], dtype=float)
        f_dev = np.asarray([r["f"] for r in rows_dev], dtype=float)
        f_te = np.asarray([r["f"] for r in rows_te], dtype=float)
        t_star, _ = c5.dev_optimal_threshold(p_dev, f_dev, cost)
        pred_dev = (p_dev >= t_star).astype(int)
        pred_te = (p_te >= t_star).astype(int)
        dl_dev = c5.slot_target(pred_dev, f_dev, cost)
        dl_te = c5.slot_target(pred_te, f_te, cost)
        cfn, cfp = float(cost[0, 1]), float(cost[1, 0])

        def mk(rows, pred, f, dl, split):
            P = np.column_stack([1.0 - np.asarray([r["prob_toxic"] for r in rows]),
                                 np.asarray([r["prob_toxic"] for r in rows])])
            p_bar = _pbar([np.column_stack([1.0 - np.asarray(arts[s][split]["p"], dtype=float),
                                            np.asarray(arts[s][split]["p"], dtype=float)])
                           for s in c5.ALL_SHORTS])
            lm = np.where(pred == 0, cfn * f, cfp * (1.0 - f))
            lr = (cfn + cfp) * f * (1.0 - f)
            return {"X": c5.matrix(rows, c5.U_FEATURES + c5.D_FEATURES), "y": dl, "loss_model": lm,
                    "loss_review": lr, "pred": pred, "p_primary": P, "p_bar": p_bar,
                    "entropy": np.asarray([r["entropy"] for r in rows], dtype=float), "cost": cost}

        return mk(rows_dev, pred_dev, f_dev, dl_dev, "dev"), mk(rows_te, pred_te, f_te, dl_te, "test"), 2
    raise ValueError(name)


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
        sig = signals(dev, test, seed, kind)
        y, lm = test["y"], test["loss_model"]
        n = len(y)
        base = float(lm.mean())
        blk = {"n": int(n), "mean_dL": float(y.mean()), "base_harm_no_review": base, "budgets": {}}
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
        print(f"[{name} seed {seed}] b=0.1 harm base {base:.3f} | V_reg {e10['V_reg_ud']['gain']:+.3f} "
              f"L2D {e10['l2d_ud']['gain']:+.3f} plug {e10['plugin_ens']['gain']:+.3f} "
              f"entropy {e10['entropy']['gain']:+.3f}", flush=True)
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
                              "total_harm_mean": float(np.mean(abs_h)) if abs_h else None,
                              "total_harm_sd": float(np.std(abs_h, ddof=1)) if abs_h else None}
    return {"seeds": list(SEEDS), "per_seed": per_seed, "summary": summary}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "M6_BASELINE_SEEDS.json"))
    ap.add_argument("--corpora", default="cc,detox,mhs,hx,ghc")
    args = ap.parse_args()
    rep = {"stage": "reviewer-2026-12-30-A3-baseline-seeds", "corpora": {}}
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
