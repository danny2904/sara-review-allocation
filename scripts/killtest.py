#!/usr/bin/env python3
"""VERA Step 0 kill-test.

Reads the detector artifact, computes the deployable deferral signals (entropy, margin, MC-dropout
variance, evidence instability), models review value from the annotator structure, and evaluates
gain-per-review-slot at fixed budgets with paired bootstrap + MDE. Prints the kill verdict and writes
both a JSON artifact and a markdown report.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vera import data as hx  # noqa: E402
from vera import metrics as mt  # noqa: E402
from vera import review as rv  # noqa: E402
from vera import signals as sg  # noqa: E402
from vera.model import load_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "killtest.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "killtest_seed42.json"))
    ap.add_argument("--report", default=str(ROOT / "results" / "STEP0_REPORT.md"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-instability", action="store_true", help="reuse cached instability scores")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    det = json.loads(Path(args.detector).read_text())
    seed = int(cfg["seed"])
    budgets = list(cfg.get("budgets", [0.05, 0.1, 0.2]))
    cost = rv.cost_matrix(cfg)

    test_items = hx.load_split("test")
    ids_det = det["test"]["post_ids"]
    ids_raw = [it["post_id"] for it in test_items]
    if len(ids_det) > len(ids_raw) or ids_det != ids_raw[: len(ids_det)]:
        raise SystemExit("detector artifact is not aligned with the test split (post_id mismatch)")
    test_items = test_items[: len(ids_det)]
    if args.limit:
        test_items = test_items[: args.limit]

    n = len(test_items)
    probs = np.array(det["test"]["probs"], dtype=float)[:n]
    mc_var = np.array(det["test"]["mc_var"], dtype=float).sum(axis=1)[:n]
    entropy = np.array(det["test"]["entropy_norm"], dtype=float)[:n]
    marg = np.array(det["test"]["margin"], dtype=float)[:n]

    # ---- evidence instability (needs the checkpoint; cached because it is the slow part) ----
    cache = ROOT / "results" / f"instability_seed{seed}.json"
    cached = json.loads(cache.read_text()) if cache.exists() else None
    if args.skip_instability and cached and len(cached["instability"]) == n:
        instability = np.array(cached["instability"], dtype=float)
        rat_iou = np.array(cached["rationale_iou"], dtype=float)
        inst_seconds = 0.0
        print(f"[instability] reusing cache {cache}", flush=True)
    else:
        model, tokenizer, _device = load_model(cfg.get("model_name", "xlm-roberta-base"), ckpt=det.get("ckpt"))
        t0 = time.time()
        instability, rat_iou = sg.evidence_instability(
            model,
            tokenizer,
            test_items,
            n_draws_per_kind=int(cfg.get("perturb_draws_per_type", 3)),
            kinds=tuple(cfg.get("perturbations", sg.PERTURB_KINDS)),
            topk_frac=float(cfg.get("topk_frac", 0.15)),
            max_len=int(cfg.get("max_len", 128)),
            seed=seed,
        )
        inst_seconds = time.time() - t0
        cache.write_text(
            json.dumps(
                {
                    "seed": seed,
                    "n": n,
                    "config": {
                        "kinds": list(cfg.get("perturbations", sg.PERTURB_KINDS)),
                        "draws_per_kind": int(cfg.get("perturb_draws_per_type", 3)),
                        "topk_frac": float(cfg.get("topk_frac", 0.15)),
                    },
                    "instability": instability.tolist(),
                    "rationale_iou": rat_iou.tolist(),
                    "seconds": inst_seconds,
                }
            )
        )
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    annotators = [it["annotators"] for it in test_items]
    rvout = rv.review_value(probs, annotators, cost, draws=0, seed=seed)
    amb = rv.ambiguity(rvout["p_ann"])
    ens = rv.annotator_entropy(rvout["p_ann"])
    wrong = rv.model_failure(rvout["pred"], rvout["majority"]).astype(bool)
    correct = ~wrong
    dL = rvout["dL"]
    dL_cons = rvout["dL_consensus"]
    n = len(test_items)

    # ---- H1: is the decomposition non-empty? ----
    rho_amb_ent = mt.spearman(amb, entropy)
    rho_amb_marg = mt.spearman(amb, -marg)
    rho_inst_ent = mt.spearman(instability, entropy)
    med = float(np.median(amb))
    low_amb, high_amb = amb <= med, amb > med
    region = {"low_amb_wrong": int((low_amb & wrong).sum()), "low_amb_correct": int((low_amb & correct).sum()),
              "high_amb_wrong": int((high_amb & wrong).sum()), "high_amb_correct": int((high_amb & correct).sum())}
    region_share = {k: v / n for k, v in region.items()}

    # ---- H2: review value by group ----
    groups = {}
    for name, mask in (
        ("low_amb_correct", low_amb & correct),
        ("low_amb_wrong", low_amb & wrong),
        ("high_amb_correct", high_amb & correct),
        ("high_amb_wrong", high_amb & wrong),
    ):
        if mask.sum():
            groups[name] = {
                "n": int(mask.sum()),
                "mean_dL": float(dL[mask].mean()),
                "mean_dL_consensus": float(dL_cons[mask].mean()),
                "flip_prob": float(rvout["flip_prob"][mask].mean()),
                "oracle_slot_value": float(np.maximum(dL[mask], 0).mean()),
            }

    # ---- H3: signals at equal budget ----
    rng = np.random.default_rng(seed + 1)
    signals = {
        "entropy": entropy,
        "margin_low": -marg,
        "mc_dropout": mc_var,
        "vera_instability": instability,
        "random": rng.random(n),
        "annotator_disagreement": amb,   # reference: not deployable
        "oracle_dL": dL,                 # ceiling: not deployable
    }
    gains = {b: mt.bootstrap_gain(dL, signals, b, iters=int(cfg.get("bootstrap_iters", 10000)), seed=seed) for b in budgets}

    # ---- AUC: does each signal predict "a review changes the decision"? ----
    flip = rvout["flip_consensus"]
    aucs = {
        "entropy": mt.auc(entropy, flip),
        "margin_low": mt.auc(-marg, flip),
        "mc_dropout": mt.auc(mc_var, flip),
        "vera_instability": mt.auc(instability, flip),
        "annotator_disagreement": mt.auc(amb, flip),
        "entropy+instability": mt.auc(mt.rank_average([entropy, instability]), flip),
        "entropy+mc+instability": mt.auc(mt.rank_average([entropy, mc_var, instability]), flip),
    }

    # ---- kill verdict ----
    deployable = ("entropy", "margin_low", "mc_dropout")
    g = gains.get(0.1, {})
    diff_ent = float(g["vera_instability"]["diff_vs_ref"])
    mde_pair = float(g["vera_instability"]["mde"])
    best_unc = max(deployable, key=lambda k: g[k]["gain"])
    gain_gap_best = float(g["vera_instability"]["gain"] - g[best_unc]["gain"])
    oracle_gain = float(g.get("oracle_dL", {}).get("gain", float("nan")))
    oracle_margin = oracle_gain - float(g["entropy"]["gain"])
    oracle_mde = float(g.get("oracle_dL", {}).get("mde", float("nan")))
    criteria = {
        "h1_decomposition_nonempty": bool(rho_amb_ent <= 0.9 and region_share["low_amb_wrong"] >= 0.02),
        "h1_spearman_ambiguity_vs_entropy": rho_amb_ent,
        "h1_low_ambiguity_wrong_share": region_share["low_amb_wrong"],
        "h3_instability_vs_entropy_gain@10": diff_ent,
        "h3_paired_mde@10": mde_pair,
        "h3_instability_beats_entropy": bool(diff_ent > 0 and diff_ent > mde_pair),
        "h3_instability_vs_entropy_ci": [g["vera_instability"]["diff_ci_low"], g["vera_instability"]["diff_ci_high"]],
        "h3_best_uncertainty_signal": best_unc,
        "h3_gain_gap_vs_best_uncertainty": gain_gap_best,
        "ceiling_ok": bool(oracle_margin > oracle_mde),
        "ceiling_gain@10": oracle_gain,
        "ceiling_margin_over_entropy": float(oracle_margin),
        "ceiling_paired_mde": oracle_mde,
        "collinearity_instability_vs_entropy": rho_inst_ent,
        "auc_gain_entropy_to_entropy+instability": aucs["entropy+instability"] - aucs["entropy"],
    }
    verdict = (
        "GO"
        if (criteria["h1_decomposition_nonempty"] and criteria["h3_instability_beats_entropy"] and criteria["ceiling_ok"])
        else "KILL/REVISE"
    )

    artifact = {
        "seed": seed,
        "n_test": n,
        "detector_metrics": det.get("metrics"),
        "instability_seconds": inst_seconds,
        "rationale_iou_mean": float(np.mean(rat_iou)),
        "ambiguity_mean": float(amb.mean()),
        "model_accuracy_vs_majority": float((rvout["pred"] == rvout["majority"]).mean()),
        "regions": region,
        "region_shares": region_share,
        "groups": groups,
        "correlations": {
            "ambiguity_vs_entropy": rho_amb_ent,
            "ambiguity_vs_margin_low": rho_amb_marg,
            "instability_vs_entropy": rho_inst_ent,
        },
        "aucs": aucs,
        "gains": {str(b): gains[b] for b in budgets},
        "criteria": criteria,
        "verdict": verdict,
        "per_item": {
            "post_ids": [it["post_id"] for it in test_items],
            "pred": rvout["pred"].tolist(),
            "majority": rvout["majority"].tolist(),
            "ambiguity": amb.tolist(),
            "entropy": entropy.tolist(),
            "margin": marg.tolist(),
            "mc_var": mc_var.tolist(),
            "instability": instability.tolist(),
            "dL": dL.tolist(),
            "dL_consensus": dL_cons.tolist(),
            "flip_prob": rvout["flip_prob"].tolist(),
        },
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact))

    # ---- console report ----
    lines = []
    lines.append(f"VERA Step 0 kill-test — seed {seed}, n={n}, detector acc(vs majority)={artifact['model_accuracy_vs_majority']:.4f}")
    lines.append(f"corr(ambiguity, entropy)={rho_amb_ent:+.3f} | corr(instability, entropy)={rho_inst_ent:+.3f} | rationale IoU={np.mean(rat_iou):.3f}")
    lines.append("group                    n     mean_dL  mean_dL_cons  flip_p  oracle_slot")
    for name, row in groups.items():
        lines.append(
            f"{name:22s} {row['n']:5d}  {row['mean_dL']:+8.3f}  {row['mean_dL_consensus']:+11.3f}  {row['flip_prob']:.3f}  {row['oracle_slot_value']:8.3f}"
        )
    for b in budgets:
        lines.append(f"gain per slot @ {int(b * 100)}%:")
        for k, row in sorted(gains[b].items(), key=lambda kv: -kv[1]["gain"]):
            extra = ""
            if "diff_vs_ref" in row:
                extra = f"  d={row['diff_vs_ref']:+.3f} CI[{row['diff_ci_low']:+.3f},{row['diff_ci_high']:+.3f}] MDE={row['mde']:.3f} P(>ref)={row['p_gt_ref']:.2f}"
            lines.append(f"  {k:22s} {row['gain']:+8.3f} CI[{row['ci_low']:+.3f},{row['ci_high']:+.3f}]{extra}")
    lines.append("AUC(review changes decision): " + ", ".join(f"{k}={v:.3f}" for k, v in aucs.items()))
    lines.append(f"VERDICT: {verdict}")
    for k, v in criteria.items():
        lines.append(f"  - {k}: {v}")
    report_text = "\n".join(lines)
    print(report_text, flush=True)
    Path(args.report).write_text("# VERA Step 0 — kill-test report\n\n```\n" + report_text + "\n```\n")
    print(f"[done] wrote {out_path} and {args.report}", flush=True)


if __name__ == "__main__":
    main()
