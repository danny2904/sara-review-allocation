#!/usr/bin/env python3
"""Step 1 — accounting replication on Civil Comments (the measurement half of VERA).

Replicates, on a second dataset and a second language, the four Step 0 measurements:

  1. ambiguity is not model uncertainty          — Spearman(ambiguity, entropy)
  2. what a review is worth                      — per-item dL under a pluralistic reviewer
  3. what a budget buys                          — gain/slot vs entropy / margin / random / oracle
  4. where the waste is                          — slot-burners (dL < 0) and the value mix of the
                                                   slots each signal spends

Every headroom number is reported as a fraction of the oracle-minus-entropy gap, so the two datasets
are directly comparable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vera import data_cc as cc  # noqa: E402
from vera import metrics as mt  # noqa: E402
from vera.review_cc import cost_matrix_cc, review_value_cc  # noqa: E402


def two_by_two(amb: np.ndarray, correct: np.ndarray, dL: np.ndarray) -> list[dict]:
    pos = np.clip(dL, 0, None)
    total_pos = pos.sum()
    hi = amb > np.median(amb)
    rows = []
    for amb_hi in (True, False):
        for ok in (True, False):
            m = (hi == amb_hi) & ((correct == 1) == ok)
            rows.append(
                {
                    "ambiguity": "high" if amb_hi else "low",
                    "model_on_consensus": bool(ok),
                    "n": int(m.sum()),
                    "share_items": float(m.mean()),
                    "mean_dL": float(dL[m].mean()) if m.any() else float("nan"),
                    "flip_prob": float(np.nan),
                    "share_positive_value": float(pos[m].sum() / total_pos) if total_pos else float("nan"),
                }
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "step1_cc.json"))
    ap.add_argument("--artifact", default=str(ROOT / "results" / "cc" / "detector_seed42.json"))
    ap.add_argument("--bootstrap-iters", type=int, default=None)
    ap.add_argument("--out-json", default=str(ROOT / "results" / "cc" / "step1.json"))
    ap.add_argument("--out-md", default=str(ROOT / "results" / "cc" / "STEP1_REPORT.md"))
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    iters = args.bootstrap_iters or int(cfg["bootstrap_iters"])
    art = json.loads(Path(args.artifact).read_text())

    probs = np.array(art["test"]["probs"], dtype=float)
    tox_frac = np.array(art["test"]["tox_frac"], dtype=float)
    items = [{"tox_frac": f} for f in tox_frac]
    ent = np.array(art["test"]["entropy_norm"], dtype=float)
    marg = np.array(art["test"]["margin"], dtype=float)
    mc_var = np.array(art["test"]["mc_var"], dtype=float).sum(axis=1)

    cost = cost_matrix_cc(cfg)
    rv = review_value_cc(probs, tox_frac, items=items, cost=cost, draws=200, seed=cfg["seed"])
    dL, dL_cons = rv["dL"], rv["dL_consensus"]
    n = len(dL)
    print(f"[data] n={n} detector metrics: {art['metrics']}", flush=True)

    rng = np.random.default_rng(cfg["seed"])
    signals = {
        "entropy": ent,
        "margin_low": -marg,
        "mc_dropout": mc_var,
        "ambiguity": rv["ambiguity"],
        "flip_prob": rv["flip_prob"],
        "rank_avg_ent_ambiguity": mt.rank_average([ent, rv["ambiguity"]]),
        "random": rng.random(n),
    }

    report: dict = {
        "dataset": "civil_comments",
        "n_test": int(n),
        "detector_metrics": art["metrics"],
        "cost_matrix_cc": cfg["cost_matrix_cc"],
        "targets": {},
        "correlations": {},
        "budgets": cfg["budgets"],
    }

    # 1. decomposition: is annotator ambiguity the same thing as model uncertainty?
    report["correlations"] = {
        "spearman_ambiguity_entropy": mt.spearman(rv["ambiguity"], ent),
        "spearman_ambiguity_model_correct": mt.spearman(rv["ambiguity"], rv["p_model_correct"]),
        "spearman_flip_prob_entropy": mt.spearman(rv["flip_prob"], ent),
        "spearman_dL_entropy": mt.spearman(dL, ent),
        "pearson_mean_tox_frac_vs_entropy": float(np.corrcoef(tox_frac, ent)[0, 1]),
    }

    for name, target in (("pluralistic", dL), ("consensus", dL_cons)):
        block: dict = {
            "mean_dL": float(target.mean()),
            "mean_dL_positive_part": float(np.clip(target, 0, None).mean()),
            "mc_check_mean_dL": float(rv["dL_mc"].mean()) if "dL_mc" in rv else None,
            "share_flip": float(rv["flip_prob"].mean()),
            "auc": {},
            "budgets": {},
        }
        for k, sig in signals.items():
            block["auc"][k] = mt.auc(np.asarray(sig, dtype=float), (target > 0).astype(int))
        for b in cfg["budgets"]:
            res = mt.bootstrap_gain(target, signals, budget_frac=float(b), iters=iters, seed=cfg["seed"])
            oracle = float(np.sort(target)[::-1][: mt.budget_items(n, b)].mean())
            ent_gain = res["entropy"]["gain"]
            for k, v in res.items():
                v["headroom_closed_vs_entropy"] = (
                    float((v["gain"] - ent_gain) / (oracle - ent_gain)) if abs(oracle - ent_gain) > 1e-9 else float("nan")
                )
            res["oracle"] = {"gain": oracle}
            res["headroom_closed_oracle"] = float((oracle - ent_gain) / abs(oracle)) if oracle else float("nan")
            # where entropy's slots go
            b_n = mt.budget_items(n, b)
            top = mt.order_by_signal(signals["entropy"])[:b_n]
            res["entropy_slot_mix"] = {
                "share_dL_negative": float((target[top] < 0).mean()),
                "captured_positive_value": float(np.clip(target[top], 0, None).sum()
                                          / max(1e-12, np.clip(target, 0, None).sum())),
                "share_high_ambiguity": float((rv["ambiguity"][top] > np.median(rv["ambiguity"])).mean()),
                "share_model_wrong": float((rv["p_model_correct"][top] < 0.5).mean()),
            }
            oracle_top = mt.order_by_signal(target)[:b_n]
            res["oracle_slot_mix"] = {
                "share_dL_negative": float((target[oracle_top] < 0).mean()),
                "share_high_ambiguity": float((rv["ambiguity"][oracle_top] > np.median(rv["ambiguity"])).mean()),
                "share_model_wrong": float((rv["p_model_correct"][oracle_top] < 0.5).mean()),
            }
            block["budgets"][str(b)] = res
        report["targets"][name] = block

    # 4. the waste table
    report["buckets"] = two_by_two(rv["ambiguity"], (rv["pred"] == rv["majority"]).astype(int), dL)
    for row in report["buckets"]:
        m = (rv["ambiguity"] > np.median(rv["ambiguity"])) == (row["ambiguity"] == "high")
        m &= (rv["pred"] == rv["majority"]).astype(bool) == row["model_on_consensus"]
        row["flip_prob"] = float(rv["flip_prob"][m].mean()) if m.any() else float("nan")
    report["slot_burner"] = {
        "share_items_dL_negative": float((dL < 0).mean()),
        "mean_dL_when_negative": float(dL[dL < 0].mean()) if (dL < 0).any() else float("nan"),
        "share_negative_high_ambiguity": float(((dL < 0) & (rv["ambiguity"] > np.median(rv["ambiguity"]))).sum() / max(1, (dL < 0).sum())),
    }

    Path(args.out_json).write_text(json.dumps(report, indent=2))

    # ------------------------------------------------------------------ markdown
    L: list[str] = []
    L.append("# Step 1 — Civil Comments replication (accounting)\n")
    L.append(f"Detector: {art['model_name']} (binary, tox_frac>=0.5), seed {art['seed']}; "
             f"n_test={n}; dev {art['metrics']['dev_']}; test {art['metrics']['test_']}\n")
    L.append(f"Cost matrix: missed toxicity {cost[0,1]:.0f}, false flag {cost[1,0]:.0f} "
             f"(same 5:1 asymmetry as Step 0D-C2).\n")

    L.append("## 1. Ambiguity vs model uncertainty\n")
    for k, v in report["correlations"].items():
        L.append(f"- {k}: **{v:+.3f}**")
    L.append("")

    for name in ("pluralistic", "consensus"):
        blk = report["targets"][name]
        L.append(f"## 2. Review value and budget ({name} reviewer)\n")
        L.append(f"- mean dL = **{blk['mean_dL']:.3f}** harm/review; positive part "
                 f"{blk['mean_dL_positive_part']:.3f}; P(review flips the decision) = {blk['share_flip']:.3f}")
        L.append("")
        L.append("| signal | AUC(dL>0) | gain/slot @5% | @10% | @20% |")
        L.append("|---|---|---|---|---|")
        for k in signals:
            g = [blk["budgets"][str(b)][k]["gain"] for b in cfg["budgets"]]
            L.append(f"| {k} | {blk['auc'][k]:.3f} | {g[0]:+.3f} | {g[1]:+.3f} | {g[2]:+.3f} |")
        L.append(f"| _oracle_ | — | {blk['budgets'][str(cfg['budgets'][0])]['oracle']['gain']:+.3f} | "
                 f"{blk['budgets'][str(cfg['budgets'][1])]['oracle']['gain']:+.3f} | "
                 f"{blk['budgets'][str(cfg['budgets'][2])]['oracle']['gain']:+.3f} |")
        L.append("")
        L.append("| signal | Δ vs entropy @10% | CI | MDE | P(>entropy) | headroom closed @10% |")
        L.append("|---|---|---|---|---|---|")
        b10 = blk["budgets"]["0.1"]
        for k in signals:
            if k == "entropy":
                continue
            v = b10[k]
            L.append(f"| {k} | {v['diff_vs_ref']:+.3f} | [{v['diff_ci_low']:+.3f}, {v['diff_ci_high']:+.3f}] | "
                     f"{v['mde']:.3f} | {v['p_gt_ref']:.2f} | {100 * v['headroom_closed_vs_entropy']:.1f}% |")
        L.append("")
        mix = b10["entropy_slot_mix"]
        L.append(f"- entropy's 10% budget: {100 * mix['share_dL_negative']:.1f}% slots with negative value, "
                 f"{100 * mix['captured_positive_value']:.1f}% of available positive value captured, "
                 f"{100 * mix['share_high_ambiguity']:.1f}% spent on high-ambiguity items, "
                 f"{100 * mix['share_model_wrong']:.1f}% on items the model got wrong")
        omix = b10["oracle_slot_mix"]
        L.append(f"- oracle's 10% budget: {100 * omix['share_high_ambiguity']:.1f}% high-ambiguity, "
                 f"{100 * omix['share_model_wrong']:.1f}% model-wrong")
        L.append(f"- oracle closes {100 * b10['headroom_closed_oracle']:.1f}% of the gap vs entropy")
        L.append("")

    L.append("## 3. Where the waste is (pluralistic target)\n")
    L.append("| ambiguity | model on consensus | n | share items | mean dL | P(flip) | share of positive value |")
    L.append("|---|---|---|---|---|---|---|")
    for r in report["buckets"]:
        L.append(f"| {r['ambiguity']} | {r['model_on_consensus']} | {r['n']} | {100 * r['share_items']:.1f}% | "
                 f"{r['mean_dL']:+.3f} | {r['flip_prob']:.3f} | {100 * r['share_positive_value']:.1f}% |")
    L.append("")
    sb = report["slot_burner"]
    L.append(f"- slot-burner items (dL<0): **{100 * sb['share_items_dL_negative']:.1f}%** of the test set, "
             f"mean value {sb['mean_dL_when_negative']:+.3f}; "
             f"{100 * sb['share_negative_high_ambiguity']:.1f}% of them are high-ambiguity")
    L.append("")

    Path(args.out_md).write_text("\n".join(L) + "\n")
    print("\n".join(L[:40]), flush=True)
    print(f"[done] wrote {args.out_md} and {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
