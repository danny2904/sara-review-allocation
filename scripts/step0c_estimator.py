#!/usr/bin/env python3
"""Step 0C — estimator on the third signal family (ensemble disagreement, round-trip consistency,
kNN agreement). Trains on dev, evaluates on test at matched review budgets.

Protocol: notes/STEP0C_PREREG.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vera import data as hx  # noqa: E402
from vera import metrics as mt  # noqa: E402
from vera import review as rv  # noqa: E402

U_FEATURES = ["entropy", "margin", "p_max", "mc_var_total", "prob_normal", "prob_offensive", "prob_hatespeech"]
D_FEATURES = ["ens_js_mean", "ens_js_max", "ens_vote_entropy", "ens_agree_primary", "ens_prob_hs_std", "ens_mean_pmax"]
R_FEATURES = ["rt_js_mean", "rt_js_max", "rt_pred_match", "rt_entropy_delta", "rt_pmax_delta", "rt_len_ratio"]
K_FEATURES = ["knn_sim_top1", "knn_agree_10", "knn_agree_25", "knn_agree_50",
              "knn_margin_10", "knn_margin_25", "knn_margin_50"]
C_FEATURES = D_FEATURES + R_FEATURES + K_FEATURES


def load_split(split: str) -> dict:
    base = json.loads((ROOT / "results" / f"features_{split}.json").read_text())
    fam = json.loads((ROOT / "results" / f"features_c_{split}.json").read_text())
    items = hx.load_split(split)
    ok_base = [r["post_id"] for r in base["items"]] == [it["post_id"] for it in items]
    ok_fam = [r["post_id"] for r in fam["items"]] == [it["post_id"] for it in items]
    if not (ok_base and ok_fam):
        raise SystemExit(f"feature artefacts for {split} are not aligned with the raw split")
    rows = []
    for b, c in zip(base["items"], fam["items"]):
        row = dict(b)
        row.update({k: v for k, v in c.items() if k != "post_id"})
        rows.append(row)
    return {"rows": rows, "items": items, "annotators": [it["annotators"] for it in items],
            "probs": np.array([r["probs"] for r in base["items"]], dtype=float)}


def matrix(rows: list[dict], names: list[str]) -> np.ndarray:
    cols = []
    for name in names:
        if name.startswith("prob_"):
            cols.append(np.array([r["probs"][hx.LABELS.index(name[5:])] for r in rows], dtype=float))
        else:
            cols.append(np.array([r[name] for r in rows], dtype=float))
    return np.column_stack(cols)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "killtest.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "step0c.json"))
    ap.add_argument("--report", default=str(ROOT / "results" / "STEP0C_REPORT.md"))
    ap.add_argument("--bootstrap-iters", type=int, default=6000)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    seed = cfg["seed"]
    cost = rv.cost_matrix(cfg)
    dev, test = load_split("dev"), load_split("test")

    dev_r = rv.review_value(dev["probs"], dev["annotators"], cost, draws=0, seed=seed)
    test_r = rv.review_value(test["probs"], test["annotators"], cost, draws=0, seed=seed)
    y_dev, y_test = dev_r["dL"], test_r["dL"]
    y_dev_pos, y_test_pos = (y_dev > 0).astype(int), (y_test > 0).astype(int)
    y_test_flip = (test_r["pred"] != test_r["majority"]).astype(int)

    blocks = {"U": U_FEATURES, "D": D_FEATURES, "R": R_FEATURES, "K": K_FEATURES,
              "C": C_FEATURES, "ALL": U_FEATURES + C_FEATURES}
    Xd = {k: matrix(dev["rows"], v) for k, v in blocks.items()}
    Xt = {k: matrix(test["rows"], v) for k, v in blocks.items()}

    def fit_reg(Xa, ya, Xb, linear=False):
        m = (make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=seed)) if linear
             else HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                                l2_regularization=1.0, random_state=seed))
        m.fit(Xa, ya)
        return m, np.asarray(m.predict(Xb), dtype=float)

    def fit_clf(Xa, ya, Xb):
        m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=seed)
        m.fit(Xa, ya)
        return m, m.predict_proba(Xb)[:, 1]

    preds: dict[str, np.ndarray] = {}
    models: dict[str, object] = {}
    for key in blocks:
        models[f"reg_{key}"], preds[f"reg_{key}"] = fit_reg(Xd[key], y_dev, Xt[key])
        models[f"clf_{key}"], preds[f"clf_{key}"] = fit_clf(Xd[key], y_dev_pos, Xt[key])
    models["reg_ALL_linear"], preds["reg_ALL_linear"] = fit_reg(Xd["ALL"], y_dev, Xt["ALL"], linear=True)
    rng = np.random.default_rng(seed)
    _, preds["shuffled_control"] = fit_reg(Xd["ALL"], rng.permutation(y_dev), Xt["ALL"])

    ent = np.array([r["entropy"] for r in test["rows"]], dtype=float)
    margin_ = np.array([r["margin"] for r in test["rows"]], dtype=float)
    mc_total = np.array([r["mc_var_total"] for r in test["rows"]], dtype=float)
    amb = rv.ambiguity(test_r["p_ann"])

    # standalone block signals (direction fixed so that higher = more review value)
    standalone = {
        "ens_js_mean": np.array([r["ens_js_mean"] for r in test["rows"]]),
        "ens_vote_entropy": np.array([r["ens_vote_entropy"] for r in test["rows"]]),
        "ens_agree_primary_low": -np.array([r["ens_agree_primary"] for r in test["rows"]]),
        "rt_js_mean": np.array([r["rt_js_mean"] for r in test["rows"]]),
        "rt_pred_match_low": -np.array([r["rt_pred_match"] for r in test["rows"]]),
        "knn_agree_10_low": -np.array([r["knn_agree_10"] for r in test["rows"]]),
        "knn_margin_10_low": -np.array([r["knn_margin_10"] for r in test["rows"]]),
    }
    aucs = {"entropy": mt.auc(ent, y_test_pos), "margin_low": mt.auc(-margin_, y_test_pos),
            "mc_dropout": mt.auc(mc_total, y_test_pos),
            "annotator_disagreement": mt.auc(amb, y_test_pos)}
    aucs.update({k: mt.auc(v, y_test_pos) for k, v in standalone.items()})
    for key in ("reg_C", "clf_C", "reg_D", "reg_R", "reg_K", "reg_U", "clf_U", "reg_ALL", "clf_ALL",
                "reg_ALL_linear", "shuffled_control"):
        aucs[f"V_{key}"] = mt.auc(preds[key], y_test_pos)

    signals = {"entropy": ent, "margin_low": -margin_, "mc_dropout": mc_total}
    signals.update({f"V_{k}": preds[k] for k in ("reg_C", "clf_C", "reg_D", "reg_R", "reg_K",
                                                 "reg_U", "reg_ALL", "clf_ALL")})
    signals.update({"shuffled_control": preds["shuffled_control"], "oracle_dL": y_test,
                    "random": np.random.default_rng(seed).random(len(y_test))})
    gains = {b: mt.bootstrap_gain(y_test, signals, b, iters=args.bootstrap_iters, seed=seed)
             for b in cfg["budgets"]}

    # permutation importance of the ALL regressor on test (AUC of dL>0 as the scoring proxy)
    imp = permutation_importance(models["clf_ALL"], Xt["ALL"], y_test_pos, scoring="roc_auc",
                                 n_repeats=5, random_state=seed)
    importance = {n: {"mean": float(m), "sd": float(s)}
                  for n, m, s in zip(blocks["ALL"], imp.importances_mean, imp.importances_std)}

    # headroom closed: (gain - entropy) / (oracle - entropy) at each budget
    headroom = {}
    for b in cfg["budgets"]:
        g = gains[b]
        headroom[str(b)] = {
            k: float((g[k]["gain"] - g["entropy"]["gain"]) / (g["oracle_dL"]["gain"] - g["entropy"]["gain"]))
            for k in ("V_reg_ALL", "V_reg_C", "V_reg_U", "V_reg_D", "V_reg_R", "V_reg_K", "V_clf_ALL")
        }

    groups = np.array([("high" if a > np.median(amb) else "low") + ("_wrong" if p != m else "_correct")
                       for a, p, m in zip(amb, test_r["pred"], test_r["majority"])])
    total_pos = float(np.clip(y_test, 0, None).sum())
    routing = {}
    for name in ("entropy", "V_reg_ALL", "V_reg_C", "oracle_dL", "random"):
        b = int(round(0.1 * len(y_test)))
        sel = mt.order_by_signal(signals[name])[:b]
        routing[name] = {
            "gain_per_slot": float(y_test[sel].mean()),
            "wasted_share": float((y_test[sel] <= 0).mean()),
            "captured_positive_share": float(np.clip(y_test[sel], 0, None).sum() / total_pos),
            "group_mix": {g: float((groups[sel] == g).mean()) for g in sorted(set(groups.tolist()))},
        }

    g10 = gains[0.1]
    crit = {
        "auc_gain_V_reg_ALL_vs_entropy": float(aucs["V_reg_ALL"] - aucs["entropy"]),
        "auc_gain_V_clf_ALL_vs_entropy": float(aucs["V_clf_ALL"] - aucs["entropy"]),
        "auc_gain_V_reg_C_vs_entropy": float(aucs["V_reg_C"] - aucs["entropy"]),
        "gain_gain_at_10pct_V_reg_ALL_vs_entropy": float(g10["V_reg_ALL"]["diff_vs_ref"]),
        "mde_at_10pct_V_reg_ALL_vs_entropy": float(g10["V_reg_ALL"]["mde"]),
        "headroom_closed_at_10pct_V_reg_ALL": headroom["0.1"]["V_reg_ALL"],
        "shuffled_control_auc": float(aucs["V_shuffled_control"]),
        "n_dev": len(dev["rows"]), "n_test": len(test["rows"]),
    }
    go = (crit["auc_gain_V_reg_ALL_vs_entropy"] >= 0.05
          and crit["gain_gain_at_10pct_V_reg_ALL_vs_entropy"] > crit["mde_at_10pct_V_reg_ALL_vs_entropy"])
    revise = (not go) and crit["auc_gain_V_reg_ALL_vs_entropy"] >= 0.05
    verdict = "GO" if go else ("REVISE" if revise else "KILL")
    crit["verdict"] = verdict

    lines = ["# VERA Step 0C — third signal family (ensemble / round-trip / kNN)", "", "```",
             f"V̂ trained on dev (n={crit['n_dev']}), evaluated on test (n={crit['n_test']}), budgets {cfg['budgets']}.",
             "", "AUC(dL > 0):"]
    for k, v in aucs.items():
        lines.append(f"  {k:26s} {v:.3f}")
    for b in cfg["budgets"]:
        lines.append("")
        lines.append(f"gain per slot @ {b:.0%}:")
        for k, v in gains[b].items():
            if k == "entropy":
                lines.append(f"  {k:24s} {v['gain']:+.3f} CI[{v['ci_low']:+.3f},{v['ci_high']:+.3f}]")
            else:
                lines.append(f"  {k:24s} {v['gain']:+.3f} CI[{v['ci_low']:+.3f},{v['ci_high']:+.3f}]"
                             f" d={v['diff_vs_ref']:+.3f} CI[{v['diff_ci_low']:+.3f},{v['diff_ci_high']:+.3f}]"
                             f" MDE={v['mde']:.3f} P(>ref)={v['p_gt_ref']:.2f}")
    lines.append("")
    lines.append("headroom closed vs entropy (share of oracle−entropy):")
    for b, vals in headroom.items():
        lines.append(f"  @{b}: " + ", ".join(f"{k}={v:+.1%}" for k, v in vals.items()))
    lines.append("")
    lines.append("routing @10%:")
    for k, v in routing.items():
        mix = " ".join(f"{n}={s:.2f}" for n, s in sorted(v["group_mix"].items()))
        lines.append(f"  {k:14s} gain/slot={v['gain_per_slot']:+.3f} wasted={v['wasted_share']:.1%}"
                     f" captured={v['captured_positive_share']:.1%}  [{mix}]")
    lines.append("")
    lines.append("permutation importance (classifier ALL, AUC on test):")
    for n, v in sorted(importance.items(), key=lambda kv: -kv[1]["mean"]):
        lines.append(f"  {n:20s} {v['mean']:+.4f} ± {v['sd']:.4f}")
    lines.append("")
    lines.append(f"VERDICT: {verdict}")
    for k, v in crit.items():
        lines.append(f"  {k} = {v}")
    lines.append("```")
    Path(args.report).write_text("\n".join(lines) + "\n")
    Path(args.out).write_text(json.dumps({
        "aucs": aucs, "gains": gains, "headroom": headroom, "routing": routing,
        "importance": importance, "criteria": crit, "verdict": verdict,
        "correlations": {
            "spearman_V_reg_ALL_vs_entropy": mt.spearman(preds["reg_ALL"], ent),
            "spearman_V_reg_C_vs_entropy": mt.spearman(preds["reg_C"], ent),
        },
    }))
    print("\n".join(lines))
    print(f"[done] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
