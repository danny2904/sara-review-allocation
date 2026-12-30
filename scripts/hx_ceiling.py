#!/usr/bin/env python3
"""Two-tier table on HateXplain — deployable tier vs annotation-informed ceiling.

Step 0C reported only the deployable tier (`V_reg_ALL`, +32.9 % headroom @10 %). The method paper's
central experiment is a two-tier ablation on *both* datasets with identical conventions, so this
script re-fits the same estimator families on HateXplain and adds the ceiling row:

  deployable  U + D + R + K   (model uncertainty, ensemble disagreement, round-trip, kNN — no labels)
  ceiling     ambiguity, flip_prob, p_model_correct  (annotation fraction — NOT deployable)

Everything else follows the Stage B / Civil Comments protocol: fit on dev, evaluate on test, identical
item set and order for every signal, no subsampling, budgets 5/10/20 %, paired bootstrap with the
reference key `entropy`, MDE = 2.8 × sd of the paired difference, headroom measured against
oracle − entropy because the gain scales differ from Civil Comments.

  python scripts/hx_ceiling.py --bootstrap-iters 4000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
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
CEIL_FEATURES = ["ambiguity", "flip_prob", "p_model_correct"]


def load_split(split: str) -> dict:
    """features_<split>.json (base, carries `probs`) + features_c_<split>.json (D/R/K), alignment-checked."""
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
    ap.add_argument("--out", default=str(ROOT / "results" / "hx_two_tier.json"))
    ap.add_argument("--report", default=str(ROOT / "results" / "HX_TWO_TIER_REPORT.md"))
    ap.add_argument("--bootstrap-iters", type=int, default=4000)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    seed = int(cfg["seed"])
    cost = rv.cost_matrix(cfg)

    dev, test = load_split("dev"), load_split("test")
    dev_r = rv.review_value(dev["probs"], dev["annotators"], cost, draws=0, seed=seed)
    test_r = rv.review_value(test["probs"], test["annotators"], cost, draws=0, seed=seed)
    y_dev, y_test = dev_r["dL"], test_r["dL"]
    yc_dev, yc_test = dev_r["dL_consensus"], test_r["dL_consensus"]

    # the annotation-side features (ceiling block) are derived, not stored in the artefacts: attach them
    # to the rows so every block goes through the same `matrix` path.
    for rv_split, rows in ((dev_r, dev["rows"]), (test_r, test["rows"])):
        amb = rv.ambiguity(rv_split["p_ann"])
        for i, row in enumerate(rows):
            row["ambiguity"] = float(amb[i])
            row["flip_prob"] = float(rv_split["flip_prob"][i])
            row["p_model_correct"] = float(rv_split["p_model_correct"][i])

    blocks = {"U": U_FEATURES, "D": D_FEATURES, "UD": U_FEATURES + D_FEATURES,
              "R": R_FEATURES, "K": K_FEATURES,
              "ALL": U_FEATURES + D_FEATURES + R_FEATURES + K_FEATURES, "CEIL": CEIL_FEATURES}
    Xd = {k: matrix(dev["rows"], v) for k, v in blocks.items()}
    Xt = {k: matrix(test["rows"], v) for k, v in blocks.items()}

    def fit_reg(Xa, ya, Xb, linear=False):
        m = (make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=seed)) if linear
             else HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                                l2_regularization=1.0, random_state=seed))
        m.fit(Xa, ya)
        return np.asarray(m.predict(Xb), dtype=float)

    def fit_clf(Xa, ya, Xb):
        m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=seed)
        m.fit(Xa, ya)
        return m.predict_proba(Xb)[:, 1]

    preds: dict[str, np.ndarray] = {}
    for key in ("U", "D", "UD", "ALL", "CEIL"):
        preds[f"reg_{key}"] = fit_reg(Xd[key], y_dev, Xt[key])
    preds["reg_UD_linear"] = fit_reg(Xd["UD"], y_dev, Xt["UD"], linear=True)
    preds["clf_UD"] = fit_clf(Xd["UD"], (y_dev > 0).astype(int), Xt["UD"])
    preds["reg_ALL_linear"] = fit_reg(Xd["ALL"], y_dev, Xt["ALL"], linear=True)
    preds["clf_ALL"] = fit_clf(Xd["ALL"], (y_dev > 0).astype(int), Xt["ALL"])
    preds["clf_CEIL"] = fit_clf(Xd["CEIL"], (y_dev > 0).astype(int), Xt["CEIL"])
    preds["reg_ALL_cons"] = fit_reg(Xd["ALL"], yc_dev, Xt["ALL"])
    preds["reg_CEIL_cons"] = fit_reg(Xd["CEIL"], yc_dev, Xt["CEIL"])
    rng = np.random.default_rng(seed)
    preds["shuffled_control"] = fit_reg(Xd["ALL"], rng.permutation(y_dev), Xt["ALL"])

    # ---- estimator of record: selected on DEV ONLY, by 5-fold CV, scored with the endpoint itself
    # (gain per slot @10 %) on the main deployable block U+D. Test is not consulted for this choice.
    from sklearn.model_selection import KFold

    oof = {k: np.zeros(len(y_dev)) for k in ("reg", "clf", "linear")}
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=seed).split(Xd["UD"]):
        oof["reg"][te] = fit_reg(Xd["UD"][tr], y_dev[tr], Xd["UD"][te])
        oof["linear"][te] = fit_reg(Xd["UD"][tr], y_dev[tr], Xd["UD"][te], linear=True)
        oof["clf"][te] = fit_clf(Xd["UD"][tr], (y_dev[tr] > 0).astype(int), Xd["UD"][te])
    cv_gains = {k: mt.gain_per_slot(y_dev, mt.order_by_signal(v), 0.1) for k, v in oof.items()}
    estimator_of_record = max(cv_gains, key=cv_gains.get)
    variant_key = {"reg": "V_reg_UD", "clf": "V_clf_UD", "linear": "V_reg_UD_linear"}[estimator_of_record]
    print("[selection] dev-CV gain/slot @10 %: " +
          ", ".join(f"{k}={v:+.3f}" for k, v in cv_gains.items()) +
          f" -> estimator of record: {estimator_of_record} ({variant_key})", flush=True)

    ent = np.array([r["entropy"] for r in test["rows"]], dtype=float)
    singles = {
        "margin_low": -np.array([r["margin"] for r in test["rows"]], dtype=float),
        "mc_dropout": np.array([r["mc_var_total"] for r in test["rows"]], dtype=float),
        "ens_js_mean": np.array([r["ens_js_mean"] for r in test["rows"]], dtype=float),
        "ens_mean_pmax_low": -np.array([r["ens_mean_pmax"] for r in test["rows"]], dtype=float),
        "rt_js_mean": np.array([r["rt_js_mean"] for r in test["rows"]], dtype=float),
        "knn_agree_10_low": -np.array([r["knn_agree_10"] for r in test["rows"]], dtype=float),
        "ambiguity_ceiling": rv.ambiguity(test_r["p_ann"]),
        "flip_prob_ceiling": test_r["flip_prob"],
        "oracle_dL": y_test,
        "random": np.random.default_rng(seed).random(len(y_test)),
    }

    report: dict = {
        "dataset": "hatexplain",
        "n_dev": int(len(dev["rows"])), "n_test": int(len(test["rows"])),
        "cost_matrix": cfg["cost_matrix"], "budgets": cfg["budgets"],
        "auc": {}, "targets": {}, "distrust": {},
        "dev_cv": {"gains_at_10pct": cv_gains, "estimator_of_record": estimator_of_record,
                   "variant_key": variant_key,
                   "criterion": "5-fold CV on dev block U+D, endpoint = gain per slot @10 % (test not consulted)"},
    }
    for tname, y in (("pluralistic", y_test), ("consensus", yc_test)):
        pos = (y > 0).astype(int)
        aucs = {"entropy": mt.auc(ent, pos)}
        aucs.update({f"V_{k}": mt.auc(preds[f"{k}"], pos) for k in
                     ("reg_U", "reg_D", "reg_UD", "reg_UD_linear", "clf_UD", "reg_ALL", "reg_ALL_linear",
                      "clf_ALL", "reg_CEIL", "clf_CEIL", "shuffled_control")})
        aucs.update({k: mt.auc(v, pos) for k, v in singles.items() if k != "oracle_dL"})
        if tname == "consensus":
            aucs["V_reg_ALL_cons"] = mt.auc(preds["reg_ALL_cons"], pos)
            aucs["V_reg_CEIL_cons"] = mt.auc(preds["reg_CEIL_cons"], pos)
        report["auc"][tname] = aucs

    for tname, y_dev_t, y_test_t in (("pluralistic", y_dev, y_test), ("consensus", yc_dev, yc_test)):
        signals = {"entropy": ent}
        signals.update(singles)
        if tname == "pluralistic":
            signals.update({f"V_{k}": preds[f"{k}"] for k in
                            ("reg_U", "reg_D", "reg_UD", "reg_UD_linear", "clf_UD", "reg_ALL",
                             "reg_ALL_linear", "clf_ALL", "reg_CEIL", "clf_CEIL", "shuffled_control")})
        else:
            signals.update({"V_reg_ALL_cons": preds["reg_ALL_cons"], "V_reg_CEIL_cons": preds["reg_CEIL_cons"]})
        block = {"mean_dL": float(y_test_t.mean()),
                 "mean_dL_positive_part": float(np.clip(y_test_t, 0, None).mean()),
                 "share_dL_zero": float((y_test_t == 0).mean()),
                 "share_dL_negative": float((y_test_t < 0).mean()),
                 "budgets": {}}
        for b in cfg["budgets"]:
            res = mt.bootstrap_gain(y_test_t, signals, budget_frac=float(b), iters=args.bootstrap_iters, seed=seed)
            oracle = float(np.sort(y_test_t)[::-1][: mt.budget_items(len(y_test_t), b)].mean())
            eg = res["entropy"]["gain"]
            for k, v in res.items():
                v["headroom_closed_vs_entropy"] = (
                    float((v["gain"] - eg) / (oracle - eg)) if abs(oracle - eg) > 1e-9 else float("nan"))
            res["oracle"] = {"gain": oracle}
            # where the reference budget actually goes — same definitions as the Civil Comments accounting,
            # so Table 1 of the manuscript can carry the same columns for both datasets
            b_n = mt.budget_items(len(y_test_t), b)
            top = mt.order_by_signal(signals["entropy"])[:b_n]
            res["entropy_slot_mix"] = {
                "share_dL_negative": float((y_test_t[top] < 0).mean()),
                "captured_positive_value": float(np.clip(y_test_t[top], 0, None).sum()
                                                 / max(1e-12, np.clip(y_test_t, 0, None).sum())),
                "share_high_ambiguity": float(
                    (singles["ambiguity_ceiling"][top] > np.median(singles["ambiguity_ceiling"])).mean()),
                "share_model_wrong": float((test_r["p_model_correct"][top] < 0.5).mean()),
            }
            oracle_top = mt.order_by_signal(y_test_t)[:b_n]
            res["oracle_slot_mix"] = {
                "share_dL_negative": float((y_test_t[oracle_top] < 0).mean()),
                "share_high_ambiguity": float(
                    (singles["ambiguity_ceiling"][oracle_top] > np.median(singles["ambiguity_ceiling"])).mean()),
                "share_model_wrong": float((test_r["p_model_correct"][oracle_top] < 0.5).mean()),
            }
            block["budgets"][str(b)] = res
        report["targets"][tname] = block

    sc = report["auc"]["pluralistic"]["V_shuffled_control"]
    report["distrust"] = {"shuffled_control_auc": sc, "shuffled_control_ok": bool(0.45 <= sc <= 0.55)}
    Path(args.out).write_text(json.dumps(report, indent=2))

    L: list[str] = []
    L.append("# HateXplain — two-tier table (deployable vs annotation ceiling)\n")
    L.append(f"Fit on dev (n={report['n_dev']}), evaluated on test (n={report['n_test']}); "
             f"budgets {cfg['budgets']}; identical items and order for every signal; "
             f"Step 0C's feature artefacts, unchanged.\n")
    dc = report["dev_cv"]
    L.append("Main deployable block = **U+D**; `V_reg_ALL`, `V_reg_ALL_linear` and `V_clf_ALL` are the "
             "+R+K ablation. **Estimator of record**: `" + dc["variant_key"] + "`, chosen on dev only by "
             "5-fold CV scored with the endpoint itself (" +
             ", ".join(f"{k}={v:+.3f}" for k, v in dc["gains_at_10pct"].items()) +
             " gain/slot @10 %); test not consulted for the choice.\n")
    for tname in ("pluralistic", "consensus"):
        blk = report["targets"][tname]
        L.append(f"## {tname} reviewer — gain per slot\n")
        L.append(f"mean dL = **{blk['mean_dL']:+.3f}**; {100 * blk['share_dL_zero']:.1f}% of items worth exactly 0; "
                 f"{100 * blk['share_dL_negative']:.1f}% negative\n")
        L.append("| signal | AUC(dL>0) | gain/slot @5% | @10% | @20% | Δ vs entropy @10% [CI] | MDE | P(>ent) | headroom closed @10% |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        b10 = blk["budgets"]["0.1"]
        for k in b10:
            if k == "oracle" or "gain" not in b10[k]:
                continue        # skip the oracle row and the slot-mix payloads (not signals)
            auc_v = report["auc"][tname].get(k, float("nan"))
            gs = [blk["budgets"][str(b)][k]["gain"] for b in cfg["budgets"]]
            if k == "entropy":
                L.append(f"| {k} | {auc_v:.3f} | {gs[0]:+.3f} | {gs[1]:+.3f} | {gs[2]:+.3f} | — | — | — | — |")
                continue
            v = b10[k]
            L.append(f"| {k} | {auc_v:.3f} | {gs[0]:+.3f} | {gs[1]:+.3f} | {gs[2]:+.3f} | "
                     f"{v['diff_vs_ref']:+.3f} [{v['diff_ci_low']:+.3f}, {v['diff_ci_high']:+.3f}] | "
                     f"{v['mde']:.3f} | {v['p_gt_ref']:.2f} | {100 * v['headroom_closed_vs_entropy']:.1f}% |")
        L.append(f"| _oracle_ | — | " + " | ".join(
            f"{blk['budgets'][str(b)]['oracle']['gain']:+.3f}" for b in cfg["budgets"]) + " | — | — | — | 100% |")
        L.append("")
    L.append(f"Shuffled control AUC = {report['distrust']['shuffled_control_auc']:.3f} "
             f"(ok: {report['distrust']['shuffled_control_ok']})\n")
    Path(args.report).write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[done] wrote {args.out} and {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
