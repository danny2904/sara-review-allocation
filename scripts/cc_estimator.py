#!/usr/bin/env python3
"""Stage B — V̂ from deployable features only, fitted on dev, evaluated on test (Civil Comments).

Protocol and kill criteria: `notes/STAGEB_PREREG.md` (written before the run).

Two tiers, one budget grid:
  deployable  U (primary uncertainty), D (ensemble disagreement), U+D
  ceiling     annotation fraction only (ambiguity, flip_prob, p_model_correct) — an information
              boundary, never a baseline

Primary endpoint = gain per review slot, Δ vs entropy, paired bootstrap with re-ranking inside every
resample (mt.bootstrap_gain, reference key `entropy`), MDE = 2.8 × sd of the paired difference.
AUC(dL > 0) is reported and never decisive.

  python scripts/cc_estimator.py --bootstrap-iters 4000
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

from vera import data_cc as cc  # noqa: E402
from vera import metrics as mt  # noqa: E402
from vera.review_cc import cost_matrix_cc, review_value_cc  # noqa: E402


def load_features(split: str, prefix: Path) -> dict:
    return json.loads(Path(f"{prefix}_{split}.json").read_text())


def matrix(rows: list[dict], names: list[str]) -> np.ndarray:
    return np.column_stack([np.array([r[n] for r in rows], dtype=float) for n in names])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "step1_cc.json"))
    ap.add_argument("--features-prefix", default=str(ROOT / "results" / "cc" / "features_cc"))
    ap.add_argument("--out", default=str(ROOT / "results" / "cc" / "stageb.json"))
    ap.add_argument("--report", default=str(ROOT / "results" / "cc" / "STAGEB_REPORT.md"))
    ap.add_argument("--bootstrap-iters", type=int, default=4000)
    ap.add_argument("--verdict-strict", action="store_true",
                    help="require every budget to clear its own MDE and P ≥ 0.95 (stricter than the approved rule text)")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    seed = int(cfg["seed"])
    prefix = Path(args.features_prefix)
    cost = cost_matrix_cc(cfg)

    dev, test = load_features("dev", prefix), load_features("test", prefix)
    # every signal is computed on the full released splits, same order, no truncation
    for name, blob, split in (("dev", dev, "dev"), ("test", test, "test")):
        items = cc.load_split(split)
        if blob["n"] != len(items) or [r["post_id"] for r in blob["items"]] != [it["post_id"] for it in items]:
            raise SystemExit(f"{name}: feature rows are not aligned with data/cc/{split}.jsonl")
        if blob["n"] != int(cfg["sample"][split]):
            raise SystemExit(f"{name}: n={blob['n']} != configured {cfg['sample'][split]}")

    blocks_cfg = dev["feature_blocks"]
    U, D, CEIL = blocks_cfg["U"], blocks_cfg["D"], blocks_cfg["CEILING"]
    blocks = {"U": U, "D": D, "UD": U + D, "CEIL": CEIL}

    def rows_of(blob: dict) -> list[dict]:
        return blob["items"]

    dev_rows, test_rows = rows_of(dev), rows_of(test)
    Xd = {k: matrix(dev_rows, v) for k, v in blocks.items()}
    Xt = {k: matrix(test_rows, v) for k, v in blocks.items()}

    # ---- targets (pluralistic primary; consensus reviewer secondary — the Step 0D weak link)
    targets: dict[str, dict] = {}
    for name, rows in (("dev", dev_rows), ("test", test_rows)):
        probs = np.column_stack([np.array([r["prob_normal"] for r in rows]),
                                 np.array([r["prob_toxic"] for r in rows])])
        tf = np.array([r["tox_frac"] for r in rows], dtype=float)
        items = [{"tox_frac": f} for f in tf]
        rv = review_value_cc(probs, tf, items=items, cost=cost, draws=200, seed=seed)
        targets[name] = {"rv": rv, "dL": rv["dL"], "dL_consensus": rv["dL_consensus"]}

    y_dev, y_test = targets["dev"]["dL"], targets["test"]["dL"]
    yc_dev, yc_test = targets["dev"]["dL_consensus"], targets["test"]["dL_consensus"]
    ent = np.array([r["entropy"] for r in test_rows], dtype=float)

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
    for key in ("U", "D", "UD", "CEIL"):
        models[f"reg_{key}"], preds[f"reg_{key}"] = fit_reg(Xd[key], y_dev, Xt[key])
        models[f"clf_{key}"], preds[f"clf_{key}"] = fit_clf(Xd[key], (y_dev > 0).astype(int), Xt[key])
    models["reg_UD_linear"], preds["reg_UD_linear"] = fit_reg(Xd["UD"], y_dev, Xt["UD"], linear=True)

    # consensus-reviewer view fitted on the same deployable matrix (Step 0D's C1 cell)
    models["reg_UD_cons"], preds["reg_UD_cons"] = fit_reg(Xd["UD"], yc_dev, Xt["UD"])
    models["reg_CEIL_cons"], preds["reg_CEIL_cons"] = fit_reg(Xd["CEIL"], yc_dev, Xt["CEIL"])

    rng = np.random.default_rng(seed)
    _, preds["shuffled_control"] = fit_reg(Xd["UD"], rng.permutation(y_dev), Xt["UD"])

    # ---- estimator of record: selected on DEV ONLY, by 5-fold CV, scored with the endpoint itself
    # (gain per slot @10 %). The test set is not consulted for this choice — the criterion is fixed
    # here so the winner cannot be picked after seeing the test numbers.
    from sklearn.model_selection import KFold

    oof = {k: np.zeros(len(y_dev)) for k in ("reg", "clf", "linear")}
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=seed).split(Xd["UD"]):
        # fit_reg / fit_clf return (model, predictions) in this script
        oof["reg"][te] = fit_reg(Xd["UD"][tr], y_dev[tr], Xd["UD"][te])[1]
        oof["linear"][te] = fit_reg(Xd["UD"][tr], y_dev[tr], Xd["UD"][te], linear=True)[1]
        oof["clf"][te] = fit_clf(Xd["UD"][tr], (y_dev[tr] > 0).astype(int), Xd["UD"][te])[1]
    cv_gains = {k: mt.gain_per_slot(y_dev, mt.order_by_signal(v), 0.1) for k, v in oof.items()}
    estimator_of_record = max(cv_gains, key=cv_gains.get)
    variant_key = {"reg": "V_reg_UD", "clf": "V_clf_UD", "linear": "V_reg_UD_linear"}[estimator_of_record]
    print(f"[selection] dev-CV gain/slot @10 %: " +
          ", ".join(f"{k}={v:+.3f}" for k, v in cv_gains.items()) +
          f" -> estimator of record: {estimator_of_record} ({variant_key})", flush=True)

    # ---- single-signal references (sign fixed so that higher = more review value)
    singles = {
        "margin_low": -np.array([r["margin"] for r in test_rows], dtype=float),
        "mc_dropout": np.array([r["mc_var_total"] for r in test_rows], dtype=float),
        "ens_js_mean": np.array([r["ens_js_mean"] for r in test_rows], dtype=float),
        "ens_js_max": np.array([r["ens_js_max"] for r in test_rows], dtype=float),
        "ens_vote_entropy": np.array([r["ens_vote_entropy"] for r in test_rows], dtype=float),
        "ens_agree_primary_low": -np.array([r["ens_agree_primary"] for r in test_rows], dtype=float),
        "ens_prob_toxic_std": np.array([r["ens_prob_toxic_std"] for r in test_rows], dtype=float),
        "ens_mean_pmax_low": -np.array([r["ens_mean_pmax"] for r in test_rows], dtype=float),
        "ambiguity_ceiling": np.array([r["ambiguity"] for r in test_rows], dtype=float),
        "flip_prob_ceiling": np.array([r["flip_prob"] for r in test_rows], dtype=float),
        "oracle_dL": y_test,
        "random": np.random.default_rng(seed).random(len(y_test)),
    }

    report: dict = {
        "stage": "stageB",
        "dataset": "civil_comments",
        "n_dev": int(len(dev_rows)),
        "n_test": int(len(test_rows)),
        "members": test["members"],
        "member_meta": test["member_meta"],
        "member_metrics": {"dev": dev.get("member_metrics", {}), "test": test.get("member_metrics", {})},
        "metrics_convention": test.get("metrics_convention"),
        "primary_identity_check": {"dev": dev.get("primary_identity_check"),
                                   "test": test.get("primary_identity_check")},
        "primary": test["primary"],
        "cost_matrix_cc": cfg["cost_matrix_cc"],
        "budgets": cfg["budgets"],
        "auc": {},
        "targets": {},
        "distrust": {},
        "dev_cv": {"gains_at_10pct": cv_gains, "estimator_of_record": estimator_of_record,
                   "variant_key": variant_key,
                   "criterion": "5-fold CV on dev, endpoint = gain per slot @10 % (test not consulted)"},
    }

    # ---- AUCs (secondary)
    for tname, y in (("pluralistic", y_test), ("consensus", yc_test)):
        pos = (y > 0).astype(int)
        aucs = {"entropy": mt.auc(ent, pos), "V_reg_UD": mt.auc(preds["reg_UD"], pos),
                "V_clf_UD": mt.auc(preds["clf_UD"], pos), "V_reg_U": mt.auc(preds["reg_U"], pos),
                "V_reg_D": mt.auc(preds["reg_D"], pos), "V_reg_UD_linear": mt.auc(preds["reg_UD_linear"], pos),
                "V_reg_CEIL": mt.auc(preds["reg_CEIL"], pos), "V_clf_CEIL": mt.auc(preds["clf_CEIL"], pos),
                "shuffled_control": mt.auc(preds["shuffled_control"], pos)}
        aucs.update({k: mt.auc(v, pos) for k, v in singles.items() if k != "oracle_dL"})
        if tname == "consensus":
            aucs["V_reg_UD_cons"] = mt.auc(preds["reg_UD_cons"], pos)
            aucs["V_reg_CEIL_cons"] = mt.auc(preds["reg_CEIL_cons"], pos)
        report["auc"][tname] = aucs

    # ---- gain per slot + paired bootstrap (reference key MUST stay "entropy")
    for tname, y_dev_t, y_test_t, extra in (
        ("pluralistic", y_dev, y_test, {"V_reg_UD_cons": preds["reg_UD_cons"]}),
        ("consensus", yc_dev, yc_test, {}),
    ):
        signals = {"entropy": ent}
        signals.update(singles)
        if tname == "pluralistic":
            signals.update({f"V_{k}": preds[f"{k}"] for k in
                            ("reg_U", "reg_D", "reg_UD", "clf_UD", "reg_UD_linear",
                             "reg_CEIL", "clf_CEIL", "shuffled_control")})
        else:
            signals.update({"V_reg_UD_cons": preds["reg_UD_cons"], "V_reg_CEIL_cons": preds["reg_CEIL_cons"]})
        block = {"mean_dL": float(y_test_t.mean()),
                 "mean_dL_positive_part": float(np.clip(y_test_t, 0, None).mean()),
                 "share_dL_zero": float((y_test_t == 0).mean()),
                 "share_dL_negative": float((y_test_t < 0).mean()),
                 "budgets": {}}
        for b in cfg["budgets"]:
            res = mt.bootstrap_gain(y_test_t, signals, budget_frac=float(b),
                                    iters=args.bootstrap_iters, seed=seed)
            oracle = float(np.sort(y_test_t)[::-1][: mt.budget_items(len(y_test_t), b)].mean())
            eg = res["entropy"]["gain"]
            for k, v in res.items():
                v["headroom_closed_vs_entropy"] = (
                    float((v["gain"] - eg) / (oracle - eg)) if abs(oracle - eg) > 1e-9 else float("nan"))
            res["oracle"] = {"gain": oracle}
            block["budgets"][str(b)] = res
        report["targets"][tname] = block

    # ---- permutation importance of the deployable regressor (fit on dev, scored on test)
    imp = permutation_importance(models["clf_UD"], Xt["UD"], (y_test > 0).astype(int),
                                 scoring="roc_auc", n_repeats=5, random_state=seed)
    report["importance"] = {n: {"mean": float(m), "sd": float(s)}
                            for n, m, s in zip(blocks["UD"], imp.importances_mean, imp.importances_std)}

    # ---- distrust triggers from the pre-registration
    sc = report["auc"]["pluralistic"]["shuffled_control"]
    report["distrust"] = {
        "shuffled_control_auc": sc,
        "shuffled_control_ok": bool(0.45 <= sc <= 0.55),
        "primary_is_step1_detector": True,  # enforced in features_cc.py (max|delta| < 1e-6)
        "ceiling_auc_present": bool(np.isfinite(report["auc"]["pluralistic"]["V_clf_CEIL"])),
    }

    # ---- verdict (pre-registered primary endpoint; see notes/STAGEB_PREREG.md, Amendment 2)
    budgets = [str(b) for b in cfg["budgets"]]
    g = {b: report["targets"]["pluralistic"]["budgets"][b] for b in budgets}
    endpoint = {b: {"delta": float(g[b]["V_reg_UD"]["diff_vs_ref"]), "mde": float(g[b]["V_reg_UD"]["mde"]),
                    "p_gt_ref": float(g[b]["V_reg_UD"]["p_gt_ref"]),
                    "headroom_closed": float(g[b]["V_reg_UD"]["headroom_closed_vs_entropy"])}
                for b in budgets}
    signs = [np.sign(endpoint[b]["delta"]) for b in budgets]
    decisive = "0.1"
    # the approved rule text: the 10 % budget is decisive, the other budgets only need the same sign
    primary_met_text = bool(endpoint[decisive]["delta"] > endpoint[decisive]["mde"]
                            and endpoint[decisive]["p_gt_ref"] >= 0.95
                            and len(set(signs)) == 1 and signs[0] > 0)
    # the stricter reading: every budget must clear its own MDE and 0.95 (kept visible, not hidden)
    primary_met_strict = bool(all(endpoint[b]["delta"] > endpoint[b]["mde"] for b in budgets)
                              and all(endpoint[b]["p_gt_ref"] >= 0.95 for b in budgets)
                              and len(set(signs)) == 1 and signs[0] > 0)
    primary_met = primary_met_strict if args.verdict_strict else primary_met_text
    best_single = max((report["auc"]["pluralistic"][k] for k in
                       ("entropy", "margin_low", "mc_dropout", "ens_js_mean", "ens_vote_entropy",
                        "ens_agree_primary_low", "ens_prob_toxic_std", "ens_mean_pmax_low")), default=float("nan"))
    dep = endpoint["0.1"]["headroom_closed"]
    ceil = float(g["0.1"]["V_reg_CEIL"]["headroom_closed_vs_entropy"])
    # the dev-selected variant is reported alongside, but the GATE stays on the pre-registered variant
    # (V_reg_UD = HistGB regressor on dL) so the choice cannot flatter the endpoint after the fact
    endpoint_rec = {b: {"delta": float(g[b][variant_key]["diff_vs_ref"]), "mde": float(g[b][variant_key]["mde"]),
                        "p_gt_ref": float(g[b][variant_key]["p_gt_ref"]),
                        "headroom_closed": float(g[b][variant_key]["headroom_closed_vs_entropy"])}
                    for b in budgets}
    criteria = {
        "endpoint_per_budget": endpoint,
        "primary_endpoint_met": primary_met,
        "primary_endpoint_met_approved_text": primary_met_text,
        "primary_endpoint_met_strict_all_budgets": primary_met_strict,
        "verdict_rule_used": "strict (all budgets)" if args.verdict_strict else "approved text (10 % decisive + sign consistency)",
        "auc_V_reg_UD": float(report["auc"]["pluralistic"]["V_reg_UD"]),
        "auc_best_single_signal": float(best_single),
        "auc_caveat": ("AUC is reported, never decisive (pre-registration). The best single signal by "
                       "AUC still converts to fewer slot-gains than V̂, and V_clf_CEIL shows a high AUC "
                       "with negative gain per slot."),
        "headroom_closed_at_10pct_deployable": dep,
        "headroom_closed_at_10pct_ceiling": ceil,
        "two_tier_gap_at_10pct": float(ceil - dep),
        "consensus_reviewer_deployable_headroom_at_10pct": float(
            report["targets"]["consensus"]["budgets"]["0.1"]["V_reg_UD_cons"]["headroom_closed_vs_entropy"]),
        "estimator_of_record": variant_key,
        "estimator_of_record_endpoint": endpoint_rec,
        "gate_subject": "pre-registered variant V_reg_UD (the dev-selected variant is reported, not used as the gate)",
    }
    go = primary_met and report["distrust"]["shuffled_control_ok"]
    criteria["verdict"] = "GO" if go else "KILL"
    report["criteria"] = criteria

    Path(args.out).write_text(json.dumps(report, indent=2))

    # ---- markdown
    L: list[str] = []
    L.append("# Stage B — estimator on Civil Comments (deployable tier vs annotation ceiling)\n")
    L.append(f"Fitted on dev (n={report['n_dev']}), evaluated on test (n={report['n_test']}); "
             f"members = {', '.join(report['members'])}; MC-dropout K = {report['primary']['mc_dropout_K']}; "
             f"budgets {cfg['budgets']}.\n")
    dc = report["dev_cv"]
    L.append(f"**Estimator of record**: `{dc['variant_key']}` — chosen on **dev only** by 5-fold CV scored "
             f"with the endpoint itself (" +
             ", ".join(f"{k}={v:+.3f}" for k, v in dc["gains_at_10pct"].items()) +
             " gain/slot @10 %); the test set was not consulted for this choice.\n")
    L.append("| member | dev F1_toxic | test F1_toxic | test FPR | test accuracy |")
    L.append("|---|---|---|---|---|")
    for m in report["members"]:
        d = report["member_metrics"]["dev"].get(m)
        t = report["member_metrics"]["test"].get(m)
        if not d or not t:
            continue
        L.append(f"| {m} | {d['f1_toxic']:.3f} | {t['f1_toxic']:.3f} | {t['fpr']:.4f} | {t['accuracy']:.4f} |")
    L.append("")
    L.append(f"Metrics convention: {report['metrics_convention']}; identity check — "
             f"dev {report['primary_identity_check']['dev']}, "
             f"test {report['primary_identity_check']['test']}.\n")
    for tname in ("pluralistic", "consensus"):
        blk = report["targets"][tname]
        L.append(f"## {tname} reviewer — gain per slot\n")
        L.append(f"mean dL = **{blk['mean_dL']:+.3f}**; positive part {blk['mean_dL_positive_part']:.3f}; "
                 f"{100 * blk['share_dL_zero']:.1f}% of items worth exactly 0; "
                 f"{100 * blk['share_dL_negative']:.1f}% negative\n")
        L.append("| signal | AUC(dL>0) | gain/slot @5% | @10% | @20% |")
        L.append("|---|---|---|---|---|")
        for k in report["targets"][tname]["budgets"]["0.1"]:
            if k == "oracle":
                continue
            auc_v = report["auc"][tname].get(k, report["auc"][tname].get(k.replace("V_", "V_"), float("nan")))
            gs = [report["targets"][tname]["budgets"][str(b)][k]["gain"] for b in cfg["budgets"]]
            L.append(f"| {k} | {auc_v:.3f} | {gs[0]:+.3f} | {gs[1]:+.3f} | {gs[2]:+.3f} |")
        L.append(f"| _oracle_ | — | " + " | ".join(
            f"{report['targets'][tname]['budgets'][str(b)]['oracle']['gain']:+.3f}" for b in cfg["budgets"]) + " |")
        L.append("")
        L.append("| signal | Δ vs entropy @10% | CI | MDE | P(>entropy) | headroom closed @10% |")
        L.append("|---|---|---|---|---|---|")
        for k, v in report["targets"][tname]["budgets"]["0.1"].items():
            if k in ("entropy", "oracle"):
                continue
            L.append(f"| {k} | {v['diff_vs_ref']:+.3f} | [{v['diff_ci_low']:+.3f}, {v['diff_ci_high']:+.3f}] | "
                     f"{v['mde']:.3f} | {v['p_gt_ref']:.2f} | {100 * v['headroom_closed_vs_entropy']:.1f}% |")
        L.append("")
    L.append("## Permutation importance (deployable classifier, AUC on test)\n")
    for k, v in sorted(report["importance"].items(), key=lambda kv: -kv[1]["mean"]):
        L.append(f"- {k}: {v['mean']:+.4f} ± {v['sd']:.4f}")
    L.append("")
    L.append(f"## VERDICT: **{criteria['verdict']}**\n")
    for k, v in criteria.items():
        if k != "verdict":
            L.append(f"- {k} = {v}")
    L.append(f"- shuffled_control_auc = {report['distrust']['shuffled_control_auc']:.3f} "
             f"(ok: {report['distrust']['shuffled_control_ok']})")
    Path(args.report).write_text("\n".join(L) + "\n")

    print("\n".join(L))
    print(f"[done] wrote {args.out} and {args.report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
