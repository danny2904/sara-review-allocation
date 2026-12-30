#!/usr/bin/env python3
"""Step 0D — confirmation runs for the Step 0C result under the amended decision rule.

Four configurations, all CPU-only and reusing the Step 0B/0C feature artefacts:

  A  primary, as pre-registered: train on dev, evaluate on test, pluralistic reviewer target
  B  swap-fold: train on test, evaluate on dev (different sample, same recipe)
  C  target robustness: consensus reviewer target, and a different cost asymmetry (5:1)
  D  estimator-seed robustness: five estimator seeds trained on dev, evaluated on test

Amended rule (see notes/STEP0C_PREREG.md): primary endpoint = gain/slot at 5%/10% beyond the paired
MDE; AUC gain is secondary and reported but not a kill.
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

from vera import data as hx  # noqa: E402
from vera import metrics as mt  # noqa: E402
from vera import review as rv  # noqa: E402

U_FEATURES = ["entropy", "margin", "p_max", "mc_var_total", "prob_normal", "prob_offensive", "prob_hatespeech"]
D_FEATURES = ["ens_js_mean", "ens_js_max", "ens_vote_entropy", "ens_agree_primary", "ens_prob_hs_std", "ens_mean_pmax"]
R_FEATURES = ["rt_js_mean", "rt_js_max", "rt_pred_match", "rt_entropy_delta", "rt_pmax_delta", "rt_len_ratio"]
K_FEATURES = ["knn_sim_top1", "knn_agree_10", "knn_agree_25", "knn_agree_50",
              "knn_margin_10", "knn_margin_25", "knn_margin_50"]
ALL_FEATURES = U_FEATURES + D_FEATURES + R_FEATURES + K_FEATURES


def load_split(split: str) -> dict:
    base = json.loads((ROOT / "results" / f"features_{split}.json").read_text())
    fam = json.loads((ROOT / "results" / f"features_c_{split}.json").read_text())
    items = hx.load_split(split)
    if [r["post_id"] for r in base["items"]] != [it["post_id"] for it in items]:
        raise SystemExit(f"features_{split}.json not aligned")
    if [r["post_id"] for r in fam["items"]] != [it["post_id"] for it in items]:
        raise SystemExit(f"features_c_{split}.json not aligned")
    rows = []
    for b, c in zip(base["items"], fam["items"]):
        row = dict(b)
        row.update({k: v for k, v in c.items() if k != "post_id"})
        rows.append(row)
    return {"rows": rows, "annotators": [it["annotators"] for it in items],
            "probs": np.array([r["probs"] for r in base["items"]], dtype=float)}


def matrix(rows, names):
    cols = []
    for name in names:
        if name.startswith("prob_"):
            cols.append(np.array([r["probs"][hx.LABELS.index(name[5:])] for r in rows], dtype=float))
        else:
            cols.append(np.array([r[name] for r in rows], dtype=float))
    return np.column_stack(cols)


def fit_predict(rows_train, y_train, rows_eval, seed=42):
    Xa = matrix(rows_train, ALL_FEATURES)
    Xb = matrix(rows_eval, ALL_FEATURES)
    m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                      l2_regularization=1.0, random_state=seed)
    m.fit(Xa, y_train)
    return np.asarray(m.predict(Xb), dtype=float)


def gains_for(y_value: np.ndarray, signals: dict[str, np.ndarray], budgets, iters=4000, seed=42):
    return {b: mt.bootstrap_gain(y_value, signals, b, iters=iters, seed=seed) for b in budgets}


def summarise(name: str, y_value: np.ndarray, signals: dict, budgets, aucs: dict) -> dict:
    g = gains_for(y_value, signals, budgets)
    out = {"config": name, "n": len(y_value), "aucs": aucs, "gains": {}}
    for b in budgets:
        row = g[b]
        out["gains"][str(b)] = {
            k: {"gain": row[k]["gain"],
                "diff_vs_entropy": row[k].get("diff_vs_ref"),
                "ci": [row[k].get("diff_ci_low"), row[k].get("diff_ci_high")],
                "mde": row[k].get("mde"),
                "p_gt_ref": row[k].get("p_gt_ref")}
            for k in ("entropy", "V_reg_ALL", "oracle_dL")
        }
        out["gains"][str(b)]["headroom_closed_V_reg_ALL"] = float(
            (row["V_reg_ALL"]["gain"] - row["entropy"]["gain"])
            / (row["oracle_dL"]["gain"] - row["entropy"]["gain"])
        )
    crit = {}
    for b in budgets:
        d = out["gains"][str(b)]["V_reg_ALL"]
        if d["diff_vs_entropy"] is None:
            continue
        crit[str(b)] = bool(d["diff_vs_entropy"] > 0 and d["diff_vs_entropy"] > d["mde"])
    out["primary_endpoint_pass"] = crit
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "killtest.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "step0d.json"))
    ap.add_argument("--report", default=str(ROOT / "results" / "STEP0D_REPORT.md"))
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    seed = cfg["seed"]
    budgets = cfg["budgets"]
    dev, test = load_split("dev"), load_split("test")

    cost = rv.cost_matrix(cfg)
    cost_5to1 = cost.copy()
    idx = {lab: i for i, lab in enumerate(hx.LABELS)}
    cost_5to1[idx["normal"], idx["hatespeech"]] = 5.0  # missed hate speech 10 -> 5 (asymmetry 2.5:1)
    cost_5to1[idx["offensive"], idx["hatespeech"]] = 2.0

    def targets(ds, c, kind="pluralistic"):
        r = rv.review_value(ds["probs"], ds["annotators"], c, draws=0, seed=seed)
        if kind == "consensus":
            return r["dL_consensus"], r["pred"], r["majority"]
        return r["dL"], r["pred"], r["majority"]

    dev_dl, dev_pred, dev_maj = targets(dev, cost)
    test_dl, test_pred, test_maj = targets(test, cost)
    dev_dl_cons, _, _ = targets(dev, cost, "consensus")
    test_dl_cons, _, _ = targets(test, cost, "consensus")
    dev_dl_alt, _, _ = targets(dev, cost_5to1)
    test_dl_alt, _, _ = targets(test, cost_5to1)

    ent_dev = np.array([r["entropy"] for r in dev["rows"]], dtype=float)
    ent_test = np.array([r["entropy"] for r in test["rows"]], dtype=float)

    results = []

    # A — primary, as pre-registered (dev -> test, pluralistic)
    vA = fit_predict(dev["rows"], dev_dl, test["rows"], seed=seed)
    results.append(summarise("A_dev_to_test_pluralistic", test_dl,
                             {"entropy": ent_test, "V_reg_ALL": vA, "oracle_dL": test_dl}, budgets,
                             {"entropy": mt.auc(ent_test, test_dl > 0), "V_reg_ALL": mt.auc(vA, test_dl > 0)}))

    # B — swap-fold (test -> dev, pluralistic)
    vB = fit_predict(test["rows"], test_dl, dev["rows"], seed=seed)
    results.append(summarise("B_swapfold_test_to_dev", dev_dl,
                             {"entropy": ent_dev, "V_reg_ALL": vB, "oracle_dL": dev_dl}, budgets,
                             {"entropy": mt.auc(ent_dev, dev_dl > 0), "V_reg_ALL": mt.auc(vB, dev_dl > 0)}))

    # C1/C2 — target robustness on the primary direction
    vC1 = fit_predict(dev["rows"], dev_dl_cons, test["rows"], seed=seed)
    results.append(summarise("C1_dev_to_test_consensus_target", test_dl_cons,
                             {"entropy": ent_test, "V_reg_ALL": vC1, "oracle_dL": test_dl_cons}, budgets,
                             {"entropy": mt.auc(ent_test, test_dl_cons > 0),
                              "V_reg_ALL": mt.auc(vC1, test_dl_cons > 0)}))
    vC2 = fit_predict(dev["rows"], dev_dl_alt, test["rows"], seed=seed)
    results.append(summarise("C2_dev_to_test_cost_5to1", test_dl_alt,
                             {"entropy": ent_test, "V_reg_ALL": vC2, "oracle_dL": test_dl_alt}, budgets,
                             {"entropy": mt.auc(ent_test, test_dl_alt > 0),
                              "V_reg_ALL": mt.auc(vC2, test_dl_alt > 0)}))

    # D — estimator-seed robustness (dev -> test, pluralistic)
    seeds = [42, 7, 13, 101, 2024]
    per_seed = []
    for s in seeds:
        v = fit_predict(dev["rows"], dev_dl, test["rows"], seed=s)
        g = mt.bootstrap_gain(test_dl, {"entropy": ent_test, "V_reg_ALL": v, "oracle_dL": test_dl},
                              0.1, iters=1000, seed=s)
        per_seed.append({
            "seed": s,
            "gain": g["V_reg_ALL"]["gain"],
            "diff_vs_entropy": g["V_reg_ALL"]["diff_vs_ref"],
            "ci": [g["V_reg_ALL"]["diff_ci_low"], g["V_reg_ALL"]["diff_ci_high"]],
            "mde": g["V_reg_ALL"]["mde"],
            "auc": mt.auc(v, test_dl > 0),
        })
    seed_summary = {
        "seeds": seeds,
        "gain_mean": float(np.mean([p["gain"] for p in per_seed])),
        "gain_sd": float(np.std([p["gain"] for p in per_seed], ddof=1)),
        "diff_mean": float(np.mean([p["diff_vs_entropy"] for p in per_seed])),
        "diff_min": float(np.min([p["diff_vs_entropy"] for p in per_seed])),
        "auc_mean": float(np.mean([p["auc"] for p in per_seed])),
        "n_pass_mde": int(sum(p["diff_vs_entropy"] > p["mde"] for p in per_seed)),
        "per_seed": per_seed,
        "entropy_gain": float(mt.bootstrap_gain(test_dl, {"entropy": ent_test, "V_reg_ALL": vA,
                                                          "oracle_dL": test_dl}, 0.1,
                                                iters=1000, seed=seed)["entropy"]["gain"]),
    }

    lines = ["# VERA Step 0D — confirmation of the Step 0C result", "", "```",
             "Amended rule: primary endpoint = gain/slot @5%/10% beyond the paired MDE.", ""]
    for r in results:
        lines.append(f"[{r['config']}] n={r['n']}  AUC entropy={r['aucs']['entropy']:.3f} "
                     f"V_reg_ALL={r['aucs']['V_reg_ALL']:.3f}")
        for b in budgets:
            g = r["gains"][str(b)]
            lines.append(f"  @{b:.0%} entropy={g['entropy']['gain']:+.3f} "
                         f"V={g['V_reg_ALL']['gain']:+.3f} d={g['V_reg_ALL']['diff_vs_entropy']:+.3f} "
                         f"CI{['%.3f' % x for x in g['V_reg_ALL']['ci']]} MDE={g['V_reg_ALL']['mde']:.3f} "
                         f"P={g['V_reg_ALL']['p_gt_ref']:.2f} headroom={g['headroom_closed_V_reg_ALL']:+.1%} "
                         f"oracle={g['oracle_dL']['gain']:+.3f}")
        lines.append(f"  primary endpoint pass @budgets: {r['primary_endpoint_pass']}")
        lines.append("")
    lines.append("[D_seed_robustness @10%] " + json.dumps(seed_summary, indent=1))
    lines.append("```")
    Path(args.report).write_text("\n".join(lines) + "\n")
    Path(args.out).write_text(json.dumps({"results": results, "seed_robustness": seed_summary}))
    print("\n".join(lines))
    print(f"[done] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
