#!/usr/bin/env python3
"""Step 0B — learned review-value estimator (V̂θ) vs uncertainty baselines.

Trains on the HateXplain dev split (targets derived from the annotator distribution only) and
evaluates on test at matched review budgets. CPU-only; reads the feature artefacts produced by
`scripts/features.py`.

See notes/STEP0B_PREREG.md for the pre-registered protocol and kill criteria.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vera import data as hx  # noqa: E402
from vera import metrics as mt  # noqa: E402
from vera import review as rv  # noqa: E402

# uncertainty-only features (deployable from the detector alone)
U_FEATURES = ["entropy", "margin", "p_max", "mc_var_total", "prob_normal", "prob_offensive", "prob_hatespeech"]
# evidence features (attribution shape + surface-perturbation drift)
E_FEATURES = ["attr_top1_share", "attr_entropy", "attr_top15_mass", "attr_active_frac", "n_tokens", "instability"]
ALL_FEATURES = U_FEATURES + E_FEATURES


def load_split_features(path: Path, split: str) -> dict:
    """Load a feature artefact and attach the annotator-derived quantities for that split."""
    blob = json.loads(Path(path).read_text())
    items = hx.load_split(split)
    rows = blob["items"]
    if len(rows) != len(items) or [r["post_id"] for r in rows] != [it["post_id"] for it in items]:
        raise SystemExit(f"feature artefact for {split} is not aligned with the raw split")
    annotators = [it["annotators"] for it in items]
    probs = np.array([r["probs"] for r in rows], dtype=float)
    return {"raw": rows, "items": items, "annotators": annotators, "probs": probs}


def matrix(rows: list[dict], names: list[str]) -> np.ndarray:
    cols = []
    for name in names:
        if name.startswith("prob_"):
            j = hx.LABELS.index(name[5:])
            cols.append(np.array([r["probs"][j] for r in rows], dtype=float))
        else:
            cols.append(np.array([r[name] for r in rows], dtype=float))
    return np.column_stack(cols)


def group_mix(mask: np.ndarray, group: np.ndarray) -> dict:
    return {g: float((group[mask] == g).mean()) for g in sorted(set(group.tolist()))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default=str(ROOT / "results" / "features_dev.json"))
    ap.add_argument("--test", default=str(ROOT / "results" / "features_test.json"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "killtest.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "step0b.json"))
    ap.add_argument("--report", default=str(ROOT / "results" / "STEP0B_REPORT.md"))
    ap.add_argument("--bootstrap-iters", type=int, default=4000)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    seed = cfg["seed"]
    cost = rv.cost_matrix(cfg)

    dev = load_split_features(Path(args.dev), "dev")
    test = load_split_features(Path(args.test), "test")

    # targets: harm-weighted review value under the pluralistic reviewer
    dev_r = rv.review_value(dev["probs"], dev["annotators"], cost, draws=0, seed=seed)
    test_r = rv.review_value(test["probs"], test["annotators"], cost, draws=0, seed=seed)
    y_dev_dl, y_test_dl = dev_r["dL"], test_r["dL"]
    y_dev_pos, y_test_pos = (y_dev_dl > 0).astype(int), (y_test_dl > 0).astype(int)
    y_dev_flip = (dev_r["pred"] != dev_r["majority"]).astype(int)
    y_test_flip = (test_r["pred"] != test_r["majority"]).astype(int)

    X = {
        "U": (matrix(dev["raw"], U_FEATURES), matrix(test["raw"], U_FEATURES)),
        "E": (matrix(dev["raw"], E_FEATURES), matrix(test["raw"], E_FEATURES)),
        "ALL": (matrix(dev["raw"], ALL_FEATURES), matrix(test["raw"], ALL_FEATURES)),
    }

    def fit_reg(Xd, yd, Xt, linear=False):
        model = (
            make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=seed))
            if linear
            else HistGradientBoostingRegressor(
                max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                l2_regularization=1.0, random_state=seed,
            )
        )
        model.fit(Xd, yd)
        return model, np.asarray(model.predict(Xt), dtype=float)

    def fit_clf(Xd, yd, Xt):
        model = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=seed,
        )
        model.fit(Xd, yd)
        return model, model.predict_proba(Xt)[:, 1]

    preds: dict[str, np.ndarray] = {}
    for key, (Xd, Xt) in X.items():
        _, preds[f"V_reg_{key}"] = fit_reg(Xd, y_dev_dl, Xt)
        _, preds[f"V_cls_{key}"] = fit_clf(Xd, y_dev_pos, Xt)
    _, preds["V_reg_ALL_linear"] = fit_reg(X["ALL"][0], y_dev_dl, X["ALL"][1], linear=True)

    # control 1: shuffled targets must collapse
    rng = np.random.default_rng(seed)
    _, preds["shuffled_control"] = fit_reg(X["ALL"][0], rng.permutation(y_dev_dl), X["ALL"][1])
    # control 2: flip-target estimator — "review changes the decision" is not "review is worth it"
    _, preds["V_flip_ALL"] = fit_clf(X["ALL"][0], y_dev_flip, X["ALL"][1])

    # permutation importance on the classifier (test set, AUC)
    clf = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed
    )
    clf.fit(X["ALL"][0], y_dev_pos)
    perm = permutation_importance(
        clf, X["ALL"][1], y_test_pos, scoring="roc_auc", n_repeats=5, random_state=seed
    )
    importance = {
        name: {"mean": float(m), "sd": float(s)}
        for name, m, s in zip(ALL_FEATURES, perm.importances_mean, perm.importances_std)
    }

    # reference signals measured on test
    entropy = np.array([r["entropy"] for r in test["raw"]], dtype=float)
    margin_ = np.array([r["margin"] for r in test["raw"]], dtype=float)
    mc_total = np.array([r["mc_var_total"] for r in test["raw"]], dtype=float)
    amb = rv.ambiguity(test_r["p_ann"])
    rng2 = np.random.default_rng(seed)

    aucs = {
        "entropy": mt.auc(entropy, y_test_pos),
        "margin_low": mt.auc(-margin_, y_test_pos),
        "mc_dropout": mt.auc(mc_total, y_test_pos),
        "annotator_disagreement": mt.auc(amb, y_test_pos),
        "V_reg_U": mt.auc(preds["V_reg_U"], y_test_pos),
        "V_reg_E": mt.auc(preds["V_reg_E"], y_test_pos),
        "V_reg_ALL": mt.auc(preds["V_reg_ALL"], y_test_pos),
        "V_reg_ALL_linear": mt.auc(preds["V_reg_ALL_linear"], y_test_pos),
        "V_cls_ALL": mt.auc(preds["V_cls_ALL"], y_test_pos),
        "oracle_dL": mt.auc(y_test_dl, y_test_pos),
    }
    flip_aucs = {
        "entropy": mt.auc(entropy, y_test_flip),
        "V_cls_ALL": mt.auc(preds["V_cls_ALL"], y_test_flip),
        "V_flip_ALL": mt.auc(preds["V_flip_ALL"], y_test_flip),
    }

    signals = {
        "entropy": entropy,
        "margin_low": -margin_,
        "mc_dropout": mc_total,
        "V_reg_ALL": preds["V_reg_ALL"],
        "V_reg_U": preds["V_reg_U"],
        "V_cls_ALL": preds["V_cls_ALL"],
        "V_flip_ALL": preds["V_flip_ALL"],
        "shuffled_control": preds["shuffled_control"],
        "annotator_disagreement": amb,
        "oracle_dL": y_test_dl,
        "random": rng2.random(len(y_test_dl)),
    }
    gains = {
        b: mt.bootstrap_gain(y_test_dl, signals, b, iters=args.bootstrap_iters, seed=seed)
        for b in cfg["budgets"]
    }

    # routing of the learned estimator vs entropy at 10%
    groups = np.array(
        [
            ("low" if a <= np.median(amb) else "high") + ("_correct" if p == m else "_wrong")
            for a, p, m in zip(amb, test_r["pred"], test_r["majority"])
        ]
    )
    total_pos = float(np.clip(y_test_dl, 0, None).sum())
    routing = {}
    for name in ("entropy", "V_reg_ALL", "V_flip_ALL", "oracle_dL", "random"):
        b = int(round(0.1 * len(y_test_dl)))
        sel = mt.order_by_signal(signals[name])[:b]
        routing[name] = {
            "gain_per_slot": float(y_test_dl[sel].mean()),
            "wasted_share": float((y_test_dl[sel] <= 0).mean()),
            "captured_positive_share": float(np.clip(y_test_dl[sel], 0, None).sum() / total_pos),
            "group_mix": group_mix(np.isin(np.arange(len(y_test_dl)), sel), groups),
        }

    g10 = gains[0.1]
    auc_gain_all = float(aucs["V_reg_ALL"] - aucs["entropy"])
    auc_gain_U = float(aucs["V_reg_U"] - aucs["entropy"])
    criteria = {
        "auc_gain_V_reg_ALL_vs_entropy": auc_gain_all,
        "auc_gain_V_cls_ALL_vs_entropy": float(aucs["V_cls_ALL"] - aucs["entropy"]),
        "auc_gain_V_reg_U_vs_entropy": auc_gain_U,
        "gain_gain_at_10pct_V_reg_ALL_vs_entropy": float(
            g10["V_reg_ALL"]["diff_vs_ref"]
        ),
        "mde_at_10pct_V_reg_ALL_vs_entropy": float(g10["V_reg_ALL"]["mde"]),
        "shuffled_control_auc": mt.auc(preds["shuffled_control"], y_test_pos),
        "evidence_features_add_auc": float(aucs["V_reg_ALL"] - aucs["V_reg_U"]),
        "flip_target_auc_dL_positive": mt.auc(preds["V_flip_ALL"], y_test_pos),
        "flip_target_gain_at_10pct": float(g10["V_flip_ALL"]["gain"]),
    }
    gain_best = float(g10["V_reg_ALL"]["gain"])
    kill = (
        criteria["auc_gain_V_reg_ALL_vs_entropy"] < 0.05
        and criteria["gain_gain_at_10pct_V_reg_ALL_vs_entropy"]
        <= criteria["mde_at_10pct_V_reg_ALL_vs_entropy"]
    )
    revise = (not kill) and criteria["evidence_features_add_auc"] < 0.01 and auc_gain_U >= 0.05
    verdict = "KILL" if kill else ("REVISE (win comes from uncertainty features)" if revise else "GO")
    criteria["verdict"] = verdict
    criteria["n_dev"], criteria["n_test"] = len(dev["raw"]), len(test["raw"])

    lines = [
        "# VERA Step 0B — learned review-value estimator",
        "",
        "```",
        f"V̂θ trained on dev (n={len(dev['raw'])}, annotator-derived harm-weighted review value),",
        f"evaluated on test (n={len(test['raw'])}); budgets {cfg['budgets']}.",
        "",
        "AUC(dL > 0):  " + ", ".join(f"{k}={v:.3f}" for k, v in aucs.items()),
        "AUC(review changes decision):  " + ", ".join(f"{k}={v:.3f}" for k, v in flip_aucs.items()),
        "",
    ]
    for b in cfg["budgets"]:
        lines.append(f"gain per slot @ {b:.0%}:")
        for k, v in gains[b].items():
            if k == "entropy":
                lines.append(f"  {k:24s} {v['gain']:+.3f} CI[{v['ci_low']:+.3f},{v['ci_high']:+.3f}]")
            else:
                lines.append(
                    f"  {k:24s} {v['gain']:+.3f} CI[{v['ci_low']:+.3f},{v['ci_high']:+.3f}]"
                    f"  d={v['diff_vs_ref']:+.3f} CI[{v['diff_ci_low']:+.3f},{v['diff_ci_high']:+.3f}]"
                    f" MDE={v['mde']:.3f} P(>ref)={v['p_gt_ref']:.2f}"
                )
        lines.append("")
    lines.append("routing @10%:")
    for k, v in routing.items():
        mix = " ".join(f"{name}={share:.2f}" for name, share in sorted(v["group_mix"].items()))
        lines.append(
            f"  {k:16s} gain/slot={v['gain_per_slot']:+.3f} wasted={v['wasted_share']:.1%}"
            f" captured={v['captured_positive_share']:.1%}  [{mix}]"
        )
    lines.append("")
    lines.append("permutation importance (classifier, AUC on test):")
    for name, v in sorted(importance.items(), key=lambda kv: -kv[1]["mean"]):
        lines.append(f"  {name:20s} {v['mean']:+.4f} ± {v['sd']:.4f}")
    lines.append("")
    lines.append(f"VERDICT: {verdict}")
    lines.append("")
    lines.append("criteria:")
    for k, v in criteria.items():
        lines.append(f"  {k} = {v}")
    lines.append("```")
    Path(args.report).write_text("\n".join(lines) + "\n")

    out = {
        "config": cfg,
        "n_dev": len(dev["raw"]),
        "n_test": len(test["raw"]),
        "aucs": aucs,
        "flip_aucs": flip_aucs,
        "gains": gains,
        "routing": routing,
        "importance": importance,
        "criteria": criteria,
        "verdict": verdict,
        "correlations_test": {
            "spearman_V_reg_ALL_vs_entropy": mt.spearman(preds["V_reg_ALL"], entropy),
            "spearman_V_cls_ALL_vs_entropy": mt.spearman(preds["V_cls_ALL"], entropy),
            "spearman_V_cls_ALL_vs_ml_entropy": mt.spearman(preds["V_cls_ALL"], mc_total),
        },
    }
    Path(args.out).write_text(json.dumps(out))
    print("\n".join(lines))
    print(f"[done] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
