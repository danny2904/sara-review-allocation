#!/usr/bin/env python3
"""m2_decision_policy.py — decision-policy control: re-thresholded and zero-review comparators
(revision plan §4, M2) plus the class-weight intercept audit (§4.2) and the duplicate audit of the
one-feature plug-in rows (§5.3).

What it computes, per corpus and on the same test split and cost matrix as the paper's tables:

1. Decision policies  -- the classifier's default decision (argmax), re-thresholded at the cost
   threshold f* on the raw probability, re-thresholded at f* on the temperature-calibrated
   probability, and the threshold selected on the dev split for total harm.
   For each: prevalence, predicted-positive rate, FPR, FNR, accuracy, and total harm with NO review
   (mean L_model(d; p_ann)), i.e. the zero-budget comparator.

2. Review allocation on top of each policy -- entropy, the deployable estimator V_reg(U+D) refit on
   the policy's own target, V_linear, the calibrated plug-in, L_model(d) itself, the oracle and a
   random rule. Reported as total harm = mean L_model(d) - (k/n) * mean_{top-k} dL(d), at budgets
   5 / 10 / 20 % (point), with the paired bootstrap at the 10 % budget.

3. Class-weight audit -- the training class weights and the implied probability threshold of a
   weighted cross-entropy model (p_w = 0.5 corresponds to p = w0/(w0+w1), the training prevalence),
   beside the cost threshold f*.

4. Duplicate audit -- top-10 % set overlap (sha1 of the sorted item ids) between the one-feature
   plug-in rows that the referee read as duplicates (calibrated vs Platt vs L_model(pred) on MHS;
   calibrated vs Platt on HateXplain).

  python scripts/m2_decision_policy.py --out numbers/M2_DECISION_POLICY.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from vera import metrics as mt  # noqa: E402
import d3_baselines as d3  # noqa: E402

EPS = 1e-12
FSTAR = d3.FSTAR
BUDGETS = ("0.05", "0.1", "0.2")


def _topk_hash(rows: list[dict], idx: np.ndarray, id_key: str) -> str:
    ids = sorted(str(rows[i][id_key]) for i in idx)
    return hashlib.sha1("|".join(ids).encode()).hexdigest()[:16]


def _metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    tp = float(((pred == 1) & (y == 1)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    tn = float(((pred == 0) & (y == 0)).sum())
    return {"accuracy": (tp + tn) / max(tp + fp + fn + tn, 1), "pred_pos_rate": (tp + fp) / len(y),
            "fpr": fp / max(fp + tn, 1), "fnr": fn / max(fn + tp, 1),
            "tpr": tp / max(tp + fn, 1), "prevalence": float(y.mean()), "n": int(len(y))}


def _loss_model_bin(f: np.ndarray, d: np.ndarray, cost: np.ndarray) -> np.ndarray:
    cfn, cfp = cost[0, 1], cost[1, 0]
    return np.where(d == 0, cfn * f, cfp * (1.0 - f))


def _lreview_bin(f: np.ndarray, cost: np.ndarray) -> np.ndarray:
    return (cost[0, 1] + cost[1, 0]) * f * (1.0 - f)


def run_binary(name: str, cache: dict) -> dict:
    splits = d3.load_binary(name)
    dev, test = splits["dev"], splits["test"]
    cost = test["cost"]
    cfg = json.loads((ROOT / "configs" / "step1_cc.json").read_text())
    out: dict = {"n_dev": int(len(dev["y"])), "n_test": int(len(test["y"])), "cost": cost.tolist()}
    p_dev_raw = dev["probs"][:, 1]
    p_te_raw = test["probs"][:, 1]
    # calibration fitted on dev (majority label)
    T = d3.fit_temperature_binary(p_dev_raw, dev["majority"])
    p_dev = d3.apply_temp_binary(p_dev_raw, T)
    p_te = d3.apply_temp_binary(p_te_raw, T)
    platt_dev = d3.apply_platt(p_dev_raw, dev["majority"], p_dev_raw)
    platt_te = d3.apply_platt(p_dev_raw, dev["majority"], p_te_raw)
    out["calibration"] = {"temperature": T, "platt_dev_nll": float(
        -np.mean(dev["majority"] * np.log(np.clip(platt_dev, EPS, 1)) + (1 - dev["majority"]) * np.log(np.clip(1 - platt_dev, EPS, 1))))}

    # candidate thresholds on the raw probability (dev-selected for total harm)
    def harm_dev_thresh(t: float) -> float:
        d = (p_dev_raw >= t).astype(int)
        return float(_loss_model_bin(dev["f"], d, cost).mean())

    grid = np.unique(np.quantile(p_dev_raw, np.linspace(0.5, 0.999, 200)))
    t_dev_opt = float(grid[int(np.argmin([harm_dev_thresh(t) for t in grid]))])

    policies = {
        "argmax": (dev["pred"], test["pred"]),
        "threshold_fstar_raw": ((p_dev_raw >= FSTAR).astype(int), (p_te_raw >= FSTAR).astype(int)),
        "threshold_fstar_calibrated": ((p_dev >= FSTAR).astype(int), (p_te >= FSTAR).astype(int)),
        "threshold_dev_optimal": ((p_dev_raw >= t_dev_opt).astype(int), (p_te_raw >= t_dev_opt).astype(int)),
    }
    out["dev_optimal_threshold_raw_p"] = t_dev_opt

    y_te = test["majority"]
    lrev_te = _lreview_bin(test["f"], cost)
    lrev_dev = _lreview_bin(dev["f"], cost)
    Xd, Xt = dev["X"]["UD"], test["X"]["UD"]
    S_d = np.array([r["entropy"] for r in dev["rows"]], dtype=float)
    S_t = np.array([r["entropy"] for r in test["rows"]], dtype=float)
    rng = np.random.default_rng(42)

    pol_out = {}
    for pname, (d_dev, d_te) in policies.items():
        lm_dev = _loss_model_bin(dev["f"], d_dev, cost)
        lm_te = _loss_model_bin(test["f"], d_te, cost)
        dl_dev = lm_dev - lrev_dev
        dl_te = lm_te - lrev_te
        # signals for this policy
        reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                            l2_regularization=1.0, random_state=42).fit(Xd, dl_dev)
        v_reg = reg.predict(Xt)
        lin = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xd, dl_dev)
        v_lin = lin.predict(Xt)
        cfn, cfp = cost[0, 1], cost[1, 0]

        def plug(f, pred):
            return np.where(pred == 0, f * (cfn + cfp) * (f - FSTAR), (1.0 - f) * (cfn + cfp) * (FSTAR - f))

        sig = {
            "entropy": S_t,
            "V_reg_ud": v_reg,
            "V_linear_ud": v_lin,
            "plugin_calibrated": plug(p_te, d_te),
            "lmodel_calibrated": np.where(d_te == 0, p_te * cfn, (1.0 - p_te) * cfp),
            "L_model_oracle_f": lm_te,          # uses the annotation fraction: annotation-informed diagnostic
            "random": rng.random(len(dl_te)),
        }
        base_harm = float(lm_te.mean())
        block = {"decision_metrics": _metrics(d_te, y_te),
                 "total_harm_no_review": base_harm,
                 "mean_dL": float(dl_te.mean()), "share_dL_negative": float((dl_te < 0).mean()),
                 "budgets": {}}
        for b in BUDGETS:
            k = mt.budget_items(len(dl_te), float(b))
            entry = {"budget": b, "k": k, "total_harm": {}, "gain": {}}
            for sname, s in sig.items():
                order = np.argsort(-s, kind="stable")
                g = float(dl_te[order[:k]].mean())
                entry["gain"][sname] = g
                entry["total_harm"][sname] = base_harm - (k / len(dl_te)) * g
            # oracle: the best k items by the target itself
            g_or = float(np.sort(dl_te)[::-1][:k].mean())
            entry["gain"]["oracle"] = g_or
            entry["total_harm"]["oracle"] = base_harm - (k / len(dl_te)) * g_or
            block["budgets"][b] = entry
        # paired bootstrap at 10%: V_reg vs entropy, on total harm (same as -gain difference scaled)
        res = mt.bootstrap_gain(dl_te, {"entropy": S_t, "V_reg_ud": v_reg, "V_linear_ud": v_lin},
                                budget_frac=0.1, iters=2000, seed=42)
        block["bootstrap_10"] = res
        block["top10_hash"] = {s: _topk_hash(test["rows"], np.argsort(-sig[s], kind="stable")[: mt.budget_items(len(dl_te), 0.1)],
                                             "post_id" if "post_id" in test["rows"][0] else "rev_id")
                               for s in ("entropy", "V_reg_ud", "V_linear_ud", "plugin_calibrated",
                                         "lmodel_calibrated", "L_model_oracle_f")}
        pol_out[pname] = block
    out["policies"] = pol_out

    # ---- class-weight audit: inverse-frequency weights w_y = 1 / (2 * pi_y)
    train_pos = {"cc": 0.079, "detox": 0.11598670735275676, "mhs": 0.3046048891415577}[name]
    w0, w1 = 1.0 / (2.0 * (1.0 - train_pos)), 1.0 / (2.0 * train_pos)
    out["class_weights"] = {
        "train_pos_rate": train_pos, "w0": w0, "w1": w1,
        "source": "rule w_y = 1/(2 pi_y) on the training split (Detox artefact states [0.5656, 4.3108] for pi=0.116)",
        "logit_shift_log_w1_over_w0": float(np.log(w1 / w0)),
        "implied_probability_at_model_output_half": float(w0 / (w0 + w1)),
        "cost_threshold_fstar": FSTAR,
    }
    # measured operating point of the recorded decision on the test split
    out["class_weights"]["recorded_pred_pos_rate_test"] = float(test["pred"].mean())

    # ---- duplicate audit: top-10% sets of the one-feature plug-in rows
    k10 = mt.budget_items(len(p_te), 0.1)
    cfn, cfp = cost[0, 1], cost[1, 0]
    id_key = "post_id" if "post_id" in test["rows"][0] else "rev_id"
    scores = {
        "plugin_calibrated": np.where(test["pred"] == 0, p_te * (cfn + cfp) * (p_te - FSTAR),
                                      (1 - p_te) * (cfn + cfp) * (FSTAR - p_te)),
        "plugin_platt": np.where(test["pred"] == 0, platt_te * (cfn + cfp) * (platt_te - FSTAR),
                                 (1 - platt_te) * (cfn + cfp) * (FSTAR - platt_te)),
        "lmodel_calibrated": np.where(test["pred"] == 0, p_te * cfn, (1.0 - p_te) * cfp),
        "plugin_ens": np.where(test["pred"] == 0, test["p_bar"][:, 1] * (cfn + cfp) * (test["p_bar"][:, 1] - FSTAR),
                               (1 - test["p_bar"][:, 1]) * (cfn + cfp) * (FSTAR - test["p_bar"][:, 1])),
    }
    rows10, sets = {}, {}
    for label, score in scores.items():
        idx = np.argsort(-score, kind="stable")[:k10]
        sets[label] = set(idx.tolist())
        rows10[label] = {"hash": _topk_hash(test["rows"], idx, id_key), "gain": float(test["y"][idx].mean())}
    pairs = {}
    labels = list(rows10)
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            inter = len(sets[a] & sets[b])
            pairs[f"{a}__vs__{b}"] = {"same_top10_set": rows10[a]["hash"] == rows10[b]["hash"],
                                      "overlap": inter / k10}
    out["duplicate_audit"] = {"rows": rows10, "pairs": pairs}
    return out


def run_hx() -> dict:
    """HateXplain: argmax vs Bayes-expected-loss decision under the calibrated 3-class distribution."""
    import hx_ceiling as hc  # noqa: E402
    import vera.review as rv  # noqa: E402

    cfg = json.loads((ROOT / "configs" / "killtest.json").read_text())
    cost = rv.cost_matrix(cfg)
    dev, test = hc.load_split("dev"), hc.load_split("test")
    out: dict = {"n_dev": len(dev["rows"]), "n_test": len(test["rows"]), "cost": cost.tolist()}
    # temperature fitted on the dev majority labels argmax(p_ann + tie-break), the convention of
    # d3_baselines.build_signals (the deployable-tier table). Fitting it on argmax(probs) — the
    # model's own prediction — drove T to the 0.3 boundary and made the expected-loss rule of
    # Table 10 inconsistent with the calibrated plug-in of Table 5 (fixed 2026-12-29, round 2).
    _hx_d3 = d3.load_hx()
    T = d3.fit_temperature_kclass(_hx_d3["dev"]["probs"], _hx_d3["dev"]["majority"])

    def temp_k(P):
        z = np.log(np.clip(P, EPS, 1.0)) / T
        z -= z.max(axis=1, keepdims=True)
        return np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)

    policies = {
        "argmax": None,
        "expected_loss_calibrated": None,
    }
    r_dev = rv.review_value(dev["probs"], dev["annotators"], cost, draws=0, seed=42)
    r_te = rv.review_value(test["probs"], test["annotators"], cost, draws=0, seed=42)
    cal_dev = temp_k(dev["probs"])
    cal_te = temp_k(test["probs"])
    # expected-loss decision under the calibrated distribution: argmin_l sum_y p(y) cost(l, y)
    d_dev_el = np.argmin(cal_dev @ cost.T, axis=1)
    d_te_el = np.argmin(cal_te @ cost.T, axis=1)

    def loss_model(P, d):
        return (P @ cost.T)[np.arange(len(d)), d]

    L = (cal_dev @ cost.T).mean(axis=1)  # not used
    out["calibration"] = {"temperature": T}
    pol_out = {}
    for pname, (d_dev, d_te) in {"argmax": (r_dev["pred"], r_te["pred"]),
                                 "expected_loss_calibrated": (d_dev_el, d_te_el)}.items():
        # reviewer loss from the empirical annotator distribution (as in the paper)
        lrev_dev = np.einsum("ni,ij,nj->n", r_dev["p_ann"], cost, r_dev["p_ann"])
        lrev_te = np.einsum("ni,ij,nj->n", r_te["p_ann"], cost, r_te["p_ann"])
        # L_model(d; p_ann) = sum_y p_ann(y) cost(d, y)
        lm_dev = (r_dev["p_ann"] @ cost.T)[np.arange(len(d_dev)), d_dev]
        lm_te = (r_te["p_ann"] @ cost.T)[np.arange(len(d_te)), d_te]
        dl_dev, dl_te = lm_dev - lrev_dev, lm_te - lrev_te
        Xd = hc.matrix(dev["rows"], d3.U_HX + d3.D_HX)
        Xt = hc.matrix(test["rows"], d3.U_HX + d3.D_HX)
        reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                            l2_regularization=1.0, random_state=42).fit(Xd, dl_dev)
        v = reg.predict(Xt)
        S_t = np.array([r["entropy"] for r in test["rows"]], dtype=float)
        base = float(lm_te.mean())
        blk = {"total_harm_no_review": base, "mean_dL": float(dl_te.mean()), "budgets": {}}
        for b in BUDGETS:
            k = mt.budget_items(len(dl_te), float(b))
            g_s = float(dl_te[np.argsort(-S_t)[:k]].mean())
            g_v = float(dl_te[np.argsort(-v)[:k]].mean())
            g_or = float(np.sort(dl_te)[::-1][:k].mean())
            blk["budgets"][b] = {"total_harm": {"entropy": base - k / len(dl_te) * g_s,
                                                "V_reg_ud": base - k / len(dl_te) * g_v,
                                                "oracle": base - k / len(dl_te) * g_or},
                                 "gain": {"entropy": g_s, "V_reg_ud": g_v, "oracle": g_or}}
        pol_out[pname] = blk
    out["policies"] = pol_out
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "M2_DECISION_POLICY.json"))
    ap.add_argument("--corpora", default="cc,detox,mhs,hx")
    args = ap.parse_args()
    report = {"stage": "revision-20261218-M2", "f_star": FSTAR, "corpora": {}}
    for name in [c.strip() for c in args.corpora.split(",")]:
        print(f"[{name}] start", flush=True)
        report["corpora"][name] = run_hx() if name == "hx" else run_binary(name, {})
        print(f"[{name}] done", flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
