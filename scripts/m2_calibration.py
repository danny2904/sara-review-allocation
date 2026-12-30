#!/usr/bin/env python3
"""m2_calibration.py — calibration report on the held-out test split (revision plan §5.1, M2).

For every corpus, three calibrators are fitted on the dev split and frozen:
  raw        the primary model's probability as produced
  temperature  single temperature on the log-odds (binary) or the softmax (K-class)
  platt      logistic regression on logit(p) (binary only; K-class: vector scaling)
Test-side quantities: equal-frequency reliability bins (15), ECE, Brier, log loss, calibration
slope and intercept (logistic fit of y on logit(p)), classwise Brier for the K-class corpus, and the
decision performance at the cost threshold f* (accuracy, FPR, FNR, expected harm).

  python scripts/m2_calibration.py --out numbers/CALIBRATION_REPORT.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import d3_baselines as d3  # noqa: E402

EPS = 1e-12
FSTAR = d3.FSTAR


def ece_bins(p: np.ndarray, y: np.ndarray, nbins: int = 15) -> dict:
    """Equal-frequency bins on the confidence p (top-label confidence for the binary case)."""
    order = np.argsort(p, kind="stable")
    chunks = np.array_split(order, nbins)
    rows = []
    ece = 0.0
    for ch in chunks:
        if len(ch) == 0:
            continue
        conf = float(p[ch].mean())
        acc = float(y[ch].mean())
        w = len(ch) / len(p)
        ece += w * abs(conf - acc)
        rows.append({"n": int(len(ch)), "mean_confidence": conf, "empirical_rate": acc})
    return {"ece": float(ece), "bins": rows}


def logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def slope_intercept(p: np.ndarray, y: np.ndarray) -> dict:
    z = np.log(np.clip(p, EPS, 1 - EPS) / np.clip(1 - p, EPS, 1 - EPS)).reshape(-1, 1)
    m = LogisticRegression(C=1e9, max_iter=2000, solver="lbfgs").fit(z, y)
    return {"slope": float(m.coef_[0][0]), "intercept": float(m.intercept_[0])}


def binary_block(p: np.ndarray, y: np.ndarray, f: np.ndarray, cost: np.ndarray) -> dict:
    pred = (p >= FSTAR).astype(int)
    cfn, cfp = cost[0, 1], cost[1, 0]
    lm = np.where(pred == 0, cfn * f, cfp * (1 - f)).mean()
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": logloss(p, y),
        "slope_intercept": slope_intercept(p, y),
        "ece": ece_bins(p, y),
        "at_fstar": {
            "pred_pos_rate": float(pred.mean()), "tpr": float(((pred == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)),
            "fpr": float(((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)),
            "accuracy": float((pred == y).mean()), "expected_harm_no_review": float(lm),
        },
    }


def run_binary(name: str) -> dict:
    splits = d3.load_binary(name)
    dev, test = splits["dev"], splits["test"]
    cost = test["cost"]
    y_dev, y_te = dev["majority"], test["majority"]
    p_dev, p_te = dev["probs"][:, 1], test["probs"][:, 1]
    T = d3.fit_temperature_binary(p_dev, y_dev)
    p_dev_t, p_te_t = d3.apply_temp_binary(p_dev, T), d3.apply_temp_binary(p_te, T)
    p_dev_p = d3.apply_platt(p_dev, y_dev, p_dev)
    p_te_p = d3.apply_platt(p_dev, y_dev, p_te)
    out = {"n_dev": int(len(y_dev)), "n_test": int(len(y_te)),
           "prevalence_test": float(y_te.mean()), "temperature": T,
           "calibrators": {
               "raw": binary_block(p_te, y_te, test["f"], cost),
               "temperature": binary_block(p_te_t, y_te, test["f"], cost),
               "platt": binary_block(p_te_p, y_te, test["f"], cost),
           }}
    # the model's own recorded decision, for reference
    pred = test["pred"]
    out["recorded_pred"] = {"pred_pos_rate": float(pred.mean()),
                            "accuracy": float((pred == y_te).mean()),
                            "fpr": float(((pred == 1) & (y_te == 0)).sum() / max((y_te == 0).sum(), 1)),
                            "fnr": float(((pred == 0) & (y_te == 1)).sum() / max((y_te == 1).sum(), 1))}
    return out


def run_hx() -> dict:
    import hx_ceiling as hc  # noqa: E402
    import vera.data as hxd  # noqa: E402
    import vera.review as rv  # noqa: E402

    cfg = json.loads((ROOT / "configs" / "killtest.json").read_text())
    cost = rv.cost_matrix(cfg)
    dev, test = hc.load_split("dev"), hc.load_split("test")
    P_dev, P_te = dev["probs"], test["probs"]
    y_dev = np.array([hxd.LABEL2ID[hxd.majority_label(a)] for a in dev["annotators"]])
    y_te = np.array([hxd.LABEL2ID[hxd.majority_label(a)] for a in test["annotators"]])
    T = d3.fit_temperature_kclass(P_dev, y_dev)

    def temp_k(P):
        z = np.log(np.clip(P, EPS, 1.0)) / T
        z -= z.max(axis=1, keepdims=True)
        return np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)

    Pt_dev, Pt_te = temp_k(P_dev), temp_k(P_te)

    # vector scaling: per-class temperature on the log-probabilities, fitted on dev by NLL
    from scipy.optimize import minimize

    def nll_vec(theta):
        z = np.log(np.clip(P_dev, EPS, 1.0)) * np.exp(theta)
        z -= z.max(axis=1, keepdims=True)
        q = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        return -float(np.mean(np.log(np.clip(q[np.arange(len(y_dev)), y_dev], EPS, 1))))

    th = minimize(nll_vec, np.zeros(3), method="Nelder-Mead").x

    def apply_vec(P):
        z = np.log(np.clip(P, EPS, 1.0)) * np.exp(th)
        z -= z.max(axis=1, keepdims=True)
        return np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)

    Pv_te = apply_vec(P_te)

    def kclass_block(P: np.ndarray) -> dict:
        conf = P.max(axis=1)
        acc = (P.argmax(axis=1) == y_te).astype(float)
        brier = float(np.mean(np.sum((P - np.eye(3)[y_te]) ** 2, axis=1)))
        nll = float(-np.mean(np.log(np.clip(P[np.arange(len(y_te)), y_te], EPS, 1))))
        # harm probability calibration (1 - p(normal) vs harmful majority label)
        p_harm = 1 - P[:, 0]
        y_harm = (y_te != 0).astype(int)
        return {"top_label_ece": ece_bins(conf, acc), "top_label_accuracy": float(acc.mean()),
                "brier_multiclass": brier, "log_loss": nll,
                "harm_prob_slope_intercept": slope_intercept(p_harm, y_harm),
                "harm_prob_brier": float(np.mean((p_harm - y_harm) ** 2)),
                "harm_prob_log_loss": logloss(p_harm, y_harm),
                "classwise_brier": [float(np.mean((P[:, c] - (y_te == c)) ** 2)) for c in range(3)],
                "pred_class_share": [float((P.argmax(axis=1) == c).mean()) for c in range(3)]}

    out = {"n_dev": len(y_dev), "n_test": len(y_te), "temperature": T,
           "class_share_test": [float((y_te == c).mean()) for c in range(3)],
           "vector_scaling_factors": [float(np.exp(t)) for t in th],
           "calibrators": {"raw": kclass_block(P_te), "temperature": kclass_block(Pt_te),
                           "vector_scaling": kclass_block(Pv_te)}}
    # expected-loss decision under each calibrator: total expected harm without review
    for cal, P in (("raw", P_te), ("temperature", Pt_te), ("vector_scaling", Pv_te)):
        d = np.argmin(P @ cost.T, axis=1)
        p_ann = np.array([rv.annotator_distribution(a) for a in test["annotators"]])
        lm = (p_ann @ cost.T)[np.arange(len(d)), d]
        out["calibrators"][cal]["expected_loss_decision"] = {
            "class_share": [float((d == c).mean()) for c in range(3)],
            "expected_harm_no_review": float(lm.mean()), "accuracy": float((d == y_te).mean())}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "CALIBRATION_REPORT.json"))
    ap.add_argument("--corpora", default="cc,detox,mhs,hx")
    args = ap.parse_args()
    report = {"stage": "revision-20261218-M2-calibration", "f_star": FSTAR, "corpora": {}}
    for name in [c.strip() for c in args.corpora.split(",")]:
        print(f"[{name}]", flush=True)
        report["corpora"][name] = run_hx() if name == "hx" else run_binary(name)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
