#!/usr/bin/env python3
"""c5_ghc_analysis_seed.py (seed-parameterised copy of c5_ghc_analysis_v2.py for harmonized v2)

Original docstring follows.

c5_ghc_analysis_v2.py — C5 (Gab Hate Corpus) estimator, endpoint and gate, ported 1-1 from the
Civil Comments pipeline (scripts/features_cc.py + scripts/cc_estimator.py).

Why v2: v1 (scripts/c5_ghc_analysis.py) was a compact port — raw H(p) entropy, argmax decision,
single HistGB fit, no family selection. v2 reproduces the CC recipe on the frozen GHC split:

  features   U: entropy (base-2 normalised), margin, p_max, prob_normal, prob_toxic, mc_var_total
             D: ens_js_mean / ens_js_max (pairwise JS over the 3 members, base 2),
                ens_vote_entropy, ens_agree_primary, ens_prob_toxic_std, ens_mean_pmax
             CEIL (annotation-only diagnostic): ambiguity, flip_prob, p_model_correct
  decision   dev-optimal threshold on raw p, selected on dev for total harm (binary 10:2 cost)
  target     dL_i = c_s f_i (f_i - f*) if the decision is 0, c_s (1 - f_i)(f* - f_i) if it is 1
             (c_s = 12, f* = 1/6, f_i = k_i/m_i from the frozen split jsonl)
  estimator  HistGB V_reg on U+D (pre-registered, the gate subject), with reg / clf / linear family
             chosen by 5-fold dev CV on the endpoint (gain per slot @10%), as cc_estimator.py does
  endpoint   paired bootstrap 4,000 resamples, seed 42, re-ranking inside every resample
  controls   ceiling (U+D, f) regressor, oracle, shuffled control (20 permuted dev targets),
             member test F1, and the six-policy total-harm block of m2_decision_policy.py

Reads results/ghc_c5/member_*.json + ~/datasets/processed/ghc_c5/{dev,test}.jsonl and writes
numbers/C5_GHC.json (the v1 file is archived before the write).

  python scripts/c5_ghc_analysis_v2.py --out numbers/C5_GHC.json --bootstrap-iters 4000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RES = ROOT / "results" / "ghc_c5"
DATA = Path.home() / "datasets" / "processed" / "ghc_c5"
CFG = ROOT / "configs" / "step1_cc.json"

PRIMARY = "xlm-roberta-base"
ALL_SHORTS = ["xlm-roberta-base", "roberta-base", "deberta-v3-base"]
SEED = 42
EPS = 1e-12

U_FEATURES = ["entropy", "margin", "p_max", "prob_normal", "prob_toxic", "mc_var_total"]
D_FEATURES = ["ens_js_mean", "ens_js_max", "ens_vote_entropy", "ens_agree_primary",
              "ens_prob_toxic_std", "ens_mean_pmax"]
CEIL_FEATURES = ["ambiguity", "flip_prob", "p_model_correct"]
BUDGETS = (0.05, 0.10, 0.20)


# --------------------------------------------------------------------------- data + features

def load_items(split: str) -> list[dict]:
    rows = [json.loads(l) for l in open(DATA / f"{split}.jsonl", encoding="utf-8") if l.strip()]
    return rows


def load_members() -> dict[str, dict]:
    art: dict[str, dict] = {}
    for fn in sorted(RES.glob("member_*.json")):
        if fn.name.startswith("_bad"):
            continue
        short = fn.stem.replace("member_", "")
        art[short] = json.loads(fn.read_text(encoding="utf-8"))
    for s in ALL_SHORTS:
        if s not in art:
            raise SystemExit(f"missing member artefact {RES / ('member_' + s + '.json')}")
    return art


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Jensen-Shannon divergence (base 2, in [0, 1]) between rows of p and q — as features_cc.py."""
    p = np.clip(np.asarray(p, dtype=float), EPS, None)
    q = np.clip(np.asarray(q, dtype=float), EPS, None)
    p = p / p.sum(-1, keepdims=True)
    q = q / q.sum(-1, keepdims=True)
    m = 0.5 * (p + q)
    kl = lambda a, b: (a * np.log2(a / b)).sum(-1)  # noqa: E731
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def entropy_bits(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, EPS, 1.0)
    return -(p * np.log(p)).sum(-1) / np.log(probs.shape[-1])


def build_features(items: list[dict], arts: dict[str, dict], split: str) -> tuple[list[dict], list[str]]:
    """One row per item: U, D, CEIL blocks, primary p, decision at argmax."""
    ids = [it["id"] for it in items]
    for s in ALL_SHORTS:
        if arts[s][split]["ids"] != ids:
            raise SystemExit(f"member {s} {split}: item order does not match {DATA / (split + '.jsonl')}")
    y_art = np.array(arts[PRIMARY][split]["y"], dtype=int)
    y = np.array([int(it["y"]) for it in items], dtype=int)
    if not np.array_equal(y_art, y):
        raise SystemExit(f"{split}: member y does not match the split jsonl")

    names = ["primary"] + sorted(s for s in ALL_SHORTS if s != PRIMARY)
    prob1 = {"primary": np.array(arts[PRIMARY][split]["p"], dtype=float)}
    for s in ALL_SHORTS:
        if s != PRIMARY:
            prob1[s] = np.array(arts[s][split]["p"], dtype=float)
    probs_all = {k: np.column_stack([1.0 - v, v]) for k, v in prob1.items()}
    n = len(ids)

    # MC-dropout variance: the artefact stores Var(p_toxic) over the 10 passes; for a binary softmax
    # p_normal = 1 - p_toxic so Var(p_normal) = Var(p_toxic) and the sum over classes is 2 * Var.
    mc_var = 2.0 * np.array(arts[PRIMARY][split]["var"], dtype=float)

    pair_js = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            pair_js.append(js_divergence(probs_all[names[a]], probs_all[names[b]]))
    pair_js = np.array(pair_js)

    votes = np.stack([probs_all[k].argmax(1) for k in names], axis=1)
    vote_counts = np.stack([(votes == c).sum(1) for c in range(2)], axis=1).astype(float)
    vote_p = vote_counts / vote_counts.sum(1, keepdims=True)
    vote_entropy = -(np.clip(vote_p, EPS, None) * np.log(np.clip(vote_p, EPS, None))).sum(1) / np.log(2)
    pp = probs_all["primary"]
    pred_arg = pp.argmax(1)

    disc = {
        "ens_js_mean": pair_js.mean(0),
        "ens_js_max": pair_js.max(0),
        "ens_vote_entropy": vote_entropy,
        "ens_agree_primary": (votes == pred_arg[:, None]).mean(1),
        "ens_prob_toxic_std": np.stack([probs_all[k][:, 1] for k in names], axis=1).std(1),
        "ens_mean_pmax": np.stack([probs_all[k].max(1) for k in names], axis=1).mean(1),
    }
    srt = np.sort(pp, axis=1)
    unc = {
        "entropy": entropy_bits(pp),
        "margin": srt[:, -1] - srt[:, -2],
        "p_max": pp.max(1),
        "prob_normal": pp[:, 0],
        "prob_toxic": pp[:, 1],
        "mc_var_total": mc_var,
    }
    f = np.array([float(it["f"]) for it in items], dtype=float)
    p_ann = np.stack([1.0 - f, f], axis=1)
    ceil = {
        "ambiguity": 1.0 - p_ann.max(1),
        "flip_prob": 1.0 - p_ann[np.arange(n), pred_arg],
        "p_model_correct": p_ann[np.arange(n), pred_arg],
    }

    rows = []
    for i, it in enumerate(items):
        row = {"id": it["id"], "f": float(f[i]), "m": int(it["m"]), "k": int(it["k"]), "y": int(y[i]),
               "pred_argmax": int(pred_arg[i])}
        row.update({k: float(v[i]) for k, v in unc.items()})
        row.update({k: float(v[i]) for k, v in disc.items()})
        row.update({k: float(v[i]) for k, v in ceil.items()})
        rows.append(row)
    return rows, names


def matrix(rows: list[dict], names: list[str]) -> np.ndarray:
    return np.column_stack([np.array([r[n] for r in rows], dtype=float) for n in names])


# --------------------------------------------------------------------------- decision + target

def dev_optimal_threshold(p_dev: np.ndarray, f_dev: np.ndarray, cost: np.ndarray) -> tuple[float, dict]:
    """Threshold on raw p chosen on dev to minimise the expected total harm of the automatic decision
    (same grid and criterion as m2_decision_policy.py for the binary corpora)."""
    cfn, cfp = float(cost[0, 1]), float(cost[1, 0])
    grid = np.unique(np.quantile(p_dev, np.linspace(0.5, 0.999, 200)))
    harms = np.array([float(np.where((p_dev >= t).astype(int) == 0, cfn * f_dev, cfp * (1.0 - f_dev)).mean())
                      for t in grid])
    i = int(np.argmin(harms))
    t = float(grid[i])
    return t, {"dev_optimal_raw_p": t, "grid_size": int(len(grid)),
               "dev_harm_at_t": float(harms[i]),
               "dev_harm_at_0.5": float(np.where((p_dev >= 0.5).astype(int) == 0, cfn * f_dev,
                                                 cfp * (1.0 - f_dev)).mean()),
               "criterion": "argmin over 200 dev quantiles in [0.5, 0.999] of mean L_model(d_t; p_ann), 10:2 cost"}


def slot_target(pred: np.ndarray, f: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Signed slot value of the decision `pred` under the 10:2 cost matrix (Eq. 3.2):
    dL_i = c_s f_i (f_i - f*) if pred = 0, c_s (1 - f_i)(f* - f_i) if pred = 1."""
    cfn, cfp = float(cost[0, 1]), float(cost[1, 0])
    cs = cfn + cfp
    fstar = cfp / cs
    return np.where(pred == 1, cs * (1.0 - f) * (fstar - f), cs * f * (f - fstar))


def binary_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"accuracy": float((pred == y).mean()),
            "f1_toxic": float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
            "precision_toxic": float(prec), "recall_toxic": float(rec),
            "pred_pos_rate": float((pred == 1).mean()), "true_pos_rate": float((y == 1).mean()),
            "fpr": float(fpr), "n": int(len(y))}


def f1_at(y: np.ndarray, p: np.ndarray, t: float) -> float:
    pred = (p >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0


def f1_dev_optimal(y_dev: np.ndarray, p_dev: np.ndarray) -> tuple[float, float]:
    grid = np.unique(np.quantile(p_dev, np.linspace(0.01, 0.999, 200)))
    f1s = [f1_at(y_dev, p_dev, float(t)) for t in grid]
    i = int(np.argmax(f1s))
    return float(grid[i]), float(f1s[i])


# --------------------------------------------------------------------------- six-policy block

def _metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    m = binary_metrics(y, pred)
    return {"accuracy": m["accuracy"], "pred_pos_rate": m["pred_pos_rate"], "fpr": m["fpr"],
            "fnr": float(1.0 - m["recall_toxic"]), "tpr": m["recall_toxic"],
            "prevalence": float(y.mean()), "n": int(len(y))}


def fit_temperature_binary(p: np.ndarray, y: np.ndarray) -> float:
    """Temperature on the log-odds of p, fit on dev by NLL (same grid as d3_baselines.py)."""
    z = np.log(np.clip(p, EPS, 1 - EPS) / np.clip(1 - p, EPS, 1 - EPS))
    best, best_t = np.inf, 1.0
    for T in np.linspace(0.3, 3.0, 271):
        q = 1.0 / (1.0 + np.exp(-z / T))
        nll = -np.mean(y * np.log(np.clip(q, EPS, 1)) + (1 - y) * np.log(np.clip(1 - q, EPS, 1)))
        if nll < best:
            best, best_t = nll, float(T)
    return best_t


def apply_temp_binary(p: np.ndarray, T: float) -> np.ndarray:
    z = np.log(np.clip(p, EPS, 1 - EPS) / np.clip(1 - p, EPS, 1 - EPS))
    return 1.0 / (1.0 + np.exp(-z / T))


def policy_block(rows_dev, rows_test, t_star, cost, iters, seed=SEED) -> dict:
    """The six-policy total-harm block of scripts/m2_decision_policy.py, reproduced on GHC."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from vera import metrics as mt

    cfn, cfp = float(cost[0, 1]), float(cost[1, 0])
    fstar = cfp / (cfn + cfp)
    UD = U_FEATURES + D_FEATURES
    Xd = matrix(rows_dev, UD)
    Xt = matrix(rows_test, UD)
    f_dev = np.array([r["f"] for r in rows_dev], dtype=float)
    f_te = np.array([r["f"] for r in rows_test], dtype=float)
    y_dev = np.array([r["y"] for r in rows_dev], dtype=int)
    y_te = np.array([r["y"] for r in rows_test], dtype=int)
    p_dev_raw = np.array([r["prob_toxic"] for r in rows_dev], dtype=float)
    p_te_raw = np.array([r["prob_toxic"] for r in rows_test], dtype=float)
    T = fit_temperature_binary(p_dev_raw, y_dev)
    p_dev_c = apply_temp_binary(p_dev_raw, T)
    p_te_c = apply_temp_binary(p_te_raw, T)
    S_d = np.array([r["entropy"] for r in rows_dev], dtype=float)
    S_t = np.array([r["entropy"] for r in rows_test], dtype=float)

    def loss_model_bin(f, d):
        return np.where(d == 0, cfn * f, cfp * (1.0 - f))

    lrev_dev = (cfn + cfp) * f_dev * (1.0 - f_dev)
    lrev_te = (cfn + cfp) * f_te * (1.0 - f_te)
    rng = np.random.default_rng(seed)
    policies = {}
    for pname, (d_dev, d_te) in {
        "argmax": ((p_dev_raw >= 0.5).astype(int), (p_te_raw >= 0.5).astype(int)),
        "threshold_dev_optimal": ((p_dev_raw >= t_star).astype(int), (p_te_raw >= t_star).astype(int)),
    }.items():
        lm_dev = loss_model_bin(f_dev, d_dev)
        lm_te = loss_model_bin(f_te, d_te)
        dl_dev = lm_dev - lrev_dev
        dl_te = lm_te - lrev_te
        reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                            l2_regularization=1.0, random_state=seed).fit(Xd, dl_dev)
        v_reg = reg.predict(Xt)
        lin = make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=seed)).fit(Xd, dl_dev)
        v_lin = lin.predict(Xt)
        plug = np.where(d_te == 0, p_te_c * (cfn + cfp) * (p_te_c - fstar),
                        (1 - p_te_c) * (cfn + cfp) * (fstar - p_te_c))
        sig = {"entropy": S_t, "V_reg_ud": v_reg, "V_linear_ud": v_lin, "plugin_calibrated": plug,
               "lmodel_calibrated": np.where(d_te == 0, p_te_c * cfn, (1.0 - p_te_c) * cfp),
               "L_model_oracle_f": lm_te, "random": rng.random(len(dl_te))}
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
            g_or = float(np.sort(dl_te)[::-1][:k].mean())
            entry["gain"]["oracle"] = g_or
            entry["total_harm"]["oracle"] = base_harm - (k / len(dl_te)) * g_or
            block["budgets"][f"{b:g}" if b != 0.1 else "0.1"] = entry
        res = mt.bootstrap_gain(dl_te, {"entropy": S_t, "V_reg_ud": v_reg, "V_linear_ud": v_lin},
                                budget_frac=0.1, iters=iters, seed=seed)
        block["bootstrap_10"] = res
        policies[pname] = block
    return {"cost": cost.tolist(), "f_star": fstar, "temperature": T,
            "dev_optimal_threshold_raw_p": t_star, "policies": policies}


# --------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--res", default=None)
    ap.add_argument("--bootstrap-iters", type=int, default=4000)
    ap.add_argument("--archive-old", action="store_true",
                    help="copy an existing out file to archives/20261219_c5_v2/ before writing")
    args = ap.parse_args()
    global SEED, RES
    SEED = int(args.seed)
    if args.res:
        RES = Path(args.res)
    if args.out is None:
        args.out = str(ROOT / "numbers" / "ghc_harmonized_v2" / f"seed{SEED}.json")

    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from vera import metrics as mt
    from vera.review_cc import cost_matrix_cc, review_value_cc

    cfg = json.loads(CFG.read_text())
    cost = cost_matrix_cc(cfg)
    arts = load_members()
    dev_items, test_items = load_items("dev"), load_items("test")
    rows_dev, names = build_features(dev_items, arts, "dev")
    rows_test, _ = build_features(test_items, arts, "test")
    n_dev, n_test = len(rows_dev), len(rows_test)
    print(f"[data] dev={n_dev} test={n_test} members={names}", flush=True)

    # ---- dev-optimal threshold on the primary's raw p
    p_dev = np.array([r["prob_toxic"] for r in rows_dev], dtype=float)
    p_te = np.array([r["prob_toxic"] for r in rows_test], dtype=float)
    f_dev = np.array([r["f"] for r in rows_dev], dtype=float)
    f_te = np.array([r["f"] for r in rows_test], dtype=float)
    y_dev = np.array([r["y"] for r in rows_dev], dtype=int)
    y_te = np.array([r["y"] for r in rows_test], dtype=int)
    t_star, thr = dev_optimal_threshold(p_dev, f_dev, cost)
    pred_dev = (p_dev >= t_star).astype(int)
    pred_te = (p_te >= t_star).astype(int)
    thr.update({"pred_pos_rate_dev": float(pred_dev.mean()), "pred_pos_rate_test": float(pred_te.mean()),
                "pred_pos_rate_test_argmax": float((p_te >= 0.5).mean())})
    print(f"[threshold] dev-optimal t*={t_star:.4f} (dev harm {thr['dev_harm_at_t']:.3f} vs "
          f"{thr['dev_harm_at_0.5']:.3f} at 0.5)", flush=True)

    # ---- target: Eq. 3.2 under the dev-optimal decision; cross-checked against review_value_cc
    y_dev_dl = slot_target(pred_dev, f_dev, cost)
    y_test = slot_target(pred_te, f_te, cost)
    rv_check = review_value_cc(np.column_stack([1 - p_dev, p_dev]), f_dev, cost=cost, draws=0)["dL"]
    pred_arg_dev = np.array([r["pred_argmax"] for r in rows_dev], dtype=int)
    assert np.allclose(slot_target(pred_arg_dev, f_dev, cost), rv_check, atol=1e-9), "target formula drift"

    # ---- matrices
    blocks = {"U": U_FEATURES, "D": D_FEATURES, "UD": U_FEATURES + D_FEATURES, "CEIL": CEIL_FEATURES}
    Xd = {k: matrix(rows_dev, v) for k, v in blocks.items()}
    Xt = {k: matrix(rows_test, v) for k, v in blocks.items()}
    f_dev_col, f_te_col = f_dev.reshape(-1, 1), f_te.reshape(-1, 1)

    def fit_reg(Xa, ya, Xb, linear=False):
        m = (make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=SEED)) if linear
             else HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                                l2_regularization=1.0, random_state=SEED))
        m.fit(Xa, ya)
        return m, np.asarray(m.predict(Xb), dtype=float)

    def fit_clf(Xa, ya, Xb):
        m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=SEED)
        m.fit(Xa, ya)
        return m, m.predict_proba(Xb)[:, 1]

    preds, models = {}, {}
    for key in ("U", "D", "UD", "CEIL"):
        models[f"reg_{key}"], preds[f"reg_{key}"] = fit_reg(Xd[key], y_dev_dl, Xt[key])
        models[f"clf_{key}"], preds[f"clf_{key}"] = fit_clf(Xd[key], (y_dev_dl > 0).astype(int), Xt[key])
    models["reg_UD_linear"], preds["reg_UD_linear"] = fit_reg(Xd["UD"], y_dev_dl, Xt["UD"], linear=True)

    # ceiling (U+D, f): the annotation-informed bound defined once on every corpus
    reg_ceil = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                             l2_regularization=1.0, random_state=SEED)
    reg_ceil.fit(np.column_stack([Xd["UD"], f_dev_col]), y_dev_dl)
    ceiling_udf = reg_ceil.predict(np.column_stack([Xt["UD"], f_te_col]))

    # ---- family selection on dev only: 5-fold CV, endpoint = gain per slot @10% (cc_estimator.py)
    oof = {k: np.zeros(len(y_dev_dl)) for k in ("reg", "clf", "linear")}
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=SEED).split(Xd["UD"]):
        oof["reg"][te] = fit_reg(Xd["UD"][tr], y_dev_dl[tr], Xd["UD"][te])[1]
        oof["linear"][te] = fit_reg(Xd["UD"][tr], y_dev_dl[tr], Xd["UD"][te], linear=True)[1]
        oof["clf"][te] = fit_clf(Xd["UD"][tr], (y_dev_dl[tr] > 0).astype(int), Xd["UD"][te])[1]
    cv_gains = {k: float(mt.gain_per_slot(y_dev_dl, mt.order_by_signal(v), 0.1)) for k, v in oof.items()}
    sel = max(cv_gains, key=cv_gains.get)
    variant_key = {"reg": "V_reg_UD", "clf": "V_clf_UD", "linear": "V_reg_UD_linear"}[sel]
    print(f"[selection] dev-CV gain/slot @10%: " + ", ".join(f"{k}={v:+.3f}" for k, v in cv_gains.items())
          + f" -> {sel} ({variant_key}); gate subject stays pre-registered V_reg_UD", flush=True)

    # ---- signals on test (higher = more worth reviewing)
    ent = np.array([r["entropy"] for r in rows_test], dtype=float)
    singles = {
        "margin_low": -np.array([r["margin"] for r in rows_test], dtype=float),
        "mc_dropout": np.array([r["mc_var_total"] for r in rows_test], dtype=float),
        "ens_js_mean": np.array([r["ens_js_mean"] for r in rows_test], dtype=float),
        "ens_js_max": np.array([r["ens_js_max"] for r in rows_test], dtype=float),
        "ens_vote_entropy": np.array([r["ens_vote_entropy"] for r in rows_test], dtype=float),
        "ens_agree_primary_low": -np.array([r["ens_agree_primary"] for r in rows_test], dtype=float),
        "ens_prob_toxic_std": np.array([r["ens_prob_toxic_std"] for r in rows_test], dtype=float),
        "ens_mean_pmax_low": -np.array([r["ens_mean_pmax"] for r in rows_test], dtype=float),
        "ambiguity_ceiling": np.array([r["ambiguity"] for r in rows_test], dtype=float),
        "flip_prob_ceiling": np.array([r["flip_prob"] for r in rows_test], dtype=float),
    }
    signals = {"entropy": ent, **singles,
               "V_reg_U": preds["reg_U"], "V_reg_D": preds["reg_D"], "V_reg_UD": preds["reg_UD"],
               "V_clf_UD": preds["clf_UD"], "V_reg_UD_linear": preds["reg_UD_linear"],
               "V_reg_CEIL": preds["reg_CEIL"], "V_clf_CEIL": preds["clf_CEIL"],
               "ceiling_udf": ceiling_udf, "oracle": y_test}

    # ---- paired bootstrap, 4000 resamples, seed 42, re-ranking inside every resample
    budgets_out: dict[str, dict] = {}
    for b in BUDGETS:
        res = mt.bootstrap_gain(y_test, signals, b, iters=args.bootstrap_iters, seed=SEED)
        oracle = float(np.sort(y_test)[::-1][: mt.budget_items(n_test, b)].mean())
        eg = res["entropy"]["gain"]
        for k, v in res.items():
            v["headroom_closed_vs_entropy"] = (float((v["gain"] - eg) / (oracle - eg))
                                               if abs(oracle - eg) > 1e-9 else float("nan"))
        res["oracle_sorted"] = {"gain": oracle}
        top = mt.order_by_signal(ent)[: mt.budget_items(n_test, b)]
        res["entropy_slot_mix"] = {
            "share_dL_negative": float((y_test[top] < 0).mean()),
            "share_dL_zero": float((y_test[top] == 0).mean()),
            "captured_positive_value": float(np.clip(y_test[top], 0, None).sum()
                                             / max(1e-12, np.clip(y_test, 0, None).sum())),
            "share_high_ambiguity": float((singles["ambiguity_ceiling"][top]
                                           > np.median(singles["ambiguity_ceiling"])).mean()),
            "share_model_wrong": float((np.array([r["p_model_correct"] for r in rows_test])[top] < 0.5).mean()),
        }
        o_top = mt.order_by_signal(y_test)[: mt.budget_items(n_test, b)]
        res["oracle_slot_mix"] = {
            "share_dL_negative": float((y_test[o_top] < 0).mean()),
            "share_dL_zero": float((y_test[o_top] == 0).mean()),
        }
        v = res["V_reg_UD"]
        res.update({
            "gain_estimator": float(v["gain"]), "gain_entropy": float(eg),
            "delta": float(v["diff_vs_ref"]), "sd_boot": float(v["mde"] / 2.8),
            "pr_boot_pos": float(v["p_gt_ref"]),
            "ci": [float(v["diff_ci_low"]), float(v["diff_ci_high"])],
            "headroom_closed": float(v["headroom_closed_vs_entropy"]),
        })
        budgets_out[f"{b:.2f}"] = res
        print(f"[boot {b:.0%}] entropy {eg:+.3f} | V_reg_UD {v['gain']:+.3f} | delta {v['diff_vs_ref']:+.3f} "
              f"[{v['diff_ci_low']:+.3f}, {v['diff_ci_high']:+.3f}] mde {v['mde']:.3f} p {v['p_gt_ref']:.2f} "
              f"| headroom {100 * v['headroom_closed_vs_entropy']:.1f}% | ceiling {res['ceiling_udf']['gain']:+.3f}",
              flush=True)

    # ---- feature-block ablation (m4_ablation.py definitions: HistGB seed 42, fit on dev, read once)
    abl_blocks = {
        "pred_only": (pred_dev.reshape(-1, 1).astype(float), pred_te.reshape(-1, 1).astype(float)),
        "U_only": (Xd["U"], Xt["U"]),
        "D_only": (Xd["D"], Xt["D"]),
        "D_plus_pred": (np.column_stack([Xd["D"], pred_dev.astype(float)]),
                        np.column_stack([Xt["D"], pred_te.astype(float)])),
        "U_plus_D": (Xd["UD"], Xt["UD"]),
    }
    k10_abl = mt.budget_items(n_test, 0.10)
    ablation = {"n_dev": int(n_dev), "n_test": int(n_test), "budget": 0.10, "k": int(k10_abl), "blocks": {}}
    for bname, (Xa, Xb) in abl_blocks.items():
        reg_a = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                              l2_regularization=1.0, random_state=SEED).fit(Xa, y_dev_dl)
        va = reg_a.predict(Xb)
        ia = np.argsort(-va, kind="stable")[:k10_abl]
        ablation["blocks"][bname] = {
            "n_features": int(Xb.shape[1]), "gain_10": float(y_test[ia].mean()),
            "auc": float(mt.auc(va, (y_test > 0).astype(int))),
            "share_negative_top10": float((y_test[ia] < 0).mean()),
            "share_zero_top10": float((y_test[ia] == 0).mean()),
        }
    ablation["entropy_reference_gain_10"] = float(y_test[np.argsort(-ent, kind="stable")[:k10_abl]].mean())
    ablation["oracle_gain_10"] = float(np.sort(y_test)[::-1][:k10_abl].mean())
    del reg_a, va
    print("[ablation] " + ", ".join(f"{k} {v['gain_10']:+.3f} (U+D {ablation['blocks']['U_plus_D']['gain_10']:+.3f})"
                                    for k, v in ablation["blocks"].items()), flush=True)

    # ---- consensus reviewer (review_value_cc dL_consensus, pred at argmax as on the other corpora)
    rv_dev_c = review_value_cc(np.column_stack([1 - p_dev, p_dev]), f_dev, cost=cost, draws=0,
                               items=[{"tox_frac": x} for x in f_dev])
    rv_te_c = review_value_cc(np.column_stack([1 - p_te, p_te]), f_te, cost=cost, draws=0,
                              items=[{"tox_frac": x} for x in f_te])
    yd_c, yt_c = rv_dev_c["dL_consensus"], rv_te_c["dL_consensus"]
    reg_c = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=SEED).fit(Xd["UD"], yd_c)
    v_c = reg_c.predict(Xt["UD"])
    reg_cc = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=SEED)
    reg_cc.fit(np.column_stack([Xd["UD"], f_dev_col]), yd_c)
    vc_c = reg_cc.predict(np.column_stack([Xt["UD"], f_te_col]))
    res_c = mt.bootstrap_gain(yt_c, {"entropy": ent, "V_reg_UD": v_c, "ceiling_udf": vc_c},
                              budget_frac=0.10, iters=args.bootstrap_iters, seed=SEED)
    oracle_c = float(np.sort(yt_c)[::-1][: mt.budget_items(n_test, 0.10)].mean())
    eg_c = res_c["entropy"]["gain"]
    for k, vv in res_c.items():
        vv["headroom_closed_vs_entropy"] = (float((vv["gain"] - eg_c) / (oracle_c - eg_c))
                                            if abs(oracle_c - eg_c) > 1e-9 else float("nan"))
    consensus = {"mean_dL": float(yt_c.mean()), "share_zero": float((yt_c == 0).mean()),
                 "share_negative": float((yt_c < 0).mean()), "entropy_gain_10": float(eg_c),
                 "oracle_gain_10": oracle_c, "V_reg_UD": res_c["V_reg_UD"],
                 "ceiling_udf": res_c["ceiling_udf"]}
    print(f"[consensus] entropy {eg_c:+.3f} | V_reg_UD {res_c['V_reg_UD']['gain']:+.3f} "
          f"(headroom {100 * res_c['V_reg_UD']['headroom_closed_vs_entropy']:.1f}%, "
          f"p {res_c['V_reg_UD']['p_gt_ref']:.2f}) | ceiling {res_c['ceiling_udf']['gain']:+.3f} "
          f"(headroom {100 * res_c['ceiling_udf']['headroom_closed_vs_entropy']:.1f}%)", flush=True)

    # ---- member metrics: F1 at 0.5 (gate, same convention as the other four corpora; argmax decision)
    # and a dev-optimal-threshold diagnostic (never a gate subject)
    member_metrics = {"dev": {}, "test": {}}
    member_test_f1, member_dev_f1 = {}, {}
    dev_opt_thr, member_test_f1_dev_opt = {}, {}
    for s in ALL_SHORTS:
        for split, yy, mm in (("dev", y_dev, member_metrics["dev"]), ("test", y_te, member_metrics["test"])):
            p = np.array(arts[s][split]["p"], dtype=float)
            mm[s] = binary_metrics(yy, (p >= 0.5).astype(int))
        member_test_f1[s] = member_metrics["test"][s]["f1_toxic"]
        member_dev_f1[s] = member_metrics["dev"][s]["f1_toxic"]
        p_d = np.array(arts[s]["dev"]["p"], dtype=float)
        t_s, _ = f1_dev_optimal(y_dev, p_d)
        dev_opt_thr[s] = t_s
        member_test_f1_dev_opt[s] = f1_at(y_te, np.array(arts[s]["test"]["p"], dtype=float), t_s)

    # ---- shuffled control: 20 permuted dev targets, same stream as v1 (default_rng(SEED + 1))
    rng2 = np.random.default_rng(SEED + 1)
    k10 = mt.budget_items(n_test, 0.10)
    null = []
    for _ in range(20):
        m2 = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=SEED)
        m2.fit(Xd["UD"], rng2.permutation(y_dev_dl))
        v2 = m2.predict(Xt["UD"])
        null.append(float(np.mean(y_test[np.argsort(-v2, kind="stable")[:k10]])
                          - np.mean(y_test[np.argsort(-ent, kind="stable")[:k10]])))
    nl = np.array(null)
    b10 = budgets_out["0.10"]
    delta10 = b10["delta"]
    sd_null = float(nl.std())
    shuffled = {"n": 20, "mean": float(nl.mean()), "sd": sd_null, "sd_ddof1": float(nl.std(ddof=1)),
                "min": float(nl.min()), "max": float(nl.max()), "null_values": [float(x) for x in nl],
                "z_of_delta_vs_null": float((delta10 - nl.mean()) / max(sd_null, 1e-12)),
                "delta_above_null_max": bool(delta10 > nl.max()),
                "rule": "|delta@10% - null mean| > 2 null sd (same rule as v1); 20 permutations, rng seed 43"}
    print(f"[shuffled] null mean {nl.mean():+.3f} sd {sd_null:.3f} [{nl.min():+.3f}, {nl.max():+.3f}]", flush=True)

    gate = {
        "f1_floor_0.70_ok": bool(all(v >= 0.70 for v in member_test_f1.values())),
        "det": float(b10["V_reg_UD"]["mde"]),
        "delta_gt_det": bool(b10["delta"] > b10["V_reg_UD"]["mde"]),
        "pr_boot_ge_0.95": bool(b10["pr_boot_pos"] >= 0.95),
        "sign_5_20_ok": bool(budgets_out["0.05"]["delta"] > 0 and budgets_out["0.20"]["delta"] > 0),
        "shuffled_ok": bool(abs(delta10 - nl.mean()) > 2 * sd_null),
    }
    gate["resolved_positive"] = bool(all(gate[k] for k in ("delta_gt_det", "pr_boot_ge_0.95", "sign_5_20_ok",
                                                           "f1_floor_0.70_ok", "shuffled_ok")))
    print("[gate]", json.dumps(gate), flush=True)

    # ---- six-policy block (m2_decision_policy.py, reproduced on GHC)
    pol = policy_block(rows_dev, rows_test, t_star, cost, args.bootstrap_iters, seed=SEED)
    arg = pol["policies"]["argmax"]
    th = pol["policies"]["threshold_dev_optimal"]
    print(f"[policy] total harm no review: argmax {arg['total_harm_no_review']:.3f} -> "
          f"re-threshold {th['total_harm_no_review']:.3f}; at 10% argmax+V {arg['budgets']['0.1']['total_harm']['V_reg_ud']:.3f}, "
          f"joint {th['budgets']['0.1']['total_harm']['V_reg_ud']:.3f}", flush=True)

    aucs = {k: mt.auc(v, (y_test > 0).astype(int)) for k, v in signals.items()}
    aucs["ceiling_udf"] = mt.auc(ceiling_udf, (y_test > 0).astype(int))

    man = json.loads((DATA / "C5_DATA_MANIFEST.json").read_text()) if (DATA / "C5_DATA_MANIFEST.json").exists() else {}
    hs = {int(k): int(v) for k, v in (man.get("m_hist") or {}).items()}
    census = {}
    if hs:
        tot = sum(hs.values())
        mean_m = sum(k * v for k, v in hs.items()) / tot
        cum, median_m = 0, None
        for k in sorted(hs):
            cum += hs[k]
            if median_m is None and cum >= tot / 2:
                median_m = k
        census = {"n_items": man.get("n_items"), "ties_dropped": man.get("ties_dropped"),
                  "split_counts": man.get("split_counts"), "m_hist": man.get("m_hist"),
                  "annotators_per_item_mean": float(mean_m), "annotators_per_item_median": median_m,
                  "annotators_min": int(min(hs)), "annotators_max": int(max(hs))}

    out = {
        "pipeline": "v2",
        "script": "scripts/c5_ghc_analysis_v2.py",
        "corpus": "ghc",
        "census": census,
        "n_dev": int(n_dev), "n_test": int(n_test),
        "members": names,
        "features": U_FEATURES + D_FEATURES,
        "feature_blocks": {"U": U_FEATURES, "D": D_FEATURES, "CEILING": CEIL_FEATURES},
        "cost_matrix": cost.tolist(), "f_star": float(cost[1, 0] / (cost[0, 1] + cost[1, 0])),
        "c_s": float(cost[0, 1] + cost[1, 0]),
        "threshold": thr,
        "dev_cv": {"gains_at_10pct": cv_gains, "selected": sel, "variant_key": variant_key,
                   "gate_subject": "V_reg_UD",
                   "criterion": "5-fold CV on dev, endpoint = gain per slot @10% (test not consulted)"},
        "targets": {"dev": {"mean_dL": float(y_dev_dl.mean()), "share_zero": float((y_dev_dl == 0).mean()),
                             "share_negative": float((y_dev_dl < 0).mean())},
                    "test": {"mean_dL": float(y_test.mean()), "mean_dL_positive_part": float(np.clip(y_test, 0, None).mean()),
                             "share_zero": float((y_test == 0).mean()), "share_negative": float((y_test < 0).mean()),
                             "share_positive": float((y_test > 0).mean())}},
        "budgets": budgets_out,
        "ablation": ablation,
        "consensus": consensus,
        "auc": aucs,
        "member_test_f1": member_test_f1,
        "member_dev_f1": member_dev_f1,
        "member_test_f1_at_dev_optimal_threshold": member_test_f1_dev_opt,
        "member_dev_optimal_threshold": dev_opt_thr,
        "member_metrics": member_metrics,
        "shuffled_control": shuffled,
        "gate": gate,
        "policy": pol,
    }
    out_path = Path(args.out)
    if args.archive_old and out_path.exists():
        arch = ROOT / "archives" / "20261219_c5_v2"
        arch.mkdir(parents=True, exist_ok=True)
        (arch / out_path.name).write_text(out_path.read_text(encoding="utf-8"), encoding="utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[done] wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
