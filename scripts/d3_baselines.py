#!/usr/bin/env python3
"""d3_baselines.py — the review-2 D-3 block: calibrated/threshold baselines, the ceiling defined once,
ensemble entropy and margin, L2D, the alpha-interpolated reviewer scan (CPU only).

Review 2 (Q1 pass, 2026-12-17) argued that if the detector were calibrated and decided at the cost
threshold f* = 1/6, Proposition 1 makes a review slot non-paying for every item, so the paper must show
what its learned ranking adds over *uncertainty ranking given the deployed decision rule*. This script
computes, on every corpus, the baselines that answer that, plus the replacement ceiling.

Signal families (every signal is oriented so that HIGHER = more worth reviewing; the four corpora are
evaluated with the same protocol as the tables: fit on dev, evaluate on test, 4000-resample paired
bootstrap with re-ranking inside the resample, reference key `entropy`, MDE = 2.8 sd):

  plugin_calib    plug-in ΔL from the temperature-calibrated primary probability p-hat, decision `pred`
  plugin_platt    the same, Platt-calibrated
  plugin_ens      the same, from the mean member probability (no calibration)
  absdelta_calib  |p-hat - f*|: rank by proximity to the cost threshold
  lmodel_calib    L_model(pred) under p-hat: expected loss of the deployed decision
  ens_entropy     normalised entropy of the mean member probability
  ens_margin      margin of the mean member probability (negated)
  l2d_ud          L2D (Mozannar & Sontag loss on U+D): two expert-loss regressors, rank by g_model - g_rev,
                  averaged over three fitting seeds
  ceiling_udf     the annotation-informed ceiling defined ONCE with its true inputs: U+D plus the
                  annotation fraction f (same pre-registered regressor family, fit on dev)
  V_reg_ud        reproduction of the pre-registered deployable estimator (sanity: must equal the
                  value printed in Table 4 to the last digit)

and the alpha-interpolated reviewer: f_alpha = (1 - alpha) f + alpha 1[majority] for alpha in
{0, .25, .5, .75, 1}. For every alpha the estimator is refitted on the dev split against ΔL_alpha and
the paired comparison against entropy is recomputed on the test split.

  python scripts/d3_baselines.py --out numbers/D3_BASELINES.json [--bootstrap-iters 4000]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from vera import metrics as mt  # noqa: E402
from vera import review as rv  # noqa: E402
from vera import review_cc as rcc  # noqa: E402

U_BIN = ["entropy", "margin", "p_max", "prob_normal", "prob_toxic", "mc_var_total"]
D_BIN = ["ens_js_mean", "ens_js_max", "ens_vote_entropy", "ens_agree_primary",
         "ens_prob_toxic_std", "ens_mean_pmax"]
CEIL_OLD = ["ambiguity", "flip_prob", "p_model_correct"]

U_HX = ["entropy", "margin", "p_max", "mc_var_total", "prob_normal", "prob_offensive", "prob_hatespeech"]
D_HX = ["ens_js_mean", "ens_js_max", "ens_vote_entropy", "ens_agree_primary", "ens_prob_hs_std", "ens_mean_pmax"]

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
EPS = 1e-12
FSTAR = 2.0 / (10.0 + 2.0)           # f* = c_FP / (c_FN + c_FP) = 2/12 = 1/6 (5:1 cost ratio)


# --------------------------------------------------------------------------- data loading
def _read(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def _check_ids(rows: list[dict], key: str, ref: list) -> None:
    if [str(r[key]) for r in rows] != [str(x) for x in ref]:
        raise SystemExit(f"feature rows and member artefact are not aligned on {key}")


def _member_probs(path: Path, split: str, id_key: str, rows: list[dict]) -> np.ndarray:
    d = _read(path)[split]
    ids_key = {"post_id": "post_ids", "rev_id": "rev_ids"}[id_key]
    _check_ids(rows, id_key, d[ids_key])
    p = np.asarray(d["probs"], dtype=float)
    if p.ndim != 2 or p.shape[0] != len(rows):
        raise SystemExit(f"{path.name}: probs shape {p.shape} does not match {len(rows)} rows")
    return p


def _dl_binary(f: np.ndarray, pred: np.ndarray, cost: np.ndarray) -> dict:
    """loss_model / loss_review / dL under the Bernoulli(f) reviewer, binary cost matrix (2x2)."""
    p_ann = np.stack([1.0 - f, f], axis=1)
    loss_model = (cost[pred] * p_ann).sum(axis=1)
    loss_review = np.einsum("ni,ij,nj->n", p_ann, cost, p_ann)
    return {"p_ann": p_ann, "loss_model": loss_model, "loss_review": loss_review,
            "dL": loss_model - loss_review, "majority": (f >= 0.5).astype(int)}


def _dl_binary_alpha(f: np.ndarray, pred: np.ndarray, cost: np.ndarray, alpha: float) -> dict:
    """dL when the annotation distribution is f_alpha = (1 - alpha) f + alpha 1[majority]."""
    maj = (f >= 0.5).astype(float)
    fa = np.clip((1.0 - alpha) * f + alpha * maj, 0.0, 1.0)
    out = _dl_binary(fa, pred, cost)
    out["f_alpha"] = fa
    return out


def load_binary(name: str) -> tuple[dict, dict]:
    """CC / Detox / MHS: features_*_{dev,test}.json + the two member artefacts for p-bar."""
    if name == "cc":
        import os as _os
        _ccdir = _os.environ.get("VERA_CC_DIR", "results/cc").rstrip("/")
        feat = f"{_ccdir}/features_cc_%s.json"
        mem = [f"{_ccdir}/member_roberta-base.json", f"{_ccdir}/member_deberta-v3-base.json"]
        id_key = "post_id"
    elif name == "detox":
        feat = "results/detox/features_detox_%s.json"
        mem = ["results/detox/member_roberta-base.json", "results/detox/member_deberta-v3-base.json"]
        id_key = "rev_id"
    elif name == "mhs":
        feat = "results/mhs/features_mhs_%s.json"
        mem = ["results/mhs/member_roberta-base.json", "results/mhs/member_deberta-v3-base.json"]
        id_key = "rev_id"
    else:
        raise ValueError(name)
    cfg = _read(ROOT / "configs" / "step1_cc.json")
    cost = rcc.cost_matrix_cc(cfg)
    out = {}
    for split in ("dev", "test"):
        blob = _read(ROOT / (feat % split))
        rows = blob["items"]
        f = np.array([float(r.get("tox_frac", r.get("f"))) for r in rows], dtype=float)
        pred = np.array([int(r["pred"]) for r in rows], dtype=int)
        probs = np.column_stack([[r["prob_normal"] for r in rows], [r["prob_toxic"] for r in rows]])
        members = [_member_probs(ROOT / m, split, id_key, rows) for m in mem]
        p_bar = np.mean([probs] + members, axis=0)
        blocks = {"U": U_BIN, "D": D_BIN, "UD": U_BIN + D_BIN, "CEIL_OLD": CEIL_OLD}
        X = {k: np.column_stack([np.array([r[c] for r in rows], dtype=float) for c in v])
             for k, v in blocks.items()}
        r = _dl_binary(f, pred, cost)
        out[split] = {"rows": rows, "f": f, "pred": pred, "probs": probs, "p_bar": p_bar, "X": X,
                      "y": r["dL"], "loss_model": r["loss_model"], "loss_review": r["loss_review"],
                      "majority": r["majority"], "cost": cost, "f_alpha_fn": None}
        if name == "detox":
            # majority label under the majority rule: f > 0.5 (the release's own rule gives 0/1 from votes)
            out[split]["majority"] = (f >= 0.5).astype(int)
    return {"dev": out["dev"], "test": out["test"], "cost": cost}


def load_hx() -> tuple[dict, dict]:
    import hx_ceiling as hc  # noqa: E402

    cfg = _read(ROOT / "configs" / "killtest.json")
    cost = rv.cost_matrix(cfg)
    out = {}
    for split in ("dev", "test"):
        d = hc.load_split(split)
        rows = d["rows"]
        probs = d["probs"]
        r = rv.review_value(probs, d["annotators"], cost, draws=0, seed=42)
        p_ann = r["p_ann"]
        # the annotation-side features the old ceiling used (attached here as hx_ceiling.main does)
        amb = rv.ambiguity(p_ann)
        for i, row in enumerate(rows):
            row["ambiguity"] = float(amb[i])
            row["flip_prob"] = float(r["flip_prob"][i])
            row["p_model_correct"] = float(r["p_model_correct"][i])
        f = 1.0 - p_ann[:, 0]                       # fraction of annotators on the harmful side
        # majority label: harm-ordered tie break, as vera.data.majority_label
        maj = np.argmax(p_ann + 1e-9 * np.arange(3), axis=1)
        # ensemble mean probability from the clean same-seed ensemble (primary + roberta + deberta @ 42),
        # the convention of the binary corpora (load_binary: mean of the primary and the members)
        mem = []
        for tag in ("roberta-base_s42", "deberta-v3-base_s42"):
            e = _read(ROOT / "results" / "ensemble_clean" / f"{tag}_{split}.json")
            if [str(x) for x in e["post_ids"]] != [str(x) for x in [row["post_id"] for row in rows]]:
                raise SystemExit(f"ensemble member {tag} {split}: item order mismatch")
            mem.append(np.asarray(e["probs"], dtype=float))
        p_bar = np.mean([probs] + mem, axis=0)
        X = {k: hc.matrix(rows, v) for k, v in
             {"U": U_HX, "D": D_HX, "UD": U_HX + D_HX, "CEIL_OLD": hc.CEIL_FEATURES}.items()}
        out[split] = {"rows": rows, "f": f, "pred": r["pred"], "probs": probs, "p_bar": p_bar,
                      "p_ann": p_ann, "X": X,
                      "y": r["dL"], "loss_model": r["loss_model"], "loss_review": r["loss_review"],
                      "majority": maj, "cost": cost}
    return {"dev": out["dev"], "test": out["test"], "cost": cost}


# --------------------------------------------------------------------------- calibration
def fit_temperature_binary(p: np.ndarray, y: np.ndarray) -> float:
    """Temperature on the log-odds of the primary's toxic probability, fit on dev by NLL."""
    z = np.log(np.clip(p, EPS, 1 - EPS) / np.clip(1 - p, EPS, 1 - EPS))
    best, best_t = np.inf, 1.0
    for T in np.linspace(0.3, 3.0, 271):
        q = 1.0 / (1.0 + np.exp(-z / T))
        nll = -np.mean(y * np.log(np.clip(q, EPS, 1)) + (1 - y) * np.log(np.clip(1 - q, EPS, 1)))
        if nll < best:
            best, best_t = nll, float(T)
    return best_t


def fit_temperature_kclass(P: np.ndarray, y: np.ndarray) -> float:
    logp = np.log(np.clip(P, EPS, 1.0))
    best, best_t = np.inf, 1.0
    for T in np.linspace(0.3, 3.0, 271):
        z = logp / T
        z = z - z.max(axis=1, keepdims=True)
        q = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        nll = -np.mean(np.log(np.clip(q[np.arange(len(y)), y], EPS, 1)))
        if nll < best:
            best, best_t = nll, float(T)
    return best_t


def apply_temp_binary(p: np.ndarray, T: float) -> np.ndarray:
    z = np.log(np.clip(p, EPS, 1 - EPS) / np.clip(1 - p, EPS, 1 - EPS))
    return 1.0 / (1.0 + np.exp(-z / T))


def apply_platt(p_dev: np.ndarray, y_dev: np.ndarray, p: np.ndarray) -> np.ndarray:
    zf = lambda q: np.log(np.clip(q, EPS, 1 - EPS) / np.clip(1 - q, EPS, 1 - EPS)).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(zf(p_dev), y_dev)
    return m.predict_proba(zf(p))[:, 1]


def plugin_delta(p: np.ndarray, pred: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """General plug-in ΔL of acting on `pred` instead of on one draw from distribution p (the Prop-1
    quantity, defined for any K: L_model(pred; p) - sum_a p(a) L_model(a; p))."""
    n, k = p.shape
    # L_model(l; p) = sum_y p(y) cost(l, y): (n, k) matrix, rows = item, cols = decision label
    L = p @ cost.T
    L_pred = L[np.arange(n), pred]
    L_draw = (p * L).sum(axis=1)
    return L_pred - L_draw


# --------------------------------------------------------------------------- signal builders
def build_signals(dev: dict, test: dict, seed: int = 42, l2d_seeds=(42, 43, 44)) -> dict:
    """All D-3 signals, oriented higher = more worth reviewing, on the TEST split."""
    cost = test["cost"]
    K_out: dict[str, np.ndarray] = {}

    # ---- calibrated-probability family (binary corpora; on the 3-class corpus the harm probability
    #      is 1 - p_hat(normal) and the same threshold ratio is used)
    if test["probs"].shape[1] == 2:
        p_dev = dev["probs"][:, 1]
        p_te = test["probs"][:, 1]
        T = fit_temperature_binary(p_dev, dev["majority"])
        phat_dev = apply_temp_binary(p_dev, T)
        phat_te = apply_temp_binary(p_te, T)
        platt_dev = apply_platt(p_dev, dev["majority"], p_dev)
        platt_te = apply_platt(p_dev, dev["majority"], p_te)
        # plug-in ΔL in the closed binary form of Proposition 1
        cfn, cfp = cost[0, 1], cost[1, 0]
        def plug_bin(f, pred):
            return np.where(pred == 0, f * (cfn + cfp) * (f - FSTAR), (1.0 - f) * (cfn + cfp) * (FSTAR - f))
        K_out["plugin_calib"] = plug_bin(phat_te, test["pred"])
        K_out["plugin_platt"] = plug_bin(platt_te, test["pred"])
        K_out["plugin_ens"] = plug_bin(test["p_bar"][:, 1], test["pred"])
        K_out["absdelta_calib"] = -np.abs(phat_te - FSTAR)
        K_out["lmodel_calib"] = np.where(test["pred"] == 0, phat_te * cfn, (1.0 - phat_te) * cfp)
        calib = {"temperature": T,
                 "dev_nll_before": float(-np.mean(dev["majority"] * np.log(np.clip(p_dev, EPS, 1))
                                                   + (1 - dev["majority"]) * np.log(np.clip(1 - p_dev, EPS, 1)))),
                 "dev_nll_after": float(-np.mean(dev["majority"] * np.log(np.clip(phat_dev, EPS, 1))
                                                  + (1 - dev["majority"]) * np.log(np.clip(1 - phat_dev, EPS, 1)))),
                 "method": "temperature on the primary log-odds (plus Platt on logit(p) for plug-in)"}
    else:
        P_dev, P_te = dev["probs"], test["probs"]
        T = fit_temperature_kclass(P_dev, dev["majority"])
        def temp_k(P):
            z = np.log(np.clip(P, EPS, 1.0)) / T
            z -= z.max(axis=1, keepdims=True)
            q = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
            return q
        phat_dev, phat_te = temp_k(P_dev), temp_k(P_te)
        K_out["plugin_calib"] = plugin_delta(phat_te, test["pred"], cost)
        K_out["plugin_platt"] = K_out["plugin_calib"]          # only one calibrator on the 3-class corpus
        K_out["plugin_ens"] = plugin_delta(test["p_bar"], test["pred"], cost)
        harm_te = 1.0 - phat_te[:, 0]
        K_out["absdelta_calib"] = -np.abs(harm_te - FSTAR)
        K_out["lmodel_calib"] = (phat_te @ cost.T)[np.arange(len(test["pred"])), test["pred"]]
        calib = {"temperature": T, "method": "temperature on the 3-class softmax; harm prob = 1 - p(normal)"}

    # ---- ensemble entropy and ensemble margin of the mean member probability
    from vera.model import margin as _margin, normalised_entropy as _nent  # noqa: E402
    K_out["ens_entropy"] = _nent(test["p_bar"])
    K_out["ens_margin"] = -_margin(test["p_bar"])

    # ---- L2D (Mozannar & Sontag loss on U+D): one loss regressor per expert, rank by g_model - g_rev
    l2d_scores = []
    for s in l2d_seeds:
        g0 = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=s)
        g1 = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=s)
        g0.fit(dev["X"]["UD"], dev["loss_model"])
        g1.fit(dev["X"]["UD"], dev["loss_review"])
        l2d_scores.append(g0.predict(test["X"]["UD"]) - g1.predict(test["X"]["UD"]))
    K_out["l2d_ud"] = np.mean(l2d_scores, axis=0)

    # ---- the ceiling defined once with its true inputs: U+D plus the annotation fraction f
    reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                        l2_regularization=1.0, random_state=seed)
    Xd = np.column_stack([dev["X"]["UD"], dev["f"]])
    Xt = np.column_stack([test["X"]["UD"], test["f"]])
    reg.fit(Xd, dev["y"])
    K_out["ceiling_udf"] = reg.predict(Xt)

    # ---- reproduction of the pre-registered deployable estimator: U+D -> ΔL
    reg2 = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                         l2_regularization=1.0, random_state=seed)
    reg2.fit(dev["X"]["UD"], dev["y"])
    K_out["V_reg_ud"] = reg2.predict(test["X"]["UD"])

    return K_out, calib


def alpha_scan(dev: dict, test: dict, seed: int = 42, iters: int = 4000) -> dict:
    """Refit the deployable estimator on dev against ΔL_alpha, compare against entropy on test."""
    cost = test["cost"]
    out = {}
    if test["probs"].shape[1] != 2:
        return out
    for a in ALPHAS:
        da = _dl_binary_alpha(dev["f"], dev["pred"], cost, a)
        ta = _dl_binary_alpha(test["f"], test["pred"], cost, a)
        reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                            l2_regularization=1.0, random_state=seed)
        reg.fit(dev["X"]["UD"], da["dL"])
        v = reg.predict(test["X"]["UD"])
        ceil = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                             l2_regularization=1.0, random_state=seed)
        ceil.fit(np.column_stack([dev["X"]["UD"], da["f_alpha"]]), da["dL"])
        vc = ceil.predict(np.column_stack([test["X"]["UD"], ta["f_alpha"]]))
        ent = np.array([r["entropy"] for r in test["rows"]], dtype=float)
        res = mt.bootstrap_gain(ta["dL"], {"entropy": ent, "V_reg": v, "ceiling_udf": vc},
                                budget_frac=0.1, iters=iters, seed=seed)
        oracle = float(np.sort(ta["dL"])[::-1][: mt.budget_items(len(ta["dL"]), 0.1)].mean())
        eg = res["entropy"]["gain"]
        for k in ("V_reg", "ceiling_udf"):
            res[k]["headroom_closed_vs_entropy"] = (
                float((res[k]["gain"] - eg) / (oracle - eg)) if abs(oracle - eg) > 1e-9 else float("nan"))
        out[str(a)] = {"mean_dL": float(ta["dL"].mean()), "share_neg": float((ta["dL"] < 0).mean()),
                       "res": res, "oracle": oracle}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "D3_BASELINES.json"))
    ap.add_argument("--bootstrap-iters", type=int, default=4000)
    ap.add_argument("--corpora", default="cc,hx,detox,mhs")
    ap.add_argument("--alpha-corpora", default="cc,hx,detox,mhs")
    ap.add_argument("--no-alpha", action="store_true")
    args = ap.parse_args()

    report: dict = {"stage": "review2-D3", "f_star": FSTAR, "alphas": list(ALPHAS),
                    "bootstrap_iters": args.bootstrap_iters, "corpora": {}}
    for name in args.corpora.split(","):
        name = name.strip()
        print(f"[{name}] loading", flush=True)
        splits = load_hx() if name == "hx" else load_binary(name)
        dev, test = splits["dev"], splits["test"]
        sig, calib = build_signals(dev, test, seed=42)
        signals = {"entropy": np.array([r["entropy"] for r in test["rows"]], dtype=float)}
        signals.update(sig)
        block = {"n_dev": int(len(dev["y"])), "n_test": int(len(test["y"])),
                 "mean_dL": float(test["y"].mean()), "share_neg": float((test["y"] < 0).mean()),
                 "calibration": calib, "budgets": {}}
        for b in ("0.05", "0.1", "0.2"):
            res = mt.bootstrap_gain(test["y"], signals, budget_frac=float(b),
                                    iters=args.bootstrap_iters, seed=42)
            oracle = float(np.sort(test["y"])[::-1][: mt.budget_items(len(test["y"]), float(b))].mean())
            eg = res["entropy"]["gain"]
            for k, v in res.items():
                v["headroom_closed_vs_entropy"] = (
                    float((v["gain"] - eg) / (oracle - eg)) if abs(oracle - eg) > 1e-9 else float("nan"))
            res["oracle"] = {"gain": oracle}
            block["budgets"][b] = res
            g = res["V_reg_ud"]["gain"]
            print(f"[{name}] b={b}: entropy {eg:+.3f} | V_reg {g:+.3f} (Δ {res['V_reg_ud']['diff_vs_ref']:+.3f}) "
                  f"| plugin_calib {res['plugin_calib']['gain']:+.3f} "
                  f"| ceiling_udf {res['ceiling_udf']['gain']:+.3f}", flush=True)
        if name in args.alpha_corpora.split(",") and not args.no_alpha:
            print(f"[{name}] alpha scan", flush=True)
            block["alpha_scan"] = alpha_scan(dev, test, seed=42, iters=args.bootstrap_iters)
        report["corpora"][name] = block

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
