#!/usr/bin/env python3
"""m1_finite_annotator.py — finite-annotator bias in the slot-value target (revision plan §3, M1).

The target ΔL of an item is computed from the empirical annotation distribution f_hat = k/m. The
plug-in estimate of the reviewer-loss term is downward biased for the latent prevalence p:

    E[ f_hat (1 - f_hat) ] = p (1 - p) * (m - 1) / m

so the plug-in overstates the value of a review by (cFN + cFP) p(1-p) / m per item. This script
recomputes the target two further ways on every corpus and re-runs the ranking endpoint:

  plugin     ΔL(f_hat)                              the paper's target of record
  unbiased   ΔL with p(1-p) replaced by k(m-k)/[m(m-1)]   (0 when m=1: item reported as missing)
  betabinom  ΔL under a Beta-Binomial hierarchical posterior fitted on the dev split

For the K-class corpus (HateXplain, 3 annotators) the same correction is applied to the
cross-product terms: k_a k_y / (m (m - 1)) is unbiased for p_a p_y, a != y.

Endpoints (dev fit, test read once, paired bootstrap 4,000 resamples, seed 42): mean ΔL, share of
negative slots, Spearman rank correlation between plugin and corrected target, top-10% overlap of
the deployable estimator, and the gain-per-slot comparison of the deployable estimator against
entropy on the corrected target.

  python scripts/m1_finite_annotator.py --out numbers/M1_FINITE_ANNOTATOR.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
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
BUDGETS = ("0.05", "0.1", "0.2")


# --------------------------------------------------------------------------- annotation counts
def _load_detox_counts() -> dict[str, tuple[int, int]]:
    """rev_id -> (m, k) from the released toxicity_annotations.tsv (one row per worker)."""
    path = Path("/home/ubuntu/datasets/raw/wikipedia_detox/toxicity_annotations.tsv")
    if not path.exists():
        path = ROOT / "data" / "wikipedia_detox" / "toxicity_annotations.tsv"
    out: dict[str, list] = {}
    with path.open() as fh:
        header = fh.readline().rstrip("\n").split("\t")
        i_id, i_tox = header.index("rev_id"), header.index("toxicity")
        for line in fh:
            p = line.rstrip("\n").split("\t")
            rec = out.setdefault(p[i_id], [0, 0])
            rec[0] += 1
            rec[1] += int(float(p[i_tox]))
    return {k: (v[0], v[1]) for k, v in out.items()}


def counts_for(name: str, split: str, rows: list[dict], cache: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (k, m) arrays aligned with `rows`."""
    if name == "cc":
        if "cc" not in cache:
            blob = json.loads((ROOT / "numbers" / "CC_ANNOTATOR_COUNTS.json").read_text())
            cache["cc"] = {s: {r[0]: (r[1], r[2]) for r in blob["rows"][s]} for s in blob["rows"]}
        tab = cache["cc"][split]
        k = np.array([tab[r["post_id"]][1] for r in rows], dtype=float)
        m = np.array([tab[r["post_id"]][0] for r in rows], dtype=float)
    elif name == "detox":
        if "detox" not in cache:
            cache["detox"] = _load_detox_counts()
        tab = cache["detox"]
        k = np.array([tab[str(r["rev_id"])][1] for r in rows], dtype=float)
        m = np.array([tab[str(r["rev_id"])][0] for r in rows], dtype=float)
    elif name == "mhs":
        m = np.array([float(r["n_ann"]) for r in rows])
        f = np.array([float(r["f"]) for r in rows])
        k = np.round(f * m)
    else:
        raise ValueError(name)
    return k, m


# --------------------------------------------------------------------------- targets
def dl_binary(f: np.ndarray, pred: np.ndarray, cost: np.ndarray, var_term: np.ndarray | None = None) -> np.ndarray:
    """ΔL(pred) with the reviewer-loss term (cFN + cFP) * V, V = p(1-p) (plugin) or its correction."""
    cfn, cfp = cost[0, 1], cost[1, 0]
    v = f * (1.0 - f) if var_term is None else var_term
    loss_model = np.where(pred == 0, cfn * f, cfp * (1.0 - f))
    loss_review = (cfn + cfp) * v
    return loss_model - loss_review


def fit_beta_binom(k: np.ndarray, m: np.ndarray) -> tuple[float, float]:
    """MLE of Beta(a, b) for p ~ Beta(a, b), k | p ~ Binom(m, p) (beta-binomial marginal)."""
    from scipy.special import betaln, gammaln

    def nll(theta):
        a, b = np.exp(theta)
        return -float(np.sum(
            gammaln(m + 1) - gammaln(k + 1) - gammaln(m - k + 1)
            + betaln(k + a, m - k + b) - betaln(a, b)))

    pbar = float((k.sum()) / max(m.sum(), 1))
    x0 = np.log([pbar * 4.0, (1 - pbar) * 4.0])
    res = minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 400})
    a, b = np.exp(res.x)
    return float(a), float(b)


def bb_expectation(k: np.ndarray, m: np.ndarray, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Posterior mean E[p|k,m] and E[p(1-p)|k,m] under Beta(a, b) prior (all items with m >= 1)."""
    alpha, beta = a + k, b + m - k
    mean = alpha / (alpha + beta)
    var = alpha * beta / ((alpha + beta) ** 2 * (alpha + beta + 1.0))
    return mean, var


def dl_kclass(counts: np.ndarray, pred: np.ndarray, cost: np.ndarray, corrected: bool) -> np.ndarray:
    """ΔL for K-class with count matrix `counts` (n, K). `corrected` uses k_a k_y/(m(m-1))."""
    m = counts.sum(axis=1)
    P = counts / np.maximum(m[:, None], 1.0)
    L_pred = P @ cost.T
    L_model = L_pred[np.arange(len(pred)), pred]
    if corrected:
        cc = counts[:, :, None] * counts[:, None, :]
        denom = np.maximum(m * (m - 1.0), 1.0)
        Q = cc / denom[:, None, None]          # unbiased for p_a p_y (a != y); the cost diagonal is zero
        L_review = np.einsum("nij,ij->n", Q, cost)
    else:
        L_review = np.einsum("ni,ij,nj->n", P, cost, P)
    return L_model - L_review


# --------------------------------------------------------------------------- per corpus
def run_corpus(name: str, iters: int, cache: dict) -> dict:
    print(f"[{name}] loading", flush=True)
    if name == "hx":
        import hx_ceiling as hc  # noqa: E402
        import vera.review as rv  # noqa: E402

        cfg = json.loads((ROOT / "configs" / "killtest.json").read_text())
        cost = rv.cost_matrix(cfg)
        out = {}
        for split in ("dev", "test"):
            d = hc.load_split(split)
            rows, probs = d["rows"], d["probs"]
            r = rv.review_value(probs, d["annotators"], cost, draws=0, seed=42)
            import vera.data as hxd  # noqa: E402
            counts = np.zeros((len(rows), len(hxd.LABELS)))
            for i, a in enumerate(d["annotators"]):
                for lab in a:
                    counts[i, hxd.LABEL2ID[lab] if not isinstance(lab, (int, np.integer)) else int(lab)] += 1
            y_plugin = r["dL"]
            y_corr = dl_kclass(counts, r["pred"], cost, corrected=True)
            # binary variance form is not defined here; the K-class correction is the counterpart
            out[split] = {"rows": rows, "pred": r["pred"], "cost": cost,
                          "y_plugin": y_plugin, "y_corr": y_corr, "y_bb": y_plugin.copy(),
                          "counts": counts, "m": counts.sum(axis=1)}
        name_key = "hx"
    else:
        splits = d3.load_binary(name)
        dev, test = splits["dev"], splits["test"]
        cost = test["cost"]
        out = {}
        for split, sp in (("dev", dev), ("test", test)):
            rows = sp["rows"]
            k, m = counts_for(name, split, rows, cache)
            f = sp["f"]
            # k = round(f * m): a mismatch above float32 noise means the mirror row is a different
            # annotation batch of the same text, so the count is unusable for that item
            bad = np.abs(k / np.maximum(m, 1) - f) > 1e-6
            var_plugin = f * (1.0 - f)
            with np.errstate(invalid="ignore", divide="ignore"):
                var_unb = np.where((m > 1) & ~bad, k * (m - k) / (m * (m - 1.0)), np.nan)
            y_plugin = dl_binary(f, sp["pred"], cost, var_plugin)
            y_corr = dl_binary(f, sp["pred"], cost, np.nan_to_num(var_unb, nan=var_plugin))
            out[split] = {"rows": rows, "pred": sp["pred"], "cost": cost, "f": f, "k": k, "m": m,
                          "X": sp["X"], "y_plugin": y_plugin, "y_corr": y_corr,
                          "m_le_1": int((m <= 1).sum()), "m_mismatch": int(bad.sum())}
        name_key = name

    # Beta-Binomial on dev (binary corpora only; HX skipped: counts are 3 and the BB prior is not fitted)
    if name != "hx":
        dev = out["dev"]
        ok = dev["m"] > 1
        a, b = fit_beta_binom(dev["k"][ok], dev["m"][ok])
        for split in ("dev", "test"):
            sp = out[split]
            mean_bb, var_bb = bb_expectation(sp["k"], sp["m"], a, b)
            pbar = float((sp["k"].sum()) / sp["m"].sum())
            a0, b0 = pbar * (a + b), (1 - pbar) * (a + b)
            _, var0 = bb_expectation(sp["k"], sp["m"], a0, b0)
            if name == "hx":
                sp["y_bb"] = sp["y_plugin"]
            else:
                sp["y_bb"] = dl_binary(mean_bb, sp["pred"], sp["cost"], var_bb)
                sp["y_bb_prior_only"] = dl_binary(mean_bb, sp["pred"], sp["cost"], var0)
        bb_info = {"a": a, "b": b, "prior_mean": a / (a + b), "prior_strength": a + b}
    else:
        bb_info = None

    # ---- summary + endpoint on plugin vs corrected target
    res: dict = {"n_dev": int(len(out["dev"]["y_plugin"])), "n_test": int(len(out["test"]["y_plugin"]))}
    if name != "hx":
        m = out["test"]["m"]
        res["m_stats"] = {"mean": float(m.mean()), "median": float(np.median(m)), "min": float(m.min()),
                          "max": float(m.max()),
                          "share_m1": float((m == 1).mean()),
                          "share_m2": float((m == 2).mean()),
                          "share_ge3": float((m >= 3).mean())}
        res["items_m_missing"] = {"dev": out["dev"]["m_le_1"], "test": out["test"]["m_le_1"]}
        res["m_mismatch"] = {"dev": out["dev"]["m_mismatch"], "test": out["test"]["m_mismatch"]}
        if name == "cc":
            blob = json.loads((ROOT / "numbers" / "CC_ANNOTATOR_COUNTS.json").read_text())
            res["m_histogram_all70k"] = blob["m_histogram"]
            res["match"] = blob["match"]
    res["beta_binomial"] = bb_info

    for split in ("dev", "test"):
        sp = out[split]
        res[f"{split}_target"] = {
            "mean_plugin": float(sp["y_plugin"].mean()),
            "mean_unbiased": float(sp["y_corr"].mean()),
            "mean_betabinom": float(sp["y_bb"].mean()),
            "share_zero_plugin": float((sp["y_plugin"] == 0).mean()),
            "share_neg_plugin": float((sp["y_plugin"] < 0).mean()),
            "share_zero_unbiased": float((sp["y_corr"] == 0).mean()),
            "share_neg_unbiased": float((sp["y_corr"] < 0).mean()),
            "spearman_plugin_unbiased": mt.spearman(sp["y_plugin"], sp["y_corr"]),
            "share_positive_plugin": float((sp["y_plugin"] > 0).mean()),
            "share_positive_unbiased": float((sp["y_corr"] > 0).mean()),
        }

    # ---- refit the deployable estimator on each target; compare against entropy on that target
    def features(sp):
        if name == "hx":
            import hx_ceiling as hc  # noqa: E402
            return hc.matrix(sp["rows"], d3.U_HX + d3.D_HX)
        return sp["X"]["UD"]

    def signal_entropy(sp):
        return np.array([r["entropy"] for r in sp["rows"]], dtype=float)

    endpoint = {}
    dev, test = out["dev"], out["test"]
    Xd, Xt = features(dev), features(test)
    S_d, S_t = signal_entropy(dev), signal_entropy(test)

    for tgt in ("y_plugin", "y_corr", "y_bb"):
        yd, yt = dev[tgt], test[tgt]
        reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                            l2_regularization=1.0, random_state=42).fit(Xd, yd)
        v_reg = reg.predict(Xt)
        lin = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xd, yd)
        v_lin = lin.predict(Xt)
        sig = {"entropy": S_t, "V_reg": v_reg, "V_lin": v_lin}
        block = {}
        for b in BUDGETS:
            r = mt.bootstrap_gain(yt, sig, budget_frac=float(b), iters=(iters if b == "0.1" else max(1000, iters // 4)), seed=42)
            oracle = float(np.sort(yt)[::-1][: mt.budget_items(len(yt), float(b))].mean())
            eg = r["entropy"]["gain"]
            for k in ("V_reg", "V_lin"):
                r[k]["headroom_closed_vs_entropy"] = (
                    float((r[k]["gain"] - eg) / (oracle - eg)) if abs(oracle - eg) > 1e-9 else float("nan"))
            r["oracle"] = {"gain": oracle}
            block[b] = r
        endpoint[tgt] = block
    res["endpoint"] = endpoint

    # ---- how much of the top-10% set changes under the correction (V_reg ranking)
    k10 = mt.budget_items(len(test["y_plugin"]), 0.1)
    reg_p = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=42).fit(Xd, dev["y_plugin"])
    reg_c = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=42).fit(Xd, dev["y_corr"])
    top_p = set(np.argsort(-reg_p.predict(Xt))[:k10].tolist())
    top_c = set(np.argsort(-reg_c.predict(Xt))[:k10].tolist())
    res["top10_overlap_v_reg"] = len(top_p & top_c) / k10
    res["top10_overlap_targets"] = float(
        len(set(np.argsort(-test["y_plugin"])[:k10].tolist()) & set(np.argsort(-test["y_corr"])[:k10].tolist())) / k10)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "M1_FINITE_ANNOTATOR.json"))
    ap.add_argument("--bootstrap-iters", type=int, default=4000)
    ap.add_argument("--corpora", default="cc,detox,mhs,hx")
    args = ap.parse_args()
    report = {"stage": "revision-20261218-M1", "f_star": d3.FSTAR, "bootstrap_iters": args.bootstrap_iters,
              "corpora": {}}
    cache: dict = {}
    for name in [c.strip() for c in args.corpora.split(",")]:
        report["corpora"][name] = run_corpus(name, args.bootstrap_iters, cache)
        print(f"[{name}] done", flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
