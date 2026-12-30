#!/usr/bin/env python3
"""mhs_confirm.py — Step 3 confirmatory run on Measuring Hate Speech under notes/STEP3_PREREG.md.

Frozen rule (STEP3_PREREG.md, sha256 9fa3d632…): item set = comments with >=2 annotations; positive
annotation iff hatespeech == 2 (0/1 negative); f = share positive; majority = f >= 0.5; split by
sha1(str(comment_id)) mod 100 (<60 train, <80 dev, else test); three members from scratch on the train
split with the §4.2-4.3 recipe, seed 42; features U/D/CEIL of features_cc.py; estimator fitted on dev
(family by 5-fold CV endpoint), pre-registered V_reg_UD; paired bootstrap 4,000 resamples seed 42;
budgets 5/10/20%; cost 10:2, f* = 1/6.

Subcommands
  members   train xlm-roberta-base (primary), roberta-base, microsoft/deberta-v3-base from scratch on the
            MHS train split and score dev/test (primary: deterministic pass + K=10 seeded MC dropout)
  features  U/D/CEIL rows for dev and test -> results/mhs/features_mhs_{dev,test}.json
  estimate  dL, V-hat per block, dev-CV family, paired bootstrap, shuffled-control seed null, the declared
            robustness rows, verdict -> numbers/MHS_CONFIRM.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PARQUET = "/home/ubuntu/datasets/raw/measuring_hate_speech/measuring-hate-speech.parquet"
OUT_DIR = ROOT / "results" / "mhs"
NUMBERS = ROOT / "numbers" / "MHS_CONFIRM.json"
MEMBERS = ["xlm-roberta-base", "roberta-base", "microsoft/deberta-v3-base"]
PRIMARY = "xlm-roberta-base"
SEED = 42
EPS = 1e-12

U_FEATURES = ["entropy", "margin", "p_max", "prob_normal", "prob_toxic", "mc_var_total"]
D_FEATURES = ["ens_js_mean", "ens_js_max", "ens_vote_entropy", "ens_agree_primary",
              "ens_prob_toxic_std", "ens_mean_pmax"]
CEIL_FEATURES = ["ambiguity", "flip_prob", "p_model_correct"]


def short_name(model_name: str) -> str:
    return model_name.split("/")[-1]


def split_of(cid: int) -> str:
    h = int(hashlib.sha1(str(int(cid)).encode()).hexdigest(), 16) % 100
    return "train" if h < 60 else ("dev" if h < 80 else "test")


def load_items() -> pd.DataFrame:
    """Eligible comments: >=2 annotations under the declared binarisation, with f and split."""
    df = pd.read_parquet(PARQUET, columns=["comment_id", "annotator_id", "platform", "text", "hatespeech"])
    df["pos"] = (df["hatespeech"] == 2).astype(float)
    g = df.groupby("comment_id").agg(n_ann=("pos", "size"), k_pos=("pos", "sum"))
    g = g[g["n_ann"] >= 2].copy()
    meta = df.groupby("comment_id").agg(text=("text", "first"), platform=("platform", "first"))
    g = g.join(meta)
    g["f"] = g["k_pos"] / g["n_ann"]
    g["label"] = (g["f"] >= 0.5).astype(int)
    g["split"] = [split_of(c) for c in g.index]
    g = g.reset_index()
    return g


def binary_metrics(y, pred) -> dict:
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"accuracy": float((pred == y).mean()),
            "f1_toxic": float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
            "precision_toxic": float(prec), "recall_toxic": float(rec),
            "pred_pos_rate": float((pred == 1).mean()), "true_pos_rate": float((y == 1).mean()),
            "fpr": float(fpr)}


# --------------------------------------------------------------------------- members


def cmd_members(args) -> int:
    import torch
    from vera.model import load_model, predict_probs, train_detector

    cfg = json.loads((ROOT / "configs" / "step1_cc.json").read_text())
    items = load_items()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    def recs(split):
        d = items[items["split"] == split].sort_values("comment_id")
        return [{"rev_id": str(int(r.comment_id)), "tokens": str(r.text).split(), "f": float(r.f)} for r in d.itertuples()]

    train, dev, test = recs("train"), recs("dev"), recs("test")
    labels = [int(it["f"] >= 0.5) for it in train]
    pos = float(np.mean(labels))
    class_weights = [0.5 / max(1e-6, 1 - pos), 0.5 / max(1e-6, pos)]
    print(f"[data] train={len(train):,} dev={len(dev):,} test={len(test):,} pos_rate={pos:.4f} "
          f"weights={['%.3f' % w for w in class_weights]}", flush=True)

    for model_name in MEMBERS:
        short = short_name(model_name)
        ckpt = OUT_DIR / f"ckpt_{short}"
        art_path = OUT_DIR / f"member_{short}.json"
        if art_path.exists():
            print(f"[{short}] artefact present, skipping", flush=True)
            continue
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        trained_seconds = train_loss = None
        if (ckpt / "config.json").exists() and not getattr(args, "reuse_checkpoint", False):
            raise SystemExit(
                f"[{short}] checkpoint already present at {ckpt}: a confirmatory run must train from scratch. "
                "Move the directory away, or pass --reuse-checkpoint only for a re-score of an existing run.")
        if (ckpt / "config.json").exists():
            print(f"[{short}] checkpoint present — re-scoring from {ckpt} (--reuse-checkpoint)", flush=True)
            model, tokenizer, device = load_model(model_name, num_labels=2, ckpt=str(ckpt))
        else:
            model, tokenizer, device = load_model(model_name, num_labels=2)
            print(f"[{short}] training on {device}", flush=True)
            t0 = time.time()
            stats = train_detector(model, tokenizer, train, epochs=int(cfg["epochs"]),
                                   batch_size=int(cfg["batch_size"]), lr=float(cfg["lr"]),
                                   max_len=int(cfg["max_len"]), seed=SEED, labels=labels,
                                   class_weights=class_weights)
            trained_seconds = time.time() - t0
            train_loss = float(stats["train_loss"])
            ckpt.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(ckpt)
            tokenizer.save_pretrained(ckpt)
            print(f"[{short}] trained in {trained_seconds / 60:.1f} min (loss {train_loss:.4f})", flush=True)

        blocks = {}
        for name, sub in (("dev", dev), ("test", test)):
            y = np.array([int(it["f"] >= 0.5) for it in sub])
            probs, _ = predict_probs(model, tokenizer, sub, max_len=int(cfg["max_len"]), mc_dropout=0)
            b = {"rev_ids": [it["rev_id"] for it in sub], "f": [float(it["f"]) for it in sub],
                 "probs": probs.tolist(), "metrics": binary_metrics(y, probs.argmax(1))}
            if model_name == PRIMARY:
                _, var = predict_probs(model, tokenizer, sub, max_len=int(cfg["max_len"]),
                                       mc_dropout=int(cfg["mc_dropout_K"]), seed=int(cfg["mc_seed"]))
                b["mc_var"] = var.sum(1).tolist()
            blocks[name] = b
            print(f"[{short}] {name}: {b['metrics']}", flush=True)
        artefact = {"stage": "step3_confirm", "model_name": model_name, "short": short, "seed": SEED,
                    "dataset": "measuring_hate_speech", "primary": model_name == PRIMARY,
                    "config": {k: cfg[k] for k in ("epochs", "batch_size", "lr", "max_len", "mc_dropout_K", "mc_seed")},
                    "class_weights": class_weights, "ckpt": str(ckpt),
                    "train_seconds": trained_seconds, "train_loss": train_loss,
                    "dev": blocks["dev"], "test": blocks["test"]}
        art_path.write_text(json.dumps(artefact))
        print(f"[{short}] wrote {art_path}", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return 0


# --------------------------------------------------------------------------- features


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, None); q = np.clip(np.asarray(q, dtype=float), EPS, None)
    p = p / p.sum(-1, keepdims=True); q = q / q.sum(-1, keepdims=True)
    m = 0.5 * (p + q)
    kl = lambda a, b: (a * np.log2(a / b)).sum(-1)  # noqa: E731
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def cmd_features(args) -> int:
    items = load_items().set_index("comment_id")
    names = ["primary"] + sorted(short_name(m) for m in MEMBERS if m != PRIMARY)
    arts = {}
    for m in MEMBERS:
        s = short_name(m)
        arts["primary" if m == PRIMARY else s] = json.loads((OUT_DIR / f"member_{s}.json").read_text())

    for split in ("dev", "test"):
        rev_ids = arts["primary"][split]["rev_ids"]
        f = np.array(arts["primary"][split]["f"], dtype=float)
        probs_all = {k: np.array(a[split]["probs"], dtype=float) for k, a in arts.items()}
        for k, a in arts.items():
            if a[split]["rev_ids"] != rev_ids:
                raise SystemExit(f"{k}: alignment mismatch on {split}")
        mc_var = np.array(arts["primary"][split]["mc_var"], dtype=float)
        n = len(rev_ids)
        pair_js = []
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                pair_js.append(js_divergence(probs_all[names[a]], probs_all[names[b]]))
        pair_js = np.array(pair_js)
        votes = np.stack([probs_all[k].argmax(1) for k in names], axis=1)
        vote_counts = np.stack([(votes == c).sum(1) for c in range(2)], axis=1).astype(float)
        vote_p = vote_counts / vote_counts.sum(1, keepdims=True)
        vote_entropy = -(np.clip(vote_p, EPS, None) * np.log(np.clip(vote_p, EPS, None))).sum(1) / np.log(2)
        pp = probs_all["primary"]; pred = pp.argmax(1)
        disc = {"ens_js_mean": pair_js.mean(0), "ens_js_max": pair_js.max(0), "ens_vote_entropy": vote_entropy,
                "ens_agree_primary": (votes == pred[:, None]).mean(1),
                "ens_prob_toxic_std": np.stack([probs_all[k][:, 1] for k in names], axis=1).std(1),
                "ens_mean_pmax": np.stack([probs_all[k].max(1) for k in names], axis=1).mean(1)}
        ent = -(np.clip(pp, EPS, 1.0) * np.log(np.clip(pp, EPS, 1.0))).sum(1) / np.log(2)
        srt = np.sort(pp, axis=1)
        unc = {"entropy": ent, "margin": srt[:, -1] - srt[:, -2], "p_max": pp.max(1),
               "prob_normal": pp[:, 0], "prob_toxic": pp[:, 1], "mc_var_total": mc_var}
        p_ann = np.stack([1.0 - f, f], axis=1)
        ceil = {"ambiguity": 1.0 - p_ann.max(1), "flip_prob": 1.0 - p_ann[np.arange(n), pred],
                "p_model_correct": p_ann[np.arange(n), pred]}
        rows = []
        for i, rv in enumerate(rev_ids):
            it = items.loc[int(rv)]
            row = {"rev_id": rv, "f": float(f[i]), "pred": int(pred[i]), "n_ann": int(it.n_ann),
                   "platform": int(it.platform), "split": split}
            row.update({k: float(v[i]) for k, v in unc.items()})
            row.update({k: float(v[i]) for k, v in disc.items()})
            row.update({k: float(v[i]) for k, v in ceil.items()})
            rows.append(row)
        out = {"stage": "step3_confirm", "split": split, "n": n, "members": names,
               "feature_blocks": {"U": U_FEATURES, "D": D_FEATURES, "CEILING": CEIL_FEATURES},
               "member_metrics": {k: a[split]["metrics"] for k, a in arts.items()}, "items": rows}
        (OUT_DIR / f"features_mhs_{split}.json").write_text(json.dumps(out))
        print(f"[{split}] wrote features (n={n})", flush=True)
    return 0


# --------------------------------------------------------------------------- estimate


def cmd_estimate(args) -> int:
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from vera import metrics as mt
    from vera.review_cc import cost_matrix_cc, review_value_cc

    cfg = json.loads((ROOT / "configs" / "step1_cc.json").read_text())
    cost = cost_matrix_cc(cfg)
    dev = json.loads((OUT_DIR / "features_mhs_dev.json").read_text())
    test = json.loads((OUT_DIR / "features_mhs_test.json").read_text())
    dev_rows, test_rows = dev["items"], test["items"]

    def targets(rows):
        probs = np.column_stack([np.array([r["prob_normal"] for r in rows]),
                                 np.array([r["prob_toxic"] for r in rows])])
        tf = np.array([r["f"] for r in rows], dtype=float)
        return review_value_cc(probs, tf, items=[{"tox_frac": x} for x in tf], cost=cost, draws=0)

    rv_dev, rv_test = targets(dev_rows), targets(test_rows)
    y_dev, y_test = rv_dev["dL"], rv_test["dL"]

    def matrix(rows, names):
        return np.column_stack([np.array([r[n] for r in rows], dtype=float) for n in names])

    blocks = {"U": U_FEATURES, "D": D_FEATURES, "UD": U_FEATURES + D_FEATURES, "CEIL": CEIL_FEATURES}
    Xd = {k: matrix(dev_rows, v) for k, v in blocks.items()}
    Xt = {k: matrix(test_rows, v) for k, v in blocks.items()}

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
        models[f"reg_{key}"], preds[f"reg_{key}"] = fit_reg(Xd[key], y_dev, Xt[key])
        models[f"clf_{key}"], preds[f"clf_{key}"] = fit_clf(Xd[key], (y_dev > 0).astype(int), Xt[key])
    models["reg_UD_linear"], preds["reg_UD_linear"] = fit_reg(Xd["UD"], y_dev, Xt["UD"], linear=True)

    oof = {k: np.zeros(len(y_dev)) for k in ("reg", "clf", "linear")}
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=SEED).split(Xd["UD"]):
        oof["reg"][te] = fit_reg(Xd["UD"][tr], y_dev[tr], Xd["UD"][te])[1]
        oof["linear"][te] = fit_reg(Xd["UD"][tr], y_dev[tr], Xd["UD"][te], linear=True)[1]
        oof["clf"][te] = fit_clf(Xd["UD"][tr], (y_dev[tr] > 0).astype(int), Xd["UD"][te])[1]
    cv_gains = {k: float(mt.gain_per_slot(y_dev, mt.order_by_signal(v), 0.1)) for k, v in oof.items()}
    sel = max(cv_gains, key=cv_gains.get)
    variant_key = {"reg": "V_reg_UD", "clf": "V_clf_UD", "linear": "V_reg_UD_linear"}[sel]

    # shuffled control: seed 42 fit to a permuted dev target, plus its 20-permutation null (declared rule)
    pos = (y_test > 0).astype(int)

    def shuffled_auc(seed: int) -> float:
        rng = np.random.default_rng(seed)
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=SEED)
        m.fit(Xd["UD"], rng.permutation(y_dev))
        return float(mt.auc(m.predict(Xt["UD"]), pos))

    sh42 = shuffled_auc(SEED)
    null_aucs = [shuffled_auc(s) for s in range(1000, 1020)]
    na = np.array(null_aucs)
    shuffled_null = {"seed42_auc": sh42, "null_mean": float(na.mean()), "null_sd": float(na.std(ddof=1)),
                     "null_min": float(na.min()), "null_max": float(na.max()),
                     "null_auc": null_aucs, "z_of_seed42_vs_null": float((sh42 - na.mean()) / na.std(ddof=1)),
                     "within_3sd": bool(abs(sh42 - na.mean()) <= 3 * na.std(ddof=1))}
    print(f"[shuffled] seed42 {sh42:.3f}; null mean {na.mean():.3f} sd {na.std(ddof=1):.3f} "
          f"[{na.min():.3f}, {na.max():.3f}]", flush=True)

    singles = {"margin_low": -np.array([r["margin"] for r in test_rows]),
               "mc_dropout": np.array([r["mc_var_total"] for r in test_rows]),
               "ens_js_mean": np.array([r["ens_js_mean"] for r in test_rows]),
               "ens_js_max": np.array([r["ens_js_max"] for r in test_rows]),
               "ens_vote_entropy": np.array([r["ens_vote_entropy"] for r in test_rows]),
               "ens_agree_primary_low": -np.array([r["ens_agree_primary"] for r in test_rows]),
               "ens_prob_toxic_std": np.array([r["ens_prob_toxic_std"] for r in test_rows]),
               "ens_mean_pmax_low": -np.array([r["ens_mean_pmax"] for r in test_rows]),
               "ambiguity_ceiling": np.array([r["ambiguity"] for r in test_rows]),
               "flip_prob_ceiling": np.array([r["flip_prob"] for r in test_rows])}
    ent = np.array([r["entropy"] for r in test_rows])
    signals = {"entropy": ent, **singles, "V_reg_U": preds["reg_U"], "V_reg_D": preds["reg_D"],
               "V_reg_UD": preds["reg_UD"], "V_clf_UD": preds["clf_UD"],
               "V_reg_UD_linear": preds["reg_UD_linear"], "V_reg_CEIL": preds["reg_CEIL"],
               "V_clf_CEIL": preds["clf_CEIL"], "oracle": y_test}

    budgets = [0.05, 0.10, 0.20]
    boot = {}
    iters = int(args.bootstrap_iters)
    for b in budgets:
        res = mt.bootstrap_gain(y_test, signals, b, iters=iters, seed=SEED)
        oracle = float(np.sort(y_test)[::-1][:mt.budget_items(len(y_test), b)].mean())
        eg = res["entropy"]["gain"]
        for k, v in res.items():
            v["headroom_closed_vs_entropy"] = float((v["gain"] - eg) / (oracle - eg)) if abs(oracle - eg) > 1e-9 else float("nan")
        res["oracle_sorted"] = {"gain": oracle}
        boot[str(b)] = res
        print(f"[boot {b:.0%}] " + ", ".join(
            f"{k}: Δ={v.get('diff_vs_ref', 0):+.3f} mde={v.get('mde', float('nan')):.3f} p={v.get('p_gt_ref', float('nan')):.2f}"
            for k, v in res.items() if k.startswith("V_") or k == "oracle"), flush=True)

    eps = {b: {"delta": float(boot[str(b)]["V_reg_UD"]["diff_vs_ref"]),
               "ci_low": float(boot[str(b)]["V_reg_UD"]["diff_ci_low"]),
               "ci_high": float(boot[str(b)]["V_reg_UD"]["diff_ci_high"]),
               "mde": float(boot[str(b)]["V_reg_UD"]["mde"]),
               "p_gt_ref": float(boot[str(b)]["V_reg_UD"]["p_gt_ref"]),
               "headroom_closed": float(boot[str(b)]["V_reg_UD"]["headroom_closed_vs_entropy"])}
           for b in ("0.05", "0.1", "0.2")}
    signs = [np.sign(eps[b]["delta"]) for b in ("0.05", "0.1", "0.2")]
    f1 = {m: dev["member_metrics"][m]["f1_toxic"] for m in dev["member_metrics"]}
    f1_test = {m: test["member_metrics"][m]["f1_toxic"] for m in test["member_metrics"]}
    checks = {"delta_gt_mde_at_10": bool(eps["0.1"]["delta"] > eps["0.1"]["mde"]),
              "p_ge_0.95_at_10": bool(eps["0.1"]["p_gt_ref"] >= 0.95),
              "same_positive_sign_all_budgets": bool(len(set(signs)) == 1 and signs[0] > 0),
              "shuffled_control_in_null_band": bool(shuffled_null["within_3sd"]),
              "mde_le_0.25_at_10": bool(eps["0.1"]["mde"] <= 0.25),
              "primary_test_f1_ge_0.70": bool(f1_test["primary"] >= 0.70),
              "all_member_test_f1_ge_0.65": bool(min(f1_test.values()) >= 0.65)}
    verdict = "GO" if all(checks.values()) else "KILL"
    print(f"[verdict] {verdict} {checks}", flush=True)

    # declared robustness rows (not gate)
    def subset_endpoint(mask):
        r = mt.bootstrap_gain(y_test[mask], {"entropy": ent[mask], "V_reg_UD": preds["reg_UD"][mask]}, 0.10,
                              iters=iters, seed=SEED)
        return {"n": int(mask.sum()), "delta": float(r["V_reg_UD"]["diff_vs_ref"]),
                "mde": float(r["V_reg_UD"]["mde"]), "p_gt_ref": float(r["V_reg_UD"]["p_gt_ref"])}

    n_ann = np.array([r["n_ann"] for r in test_rows])
    robustness = {"ge3_annotations_test": subset_endpoint(n_ann >= 3)}
    for p in sorted({r["platform"] for r in test_rows}):
        robustness[f"platform_{p}"] = subset_endpoint(np.array([r["platform"] == p for r in test_rows]))

    maj = (np.array([r["f"] for r in test_rows]) >= 0.5).astype(int)
    pred = np.array([r["pred"] for r in test_rows])
    strata = {f"platform_{p}": {"n": int(sum(r["platform"] == p for r in test_rows)),
                                "base_rate": float(maj[[r["platform"] == p for r in test_rows]].mean()),
                                **binary_metrics(maj[[r["platform"] == p for r in test_rows]],
                                                 pred[[r["platform"] == p for r in test_rows]])}
              for p in sorted({r["platform"] for r in test_rows})}

    aucs = {k: mt.auc(v, pos) for k, v in singles.items()}
    aucs.update({"entropy": mt.auc(ent, pos), "V_reg_U": mt.auc(preds["reg_U"], pos),
                 "V_reg_D": mt.auc(preds["reg_D"], pos), "V_reg_UD": mt.auc(preds["reg_UD"], pos),
                 "V_clf_UD": mt.auc(preds["clf_UD"], pos), "V_reg_UD_linear": mt.auc(preds["reg_UD_linear"], pos),
                 "V_reg_CEIL": mt.auc(preds["reg_CEIL"], pos), "V_clf_CEIL": mt.auc(preds["clf_CEIL"], pos)})

    out = {"pilot": "STEP3_CONFIRM — confirmatory run under notes/STEP3_PREREG.md (frozen 2026-12-17 15:25, "
                    "sha256 9fa3d6328bbcc7efe6b100b80c1b1ea0fb105377417cc647de269b65332d8b98)",
           "corpus": "Measuring Hate Speech (Kennedy et al. 2020; HF ucberkeley-dlab/measuring-hate-speech; CC-BY-4.0)",
           "binarisation": "positive annotation iff hatespeech == 2; negative iff 0 or 1; comments with >=2 annotations",
           "n_dev": int(len(dev_rows)), "n_test": int(len(test_rows)),
           "members": dev["members"],
           "member_metrics": {"dev": dev["member_metrics"], "test": test["member_metrics"]},
           "blocks": blocks,
           "dev_cv": {"gains_at_10pct": cv_gains, "selected": sel, "variant_key": variant_key,
                      "criterion": "5-fold CV on dev, endpoint = gain per slot @10% (test not consulted)"},
           "targets": {"mean_dL": float(y_test.mean()), "share_zero": float((y_test == 0).mean()),
                       "share_negative": float((y_test < 0).mean()), "share_positive": float((y_test > 0).mean())},
           "budgets": boot, "auc": aucs, "sha_strata": strata, "robustness": robustness,
           "endpoint_by_budget": eps, "shuffled_null": shuffled_null,
           "checks": checks, "verdict": verdict}
    NUMBERS.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"[done] wrote {NUMBERS}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pm = sub.add_parser("members")
    pm.add_argument("--reuse-checkpoint", action="store_true",
                    help="re-score an existing checkpoint (NOT a confirmatory from-scratch run)")
    pm.set_defaults(func=cmd_members)
    sub.add_parser("features").set_defaults(func=cmd_features)
    p = sub.add_parser("estimate")
    p.add_argument("--bootstrap-iters", type=int, default=4000)
    p.set_defaults(func=cmd_estimate)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
