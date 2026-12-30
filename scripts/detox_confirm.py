#!/usr/bin/env python3
"""detox_confirm.py — the confirmatory run pre-registered in notes/STEP2_PREREG.md (frozen 2026-12-17 11:05).

Frozen before any confirmatory number: three members on the Detox toxicity train split with the §4.2-4.3
recipe, features of Stage B (U, D, CEIL, same definitions as features_cc.py), estimator fitted on dev,
evaluated on test with the paired bootstrap at 5/10/20% (vera.metrics.bootstrap_gain, 4000 resamples,
seed 42), MDE = 2.8 x sd, and the GO/KILL rule written in the pre-registration.

Subcommands
  members   train roberta-base + microsoft/deberta-v3-base on the Detox train split (60 min each);
            ckpt saved before any inference; deterministic dev/test probabilities -> member_<short>.json
            (the primary XLM-R is the pilot checkpoint results/detox/ckpt_seed42, reused as-is)
  features  U (primary), D (3-member ensemble) and CEIL rows for dev and test -> features_detox_{dev,test}.json;
            also the two declared strata flags: `dup_train_text` (test text verbatim in train, 656 items in
            the corpus) and `sample` (blocked / random)
  estimate  dL (pluralistic + consensus), V-hat per block, dev-CV family selection, paired bootstrap,
            headroom, the declared robustness rows, verdict -> numbers/SECOND_detox_confirm.json + report

  gpujob.sh run josh vera-detox-confirm -- ~/miniconda3/envs/toxkgvi-gpu-ft/bin/python \
      scripts/detox_confirm.py members
  ~/miniconda3/envs/toxkgvi-gpu-ft/bin/python scripts/detox_confirm.py features
  ~/miniconda3/envs/toxkgvi-gpu-ft/bin/python scripts/detox_confirm.py estimate
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

DATA_DIR = "/home/ubuntu/datasets/raw/wikipedia_detox"
OUT_DIR = ROOT / "results" / "detox"
NUMBERS = ROOT / "numbers" / "SECOND_detox_confirm.json"
REPORT = ROOT / "results" / "detox" / "SECOND_DETOX_CONFIRM_REPORT.md"

PRIMARY_ARTEFACT = OUT_DIR / "detox_detector.json"
MEMBERS = ["roberta-base", "microsoft/deberta-v3-base"]
SEED = 42
EPS = 1e-12

U_FEATURES = ["entropy", "margin", "p_max", "prob_normal", "prob_toxic", "mc_var_total"]
D_FEATURES = ["ens_js_mean", "ens_js_max", "ens_vote_entropy", "ens_agree_primary",
              "ens_prob_toxic_std", "ens_mean_pmax"]
CEIL_FEATURES = ["ambiguity", "flip_prob", "p_model_correct"]


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def short_name(model_name: str) -> str:
    return model_name.split("/")[-1]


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
    from detox_pilot import load_detox, majority
    from vera.model import load_model, predict_probs, train_detector

    cfg = json.loads((ROOT / "configs" / "step1_cc.json").read_text())
    items, _ = load_detox(DATA_DIR)
    train = [{"rev_id": it["rev_id"], "tokens": it["tokens"], "f": it["f"], "split": it["split"]}
             for it in items if it["split"] == "train"]
    dev = [{"rev_id": it["rev_id"], "tokens": it["tokens"], "f": it["f"], "split": it["split"]}
           for it in items if it["split"] == "dev"]
    test = [{"rev_id": it["rev_id"], "tokens": it["tokens"], "f": it["f"], "split": it["split"]}
            for it in items if it["split"] == "test"]
    labels = [majority(it["f"]) for it in train]
    pos = float(np.mean(labels))
    class_weights = [0.5 / max(1e-6, 1 - pos), 0.5 / max(1e-6, pos)]
    print(f"[data] train={len(train):,} dev={len(dev):,} test={len(test):,} pos_rate={pos:.4f} "
          f"weights={['%.3f' % w for w in class_weights]}", flush=True)

    for model_name in MEMBERS:
        short = short_name(model_name)
        ckpt = OUT_DIR / f"ckpt_stageb_{short}"
        art_path = OUT_DIR / f"member_{short}.json"
        if art_path.exists():
            print(f"[{short}] artefact present, skipping", flush=True)
            continue
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        trained_seconds = None
        train_loss = None
        if (ckpt / "config.json").exists():
            print(f"[{short}] checkpoint present — re-scoring from {ckpt}", flush=True)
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
            print(f"[{short}] trained in {trained_seconds / 60:.1f} min (loss {train_loss:.4f}), "
                  f"ckpt saved", flush=True)

        blocks = {}
        for name, sub in (("dev", dev), ("test", test)):
            probs, _ = predict_probs(model, tokenizer, sub, max_len=int(cfg["max_len"]), mc_dropout=0)
            y = np.array([majority(it["f"]) for it in sub])
            blocks[name] = {"rev_ids": [it["rev_id"] for it in sub],
                            "f": [float(it["f"]) for it in sub],
                            "probs": probs.tolist(),
                            "metrics": binary_metrics(y, probs.argmax(1))}
            print(f"[{short}] {name}: {blocks[name]['metrics']}", flush=True)
        artefact = {"stage": "step2_confirm", "role": "ensemble_member", "model_name": model_name,
                    "short": short, "seed": SEED, "dataset": "wikipedia_detox_toxicity",
                    "config": {k: cfg[k] for k in ("epochs", "batch_size", "lr", "max_len", "mc_dropout_K")},
                    "class_weights": class_weights, "ckpt": str(ckpt),
                    "train_seconds": trained_seconds, "train_loss": train_loss,
                    "score_convention": "deterministic pass (mc_dropout=0); members carry no mc_var (U block "
                                        "mc_var_total is primary-only, as in features_cc.py)",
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
    from detox_pilot import load_detox

    primary = json.loads(PRIMARY_ARTEFACT.read_text())
    members = {}
    for m in MEMBERS:
        short = short_name(m)
        blob = json.loads((OUT_DIR / f"member_{short}.json").read_text())
        members[short] = blob
    names = ["primary"] + sorted(members)
    print(f"[members] {names}", flush=True)

    items, _ = load_detox(DATA_DIR)
    meta = {it["rev_id"]: it for it in items}
    train_norm = {norm_text(it["comment"]) for it in items if it["split"] == "train"}

    for split in ("dev", "test"):
        rev_ids = primary[split]["rev_ids"]
        f = np.array(primary[split]["f"], dtype=float)
        probs_all = {"primary": np.array(primary[split]["probs"], dtype=float)}
        for short, blob in members.items():
            if blob[split]["rev_ids"] != rev_ids:
                raise SystemExit(f"member {short}: {split} alignment mismatch")
            probs_all[short] = np.array(blob[split]["probs"], dtype=float)
        mc_var = np.array(primary[split]["mc_var"], dtype=float)
        n = len(rev_ids)

        # D block — identical formulas to features_cc.py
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
        pred = pp.argmax(1)
        disc = {
            "ens_js_mean": pair_js.mean(0), "ens_js_max": pair_js.max(0),
            "ens_vote_entropy": vote_entropy,
            "ens_agree_primary": (votes == pred[:, None]).mean(1),
            "ens_prob_toxic_std": np.stack([probs_all[k][:, 1] for k in names], axis=1).std(1),
            "ens_mean_pmax": np.stack([probs_all[k].max(1) for k in names], axis=1).mean(1),
        }
        ent = -(np.clip(pp, EPS, 1.0) * np.log(np.clip(pp, EPS, 1.0))).sum(1) / np.log(2)
        s = np.sort(pp, axis=1)
        unc = {"entropy": ent, "margin": s[:, -1] - s[:, -2], "p_max": pp.max(1),
               "prob_normal": pp[:, 0], "prob_toxic": pp[:, 1], "mc_var_total": mc_var}  # already the total, conduit
        p_ann = np.stack([1.0 - f, f], axis=1)
        ceil = {"ambiguity": 1.0 - p_ann.max(1),
                "flip_prob": 1.0 - p_ann[np.arange(n), pred],
                "p_model_correct": p_ann[np.arange(n), pred]}
        rows = []
        for i, rv in enumerate(rev_ids):
            it = meta[rv]
            row = {"rev_id": rv, "f": float(f[i]), "pred": int(pred[i]),
                   "sample": it["sample"], "split": it["split"],
                   "dup_train_text": bool(split != "train" and norm_text(it["comment"]) in train_norm)}
            row.update({k: float(v[i]) for k, v in unc.items()})
            row.update({k: float(v[i]) for k, v in disc.items()})
            row.update({k: float(v[i]) for k, v in ceil.items()})
            rows.append(row)
        out = {"stage": "step2_confirm", "split": split, "n": n, "members": names,
               "feature_blocks": {"U": U_FEATURES, "D": D_FEATURES, "CEILING": CEIL_FEATURES},
               "score_convention": "deterministic pass per member; mc_var_total primary only, K=10 seeded",
               "member_metrics": {"primary": primary[split]["metrics"],
                                  **{s_: members[s_][split]["metrics"] for s_ in members}},
               "items": rows}
        path = OUT_DIR / f"features_detox_{split}.json"
        path.write_text(json.dumps(out))
        print(f"[{split}] wrote {path} (n={n}, dup_train_text={sum(r['dup_train_text'] for r in rows)})", flush=True)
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
    dev = json.loads((OUT_DIR / "features_detox_dev.json").read_text())
    test = json.loads((OUT_DIR / "features_detox_test.json").read_text())
    dev_rows, test_rows = dev["items"], test["items"]

    def targets(rows):
        probs = np.column_stack([np.array([r["prob_normal"] for r in rows]),
                                 np.array([r["prob_toxic"] for r in rows])])
        tf = np.array([r["f"] for r in rows], dtype=float)
        rv = review_value_cc(probs, tf, items=[{"tox_frac": f} for f in tf], cost=cost, draws=0)
        return rv

    rv_dev, rv_test = targets(dev_rows), targets(test_rows)
    y_dev, y_test = rv_dev["dL"], rv_test["dL"]
    yc_dev, yc_test = rv_dev["dL_consensus"], rv_test["dL_consensus"]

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
    models["reg_UD_cons"], preds["reg_UD_cons"] = fit_reg(Xd["UD"], yc_dev, Xt["UD"])
    rng = np.random.default_rng(SEED)
    _, preds["shuffled"] = fit_reg(Xd["UD"], rng.permutation(y_dev), Xt["UD"])

    # estimator family chosen on dev by 5-fold CV with the endpoint (cc_estimator rule)
    oof = {k: np.zeros(len(y_dev)) for k in ("reg", "clf", "linear")}
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=SEED).split(Xd["UD"]):
        oof["reg"][te] = fit_reg(Xd["UD"][tr], y_dev[tr], Xd["UD"][te])[1]
        oof["linear"][te] = fit_reg(Xd["UD"][tr], y_dev[tr], Xd["UD"][te], linear=True)[1]
        oof["clf"][te] = fit_clf(Xd["UD"][tr], (y_dev[tr] > 0).astype(int), Xd["UD"][te])[1]
    cv_gains = {k: float(mt.gain_per_slot(y_dev, mt.order_by_signal(v), 0.1)) for k, v in oof.items()}
    sel = max(cv_gains, key=cv_gains.get)
    variant_key = {"reg": "V_reg_UD", "clf": "V_clf_UD", "linear": "V_reg_UD_linear"}[sel]

    singles = {
        "margin_low": -np.array([r["margin"] for r in test_rows]),
        "mc_dropout": np.array([r["mc_var_total"] for r in test_rows]),
        "ens_js_mean": np.array([r["ens_js_mean"] for r in test_rows]),
        "ens_js_max": np.array([r["ens_js_max"] for r in test_rows]),
        "ens_vote_entropy": np.array([r["ens_vote_entropy"] for r in test_rows]),
        "ens_agree_primary_low": -np.array([r["ens_agree_primary"] for r in test_rows]),
        "ens_prob_toxic_std": np.array([r["ens_prob_toxic_std"] for r in test_rows]),
        "ens_mean_pmax_low": -np.array([r["ens_mean_pmax"] for r in test_rows]),
        "ambiguity_ceiling": np.array([r["ambiguity"] for r in test_rows]),
        "flip_prob_ceiling": np.array([r["flip_prob"] for r in test_rows]),
    }
    ent = np.array([r["entropy"] for r in test_rows])
    signals = {"entropy": ent, **singles,
               "V_reg_U": preds["reg_U"], "V_reg_D": preds["reg_D"],
               "V_reg_UD": preds["reg_UD"], "V_clf_UD": preds["clf_UD"],
               "V_reg_UD_linear": preds["reg_UD_linear"], "V_reg_CEIL": preds["reg_CEIL"],
               "V_clf_CEIL": preds["clf_CEIL"], "shuffled_control": preds["shuffled"],
               "oracle": y_test}

    budgets = [0.05, 0.10, 0.20]
    boot = {}
    for b in budgets:
        res = mt.bootstrap_gain(y_test, signals, b, iters=int(args.bootstrap_iters), seed=SEED)
        oracle = float(np.sort(y_test)[::-1][:mt.budget_items(len(y_test), b)].mean())
        eg = res["entropy"]["gain"]
        for k, v in res.items():
            v["headroom_closed_vs_entropy"] = float((v["gain"] - eg) / (oracle - eg)) if abs(oracle - eg) > 1e-9 else float("nan")
        res["oracle_sorted"] = {"gain": oracle}
        boot[str(b)] = res
        print(f"[boot {b:.0%}] " + ", ".join(
            f"{k}: Δ={v.get('diff_vs_ref', 0):+.3f} mde={v.get('mde', float('nan')):.3f} p={v.get('p_gt_ref', float('nan')):.2f}"
            for k, v in res.items() if k.startswith("V_") or k == "oracle"), flush=True)
    # consensus reviewer (secondary): deployable headroom
    boot_c = mt.bootstrap_gain(yc_test, {"entropy": ent, "V_reg_UD": preds["reg_UD"]}, 0.10,
                               iters=int(args.bootstrap_iters), seed=SEED)
    oracle_c = float(np.sort(yc_test)[::-1][:mt.budget_items(len(yc_test), 0.10)].mean())
    hr_c = (boot_c["V_reg_UD"]["gain"] - boot_c["entropy"]["gain"]) / (oracle_c - boot_c["entropy"]["gain"])

    pos = (y_test > 0).astype(int)
    aucs = {k: mt.auc(v, pos) for k, v in singles.items()}
    aucs.update({"entropy": mt.auc(ent, pos), "V_reg_U": mt.auc(preds["reg_U"], pos),
                 "V_reg_D": mt.auc(preds["reg_D"], pos), "V_reg_UD": mt.auc(preds["reg_UD"], pos),
                 "V_clf_UD": mt.auc(preds["clf_UD"], pos), "V_reg_UD_linear": mt.auc(preds["reg_UD_linear"], pos),
                 "V_reg_CEIL": mt.auc(preds["reg_CEIL"], pos), "V_clf_CEIL": mt.auc(preds["clf_CEIL"], pos),
                 "shuffled_control": mt.auc(preds["shuffled"], pos)})

    # ---- verdict per notes/STEP2_PREREG.md
    g = {str(b): boot[str(b)] for b in budgets}
    ep = {b: {"delta": float(g[b]["V_reg_UD"]["diff_vs_ref"]), "ci_low": float(g[b]["V_reg_UD"]["diff_ci_low"]),
              "ci_high": float(g[b]["V_reg_UD"]["diff_ci_high"]), "mde": float(g[b]["V_reg_UD"]["mde"]),
              "p_gt_ref": float(g[b]["V_reg_UD"]["p_gt_ref"]),
              "headroom_closed": float(g[b]["V_reg_UD"]["headroom_closed_vs_entropy"])} for b in ("0.05", "0.1", "0.2")}
    signs = [np.sign(ep[b]["delta"]) for b in ("0.05", "0.1", "0.2")]
    f1 = {m: test["member_metrics"][m]["f1_toxic"] for m in test["member_metrics"]}
    checks = {
        "delta_gt_mde_at_10": bool(ep["0.1"]["delta"] > ep["0.1"]["mde"]),
        "p_ge_0.95_at_10": bool(ep["0.1"]["p_gt_ref"] >= 0.95),
        "same_positive_sign_all_budgets": bool(len(set(signs)) == 1 and signs[0] > 0),
        "shuffled_control_auc_in_0.45_0.55": bool(0.45 <= aucs["shuffled_control"] <= 0.55),
        "mde_le_0.10_at_10": bool(ep["0.1"]["mde"] <= 0.10),
        "all_member_f1_ge_0.70": bool(min(f1.values()) >= 0.70),
        "primary_f1_ge_pilot_0.80": bool(f1["primary"] >= 0.80),
    }
    verdict = "GO" if all(checks.values()) else "KILL"
    print(f"[verdict] {verdict} {checks}", flush=True)

    # ---- declared robustness rows (not part of the gate)
    def subset_endpoint(mask):
        sub_y = y_test[mask]
        sub_sig = {"entropy": ent[mask], "V_reg_UD": preds["reg_UD"][mask]}
        r = mt.bootstrap_gain(sub_y, sub_sig, 0.10, iters=int(args.bootstrap_iters), seed=SEED)
        return {"n": int(mask.sum()), "delta": float(r["V_reg_UD"]["diff_vs_ref"]),
                "mde": float(r["V_reg_UD"]["mde"]), "p_gt_ref": float(r["V_reg_UD"]["p_gt_ref"])}

    nodup = np.array([not r["dup_train_text"] for r in test_rows])
    strat = {}
    for name in ("blocked", "random"):
        mask = np.array([r["sample"] == name for r in test_rows])
        strat[name] = subset_endpoint(mask)
    robustness = {"drop_verbatim_train_text_test_items": subset_endpoint(nodup),
                  "by_sample_stratum": strat,
                  "note": "declared in STEP2_PREREG.md §declarations; reported, not gate"}

    # ---- strata table for the detector (declared declaration 2)
    maj = (np.array([r["f"] for r in test_rows]) >= 0.5).astype(int)
    pred = np.array([r["pred"] for r in test_rows])
    strata = {}
    for name in ("blocked", "random"):
        mask = np.array([r["sample"] == name for r in test_rows])
        strata[name] = {"n": int(mask.sum()), "base_rate": float(maj[mask].mean()),
                        **binary_metrics(maj[mask], pred[mask])}

    out = {
        "pilot": "STEP2_CONFIRM — confirmatory run under notes/STEP2_PREREG.md (frozen 2026-12-17 11:05, "
                 "sha256 1babb1d2b1f54788fe741ce6c3ba9ff31a1488600dbd740c61e142baca9492a3)",
        "corpus": "Wikipedia Talk Labels: Toxicity (Wikipedia Detox; figshare 4563973; CC0)",
        "n_dev": int(len(dev_rows)), "n_test": int(len(test_rows)),
        "members": test["members"],
        "member_metrics": {"dev": dev["member_metrics"], "test": test["member_metrics"]},
        "member_note": "members scored on the deterministic pass (mc_dropout=0); primary mc_var_total from "
                       "K=10 seeded MC dropout (pilot artefact), the construction of features_cc.py",
        "blocks": {k: v for k, v in blocks.items()},
        "dev_cv": {"gains_at_10pct": cv_gains, "selected": sel, "variant_key": variant_key,
                   "criterion": "5-fold CV on dev, endpoint = gain per slot @10% (test not consulted)"},
        "targets": {"mean_dL": float(y_test.mean()), "share_zero": float((y_test == 0).mean()),
                    "share_negative": float((y_test < 0).mean()), "share_positive": float((y_test > 0).mean())},
        "budgets": boot,
        "consensus_10pct": {"headroom_closed_V_reg_UD": float(hr_c),
                            "delta": float(boot_c["V_reg_UD"]["diff_vs_ref"]),
                            "mde": float(boot_c["V_reg_UD"]["mde"]),
                            "p_gt_ref": float(boot_c["V_reg_UD"]["p_gt_ref"])},
        "auc": aucs,
        "strata_test": strata,
        "robustness": robustness,
        "endpoint_by_budget": ep,
        "checks": checks,
        "verdict": verdict,
        "distrust": {"shuffled_control_auc": aucs["shuffled_control"],
                     "ceiling_gain_vs_deployable_gain_at_10": [float(g["0.1"]["V_reg_CEIL"]["gain"]),
                                                               float(g["0.1"]["V_reg_UD"]["gain"])],
                     "two_tier_gap_at_10": float(g["0.1"]["V_reg_CEIL"]["headroom_closed_vs_entropy"]
                                                 - g["0.1"]["V_reg_UD"]["headroom_closed_vs_entropy"])},
    }
    NUMBERS.parent.mkdir(parents=True, exist_ok=True)
    NUMBERS.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"[done] wrote {NUMBERS}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("members").set_defaults(func=cmd_members)
    sub.add_parser("features").set_defaults(func=cmd_features)
    p = sub.add_parser("estimate")
    p.add_argument("--bootstrap-iters", type=int, default=4000)
    p.set_defaults(func=cmd_estimate)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
