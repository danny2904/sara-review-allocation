#!/usr/bin/env python3
"""m5_language_errors.py — FP/FN decomposition of the multilingual block (revision plan §11, M5-04).

Scores the English-fitted XLM-R primary (the Civil Comments checkpoint) zero-shot on the twelve
test sets the paper's Appendix P uses — eleven Multilingual HateCheck suites plus the Vietnamese
ViHSD test split — stores every per-item probability, and decomposes the error ordering:

  overall error-risk AUC       AUC(1[wrong], risk) with risk = p of the predicted class
  FN-risk AUC                  among items the model did NOT flag (pred = 0): AUC(gold, p1),
                               i.e. does the score separate the missed hateful items from the
                               correctly cleared ones
  FP-risk AUC                  among items the model DID flag (pred = 1): AUC(1 - gold, 1 - p1)
  prevalence, predicted-positive rate, FNR, FPR, counts of FN / FP, Brier, ECE (10 equal-frequency
  bins), with item-bootstrap 95 % intervals (2,000 resamples) on the AUCs and rates

  python scripts/m5_language_errors.py --out numbers/M5_LANGUAGE_ERRORS.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CKPT = "/mnt/ssd1tb/project/vera/results/cc/ckpt_seed42"

MHC = {
    "EN": "Paul/hatecheck", "AR": "Paul/hatecheck-arabic", "DE": "Paul/hatecheck-german",
    "ES": "Paul/hatecheck-spanish", "FR": "Paul/hatecheck-french", "HI": "Paul/hatecheck-hindi",
    "IT": "Paul/hatecheck-italian", "NL": "Paul/hatecheck-dutch", "PL": "Paul/hatecheck-polish",
    "PT": "Paul/hatecheck-portuguese", "ZH": "Paul/hatecheck-mandarin",
}


def _auc(y: np.ndarray, s: np.ndarray) -> float | None:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    if y.min() == y.max():
        return None
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    uniq, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.bincount(inv, weights=ranks)
        ranks = (sums / cnt)[inv]
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _boot(y, s, stat, iters=2000, seed=42):
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y)
    for _ in range(iters):
        idx = rng.integers(0, n, size=n)
        v = stat(y[idx], s[idx])
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            vals.append(v)
    if not vals:
        return None
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def _ece(p, y, bins=10):
    order = np.argsort(p, kind="stable")
    tot = 0.0
    for ch in np.array_split(order, bins):
        if len(ch) == 0:
            continue
        tot += len(ch) / len(p) * abs(p[ch].mean() - y[ch].mean())
    return float(tot)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "M5_LANGUAGE_ERRORS.json"))
    ap.add_argument("--preds-out", default=str(ROOT / "numbers" / "M5_LANGUAGE_PREDS.json"))
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(args.ckpt).to(dev)

    def score(texts):
        out = []
        model.eval()
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                b = tok(texts[i:i + 64], truncation=True, max_length=128, padding=True,
                        return_tensors="pt").to(dev)
                out.append(torch.softmax(model(**b).logits.float(), dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(out)

    sets = {}
    for lang, ds_name in MHC.items():
        d = load_dataset(ds_name, split="test")
        texts = list(d["test_case"])
        gold = np.array([1 if str(g).strip().lower().startswith("hate") else 0 for g in d["label_gold"]], int)
        if args.limit:
            texts, gold = texts[: args.limit], gold[: args.limit]
        sets[lang] = {"dataset": ds_name, "texts": texts, "gold": gold, "probs": score(texts)}
        print(f"scored {lang} n={len(texts)}", flush=True)
    try:
        d = load_dataset("ura-hcmut/UIT-ViHSD", split="test")
        texts = list(d["free_text"])
        gold = np.array([1 if int(y) == 2 else 0 for y in d["label_id"]], int)
        if args.limit:
            texts, gold = texts[: args.limit], gold[: args.limit]
        sets["VI"] = {"dataset": "ura-hcmut/UIT-ViHSD (test, HATE vs rest)", "texts": texts,
                      "gold": gold, "probs": score(texts)}
        print(f"scored VI n={len(texts)}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"SKIP VI: {exc}", flush=True)

    preds_out = {lang: {"dataset": v["dataset"], "gold": v["gold"].tolist(),
                        "probs": [round(float(x), 6) for x in v["probs"]]} for lang, v in sets.items()}
    Path(args.preds_out).write_text(json.dumps(preds_out))

    rep = {"stage": "revision-20261218-M5-language", "checkpoint": args.ckpt, "device": dev,
           "definition": {"risk": "p of the predicted class at the 0.5 decision",
                          "fn_risk_auc": "among pred=0 items, AUC(gold, p1)",
                          "fp_risk_auc": "among pred=1 items, AUC(1-gold, 1-p1)"},
           "languages": {}}
    for lang, v in sets.items():
        gold, p = v["gold"], v["probs"]
        pred = (p >= 0.5).astype(int)
        wrong = (pred != gold).astype(int)
        risk = np.where(pred == 1, 1 - p, p)
        m0, m1 = pred == 0, pred == 1

        def auc_all(g, s):
            return _auc(g, s)

        def auc_m0(g, s):
            return _auc(g, s)

        stats = {
            "dataset": v["dataset"], "n": int(len(gold)), "prevalence": float(gold.mean()),
            "pred_pos_rate": float(pred.mean()), "error_rate": float(wrong.mean()),
            "n_fn": int(((pred == 0) & (gold == 1)).sum()), "n_fp": int(((pred == 1) & (gold == 0)).sum()),
            "fnr": float(((pred == 0) & (gold == 1)).sum() / max(int((gold == 1).sum()), 1)),
            "fpr": float(((pred == 1) & (gold == 0)).sum() / max(int((gold == 0).sum()), 1)),
            "auc_error_risk": _auc(wrong, risk), "auc_p1": _auc(gold, p),
            "brier": float(np.mean((p - gold) ** 2)), "ece10": _ece(p, gold),
            "fn_risk_auc": _auc(gold[m0], p[m0]) if m0.sum() and gold[m0].min() != gold[m0].max() else None,
            "fp_risk_auc": _auc(1 - gold[m1], 1 - p[m1]) if m1.sum() and gold[m1].min() != gold[m1].max() else None,
        }
        stats["ci"] = {
            "auc_error_risk": _boot(wrong, risk, _auc),
            "auc_p1": _boot(gold, p, _auc),
            "fn_risk_auc": _boot(gold[m0], p[m0], _auc) if m0.sum() else None,
            "fp_risk_auc": _boot(1 - gold[m1], 1 - p[m1], _auc) if m1.sum() else None,
            "fnr": _boot(gold.astype(float), pred.astype(float),
                         lambda g, pr: float(((pr == 0) & (g == 1)).sum() / max((g == 1).sum(), 1))),
            "fpr": _boot(gold.astype(float), pred.astype(float),
                         lambda g, pr: float(((pr == 1) & (g == 0)).sum() / max((g == 0).sum(), 1))),
        }
        rep["languages"][lang] = stats
        print(f"{lang}: n={stats['n']} prev={stats['prevalence']:.3f} FNR={stats['fnr']:.3f} "
              f"FPR={stats['fpr']:.3f} AUCrisk={stats['auc_error_risk']} FNrisk={stats['fn_risk_auc']} "
              f"FPrisk={stats['fp_risk_auc']}", flush=True)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
