#!/usr/bin/env python3
"""gml_ext.py — post-hoc extension of the G-ML language block with Korean and Indonesian test sets.

The twelve-set block of Section 5.4 was fixed and gated before it ran (median over twelve sets). Two
further labelled sets are scored here **after** that gate, through the same seed-42 English-fitted
XLM-R member, with the same statistic (AUC of the model's error-risk at its 0.5 decision against the
items it got wrong) and the same truncation; they are an extension, not gate input:

  KO  K-MHaS test split, 21,939 items, hateful = any of the eight target labels (label 8 = not-hate
      absent); source Lee et al. (2022).
  ID  Ibrohim and Budi (2019), 13,169 tweets, hateful = HS == 1; the release has no official split and
      is scored whole, as a zero-shot test set.

Writes numbers/GML_EXT_KO_ID.json. Nothing in the gate median changes.

    ~/miniconda3/envs/lighttopo/bin/python scripts/gml_ext.py --out numbers/GML_EXT_KO_ID.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CKPT = "/mnt/ssd1tb/project/vera/results/cc/ckpt_seed42"
KMHAS = "/mnt/ssd1tb/project/target-transfer/data/kmhas.parquet"
IBROHIM = "/mnt/ssd1tb/project/target-transfer/data/ibrohim.csv"


def auc(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    if y.min() == y.max():
        return None
    order = np.argsort(s)
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    uniq, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.bincount(inv, weights=ranks)
        ranks = (sums / cnt)[inv]
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def score(texts, tok, model, bs=64, maxlen=128):
    out = []
    model.eval()
    for i in range(0, len(texts), bs):
        batch = tok(texts[i:i + bs], truncation=True, max_length=maxlen, padding=True,
                    return_tensors="pt").to(model.device)
        with torch.no_grad():
            logits = model(**batch).logits
        out.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def row(lang, dataset, texts, gold, tok, model) -> dict:
    gold = np.asarray(gold, dtype=int)
    p1 = score(texts, tok, model)
    pred = (p1 >= 0.5).astype(int)
    err = (pred != gold).astype(int)
    risk = np.where(pred == 1, 1 - p1, p1)
    return {"language": lang, "dataset": dataset, "n": int(len(texts)),
            "positives": int(gold.sum()), "base_rate": float(gold.mean()),
            "auc_p1": auc(gold, p1), "auc_p0": auc(gold, 1 - p1),
            "auc_risk_error": auc(err, risk), "error_rate": float(err.mean()),
            "brier": float(np.mean((p1 - gold) ** 2))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--out", default="numbers/GML_EXT_KO_ID.json")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(a.ckpt).to(dev)

    km = pd.read_parquet(KMHAS)
    km = km[km["split"].astype(str).str.lower() == "test"]
    ko_text = [str(t) for t in km["text"]]
    ko_gold = [0 if 8 in {int(x) for x in list(lab)} else 1 for lab in km["label"]]

    ib = pd.read_csv(IBROHIM, encoding="cp1252")
    id_text = [str(t) for t in ib["Tweet"]]
    id_gold = [int(float(x)) for x in ib["HS"]]

    rows = [
        row("KO", "jeanlee/kmhas_korean_hate_speech (test, any target label vs not-hate)", ko_text, ko_gold, tok, model),
        row("ID", "Ibrohim & Budi 2019 (whole release, HS vs rest)", id_text, id_gold, tok, model),
    ]
    for r in rows:
        print(f"{r['language']:3} n={r['n']:5} pos={r['positives']:5} base={r['base_rate']:.3f} "
              f"AUC1={r['auc_p1']:.3f} riskAUC={r['auc_risk_error']:.3f} err={r['error_rate']:.3f}")

    out = {"checkpoint": a.ckpt, "device": dev,
           "statistic": "AUC(error risk, model error) per language; risk = p(wrong class) at the 0.5 decision",
           "role": "post-hoc extension of the twelve-set block; not gate input",
           "seed": 42, "languages": rows,
           "sources": {"KO": "K-MHaS (Lee et al. 2022), test split; hateful = any of the eight target labels",
                       "ID": "Ibrohim & Budi (2019), whole release; hateful = HS==1"}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
