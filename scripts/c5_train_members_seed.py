#!/usr/bin/env python3
"""c5_train_members_seed.py — seed-parameterised copy of c5_train_members.py for the harmonized v2 run.

Same model list, MAXLEN, epochs, lr, batch, class weights, dev-F1 model selection and MC-dropout K as the
frozen c5 script; adds `--seed` (deterministic seeding of python, numpy, torch, the DataLoader shuffle and
cuda) and writes into per-seed directories so the frozen seed-42 artefacts stay untouched.

Writes results/ghc_harmonized_v2/seed<S>/member_<short>.json and checkpoints/ghc_harmonized_v2/seed<S>/.
  python scripts/c5_train_members_seed.py --seed 43
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATA = Path.home() / "datasets" / "processed" / "ghc_c5"
ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "results" / "ghc_harmonized_v2"
CKPT_ROOT = ROOT / "checkpoints" / "ghc_harmonized_v2"

DEFAULT_MODELS = ["xlm-roberta-base", "roberta-base", "microsoft/deberta-v3-base"]
MAXLEN = 128
MC_K = 10


def load(split: str, limit: int = 0):
    rows = [json.loads(l) for l in open(DATA / f"{split}.jsonl", encoding="utf-8")]
    if limit:
        rows = rows[:limit]
    return rows


class DS(torch.utils.data.Dataset):
    def __init__(self, rows, tok):
        self.rows, self.tok = rows, tok

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        e = self.tok(r["text"], truncation=True, max_length=MAXLEN, padding="max_length",
                     return_tensors="pt")
        return {"input_ids": e["input_ids"][0], "attention_mask": e["attention_mask"][0],
                "labels": torch.tensor(r["y"], dtype=torch.long)}


def f1(y, p, t=0.5):
    pred = (p >= t).astype(int)
    tp = ((pred == 1) & (y == 1)).sum()
    fp = ((pred == 1) & (y == 0)).sum()
    fn = ((pred == 0) & (y == 1)).sum()
    return float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0


@torch.no_grad()
def predict(model, tok, rows, bs=64, mc=0):
    model.eval()
    dl = DataLoader(DS(rows, tok), batch_size=bs)
    probs = []
    for b in dl:
        logits = model(input_ids=b["input_ids"].cuda(),
                       attention_mask=b["attention_mask"].cuda()).logits
        probs.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
    p = np.concatenate(probs)
    var = np.zeros_like(p)
    if mc:
        model.train()
        passes = []
        with torch.no_grad():
            for _ in range(mc):
                acc = []
                for b in dl:
                    logits = model(input_ids=b["input_ids"].cuda(),
                                   attention_mask=b["attention_mask"].cuda()).logits
                    acc.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
                passes.append(np.concatenate(acc))
        var = np.stack(passes).var(0)
    return p, var


def run_one(model_name: str, epochs: int, lr: float, bs: int, smoke: bool, seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    OUT = OUT_ROOT / f"seed{seed}"
    CKPT = CKPT_ROOT / f"seed{seed}"
    short = model_name.split("/")[-1]
    out_p = OUT / f"member_{short}.json"
    ckpt_p = CKPT / short
    if out_p.exists():
        print(f"[{short}] already done, skipping", flush=True)
        return
    tr = load("train", limit=128 if smoke else 0)
    dv = load("dev", limit=64 if smoke else 0)
    te = load("test", limit=64 if smoke else 0)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).cuda()
    y = np.array([r["y"] for r in tr])
    npos = max(int(y.sum()), 1)
    w = torch.tensor([1.0, (len(y) - npos) / npos], dtype=torch.float).cuda()
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    g = torch.Generator()
    g.manual_seed(seed)
    dl = DataLoader(DS(tr, tok), batch_size=bs, shuffle=True, generator=g)
    t0 = time.time()
    best_f1, best_state = -1.0, None
    n_ep = 1 if smoke else epochs
    steps = 0
    for ep in range(n_ep):
        model.train()
        for b in dl:
            opt.zero_grad()
            logits = model(input_ids=b["input_ids"].cuda(),
                           attention_mask=b["attention_mask"].cuda()).logits
            loss = lossf(logits, b["labels"].cuda())
            loss.backward()
            opt.step()
            steps += 1
            if smoke and steps >= 3:
                break
        p, _ = predict(model, tok, dv)
        f1d = f1(np.array([r["y"] for r in dv]), p)
        print(f"[{short}] epoch {ep} dev f1 {f1d:.3f} ({time.time()-t0:.0f}s)", flush=True)
        if f1d > best_f1:
            best_f1 = f1d
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if smoke and steps >= 3:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    os.makedirs(ckpt_p, exist_ok=True)
    model.save_pretrained(ckpt_p)
    tok.save_pretrained(ckpt_p)
    p_dev, v_dev = predict(model, tok, dv, mc=MC_K)
    p_te, v_te = predict(model, tok, te, mc=MC_K)
    out = {"model": model_name, "seed": seed,
           "dev": {"ids": [r["id"] for r in dv], "y": [r["y"] for r in dv],
                   "p": p_dev.tolist(), "var": v_dev.tolist()},
           "test": {"ids": [r["id"] for r in te], "y": [r["y"] for r in te],
                    "p": p_te.tolist(), "var": v_te.tolist()},
           "dev_f1_best": best_f1, "wall_s": round(time.time() - t0, 1)}
    if smoke:
        print(f"[{short}] smoke ok dev_f1 {best_f1:.3f} ({out['wall_s']}s)", flush=True)
        return
    os.makedirs(OUT, exist_ok=True)
    out_p.write_text(json.dumps(out), encoding="utf-8")
    print(f"[{short}] wrote {out_p} ({out['wall_s']}s)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    for m in a.models:
        run_one(m, a.epochs, a.lr, a.batch, a.smoke, a.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
