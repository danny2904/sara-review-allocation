#!/usr/bin/env python3
"""Follow-up GHC base-member training (post-frozen; does not touch results/ghc_c5).

Trains one encoder on the frozen GHC splits with a configurable class-weight regime, selects the
checkpoint on dev F1 at threshold 0.5, saves dev/test probabilities under results/ghc_followup/.

Usage example:
  python scripts/c5_ghc_followup_train.py --model microsoft/deberta-v3-large \
      --tag dvl_none --class-weight none --epochs 3 --lr 1e-5 --batch 8 --maxlen 192
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATA = Path.home() / "datasets" / "processed" / "ghc_c5"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "ghc_followup"
CKPT = ROOT / "checkpoints" / "ghc_followup"


def load(split: str, limit: int = 0):
    rows = [json.loads(l) for l in open(DATA / f"{split}.jsonl", encoding="utf-8")]
    return rows[:limit] if limit else rows


class DS(torch.utils.data.Dataset):
    def __init__(self, rows, tok, maxlen, label_col="y"):
        self.enc = tok([r["text"] for r in rows], truncation=True, max_length=maxlen,
                       padding=False, return_attention_mask=True)
        self.rows = rows
        self.label_col = label_col

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return {"input_ids": self.enc["input_ids"][i],
                "attention_mask": self.enc["attention_mask"][i],
                "label": float(self.rows[i][self.label_col]),
                "y": float(self.rows[i]["y"])}


def collate(batch, pad_id):
    ml = max(len(b["input_ids"]) for b in batch)
    ids, mask = [], []
    for b in batch:
        n = len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * (ml - n))
        mask.append(b["attention_mask"] + [0] * (ml - n))
    return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask),
            "label": torch.tensor([b["label"] for b in batch], dtype=torch.float),
            "y": torch.tensor([b["y"] for b in batch], dtype=torch.float)}


def f1_at(y, p, t=0.5):
    pred = (p >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0


def best_f1_threshold(y, p):
    ts = np.linspace(0.02, 0.98, 97)
    vals = [f1_at(y, p, float(t)) for t in ts]
    k = int(np.argmax(vals))
    return float(vals[k]), float(ts[k])


@torch.no_grad()
def predict(model, tok, rows, maxlen, bs=32, pad_id=0):
    model.eval()
    dl = DataLoader(DS(rows, tok, maxlen), batch_size=bs, collate_fn=lambda b: collate(b, pad_id))
    out = []
    for b in dl:
        logits = model(input_ids=b["input_ids"].cuda(), attention_mask=b["attention_mask"].cuda()).logits
        out.append(torch.softmax(logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--maxlen", type=int, default=192)
    ap.add_argument("--class-weight", choices=("none", "sqrt", "inv"), default="none")
    ap.add_argument("--label-col", choices=("y", "f_hard", "f_soft"), default="y")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    tr = load("train", limit=256 if a.smoke else 0)
    dv = load("dev", limit=128 if a.smoke else 0)
    te = load("test", limit=128 if a.smoke else 0)
    tok = AutoTokenizer.from_pretrained(a.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2).cuda()
    for r in tr + dv + te:
        r["f_hard"] = r["y"]
        r["f_soft"] = r.get("f", r["y"])

    y = np.array([r["y"] for r in tr])
    npos = max(int(y.sum()), 1)
    ratio = (len(y) - npos) / npos
    w1 = {"none": 1.0, "sqrt": math.sqrt(ratio), "inv": ratio}[a.class_weight]
    w = torch.tensor([1.0, w1], dtype=torch.float).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    dl = DataLoader(DS(tr, tok, a.maxlen, a.label_col), batch_size=a.batch, shuffle=True,
                    collate_fn=lambda b: collate(b, pad_id))
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dt = torch.bfloat16 if use_bf16 else torch.float16
    print(f"tag={a.tag} model={a.model} bf16={use_bf16} n={len(tr)} pos={npos} w1={w1:.2f} "
          f"maxlen={a.maxlen} bs={a.batch}x{a.accum}", flush=True)

    best_f1, best_state, best_ep = -1.0, None, -1
    t0 = time.time()
    for ep in range(1, (1 if a.smoke else a.epochs) + 1):
        model.train()
        opt.zero_grad()
        for i, b in enumerate(dl):
            with torch.cuda.amp.autocast(dtype=amp_dt):
                logits = model(input_ids=b["input_ids"].cuda(), attention_mask=b["attention_mask"].cuda()).logits
                t = b["label"].cuda().clamp(0, 1)
                logp = torch.log_softmax(logits.float(), -1)
                loss = -(w[1] * t * logp[:, 1] + w[0] * (1 - t) * logp[:, 0])
                loss = (loss / (w[1] * t + w[0] * (1 - t)).clamp_min(1e-6)).mean() / a.accum
            scaler.scale(loss).backward()
            if (i + 1) % a.accum == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
            if a.smoke and i >= 3:
                break
        p = predict(model, tok, dv, a.maxlen, pad_id=pad_id)
        yd = np.array([r["y"] for r in dv])
        f1d = f1_at(yd, p, 0.5)
        bf, bt = best_f1_threshold(yd, p)
        print(f"[{a.tag}] ep {ep} dev_f1@.5 {f1d:.4f} best {bf:.4f}@{bt:.2f} ({time.time()-t0:.0f}s)", flush=True)
        if f1d > best_f1:
            best_f1, best_ep = f1d, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if a.smoke:
            break
    if best_state is not None and not a.smoke:
        model.load_state_dict(best_state)
    if a.smoke:
        print(f"[{a.tag}] smoke ok best dev_f1 {best_f1:.4f}", flush=True)
        return 0

    p_dev = predict(model, tok, dv, a.maxlen, pad_id=pad_id)
    p_test = predict(model, tok, te, a.maxlen, pad_id=pad_id)
    yd = np.array([r["y"] for r in dv])
    yt = np.array([r["y"] for r in te])
    bf_d, bt_d = best_f1_threshold(yd, p_dev)
    out = {"model": a.model, "tag": a.tag, "seed": a.seed, "class_weight": a.class_weight,
           "w1": w1, "epochs": a.epochs, "lr": a.lr, "batch": a.batch, "maxlen": a.maxlen,
           "label_col": a.label_col,
           "best_epoch": best_ep, "dev_f1_at_0.5": best_f1, "dev_best_f1": bf_d,
           "dev_best_threshold": bt_d, "wall_s": round(time.time() - t0, 1),
           "dev": {"ids": [r["id"] for r in dv], "y": yd.tolist(), "p": p_dev.tolist()},
           "test": {"ids": [r["id"] for r in te], "y": yt.tolist(), "p": p_test.tolist()}}
    OUT.mkdir(parents=True, exist_ok=True)
    out_p = OUT / f"{a.tag}.json"
    out_p.write_text(json.dumps(out), encoding="utf-8")
    os.makedirs(CKPT / a.tag, exist_ok=True)
    model.save_pretrained(CKPT / a.tag)
    tok.save_pretrained(CKPT / a.tag)
    print(f"[{a.tag}] wrote {out_p} wall {out['wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
