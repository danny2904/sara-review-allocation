#!/usr/bin/env python3
"""Step 0C — train the extra detectors of the disagreement ensemble.

Same recipe as the primary detector (HateXplain train, majority annotator label). Writes per-split
probabilities to results/ensemble/.

  python scripts/train_ensemble.py            # all specs
  python scripts/train_ensemble.py --only roberta-base
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vera import data as hx  # noqa: E402
from vera.model import LABEL2ID, load_model, predict_probs, train_detector  # noqa: E402

SPECS = [
    ("roberta-base", "s42", 42),
    ("bert-base-uncased", "s42", 42),
    ("xlm-roberta-base", "s43", 43),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "killtest.json"))
    ap.add_argument("--only", default="")
    ap.add_argument("--epochs", type=int, default=0)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    epochs = args.epochs or cfg["epochs"]
    outdir = ROOT / "results" / "ensemble"
    outdir.mkdir(parents=True, exist_ok=True)

    train = hx.load_split("train")
    train_labels = np.array([LABEL2ID[hx.majority_label(it["annotators"])] for it in train])

    for model_name, tag, seed in SPECS:
        if args.only and args.only not in model_name:
            continue
        short = model_name.split("/")[-1]
        ckpt = outdir / f"ckpt_{short}_{tag}"
        print(f"=== {model_name} ({tag}) ===", flush=True)
        model, tokenizer, device = load_model(model_name)
        t0 = time.time()
        stats = train_detector(
            model, tokenizer, train, epochs=epochs, batch_size=cfg["batch_size"],
            lr=cfg["lr"], max_len=cfg["max_len"], seed=seed, log_every=400,
        )
        print(f"[{short}] trained in {time.time() - t0:.0f}s loss={stats['train_loss']:.4f}", flush=True)
        model.save_pretrained(ckpt)
        tokenizer.save_pretrained(ckpt)
        for split in ("dev", "test"):
            items = hx.load_split(split)
            probs, var = predict_probs(
                model, tokenizer, items, batch_size=cfg["batch_size"], max_len=cfg["max_len"],
                mc_dropout=0,
            )
            labels = np.array([LABEL2ID[hx.majority_label(it["annotators"])] for it in items])
            acc = float((probs.argmax(1) == labels).mean())
            (outdir / f"{short}_{tag}_{split}.json").write_text(json.dumps({
                "model_name": model_name, "tag": tag, "seed": seed, "split": split,
                "post_ids": [it["post_id"] for it in items],
                "probs": probs.tolist(), "acc_vs_majority": acc,
            }))
            print(f"[{short}] {split} acc={acc:.4f} -> {short}_{tag}_{split}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
