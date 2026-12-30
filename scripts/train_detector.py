#!/usr/bin/env python3
"""Fine-tune the VERA Step 0 detector: XLM-R base on HateXplain, majority annotator label.

Outputs a checkpoint plus a JSON artifact (per-item probabilities, MC-dropout variance, dev metrics)
so that every number downstream is regenerable instead of hand-copied.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vera import data as hx  # noqa: E402
from vera.model import load_model, margin, normalised_entropy, predict_probs, train_detector  # noqa: E402


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 3) -> float:
    f1s = []
    for c in range(n_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        if tp + fp + fn == 0:
            continue
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f1s)) if f1s else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "killtest.json"))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: cap items per split")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--max-len", type=int, default=None)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    seed = args.seed if args.seed is not None else cfg["seed"]
    epochs = args.epochs if args.epochs is not None else cfg["epochs"]
    max_len = args.max_len if args.max_len is not None else cfg.get("max_len", 128)
    out_path = Path(args.out or ROOT / "results" / f"detector_seed{seed}.json")
    ckpt = Path(args.ckpt or ROOT / "results" / f"ckpt_seed{seed}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    train = hx.load_split("train")
    dev = hx.load_split("dev")
    test = hx.load_split("test")
    if args.limit:
        train, dev, test = train[: args.limit], dev[: args.limit], test[: args.limit]
    print(f"[data] train={len(train)} dev={len(dev)} test={len(test)}", flush=True)

    model, tokenizer, device = load_model(cfg.get("model_name", "xlm-roberta-base"))
    print(f"[model] {cfg.get('model_name')} on {device}", flush=True)

    t0 = time.time()
    stats = train_detector(
        model,
        tokenizer,
        train,
        epochs=epochs,
        batch_size=int(cfg.get("batch_size", 16)),
        lr=float(cfg.get("lr", 2e-5)),
        max_len=max_len,
        seed=seed,
    )
    train_seconds = time.time() - t0

    y_dev = np.array([hx.LABEL2ID[hx.majority_label(it["annotators"])] for it in dev])
    dev_probs, _ = predict_probs(model, tokenizer, dev, max_len=max_len)
    dev_pred = dev_probs.argmax(axis=1)
    metrics = {
        "dev_accuracy": float((dev_pred == y_dev).mean()),
        "dev_macro_f1": macro_f1(y_dev, dev_pred),
        "train_loss": stats["train_loss"],
        "train_seconds": train_seconds,
    }
    print(f"[dev] acc={metrics['dev_accuracy']:.4f} macroF1={metrics['dev_macro_f1']:.4f}", flush=True)

    t1 = time.time()
    test_probs, test_var = predict_probs(
        model, tokenizer, test, max_len=max_len, mc_dropout=int(cfg.get("mc_dropout_K", 10))
    )
    infer_seconds = time.time() - t1

    model.save_pretrained(ckpt)
    tokenizer.save_pretrained(ckpt)

    artifact = {
        "seed": seed,
        "model_name": cfg.get("model_name"),
        "max_len": max_len,
        "epochs": epochs,
        "ckpt": str(ckpt),
        "metrics": metrics,
        "infer_seconds": infer_seconds,
        "test": {
            "post_ids": [it["post_id"] for it in test],
            "tokens": [it["tokens"] for it in test],
            "annotators": [it["annotators"] for it in test],
            "majority": [hx.majority_label(it["annotators"]) for it in test],
            "probs": test_probs.tolist(),
            "mc_var": test_var.tolist(),
            "entropy_norm": normalised_entropy(test_probs).tolist(),
            "margin": margin(test_probs).tolist(),
        },
    }
    out_path.write_text(json.dumps(artifact))
    print(f"[done] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB), ckpt {ckpt}", flush=True)


if __name__ == "__main__":
    main()
