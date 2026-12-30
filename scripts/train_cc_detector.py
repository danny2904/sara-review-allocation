#!/usr/bin/env python3
"""Step 1 — binary XLM-R detector on Civil Comments (tox_frac >= 0.5), artifact for the accounting.

Mirrors `train_detector.py` (HateXplain) so the downstream accounting code paths stay comparable.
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

from vera import data_cc as cc  # noqa: E402
from vera.model import load_model, margin, normalised_entropy, predict_probs, train_detector  # noqa: E402


def binary_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {
        "accuracy": float((pred == y).mean()),
        "f1_toxic": float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
        "precision_toxic": float(prec),
        "recall_toxic": float(rec),
        "pred_pos_rate": float((pred == 1).mean()),
        "true_pos_rate": float((y == 1).mean()),
        "fpr": float(fpr),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "step1_cc.json"))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ckpt", default=None)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    seed = args.seed if args.seed is not None else cfg["seed"]
    epochs = args.epochs if args.epochs is not None else cfg["epochs"]
    model_name = args.model_name or cfg["model_name"]
    tag = f"seed{seed}" + ("" if model_name == cfg["model_name"] else f"_{model_name.split('/')[-1]}")
    out_path = Path(args.out or ROOT / "results" / "cc" / f"detector_{tag}.json")
    ckpt = Path(args.ckpt or ROOT / "results" / "cc" / f"ckpt_{tag}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    train, dev, test = cc.load_split("train"), cc.load_split("dev"), cc.load_split("test")
    if args.limit:
        train, dev, test = train[: args.limit], dev[: args.limit], test[: args.limit]
    print(f"[data] train={len(train)} dev={len(dev)} test={len(test)}", flush=True)

    model, tokenizer, device = load_model(model_name, num_labels=2)
    print(f"[model] {model_name} on {device}", flush=True)

    t0 = time.time()
    train_labels = cc.consensus_labels(train)
    pos = float(np.mean(train_labels))
    # inverse-frequency weights, clipped: an unweighted detector on ~8% positives collapses to the
    # majority class and its entropy stops ranking anything
    class_weights = [0.5 / max(1e-6, 1 - pos), 0.5 / max(1e-6, pos)]
    print(f"[weights] pos_rate={pos:.4f} class_weights={['%.3f' % w for w in class_weights]}", flush=True)
    stats = train_detector(
        model,
        tokenizer,
        train,
        epochs=epochs,
        batch_size=int(cfg["batch_size"]),
        lr=float(cfg["lr"]),
        max_len=int(cfg["max_len"]),
        seed=seed,
        labels=train_labels,
        class_weights=class_weights,
    )
    train_seconds = time.time() - t0

    y_dev = np.array(cc.consensus_labels(dev))
    y_test = np.array(cc.consensus_labels(test))
    dev_probs, _ = predict_probs(model, tokenizer, dev, max_len=int(cfg["max_len"]))
    metrics = {"dev_": binary_metrics(y_dev, dev_probs.argmax(axis=1)), "train_loss": stats["train_loss"],
               "train_seconds": train_seconds}
    print(f"[dev] {metrics['dev_']}", flush=True)

    test_probs, test_var = predict_probs(
        model, tokenizer, test, max_len=int(cfg["max_len"]), mc_dropout=int(cfg["mc_dropout_K"])
    )
    metrics["test_"] = binary_metrics(y_test, test_probs.argmax(axis=1))
    print(f"[test] {metrics['test_']}", flush=True)

    model.save_pretrained(ckpt)
    tokenizer.save_pretrained(ckpt)

    artifact = {
        "seed": seed,
        "model_name": model_name,
        "dataset": "civil_comments",
        "config": cfg,
        "ckpt": str(ckpt),
        "metrics": metrics,
        "test": {
            "post_ids": [it["post_id"] for it in test],
            "tox_frac": [it["tox_frac"] for it in test],
            "n_identity": [it["n_identity"] for it in test],
            "probs": test_probs.tolist(),
            "mc_var": test_var.tolist(),
            "entropy_norm": normalised_entropy(test_probs).tolist(),
            "margin": margin(test_probs).tolist(),
        },
        "dev": {
            "post_ids": [it["post_id"] for it in dev],
            "tox_frac": [it["tox_frac"] for it in dev],
            "probs": dev_probs.tolist(),
        },
    }
    out_path.write_text(json.dumps(artifact))
    print(f"[done] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB), ckpt {ckpt}", flush=True)


if __name__ == "__main__":
    main()
