#!/usr/bin/env python3
"""Stage B — extra ensemble members for the Civil Comments estimator.

Trains one or more backbones on the *same* 60k/5k/5k Civil Comments sample as the Step 1 XLM-R
detector, with the same hyper-parameters and class weights, and writes per member
`results/cc/member_<short>.json` holding dev + test probabilities and MC-dropout variance at the
same K as the primary.

The primary (`xlm-roberta-base`, seed 42) is **not** retrained here: Stage B reuses Step 1's
checkpoint so the two-tier table comes from the same detector that produced
`results/cc/step1.json`.

Resumable by design: the checkpoint is saved **immediately after training** (before any inference),
and a member whose ckpt exists but whose artefact does not is re-scored from that ckpt instead of
being retrained — a crash downstream must never cost the GPU hours again.

  python scripts/train_cc_members.py --models roberta-base microsoft/deberta-v3-base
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


def short_name(model_name: str) -> str:
    return model_name.split("/")[-1]


def score_splits(model, tokenizer, short: str, cfg: dict, splits: dict[str, list[dict]]):
    """MC-dropout probabilities + metrics for every split, one code path for dev and test."""
    K, max_len = int(cfg["mc_dropout_K"]), int(cfg["max_len"])
    metrics: dict = {}
    blocks: dict[str, dict] = {}
    for split, items in splits.items():
        probs, var = predict_probs(model, tokenizer, items, max_len=max_len, mc_dropout=K)
        y = np.array(cc.consensus_labels(items))
        metrics[f"{split}_"] = binary_metrics(y, probs.argmax(axis=1))
        blocks[split] = {
            "post_ids": [it["post_id"] for it in items],
            "tox_frac": [float(it["tox_frac"]) for it in items],
            "probs": probs.tolist(),
            "mc_var": var.tolist(),
            "entropy_norm": normalised_entropy(probs).tolist(),
            "margin": margin(probs).tolist(),
        }
        print(f"[{short}] {split}: {metrics[f'{split}_']}", flush=True)
    return metrics, blocks


def train_member(model_name: str, cfg: dict, out_dir: Path, epochs: int | None = None) -> Path:
    seed = int(cfg["seed"])
    short = short_name(model_name)
    ckpt = out_dir / f"ckpt_stageb_{short}"
    art_path = out_dir / f"member_{short}.json"

    torch.manual_seed(seed)
    np.random.seed(seed)

    train = cc.load_split("train")
    dev = cc.load_split("dev")
    test = cc.load_split("test")
    splits = {"dev": dev, "test": test}
    n = {"train": len(train), "dev": len(dev), "test": len(test)}
    print(f"[{short}] n_train={n['train']} n_dev={n['dev']} n_test={n['test']}", flush=True)

    trained_seconds: float | None = None
    train_loss: float | None = None
    if (ckpt / "config.json").exists():
        print(f"[{short}] checkpoint present — skipping training ({ckpt})", flush=True)
        model, tokenizer, device = load_model(model_name, num_labels=2, ckpt=str(ckpt))
    else:
        labels = cc.consensus_labels(train)
        pos = float(np.mean(labels))
        # same weighting rule as train_cc_detector.py: without it the ~8 % positive rate collapses
        class_weights = [0.5 / max(1e-6, 1 - pos), 0.5 / max(1e-6, pos)]
        print(f"[{short}] pos_rate={pos:.4f} class_weights={['%.3f' % w for w in class_weights]}", flush=True)
        model, tokenizer, device = load_model(model_name, num_labels=2)
        print(f"[{short}] training on {device}", flush=True)
        t0 = time.time()
        stats = train_detector(
            model, tokenizer, train,
            epochs=int(epochs if epochs is not None else cfg["epochs"]),
            batch_size=int(cfg["batch_size"]), lr=float(cfg["lr"]), max_len=int(cfg["max_len"]),
            seed=seed, labels=labels, class_weights=class_weights,
        )
        trained_seconds = time.time() - t0
        train_loss = float(stats["train_loss"])
        print(f"[{short}] trained in {trained_seconds / 60:.1f} min (loss {train_loss:.4f})", flush=True)
        # save the weights BEFORE any inference: a later crash must not cost the training run
        model.save_pretrained(ckpt)
        tokenizer.save_pretrained(ckpt)
        print(f"[{short}] checkpoint saved to {ckpt}", flush=True)

    metrics, blocks = score_splits(model, tokenizer, short, cfg, splits)
    if trained_seconds is not None:
        metrics["train_seconds"] = trained_seconds
        metrics["train_loss"] = train_loss

    artifact = {
        "stage": "stageB",
        "role": "ensemble_member",
        "model_name": model_name,
        "short": short,
        "seed": seed,
        "dataset": "civil_comments",
        "config": cfg,
        "n": n,
        "ckpt": str(ckpt),
        "metrics": metrics,
        "dev": blocks["dev"],
        "test": blocks["test"],
    }
    art_path.write_text(json.dumps(artifact))
    print(f"[{short}] wrote {art_path} ({art_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return art_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "step1_cc.json"))
    ap.add_argument("--models", nargs="+", default=["roberta-base", "microsoft/deberta-v3-base"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "cc"))
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for model_name in args.models:
        short = short_name(model_name)
        target = out_dir / f"member_{short}.json"
        if target.exists():
            print(f"[{short}] artefact already present, skipping ({target})", flush=True)
            continue
        train_member(model_name, cfg, out_dir, epochs=args.epochs)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
