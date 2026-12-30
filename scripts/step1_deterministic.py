#!/usr/bin/env python3
"""Step 1, deterministic convention — rebuild the Civil Comments detector artefact from the Stage B
feature files and re-run the accounting on it.

Why: `results/cc/detector_seed42.json` stores an *unseeded MC-mean* for test (K = 10 dropout passes),
so its printed test F1 (0.6117) is not reproducible. Stage B scores every model with the deterministic
pass (`notes/STAGEB_PREREG.md`, Amendment 1). This script puts Step 1 on the same convention so the
paper has ONE convention, and writes a *new* artefact + report — the original is never overwritten:

  results/cc/detector_seed42_deterministic.json
  results/cc/step1_deterministic.json
  results/cc/STEP1_REPORT_deterministic.md

  python scripts/step1_deterministic.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vera import data_cc as cc  # noqa: E402
from vera.model import margin, normalised_entropy  # noqa: E402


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


def main() -> int:
    cfg = json.loads((ROOT / "configs" / "step1_cc.json").read_text())
    src = Path(os.environ.get("VERA_CC_DIR", str(ROOT / "results" / "cc")))
    if not src.is_absolute():
        src = ROOT / src
    feats = {s: json.loads((src / f"features_cc_{s}.json").read_text()) for s in ("dev", "test")}
    old_path = os.environ.get("VERA_CC_OLD", str(src / "detector_seed42.json"))
    old = json.loads(Path(old_path).read_text())

    blocks: dict[str, dict] = {}
    metrics: dict = {}
    for split, blob in feats.items():
        rows = blob["items"]
        probs = np.column_stack([np.array([r["prob_normal"] for r in rows], dtype=float),
                                 np.array([r["prob_toxic"] for r in rows], dtype=float)])
        y = np.array(cc.consensus_labels(cc.load_split(split)))
        if len(y) != len(rows):
            raise SystemExit(f"{split}: feature rows ({len(rows)}) vs split ({len(y)}) mismatch")
        mc_total = np.array([r["mc_var_total"] for r in rows], dtype=float)
        blocks[split] = {
            "post_ids": [r["post_id"] for r in rows],
            "tox_frac": [r["tox_frac"] for r in rows],
            # accounting sums mc_var over classes, so the total in one column is equivalent
            "mc_var": np.column_stack([mc_total, np.zeros_like(mc_total)]).tolist(),
            "probs": probs.tolist(),
            "entropy_norm": normalised_entropy(probs).tolist(),
            "margin": margin(probs).tolist(),
        }
        metrics[f"{split}_"] = binary_metrics(y, probs.argmax(axis=1))
        print(f"[{split}] deterministic {metrics[f'{split}_']}", flush=True)
    metrics["train_seconds"] = old["metrics"].get("train_seconds")
    metrics["train_loss"] = old["metrics"].get("train_loss")

    artefact = {
        "seed": old["seed"], "model_name": old["model_name"], "dataset": "civil_comments",
        "convention": "deterministic pass (mc_dropout=0); mc_var from K MC passes",
        "derived_from": ["results/cc/features_cc_dev.json", "results/cc/features_cc_test.json"],
        "config": old["config"], "ckpt": old["ckpt"], "metrics": metrics,
        "test": blocks["test"], "dev": blocks["dev"],
    }
    out_art = src / "detector_seed42_deterministic.json"
    out_art.write_text(json.dumps(artefact))
    print(f"[done] wrote {out_art}", flush=True)

    cmd = [sys.executable, str(ROOT / "scripts" / "cc_accounting.py"),
           "--artifact", str(out_art),
           "--out-json", str(src / "step1_deterministic.json"),
           "--out-md", str(src / "STEP1_REPORT_deterministic.md"),
           "--bootstrap-iters", "4000"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print("accounting exit:", proc.returncode)
    print((proc.stdout or "")[-1500:])
    if proc.returncode != 0:
        print((proc.stderr or "")[-2000:])
        raise SystemExit(1)
    print("STEP1 DETERMINISTIC DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
