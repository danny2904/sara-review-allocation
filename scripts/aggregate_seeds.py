"""Aggregate the V-2 seed replication (three members x three seeds) into one artefact.

Each `member_*.json` holds the fitted member's test metrics and its per-item arrays. This script reads the nine
files, recomputes average precision for the toxic class from the per-item labels and probabilities (so the AP in
the table does not depend on a metric the training script may have reported differently), and writes
`numbers/SEEDS.json`:

    {"members": {"xlm-roberta-base": {"42": {...F1, AP, FPR...}, ...}, ...},
     "ranges":  {"xlm-roberta-base": {"f1": [min, max], "ap": [min, max]}, ...}}

Labels: an item is toxic when at least half of its annotators marked it, the convention the Civil Comments
evaluation uses elsewhere in this project.

Usage: /opt/homebrew/bin/python3.14 scripts/aggregate_seeds.py [--dir numbers/seeds]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np


def average_precision(y, score):
    """AP for the positive class, computed without sklearn (comparable to the paper's other AP values)."""
    order = np.argsort(-score)
    y = np.asarray(y)[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    hits = precision[y == 1]
    return float(hits.mean()) if len(hits) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="numbers/seeds")
    ap.add_argument("--out", default="numbers/SEEDS.json")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.dir, "seed*", "member_*.json")))
    if not files:
        sys.exit(f"no member files under {a.dir}")
    out = {"source": a.dir, "files": [os.path.relpath(f) for f in files], "members": {}, "ranges": {}}
    for path in files:
        d = json.load(open(path, encoding="utf-8"))
        name, seed = d["model_name"], str(d["seed"])
        test = d["test"]
        y = (np.asarray(test["tox_frac"], dtype=float) >= 0.5).astype(int)
        score = np.asarray(test["probs"], dtype=float)
        if score.ndim == 2:  # the array holds [p_normal, p_toxic] per item
            score = score[:, 1]
        m = d["metrics"]["test_"]
        row = {
            "f1_toxic": round(m["f1_toxic"], 6),
            "precision_toxic": round(m["precision_toxic"], 6),
            "recall_toxic": round(m["recall_toxic"], 6),
            "fpr": round(m["fpr"], 6),
            "pred_pos_rate": round(m["pred_pos_rate"], 6),
            "ap_toxic": round(average_precision(y, score), 6),
            "base_rate": round(float(y.mean()), 6),
            "train_minutes": round(d["metrics"]["train_seconds"] / 60, 1),
            "n_test": int(len(y)),
        }
        out["members"].setdefault(name, {})[seed] = row

    for name, per_seed in out["members"].items():
        out["ranges"][name] = {
            k: [min(v[k] for v in per_seed.values()), max(v[k] for v in per_seed.values())]
            for k in ("f1_toxic", "ap_toxic", "fpr", "pred_pos_rate")
        }
        out["ranges"][name]["n_seeds"] = len(per_seed)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)

    print(f"wrote {a.out}: {len(files)} member files, {len(out['members'])} members")
    for name, per_seed in out["members"].items():
        f1 = [v["f1_toxic"] for v in per_seed.values()]
        ap_ = [v["ap_toxic"] for v in per_seed.values()]
        print(f"  {name:22} seeds {sorted(per_seed)}  F1 {min(f1):.4f}-{max(f1):.4f}  "
              f"AP {min(ap_):.4f}-{max(ap_):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
