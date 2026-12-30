#!/usr/bin/env python3
"""Per-item features for a HateXplain split (GPU pass).

Deployable features only — no annotator information is used here. Everything comes from the
fine-tuned detector: uncertainty, MC-dropout variance, attribution statistics and evidence
instability. Cached instability scores from `results/instability_seed*.json` are reused when the
item count matches.

Usage:
  python scripts/features.py --split dev  --ckpt results/ckpt_seed42 --out results/features_dev.json
  python scripts/features.py --split test --ckpt results/ckpt_seed42 --out results/features_test.json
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
from vera import signals as sg  # noqa: E402
from vera.model import load_model, margin, normalised_entropy, predict_probs  # noqa: E402


def attribution_features(model, tokenizer, tokens, max_len: int) -> dict:
    """Shape statistics of the gradient x input attribution on the top-1 predicted class."""
    scores, _ = sg.attribution_scores(model, tokenizer, tokens, max_len=max_len)
    total = float(scores.sum())
    if total <= 0:
        return {"attr_top1_share": 0.0, "attr_entropy": 0.0, "attr_top15_mass": 0.0, "attr_active_frac": 0.0}
    p = scores / total
    k = max(3, int(round(0.15 * len(scores))))
    top = np.sort(scores)[::-1][:k]
    q = np.clip(p, 1e-12, None)
    return {
        "attr_top1_share": float(p.max()),
        "attr_entropy": float(-(q * np.log(q)).sum() / np.log(len(q))),
        "attr_top15_mass": float(top.sum() / total),
        "attr_active_frac": float((scores > 0.01 * scores.max()).mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "dev", "test"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "killtest.json"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-instability", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    seed, max_len = cfg["seed"], cfg["max_len"]
    items = hx.load_split(args.split)
    if args.limit:
        items = items[: args.limit]
    n = len(items)
    print(f"[features] split={args.split} n={n} ckpt={args.ckpt}", flush=True)

    model, tokenizer, device = load_model(cfg.get("model_name", "xlm-roberta-base"), ckpt=args.ckpt)
    print(f"[features] device={device}", flush=True)

    t0 = time.time()
    # Score convention (Sections 3.6 and 4.2): the MODEL SCORE is the deterministic pass of the saved
    # checkpoint on both datasets, and the dropout-active passes are kept as a feature only (mc_var_total).
    # This pipeline previously used the K-pass MC mean as the score on HateXplain, which made every
    # HateXplain number depend on unseeded dropout draws — the same defect R3-03 found on the Civil Comments
    # side, and a direct contradiction of the convention the paper states.
    probs, _ = predict_probs(
        model, tokenizer, items, batch_size=cfg["batch_size"], max_len=max_len, mc_dropout=0,
    )
    _, var = predict_probs(
        model, tokenizer, items, batch_size=cfg["batch_size"], max_len=max_len,
        mc_dropout=cfg["mc_dropout_K"], seed=int(cfg.get("mc_seed", seed)),
    )
    print(f"[features] deterministic score + seeded MC-dropout variance done in {time.time() - t0:.0f}s",
          flush=True)

    # evidence instability (cached when available)
    cache = ROOT / "results" / f"instability_{args.split}_seed{seed}.json"
    legacy = ROOT / "results" / f"instability_seed{seed}.json"
    inst, riou = None, None
    if args.skip_instability:
        for path in (cache, legacy):
            if path.exists():
                cached = json.loads(path.read_text())
                if len(cached.get("instability", [])) == n:
                    inst = np.array(cached["instability"], dtype=float)
                    riou = np.zeros(n)
                    print(f"[features] reused cached instability from {path.name}", flush=True)
                    break
    if inst is None:
        t0 = time.time()
        inst, riou_arr = sg.evidence_instability(
            model, tokenizer, items,
            n_draws_per_kind=cfg["perturb_draws_per_type"],
            kinds=tuple(cfg["perturbations"]),
            topk_frac=cfg["topk_frac"],
            max_len=max_len,
            seed=seed,
            log_every=200,
        )
        inst = np.asarray(inst, dtype=float)
        riou = np.asarray(riou_arr, dtype=float)
        cache.write_text(json.dumps({
            "seed": seed, "split": args.split,
            "instability": inst.tolist(), "rationale_iou": riou.tolist(),
        }))
        print(f"[features] instability done in {time.time() - t0:.0f}s (cached to {cache.name})", flush=True)

    # attribution shape features
    t0 = time.time()
    attr = [attribution_features(model, tokenizer, it["tokens"], max_len) for it in items]
    print(f"[features] attribution stats done in {time.time() - t0:.0f}s", flush=True)

    ent = normalised_entropy(probs)
    marg = margin(probs)
    rows = []
    for i, it in enumerate(items):
        row = {
            "post_id": it["post_id"],
            "n_tokens": len(it["tokens"]),
            "probs": probs[i].tolist(),
            "mc_var": var[i].tolist(),
            "entropy": float(ent[i]),
            "margin": float(marg[i]),
            "p_max": float(probs[i].max()),
            "mc_var_total": float(var[i].sum()),
            "instability": float(inst[i]),
            "rationale_iou": float(riou[i]) if riou is not None else None,
        }
        row.update(attr[i])
        rows.append(row)

    out = {
        "split": args.split,
        "seed": seed,
        "model_name": cfg.get("model_name", "xlm-roberta-base"),
        "ckpt": args.ckpt,
        "config": cfg,
        "n": n,
        "items": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out))
    print(f"[features] wrote {args.out} ({n} items)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
