#!/usr/bin/env python3
"""latency_probe.py — measured forward-pass latency per item for the CC ensemble (REV-36).

Loads the three Civil Comments ensemble checkpoints (primary + two members), times one deterministic
forward pass per item at batch size 32 and sequence length 128 on the available device, and derives
the per-block latency from the block pass counts the paper states (pred-only 1, U-only 11, D-only 3,
D + pred 3, U + D 13). Timings are wall clock after warm-up with torch.cuda.synchronize().

  CUDA_VISIBLE_DEVICES=... python scripts/latency_probe.py --out numbers/LATENCY_PROBE.json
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

from vera.model import load_model  # noqa: E402

MODELS = [
    ("xlm-roberta-base", "results/cc/ckpt_seed42"),
    ("roberta-base", "results/cc/ckpt_stageb_roberta-base"),
    ("microsoft/deberta-v3-base", "results/cc/ckpt_stageb_deberta-v3-base"),
]
PASSES = {"pred_only": 1, "U_only": 11, "D_only": 3, "D_pred": 3, "U_D": 13}
BATCH = 32
N_ITEMS = 256
WARMUP = 2
TIMED = 6
MAX_LEN = 128


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "numbers" / "LATENCY_PROBE.json"))
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--items", type=int, default=N_ITEMS)
    args = ap.parse_args()
    texts = []
    with (ROOT / "data" / "cc" / "dev.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if len(texts) >= args.items:
                break
            texts.append(json.loads(line)["text"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"stage": "review3-REV36-latency", "device": dev,
           "device_name": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
           "batch": args.batch, "n_items": len(texts), "max_len": MAX_LEN,
           "warmup_batches": WARMUP, "timed_batches": TIMED, "models": {}}
    per_pass = []
    for model_name, ckpt in MODELS:
        ck = str(ROOT / ckpt)
        if not Path(ck).exists():
            out["models"][model_name] = {"skipped": f"missing checkpoint {ck}"}
            continue
        model, tok, _ = load_model(model_name, num_labels=2, ckpt=ck)
        model.eval()
        enc = tok(texts, truncation=True, max_length=MAX_LEN, padding="max_length", return_tensors="pt")
        enc = {k: v.to(dev) for k, v in enc.items()}
        n = len(texts)
        nb = int(np.ceil(n / args.batch))

        def run_batch(bi: int):
            lo, hi = bi * args.batch, min(n, (bi + 1) * args.batch)
            with torch.no_grad():
                _ = model(input_ids=enc["input_ids"][lo:hi],
                          attention_mask=enc["attention_mask"][lo:hi]).logits

        for bi in range(min(WARMUP, nb)):
            run_batch(bi)
        if dev == "cuda":
            torch.cuda.synchronize()
        tot = 0.0
        done_items = 0
        for bi in range(nb):
            lo, hi = bi * args.batch, min(n, (bi + 1) * args.batch)
            t0 = time.perf_counter()
            run_batch(bi)
            if dev == "cuda":
                torch.cuda.synchronize()
            tot += time.perf_counter() - t0
            done_items += hi - lo
        ms_item = 1000.0 * tot / max(1, done_items)
        out["models"][model_name] = {"ms_per_item": ms_item, "items_timed": done_items,
                                     "ckpt": ckpt}
        per_pass.append(ms_item)
        print(f"{model_name}: {ms_item:.2f} ms/item", flush=True)
    mean_ms = float(np.mean(per_pass)) if per_pass else float("nan")
    out["mean_single_pass_ms_per_item"] = mean_ms
    out["blocks_ms_per_item"] = {k: v * mean_ms for k, v in PASSES.items()}
    out["passes"] = PASSES
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
