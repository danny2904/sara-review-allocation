#!/usr/bin/env python3
"""Step 1 — build cached Civil Comments splits (streaming sample, deduplicated).

Writes `data/cc/{train,dev,test}.jsonl` with `{post_id, text, tox_frac, n_identity}` records and a
`data/cc/SUMMARY.json` so the sample is auditable without re-downloading 1.8M comments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "cc"
IDENTITY_FIELDS = [
    "male", "female", "homosexual_gay_or_lesbian", "christian", "jewish", "muslim",
    "black", "white", "asian", "latino", "psychiatric_or_mental_illness", "disability",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "step1_cc.json"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pool", type=int, default=None, help="items to stream before splitting")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    sizes = cfg["sample"]
    need = sizes["train"] + sizes["dev"] + sizes["test"]
    pool_target = args.pool or int(need * 1.35)  # stream extra, then drop duplicates/short items

    from datasets import load_dataset  # imported late: keeps --help usable without the stack

    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ds = load_dataset("google/civil_comments", split="train", streaming=True)
    ds = ds.shuffle(seed=args.seed, buffer_size=20000)

    seen: set[str] = set()
    pool: list[dict] = []
    for rec in ds:
        text = (rec.get("text") or "").strip()
        if len(text.split()) < 4:  # drop degenerate comments
            continue
        key = hashlib.sha1(text.lower().encode("utf-8")).hexdigest()
        if key in seen:  # Civil Comments carries heavy duplication; dupes would leak across splits
            continue
        seen.add(key)
        n_ident = sum(1 for f in IDENTITY_FIELDS if float(rec.get(f) or 0.0) >= 0.5)
        pool.append(
            {
                "post_id": f"cc{len(pool):07d}",
                "text": text,
                "tox_frac": float(rec["toxicity"]),
                "n_identity": int(n_ident),
            }
        )
        if len(pool) % 10000 == 0:
            print(f"  [stream] kept={len(pool)} seen={len(seen)} t={time.time() - t0:.0f}s", flush=True)
        if len(pool) >= pool_target:
            break

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(pool))
    pool = [pool[i] for i in order]

    cuts = {}
    start = 0
    for split in ("train", "test", "dev"):
        k = sizes[split]
        cuts[split] = pool[start : start + k]
        start += k

    summary = {"source": "google/civil_comments(train)", "streamed_pool": len(pool), "seed": args.seed}
    for split, rows in cuts.items():
        path = OUT / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        frac = np.array([r["tox_frac"] for r in rows])
        summary[split] = {
            "n": len(rows),
            "mean_tox_frac": float(frac.mean()),
            "share_ge_0.5": float((frac >= 0.5).mean()),
            "share_unanimous": float(((frac == 0.0) | (frac == 1.0)).mean()),
            "share_mid_0.2_0.8": float(((frac > 0.2) & (frac < 0.8)).mean()),
        }
        print(f"[data] {split}: {summary[split]}", flush=True)

    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=2))
    print(f"[done] {OUT} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
