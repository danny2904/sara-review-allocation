#!/usr/bin/env python3
"""make_hx_clean_ensemble.py — write the clean same-seed HateXplain ensemble files.

The clean ensemble of the article is the three encoders trained at seed 42 with one recipe:
xlm-roberta-base (primary, results/features_*.json), roberta-base (results/hx_seed_paper/seed42) and
deberta-v3-base (results/multiseed/hx/seed42). This writes them to results/ensemble_clean/ in the
file shape features_c.py expects (`*_s42_{dev,test}.json` with post_ids, probs and a ckpt path).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "ensemble_clean"

SRC = {
    "roberta-base_s42": ROOT / "results" / "hx_seed_paper" / "seed42" / "member_roberta-base.json",
    "deberta-v3-base_s42": ROOT / "results" / "multiseed" / "hx" / "seed42" / "member_deberta-v3-base.json",
}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for tag, src in SRC.items():
        if not src.exists():
            raise SystemExit(f"missing {src}")
        blob = json.loads(src.read_text())
        for split in ("dev", "test"):
            b = blob[split]
            out = {"model_name": tag.rsplit("_", 1)[0], "tag": tag.rsplit("_", 1)[1], "seed": 42,
                   "split": split, "post_ids": [str(x) for x in b["ids"]],
                   "probs": b["probs"], "ckpt": blob.get("ckpt", "")}
            p = OUT / f"{tag}_{split}.json"
            p.write_text(json.dumps(out))
            print(f"wrote {p} (n={len(out['post_ids'])}, ckpt={out['ckpt']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
