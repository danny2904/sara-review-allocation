#!/usr/bin/env python3
"""cc_annotator_counts.py — recover the per-item voter count m and positive votes k for the Civil
Comments sample used in the study (M1 of the 2026-12-18 revision plan).

The study sample (data/cc/*.jsonl, built by cc_prepare.py from the streaming google/civil_comments
release) stores only `tox_frac`. That release exposes no voter count, so the count is read from a
parquet mirror of the original Kaggle release (TheMrguiller/jigsaw-unintended-bias-in-toxicity-
classification, column `toxicity_annotator_count`), matched item by item on sha1(lower(text)).

Writes numbers/CC_ANNOTATOR_COUNTS.json:
  {"match": {...}, "m_histogram": {...}, "rows": {"<split>": [[post_id, m, k], ...]}}

Run (ubuntu-2):  python scripts/cc_annotator_counts.py
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "numbers" / "CC_ANNOTATOR_COUNTS.json"
MIRROR = "TheMrguiller/jigsaw-unintended-bias-in-toxicity-classification"


def h(text: str) -> str:
    return hashlib.sha1(text.lower().encode("utf-8")).hexdigest()


def _pick(rec: dict, *needles: str) -> str | None:
    for k in rec:
        if all(n in k.lower() for n in needles):
            return k
    return None


def main() -> int:
    need: dict[str, tuple[str, str, float]] = {}
    for split in ("train", "dev", "test"):
        with (ROOT / "data" / "cc" / f"{split}.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                need[h(r["text"])] = (split, r["post_id"], float(r["tox_frac"]))
    print(f"items to match: {len(need)}", flush=True)

    from datasets import load_dataset

    t0 = time.time()
    ds = load_dataset(MIRROR, split="train", streaming=True)
    first = None
    matched: dict[str, dict] = {}
    n = 0
    text_key = count_key = frac_key = None
    for rec in ds:
        if text_key is None:
            first = sorted(rec.keys())
            text_key = _pick(rec, "text")
            count_key = _pick(rec, "toxicity", "annotator", "count")
            frac_key = _pick(rec, "toxicity") if _pick(rec, "toxicity") != text_key else None
            print(f"columns: {first}\n  text={text_key} count={count_key} frac={frac_key}", flush=True)
        n += 1
        key = h((rec[text_key] or "").strip())
        if key in need and key not in matched:
            split, pid, frac = need[key]
            m = int(rec.get(count_key) or 0)
            k = int(round(frac * m)) if m else 0
            matched[key] = {"pid": pid, "split": split, "m": m, "k": k, "tox_frac": frac,
                            "src_frac": float(rec.get(frac_key) or -1) if frac_key else None}
            if len(matched) % 5000 == 0:
                print(f"  matched {len(matched)}/{len(need)} streamed {n} t={time.time() - t0:.0f}s",
                      flush=True)
            if len(matched) == len(need):
                break
        if n >= 1_810_000:
            break

    m_hist = Counter(r["m"] for r in matched.values())
    mism = [r["pid"] for r in matched.values()
            if r["m"] and abs(r["k"] / r["m"] - r["tox_frac"]) > 1e-9]
    by_split: dict[str, list] = {"train": [], "dev": [], "test": []}
    idx = {r["pid"]: r for r in matched.values()}
    for split in ("train", "dev", "test"):
        with (ROOT / "data" / "cc" / f"{split}.jsonl").open(encoding="utf-8") as fh:
            order = [json.loads(line)["post_id"] for line in fh]
        by_split[split] = [[p, idx[p]["m"], idx[p]["k"]] for p in order if p in idx]

    out = {
        "source": f"streaming {MIRROR} (column toxicity_annotator_count), matched on sha1(lower(text))",
        "match": {"n_items": len(need), "matched": len(matched), "streamed": n,
                  "match_rate": len(matched) / len(need), "wall_seconds": round(time.time() - t0, 1)},
        "m_histogram": {str(k): v for k, v in sorted(m_hist.items())},
        "k_over_m_reproduced": len(mism) == 0,
        "mismatch_count": len(mism), "mismatch_examples": mism[:10],
        "rows": by_split,
    }
    OUT.write_text(json.dumps(out))
    print(f"matched {len(matched)}/{len(need)}; m histogram {dict(sorted(m_hist.items()))}")
    print(f"tox_frac == k/m for every matched item: {out['k_over_m_reproduced']} (mismatch {len(mism)})")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
