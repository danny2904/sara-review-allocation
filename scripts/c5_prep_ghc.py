#!/usr/bin/env python3
"""c5_prep_ghc.py — parse the Gab Hate Corpus annotator TSV into per-item (m, k, f, y) items and
write the frozen hash split (70/10/20) + data manifest.

  python scripts/c5_prep_ghc.py --tsv ~/datasets/raw/ghc/GabHateCorpus_annotations.tsv --out ~/datasets/processed/ghc_c5
"""
import argparse, csv, hashlib, json, os
from collections import defaultdict

def bucket(pid: str) -> str:
    h = int(hashlib.sha1(pid.encode()).hexdigest()[:8], 16) % 100
    return "train" if h < 70 else ("dev" if h < 80 else "test")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default=os.path.expanduser("~/datasets/raw/ghc/GabHateCorpus_annotations.tsv"))
    ap.add_argument("--out", default=os.path.expanduser("~/datasets/processed/ghc_c5"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    items = {}
    with open(a.tsv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            pid = r["ID"]
            if pid not in items:
                items[pid] = {"id": pid, "text": r["Text"], "m": 0, "k": 0}
            items[pid]["m"] += 1
            if r.get("Hate", "0").strip() == "1":
                items[pid]["k"] += 1
    rows, ties, split_counts = [], 0, defaultdict(int)
    for it in items.values():
        f = it["k"] / it["m"]
        if abs(f - 0.5) < 1e-12:
            ties += 1
            continue
        it["f"] = f
        it["y"] = int(f > 0.5)
        it["split"] = bucket(it["id"])
        split_counts[it["split"]] += 1
        rows.append(it)
    for s in ("train", "dev", "test"):
        with open(os.path.join(a.out, f"{s}.jsonl"), "w", encoding="utf-8") as g:
            for it in rows:
                if it["split"] == s:
                    g.write(json.dumps(it, ensure_ascii=False) + "\n")
    man = {"n_items": len(rows), "ties_dropped": ties, "split_counts": split_counts,
           "hash_rule": "sha1(post_id)[:8] hex mod 100: <70 train, <80 dev, else test",
           "tsv": a.tsv, "m_hist": {}}
    for it in rows:
        man["m_hist"][str(it["m"])] = man["m_hist"].get(str(it["m"]), 0) + 1
    json.dump(man, open(os.path.join(a.out, "C5_DATA_MANIFEST.json"), "w"), indent=1)
    print(json.dumps(man)[:600])

if __name__ == "__main__":
    main()
