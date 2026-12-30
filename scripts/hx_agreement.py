#!/usr/bin/env python3
"""hx_agreement.py — inter-annotator agreement statistic for HateXplain (REV-24).

Computes, over the HateXplain release splits (train/dev/test), the quantities the paper reports as
contested share for the other corpora:
  share_non_unanimous   share of items whose annotators do not all give the same 3-class label
  pairwise_agreement    mean over items of the share of annotator pairs that agree on the label
  majority_hatespeech   share of items whose majority label is hatespeech (tie of counts -> hatespeech,
                        matching src/vera/data.majority_label)
  hatespeech_label_share   share of all annotator labels that are hatespeech

  python scripts/hx_agreement.py --out numbers/AGREEMENT_HX.json
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

RAW = Path("/home/ubuntu/datasets/raw/hatexplain/splits")
LABELS = ("normal", "offensive", "hatespeech")


def run(split: str) -> dict:
    rows = []
    with (RAW / f"{split}.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
    n = len(rows)
    n_ann = 0
    non_uni = 0
    pair_agree = []
    maj_hate = 0
    lab_hate = 0
    for r in rows:
        labs = [a.get("label") for a in (r.get("annotators") or []) if a.get("label") in LABELS]
        m = len(labs)
        n_ann += m
        if m < 2:
            continue
        if len(set(labs)) > 1:
            non_uni += 1
        ag = [1.0 if a == b else 0.0 for a, b in combinations(labs, 2)]
        pair_agree.append(float(np.mean(ag)))
        cnt = [labs.count(l) for l in LABELS]
        # same tie-break as src/vera/data.majority_label: max over (count, label index)
        major = LABELS[max(range(len(LABELS)), key=lambda i: (cnt[i], i))]
        if major == "hatespeech":
            maj_hate += 1
        lab_hate += cnt[2]
    return {
        "n": n, "n_annotations": n_ann, "n_annotated": len(pair_agree),
        "share_non_unanimous": non_uni / max(1, len(pair_agree)),
        "pairwise_agreement": float(np.mean(pair_agree)) if pair_agree else float("nan"),
        "majority_hatespeech_share": maj_hate / max(1, len(pair_agree)),
        "hatespeech_label_share": lab_hate / max(1, n_ann),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "numbers" / "AGREEMENT_HX.json"))
    args = ap.parse_args()
    out = {"stage": "review3-REV24-agreement-hx",
           "note": "HateXplain is 3-class; the analogue of the binary contested share is share_non_unanimous",
           "splits": {}}
    for sp in ("train", "dev", "test"):
        out["splits"][sp] = run(sp)
    allrows = {k: float(np.mean([out["splits"][s][k] for s in ("train", "dev", "test")])) for k in
               ("share_non_unanimous", "pairwise_agreement", "majority_hatespeech_share")}
    out["all_splits_mean"] = allrows
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
