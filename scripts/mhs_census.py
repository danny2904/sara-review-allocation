#!/usr/bin/env python3
"""mhs_census.py — census of Measuring Hate Speech (Kennedy et al. 2020) as a further VERA corpus.

Read-only over the HF parquet in the ubuntu-2 data lake; nothing here touches the manuscript. Answers the
three cheap questions before any pre-registration is written:

  1. structure: comments, annotations, annotators per comment (the annotation fraction is the instrument),
     text length, duplicates, platform mix;
  2. the label: the 3-valued `hatespeech` benchmark item has no ready binary, so each candidate
     binarisation is measured, not assumed — positive = hatespeech == 2 (monotone in every other item
     and in the score, checked here), negative = 0, and the middle value 1 dropped; a second variant
     counts 1 as negative.  The comment-level continuous `hate_speech_score` is reported only as base
     rates at published cut-points, because a score is not a vote fraction and cannot give f;
  3. usability: contested share, majority base rate, and the test size a split could give (with the
     planning MDE scaled from the two corpora where it was measured).

Writes numbers/MHS_CENSUS.json.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = Path("/home/ubuntu/datasets/raw/measuring_hate_speech/measuring-hate-speech.parquet")
OUT = ROOT / "numbers" / "MHS_CENSUS.json"

COLS = ["comment_id", "annotator_id", "platform", "text", "hatespeech", "hate_speech_score",
        "sentiment", "respect", "insult", "humiliate", "status", "dehumanize", "violence", "genocide",
        "attack_defend"]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def main() -> int:
    df = pd.read_parquet(P, columns=COLS)
    n_comments = int(df.comment_id.nunique())
    n_ann = int(len(df))
    per = df.groupby("comment_id").size()
    ann_per = per.value_counts().sort_index()
    hist = {str(int(k)) if k <= 6 else ">6" : int(v) for k, v in ann_per.items() if k <= 6}
    hist[">6"] = int(ann_per[ann_per.index > 6].sum())
    tail = per[per > 10]

    txt = df.drop_duplicates("comment_id")[["comment_id", "text"]].copy()
    ntxt = txt.text.map(norm)
    words = txt.text.str.split().str.len()

    out = {
        "corpus": "Measuring Hate Speech (Kennedy et al. 2020; HF ucberkeley-dlab/measuring-hate-speech)",
        "licence": "CC-BY-4.0 (dataset card)",
        "file": {"bytes": P.stat().st_size, "sha256": hashlib.sha256(P.read_bytes()).hexdigest()},
        "n_comments": n_comments, "n_annotations": n_ann, "n_annotators": int(df.annotator_id.nunique()),
        "platform_counts": {str(k): int(v) for k, v in df.platform.value_counts().items()},
        "annotators_per_comment": {
            "mean": float(per.mean()), "median": float(per.median()),
            "histogram_le6": hist, "n_gt10": int(len(tail)), "annotations_in_gt10": int(tail.sum()),
            "range_gt10": [int(tail.min()) if len(tail) else None, int(tail.max()) if len(tail) else None],
        },
        "text": {"words_median": float(words.median()), "words_p90": float(words.quantile(.9)),
                 "words_max": int(words.max()), "n_dup_text_normalised": int(ntxt.duplicated().sum())},
        "hatespeech_item": {
            "values": {str(int(k)): int(v) for k, v in df.hatespeech.value_counts().sort_index().items()},
            "monotone_check_mean_items_by_value": {
                str(int(k)): {c: round(float(v), 2) for c, v in row.items()}
                for k, row in df.groupby("hatespeech")[["sentiment", "respect", "insult", "humiliate", "dehumanize",
                                                       "violence", "genocide", "attack_defend", "hate_speech_score"]].mean().iterrows()
            },
            "coding_note": "3-valued ordinal benchmark item (Sachdeva et al. 2022); empirically 0 < 1 < 2 on every "
                           "other item and on hate_speech_score, so 2 is the affirmative answer, 0 the negative and 1 "
                           "the middle one; no official codebook wording found for the middle value in the card.",
        },
        "binarisations": {},
        "comment_level_score": {
            "cut_points": {f">={t}": round(float((df.drop_duplicates("comment_id").hate_speech_score >= t).mean()), 3)
                           for t in (0.0, 0.5, 1.0, 1.5, 2.0)},
            "note": "the published reading: >0.5 approximately hate speech, < -1 counter/supportive; a continuous "
                    "score is not a vote fraction and does not give f",
        },
    }

    hs = df["hatespeech"]
    # variant A: positive = 2, negative = 0, middle dropped
    keepA = hs != 1
    posA = hs == 2
    # variant B: positive = 2, negative = 0 or 1
    keepB = pd.Series(True, index=df.index)
    posB = hs.isin([2])

    for vname, pos, keep in (("A_yes2_mid_dropped", posA, keepA), ("B_yes2_mid_negative", posB, keepB)):
        d = df[keep].assign(pos=pos[keep].astype(float))
        g = d.groupby("comment_id")["pos"].agg(["size", "mean"])
        for sname, mask_items in (("all", None), ("ge2", 2), ("ge3", 3), ("ge4", 4)):
            sub = g if mask_items is None else g[g["size"] >= mask_items]
            if len(sub) == 0:
                continue
            f = sub["mean"].to_numpy()
            vals, cnt = np.unique(np.round(f, 4), return_counts=True)
            order = np.argsort(-cnt)[:10]
            n_items = int(len(sub))
            out["binarisations"].setdefault(vname, {})[sname] = {
                "n_items": n_items,
                "mean_annotators": float(sub["size"].mean()),
                "contested_share": float(((f > 0) & (f < 1)).mean()),
                "base_rate_majority": float((f >= 0.5).mean()),
                "ties_half_share": float(np.mean(np.abs(f - 0.5) < 1e-9)),
                "f_top_values": [{"f": round(float(vals[i]), 4), "n": int(cnt[i])} for i in order],
                "projected_test_n_70_15_15": int(round(0.15 * n_items)),
                "mde_scaled_from_cc_5000": round(0.175 * (5000.0 / max(1, 0.15 * n_items)) ** 0.5, 3),
            }

    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT}")
    for vname, blocks in out["binarisations"].items():
        for sname, b in blocks.items():
            print(f"{vname:22s} {sname:3s} n={b['n_items']:6d} contested={b['contested_share']:.3f} "
                  f"base={b['base_rate_majority']:.3f} ties={b['ties_half_share']:.3f} "
                  f"test15%={b['projected_test_n_70_15_15']} mde~{b['mde_scaled_from_cc_5000']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
