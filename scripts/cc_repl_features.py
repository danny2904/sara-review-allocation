#!/usr/bin/env python3
"""cc_repl_features.py — build Civil Comments feature rows for the 5-seed replication arm.

The paper's Civil Comments analysis has so far read the accounting-arm artefacts (results/cc/features_cc_*.json
built from results/cc/member_*.json). The harmonized five-seed arm lives in numbers/seeds/seed{42..46}/:
its seed-42 member artefacts come with dev/test post_ids, probs, mc_var (primary), entropy_norm and margin.
This script materialises the SAME feature schema from those member files, so the whole analysis suite can run
on the single reported arm (d3.load_binary("cc") path is switchable via the VERA_CC_DIR env var).

Writes results/cc_repl/features_cc_{dev,test}.json and copies the three seed-42 member artefacts into
results/cc_repl/member_<short>.json (so the d3 loader's p-bar path stays uniform).
Reads only; no existing file is touched.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vera.review_cc import annotator_distribution_cc  # noqa: E402

EPS = 1e-12
MEMBERS = ("xlm-roberta-base", "roberta-base", "deberta-v3-base")


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, None)
    q = np.clip(np.asarray(q, float), EPS, None)
    p = p / p.sum(-1, keepdims=True)
    q = q / q.sum(-1, keepdims=True)
    m = 0.5 * (p + q)

    def kl(a, b):
        return (a * np.log2(a / b)).sum(-1)

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def build(seed: int, outdir: Path, primary: str = "xlm-roberta-base",
          members: tuple[str, ...] = MEMBERS) -> None:
    src = ROOT / "numbers" / "seeds" / f"seed{seed}"
    blobs = {m: json.loads((src / f"member_{m}.json").read_text()) for m in members}
    for m in members:
        (outdir / f"member_{m}.json").write_text(json.dumps(blobs[m]))

    for split in ("dev", "test"):
        ids = blobs[primary][split]["post_ids"]
        for m in members:
            if blobs[m][split]["post_ids"] != ids:
                raise SystemExit(f"{m} {split}: item order mismatch against the primary")
        n = len(ids)
        tox = np.array(blobs[primary][split]["tox_frac"], float)
        probs = {m: np.array(blobs[m][split]["probs"], float) for m in members}
        primary_blob = blobs[primary][split]
        p_primary = probs[primary]
        mc_var = np.array(primary_blob["mc_var"], float)
        mc_total = mc_var.sum(1) if mc_var.ndim == 2 else mc_var
        ent = np.array(primary_blob["entropy_norm"], float)
        marg = np.array(primary_blob["margin"], float)
        p_max = p_primary.max(1)
        pred = p_primary.argmax(1)

        pair_js = np.array([js_divergence(probs[a], probs[b])
                            for i, a in enumerate(members) for b in members[i + 1:]]) if len(members) > 1 else None
        votes = np.stack([probs[m].argmax(1) for m in members], axis=1)
        vc = np.stack([(votes == c).sum(1) for c in range(2)], axis=1).astype(float)
        vp = vc / vc.sum(1, keepdims=True)
        vote_ent = -(np.clip(vp, EPS, None) * np.log(np.clip(vp, EPS, None))).sum(1) / np.log(2)

        p_ann = annotator_distribution_cc(tox)
        rows = []
        for i in range(n):
            row = {
                "post_id": ids[i], "post_index": i, "tox_frac": float(tox[i]), "pred": int(pred[i]),
                "entropy": float(ent[i]), "margin": float(marg[i]), "p_max": float(p_max[i]),
                "prob_normal": float(p_primary[i, 0]), "prob_toxic": float(p_primary[i, 1]),
                "mc_var_total": float(mc_total[i]),
                "ens_js_mean": float(pair_js.mean(0)[i]) if pair_js is not None else 0.0,
                "ens_js_max": float(pair_js.max(0)[i]) if pair_js is not None else 0.0,
                "ens_vote_entropy": float(vote_ent[i]),
                "ens_agree_primary": float((votes[i] == pred[i]).mean()),
                "ens_prob_toxic_std": float(np.std([probs[m][i, 1] for m in members])),
                "ens_mean_pmax": float(np.mean([probs[m][i].max() for m in members])),
                "ambiguity": float(1.0 - p_ann[i].max()),
                "flip_prob": float(1.0 - p_ann[i, pred[i]]),
                "p_model_correct": float(p_ann[i, pred[i]]),
            }
            rows.append(row)

        out = {
            "stage": "harmonized-v2-replication-arm",
            "split": split, "n": n, "seed": seed,
            "members": ["primary"] + [m for m in members if m != primary],
            "source": f"numbers/seeds/seed{seed}/member_*.json",
            "primary": {"model_name": primary, "ckpt": blobs[primary].get("ckpt"),
                        "mc_dropout_K": 10},
            "member_meta": {m: {"model_name": blobs[m].get("model_name"), "metrics": blobs[m].get("metrics"),
                                "n": blobs[m].get("n"), "seed": blobs[m].get("seed"), "ckpt": blobs[m].get("ckpt")}
                            for m in members},
            "primary_identity_check": {"checked": False, "mode": "replication_arm_member_artefacts",
                                       "note": "built from numbers/seeds/seed42 member probabilities"},
            "metrics_convention": "stored member probabilities of the five-seed replication arm (numbers/seeds)",
            "feature_blocks": {
                "U": ["entropy", "margin", "p_max", "prob_normal", "prob_toxic", "mc_var_total"],
                "D": ["ens_js_mean", "ens_js_max", "ens_vote_entropy", "ens_agree_primary",
                      "ens_prob_toxic_std", "ens_mean_pmax"],
                "CEILING": ["ambiguity", "flip_prob", "p_model_correct"],
            },
            "items": rows,
        }
        mm = {}
        for m in members:
            met = blobs[m].get("metrics", {})
            mm[m] = met.get(f"{split}_", met.get(split))
        mm["primary"] = mm[primary]
        out["member_metrics"] = mm
        (outdir / f"features_cc_{split}.json").write_text(json.dumps(out))
        print(f"[seed{seed} {split}] n={n} wrote {outdir}/features_cc_{split}.json", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default=str(ROOT / "results" / "cc_repl"))
    ap.add_argument("--primary", default="xlm-roberta-base")
    ap.add_argument("--members", default="xlm-roberta-base,roberta-base,deberta-v3-base")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    build(args.seed, outdir, args.primary, tuple(args.members.split(",")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
